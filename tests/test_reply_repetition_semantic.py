"""CHAT01.10 A 方案: 语义复读检查 —— 换说法的重复气泡发出前删掉, 开关 + 灰度, 超时放行。"""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.services.chat.reply_repetition import semantic
from app.services.chat.reply_repetition.policy import resolve

NOW = datetime.now(timezone.utc)
ON = resolve({"semantic_enabled": True, "semantic_rollout_pct": 100})
OFF = resolve({})


def _row(id_, role, content, minutes_ago, **meta):
    return {"id": id_, "role": role, "content": content, "metadata": meta or None,
            "createdAt": (NOW - timedelta(minutes=minutes_ago)).isoformat()}


HISTORY = [
    _row("u0", "user", "我今天加班到好晚", 30),
    _row("a1", "assistant", "辛苦啦，加班到这么晚肯定累坏了", 29),
    _row("a2", "assistant", "晚饭有没有好好吃呀", 29),
    _row("u1", "user", "吃了点面", 5),
]

# 合成向量: 同一组的句子方向相同 (相似度 1), 不同组正交 (相似度 0)
GROUPS = {"累": [1.0, 0.0, 0.0], "饭": [0.0, 1.0, 0.0]}


async def fake_embed(text):
    await asyncio.sleep(0)
    for key, vector in GROUPS.items():
        if key in text:
            return vector
    return [0.0, 0.0, 1.0]


def _ctx(replies, *, user="吃了点面", history=HISTORY, user_id="u-1", **over):
    return SimpleNamespace(user_id=user_id, user_message=user, messages_dicts=list(history),
                           current_turn_ids={"u1"}, replies=list(replies), reply_is_fallback=False,
                           contradiction_inquiry=None, crisis_care_turn=False, response_diagnostics={},
                           continuation_lines=[], reply_emotion_pre={"emotion": "高兴"},
                           semantic_repetition_task=None, **over)


def _per_text(embed):
    async def embed_texts(texts):
        return list(await asyncio.gather(*(embed(t) for t in texts)))
    return embed_texts


@pytest.fixture(autouse=True)
def embeddings(monkeypatch):
    monkeypatch.setattr(semantic, "_embed_texts", _per_text(fake_embed))


async def _run(ctx, policy=ON):
    semantic.start(ctx, policy)
    await semantic.apply(ctx, policy)
    return ctx.response_diagnostics.get("reply_repetition", {}).get("semantic", {})


async def test_a_paraphrased_bubble_is_dropped_and_recorded():
    # 「今天真是累坏你了」和上一轮「加班到这么晚肯定累坏了」意思相同, 删; 新内容保留
    ctx = _ctx(["面也挺好的，暖胃", "今天真是累坏你了呀"])
    record = await _run(ctx)
    assert ctx.replies == ["面也挺好的，暖胃"]
    assert record["status"] == "dropped" and record["dropped"] == 1
    assert record["dropped_texts"] == ["今天真是累坏你了呀"]
    assert record["max_similarity"] == 1.0 and record["threshold"] == 0.9
    assert ctx.reply_emotion_pre is None  # 情绪要跟实际发出的文字走


async def test_off_by_default_and_outside_the_rollout():
    ctx = _ctx(["面也挺好的，暖胃", "今天真是累坏你了呀"])
    assert await _run(ctx, OFF) == {}
    assert len(ctx.replies) == 2
    partial = resolve({"semantic_enabled": True, "semantic_rollout_pct": 1})
    outside = next(f"user-{i}" for i in range(500) if not semantic.in_rollout(f"user-{i}", 1))
    ctx = _ctx(["今天真是累坏你了呀", "面也挺好的"], user_id=outside)
    assert (await _run(ctx, partial))["status"] == "not_in_rollout" and len(ctx.replies) == 2


def test_rollout_buckets_are_stable_and_bounded():
    users = [f"user-{i}" for i in range(2000)]
    share = sum(semantic.in_rollout(u, 20) for u in users) / len(users)
    assert 0.15 < share < 0.25
    assert all(semantic.in_rollout(u, 20) == semantic.in_rollout(u, 20) for u in users[:50])
    assert not semantic.in_rollout("x", 0) and semantic.in_rollout("x", 100) and not semantic.in_rollout(None, 50)


@pytest.mark.parametrize("user", ["你刚才说什么来着", "你觉得我累吗？"])
async def test_never_judged_when_the_user_asks_or_wants_it_again(user):
    ctx = _ctx(["今天真是累坏你了呀", "面也挺好的"], user=user)
    assert (await _run(ctx))["status"] == "user_asked" and len(ctx.replies) == 2


async def test_never_empties_or_breaks_the_reply():
    ctx = _ctx(["今天真是累坏你了呀", "晚饭吃得还行吧这次"])
    assert (await _run(ctx))["status"] == "all_similar" and len(ctx.replies) == 2
    # 删完只剩问句 / 连接词开头: 读不通, 不删
    ctx = _ctx(["今天真是累坏你了呀", "那你明天还要早起吗"])
    assert (await _run(ctx))["status"] == "would_break_reply" and len(ctx.replies) == 2
    ctx = _ctx(["今天真是累坏你了呀", "而且面也挺暖胃的"])
    assert (await _run(ctx))["status"] == "would_break_reply"


async def test_continuation_lead_line_is_never_judged():
    ctx = _ctx(["对了 加班那事我还记着呢累不累", "面也挺好的，暖胃"])
    ctx.continuation_lines = ["对了 加班那事我还记着呢累不累"]
    assert (await _run(ctx))["status"] == "kept_all"
    assert ctx.replies[0].startswith("对了")


async def test_slow_embeddings_never_hold_the_reply(monkeypatch):
    async def slow(text):
        await asyncio.sleep(0.2)
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(semantic, "_embed_texts", _per_text(slow))
    monkeypatch.setattr(semantic, "_WAIT_S", 0.01)
    ctx = _ctx(["今天真是累坏你了呀", "面也挺好的"])
    record = await _run(ctx)
    assert record["status"] == "timeout" and len(ctx.replies) == 2 and "elapsed_ms" in record
    # 超时只是不等它: 向量继续算完进缓存, 下一轮上一轮的句子不用再算
    task = ctx.semantic_repetition_task
    await asyncio.wait_for(asyncio.shield(task), timeout=1)
    assert task.done() and not task.cancelled()


async def test_an_error_after_the_timeout_is_still_logged_by_type(monkeypatch, caplog):
    async def slow_then_fail(text):
        await asyncio.sleep(0.05)
        raise RuntimeError("rate limited")

    monkeypatch.setattr(semantic, "_embed_texts", _per_text(slow_then_fail))
    monkeypatch.setattr(semantic, "_WAIT_S", 0.01)
    ctx = _ctx(["今天真是累坏你了呀", "面也挺好的"])
    with caplog.at_level("WARNING", logger=semantic.__name__):
        assert (await _run(ctx))["status"] == "timeout"
        await asyncio.gather(ctx.semantic_repetition_task, return_exceptions=True)
    assert [r.getMessage() for r in caplog.records] == [
        "semantic repetition embedding failed after timeout: RuntimeError"]


async def test_embedding_errors_let_the_reply_through(monkeypatch):
    async def boom(text):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(semantic, "_embed_texts", _per_text(boom))
    ctx = _ctx(["今天真是累坏你了呀", "面也挺好的"])
    record = await _run(ctx)
    assert record == {"status": "error", "error": "RuntimeError"} and len(ctx.replies) == 2


async def test_skipped_turns_and_no_previous_turn():
    ctx = _ctx(["今天真是累坏你了呀"])
    ctx.reply_is_fallback = True
    assert (await _run(ctx))["status"] == "not_applicable"
    ctx = _ctx(["今天真是累坏你了呀"], history=[_row("u1", "user", "吃了点面", 5)])
    assert (await _run(ctx))["status"] == "no_previous_turn"
    assert await semantic.apply(_ctx(["x"]), ON) is None  # 没有启动任务: 什么都不做


async def test_historical_answers_start_no_embedding_task(monkeypatch):
    calls = []

    async def counted(texts):
        calls.append(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(semantic, "_embed_texts", counted)
    ctx = _ctx(["今天真是累坏你了呀"])
    ctx.response_diagnostics["historical_recall_required"] = True
    semantic.start(ctx, ON)
    assert ctx.semantic_repetition_task is None and calls == []
    assert ctx.response_diagnostics["reply_repetition"]["semantic"]["status"] == "not_applicable"


async def test_a_timeout_raised_by_the_task_itself_is_an_error(monkeypatch):
    async def fast_timeout(text):
        raise TimeoutError

    monkeypatch.setattr(semantic, "_embed_texts", _per_text(fast_timeout))
    ctx = _ctx(["今天真是累坏你了呀", "面也挺好的"])
    assert await _run(ctx) == {"status": "error", "error": "TimeoutError"}
    assert len(ctx.replies) == 2


@pytest.mark.parametrize("outcome", ["ok", "fail"])
async def test_a_task_finishing_on_the_deadline_is_judged_by_its_own_result(monkeypatch, outcome):
    # 任务和等待在同一轮事件循环到期: 按任务自己的结果记, 不能记成超时或 TimeoutError。
    # gate 的计时器先于 apply 的等待创建, 同时到期时先跑, 任务在 apply 醒来前就已算完
    loop = asyncio.get_running_loop()
    gate = loop.create_future()

    async def on_deadline(texts):
        await gate
        if outcome == "fail":
            raise RuntimeError("rate limited")
        return [next((v for k, v in GROUPS.items() if k in t), [0.0, 0.0, 1.0]) for t in texts]

    monkeypatch.setattr(semantic, "_embed_texts", on_deadline)
    monkeypatch.setattr(semantic, "_WAIT_S", 0.02)
    loop.call_later(0.02, gate.set_result, None)
    record = await _run(_ctx(["今天真是累坏你了呀", "面也挺好的"]))
    expected = {"status": "error", "error": "RuntimeError"} if outcome == "fail" else {"status": "dropped"}
    assert {k: record.get(k) for k in expected} == expected


def test_previous_bubbles_skip_cards_short_lines_old_turns_and_keep_three_turns():
    rows = [_row("u0", "user", "在吗", 3000), _row("old", "assistant", "这是一天多以前说的长句子", 2000)]
    for i in range(4):
        rows += [_row(f"u{i}x", "user", f"第{i}句", 40 - i * 5),
                 _row(f"a{i}", "assistant", f"第{i}轮的回复内容足够长", 39 - i * 5),
                 _row(f"c{i}", "assistant", "活动卡片：西湖", 39 - i * 5, component_card={"type": "offline_activity"}),
                 _row(f"s{i}", "assistant", "嗯嗯", 39 - i * 5)]
    rows.append(_row("u1", "user", "好", 1))
    previous = semantic.previous_bubbles(rows, {"u1"}, now=NOW)
    assert previous == ["第1轮的回复内容足够长", "第2轮的回复内容足够长", "第3轮的回复内容足够长"]


def test_previous_bubbles_window_naive_times_and_non_dialogue_rows():
    naive = (NOW - timedelta(minutes=10)).replace(tzinfo=None).isoformat()
    rows = [
        _row("u0", "user", "早", 3000),
        _row("a0", "assistant", "一天多以前那一轮的回复内容", 2999),  # 在最近三轮里, 但超过 24 小时
        _row("u1", "user", "   ", 20),  # 空用户行不算轮次边界
        {"id": "sys", "role": "system", "content": "系统提示", "metadata": None, "createdAt": naive},
        {"id": "a1", "role": "assistant", "content": "这是没有时区的时间写的回复", "metadata": None,
         "createdAt": naive},
        _row("u2", "user", "嗯", 1),
    ]
    assert semantic.previous_bubbles(rows, {"u2"}, now=NOW) == ["这是没有时区的时间写的回复"]


async def test_without_a_dashscope_key_it_falls_back_to_the_local_embedding(monkeypatch):
    from app.config import settings
    from app.services.memory.storage import embedding

    calls = []

    async def fake_generate(text):
        calls.append(text)
        return [0.5, 0.5]

    monkeypatch.undo()  # 撤掉 autouse 的替身, 测真实的 _embed_texts
    monkeypatch.setattr(settings, "dashscope_api_key", "")
    monkeypatch.setattr(embedding, "generate_embedding", fake_generate)
    assert await semantic._embed_texts(["甲句子", "乙句子"]) == [[0.5, 0.5], [0.5, 0.5]]
    assert calls == ["甲句子", "乙句子"]


async def test_cloud_embeddings_batch_misses_and_cache_apart_from_memory_vectors(monkeypatch):
    from app.config import settings
    from app.services.runtime import cache

    store = {(semantic._CACHE_NAMESPACE, "旧句子"): [9.0]}
    requests, writes = [], []

    async def fake_get(namespace, identifier):
        return store.get((namespace, identifier))

    async def fake_set(namespace, identifier, value, ttl=0):
        writes.append((namespace, identifier, ttl))
        store[(namespace, identifier)] = value

    async def fake_request(texts):
        requests.append(list(texts))
        return [[float(len(t))] for t in texts]

    monkeypatch.undo()
    monkeypatch.setattr(settings, "dashscope_api_key", "test-key")
    monkeypatch.setattr(cache, "cache_get", fake_get)
    monkeypatch.setattr(cache, "cache_set", fake_set)
    monkeypatch.setattr(semantic, "_request", fake_request)
    texts = ["旧句子", *(f"新句子{i:02d}" for i in range(11))]
    vectors = await semantic._embed_texts(texts)
    assert vectors[0] == [9.0] and vectors[1:] == [[5.0]] * 11
    # 只算没缓存的, 每次请求不超过 10 句
    assert [len(r) for r in requests] == [10, 1] and "旧句子" not in sum(requests, [])
    # 单独的缓存名字空间: 和记忆检索的本地向量 ("emb") 分开
    assert semantic._CACHE_NAMESPACE == "emb:text-embedding-v4"
    assert {w[0] for w in writes} == {"emb:text-embedding-v4"} and len(writes) == 11
    assert {w[2] for w in writes} == {semantic._CACHE_TTL_S}
    requests.clear()
    assert await semantic._embed_texts(texts) == vectors and requests == []


async def test_cache_outage_still_embeds_and_request_errors_propagate(monkeypatch):
    from app.config import settings
    from app.services.runtime import cache

    async def down(*args, **kwargs):
        raise ConnectionError("redis down")

    async def fake_request(texts):
        return [[1.0] for _ in texts]

    monkeypatch.undo()
    monkeypatch.setattr(settings, "dashscope_api_key", "test-key")
    monkeypatch.setattr(cache, "cache_get", down)
    monkeypatch.setattr(cache, "cache_set", down)
    monkeypatch.setattr(semantic, "_request", fake_request)
    assert await semantic._embed_texts(["一句话就好"]) == [[1.0]]

    async def boom(texts):
        raise TimeoutError

    monkeypatch.setattr(semantic, "_request", boom)
    # 线上请求超时 5s 远晚于 0.5s 的等待, apply 先记 timeout; 0.5s 内就抛的才记 error
    with pytest.raises(TimeoutError):
        await semantic._embed_texts(["另一句话"])


async def test_one_failed_batch_still_caches_the_batches_that_finished(monkeypatch):
    from app.config import settings
    from app.services.runtime import cache

    store = {}

    async def fake_get(namespace, identifier):
        return store.get((namespace, identifier))

    async def fake_set(namespace, identifier, value, ttl=0):
        store[(namespace, identifier)] = value

    async def half_down(texts):
        if len(texts) == 1:
            raise TimeoutError
        return [[1.0] for _ in texts]

    monkeypatch.undo()
    monkeypatch.setattr(settings, "dashscope_api_key", "test-key")
    monkeypatch.setattr(cache, "cache_get", fake_get)
    monkeypatch.setattr(cache, "cache_set", fake_set)
    monkeypatch.setattr(semantic, "_request", half_down)
    texts = [f"新句子{i:02d}" for i in range(11)]
    with pytest.raises(TimeoutError):  # 这一轮仍放行 (线上请求超时晚于等待, 记 timeout)
        await semantic._embed_texts(texts)
    assert sorted(i for _, i in store) == texts[:10]


async def test_request_maps_by_index_records_usage_and_rejects_short_answers(monkeypatch):
    from app.services.llm import usage_tracker

    calls, usage = [], []

    def item(index, value):
        return SimpleNamespace(index=index, embedding=[value])

    answers = [[item(1, 2.0), item(0, 1.0)], [item(0, 1.0)]]

    class Embeddings:
        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(data=answers.pop(0), usage=SimpleNamespace(total_tokens=7))

    monkeypatch.setattr(semantic, "_client", lambda: SimpleNamespace(embeddings=Embeddings()))
    monkeypatch.setattr(usage_tracker, "record", lambda *args: usage.append(args))
    assert await semantic._request(["甲", "乙"]) == [[1.0], [2.0]]
    assert calls[0] == {"model": "text-embedding-v4", "input": ["甲", "乙"], "dimensions": 1024}
    assert usage == [("dashscope/text-embedding-v4", 7, 0)]
    with pytest.raises(ValueError):
        await semantic._request(["甲", "乙"])


def test_client_never_retries_and_has_a_short_timeout(monkeypatch):
    from app.config import settings

    semantic._client.cache_clear()
    monkeypatch.setattr(settings, "dashscope_api_key", "test-key")
    try:
        client = semantic._client()
        assert client.max_retries == 0 and client.timeout == semantic._REQUEST_TIMEOUT_S
    finally:
        semantic._client.cache_clear()
