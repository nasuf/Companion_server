"""语义复读检查 (CHAT01.10 A 方案): 换了说法、意思几乎相同的气泡, 发出前删掉。

字面重合度的兜底 (review.drop_restated) 只拦几乎原样的句子。2026-11-04~10 的 7 天观察里
夜间评分判出 189 轮复读, 其中 142 轮是换说法的复述, 运行时只处理了 9 轮。这里比这一轮每条气泡和前三轮 AI 的气泡的向量, 余弦相似度到界值就删。

向量用 DashScope text-embedding-v4 (和夜间复读指标同一个模型), 一轮的句子一次请求算完。
原来用本地 Ollama: 服务器只有 CPU, 一句约 300ms 且多句排队, 2026-11-12~12-02 有 273 次
等不及放行、0 次删除。云端一轮 4 句约 210ms; 同 221 轮回放两个模型判别力相当 (0.9 界值都
拦下 9 条人工确认复读中的 3 条), 换模型只为赶上发出时间。没配 DashScope key 时退回本地向量。
云端向量单独缓存, 不能和记忆检索的本地向量混用 (同为 1024 维, 混了不会报错只会算错)。

界值按生产 938 轮夜间标签校准 (见 policy 里的说明)。为了不拖慢回复: 主回复一生成完就在后台
算向量 (start), 和回复规范化并行; 发出前 (apply) 最多再等 _WAIT_S, 没算完就放行, 不删。

保护规则与字面兜底相同: 不删光; 对方在问 / 让你再说一遍时不删; 删完读不通的不删。
后台开关 + 按用户固定分桶的灰度比例, 默认关闭。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from app.services.chat.reply_repetition.policy import Policy, current
from app.services.chat.reply_repetition.rules import (
    _ASKED_TO_REPEAT,
    _DANGLING_START,
    _QUESTION,
    _USER_QUESTION,
    _key,
)

logger = logging.getLogger(__name__)

PREVIOUS_TURNS = 3
PREVIOUS_WINDOW = timedelta(hours=24)
# 太短的气泡 ("那可不") 向量相似度不稳, 不判
MIN_KEY_CHARS = 6
# 发出前最多再等这么久; 向量在主回复生成后就开始算。云端一轮 4 句 p50 约 210ms、最慢约 320ms
_WAIT_S = 0.5
_TEXT_CHARS = 120
EMBED_MODEL = "text-embedding-v4"
_EMBED_DIMENSIONS = 1024
_EMBED_BATCH = 10  # DashScope 单次上限
_CACHE_NAMESPACE = f"emb:{EMBED_MODEL}"
_CACHE_TTL_S = 1800
# 超时的请求在后台继续跑 (结果进缓存), 不能无限挂着; 不重试, 失败就放行
_REQUEST_TIMEOUT_S = 5.0


@lru_cache(maxsize=1)
def _client():
    from openai import AsyncOpenAI

    from app.config import settings

    return AsyncOpenAI(api_key=settings.dashscope_api_key, base_url=settings.dashscope_base_url,
                       timeout=_REQUEST_TIMEOUT_S, max_retries=0)


async def _request(texts: list[str]) -> list[list[float]]:
    from app.services.llm import usage_tracker

    result = await asyncio.wait_for(
        _client().embeddings.create(model=EMBED_MODEL, input=texts, dimensions=_EMBED_DIMENSIONS),
        timeout=_REQUEST_TIMEOUT_S)
    # 超时放行的那批完成时这一轮的用量可能已落库, 这部分 token 会少记 (只影响统计)
    usage_tracker.record(f"dashscope/{EMBED_MODEL}", result.usage.total_tokens, 0)
    data = sorted(result.data, key=lambda item: item.index)
    if len(data) != len(texts):
        raise ValueError(f"embedding count mismatch: {len(data)} != {len(texts)}")
    return [item.embedding for item in data]


async def _cached(texts: list[str]) -> list[list[float] | None]:
    from app.services.runtime.cache import cache_get

    try:
        found = await asyncio.gather(*(cache_get(_CACHE_NAMESPACE, t) for t in texts))
    except Exception:  # Redis 不可用: 当作都没缓存
        return [None] * len(texts)
    return [v if isinstance(v, list) else None for v in found]


async def _remember(vectors: dict[str, list[float]]) -> None:
    from app.services.runtime.cache import cache_set

    try:
        await asyncio.gather(*(cache_set(_CACHE_NAMESPACE, t, v, ttl=_CACHE_TTL_S) for t, v in vectors.items()))
    except Exception:
        pass


async def _embed_texts(texts: list[str]) -> list[list[float]]:
    from app.config import settings

    if not settings.dashscope_api_key:
        from app.services.memory.storage.embedding import generate_embedding

        return list(await asyncio.gather(*(generate_embedding(t) for t in texts)))
    cached = await _cached(texts)
    missing = [t for t, v in zip(texts, cached) if v is None]
    fresh: dict[str, list[float]] = {}
    if missing:
        batches = [missing[i:i + _EMBED_BATCH] for i in range(0, len(missing), _EMBED_BATCH)]
        results = await asyncio.gather(*(_request(b) for b in batches), return_exceptions=True)
        failed = [r for r in results if isinstance(r, BaseException)]
        for batch, vectors in zip(batches, results):
            if not isinstance(vectors, BaseException):
                fresh.update(zip(batch, vectors))
        # 一批失败这一轮照样放行, 但已算好的批次先进缓存, 下一轮不用重算
        await _remember(fresh)
        if failed:
            raise failed[0]
    return [v if v is not None else fresh[t] for t, v in zip(texts, cached)]


def in_rollout(user_id: str | None, pct: int) -> bool:
    """按用户固定分桶: 同一个用户始终在或不在灰度里。"""
    if pct <= 0 or not user_id:
        return False
    if pct >= 100:
        return True
    return int(hashlib.sha256(user_id.encode()).hexdigest()[:8], 16) % 100 < pct


def _created(message: dict) -> datetime | None:
    from app.services.chat.message_utils import _parse_message_created_at

    value = _parse_message_created_at(message.get("createdAt"))
    if value is not None and value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def _is_system_line(message: dict) -> bool:
    meta = message.get("metadata")
    return isinstance(meta, dict) and bool(
        meta.get("kind") or meta.get("component_card") or meta.get("offering_received"))


def previous_bubbles(messages: list[dict], current_turn_ids: set[str],
                     now: datetime | None = None) -> list[str]:
    """本轮之前最近三轮 AI 回复的气泡 (24 小时内, 不含程序写的卡片 / 状态行)。"""
    from app.services.chat.message_utils import _same_assistant_turn

    now = now or datetime.now(timezone.utc)
    turns: list[list[dict]] = []
    for message in messages:
        if message.get("id") in (current_turn_ids or set()):
            continue
        if message.get("role") != "assistant":
            if message.get("role") == "user" and str(message.get("content") or "").strip():
                turns.append([])  # 用户行是轮次边界
            continue
        if not str(message.get("content") or "").strip() or _is_system_line(message):
            continue
        if turns and turns[-1] and _same_assistant_turn(turns[-1][-1], message):
            turns[-1].append(message)
        else:
            turns.append([message])
    ai_turns = [t for t in turns if t]
    recent = []
    for turn in ai_turns[-PREVIOUS_TURNS:]:
        at = _created(turn[-1])
        if at is not None and now - at > PREVIOUS_WINDOW:
            continue
        recent.extend(str(m["content"]).strip() for m in turn)
    return [b for b in recent if len(_key(b)) >= MIN_KEY_CHARS]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _record(ctx) -> dict:
    return ctx.response_diagnostics.setdefault("reply_repetition", {}).setdefault("semantic", {})


def _log_late_error(task: asyncio.Task) -> None:
    # 超时放行后才失败的请求 (如一批很快限流、另一批还在跑) 只在这里看得到错误类型
    if not task.cancelled() and task.exception() is not None:
        logger.warning("semantic repetition embedding failed after timeout: %s",
                       type(task.exception()).__name__)


def _skipped(ctx) -> bool:
    # 历史回忆的答案已逐项核对过, 发出前 (normalize_reply) 不再查复读; 这里不起任务,
    # 否则向量照算 (花钱) 却没人收尾
    return bool(ctx.reply_is_fallback or getattr(ctx, "contradiction_inquiry", None)
                or getattr(ctx, "crisis_care_turn", False)
                or ctx.response_diagnostics.get("historical_recall_required"))


def start(ctx, policy: Policy | None = None) -> None:
    """主回复刚生成完: 判断这一轮要不要查, 要查就在后台开始算向量。"""
    policy = current() if policy is None else policy
    ctx.semantic_repetition_task = None
    if not policy.semantic_enabled:
        return
    record = _record(ctx)
    if not in_rollout(ctx.user_id, policy.semantic_rollout_pct):
        record["status"] = "not_in_rollout"
        return
    if _skipped(ctx):
        record["status"] = "not_applicable"
        return
    user = ctx.user_message or ""
    if _ASKED_TO_REPEAT.search(user) or _USER_QUESTION.search(user):
        record["status"] = "user_asked"
        return
    previous = previous_bubbles(ctx.messages_dicts, ctx.current_turn_ids)
    if not previous:
        record["status"] = "no_previous_turn"
        return
    texts = list(dict.fromkeys([*previous, *(r for r in ctx.replies if len(_key(r)) >= MIN_KEY_CHARS)]))
    ctx.semantic_repetition_previous = previous
    ctx.semantic_repetition_started = asyncio.get_running_loop().time()

    async def embed_all() -> dict[str, list[float]]:
        return dict(zip(texts, await _embed_texts(texts)))

    ctx.semantic_repetition_task = asyncio.ensure_future(embed_all())


async def apply(ctx, policy: Policy | None = None) -> None:
    """发出前: 向量算完了就删掉和前三轮意思几乎相同的气泡; 没算完就放行。"""
    task = getattr(ctx, "semantic_repetition_task", None)
    if task is None:
        return
    policy = current() if policy is None else policy
    record = _record(ctx)
    loop = asyncio.get_running_loop()
    # wait 不取消任务, 也不抛错: 截止那一轮刚好算完的任务算完成, 不会被当成超时
    done, _ = await asyncio.wait({task}, timeout=_WAIT_S)
    if not done:
        # Let it finish in the background: the vectors land in the embedding
        # cache, so next turn's "previous bubbles" are free. Cancelling here
        # meant every turn re-embedded the last turn from scratch.
        task.add_done_callback(_log_late_error)
        record["status"] = "timeout"
        record["elapsed_ms"] = round((loop.time() - ctx.semantic_repetition_started) * 1000)
        return
    try:
        vectors = task.result()
    except Exception as exc:  # 向量服务出错: 放行, 只记下来
        record["status"] = "error"
        record["error"] = type(exc).__name__
        return
    record["elapsed_ms"] = round((loop.time() - ctx.semantic_repetition_started) * 1000)
    previous = [vectors[p] for p in ctx.semantic_repetition_previous if p in vectors]
    lead = list(ctx.continuation_lines or [])
    lead = lead if ctx.replies[: len(lead)] == lead else []
    body = ctx.replies[len(lead):]
    scores = [max((_cosine(vectors[r], p) for p in previous), default=0.0) if r in vectors else 0.0
              for r in body]
    record["max_similarity"] = round(max(scores, default=0.0), 3)
    record["threshold"] = policy.semantic_similarity
    kept = [r for r, score in zip(body, scores) if score < policy.semantic_similarity]
    dropped = [r for r, score in zip(body, scores) if score >= policy.semantic_similarity]
    if not dropped:
        record["status"] = "kept_all"
        return
    if not kept:
        record["status"] = "all_similar"  # 不能发空回复; 整段都像就交给提示段和夜间统计
        return
    if _DANGLING_START.match(kept[0].strip()) or all(_QUESTION.search(r) for r in kept):
        record["status"] = "would_break_reply"
        return
    ctx.replies = [*lead, *kept]
    ctx.reply_emotion_pre = None  # 情绪 / 表情要跟实际发出的文字走
    record["status"] = "dropped"
    record["dropped"] = len(dropped)
    record["dropped_texts"] = [t[:_TEXT_CHARS] for t in dropped[:4]]
