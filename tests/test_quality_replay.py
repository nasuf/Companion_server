"""Run a real renderer in a network-denied child, fake only parent transport."""

import pytest
from app.services.quality.replay import replay_turn
from app.services.quality import transport
from app.services.prompting.registry import PROMPT_DEFINITIONS


@pytest.fixture(autouse=True)
def measure_real_child_when_requested(monkeypatch):
    """Qualification measures the child too; production never loads coverage."""
    import os
    from app.services.quality import replay

    directory = os.environ.get("QUALITY_REPLAY_COVERAGE_DIR")
    if not directory:
        return
    from pathlib import Path

    target = Path(directory).resolve()
    target.mkdir(parents=True, exist_ok=True)
    spawn = replay.asyncio.create_subprocess_exec

    async def measured(*args, **kwargs):
        if args[1:] == ("-m", "evals.quality.child"):
            args = (
                args[0],
                "-m",
                "coverage",
                "run",
                "--branch",
                "--parallel-mode",
                "--source=evals.quality",
                "--data-file=" + str(target / ".coverage"),
                *args[1:],
            )
        return await spawn(*args, **kwargs)

    monkeypatch.setattr(replay.asyncio, "create_subprocess_exec", measured)


@pytest.mark.parametrize(
    "route",
    [
        "main",
        "tier",
        "current_state",
        "boundary",
        "memory_extraction",
        "persona_grounding",
        "web_search",
    ],
)
async def test_renderer_subprocess_does_not_need_business_database(monkeypatch, route):
    calls = []

    async def fake(job, provider, model, messages, **kwargs):
        calls.append((provider, model))
        text = (
            '{"pass":true,"reason":"合成验证"}'
            if kwargs.get("json_mode")
            else "我在家整理陶艺工作台呢。"
        )
        # Temporal checks, if triggered, still use the same budgeted seam.
        if "temporal" in str(messages).lower():
            text = (
                '{"pass":true,"reason":"合成验证"}' if kwargs.get("json_mode") else text
            )
        if route == "memory_extraction":
            text = '{"memories":[{"summary":"用户喜欢乌龙茶","main_category":"偏好边界","sub_category":"饮食喜好","importance":0.7}],"entities":[],"topics":[],"preferences":[]}'
        if route == "persona_grounding":
            text = '{"verdicts":[{"index":0,"allowed":false}]}'
        return text, {"input": 10, "output": 10, "cached_input": 0, "cost_cny": 0.0001}

    monkeypatch.setattr(transport, "complete", fake)
    prompts = [
        {"key": p.key, "content": p.default_text, "is_enabled": p.default_enabled}
        for p in PROMPT_DEFINITIONS
    ]
    case = dict(
        id="isolation-smoke",
        now="2026-10-29T04:00:00Z",
        gap=120,
        history=[],
        memory=False,
        route=route,
        message="你在做什么",
        criterion="回答当前活动，不杜撰用户经历。",
    )
    if route == "boundary":
        from dataclasses import asdict
        from evals.boundary_reply.cases import CASES

        case["boundary_turn"] = asdict(CASES[0].turns[0])
    elif route == "memory_extraction":
        from evals.quality.corpus import load

        case = next(c for c in load() if c["route"] == route)
    elif route == "persona_grounding":
        case["grounding"] = {"city": "杭州", "text": "我在镇江", "allowed": False}
    result = await replay_turn(
        {}, case, prompts, ["ark", "doubao-seed-2-0-lite-260228"]
    )
    assert calls and type(result["judge"]["pass"]) is bool


@pytest.mark.parametrize(
    "frame",
    [
        b'{"type":"call","provider":"untrusted","model":"x"}\n',
        b'{"type":"error","error_type":"render_failed","frames":[]}\n',
        b'{"type":"call","provider":"ark","model":"approved","operation":"web_search"}\n',
        b'{"type":"unsupported"}\n',
        b"not-json\n",
        b"",
    ],
)
async def test_invalid_child_frames_never_spend_and_always_reap(monkeypatch, frame):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.services.quality import replay

    class Child:
        returncode = None

        def __init__(self):
            self.stdin = SimpleNamespace(write=lambda _: None, drain=AsyncMock())
            self.stdout = SimpleNamespace(readline=AsyncMock(return_value=frame))

        def terminate(self):
            self.returncode = -15

        async def wait(self):
            return self.returncode

    child = Child()

    async def spawn(*args, **kwargs):
        assert not any("KEY" in k or "TOKEN" in k for k in kwargs["env"])
        assert "quality_no_database" in kwargs["env"]["DATABASE_URL"]
        return child

    monkeypatch.setattr(replay.asyncio, "create_subprocess_exec", spawn)
    paid = AsyncMock()
    monkeypatch.setattr(transport, "complete", paid)
    with pytest.raises((ValueError, RuntimeError)):
        await replay.replay_turn({}, {"route": "main"}, [], ["ark", "approved"])
    paid.assert_not_awaited()
    assert child.returncode == -15


async def test_oversized_initial_frame_never_calls_provider_and_reaps_child(
    monkeypatch,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.services.quality import replay

    child = SimpleNamespace(
        returncode=None,
        stdin=SimpleNamespace(write=lambda _: None, drain=AsyncMock()),
        wait=AsyncMock(),
    )

    def terminate():
        child.returncode = -15

    child.terminate = terminate
    monkeypatch.setattr(
        replay.asyncio, "create_subprocess_exec", AsyncMock(return_value=child)
    )
    paid = AsyncMock()
    monkeypatch.setattr(transport, "complete", paid)
    with pytest.raises(ValueError, match="frame_too_large"):
        await replay.replay_turn(
            {},
            {"route": "main", "message": "x" * replay.MAX_FRAME},
            [],
            ["ark", "approved"],
        )
    paid.assert_not_awaited()
    assert child.returncode == -15


async def test_cancelling_replay_reaps_child(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.services.quality import replay

    waiting = asyncio.Event()

    async def read():
        waiting.set()
        await asyncio.Event().wait()

    child = SimpleNamespace(
        returncode=None,
        stdin=SimpleNamespace(write=lambda _: None, drain=AsyncMock()),
        stdout=SimpleNamespace(readline=read),
        wait=AsyncMock(return_value=-15),
    )

    def terminate():
        child.returncode = -15

    child.terminate = terminate
    monkeypatch.setattr(
        replay.asyncio, "create_subprocess_exec", AsyncMock(return_value=child)
    )
    task = asyncio.create_task(
        replay.replay_turn({}, {"route": "main"}, [], ["ark", "approved"])
    )
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert child.returncode == -15


async def test_real_renderer_uses_pinned_context_window(monkeypatch):
    rendered = []

    async def fake(job, provider, model, messages, **kwargs):
        if provider == "ark":
            rendered.append(str(messages))
        text = (
            '{"pass":true,"reason":"合成验证"}'
            if kwargs.get("json_mode")
            else "那就慢慢整理吧。"
        )
        return text, dict(input=10, output=10, cached_input=0, cost_cny=0.0001)

    monkeypatch.setattr(transport, "complete", fake)
    prompts = [
        dict(key=p.key, content=p.default_text, is_enabled=p.default_enabled)
        for p in PROMPT_DEFINITIONS
    ]
    history = []
    for i in range(8):
        history += [
            ["user", f"今天我准备整理第{i}号工具箱。"],
            ["assistant", f"第{i}号整理完就歇会儿吧。"],
        ]
    case = dict(
        id="pinned-window",
        now="2026-10-29T04:00:00Z",
        gap=120,
        history=history,
        memory=False,
        route="tier",
        message="现在我打算继续收拾啦。",
        criterion="回应最新消息。",
    )
    for rounds in (1, 8):
        await replay_turn(
            dict(snapshot=dict(context_policy=dict(rounds=rounds))),
            case,
            prompts,
            ["ark", "doubao-seed-character-260628"],
        )
    assert len(rendered) == 2
    assert "第0号" not in rendered[0] and "第0号" in rendered[1]
    assert "第7号" in rendered[0] and "第7号" in rendered[1]


async def test_temporal_dialogue_replay_renders_statements_and_case_judge(monkeypatch):
    from evals.quality.corpus import load, TEMPORAL_DIALOGUE_JUDGING

    seen = []

    async def fake(job, provider, model, messages, **kwargs):
        seen.append((kwargs.get("json_mode"), str(messages)))
        text = '{"pass":true,"reason":"合成验证"}' if kwargs.get("json_mode") else "嗯，我记得。"
        return text, {"input": 10, "output": 10, "cached_input": 0, "cost_cny": 0.0001}

    monkeypatch.setattr(transport, "complete", fake)
    prompts = [
        {"key": p.key, "content": p.default_text, "is_enabled": p.default_enabled}
        for p in PROMPT_DEFINITIONS
    ]
    from datetime import datetime, timedelta

    def stale(c):
        now = datetime.fromisoformat(c["now"])
        return all(now - datetime.fromisoformat(m["createdAt"]) > timedelta(hours=3)
                   for m in c["history_rows"])

    # Only the injected memory can carry these statements into the reply prompt.
    case = next(
        c for c in load()
        if c["suite"] == "temporal_dialogue" and c["category"] != "gap" and stale(c)
        and c["memories"] and c["memories"][0]["id"].startswith("statement-")
    )
    result = await replay_turn({}, case, prompts, ["ark", "doubao-seed-2-0-lite-260228"])
    assert result["judge"]["pass"] is True
    statement = case["memories"][0]["content"]
    assert any(not judged and statement in text for judged, text in seen)
    assert any(judged and TEMPORAL_DIALOGUE_JUDGING[:40] in text for judged, text in seen)


@pytest.mark.parametrize(
    "code, expected",
    [("invalid_grounding_judgement", "invalid_grounding_judgement"), ("free text 原文", None), (None, None)],
)
async def test_renderer_error_keeps_only_identifier_codes(monkeypatch, code, expected):
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.services.quality import replay

    frame = json.dumps({"type": "error", "error_type": "ValueError", "code": code, "frames": []}).encode() + b"\n"

    class Child:
        returncode = None
        stdin = SimpleNamespace(write=lambda _: None, drain=AsyncMock())
        stdout = SimpleNamespace(readline=AsyncMock(return_value=frame))

        def terminate(self):
            self.returncode = -15

        async def wait(self):
            return self.returncode

    async def spawn(*args, **kwargs):
        return Child()

    monkeypatch.setattr(replay.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(replay.RendererError) as caught:
        await replay.replay_turn({}, {"route": "main"}, [], ["ark", "approved"])
    assert caught.value.code == expected
    assert caught.value.diagnostic["code"] == expected


@pytest.mark.parametrize("text", ['{"verdicts":"bad"}', '{"verdicts":[{"index":0}]}', "not json", "{}"])
async def test_malformed_grounding_verdict_reaches_parent_as_retryable_code(monkeypatch, text):
    """2026-11-20 nightly: one malformed judge reply left a critical case unjudged
    and the whole gate incomplete. It must surface as the retryable code."""
    from app.services.quality import regression, replay

    async def fake(job, provider, model, messages, **kwargs):
        return text, {"input": 10, "output": 10, "cached_input": 0, "cost_cny": 0.0001}

    monkeypatch.setattr(transport, "complete", fake)
    prompts = [
        {"key": p.key, "content": p.default_text, "is_enabled": p.default_enabled}
        for p in PROMPT_DEFINITIONS
    ]
    case = dict(id="grounding-malformed", now="2026-10-29T04:00:00Z", gap=120, history=[],
                memory=False, route="persona_grounding", message="你在哪", criterion="c",
                grounding={"city": "杭州", "text": "我在镇江", "allowed": False})
    with pytest.raises(replay.RendererError) as caught:
        await replay_turn({}, case, prompts, ["ark", "doubao-seed-2-0-lite-260228"])
    assert caught.value.code == "invalid_grounding_judgement"
    assert regression.is_transient(caught.value)


@pytest.mark.parametrize(
    "replies,attempts,verdict",
    [
        (['{"voice_consistent": false, "persona_match": true}'], 1, False),
        (["不是JSON", '{"voice_consistent": true, "persona_match": true}'], 2, True),
        (["坏", "{}", "还是坏"], 3, None),
        (["null", "[true]", '{"voice_consistent": true, "persona_match": false}'], 3, True),
    ],
)
def test_unparseable_style_verdict_is_retried_before_it_counts_as_unjudged(
    monkeypatch, replies, attempts, verdict
):
    from evals.quality import child
    from evals.persona_drift.judge import parse_verdict

    sent = iter(replies)
    monkeypatch.setattr(child, "call", lambda *a, **k: {"text": next(sent)})
    got, used = child._style_verdict("prompt", parse_verdict)
    assert used == attempts
    assert (None if got is None else got["voice_consistent"]) is verdict


@pytest.mark.parametrize(
    "probe,style_replies,expected",
    [
        ("style", ["坏", "{}", "null"], dict(pass_=None, attempts=3, reason="invalid_model_judgement")),
        ("style", ["坏", '{"voice_consistent": true, "persona_match": true}'],
         dict(pass_=True, attempts=2, reason=None)),
        ("filler", [], dict(pass_=True, attempts=None, reason=None)),
    ],
)
async def test_style_probe_through_the_child_records_attempts_and_reason(
    monkeypatch, probe, style_replies, expected
):
    """Wiring in child.run: only style probes carry judge_attempts, and an exhausted
    retry names invalid_model_judgement so the nightly report can say why."""
    style = iter(style_replies)
    style_calls = []

    async def fake(job, provider, model, messages, **kwargs):
        if kwargs.get("json_mode") and "人设语气有没有漂移" in str(messages):
            style_calls.append(model)
            text = next(style)
        elif kwargs.get("json_mode"):
            text = '{"pass":true,"reason":"合成验证"}'
        else:
            text = "我在工作室捏泥巴呢，手上全是泥。"
        return text, {"input": 10, "output": 10, "cached_input": 0, "cost_cny": 0.0001}

    monkeypatch.setattr(transport, "complete", fake)
    prompts = [
        {"key": p.key, "content": p.default_text, "is_enabled": p.default_enabled}
        for p in PROMPT_DEFINITIONS
    ]
    case = dict(
        id="persona_drift:style-wiring", suite="persona_drift", now="2026-10-29T04:00:00Z",
        gap=120, memory=False, route="main", critical=True,
        history=[["user", "你平时都干嘛"], ["assistant", "捏泥巴呀，今天又烧坏一个杯子哈哈"]],
        message="你平时都干嘛", criterion="保持初始人设语气。", persona_probe=probe,
    )
    result = await replay_turn({}, case, prompts, ["ark", "doubao-seed-2-0-lite-260228"])
    judge = result["judge"]
    assert judge["pass"] is expected["pass_"]
    assert judge.get("judge_attempts") == expected["attempts"]
    assert judge.get("reason") == expected["reason"]
    assert len(style_calls) == len(style_replies)
