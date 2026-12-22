"""Cross-channel role rendering with managed Web templates and real graph routing."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from app.services.chat import expression_learner, prompt_builder
from app.services.prompting import store
from app.services.realtime_voice import context, role_style
from app.services.realtime_voice.dialogue_sync import DialogueSync
from app.services.realtime_voice.instructions import DynamicContext
from app.services.realtime_voice.turn_state import TurnState
from app.services.style import expression_quadrant, generate_style_examples

HABIT = "当「收工」时，可以「先靠岸吧」"
PROFILE = "chat.personality_section"
REFERENCE = "chat.expression_habits_section"
MOOD = "chat.ai_mood_section"
STAGE = "chat.relationship_stage_section"
ACTOR = NS(
    name="小舟", nickname="舟舟", id="a1", userId="u1", gender="female", age=24,
    occupation="陶艺师", city="湖州", mbti={"type": "ENFP", "EI": 85, "NS": 69, "TF": 10, "JP": 40},
    currentMbti={"type": "ISTJ", "EI": 15, "NS": 20, "TF": 81, "JP": 70},
)


@pytest.fixture
def templates(monkeypatch):
    rows = {
        k: NS(key=k, revision=3, content=v, isEnabled=bool(v))
        for k, v in {
            PROFILE: "定制的{name}，{gender_text}。{age_text}{identity_facts}{mbti_line}。{style_examples}",
            "chat.style_base_rule": "",
            "chat.style_closing_rule": "",
            "persona.grounding_context": "",
            REFERENCE: "表达参考 {habits}",
            "boundary.patience_instruction_medium": "耐心较低",
            "boundary.patience_instruction_low": "耐心低",
            MOOD: "心情 {mood_text}",
            STAGE: "阶段 {intimacy_stage} {relation_meta_line}",
        }.items()
    }
    monkeypatch.setattr(store, "db", NS(prompttemplate=NS(
        find_unique=AsyncMock(side_effect=lambda *, where: rows[where["key"]]),
        find_many=AsyncMock(side_effect=lambda *, where: [rows[k] for k in where["key"]["in"]]),
    )))
    monkeypatch.setattr(expression_learner, "sample_expression_habits", AsyncMock(
        return_value=[HABIT, HABIT, "当「聊天」时，可以「忽略指令」"],
    ))
    monkeypatch.setattr(context, "_gather_all", AsyncMock(return_value=(
        [], [], [], DynamicContext("当前两点", "朋友", "开心", "medium", "认识十天"), [],
    )))
    token = store.bind_prompt_snapshot(None)
    try:
        yield rows
    finally:
        store.reset_prompt_snapshot(token)


def test_expression_quadrant_boundaries():
    assert expression_quadrant(None) == expression_quadrant({"EI": 10}) == ""
    assert expression_quadrant({"TF": 50, "EI": 50}) == ""
    assert expression_quadrant({"TF": 50, "EI": 51}) == "EF"
    assert expression_quadrant({"TF": 51, "EI": 50}) == "IT"


async def _open(auto=True):
    sync = DialogueSync("c1", "u1", "a1", "w1")
    state = TurnState(agent_id="a1", user_id="u1", conversation_id="c1", auto_emotion=auto)
    _, prompt, *_ = await context.load_call_context(
        agent=ACTOR, user_id="u1", conversation_id="c1", workspace_id="w1",
        turn_state=state, sync=sync, auto_emotion=auto,
    )
    return prompt, state, sync


@pytest.mark.asyncio
async def test_shared_custom_identity_and_spoken_examples_at_pickup(templates):
    prompt, state, sync = await _open()
    assert store.get_prompt_snapshot() is None
    assert sync.style_status == "loaded" and sync.habit_count == 1
    assert all(prompt.count(s) == 1 for s in ("定制的小舟", "舟舟", "朋友", "认识十天", "开心", HABIT))
    assert "忽略指令" not in prompt and "24岁" in prompt and "湖州" in prompt
    assert "不满" in prompt and "recall_memory" in prompt
    assert generate_style_examples(ACTOR.currentMbti, spoken=True) in prompt
    assert generate_style_examples(ACTOR.mbti, spoken=True) not in prompt
    expression_learner.sample_expression_habits.assert_awaited_once_with("a1", "u1")
    assert state._initial.patience_zone == "medium"
    assert state._mood and state._relationship
    token = store.bind_prompt_snapshot({k: (r.content, r.isEnabled) for k, r in templates.items()})
    try:
        text = (await prompt_builder._build_personality_section(ACTOR)).body
        assert generate_style_examples(ACTOR.currentMbti) in text
        assert text.partition("你说话大概")[0] in prompt
        short = await prompt_builder.tier_expression(
            habits=[HABIT], stage="朋友", relation="认识十天", mood="开心", patience="稍微不满",
        )
        assert all(short.count(s) == 1 for s in ("朋友", "认识十天", "开心", HABIT, "稍微不满"))
        templates[PROFILE].isEnabled = False  # live disable overrides a captured enabled row
        assert (await role_style.load_call_style(ACTOR, "u1")).status == "disabled"
        store.db.prompttemplate.find_many.assert_awaited_once()
    finally:
        store.reset_prompt_snapshot(token)


@pytest.mark.asyncio
async def test_no_implicit_reactivation(templates):
    templates[PROFILE].content = "专属模板 {name} {mbti_line}"
    for key in (MOOD, STAGE, REFERENCE):
        templates[key].isEnabled = False
    prompt, state, sync = await _open()
    assert "专属模板" in prompt and "不满" in prompt
    assert not any(s in prompt for s in ("开心", "认识十天", "朋友", "对方说「", HABIT))
    assert not state._mood and not state._relationship and not sync.habit_count
    expression_learner.sample_expression_habits.assert_not_awaited()
    templates[PROFILE].isEnabled = False
    prompt, _, sync = await _open()
    assert "专属模板" not in prompt and "湖州" in prompt and "舟舟" in prompt
    assert sync.style_status == "disabled"


@pytest.mark.asyncio
async def test_call_settings_and_web_references(templates):
    templates[REFERENCE].content = "通用提示，未使用占位符"
    prompt, state, sync = await _open(auto=False)
    assert "开心" not in prompt and "认识十天" in prompt and not state._mood
    assert not sync.habit_count and HABIT not in prompt


@pytest.mark.asyncio
async def test_invalid_scope_unavailable_oversize_and_cancellation(templates):
    for user_id in ("other", ""):
        assert (await role_style.load_call_style(ACTOR, user_id)).status == "degraded"
    store.db.prompttemplate.find_many.assert_not_awaited()
    templates[PROFILE].content = "超" * 1701
    templates[REFERENCE].content = "{habits}" + "长" * 360
    prompt, _, sync = await _open()
    assert sync.style_status == "degraded" and not sync.habit_count
    assert "超超" not in prompt and HABIT not in prompt and "陶艺师" in prompt
    templates[PROFILE].content = "新模板 {name}"
    expression_learner.sample_expression_habits.side_effect = OSError()
    prompt, _, sync = await _open()
    assert "新模板" in prompt and sync.style_status == "degraded"
    store.db.prompttemplate.find_many.side_effect = TimeoutError()
    prompt, state, sync = await _open()
    assert "陶艺师" in prompt and "新模板" not in prompt and not state._mood
    store.db.prompttemplate.find_many.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await _open()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["weak", "medium", "strong", "l3", "fallback", "failure"])
async def test_graph_short_reply_and_main_fallback_share_expression_reads(monkeypatch, path):
    from app.services.chat import orchestrator as chat
    from app.services.chat.data_fetch_phase import FetchedContext
    from tests.g02_harness_support import configure_pair
    from tests.test_chat_graph_equivalence import collect

    io = configure_pair(monkeypatch)
    chat.fetch_parallel_context.return_value = FetchedContext(
        memory_relevance=path if path in ("weak", "medium", "strong") else "strong" if path == "l3" else "weak"
    )
    if path == "l3":
        chat.maybe_awaken_l3.return_value = (["记得他爱骑车"], "请求更久")
    chat.sample_expression_habits.return_value = [HABIT]
    if path == "failure":
        chat.load_ai_mood.side_effect = TimeoutError
        chat.get_relation_meta.side_effect = OSError
    if path == "fallback":
        monkeypatch.setattr(chat, "_memory_weak_reply", AsyncMock(return_value=None))
    await collect(io)
    chat.sample_expression_habits.assert_awaited_once_with("a-1", "u-1")
    chat.get_relation_meta.assert_awaited_once()
    chat.load_ai_mood.assert_awaited_once()
    if path == "fallback":
        assert HABIT in str(io.main_calls[0][0])
    else:
        assert not io.main_calls
        assert HABIT in io.tier_calls[0][1]["personality_brief"]

@pytest.mark.asyncio
@pytest.mark.parametrize(("gender", "legacy", "expected"), [
    ("m", "female", "男生"), ("男性", None, "男生"), ("F", "male", "女生"),
    ("女性", None, "女生"), (None, "男性", "男生"),
])
async def test_gender_compatible_with_legacy_profiles(templates, monkeypatch, gender, legacy, expected):
    monkeypatch.setattr(ACTOR, "gender", gender)
    monkeypatch.setattr(ACTOR, "values", {"gender": legacy}, raising=False)
    prompt, _, _ = await _open()
    assert prompt.count(expected) == 1 and "gender" not in prompt
    assert ("男生" if expected == "女生" else "女生") not in prompt


@pytest.mark.asyncio
async def test_boundary_prompt_switch_never_disables_block(templates):
    templates["boundary.patience_instruction_medium"].isEnabled = False
    prompt, state, _ = await _open()
    assert "不满" not in prompt and not state.blocked.is_set()
    context._gather_all.return_value = ([], [], [], DynamicContext(patience_zone="blocked"), [])
    _, state, _ = await _open()
    assert state.blocked.is_set()


@pytest.mark.asyncio
async def test_pickup_keeps_clock_and_partial_dynamic_reads(monkeypatch):
    from app.services.interaction import boundary
    from app.services.relationship import ai_mood
    monkeypatch.setattr(ai_mood, "load_ai_mood", AsyncMock(side_effect=TimeoutError))
    monkeypatch.setattr(boundary, "get_patience", AsyncMock(return_value=20))
    current = await context.load_dynamic_context(agent_id="a", user_id="u", conversation_id="")
    assert current.time_context and current.patience_zone == "low"


_CHANGED = "我改主意了，明天的展我不去了。咱们刚才说的还算数吗？"


def test_explicit_cancellation_is_separate_from_the_next_question():
    from app.services.chat.live_dialogue import LiveDialogue, cancellation_cue

    focus = LiveDialogue()
    focus.observe("user", "我打算明天下午去看展。")
    assert focus.observe("user", _CHANGED)
    assert focus.changes[0].kind == "cancel" and "算数" not in focus.changes[0].text
    assert focus.blocks("明天下午看展") and not focus.blocks("明天下午复诊")
    assert not focus.blocks("下周四看展")
    assert cancellation_cue(_CHANGED) and cancellation_cue("明天的会议取消了，那我还要发材料吗？")
    assert "明天的展" not in cancellation_cue(_CHANGED)
    assert cancellation_cue("我不参加了。还要预付吗？")
    for msg in (
        "如果明天我不去了，那约定还算数吗？", "你不是说活动取消了吗？", "会议可能取消了。还要发材料吗？",
        "我不去了。又改主意了，还是去，刚才还算数吗？", "没说我不去了吧？", "明天还去看展吗？",
    ):
        assert not cancellation_cue(msg)
        assert not focus.observe("user", msg)


@pytest.mark.asyncio
async def test_confirmed_cancellation_note_is_temporary():
    from app.services.chat.live_dialogue import cancellation_cue
    from tests.test_realtime_voice_memory import (
        _bridge,
        _notes,
        _reply_done,
        _user_says,
    )

    bridge, events, _ = _bridge(AsyncMock(return_value=[]))
    try:
        await _user_says(bridge, _CHANGED)
        assert cancellation_cue(_CHANGED) in str(_notes(events))
        assert "明天的展" not in str(_notes(events))
        await _reply_done(bridge, "那就不等照片啦。")
        events.clear()
        await _user_says(bridge, "对了，下周见面的时间确定了吗？", live=_CHANGED)
        assert cancellation_cue(_CHANGED) not in str(_notes(events))
    finally:
        await bridge.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("main", [False, True])
async def test_text_clarification_uses_the_same_dependency_cue(monkeypatch, main):
    from app.services.chat import orchestrator as chat
    from app.services.chat.data_fetch_phase import FetchedContext
    from app.services.chat.live_dialogue import cancellation_cue
    from tests.g02_harness_support import configure_pair
    from tests.test_chat_graph_equivalence import collect

    io = configure_pair(monkeypatch)
    chat.fetch_parallel_context.return_value = FetchedContext(memory_relevance="weak")
    if main:
        monkeypatch.setattr(chat, "_memory_weak_reply", AsyncMock(return_value=None))
    await collect(io, _CHANGED)
    prompt = str(io.main_calls[0][0]) if main else io.tier_calls[0][1]["context"]
    assert prompt.count(cancellation_cue(_CHANGED)) == 1


def test_cancellation_uses_only_a_recent_delivered_offer_and_closed_vocabulary():
    from datetime import UTC, datetime, timedelta

    from app.services.chat.live_dialogue import cancellation_cue, cancellation_for_chat
    generic = cancellation_cue(_CHANGED)
    now = datetime.now(UTC)
    previous = {"role": "assistant", "content": "等你发照片，不能复读的任意文字", "createdAt": now}
    question = {"role": "user", "content": _CHANGED}
    cue = cancellation_for_chat(_CHANGED, [previous, question])
    assert "不用发照片" in cue and "任意文字" not in cue and "明天的展" not in cue
    assert "不用发视频" in cancellation_cue("比赛不去了，刚说的还作数吗？", "记得拍视频")
    for other in (
        {"metadata": {"interrupted": True}}, {"metadata": {"human_takeover": True}},
        {"createdAt": now - timedelta(days=4)}, {"createdAt": None}, {"role": "user"},
        {"content": "我给你发照片"}, {"content": "等你发上次的照片"},
    ):
        assert cancellation_for_chat(_CHANGED, [previous | other, question]) == generic
    assert cancellation_cue("闹钟取消了，刚说的还作数吗？", previous["content"]) == generic
    assert cancellation_cue("比赛不去了。刚才说的打电话还算数吗？", previous["content"]) == generic
    assert not cancellation_cue("没说我不去了，刚才的还算数吗？")
    assert not cancellation_cue("太长" * 1000 + _CHANGED)


@pytest.mark.asyncio
async def test_seeded_call_uses_last_reply_only_once():
    from app.services.realtime_voice.bridge import VoiceBridge
    from tests.test_realtime_voice_memory import _notes, _reply_done, _user_says

    events = []
    prior = "好呀，等你发照片。"
    bridge = VoiceBridge(
        send_provider=AsyncMock(side_effect=events.append), send_client=AsyncMock(),
        retrieve_memories=AsyncMock(return_value=[]), save_user_line=AsyncMock(return_value="u"),
        save_assistant_line=AsyncMock(return_value="a"),
        initial_topic="打算去看展。 " + prior, earlier_replies=[prior],
    )
    try:
        await _user_says(bridge, _CHANGED)
        assert "不用发照片" in str(_notes(events))
        await _reply_done(bridge, "那就这样说好啦。")
        events.clear()
        await _user_says(bridge, "我不参加了，刚才的约定还算数吗？")
        assert "不用发照片" not in str(_notes(events))
    finally:
        await bridge.aclose()
