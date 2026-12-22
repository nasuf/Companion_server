"""Per-call delivery hints from a confirmed turn and the text chat's state.

Provider notes are deleted after each response. Compare with the immutable
pickup context, not the previous note. Only send state that differs from
pickup, including an explicit reset when an old boundary subsides.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from app.services.interaction import boundary
from app.services.prompting import store
from app.services.realtime_voice.instructions import DynamicContext, is_small_talk
from app.services.relationship import ai_mood, intimacy, relation_meta
from app.services.relationship.emotion import (
    EMOTION_LABELS,
    NEGATIVE_EMOTIONS,
    POSITIVE_EMOTIONS,
    quick_emotion_estimate,
)
from app.services.speech_output.style import emotion_score

# All I/O starts alongside transcript storage; never spend another full
# retrieval window on state. The caller can impose an even shorter deadline.
_REFRESH_LIMIT = 0.060
_FIELD_LIMIT = 0.040
_MOOD = "chat.ai_mood_section"
_RELATIONSHIP = "chat.relationship_stage_section"
_PATIENCE = {
    "medium": "boundary.patience_instruction_medium",
    "low": "boundary.patience_instruction_low",
}


async def _active_keys(keys: frozenset[str]) -> frozenset[str]:
    # Python Prisma's find_many cannot project columns. This bounded query
    # must not fetch prompt bodies or use the immutable pickup snapshot.
    rows = await store.db.query_raw(
        "SELECT key, is_enabled FROM prompt_templates WHERE key=ANY($1::text[]) LIMIT 4",
        sorted(keys),
    )
    if {row["key"] for row in rows} != keys:
        raise ValueError("incomplete live voice policy")
    return frozenset(row["key"] for row in rows if row["is_enabled"] is True)


def _permitted(state: DynamicContext, keys: frozenset[str], pickup_zone: str) -> DynamicContext:
    zone = state.patience_zone
    # A block is an access decision. A disabled speaking style never lifts it.
    check = pickup_zone if zone == "normal" else zone
    if check in _PATIENCE and _PATIENCE[check] not in keys:
        zone = ""
    return replace(
        state,
        patience_zone=zone,
        ai_mood_text=state.ai_mood_text if _MOOD in keys else "",
        intimacy_stage=state.intimacy_stage if _RELATIONSHIP in keys else "",
        relation_meta_line=state.relation_meta_line if _RELATIONSHIP in keys else "",
    )


@dataclass(frozen=True)
class _Reading:
    state: DynamicContext
    status: str = "state_refreshed"


async def _read(
    *,
    agent_id: str | None,
    user_id: str,
    conversation_id: str,
    auto_emotion: bool,
    relationship: bool,
    timeout: float,
    policy: frozenset[str] | None = None,
    pickup_zone: str = "",
    on_blocked: Callable[[], None] | None = None,
) -> _Reading:
    agent_key = agent_id or ""

    async def stage():
        score = await intimacy.get_topic_intimacy(agent_key, user_id)
        if type(score) not in (int, float) or not 0 <= score <= 100:
            raise ValueError("invalid relationship score")
        return intimacy.get_relationship_stage(score)

    async def patience():
        value = await boundary.get_patience(agent_key, user_id)
        if type(value) is not int or not 0 <= value <= boundary.PATIENCE_MAX:
            raise ValueError("invalid patience")
        zone = boundary.get_patience_zone(value)
        if zone == "blocked" and on_blocked:
            on_blocked()
        return zone

    async def mood():
        value = await ai_mood.load_ai_mood(conversation_id)
        if value and value.get("emotion") not in EMOTION_LABELS:
            raise ValueError("invalid mood")
        return ai_mood.format_ai_mood_text(value)

    async def relation():
        return relation_meta.format_relation_meta_line(await relation_meta.get_relation_meta(conversation_id))

    readers = {}
    if agent_key and user_id:
        readers["patience_zone"] = patience
        if relationship:
            readers["intimacy_stage"] = stage
    if conversation_id:
        if auto_emotion:
            readers["ai_mood_text"] = mood
        if relationship:
            readers["relation_meta_line"] = relation
    if policy:
        readers["active"] = lambda: _active_keys(policy)

    async def bounded(reader):
        async with asyncio.timeout(timeout):
            return await reader()

    values = await asyncio.gather(*(bounded(fn) for fn in readers.values()), return_exceptions=True)
    results = dict(zip(readers, values, strict=True))
    active = results.pop("active", None)
    fields = {key: value for key, value in results.items() if isinstance(value, str)}
    # 'normal' would assert that a previously low patience is now restored.
    fields.setdefault("patience_zone", "")
    if any(isinstance(value, TimeoutError) for value in values):
        status = "state_late"
    elif any(isinstance(value, BaseException) for value in values):
        status = "state_failed"
    else:
        status = "state_refreshed"
    state = DynamicContext(**fields)
    if policy is not None:
        state = _permitted(state, active if isinstance(active, frozenset) else frozenset(), pickup_zone)
    return _Reading(state, status)


async def load_state(
    *,
    agent_id: str | None,
    user_id: str,
    conversation_id: str,
    auto_emotion: bool = True,
    relationship: bool = True,
) -> DynamicContext:
    """Shared pickup read. The caller separately supplies the live clock."""
    result = await _read(
        agent_id=agent_id,
        user_id=user_id,
        conversation_id=conversation_id,
        auto_emotion=auto_emotion,
        relationship=relationship,
        timeout=1.0,
    )
    return result.state


# Prioritise explicit boundaries and negations before generic matching, e.g.
# "没通过" must not sound celebratory and "不开心" contains "开心".
_LISTEN = re.compile(
    r"不(?:想|要|用|需要|必).{0,8}(?:建议|办法|道理|劝|分析|开导|主意|解决|指导)|"
    r"别.{0,6}(?:建议|分析|讲道理|开导|劝|教我|出主意)|只(?:想|要).{0,6}(?:听我|倾诉|说说|吐槽)|听我说就好"
)
_REASSURE = re.compile(
    r"好不好|(?:别|不用|不必|不要|无需|没什么好)(?:再|替我|为我|太)?(?:担心|紧张|害怕|难过)"
)
_ACHIEVEMENT = (
    r"入选|获选|选上|选中|选作|选为|选去|选进|入围|晋级|夺冠|得奖|获奖|中标|"
    r"通过|过关|成功|录取|考上|升职|加薪|中奖|中了奖|拿到.{0,6}(?:奖|offer)"
)
_SETBACK = re.compile(
    r"(?:没(?:有)?|未(?:能)?|没能|并非|不是|没法)(?:被.{0,8}?)?(?:" + _ACHIEVEMENT + r"|拿到|过了?|好消息)|"
    r"落选|落榜|被.{0,8}(?:淘汰|拒绝|婉拒|辞退)|被拒|失败了|没戏了"
)
_CARE = re.compile(
    r"不(?:太)?开心|不高兴|笑不出|笑不起来|失恋|失业|失眠|难受|(?:好|太|特别|有点)累|"
    r"累(?:死|得|到|坏|惨|瘫|透|趴)|筋疲力尽|精疲力竭|疲惫|想你了|陪陪我|抱抱|孤独|"
    r"生病|疼|受伤|去世|撑不住|分手了|辞退|裁员|加班到|才下班"
)
_FRUSTRATED = re.compile(r"抱怨|吐槽|气得|好烦|太烦|烦透|受够|气人|太过分|真无语")
_NEWS = re.compile(
    r"好消息|(?:面试|答辩|考试|申请).{0,4}过了|(?:被.{0,8}|终于|顺利)(?:" + _ACHIEVEMENT + r")|"
    r"(?:" + _ACHIEVEMENT + r")(?:了|啦|！|!|$)|拿到.{0,6}(?:奖|offer)"
)
_HYPOTHETICAL = re.compile(r"要是|如果|万一|希望|会不会|能不能|能否|(?:吗|了没)[?？]?$")
_PLAYFUL = re.compile(r"开玩笑|逗你|笑死|你又欠|嘴真甜|调侃|有点想我|有意思|你猜猜|撒娇|打趣|耍赖|卖萌")


def _scene(text: str) -> str:
    text = "".join(text[-256:].lower().split())
    if _LISTEN.search(text):
        return "listen"
    text = _REASSURE.sub("", text)
    if _CARE.search(text) or _SETBACK.search(text):
        return "care"
    if _FRUSTRATED.search(text):
        return "frustrated"
    label = (quick_emotion_estimate(text) or {}).get("emotion")
    if label in NEGATIVE_EMOTIONS:
        return "frustrated" if label in {"愤怒", "厌恶"} else "care"
    if _NEWS.search(text) and not _HYPOTHETICAL.search(text):
        return "news"
    if _PLAYFUL.search(text) or label in POSITIVE_EMOTIONS:
        return "play"
    return "neutral"


# All instructions below describe the agent, never the inferred mood of the
# caller. Transcripts cannot insert text in this system message.
_COLORS = {
    "calm": {"": "自然平和", "EF": "亲切放松", "ET": "爽朗自然", "IF": "轻柔自在", "IT": "平实利落"},
    "bright": {
        "": "明亮带笑",
        "EF": "笑意明显，透着兴奋",
        "ET": "明亮爽快",
        "IF": "柔和，透着笑意",
        "IT": "平实中略带笑意",
    },
    "soft": {"": "柔和", "EF": "温暖亲切", "ET": "爽朗中带点温和", "IF": "轻柔细腻", "IT": "平实，声音放柔"},
    "steady": {"": "沉稳", "EF": "认真温和", "ET": "沉稳有力", "IF": "柔和沉静", "IT": "冷静直接"},
}


class TurnState:
    """One state reader per authorized call; no global cache or raw ASR retention."""

    def __init__(
        self,
        *,
        agent_id: str,
        user_id: str,
        conversation_id: str,
        auto_emotion: bool = True,
        emotion_scale: float = 1,
        quadrant: str = "",
        loader: Callable[[], Awaitable[DynamicContext]] | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.enabled = auto_emotion and emotion_score(50, emotion_scale) > 0
        self._subtle = emotion_scale < 0.75
        self.quadrant = quadrant
        self._loader = loader
        self._mood = self.enabled
        self._relationship = True
        self._policy: frozenset[str] | None = None
        self._initial = DynamicContext()
        self._current: DynamicContext | None = None
        self._task: asyncio.Task[_Reading] | None = None
        self._turn = 0
        self._scene = "neutral"
        self.blocked = asyncio.Event()
        self.note = ""
        self.tone = ""

    def set_policy(
        self,
        *,
        mood: bool,
        relationship: bool,
        patience_zones: frozenset[str] = frozenset(_PATIENCE),
    ) -> None:
        self._mood = self.enabled and mood
        self._relationship = relationship
        keys = {key for zone, key in _PATIENCE.items() if zone in patience_zones}
        if self._mood:
            keys.add(_MOOD)
        if relationship:
            keys.add(_RELATIONSHIP)
        self._policy = frozenset(keys)

    def seed(self, state: DynamicContext) -> None:
        self._initial = state
        if state.patience_zone == "blocked":
            self.blocked.set()

    async def _load(self) -> _Reading:
        owner = asyncio.current_task()

        def block() -> None:
            if owner is self._task:
                self.blocked.set()

        if self._loader:
            state = await self._loader()
            if not isinstance(state, DynamicContext):
                raise ValueError("invalid turn state")
            if self._policy is not None:
                state = _permitted(state, self._policy, self._initial.patience_zone)
            return _Reading(state)
        return await _read(
            agent_id=self.agent_id,
            user_id=self.user_id,
            conversation_id=self.conversation_id,
            auto_emotion=self._mood,
            relationship=self._relationship,
            timeout=_FIELD_LIMIT,
            policy=self._policy,
            pickup_zone=self._initial.patience_zone,
            on_blocked=block,
        )

    def cancel(self) -> None:
        if self._task is not None:
            if not self._task.done():
                self._task.cancel()
            elif not self._task.cancelled():
                self._task.exception()
            self._task = None
        self._current = None
        self.note = self.tone = ""

    def start(self, turn: int, final: str | None, *, continuation: bool) -> None:
        """Schedule reads without waiting under the audio bridge lock."""
        self.cancel()
        self._turn = turn
        scene = _scene(final) if final and self.enabled else "neutral"
        if not (continuation and final and scene == "neutral" and is_small_talk(final)):
            self._scene = scene
        if final and not self.blocked.is_set():
            self._task = asyncio.create_task(self._load())

    def newer_text(self, text: str) -> None:
        """A confirmed edit while waiting for memory can supersede the spoken cue."""
        if not self.enabled or not text.strip() or (self._task is None and self._current is None):
            return
        self._scene = _scene(text)
        if self._current is not None:
            self.note = self._render(self._current)

    async def finish(self, turn: int, budget: float) -> str | None:
        """Run outside the bridge lock. Only the latest turn may publish its note."""
        task = self._task
        if turn != self._turn or task is None:
            return None
        ready, _ = await asyncio.wait({task}, timeout=min(_REFRESH_LIMIT, max(0, budget)))
        if turn != self._turn or task is not self._task:
            return None
        self._task = None
        if not ready:
            task.cancel()
            reading = _Reading(DynamicContext(patience_zone=""), "state_late")
        elif task.cancelled() or task.exception():
            reading = _Reading(DynamicContext(patience_zone=""), "state_failed")
        else:
            reading = task.result()
        if reading.state.patience_zone == "blocked":
            self.blocked.set()
        elif not self.blocked.is_set():
            self._current = reading.state
            self.note = self._render(reading.state)
        return reading.status

    def _color(self, state: DynamicContext) -> str:
        if not self.enabled:
            return "disabled"
        if state.patience_zone in {"low", "medium"} or self._scene == "frustrated":
            return "steady"
        if self._scene in {"care", "listen"}:
            return "soft"
        mood = state.ai_mood_text.split("（", 1)[0] if self._mood else ""
        if self._scene == "news":
            return "bright"
        if mood in NEGATIVE_EMOTIONS:
            return "soft" if mood in {"悲伤", "失望"} else "steady"
        if self._scene == "play" or mood in POSITIVE_EMOTIONS:
            return "bright"
        return "calm"

    def _render(self, state: DynamicContext) -> str:
        lines = []
        stale = []
        base = self._initial
        if self._relationship:
            if (base.intimacy_stage and not state.intimacy_stage) or (
                base.relation_meta_line and not state.relation_meta_line
            ):
                stale.append("关系资料")
            if state.intimacy_stage and state.intimacy_stage != base.intimacy_stage:
                lines.append("你们现在的关系阶段：" + state.intimacy_stage)
            if state.relation_meta_line and state.relation_meta_line != base.relation_meta_line:
                lines.append(state.relation_meta_line)
        if base.patience_zone in _PATIENCE and not state.patience_zone:
            stale.append("边界提示")
        if state.patience_zone != base.patience_zone and (
            base.patience_zone or state.patience_zone != "normal"
        ):
            line = {
                "low": "你的耐心已经很低，简短表达自己的边界。",
                "medium": "你有些不满，可以简短回应。",
                "normal": "你的耐心已恢复到平常。",
            }.get(state.patience_zone)
            if line:
                lines.append(line)
        if self._mood and state.ai_mood_text != base.ai_mood_text:
            if state.ai_mood_text:
                lines.append("你此刻的心情：" + state.ai_mood_text)
            else:
                # load_ai_mood also returns None on storage failure. Retire the
                # stale pickup cue without claiming that the agent recovered.
                stale.append("心情")
        if stale:
            lines.insert(0, "接起时的" + "、".join(stale) + "只代表当时，这一句不再沿用。")
        self.tone = self._color(state)
        if self.enabled:
            styles = _COLORS[self.tone]
            quality = styles.get(self.quadrant, styles[""])
            if self._subtle and self.tone != "calm":
                quality = {"bright": "略带笑意", "soft": "稍微放柔", "steady": "略微收住"}[self.tone]
            if self._scene == "listen" and self.tone == "soft":
                quality += "，有认真倾听的感觉"
            lines.append("这一句声音" + quality + "。")
        return "\n".join(lines)
