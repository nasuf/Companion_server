"""Short-lived current facts, derived only from confirmed, in-scope user messages.

The database dialogue is authoritative. Rebuild from it at each text turn or call
start; the live call additionally accepts confirmed turns in order. No additional
copy of personal text in Redis, no mutation of historical evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from app.services.chat.message_utils import message_field
from app.services.time_domain.timestamps import local_clock, parse_time

_CHANGE = re.compile(
    r"改(?:到|成|为|在|期到|去|了[，,]?|(?=周|星期|明天|后天|今天|下周))|换(?:成|到|去|在)|"
    r"更正(?:一下)?|说错了|最后定[在为的]?|现在定在|重新定[在为]?|其实是|"
    r"不再(?:喜欢|喝|吃|去|要)|不是.{1,26}?(?:而是|[，, ]+是)|不对[，, ]*|别叫我.{1,12}?(?:叫我|改叫)|"
    r"以后(?:就)?叫我|(?:再也|现在|以后)不(?:喜欢|喝|吃|去|要)|(?:取消|不去|不参加)了"
)
_PAST = re.compile(r"原来|原先|原定|以前|之前|当时|上次|上周|去年|昨天|最初|过去|改[期口]前")
_ASK = re.compile(r"哪|什么|几|怎么|谁|吗|呢|记[得不]|回忆|当初|说过|[?？]")
_PLAN = re.compile(
    r"约(?:定|在|好|会|了)|见面|碰头|集合|出发|排练|碰面|订[在了]|定在|[门口站]见|行程|聚会|开会|会面|赴约"
)
_DAY = re.compile(
    r"(?:下下|下|本|这)?(?:周|星期|礼拜)[一二三四五六日天1-7]|今[天晚]|明[天晚]|后天|\d{1,2}月\d{1,2}[日号]"
)
_CLOCK = re.compile(
    r"(?:上午|下午|晚上|中午|早上|凌晨)?[零〇一两二三四五六七八九十\d]{1,3}(?:点半?|[:：]\d\d)"
)
_GATE = re.compile(r"[东南西北正后][门站]|[A-Za-z0-9一二三四五六七八九十]+号(?:口|线|门)")
# Do not discard a doctor's appointment just because a rehearsal moved.
_EVENTS = re.compile(r"排练|会议|开会|看展|看病|复诊|面试|聚餐|聚会|婚礼|演出|旅行|航班|火车|电影|比赛|上课")
_OLD = re.compile(
    r"(?:不是|别叫我|把|从)(.{1,22}?)(?:[，, ]*(?:而是|是|叫我|改叫|改(?:为|成|到)|换(?:成|到)))"
)
_NAME = re.compile(r"(?:用户(?:的)?(?:昵称|称呼|小名|名字|叫)|称呼用户|叫我|叫用户)")
_UNCERTAIN = re.compile(r"要不要|如果|假如|比如|可以吗|行不行|[?？]|(?:吗|呢)[。！]?$")
_GRACE_SECONDS = 3 * 3600


def clip_dialogue(text: str, limit: int) -> str:
    """Preserve both the referent and the most recent words, within budget."""
    if len(text) <= limit:
        return text
    head = limit // 3
    if limit <= 2:
        return text[-limit:] if limit > 0 else ""
    return text[:head] + "…" + text[-(limit - head - 1) :]


def asks_history(text: str) -> bool:
    return bool(_PAST.search(text) and _ASK.search(text))


def voice_row(row) -> bool:
    metadata = message_field(row, "metadata")
    return isinstance(metadata, dict) and metadata.get("channel") == "realtime_voice"


@dataclass(frozen=True)
class Revision:
    text: str
    replacement: str
    old: str
    event: str
    kind: str
    channel: str = "text"
    at: datetime | None = None

    def conflicts(self, candidate: str) -> bool:
        events = _EVENTS.findall(candidate)
        if self.kind in {"plan", "cancel"} and events and self.event not in events:
            return False
        if self.kind == "cancel":
            return bool(
                self.event
                and self.event in events
                and "取消" not in candidate
                and not _different_day(self.text, candidate)
            )
        if self.kind == "avoid":
            return (
                self.replacement in candidate
                and not any(
                    token in candidate for token in ("不喜欢", "不再", "不喝", "不吃", "不去", "不要")
                )
                and any(token in candidate for token in ("喜欢", "爱喝", "爱吃", "偏好", "常喝", "每天喝"))
            )
        if self.kind == "name":
            return bool(_NAME.search(candidate) and self.replacement not in candidate)
        if self.old and self.old in candidate and self.replacement not in candidate:
            return True
        if self.kind != "plan":
            return False
        mismatches = 0
        for field in (_DAY, _CLOCK, _GATE):
            current = field.findall(self.replacement)
            known = field.findall(candidate)
            if current and known and current[-1] not in known:
                mismatches += 1
        return bool(
            mismatches and (mismatches >= 2 or _PLAN.search(candidate) or self.event and self.event in events)
        )


def _different_day(first: str, second: str) -> bool:
    a, b = _DAY.search(first), _DAY.search(second)
    return bool(a and b and a[0] != b[0])


_CANCEL_QUESTION = re.compile(
    r"(?P<statement>[^。！？!?\n]{0,100}?(?:不去了|取消了|不参加了))"
    r"[。！!，,、；;\s]+(?P<question>[^。！？!?\n]{0,65}?"
    r"(?:还(?:作数|算(?:数|话)|有效|用|要|照旧|继续)|怎么办|怎么算|是不是也取消)"
    r"[^。！？!?\n]{0,30})(?:[？?]|吗|呢)[？?。]*$"
)
_UNCONFIRMED = re.compile(r"如果|假如|万一|要是|可能|要不要|会不会|假设|听说|比如|也许|打比方|是不是|没说|不是说|谁说|[「“‘]|(?:他|她|朋友)说")


def _cancel_statement(text: str) -> str:
    """A settled cancellation can be followed by a question about its consequences."""
    if len(text) > 216:
        return ""
    match = _CANCEL_QUESTION.fullmatch(text.strip())
    if not match or _UNCONFIRMED.search(match["statement"]) or "又改" in match["question"]:
        return ""
    return match["statement"]


_SHARE = re.compile(
    r"(?:等你|记得|到时候你|回来你|到那儿你|现场你).{0,12}?(?:发|拍|分享|传|录|给我看).{0,8}?(照片|视频|合影|花絮|游记|现场图)"
)
_SEPARATE = re.compile(r"以前|之前拍|昨天|上次|去年的|已经拍|别的|另外|不管|不去也|不用|别发|不等|我给你|提醒|闹钟|订单|外卖|快递|订阅|约车|航班|车票")


_REFERENCE_ONLY = re.compile(
    r"[。！!，,、；;\s]*(?:那|所以)?(?:咱们|我们|你|我)?(?:刚才|刚刚|刚)?(?:你|我们)?"
    r"(?:说的?|约的?|说好[的了]?|约好[的了]?)?(?:那个|这件|那件)?(?:约定|安排|事儿?|话)?"
    r"还(?:算数|作数|算话|有效)(?:吗|呢|么)?[？?。]*"
)


def cancellation_cue(text: str, last_reply: str = "") -> str:
    """This turn only. Only a fixed vocabulary may enter the system note."""
    statement = _cancel_statement(text)
    if not statement:
        return ""
    # A pending offer to share something from the outing depends on attending.
    # Never apply this to existing media or a separate arrangement.
    share = _SHARE.search(last_reply[-160:])
    if (share and not _SEPARATE.search(last_reply + text)
            and _REFERENCE_ONLY.fullmatch(text.strip()[len(statement):])):
        item = share[1]
        return (
            f"对方问的是你刚说的发{item}这件事。结论是这件事不再作数，这趟不用发{item}了。"
            "用自己的话直接回答这个结论，别再提其他安排。"
        )
    return (
        "对方已取消计划。根据刚才说的内容，依赖这个计划的事也就不用做了。"
        "点明是哪件事，不推测还有别的约定。指代不明时简短确认。"
    )


def cancellation_for_chat(text: str, messages: list[dict]) -> str:
    if not _cancel_statement(text):
        return ""
    for row in reversed(messages[-2:]):
        if message_field(row, "role") == "assistant":
            meta = message_field(row, "metadata") or {}
            when = parse_time(message_field(row, "createdAt"))
            if (not when or (datetime.now(UTC) - when).total_seconds() >= _GRACE_SECONDS
                    or not isinstance(meta, dict)
                    or any(meta.get(key) for key in ("interrupted", "human_takeover", "component_card", "memory_confirmation"))):
                break
            return cancellation_cue(text, str(message_field(row, "content") or "")[-160:])
        if message_field(row, "content") != text:
            break
    return cancellation_cue(text)


def revision(text: str, topic: str = "") -> Revision | None:
    text = _cancel_statement(text) or text[-480:].strip()
    change = _CHANGE.search(text)
    if not change or _UNCERTAIN.search(text):
        return None
    tail = text[change.end() :].strip(" ，,。！？!")
    old = _OLD.search(text)
    prior = old[1].strip(" ，,") if old else ""
    event = _EVENTS.search(text) or _EVENTS.search(topic)
    if change[0] in ("取消了", "不去了", "不参加了") and event:
        kind = "cancel"
        tail = text
    elif any(word in change[0] for word in ("不喜欢", "不再", "不喝", "不吃", "不要", "不去")):
        kind = "avoid"
        tail = re.split(r"[，,。！!]", tail)[0].rstrip("了").lstrip("喝吃")
    elif "叫我" in change[0] or "改叫" in change[0]:
        kind = "name"
    elif any(pattern.search(tail) for pattern in (_DAY, _CLOCK, _GATE, _PLAN)) or _PLAN.search(text + topic):
        kind = "plan"
    else:
        kind = "other"
    if not tail and not prior:
        return None
    return Revision(clip_dialogue(text, 180), tail or text, prior, event[0] if event else "", kind)


class LiveDialogue:
    """Bounded, per-conversation focus. A correction shadows competing versions,
    not unrelated memories. Explicit historical recall can still see them.
    """

    def __init__(self):
        self.topic = ""
        self.historical = False
        self.changes: list[Revision] = []
        self.latest_at: datetime | None = None

    def observe(self, role: str, text: str, *, channel: str = "text", at: datetime | None = None) -> bool:
        if role != "user" or not text:
            return False
        at = at or datetime.now(UTC)
        earlier = self.latest_at is not None and at < self.latest_at
        if not earlier:
            self.latest_at = at
            self.historical = asks_history(text)
        update = revision(text, "" if earlier else self.topic)
        if update:
            update = replace(update, channel=channel, at=at)

            def related(prior: Revision) -> bool:
                if {prior.kind, update.kind} <= {"plan", "cancel"}:
                    return not prior.event or not update.event or prior.event == update.event
                if prior.kind == update.kind == "avoid":
                    return prior.replacement == update.replacement
                return (prior.kind, prior.event) == (update.kind, update.event)

            if any(r.at and r.at > at and related(r) for r in self.changes):
                return False
            self.changes = sorted(
                [r for r in self.changes if not related(r)] + [update],
                key=lambda r: r.at,
            )[-4:]
        if not earlier and len(text.strip()) >= 5 and not self.historical:
            self.topic = text[-180:]
        return update is not None

    def blocks(self, candidate: str) -> bool:
        return not self.historical and any(r.conflicts(candidate) for r in self.changes)

    @classmethod
    def from_rows(cls, rows, *, now: datetime | None = None):
        state = cls()
        now = now or datetime.now(UTC)
        for row in rows[-200:]:
            at = parse_time(message_field(row, "createdAt"))
            if at and (now - at).total_seconds() >= _GRACE_SECONDS:
                continue
            meta = message_field(row, "metadata") or {}
            if isinstance(meta, dict) and (
                meta.get("human_takeover") or meta.get("memory_confirmation") or meta.get("component_card")
            ):
                continue
            channel = "realtime_voice" if voice_row(row) else message_field(row, "channel") or "text"
            state.observe(
                message_field(row, "role"),
                str(message_field(row, "evidence_text", message_field(row, "content")) or ""),
                channel=channel,
                at=at,
            )
        return state


def current_evidence(messages: list, *, now=None, historical=False) -> LiveDialogue:
    focus = LiveDialogue.from_rows(messages, now=now)
    if historical:
        focus.historical = True
    return focus


def current_memories(focus: LiveDialogue, memories):
    if not memories or not focus.changes or focus.historical:
        return memories
    return [
        m
        for m in memories
        if not focus.blocks(str(message_field(m, "text") or message_field(m, "content") or m))
    ]


def author_words(row) -> str:
    """Only user-authored text or an audio transcript, never a card or vision description."""
    words = (message_field(row, "content") or "").strip()
    meta = message_field(row, "metadata")
    items = meta.get("attachments") if isinstance(meta, dict) else None
    if not words and isinstance(items, list):
        for item in items[:4]:
            if isinstance(item, dict) and item.get("kind") == "audio" and item.get("transcription_text"):
                return str(item["transcription_text"])
    return words


def display_line(row) -> str:
    text = str(message_field(row, "content") or "")
    return "【通话】" + text if voice_row(row) else text


def recent_reference(rows: list, rendered: str, *, now=None) -> str:
    """Only carry a correction when clipping would otherwise remove it."""
    focus = LiveDialogue.from_rows(rows, now=now)
    if focus.historical:
        return ""
    for item in reversed(focus.changes):
        if item.text not in rendered:
            return "【用户近期更正】" + item.text
    return ""


_RESUME = re.compile(
    r"刚刚|刚才|电话里|通话里|上次聊|先前说|之前说|之前约|接着聊|继续上|还记得|说到哪|约在哪|最后定"
)


def resume_reference(messages: list[dict], window: list[dict]) -> str:
    """Cross a gap only on an explicit continuation, always in the original user role."""
    if not window or len(messages) == len(window) or not _RESUME.search(str(window[-1].get("content", ""))):
        return ""
    current = parse_time(window[-1].get("createdAt"))
    if not current:
        return ""
    for row in reversed(messages[:-1]):
        when = parse_time(row.get("createdAt"))
        if row.get("role") != "user" or not when:
            continue
        # More recent intervening messages already have their own context.
        delta = (current - when).total_seconds()
        if not _GRACE_SECONDS <= delta <= 86400:
            break
        meta = row.get("metadata") or {}
        if any(meta.get(k) for k in ("component_card", "human_takeover", "memory_confirmation")):
            continue
        text = str(row.get("evidence_text", row.get("content", ""))).strip()
        if text:
            return f"【历史发言 {local_clock(when)}】" + clip_dialogue(text, 180)
    return ""
