"""Pure reminder target interpretation, separate from storage and delivery."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
import re

_YEARLESS_DATE = re.compile(r"(?<![\d年])(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
_CLOCK_ONLY = re.compile(r"(?:凌晨|早上|早晨|上午|中午|下午|晚上|夜里|傍晚)?\s*\d{1,2}[点时](?:\d{1,2}分?)?")
_BARE_CLOCK = re.compile(r"\s*(\d{1,2})[点时](?:\d{1,2}分?)?")
# 明天，10点叫我: a day word and its clock split by a comma read as one time.
_DAY_COMMA_CLOCK = re.compile(
    r"(大后天|后天|明天|今天|今晚|明早|明晚)[\s，,、]+"
    r"(?=(?:凌晨|早上|早晨|上午|中午|下午|晚上|夜里|傍晚)?\s*\d{1,2}[点时])"
)
# 7:00 / 07：30. Only a whole clock: not part of a ratio, score or longer number.
_COLON_CLOCK = re.compile(r"(?<![\d:：])([01]?\d|2[0-3])[:：]([0-5]\d)(?![\d:：])")
# Scores, odds and media positions share the clock shape. Checked over a short
# window: "比分现在是2:10" and "进度到了21:30" are not times, "看视频到21:30" is.
_NOT_A_CLOCK_NEAR = re.compile(r"(比分|比赛|赔率|进度|总长|时长|集|局|盘|轮)[^\d:：]{0,4}$")


def colon_clock_to_words(text: str) -> str:
    """7:00 → 7点00分, which the clock parser reads.

    2026-11-16: asked "每天几点提醒你", the user answered "7:00"; it parsed as no
    time at all, the pending reminder was dropped and never created.
    """
    def word(m):
        if _NOT_A_CLOCK_NEAR.search(text[:m.start()]):
            return m[0]
        return f"{int(m[1])}点{m[2]}分"
    return _COLON_CLOCK.sub(word, text)


def _clock_span(query, text: str) -> str | None:
    binding = query.binding or {}
    spans = binding.get("spans", [])
    if binding.get("decision") != "single_expression" or len(spans) != 1:
        return None
    return text[spans[0]["start"]:spans[0]["end"]]


def _clock_only(query, text: str) -> bool:
    span = _clock_span(query, text)
    return span is not None and bool(_CLOCK_ONLY.fullmatch(span))


def _evening_reading(query, text: str):
    """A bare 1–11 o'clock without 上午/下午 whose morning reading has passed.

    At 14:00, "9点提醒我" means 21:00 today, not a reminder already gone.
    Returns the 12-hour-later time, or None when the clock carries a period or
    a date, or is 12 or later.
    """
    span = _clock_span(query, text)
    match = _BARE_CLOCK.fullmatch(span or "")
    if not match or not 1 <= int(match[1]) <= 11:
        return None
    return query.expressions[0].start + timedelta(hours=12)


def _weekday_variants(text: str, now: datetime) -> list[str] | None:
    """Anchor a bare 周五/星期五/礼拜五 to its next occurrence.

    The parser only reads 这/下/上周X; a bare weekday was dropped, so
    周五晚上7点 on a Saturday fired that Saturday at 19:00. Today's weekday
    tries this week first, then next week. Returns None for several bare
    weekdays, which cannot be bound to one target.
    """
    from app.services.time_domain.clock import _TZ
    from app.services.time_domain.parser import _WEEKDAY_CN, _WEEKDAY_TOKEN

    # 每周一 keeps its 每 (first occurrence of a weekly reminder); 这/下/上周X
    # and counts such as 两周一次 are left to the parser.
    pattern = re.compile(
        rf"(?<![上下这本个两\d一二三四五六七八九十])(?:周|星期|礼拜)({_WEEKDAY_TOKEN})")
    matches = list(pattern.finditer(text))
    if not matches:
        return [text]
    if len(matches) > 1:
        return None
    day, today = _WEEKDAY_CN[matches[0][1]], now.astimezone(_TZ).weekday()
    prefixes = ["这"] if day > today else ["下"] if day < today else ["这", "下"]
    return [pattern.sub(lambda m, p=p: f"{p}周{m[1]}", text) for p in prefixes]


def precise_reminder_time(
    message: str, *, now: datetime, recurrence: str = "once"
) -> tuple[bool, datetime | None]:
    """One day + clock expression bound into a single trigger time.

    The legacy parser returns 明天 and 下午3点 as unrelated results, so a
    reminder for 明天下午3点 fired today at 15:00 and again at midnight, and
    今晚8点 read as 08:00. Returns (True, time) when the message states exactly
    one hour/minute-precise time; time is None if that moment has passed. Returns
    (False, None) otherwise (offsets, several clocks, no clock), leaving the
    legacy parser in charge.
    """
    from app.services.time_domain.parser import normalize_clock_words
    from app.services.time_domain.clock import _TZ
    from app.services.time_domain.query import resolve_temporal_query

    weekdays = _weekday_variants(normalize_clock_words(message), now)
    if weekdays is None:
        return False, None
    # A reminder looks forward: a yearless date means its next occurrence.
    year = now.astimezone(_TZ).year
    candidates = []
    for text in weekdays:
        if len(_YEARLESS_DATE.findall(text)) == 1:
            candidates += [_YEARLESS_DATE.sub(lambda m, y=y: f"{y}年{m.group()}", text)
                           for y in (year, year + 1)]
        else:
            candidates.append(text)
    for candidate in candidates:
        query = resolve_temporal_query(
            candidate, anchor=now, anchor_source="persisted_message"
        )
        if (
            query.status != "resolved"
            or len(query.expressions) != 1
            or query.expressions[0].precision not in {"hour", "minute"}
        ):
            return False, None
        start = query.expressions[0].start
        if start > now:
            return True, start
        evening = _evening_reading(query, candidate) if recurrence == "once" else None
        if evening is not None and evening > now:
            return True, evening
        if recurrence == "daily" and _clock_only(query, candidate):
            # Only an undated daily wall-clock rolls forward. Explicit dates,
            # elapsed offsets and delayed execution never acquire a new target.
            tomorrow = now.astimezone(_TZ) + timedelta(days=1)
            following = resolve_temporal_query(
                candidate, anchor=tomorrow, anchor_source="persisted_message"
            )
            if following.status == "resolved" and len(following.expressions) == 1:
                return True, following.expressions[0].start
            return True, None  # e.g. a nonexistent/ambiguous DST wall-clock
    return True, None


@dataclass(frozen=True)
class ReminderTimeResolution:
    has_expression: bool
    occur_time: datetime | None
    reason: str


@dataclass(frozen=True)
class ReminderTargets:
    has_expression: bool
    targets: tuple[datetime, ...]
    reason: str


def resolve_reminder_targets(
    message: str,
    *,
    statement_at: datetime | None,
    statement_end_at: datetime | None,
    now: datetime,
    allow_multiple: bool = False,
    recurrence: str = "once",
) -> ReminderTargets:
    """Interpret at the statement clock, then check validity at execution.

    An aggregate has no per-expression source binding here. Only accept a
    target that is identical at both ends of its verified statement interval.
    Missing evidence never falls back to execution time for a business write.
    """
    from app.services.time_domain.timestamps import parse_time
    from app.services.time_domain.parser import (
        normalize_clock_words,
        parse_loose_offset,
        parse_with_statement_time,
    )

    message = _DAY_COMMA_CLOCK.sub(r"\1", normalize_clock_words(colon_clock_to_words(message)))
    anchor, end, execution = map(parse_time, (statement_at, statement_end_at, now))
    if execution is None:
        return ReminderTargets(True, (), "invalid_execution_clock")

    def candidate(at):
        bound, precise = precise_reminder_time(message, now=at, recurrence=recurrence)
        parsed = parse_with_statement_time(message, now=at)
        future = [item.start for item in parsed.event_times if item.is_future]
        if bound:
            targets = (precise,) if precise else ()
        elif future:
            targets = tuple(sorted(future)) if allow_multiple else (min(future),)
        else:
            loose = parse_loose_offset(message, at)
            targets = (loose,) if loose is not None else ()
        return bool(bound or parsed.event_times or targets), targets

    try:
        # Execution is used only for syntactic detection when evidence is absent.
        # Such a candidate is rejected below, never used for persistence.
        has_expression, targets = candidate(anchor or execution)
        if not has_expression:
            return ReminderTargets(False, (), "no_expression")
        if anchor is None:
            return ReminderTargets(True, (), "missing_statement_clock")
        if end is None or end < anchor or end > execution or anchor > execution:
            return ReminderTargets(True, (), "invalid_statement_interval")
        if end != anchor and candidate(end) != (has_expression, targets):
            return ReminderTargets(True, (), "ambiguous_statement_interval")
        if not targets:
            return ReminderTargets(True, (), "past_or_unresolved")
        if any(target <= execution for target in targets):
            return ReminderTargets(True, (), "expired_before_processing")
        return ReminderTargets(True, targets, "resolved")
    except (ValueError, OverflowError):
        return ReminderTargets(True, (), "invalid_expression")


def resolve_confirmation_time(
    message: str,
    *,
    statement_at: datetime | None,
    statement_end_at: datetime | None,
    now: datetime,
    recurrence: str = "once",
) -> ReminderTimeResolution:
    """Existing single-target pending contract, backed by the shared resolver."""
    result = resolve_reminder_targets(
        message, statement_at=statement_at, statement_end_at=statement_end_at, now=now,
        recurrence=recurrence,
    )
    return ReminderTimeResolution(
        result.has_expression,
        result.targets[0] if result.targets else None,
        result.reason,
    )
