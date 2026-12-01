"""Pure reminder target interpretation, separate from storage and delivery."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
import re

_YEARLESS_DATE = re.compile(r"(?<![\d年])(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
_CLOCK_ONLY = re.compile(r"(?:凌晨|早上|早晨|上午|中午|下午|晚上|夜里|傍晚)?\s*\d{1,2}[点时](?:\d{1,2}分?)?")
# 明天，10点叫我: a day word and its clock split by a comma read as one time.
_DAY_COMMA_CLOCK = re.compile(
    r"((?:大后天|后天|明天|今天|今晚|明早|明晚)(?:早上|早晨|上午|中午|下午|晚上|傍晚)?)[\s，,、]+"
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


def _clock_only(query, text: str) -> bool:
    binding = query.binding or {}
    spans = binding.get("spans", [])
    return (binding.get("decision") == "single_expression" and len(spans) == 1
            and bool(_CLOCK_ONLY.fullmatch(text[spans[0]["start"]:spans[0]["end"]])))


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


# A clock read with its period, today: 早上8点 at 14:00 has really passed.
_PERIOD_CLOCK = re.compile(
    r"(?:今天)?\s*(早上|早晨|上午|中午|下午|晚上|傍晚|今早)的?\s*(\d{1,2})[点时](?:\d{1,2}分?)?")
# The rest of the clock's clause must be the request itself: "早上8点吃药提醒我",
# not narration ("下午3点，开完会了，晚点提醒我") or a question ("早上8点？").
_REQUEST_AFTER_CLOCK = re.compile(
    r"(?:钟|整)?(?:[^，,。；;！!？?\s]{0,6}?(?:提醒|叫|喊)[^，,。；;！!？?]*|吧|啊|呀|哦|呢|左右)?"
    r"\s*[。.!！~～]*\s*$"
    r"|(?:钟|整)?\s*[，,]\s*(?:记得)?(?:提醒|叫|喊)[^，,。；;！!？?]*[。.!！~～]*\s*$"
)
_NOT_THE_REQUEST = re.compile(r"了|晚点|待会|一会|过会|等下|之后|以后|完")
# Anything that may move the target off today or make it repeat.
_OTHER_DAY = re.compile(
    r"\d{1,2}\s*[号日]|[一二三四五六七八九十]{1,3}\s*[号日]|节|元旦"
    r"|明天|明早|明晚|明儿|后天|下周|下个|明年|后年|\d\s*年|年底|年初"
    r"|工作日|每天|每日|每周|每星期|每礼拜|每月|每年|每晚|每早|每个(?:工作日|周|月|星期|礼拜|早上|晚上)"
    r"|天天|周[一二三四五六日天]|星期|礼拜|今晚|夜里|半夜|凌晨"
)


def passed_clock(message: str, *, statement_at: datetime | None) -> bool:
    """The one time the message names is a clock earlier today that has passed.

    Only the parser's own target counts: narrated times ("早上8点就起了，9点提醒我"),
    dates it cannot read (1号, 元旦), cross-midnight clocks and repeating wording
    are asked instead (review of B01.09).
    """
    from app.services.time_domain.clock import _TZ
    from app.services.time_domain.parser import normalize_clock_words
    from app.services.time_domain.query import resolve_temporal_query

    if statement_at is None:
        return False
    text = normalize_clock_words(colon_clock_to_words(message))
    if _OTHER_DAY.search(text):
        return False
    query = resolve_temporal_query(text, anchor=statement_at, anchor_source="persisted_message")
    binding = query.binding or {}
    if (query.status != "resolved" or len(query.expressions) != 1
            or binding.get("decision") not in {"single_expression", "adjacent_day_time"}
            or query.expressions[0].precision not in {"hour", "minute"}
            or not binding.get("spans")):
        return False
    spans = binding["spans"]
    clock = _PERIOD_CLOCK.fullmatch(text[spans[-1]["start"]:spans[-1]["end"]])
    rest = text[spans[-1]["end"]:]
    if (clock is None or not _REQUEST_AFTER_CLOCK.match(rest)
            or _NOT_THE_REQUEST.search(rest)):
        return False
    if clock[1] == "晚上" and int(clock[2]) < 6:
        return False  # 晚上1点 is after midnight
    start, local_now = query.expressions[0].start, statement_at.astimezone(_TZ)
    return start.astimezone(_TZ).date() == local_now.date() and start <= statement_at


# The request itself. 叫 alone is too broad (叫外卖); only 叫我/叫醒 ask for a reminder.
_REQUEST_VERB = re.compile(r"提醒|叫我|叫醒|喊我")
_CLOCK_WORD = re.compile(r"\d{1,2}[点时]|\d+\s*(?:分钟|小时)")
_CLAUSE_BREAK = re.compile(r"[，,；;。！!]")
_DAY_WORD = re.compile(r"大后天|后天|明天|今天")
# "我8点上班": a clock stated as one's schedule, not a request (8点吃药，9点开会提醒我 is two).
_SCHEDULE_NARRATION = re.compile(
    r"\s*[我你]?\s*(?:就|要|得|才|一般|都)?\s*"
    r"(?:上班|下班|上学|放学|上课|下课|起床|起|睡觉|睡|到岗|打卡)(?:了|呢|啊|呀|哦)?\s*")


# A bare 晚上1点 / 夜里2点 with no day word: for a reminder, the coming night.
_BARE_NIGHT_CLOCK = re.compile(r"(?<![昨今明后天])(?:晚上|夜里)\s*([0-5])(?=[点时])")


def coming_night(message: str, now: datetime) -> str:
    """晚上1点 said in the day means tomorrow 01:00; said before dawn, tonight's.

    Only reminders look forward; the shared parser reads it on its own day, so
    "我夜里2点醒了一次" stays in the past (review of B01.10).
    """
    from app.services.time_domain.clock import _TZ

    day = "" if now.astimezone(_TZ).hour < 6 else "明天"
    return _BARE_NIGHT_CLOCK.sub(rf"{day}凌晨\1", message)


# "，明天也是": a later clause that repeats the request for another time.
# "明天还要交报告" / "明天也得早起" are content, not a repeat (review of B01.11).
_ANOTHER_REQUEST = re.compile(r"也是|也一样|也这样|再(?:提醒|叫|喊|来|说)|同样|照旧|每")
_NEGATED_LATER = re.compile(r"不用|不要|别|无需|不必|不需要")
# What is left of a later clause once its time words go: nothing means the
# clause is only another time ("，明天下午", "，以及后天"), i.e. another request.
_TIME_FILLER = re.compile(
    r"大后天|后天|明天|今天|下周.|这周.|周.|星期.|礼拜.|\d{1,2}\s*月\s*\d{1,2}\s*[日号]|\d{1,2}\s*[日号]"
    r"|凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|今晚|明晚|明早|这个点|那个点|同一时间|同样时间"
    r"|以及|还有|和|跟|也|再|的|[\s~～。.!！]")
_PERIOD_WORD = re.compile(r"凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|今晚|明晚|明早")
_BARE_CLOCK = re.compile(r"(\d{1,2})[点时]")


def _is_schedule(clause: str, now: datetime) -> bool:
    """A clause that only states one's schedule with a clock: "8点上班", "我12点睡"."""
    from app.services.time_domain.parser import parse_time_expressions

    rest = _CLOCK_WORD.sub("", _DAY_WORD.sub("", clause))
    return (bool(_CLOCK_WORD.search(clause)) and len(set(_DAY_WORD.findall(clause))) <= 1
            and not parse_time_expressions(rest, now=now)
            and bool(_SCHEDULE_NARRATION.fullmatch(rest)))


def reminder_clause(message: str, now: datetime) -> str:
    """The part of the message that says when to remind (B01.10, B01.11).

    "下午两点提醒我看下周计划" also created a next-week 00:00 reminder, and
    "我8点上班，7点半叫我" had two clocks and was never set. Day words after the
    request are its content; a schedule clock before or after it is narration.
    Anything less clear keeps the whole message and is asked back as before.
    """
    from app.services.time_domain.parser import parse_time_expressions

    verbs = list(_REQUEST_VERB.finditer(message))
    if not verbs:
        return message
    # The first verb is the request; "提醒我叫我看…" repeats it inside the content.
    # A second request carries its own clock and keeps the whole message below.
    verb = verbs[0]
    head, tail = message[:verb.start()], message[verb.end():]
    clauses = _CLAUSE_BREAK.split(head)
    last, earlier = clauses[-1], "".join(clauses[:-1])
    if not parse_time_expressions(last, now=now):
        return message
    content, *later = _CLAUSE_BREAK.split(tail)
    if _CLOCK_WORD.search(content):
        return message
    period = ""
    for clause in later:
        if _NEGATED_LATER.search(clause):
            continue  # "，明天不用提醒" cancels nothing here
        bare = re.sub(r"[\s~～。.!！]", "", clause)
        if _PERIOD_WORD.fullmatch(bare):
            period = bare  # "，上午" qualifies the clock just requested
            continue
        if _REQUEST_VERB.search(clause):
            return message  # "，下周一提醒我交报告" is a second request
        if not parse_time_expressions(clause, now=now) or _is_schedule(clause, now):
            continue  # "，8点上班" is narration
        # "，明天交报告" is what to remind of; "，明天也是" / "，明天下午" ask again.
        if (_CLOCK_WORD.search(clause) or _ANOTHER_REQUEST.search(clause)
                or not _TIME_FILLER.sub("", clause)):
            return message
    if earlier and parse_time_expressions(earlier, now=now):
        # Only a competing schedule clock is dropped, with at most its day. Any
        # other time in it ("下周", "晚上", "明天下午，3点") belongs to the request.
        if not _is_schedule(earlier, now):
            return message
        days = set(_DAY_WORD.findall(earlier))
        if days and not _DAY_WORD.search(last):
            last = days.pop() + last
        if not period:
            last = _before_bedtime(earlier, last, message, verb[0])
    if period and not _PERIOD_WORD.search(last):
        clock = _CLOCK_WORD.search(last)
        if clock:
            last = last[:clock.start()] + period + last[clock.start():]
    return last + message[verb.start():verb.end()]


_BEDTIME_CLOCK = re.compile(r"(\d{1,2})[点时](?:(\d{1,2})分|(半))?")
_WAKE = re.compile(r"叫醒|起床|起来|(?<!提)醒")


def _before_bedtime(narration: str, clause: str, message: str, verb: str) -> str:
    """"我12点睡，11点半提醒我" is 23:30: within the hour before a late bedtime.

    Never a wake-up ("我9点睡，7点叫醒我" is the morning) and never when the
    message names a period anywhere (review of B01.11).
    """
    sleep, at = _BEDTIME_CLOCK.search(narration), _BEDTIME_CLOCK.search(clause)
    if (not re.search(r"睡", narration) or not sleep or not at or verb != "提醒"
            or _WAKE.search(message) or _PERIOD_WORD.search(message)):
        return clause

    def minutes(m):
        return int(m[1]) * 60 + (30 if m[3] else int(m[2] or 0))

    bed, remind = minutes(sleep), minutes(at)
    if 9 * 60 <= bed <= 12 * 60 and bed - 60 <= remind < bed:
        return clause[:at.start()] + "晚上" + clause[at.start():]
    return clause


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


# "刚才说的明天早上8点提醒我" points back at a time just stated; 刚才 is not
# the target and made the query imprecise, so 明天 fired at 00:00.
_EARLIER_MENTION = re.compile(
    r"(?:就)?(?:按|照)?(?:刚才|刚刚|刚)(?:我|你)?(?:说|讲|提|定|约|聊)(?:过)?(?:的|好的)(?:那个)?"
    r"|(?:刚才|刚刚)那个")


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
    message = _EARLIER_MENTION.sub("", message)
    anchor, end, execution = map(parse_time, (statement_at, statement_end_at, now))
    if execution is None:
        return ReminderTargets(True, (), "invalid_execution_clock")
    # Syntax only: which words are the time does not depend on the clock.
    message = coming_night(reminder_clause(message, anchor or execution), anchor or execution)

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
