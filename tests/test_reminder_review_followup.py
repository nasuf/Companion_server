"""Next daily occurrence is chosen at source time, never moved by queue latency."""

from datetime import datetime, timedelta
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from app.services.time_domain import reminders, clock
from app.services.chat import intent_handlers as ih, preflight
from app.services.memory.interaction import deletion
from tests.test_direct_reminder_clock import io
from tests.test_reminder_confirmation_clock import handler_io, clock_for, RECEIVED

BJ = ZoneInfo("Asia/Shanghai")


@pytest.mark.parametrize("hour,day", [(7, 31), (8, 1), (9, 1), (23, 1)])
@pytest.mark.parametrize(
    "text", ["每天早上8点提醒我吃药", "每日8点提醒我", "天天上午8点提醒我"]
)
def test_daily_next_occurrence(hour, day, text):
    source = datetime(2026, 10, 31, hour, tzinfo=BJ)
    r = reminders.resolve_reminder_targets(
        text,
        statement_at=source,
        statement_end_at=source,
        now=source,
        recurrence="daily",
    )
    assert r.targets == (datetime(2026, 10 if day == 31 else 11, day, 8, tzinfo=BJ),)


@pytest.mark.parametrize(
    "text,recurrence",
    [
        ("8点提醒我", "once"),
        ("早上8点提醒我", "once"),
        ("今天8点每天提醒我", "daily"),
        ("昨天8点每天提醒我", "daily"),
        ("2026年10月30日8点每天提醒我", "daily"),
    ],
)
def test_no_roll_for_once_or_explicit_date(text, recurrence):
    source = datetime(2026, 10, 31, 10, tzinfo=BJ)
    r = reminders.resolve_reminder_targets(
        text,
        statement_at=source,
        statement_end_at=source,
        now=source,
        recurrence=recurrence,
    )
    assert not r.targets


def test_daily_expired_in_queue_is_not_shifted_to_tomorrow():
    source = datetime(2026, 10, 31, 7, 59, tzinfo=BJ)
    r = reminders.resolve_reminder_targets(
        "每天8点提醒我",
        statement_at=source,
        statement_end_at=source,
        now=source + timedelta(minutes=2),
        recurrence="daily",
    )
    assert not r.targets and r.reason == "expired_before_processing"


def test_daily_half_hour_and_year_rollover():
    source = datetime(2026, 12, 31, 23, tzinfo=BJ)
    r = reminders.resolve_confirmation_time(
        "早上8点半",
        statement_at=source,
        statement_end_at=source,
        now=source,
        recurrence="daily",
    )
    assert r.occur_time == datetime(2027, 1, 1, 8, 30, tzinfo=BJ)


def test_daily_dst_invalid_next_clock_is_not_guessed(monkeypatch):
    from app.config import settings

    zone = ZoneInfo("America/New_York")
    monkeypatch.setattr(clock, "_TZ", zone)
    monkeypatch.setattr(settings, "schedule_timezone", "America/New_York")
    source = datetime(2026, 3, 7, 12, tzinfo=zone)
    r = reminders.resolve_confirmation_time(
        "每天凌晨2点30分",
        statement_at=source,
        statement_end_at=source,
        now=source,
        recurrence="daily",
    )
    assert r.occur_time is None


async def test_direct_ambiguous_explains_without_writing(io):
    from app.services.time_domain.context import build_turn_clock

    source = io.ctx.turn_clock.statement_at
    io.ctx.turn_clock = build_turn_clock(
        [
            {"id": "0", "role": "user", "createdAt": source},
            {"id": "1", "role": "user", "createdAt": source + timedelta(seconds=1)},
        ],
        exclude_ids={"0", "1"},
        now=source + timedelta(seconds=30),
    )

    async def final(reply, **kw):
        yield {"reply": reply, **kw}

    io.ctx.finalize = final
    handled, gen = await ih.handle_record_request("10分钟后提醒我喝水", io.ctx)
    events = [e async for e in gen]
    assert handled and events[0]["reply"] == ih.AMBIGUOUS_REMINDER_REPLY
    io.persist.assert_not_awaited()


async def test_pending_ambiguous_has_same_explanation(handler_io):
    handler_io.ctx.turn_clock = clock_for(RECEIVED, RECEIVED + timedelta(seconds=1))
    _ = [
        e
        async for e in preflight._handle_pending_set_reminder(
            "10分钟后", {"summary": "喝水"}, handler_io.ctx
        )
    ]
    assert handler_io.ctx.last_short_circuit_reply == ih.AMBIGUOUS_REMINDER_REPLY
    handler_io.create.assert_not_awaited()


@pytest.mark.parametrize(
    "pending,text",
    [
        ({"summary": "每天提醒我吃药"}, "早上8点"),
        ({"summary": "吃药", "recurrence": "daily"}, "早上8点"),
        ({"summary": "吃药"}, "每天早上8点"),
    ],
)
async def test_pending_keeps_daily_and_confirms_it(handler_io, pending, text):
    _ = [
        e
        async for e in preflight._handle_pending_set_reminder(
            text, pending, handler_io.ctx
        )
    ]
    kw = handler_io.create.await_args.kwargs
    assert kw["recurrence"] == "daily"
    assert kw["occur_time"] == datetime(2026, 11, 1, 8, tzinfo=BJ)
    assert preflight.record_confirm_reply.await_args.kwargs["is_recurring"] is True


async def test_pending_explicit_once_overrides_daily(handler_io):
    _ = [
        e
        async for e in preflight._handle_pending_set_reminder(
            "明天下午3点，只提醒一次",
            {"summary": "每天吃药", "recurrence": "daily"},
            handler_io.ctx,
        )
    ]
    assert handler_io.create.await_args.kwargs["recurrence"] == "once"
    assert preflight.record_confirm_reply.await_args.kwargs["is_recurring"] is False


async def test_pending_content_edit_preserves_daily(handler_io, monkeypatch):
    save = AsyncMock()
    monkeypatch.setattr(deletion, "save_pending_action", save)
    _ = [
        e
        async for e in preflight._handle_pending_set_reminder(
            "提醒内容改成吃药",
            {"summary": "每天提醒我喝水", "recurrence": "daily"},
            handler_io.ctx,
        )
    ]
    assert save.await_args.kwargs["recurrence"] == "daily"
    handler_io.create.assert_not_awaited()


@pytest.mark.parametrize("recurrence", ["daily", "once", {}, "invalid"])
async def test_pending_recurrence_roundtrip(monkeypatch, recurrence):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def scope(*args):
        yield

    monkeypatch.setattr(deletion.user_erasure, "conversation_write_scope", scope)
    redis = SimpleNamespace(set=AsyncMock(), get=AsyncMock())
    monkeypatch.setattr(deletion, "get_redis", AsyncMock(return_value=redis))
    await deletion.save_pending_action(
        "c", action="set_reminder", summary="吃药", recurrence=recurrence
    )
    redis.get.return_value = redis.set.await_args.args[1]
    result = await deletion.load_pending_action("c")
    if isinstance(recurrence, str) and recurrence in {"daily", "once"}:
        assert result["recurrence"] == recurrence
    else:
        assert "recurrence" not in result
    redis.get.return_value = json.dumps({"action": "set_reminder", "recurrence": {}})
    assert "recurrence" not in await deletion.load_pending_action("c")


async def test_equal_clock_partial_failure_not_lost(io, monkeypatch):
    target = datetime(2026, 11, 1, 8, tzinfo=BJ)
    monkeypatch.setattr(
        reminders,
        "resolve_reminder_targets",
        lambda *a, **kw: reminders.ReminderTargets(True, (target, target), "resolved"),
    )
    io.trigger.side_effect = ["trigger", None]
    assert (
        await ih._direct_create_reminder(
            user_message="8点吃药，8点喝水提醒我", ctx=io.ctx
        )
    )[0] == "failed"
    d = io.ctx.response_diagnostics["reminder_direct_time"]
    assert d["created_count"] == 1 and d["target_count"] == 2
    assert d["created_targets"] == d["failed_targets"] == [target.isoformat()]


@pytest.mark.parametrize("text,hour,minute", [
    ("晚上八点一刻提醒我", 20, 15),
    ("晚上九点三刻提醒我", 21, 45),
    ("晚上九点四十五提醒我", 21, 45),
    ("晚上十点十五提醒我", 22, 15),
    ("明天，10点叫我", 10, 0),
    ("明天,早上10点叫我", 10, 0),
])
def test_spoken_minutes_and_a_day_split_from_its_clock(text, hour, minute):
    # B01.09: minutes were dropped (八点一刻 → 20:00) and 明天，10点 read as 00:00.
    source = datetime(2026, 10, 31, 14, tzinfo=BJ)
    r = reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source)
    [target] = r.targets
    assert (target.hour, target.minute) == (hour, minute)


def test_ambiguous_or_duration_words_are_not_minutes():
    from app.services.time_domain.parser import normalize_clock_words

    assert normalize_clock_words("八点五") == "8点五"
    assert normalize_clock_words("一刻钟后") == "一刻钟后"
    # Review of 0db431c6: counters after the numerals are not minutes.
    for text, expected in (("第九点十五条", "第9点十五条"), ("九点十五块钱", "9点十五块钱"),
                           ("两点五十岁", "2点五十岁"), ("九点二十几", "9点二十几"),
                           ("3点十几分", "3点十几分"), ("九点三十号", "9点三十号"),
                           ("九点十周年", "9点十周年"), ("七点十一路公交", "7点十一路公交"),
                           ("差一点十二月就到了", "差1点十二月就到了"),
                           ("九点十五到十点", "9点15分到10点"), ("三点二十左右", "3点20分左右")):
        assert normalize_clock_words(text) == expected, text


@pytest.mark.parametrize("text", ["8点上班，提醒我", "我9点起床，提醒我", "30号9点提醒我", "改到9点"])
def test_a_passed_bare_clock_is_never_moved_to_the_evening(text):
    # Review of 0db431c6: an evening reading moved 上班/起床 and dated clocks.
    source = datetime(2026, 11, 30, 14, tzinfo=BJ)
    assert not reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source).targets



@pytest.mark.parametrize("text,hour,minute", [
    ("明天八点四十五的闹钟提醒我", 8, 45),
    ("九点二十出发提醒我", 9, 20),
    ("明早七点五十集合提醒我", 7, 50),
    ("十点三十开会提醒我", 10, 30),
    ("九点四十五准时叫我", 9, 45),
    ("明天八点三十见，提醒我", 8, 30),
])
def test_spoken_minutes_before_an_activity_are_kept(text, hour, minute):
    # Third review of B01.09: a whitelist after the minutes set these on the hour.
    source = datetime(2026, 11, 30, 7, tzinfo=BJ)
    [target] = reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source).targets
    assert (target.hour, target.minute) == (hour, minute)


@pytest.mark.parametrize("text,expected", [
    # B01.10: a day word in the content is not a second reminder.
    ("下午两点提醒我看下周计划", [(11, 30, 14, 0)]),
    ("晚上8点提醒我把明天的东西收拾好", [(11, 30, 20, 0)]),
    # A schedule clock before the request is narration.
    ("我8点上班，7点半叫我", [(11, 30, 7, 30)]),
    ("明天我8点上班，7点半叫我", [(12, 1, 7, 30)]),
    ("我8点就起了，9点提醒我", [(11, 30, 9, 0)]),
    ("明天下午，3点提醒我", [(12, 1, 15, 0)]),
    # Several requests, or a time after the request, keep the whole message.
    ("8点吃药，9点开会提醒我", [(11, 30, 8, 0), (11, 30, 9, 0)]),
    ("8点提醒我吃药然后9点提醒我睡觉", [(11, 30, 8, 0), (11, 30, 9, 0)]),
    ("下午3点提醒我，明天也是", [(11, 30, 15, 0), (12, 1, 0, 0)]),
    ("提醒我明天下午两点开会", [(12, 1, 14, 0)]),
])
def test_only_the_request_clause_sets_the_time(text, expected):
    source = datetime(2026, 11, 30, 6, tzinfo=BJ)
    targets = reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source,
        allow_multiple=True).targets
    assert [(t.month, t.day, t.hour, t.minute) for t in targets] == expected, text


@pytest.mark.parametrize("text", [
    "下周一我8点上班，7点半叫我",  # another day: the earlier clause is not only a clock
    "今天8点上班，明天9点上班，7点叫我",
    "晚上我8点下班，9点提醒我",
])
def test_an_unclear_earlier_clause_keeps_the_whole_message(text):
    source = datetime(2026, 11, 30, 6, tzinfo=BJ)
    assert reminders.reminder_clause(text, source) == text


@pytest.mark.parametrize("text,now_hour,day,hour", [
    ("傍晚5点提醒我收衣服", 10, 30, 17),
    ("夜里11点提醒我关灯", 10, 30, 23),
    ("早晨8点提醒我", 6, 30, 8),
    ("中午1点提醒我", 10, 30, 13),
    # After midnight, said in the day: the coming night. Said before dawn: tonight's.
    ("晚上1点提醒我", 10, 1, 1),
    ("夜里2点提醒我", 10, 1, 2),
    ("晚上3点提醒我", 1, 30, 3),
])
def test_period_words_set_the_hour(text, now_hour, day, hour):
    source = datetime(2026, 11, 30, now_hour, tzinfo=BJ)
    [target] = reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source).targets
    assert (target.day, target.hour) == (day, hour), text


@pytest.mark.parametrize("hour", [1, 5, 10, 23])
def test_a_named_night_counts_from_its_day(hour):
    # Review of B01.10: before dawn 昨晚1点 was read a day early.
    from app.services.time_domain.query import resolve_temporal_query

    source = datetime(2026, 11, 30, hour, tzinfo=BJ)
    for text, expected in (("我昨晚1点才睡着", (11, 30, 1)), ("昨天晚上2点我在干嘛", (11, 30, 2)),
                           ("今晚1点", (12, 1, 1)), ("明晚1点", (12, 2, 1)), ("昨晚12点", (11, 30, 0))):
        [e] = resolve_temporal_query(text, anchor=source, anchor_source="persisted_message").expressions
        assert (e.start.month, e.start.day, e.start.hour) == expected, text


@pytest.mark.parametrize("text", ["我夜里2点醒了一次", "我晚上2点睡的"])
def test_a_past_night_clock_is_not_moved_to_tomorrow(text):
    # Review of B01.10: only reminders look forward; recording keeps the past night.
    from app.services.time_domain.parser import parse_time_expressions

    source = datetime(2026, 11, 30, 10, tzinfo=BJ)
    [e] = parse_time_expressions(text, now=source)
    assert (e.start.day, e.start.hour, e.is_future) == (30, 2, False)


def test_night_twelve_and_dusk_follow_the_evening():
    source = datetime(2026, 11, 30, 10, tzinfo=BJ)
    [target] = reminders.resolve_reminder_targets(
        "夜里12点半提醒我", statement_at=source, statement_end_at=source, now=source).targets
    assert (target.day, target.hour, target.minute) == (1, 0, 30)
    evening = datetime(2026, 11, 30, 18, tzinfo=BJ)
    assert reminders.passed_clock("傍晚5点提醒我收衣服", statement_at=evening)


@pytest.mark.parametrize("text,expected", [
    # B01.11: the request verb repeated inside the content.
    ("下午两点提醒我叫我看下周计划", [(11, 30, 14, 0)]),
    # A schedule clock after the request is narration too.
    ("7点半叫我，8点上班", [(11, 30, 7, 30)]),
    ("7点半叫我，我8点上班", [(11, 30, 7, 30)]),
    # A day word in a later clause is the content unless it asks again.
    ("下午两点提醒我，明天交报告", [(11, 30, 14, 0)]),
    ("下午两点提醒我：明天交报告", [(11, 30, 14, 0)]),
    ("下午两点提醒我，下周要交报告", [(11, 30, 14, 0)]),
    ("下午3点提醒我，明天再提醒一次", [(11, 30, 15, 0), (12, 1, 0, 0)]),
    ("8点提醒我吃药，9点提醒我睡觉", [(11, 30, 8, 0), (11, 30, 9, 0)]),
    # Just before a late bedtime is the evening.
    ("我12点睡，11点半提醒我", [(11, 30, 23, 30)]),
    ("我11点睡，10点半提醒我", [(11, 30, 22, 30)]),
    ("我12点下班，11点半提醒我", [(11, 30, 11, 30)]),
    ("我1点睡，12点半提醒我", [(11, 30, 12, 30)]),
    ("我12点睡，早上11点半提醒我", [(11, 30, 11, 30)]),
])
def test_request_clause_follow_up(text, expected):
    source = datetime(2026, 11, 30, 6, tzinfo=BJ)
    targets = reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source,
        allow_multiple=True).targets
    assert [(t.month, t.day, t.hour, t.minute) for t in targets] == expected, text


@pytest.mark.parametrize(("hour", "text", "expected"), [
    (6, "我9点睡，7点叫醒我", [(11, 30, 7, 0)]),
    (6, "我11点睡，8点叫我起床", [(11, 30, 8, 0)]),
    (6, "我12点睡，12点提醒我", [(11, 30, 12, 0)]),
    (7, "我10点睡，9点提醒我", [(11, 30, 21, 0)]),
    (6, "我12点睡，11点半提醒我，上午", [(11, 30, 11, 30)]),
    (7, "我10点睡，9点提醒我。早上", [(11, 30, 9, 0)]),
    (6, "下午两点提醒我，12月5号提醒我交报告", [(11, 30, 14, 0), (12, 5, 0, 0)]),
    (6, "下午两点提醒我，明天下午", [(11, 30, 14, 0), (12, 1, 0, 0)]),
    (6, "下午两点提醒我，以及明天", [(11, 30, 14, 0), (12, 1, 0, 0)]),
    (6, "下午两点提醒我，明天还要交报告", [(11, 30, 14, 0)]),
    (6, "下午两点提醒我，明天也得早起", [(11, 30, 14, 0)]),
    (6, "下午两点提醒我，明天不用提醒", [(11, 30, 14, 0)]),
])
def test_request_clause_review_cases(hour, text, expected):
    source = datetime(2026, 11, 30, hour, tzinfo=BJ)
    targets = reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source,
        allow_multiple=True).targets
    assert [(t.month, t.day, t.hour, t.minute) for t in targets] == expected, text


@pytest.mark.parametrize(("hour", "text", "expected"), [
    (22, "刚才说的明天早上8点提醒我", [(12, 1, 8, 0)]),
    (6, "刚才说的明天早上8点提醒我", [(12, 1, 8, 0)]),
    (6, "就按刚才说的早上8点提醒我", [(11, 30, 8, 0)]),
    (6, "刚才那个早上8点叫我", [(11, 30, 8, 0)]),
    (22, "刚才说的早上8点提醒我", []),  # passed today: left to the main reply
])
def test_earlier_mention_is_not_the_time(hour, text, expected):
    source = datetime(2026, 11, 30, hour, tzinfo=BJ)
    targets = reminders.resolve_reminder_targets(
        text, statement_at=source, statement_end_at=source, now=source,
        allow_multiple=True).targets
    assert [(t.month, t.day, t.hour, t.minute) for t in targets] == expected, text
