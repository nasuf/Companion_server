"""时间解析器。

Spec Part 5 §3.1: 识别用户消息中的显式时间表述，转换为标准时间范围。
纯规则引擎，不调大模型。

spec 明确模糊时间词（"小时候/几年前/以前/当时"）不做处理 — 无法
落成确定的时间范围，勉强解析成 20 年跨度会污染 occur_time 过滤。
"""

from __future__ import annotations

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime, timedelta, time, timezone

from app.services.schedule_domain import holiday_cache
from app.services.time_domain.clock import _TZ, _now_corrected, ensure_aware
from app.services.time_domain.timestamps import EndBoundary, exclusive_end

_WEEKDAY_CN = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}

# Part 5 §3.1 相对时间段默认映射 (严格对齐 spec 表格 7 项).
# 深夜 = 次日 00:00-06:00, 在调用方决定是否要把日期 +1.
_PERIOD_HOURS = {
    "凌晨": (0, 6),
    "早上": (6, 9),
    "早晨": (6, 9),
    "上午": (9, 12),
    "中午": (12, 14),
    "下午": (14, 18),
    "晚上": (18, 24),
    "深夜": (0, 6),    # 实际语义指次日 0-6, 解析时由调用方决定 +1 天
}

# 标记需要"次日"语义的时段
_NEXT_DAY_PERIODS = {"深夜"}

# 相对日期词（按长度降序，确保"大前天"优先于"前天"匹配）
_RELATIVE_DAYS: list[tuple[str, int]] = sorted(
    [("今天", 0), ("明天", 1), ("后天", 2), ("大后天", 3),
     ("昨天", -1), ("前天", -2), ("大前天", -3)],
    key=lambda x: len(x[0]), reverse=True,
)

# Pre-compiled patterns for hot path
# “上周一共三次”中的“一共”是数量副词，不是星期一。
# 日/周匹配共用边界，避免排除星期一后又漏掉整周；“周一共进午餐”
# 中的“共进/共同/共享/共建/共事/共鸣”不是数量副词，仍保留星期一。
# 逗号等明确分隔不受影响。
_WEEKDAY_TOKEN = r"(?:一(?!共(?![进同享建事鸣]))|[二三四五六日天])"
_WEEK_PAT = re.compile(rf"(上上?|下下?|这|本)(?:个)?周({_WEEKDAY_TOKEN})")
_WEEK_RANGE_PAT = re.compile(rf"(上上|下下|上|下|这|本)(?:个)?周(?!{_WEEKDAY_TOKEN}|末)")
_WEEKEND_PAT = re.compile(r"(上上|下下|上|下|这|本)?(?:个)?周末")
_DATE_PAT = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
# 带年份的显性日期: 2026-08-23 / 2026/8/23 / 2026年8月9日 / 2026 年 8 月 9 日.
# _DATE_PAT 只认无年份的紧凑写法, 漏了这些 —— 而结构化事件记忆 (送礼/红包/时间
# 胶囊, offerings.py) 的 content 恰恰用 ISO 前缀。2026-08 生产实测: user 侧靠
# statement_time 兜底的候选里 14% 栽在这类 content 上 (事件日被错标成说话日)。
# 必须在 _DATE_PAT 之前解析并注册 span, _add 的 span 去重会自动挡掉 _DATE_PAT
# 对 "8月9日" 子串的重复匹配 (那会用错年份)。
_ISO_DATE_PAT = re.compile(r"(\d{4})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*[日号]?")
_YEAR_PAT = re.compile(r"(去年|前年|今年)(?:(\d{1,2}|十[一二]?|[一二三四五六七八九])月)?")
# 不带年份的月份: "九月份" "9月" "十二月"。排除 "个月" "第3月" "这一月" "二十一月" 等,
# 也排除后面紧跟数字/天/大的说法 ("三月三" "八月十五" "五月天" "6月18大促") 和农历月份。
_BARE_MONTH_PAT = re.compile(
    r"(?<![\d年个第十两零这每一二三四五六七八九])(1[0-2]|[1-9]|十[一二]?|[一二三四五六七八九])\s*月份?"
    r"(?![\d一二三四五六七八九十两]|\s*[日号天大是不])"
)
_LUNAR_PREFIX = re.compile(r"(?:农历|阴历|旧历)\s*$")
# 只给聊天读路径的年份说法: "明年三月" "2024年" "今年上半年"。写路径 (提醒等) 不认,
# 免得"明年生日提醒我"被当成整年的一个时段去建提醒。
_READ_YEAR_PAT = re.compile(
    r"(明年|后年|今年|去年|前年|(?<!\d)\d{4}\s*年)\s*(上半年|下半年)?"
    r"(?:\s*(1[0-2]|0?[1-9]|十[一二]?|[一二三四五六七八九])\s*月份?)?(?!\s*\d{1,2}\s*[日号])"
)
_HALF_ONLY_PAT = re.compile(r"(?<![年\d])(上半年|下半年)")
# 还没到的月份算今年还是去年: 问句里明说了打算/计划才算今年 (整词, 不按单字)。
_FUTURE_PLAN_WORDS = re.compile(r"打算|计划|准备|安排|要去|要搬|要换|会去|将要")
_YEAR_MONTH_PAT = re.compile(r"(\d{4})\s*年\s*(1[0-2]|0?[1-9])\s*月份?(?!\s*\d{1,2}\s*[日号])")
_HOUR_PAT = re.compile(r"(?:(早上|早晨|上午|中午|下午|傍晚|晚上|夜里|凌晨))?(\d{1,2})[点时](?:(\d{1,2})分?)?")
# 相对偏移: "3天后 / 2小时前 / 15分钟之后 / 两个月前 / 半年前 / 十五天前"
#
# 「个」必须可选: 原来的模式是 数字+单位+前后, 于是"两月前"能解析而**"两个月前"
# 不能** —— 恰好把没人这么说的写法支持了, 把日常说法漏了。同理"半个月前"。
# 「年」原本整个缺失, 而"一年前"和"去年"是两回事 (前者是相对今天, 后者是自然年)。
_REL_OFFSET_PAT = re.compile(
    r"([一二三四五六七八九十百两半\d]{1,4})\s*个?\s*(分钟|小时|天|周|月|年)(?:之)?(前|后)"
)
_QUICK_TIME_PAT = re.compile(
    r"[今昨明前后]天|[上下这本]周|周末|[上下这]个月"
    r"|\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}"  # ISO/带年份日期, 与 _ISO_DATE_PAT 同步
    r"|\d{1,2}\s*月\s*\d{1,2}\s*[日号]|\d{1,2}[点时]"
    r"|去年|前年|今年|大[前后]天"
    r"|\d{1,2}\s*月份?|[一二三四五六七八九十]{1,2}月份"  # 月份, 与 _YEAR_MONTH_PAT/_BARE_MONTH_PAT 同步
    r"|明年|后年|上半年|下半年|\d{4}\s*年"
    r"|早上|上午|中午|下午|晚上|凌晨"
    # 必须与 _REL_OFFSET_PAT 保持同步 —— 这是 has_explicit_time 的快速闸门,
    # 它漏了的表达连解析都不会被调用。
    r"|[一二三四五六七八九十百两半\d]{1,4}\s*个?\s*(?:分钟|小时|天|周|月|年)(?:之)?[前后]"
)

# "N年前" 里 N 的上限。超过它的数字是年份字面量而不是时间跨度 ——
# 中文的"2024年前"是"2024 年之前", 不是"2024 年那么久以前"。
_MAX_YEARS_AGO = 200

_CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}


def _parse_cn_number(s: str) -> int | None:
    """解析中文或阿拉伯数字（0-99 足够覆盖常见相对时间表达）。"""
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    # X十
    if len(s) == 2 and s[1] == "十" and s[0] in _CN_DIGIT:
        return _CN_DIGIT[s[0]] * 10
    # 十X
    if len(s) == 2 and s[0] == "十" and s[1] in _CN_DIGIT:
        return 10 + _CN_DIGIT[s[1]]
    # X十Y
    if (len(s) == 3 and s[1] == "十"
        and s[0] in _CN_DIGIT and s[2] in _CN_DIGIT):
        return _CN_DIGIT[s[0]] * 10 + _CN_DIGIT[s[2]]
    # 单字
    if len(s) == 1 and s in _CN_DIGIT:
        return _CN_DIGIT[s]
    return None

def normalize_clock_words(text: str) -> str:
    """Chinese clock numerals to digits (三点半 → 3点30分).

    _HOUR_PAT only reads digit clocks. Without this, 三点 degrades silently into
    a broad afternoon range and 八点半 loses its half hour.
    """
    text = re.sub(r"([零一二三四五六七八九十两]{1,3})(点|时)",
                  lambda m: str(_parse_cn_number(m[1])) + m[2], text)
    text = re.sub(r"(?<=[点时])([零一二三四五六七八九十两]{1,3})分",
                  lambda m: str(_parse_cn_number(m[1])) + "分", text)
    # 九点四十五 / 十点十五: spoken minutes without 分. Two or more numerals with
    # a 十, so 八点五 (8:05 or 8:50?) stays unread.
    # Not before a counter: 第九点十五条, 九点十周年, 七点十一路, 九点二十几.
    # A whitelist dropped the minutes of 九点二十出发 / 八点四十五的闹钟 instead.
    text = re.sub(r"(?<=\d[点时])([一二三四五]?十[一二三四五六七八九]?)"
                  r"(?![零一二三四五六七八九十两\d]"
                  r"|集(?!合)|[分秒钟个天点时号日月周年路届期班条块元岁几多人次件位张页篇本层楼度米斤克])",
                  lambda m: f"{_parse_cn_number(m[1])}分", text)
    # 八点一刻 → 8点15分; 一刻钟 is a duration, not a clock reading.
    text = re.sub(r"(?<=[点时])一刻(?!钟)", "15分", text)
    text = re.sub(r"(?<=[点时])三刻(?!钟)", "45分", text)
    return re.sub(r"(?<=[点时])半", "30分", text)

_MONTH_MAP = [("这个月", 0), ("上个月", -1), ("下个月", 1)]

_PM_PERIODS = {"下午", "傍晚", "晚上", "夜里"}
# 晚上1点 / 夜里2点 are after midnight, not 13:00 / 14:00 (B01.10). Which night is
# left to the caller: "夜里2点醒了" is the past one, a reminder the coming one.
_NIGHT_PERIODS = {"晚上", "夜里"}


class TimeExpressionLimitExceeded(ValueError):
    """The complete result cannot fit the caller's parsing budget."""


@dataclass
class ParsedTime:
    original_text: str
    type: str  # absolute / relative / fuzzy
    start: datetime
    end: datetime
    confidence: float
    is_future: bool
    # Metadata only; legacy start/end values and scheduling behaviour stay intact.
    end_boundary: EndBoundary = "exclusive"

    @property
    def end_exclusive(self) -> datetime:
        return exclusive_end(self.end, self.end_boundary)


@dataclass
class TimeExtract:
    """Part 5 §3.1 双时间字段输出.

    spec §6.1 落库映射:
    - statement_time → memories.statement_time 列
    - event_times    → memories.occur_time 列 (取列表第一个或最相关的一条)

    statement_time: 用户说这句话的时间 (消息到达时刻)
    event_times:    事件时间范围列表 (可能多条: "昨天跟明天")
    """
    statement_time: datetime
    event_times: list[ParsedTime]


def parse_with_statement_time(
    message: str,
    now: datetime | None = None,
) -> TimeExtract:
    """spec Part 5 §3.1: 返回 (statement_time, event_time 列表).

    statement_time 取自调用时的 now (若未提供则用 NTP 修正后当前时间, 跟
    pipeline.py 提醒未来校验比较侧一致).
    调用方落库时, 把 event_times[0].start 写入 memories.occur_time,
    把 statement_time 写入 memories.statement_time.
    """
    ts = now or _now_corrected()
    return TimeExtract(
        statement_time=ts,
        event_times=parse_time_expressions(message, now=ts),
    )


def parse_time_expressions(
    message: str,
    now: datetime | None = None,
    *, calendar_timezone=None, all_occurrences: bool = False,
    max_results: int | None = None, bare_months: bool = False,
) -> list[ParsedTime]:
    """解析消息中的显式时间表述；超过可选预算时中止，不返回截断结果。

    bare_months: 认不带年份的月份 ("九月份")。只有聊天读路径的问句用; 提醒、录入
    这些写路径不认 (年份靠猜, 猜错就是一条错的提醒或错的事件时间)。"""
    now = now or _now_corrected()
    zone = calendar_timezone or _TZ
    if calendar_timezone is not None:
        # The read contract treats naive stored timestamps as UTC. Legacy
        # scheduling callers retain their existing local-clock convention.
        now = (now if now.tzinfo else now.replace(tzinfo=timezone.utc)).astimezone(zone)
    # A receipt's offset identifies an instant, not its business calendar.
    # Reminder/recording callers pass UTC while read queries pass the calendar
    # zone explicitly. Both must resolve the same local day, month and year.
    # Keep the original instant for elapsed offsets and future comparisons;
    # naive legacy inputs retain their existing local-calendar convention.
    today = (now.astimezone(zone) if now.tzinfo is not None else now).date()
    results: list[ParsedTime] = []
    used_spans: list[tuple[int, int]] = []

    def _add(text: str, start: datetime, end: datetime, typ: str, conf: float, span: tuple[int, int] | None = None,
             *, end_boundary: EndBoundary = "inclusive_microsecond") -> None:
        if span:
            for us, ue in used_spans:
                if span[0] < ue and span[1] > us:
                    return
            used_spans.append(span)
        # Stop at the first excess non-overlapping match: collecting all matches
        # before enforcing a bound makes repeated input quadratic in _add.
        if max_results is not None and len(results) >= max_results:
            raise TimeExpressionLimitExceeded
        results.append(ParsedTime(
            original_text=text,
            type=typ,
            start=start,
            end=end,
            confidence=conf,
            is_future=start > now,
            end_boundary=end_boundary,
        ))

    def _day_range(d: date) -> tuple[datetime, datetime]:
        return (
            datetime.combine(d, time.min, tzinfo=zone),
            datetime.combine(d, time.max, tzinfo=zone),
        )

    def _occurrences(word: str):
        matches = re.finditer(re.escape(word), message)
        # Read queries require every occurrence. Existing scheduling/recording
        # callers retain their first-occurrence behaviour.
        first = next(matches, None) if not all_occurrences else None
        return matches if all_occurrences else (() if first is None else (first,))

    # --- 1. 相对日期（长词优先，避免"大前天"被"前天"抢先匹配）---
    for word, delta in _RELATIVE_DAYS:
        for match in _occurrences(word):
            span = match.span()
            d = today + timedelta(days=delta)
            s, e = _day_range(d)
            _add(word, s, e, "relative", 0.95, span)

    # --- 1b. N 天后 / N 小时前 / 十五分钟后 等相对偏移 ---
    for m in _REL_OFFSET_PAT.finditer(message):
        num_str, unit, direction = m.group(1), m.group(2), m.group(3)
        if num_str == "半":
            # 换成更小单位的整数而不是让 _parse_cn_number 返回小数 —— 改它的返回
            # 类型会波及所有调用方, 而"半年=6个月"本身就比"0.5 年"更准确。
            half = {"年": (6, "月"), "月": (15, "天"), "天": (12, "小时"),
                    "小时": (30, "分钟")}.get(unit)
            if half is None:
                continue
            amount, unit = half
        else:
            amount = _parse_cn_number(num_str)
        if amount is None:
            continue
        if unit == "年" and abs(amount) > _MAX_YEARS_AGO:
            # "2024年前" 在中文里是"2024 年之前"(年份字面量), 不是"2024 年那么久
            # 以前"。不拦的话会算出公元 3 年写进 occur_time。
            # 人能说的相对年数不会超过百年级, 超了一定是年份。
            continue
        if direction == "前":
            amount = -amount
        target = now
        if unit == "分钟":
            target = (now.astimezone(timezone.utc) if calendar_timezone is not None else now) + timedelta(minutes=amount)
            s, e = target, target + timedelta(minutes=1)
        elif unit == "小时":
            target = (now.astimezone(timezone.utc) if calendar_timezone is not None else now) + timedelta(hours=amount)
            s, e = target, target + timedelta(hours=1)
        elif unit == "天":
            d = today + timedelta(days=amount)
            s, e = _day_range(d)
        elif unit == "周":
            d = today + timedelta(weeks=amount)
            s, e = _day_range(d)
        else:
            # 月/年按近似天数折算。这两个单位天生是模糊的 —— 说"两个月前"的人不是
            # 指那一天, 所以 end 往后放宽一个单位, 检索时才圈得住。
            #
            # 只放宽 end 不动 start 是刻意的: 记忆录入侧 (pipeline) 只取 .start 存
            # occur_time, 检索侧 (hybrid) 才用整个区间。这样加宽只影响检索, 不会让
            # 提醒提前触发, 也不会把 occur_time 记偏。
            #
            # 放宽幅度固定 30 天而不是"一个单位": 按单位放宽的话"一年前"会得到
            # 整整 365 天的窗口 (一年前一直到今天), 那不是容错是把整段时间全捞。
            # 说"一年前"的人指的是那个时间点前后, 一个月的容差足够。
            step = 30 if unit == "月" else 365
            d = today + timedelta(days=step * amount)
            s, _ = _day_range(d)
            _, e = _day_range(d + timedelta(days=30))
        _add(m.group(), s, e, "relative", 0.88, m.span(),
             end_boundary="exclusive" if unit in {"分钟", "小时"} else "inclusive_microsecond")

    # --- 2. 相对周 ---
    for m in _WEEK_PAT.finditer(message):
        prefix, wd = m.group(1), m.group(2)
        target_wd = _WEEKDAY_CN.get(wd)
        if target_wd is None:
            continue
        current_wd = today.weekday()
        diff = target_wd - current_wd
        if prefix == "这":
            pass
        elif prefix == "下":
            diff += 7
        elif prefix == "下下":
            diff += 14
        elif prefix == "上":
            diff -= 7
        elif prefix == "上上":
            diff -= 14
        d = today + timedelta(days=diff)
        s, e = _day_range(d)
        _add(m.group(), s, e, "relative", 0.9, m.span())

    # --- 2b. 整周 / 周末范围 ---
    def _week_offset(prefix: str | None) -> int:
        if prefix == "上上":
            return -2
        if prefix == "上":
            return -1
        if prefix == "下":
            return 1
        if prefix == "下下":
            return 2
        return 0

    monday = today - timedelta(days=today.weekday())
    for m in _WEEK_RANGE_PAT.finditer(message):
        prefix = m.group(1)
        start_day = monday + timedelta(weeks=_week_offset(prefix))
        end_day = start_day + timedelta(days=6)
        s = datetime.combine(start_day, time.min, tzinfo=zone)
        e = datetime.combine(end_day, time.max, tzinfo=zone)
        _add(m.group(), s, e, "relative", 0.82, m.span())

    for m in _WEEKEND_PAT.finditer(message):
        prefix = m.group(1)
        start_day = monday + timedelta(weeks=_week_offset(prefix), days=5)
        end_day = start_day + timedelta(days=1)
        s = datetime.combine(start_day, time.min, tzinfo=zone)
        e = datetime.combine(end_day, time.max, tzinfo=zone)
        _add(m.group(), s, e, "relative", 0.82, m.span())

    # --- 3. 相对月 ---
    for word, delta in _MONTH_MAP:
        for match in _occurrences(word):
            span = match.span()
            year = today.year
            month = today.month + delta
            if month < 1:
                month += 12
                year -= 1
            elif month > 12:
                month -= 12
                year += 1
            _, last_day = monthrange(year, month)
            s = datetime(year, month, 1, tzinfo=zone)
            e = datetime(year, month, last_day, 23, 59, 59, tzinfo=zone)
            _add(word, s, e, "relative", 0.85, span, end_boundary="inclusive_second")

    # --- 4a. 带年份的显性日期 (2026-08-23 / 2026年8月9日). 必须在 4. 之前, 让
    #         _add 的 span 去重挡掉下面 _DATE_PAT 对 "8月9日" 子串的重复(错年份)匹配 ---
    for m in _ISO_DATE_PAT.finditer(message):
        yr, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            d = date(yr, month, day)
        except ValueError:
            continue
        s, e = _day_range(d)
        _add(m.group(), s, e, "absolute", 0.95, m.span())

    # --- 4. X月X日/号 ---
    for m in _DATE_PAT.finditer(message):
        month, day = int(m.group(1)), int(m.group(2))
        year = today.year
        try:
            d = date(year, month, day)
        except ValueError:
            continue
        if d < today and (today - d).days > 180:
            d = date(year + 1, month, day)
        s, e = _day_range(d)
        _add(m.group(), s, e, "absolute", 0.9, m.span())

    # --- 5. 去年/前年/今年 + 可选月份 ---
    for m in (_READ_YEAR_PAT.finditer(message) if bare_months else ()):
        word, half, month_word = m.group(1), m.group(2), m.group(3)
        if not (half or month_word or word.endswith("年") and word[0].isdigit() or word in ("明年", "后年")):
            continue  # 今年/去年 整年由原有规则处理
        offsets = {"明年": 1, "后年": 2, "今年": 0, "去年": -1, "前年": -2}
        year = today.year + offsets[word] if word in offsets else int(re.sub(r"\D", "", word))
        if not 1900 <= year <= 2100:
            continue
        if month_word:
            month = int(month_word) if month_word.isdigit() else _parse_cn_number(month_word)
            if not month or not 1 <= month <= 12:
                continue
            first, last = month, month
        elif half:
            first, last = (1, 6) if half == "上半年" else (7, 12)
        else:
            first, last = 1, 12
        _, last_day = monthrange(year, last)
        _add(m.group(), datetime(year, first, 1, tzinfo=zone),
             datetime(year, last, last_day, 23, 59, 59, tzinfo=zone),
             "absolute", 0.85, m.span(), end_boundary="inclusive_second")
    for m in (_HALF_ONLY_PAT.finditer(message) if bare_months else ()):
        first, last = (1, 6) if m.group(1) == "上半年" else (7, 12)
        _, last_day = monthrange(today.year, last)
        _add(m.group(), datetime(today.year, first, 1, tzinfo=zone),
             datetime(today.year, last, last_day, 23, 59, 59, tzinfo=zone),
             "absolute", 0.8, m.span(), end_boundary="inclusive_second")
    for m in _YEAR_PAT.finditer(message):
        prefix = m.group(1)
        month_str = m.group(2)
        if month_str and not month_str.isdigit():
            month_str = str(_parse_cn_number(month_str))
        year = today.year
        if prefix == "去年":
            year -= 1
        elif prefix == "前年":
            year -= 2
        if month_str:
            month = int(month_str)
            _, last_day = monthrange(year, month)
            s = datetime(year, month, 1, tzinfo=zone)
            e = datetime(year, month, last_day, 23, 59, 59, tzinfo=zone)
        else:
            s = datetime(year, 1, 1, tzinfo=zone)
            e = datetime(year, 12, 31, 23, 59, 59, tzinfo=zone)
        _add(m.group(), s, e, "absolute", 0.85, m.span(), end_boundary="inclusive_second")

    # --- 5b. 带年份 / 不带年份的月份 ---
    # 不带年份: 已过去或就是本月 → 今年; 还没到的月份, 问句明说打算/计划才是今年,
    # 否则多半在说去年 ("十二月份我在哪上班" 在十一月问的是去年十二月)。
    for m in _YEAR_MONTH_PAT.finditer(message):
        year, month = int(m.group(1)), int(m.group(2))
        if 1900 <= year <= 2100:
            _, last_day = monthrange(year, month)
            _add(m.group(), datetime(year, month, 1, tzinfo=zone),
                 datetime(year, month, last_day, 23, 59, 59, tzinfo=zone),
                 "absolute", 0.85, m.span(), end_boundary="inclusive_second")
    for m in (_BARE_MONTH_PAT.finditer(message) if bare_months else ()):
        month = _parse_cn_number(m.group(1))
        if month is None or not 1 <= month <= 12 or _LUNAR_PREFIX.search(message[:m.start()]):
            continue
        year = today.year
        if month > today.month and not _FUTURE_PLAN_WORDS.search(message):
            year -= 1
        _, last_day = monthrange(year, month)
        s = datetime(year, month, 1, tzinfo=zone)
        e = datetime(year, month, last_day, 23, 59, 59, tzinfo=zone)
        _add(m.group(), s, e, "absolute", 0.8, m.span(), end_boundary="inclusive_second")

    # --- 6. 时间点 X点/时 ---
    for m in _HOUR_PAT.finditer(message):
        period = m.group(1)
        hour = int(m.group(2))
        minute = int(m.group(3)) if m.group(3) else 0
        # spec §3.1 "晚上 12 点" 语义对齐"深夜次日 00:00", 而不是中午
        if period in _NIGHT_PERIODS and hour == 12:
            anchor_day = today + timedelta(days=1)
            dt = datetime.combine(anchor_day, time(0, minute), tzinfo=zone)
            _add(m.group(), dt, dt + timedelta(hours=1), "absolute", 0.85, m.span(), end_boundary="exclusive")
            continue
        if period in _NIGHT_PERIODS and hour < 6:
            pass
        elif period == "中午" and 1 <= hour <= 2:
            hour += 12
        elif period and period in _PM_PERIODS and hour < 12:
            hour += 12
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            dt = datetime.combine(today, time(hour, minute), tzinfo=zone)
            _add(m.group(), dt, dt + timedelta(hours=1), "absolute", 0.8, m.span(), end_boundary="exclusive")

    # --- 7. 时间段词 ---
    for period_name, (h_start, h_end) in _PERIOD_HOURS.items():
        matches = tuple(_occurrences(period_name))
        if not matches:
            continue
        # spec §3.1: "深夜" 语义 = 次日 00:00-06:00
        anchor_day = today + timedelta(days=1) if period_name in _NEXT_DAY_PERIODS else today
        # 处理 18-24 这种 end=24 不是合法 hour, 改用次日 00:00 作为闭区间
        if h_end >= 24:
            s = datetime.combine(anchor_day, time(h_start, 0), tzinfo=zone)
            e = datetime.combine(anchor_day + timedelta(days=1), time(0, 0), tzinfo=zone) - timedelta(seconds=1)
        else:
            s = datetime.combine(anchor_day, time(h_start, 0), tzinfo=zone)
            e = datetime.combine(anchor_day, time(h_end - 1, 59, 59), tzinfo=zone)
        for match in matches:
            _add(period_name, s, e, "relative", 0.6, match.span(), end_boundary="inclusive_second")

    # --- 8. 节日名称 ---
    for holiday_name in holiday_cache.all_known_names():
        idx = message.find(holiday_name)
        if idx == -1:
            continue
        span = (idx, idx + len(holiday_name))
        dates = holiday_cache.list_dates_for_name(holiday_name)
        best = _nearest_holiday_date(dates, today)
        if best:
            d_found = best
            s, e = _day_range(d_found)
            prefix_text = message[max(0, idx - 3):idx]
            if "去年" in prefix_text:
                d_prev = date(d_found.year - 1, d_found.month, d_found.day)
                s, e = _day_range(d_prev)
            _add(holiday_name, s, e, "absolute", 0.85, span)

    # spec §3.1 明确不处理模糊时间词（小时候 / 以前 / 之前 / 当时）。

    return results


def _nearest_holiday_date(dates: list[date], today: date) -> date | None:
    """从候选日期中找距今最近的一个（优先当年或最近过去年份）。"""
    best: date | None = None
    best_diff = float("inf")
    for d in dates:
        diff = abs((d - today).days)
        if diff < best_diff:
            best, best_diff = d, diff
    return best


def has_explicit_time(message: str) -> bool:
    """快速判断消息是否包含显式时间表述（无需完整解析）。"""
    return bool(_QUICK_TIME_PAT.search(message))


# RECORD_REQUEST 上下文专用宽松正则: 允许 "X 分钟/小时/天/周" 省略 "前/后" 字.
# 严格 _REL_OFFSET_PAT 要求 "前|后" 防 "我等了一分钟" 误匹配, 但 RECORD_REQUEST
# intent 已确认是用户设提醒, 大概率 "X 分钟" = "X 分钟后". 此 helper 仅在调用方
# 显式表态"上下文是 reminder 设置"时使用.
_LOOSE_OFFSET_PAT = re.compile(
    r"([一二三四五六七八九十百两\d]{1,4})\s*(秒|分钟|小时|天|周)"
)


def parse_loose_offset(
    message: str, now: datetime, *, default_direction: str = "后",
) -> datetime | None:
    """RECORD_REQUEST 等"已知用户在设时间"的上下文里, 宽松提取 "X 时长" 当作
    `+ default_direction` (通常为 "后"). 返回 future datetime 或 None.

    跟 `parse_time_expressions` 的区别:
    - 严格 parser 要求"前/后" 后缀, 防止"我等了一分钟" 这种非时间表达被误匹配
    - 本 helper **不要求**后缀, 假设调用方上下文已确认意图

    支持中文数字 (一/两/十/十五/二十) + 阿拉伯数字 (1/30/180).
    """
    if default_direction not in ("前", "后"):
        return None
    m = _LOOSE_OFFSET_PAT.search(message)
    if not m:
        return None
    amount = _parse_cn_number(m.group(1))
    if amount is None or amount <= 0:
        return None
    unit = m.group(2)
    sign = -1 if default_direction == "前" else 1
    if unit == "秒":
        delta = timedelta(seconds=sign * amount)
    elif unit == "分钟":
        delta = timedelta(minutes=sign * amount)
    elif unit == "小时":
        delta = timedelta(hours=sign * amount)
    elif unit == "天":
        delta = timedelta(days=sign * amount)
    elif unit == "周":
        delta = timedelta(weeks=sign * amount)
    else:
        return None
    return now + delta


# 明确指向久远过去的词 —— 这些记忆的 statement_time 不能当事件时间用 (会把
# "小时候在苏州长大" 标成今天)。单一真理来源: retrieval/timeline.py 从这里 import
# (原本各存一份, 迟早漂)。改这里要同步跑 evals/temporal_recall。
VAGUE_PAST_RE = re.compile(r"小时候|童年|少年时|以前|从前|当年|那时候|很久以前|上学时|读书时")

# occur_time 可兜底的主类目 (事件类)。身份/偏好/思维是稳定事实, 没有"发生时刻"。
_DATEABLE_MAIN = ("生活", "情绪")


def resolve_occur_time(
    content: str,
    *,
    statement_time: datetime | None,
    main_category: str | None,
    sub_category: str | None = None,
    provenance: str | None = None,
) -> datetime | None:
    """事件类记忆的 occur_time 三层解析。上游已给出 occur_time 时不该调用本函数。

    背景 (2026-08 生产诊断): 事件类记忆 (生活/情绪) 里 user 侧只有 6-7% 填了
    occur_time, 因为抽取产出的是剥掉时间词的摘要 ("用户喜欢吃酸菜鱼"), 规则引擎
    在 content 上几乎抓不到东西 (user 侧 1%)。真正的杠杆是 statement_time 兜底
    (event ≈ 说到它的时刻, 见 Beyond Dialogue Time, arXiv:2601.07468), 实测能
    覆盖 99%。三层:

      Tier A  content 里有显性日期 → 相对 statement_time 解析 (含 ISO/带年份,
              见 _ISO_DATE_PAT)。精确, 抓得住 "8月9日埋的时间胶囊" 这类事件≠说话日。
      Tier B  无显性日期 → occur_time = statement_time (事件≈说话时刻)。

    返回 None 的情形 (刻意不猜, 错的 occur_time 比空的更糟 —— 会让下游算出完全
    错误的间隔):
      - 非事件类主类目 (身份/偏好/思维)
      - sub="提醒" (必须由上游给精确未来时间, 绝不能退到"现在")
      - provenance=profile_seed (建号往事叙事, 事件≠建号时刻)
      - content 含"远过去"词 (小时候/几年前…, VAGUE_PAST_RE)
    """
    if main_category not in _DATEABLE_MAIN:
        return None
    if sub_category == "提醒":
        return None
    if provenance == "profile_seed":
        return None
    base = statement_time or _now_corrected()
    # Tier A: content 里的**显性日历日期** (ISO / X月X日 / 年+月), 相对说话时刻解析。
    #
    # 刻意只认日历日期, 不认相对词 (明天/周末/一周前) 和纯时段 (晚上/下午): 摘要里
    # 的相对词往往是"提到的计划"而非"事件本身" —— "晚上视频聊周末约饭" 的事件是
    # 今晚视频, 把 occur_time 标成周末就错了。日历日期 (送礼/红包/时间胶囊的 ISO
    # 前缀) 才是无歧义的事件日。相对/时段一律落到 Tier B (说话时刻), 那对摘要类
    # 记忆是更可辩护的默认。(聊天消息里真正的未来事件 "我明天面试" 由 pipeline 在
    # 上游解析原始消息时就已写好 occur_time, 到不了这里。)
    calendar = [
        p for p in parse_time_expressions(content or "", now=base)
        if _ISO_DATE_PAT.search(p.original_text)
        or _DATE_PAT.search(p.original_text)
        or (_YEAR_PAT.search(p.original_text) and "月" in p.original_text)
    ]
    if calendar:
        # 只取日历「日期」, 锚定在 UTC 12:00 落库。occur_time 列是 timestamp
        # without time zone, ORM 会把 aware datetime 转成 UTC 存 —— 若锚在 +08
        # 午夜 (parser 的 start), 转 UTC 后退到前一天 (2026-08 实测: "8月20日的
        # 红包" 被存成 08-19)。取当天正午 UTC 让日期在任何 ±小时偏移下都稳。
        d = max(calendar, key=lambda p: p.confidence).start.astimezone(_TZ).date()
        return datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc)
    # 远过去词: 说话时刻 ≠ 事件时刻, 不兜底。
    if content and VAGUE_PAST_RE.search(content):
        return None
    # Tier B: statement_time 兜底。
    return ensure_aware(base)
