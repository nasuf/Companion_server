"""RECORD_REQUEST 历史回归 phrase 清单 + prompt 结构守门.

背景: INTENT_UNIFIED_PROMPT 早期把 12 个具体 phrase 例子塞进 prompt 里防 LLM
误判 (commit af5e22a / 444ac7d 各打过一仗). prompt 越长 LLM 越当 lookup
table, 反而对未列出变体识别变差. 已收敛 prompt 至 3 行 + 4 个原型例子,
historical phrases 搬到本文件作:

1. **回归清单**: 想跑 LLM 集成验证时, 用 RECORD_REQUEST_MUST_HIT /
   RECORD_REQUEST_MUST_MISS 喂给真模型确认分类正确率.
2. **prompt 结构守门**: 单测验证 prompt 至少含 ontology hooks (设置/取消/改期 +
   disambiguation), 防 future 编辑误删核心信息让 LLM 退化.
"""

from __future__ import annotations

import pytest


# ═══════════════════════════════════════════════════════════════════
# 历史 phrase 清单 — 必须分类为 RECORD_REQUEST
# 每条括注是首次发现误判的 commit 或场景, 方便 future 反查.
# ═══════════════════════════════════════════════════════════════════

RECORD_REQUEST_MUST_HIT: tuple[tuple[str, str], ...] = (
    # 设置类
    ("提醒我喝水", "原型, 关键词级"),
    ("一分钟后提醒我喝水", "短期闹钟"),
    ("明天 8 点提醒我看升旗", "长期"),
    ("记得帮我盯着报告", "记得X"),
    ("X月X日是我生日", "重要日期"),
    ("下周二我面试", "无显式'提醒我'但有事项+时间"),
    ("每周一帮我盯着Y", "周期性"),
    ("每月 1 号交房租", "周期性 月"),
    # 取消类
    ("算了别提醒了", "af5e22a — 误归 RECORD_REQUEST + sub='计划查询'"),
    ("不用提醒X了", "显式取消"),
    ("取消那个提醒", "显式取消"),
    ("我吃过了", "隐式取消 (用户已做事项)"),
    ("已经做了", "隐式取消"),
    # 改期类
    ("把明天的提醒改到后天", "显式改期"),
    ("推迟到 9 点", "显式改期"),
    ("提前到 8 点", "显式改期"),
)


# ═══════════════════════════════════════════════════════════════════
# Disambiguation — 这些**不该**归 RECORD_REQUEST
# (容易跟"记录请求"混淆但语义不同的句子)
# ═══════════════════════════════════════════════════════════════════

RECORD_REQUEST_MUST_MISS: tuple[tuple[str, str, str], ...] = (
    # (phrase, expected_intent, why)
    ("你还记得我之前说的X吗", "日常交流", "普通记忆查询, 不是让 AI 记, 也不是久远记忆"),
    ("你记得我家在哪吗", "日常交流", "stable fact 查询 (走记忆路径), 不是 RECORD_REQUEST"),
    ("你明天有空吗", "计划查询", "问 AI 自己日程, 不是设提醒"),
    ("你周末忙吗", "计划查询", "问 AI 日程"),
    ("我累了想睡了", "终结意图", "结束对话, 不是设提醒"),
    ("你在干嘛", "询问当前状态", "问 AI 当前活动"),
)


def test_current_state_fast_path_is_narrow():
    """常见当前状态问句走本地 fast path；带未来/过去时间的仍交给 LLM。"""
    from app.services.chat.intent_dispatcher import (
        detect_current_state_fast_path,
        is_explicit_current_state_query,
    )

    assert detect_current_state_fast_path("你在干嘛呢")
    assert detect_current_state_fast_path("在忙吗")
    assert detect_current_state_fast_path("忙啥？")
    assert detect_current_state_fast_path("在忙吗\n干嘛呢")
    assert not detect_current_state_fast_path("你明天在干嘛")
    assert not detect_current_state_fast_path("你刚才在干嘛")
    assert not detect_current_state_fast_path("在忙吗\n我刚看完第二季")

    assert is_explicit_current_state_query("忙吗")
    assert is_explicit_current_state_query("你最近怎么样")
    assert is_explicit_current_state_query("在忙吗\n干嘛呢")
    assert is_explicit_current_state_query("你心情怎么样")
    assert not is_explicit_current_state_query("这么晚还能看到云啊")
    assert not is_explicit_current_state_query("你刚才说在看云？")
    assert not is_explicit_current_state_query("去过哪些城市呢")


@pytest.mark.parametrize("message", ["现在在干嘛呢？", "手头在忙什么呀？", "现在有空聊吗？",
                                     "你此刻在哪里呀？", "这会儿在做啥"])
def test_present_state_questions_without_you_stay_current_state(message):
    from app.services.chat.intent_dispatcher import is_explicit_current_state_query
    assert is_explicit_current_state_query(message)


@pytest.mark.parametrize("message", [
    "那只猫现在怎么样了",      # state of something else
    "他现在在干嘛",            # a third party
    "她这会儿在哪",
    "我现在在哪儿？",          # the user is the subject
    "你刚才说现在在忙什么来着",  # follow-up about the previous reply
    "现在",                    # no predicate
    "什么花呀", "大概内容是啥", "去哪里上班",
])
def test_follow_ups_and_third_parties_are_still_demoted(message):
    from app.services.chat.intent_dispatcher import is_explicit_current_state_query
    assert not is_explicit_current_state_query(message)


def test_l3_recall_requires_explicit_oldness():
    """普通 "上次/之前说过" 记忆查询走日常交流; 只有明确久远才进 L3。"""
    from app.services.chat.intent_dispatcher import is_explicit_l3_recall_query

    assert not is_explicit_l3_recall_query("你记得我上次和你说的那家书店吗")
    assert not is_explicit_l3_recall_query("你还记得我之前说的X吗")
    assert not is_explicit_l3_recall_query("你记得我家在哪吗")
    assert not is_explicit_l3_recall_query("去年上映的那个电影你看了吗")

    assert is_explicit_l3_recall_query("你还记得半年前我说的X吗")
    assert is_explicit_l3_recall_query("你能想起更早之前我说的事吗")
    assert is_explicit_l3_recall_query("第一次见面我说过什么")


def test_record_request_action_classifier_separates_memory_from_reminder():
    """RECORD_REQUEST 二级分流不能把所有“记”都当成提醒。"""
    from app.services.chat.intent_handlers import classify_record_request_action

    assert classify_record_request_action(
        "你可以记住我会用书店、咖啡、散步这种东西给自己回血。"
    ) == "memory_note"
    assert classify_record_request_action(
        "记一下：我处理关系时会倾向先保留余地"
    ) == "memory_note"
    assert classify_record_request_action("这句话我想记下来") == "self_note"
    assert classify_record_request_action(
        "你帮我把它压缩成一句我能贴在备忘录里的话"
    ) == "self_note"
    assert classify_record_request_action("你记得我家在哪吗") == "none"
    assert classify_record_request_action("你还记得我喜欢的那个舞蹈家吗") == "none"
    assert classify_record_request_action("明天十点半提醒我练手冲") == "reminder"
    assert classify_record_request_action("提醒内容还是那句：练手冲") == "reminder_content"
    # 2026-11-16: a stated rest day was created as its own weekly reminder.
    assert classify_record_request_action("每周二 周五休息") == "none"
    assert classify_record_request_action("我周日不上班") == "none"
    assert classify_record_request_action("每天七点提醒我上班") == "reminder"
    assert classify_record_request_action("周五要开会") == "reminder"
    # A clock time is still the answer being asked for.
    assert classify_record_request_action("早上7点，周二周五休息") == "reminder"
    assert classify_record_request_action("7:00 周五休息") == "reminder"


def test_unbacked_reminder_promise_is_flagged_only_without_a_created_trigger():
    from app.services.chat.intent_handlers import unbacked_reminder_promise

    for reply in ("行 那我到点就喊你", "那我每天七点准时喊你", "好嘞，我给你记上啦"):
        assert unbacked_reminder_promise(reply, {}) is True
        assert unbacked_reminder_promise(
            reply, {"reminder_confirmation_time": {"creation_status": "created"}}) is False
        assert unbacked_reminder_promise(
            reply, {"reminder_direct_time": {"creation_status": "partial"}}) is False
    assert unbacked_reminder_promise(
        "到点就喊你", {"reminder_direct_time": {"creation_status": "failed"}}) is True
    assert unbacked_reminder_promise("今天好累呀", {}) is False
    assert unbacked_reminder_promise("", None) is False


# ═══════════════════════════════════════════════════════════════════
# Prompt 结构守门 — 防 future 编辑误删 ontology hooks
# ═══════════════════════════════════════════════════════════════════


def test_prompt_keeps_record_request_ontology_hooks():
    """RECORD_REQUEST 把 设置/取消/改期 三种语义统一到一个 intent 是非显然
    的设计决策 — LLM 默认会拆成 3 个不同 intent. prompt 必须显式把三类提到,
    否则 LLM 退化."""
    from app.services.prompting.defaults import INTENT_UNIFIED_PROMPT

    # 三类语义都必须在 prompt 里露面 (允许同义词)
    assert "设置" in INTENT_UNIFIED_PROMPT, (
        "RECORD_REQUEST 必须明示包含'设置'语义, 否则 LLM 不会归类设提醒类消息"
    )
    assert "取消" in INTENT_UNIFIED_PROMPT, (
        "RECORD_REQUEST 必须明示包含'取消'语义 — 用户'算了别提醒了'类消息"
        "默认会被归'日常交流', 必须 prompt 显式 cover"
    )
    assert "改期" in INTENT_UNIFIED_PROMPT, (
        "RECORD_REQUEST 必须明示包含'改期'语义"
    )


def test_prompt_keeps_disambiguation_against_recall():
    """'你还记得我X吗' 容易被错归 RECORD_REQUEST (字面有'记得'). prompt 必须
    带 disambiguation 把这类区分出去."""
    from app.services.prompting.defaults import INTENT_UNIFIED_PROMPT

    # 对应 RECORD_REQUEST 选项行附近必须有"不是"/"区分"类的反向 hint
    record_idx = INTENT_UNIFIED_PROMPT.find("记录请求")
    assert record_idx >= 0
    record_block = INTENT_UNIFIED_PROMPT[record_idx:record_idx + 400]
    has_disambig = any(
        kw in record_block for kw in ("不是这里", "区分", "调用久远记忆")
    )
    assert has_disambig, (
        "RECORD_REQUEST 选项必须带 disambiguation, 防 LLM 把'你还记得我X吗'"
        "类查询误归这里"
    )


def test_unified_prompt_record_request_is_concise():
    """防 prompt 退化为 lookup table: RECORD_REQUEST 选项段 ≤ 6 行 + ≤ 8 个例子.
    历史教训 (af5e22a / 444ac7d): 例子越多 LLM 越当 lookup, 反而对未列出
    变体识别变差. 维护时若想加例子, 先把对应的回归 phrase 加到本文件
    RECORD_REQUEST_MUST_HIT/MISS, 再决定是否真值得放 prompt."""
    from app.services.prompting.defaults import INTENT_UNIFIED_PROMPT

    record_idx = INTENT_UNIFIED_PROMPT.find("- 记录请求")
    assert record_idx >= 0
    # 找到下一个 "- " 顶级选项作为段结束
    next_opt = INTENT_UNIFIED_PROMPT.find("\n- ", record_idx + 1)
    block = INTENT_UNIFIED_PROMPT[record_idx:next_opt if next_opt > 0 else None]

    line_count = len([ln for ln in block.split("\n") if ln.strip()])
    assert line_count <= 6, (
        f"RECORD_REQUEST 选项段 {line_count} 行, 超过 6 行说明又在堆补丁 — "
        f"先把例子搬 tests/test_intent_record_request_phrases.py 再考虑加 prompt"
    )

    # 引号包围的例子数 (中文/英文引号都算)
    example_count = block.count('"') // 2 + block.count("'") // 2
    assert example_count <= 8, (
        f"RECORD_REQUEST 选项段含 {example_count} 个例子, 超过 8 个 — 同上"
    )


def test_historical_phrase_fixtures_non_empty():
    """sanity: 回归 phrase 清单不能因误编辑被清空, 否则失去回归价值."""
    assert len(RECORD_REQUEST_MUST_HIT) >= 10, (
        "回归清单至少应保留 10 个历史误判 phrase, 防止 prompt 收敛过度时漏覆盖"
    )
    assert len(RECORD_REQUEST_MUST_MISS) >= 4, (
        "disambiguation 反例至少 4 个 (覆盖 调用久远记忆/日常交流/计划查询/终结意图)"
    )


def test_intent_prompt_distinguishes_invitation_from_schedule_query():
    """生产 bug 复现 (2026-05-03 trace 019decd3): 用户 "你明天一起跟我去看电影?"
    被 LLM 错归 计划查询 → 路由到 handle_schedule_query → AI 跑去念叨自己一天活动
    + 邀请回答被 max_chars=120 截断.

    根因: prompt 里 计划查询 例子 "你明天有空吗"/"你周末忙吗" 都是查可用性,
    LLM 看到 "你+明天+问号" 表面相似就误归. 邀请 ("跟我一起去X") 跟可用性查询
    语义不同 — 邀请重点是"约你"不是"查你".

    修: 计划查询定义加 disambiguation, 显式说邀请归"日常交流"."""
    from app.services.prompting.defaults import INTENT_UNIFIED_PROMPT

    schedule_idx = INTENT_UNIFIED_PROMPT.find("- 计划查询")
    assert schedule_idx >= 0
    next_opt = INTENT_UNIFIED_PROMPT.find("\n- ", schedule_idx + 1)
    block = INTENT_UNIFIED_PROMPT[schedule_idx:next_opt if next_opt > 0 else None]

    # 必须含"邀请" disambiguation 关键词, 让 LLM 区分 query vs invite
    assert "邀请" in block, (
        "计划查询定义必须显式提到'邀请', 否则 '你明天跟我一起去X' 之类邀请会被"
        "错归 (生产 bug 2026-05-03)"
    )
    # 必须明示邀请归"日常交流"
    assert "日常交流" in block, (
        "计划查询的邀请 disambiguation 必须显式说邀请归'日常交流', 不然 LLM "
        "知道'不归这里'但不知道该归哪里"
    )


def test_reminder_requests_that_mention_work_are_not_schedule_statements():
    from app.services.chat.intent_handlers import (
        classify_record_request_action, has_clock_or_offset, is_schedule_statement,
        strip_schedule_clauses,
    )

    for msg in ("明天上班记得带工牌", "周五下班记得买菜", "每周一上班前记得交周报",
                "下周一上班别忘了带合同", "明天放假记得叫醒我"):
        assert not is_schedule_statement(msg), msg
        assert classify_record_request_action(msg) == "reminder", msg
    for msg in ("我周日不上班", "周末休息", "每周二、周五都休息哦"):
        assert is_schedule_statement(msg), msg
    assert not is_schedule_statement("  ")
    assert strip_schedule_clauses("早上7点，周二周五休息") == "早上7点"
    assert strip_schedule_clauses("7:00 周二周五休息") == "7:00"
    assert strip_schedule_clauses("早上7点、周末休息") == "早上7点"
    assert strip_schedule_clauses("明天上班，7点叫我", keep_days=True) == "明天7点叫我"
    assert strip_schedule_clauses("后天休息 九点叫我", keep_days=True) == "后天九点叫我"
    for msg in ("1号上班", "15号放假", "明后天休息", "星期天上班"):
        assert is_schedule_statement(msg), msg
    assert has_clock_or_offset("7:00") and has_clock_or_offset("半小时后")
    assert has_clock_or_offset("早上七点") and not has_clock_or_offset("明天去看电影")


def test_only_the_parsed_target_earlier_today_counts_as_passed():
    """User decision 2026-11-30: a passed time is told by the main reply. Second
    review of B01.09: only the parser's one target counts, not narration, dates
    it cannot read, cross-midnight clocks or repeating wording."""
    from datetime import datetime, timedelta, timezone

    from app.services.chat.intent_handlers import reminder_time_passed

    bj = timezone(timedelta(hours=8))

    def passed(msg, hour, recurrence="once"):
        at = datetime(2026, 11, 30, hour, tzinfo=bj)
        return reminder_time_passed("past_or_unresolved", msg, statement_at=at, recurrence=recurrence)

    for msg, hour in (("今天早上8点提醒我吃药", 14), ("早上8点提醒我", 14), ("下午3点提醒我", 16),
                      ("今天下午两点半提醒我", 15), ("早上7:30提醒我", 14), ("晚上8点提醒我吃药", 21),
                      ("今天下午两点提醒我", 16), ("今早8点提醒我", 16), ("下午2点钟提醒我", 16),
                      ("下午两点整提醒我", 16), ("下午2点提醒我问小明", 16), ("早上8点，提醒我喝水", 14)):
        assert passed(msg, hour), msg
    for msg, hour in (("1号早上9点提醒我", 14), ("今晚1点提醒我", 23), ("晚上1点提醒我", 23),
                      ("夜里12点提醒我", 14), ("元旦早上9点", 14), ("工作日早上8点提醒我", 14),
                      ("早上8点就起了，9点提醒我", 14), ("昨天10点睡的，8点提醒我", 14),
                      ("今天下午3点开完会了，晚点提醒我", 16), ("9点提醒我", 14),
                      ("下午3点，开完会了，晚点提醒我", 16), ("早上8点，刚起床，提醒我喝水", 16),
                      ("早上8点？现在几点了", 16),
                      ("今天好累 9点就睡", 22), ("下午3点提醒我", 14)):
        assert not passed(msg, hour), msg
    assert not passed("早上8点提醒我", 14, "weekly")
    assert not reminder_time_passed("past_or_unresolved", "早上8点提醒我", statement_at=None)
    assert reminder_time_passed("expired_before_processing", "15秒后提醒我")
    assert not reminder_time_passed("no_expression", "早上8点")
