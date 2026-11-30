"""Prompt registry for admin management and runtime lookup."""

from __future__ import annotations

from dataclasses import dataclass

from app.services.prompting.defaults import (
    LLM_FORMAT_REPAIR_PROMPT,
    DIALOGUE_HISTORY_HEADER, DIALOGUE_CURRENT_MESSAGE_HEADER, DIALOGUE_CONTINUATION_HINT,
    MEMORY_EXTRACTION_SOURCE_CONTRACT_PROMPT,
    CHAT_TEMPORAL_RECALL_PROMPT, CHAT_TEMPORAL_RECALL_CHECK_PROMPT,
    CHAT_TEMPORAL_CONTEXT_PROMPT,
    CHAT_TEMPORAL_EVIDENCE_PROMPT,
    CHAT_TEMPORAL_CHECK_PROMPT,
    CHAT_TEMPORAL_FALLBACK_PROMPT,
    CHAT_TEMPORAL_COMPUTATION_SECTION_PROMPT,
    CHAT_AGENT_ROUTINE_SECTION_PROMPT,
    PERSONA_GROUNDING_CONTEXT_PROMPT,
    PERSONA_GROUNDING_CHECK_PROMPT,
    AI_REPLY_EMOTION_PROMPT,
    PROACTIVE_COMMON_RULES_PROMPT,
    ANTI_HALLUCINATION_HARD_RULE_PROMPT,
    APOLOGY_PROMPT,
    APOLOGY_REPLY_PROMPT,
    ATTACK_LEVEL_PROMPT,
    ATTACK_TARGET_PROMPT,
    BANNED_WORD_PROMPT,
    BLACKLIST_REPLY_PROMPT,
    BOUNDARY_FINAL_WARNING_PROMPT,
    BOUNDARY_PATIENCE_BLOCKED_INSTRUCTION_PROMPT,
    BOUNDARY_PATIENCE_LOW_INSTRUCTION_PROMPT,
    BOUNDARY_PATIENCE_MEDIUM_INSTRUCTION_PROMPT,
    BOUNDARY_PERSONA_LOCK_PROMPT,
    CHARACTER_GENERATION_PROMPT,
    CHARACTER_REPAIR_MISSING_FIELDS_PROMPT,
    CHAT_AI_STATE_CONSTRAINT_PROMPT,
    CHAT_LOCATION_CONTEXT_SECTION_PROMPT,
    CHAT_ACTIVITY_RECOMMENDATION_HISTORY_PROMPT,
    CHAT_OFFLINE_ACTIVITY_SECTION_PROMPT,
    CHAT_REPLY_EMOTION_MARKER_PROMPT,
    REPLY_COUNT_VARIATION_PROMPT,
    CHAT_DELAY_CONTEXT_SECTION_PROMPT,
    CHAT_L3_MEMORY_SECTION_PROMPT,
    CHAT_MEMORY_EMPTY_ANCHOR_PROMPT,
    CHAT_MEMORY_LABEL_AI_SELF_PROMPT,
    CHAT_MEMORY_LABEL_LITERAL_TASK_PROMPT,
    CHAT_MEMORY_LABEL_NAMED_RELATION_PROMPT,
    CHAT_MEMORY_LABEL_OTHER_PROMPT,
    CHAT_MEMORY_LABEL_PROFILE_CONTEXT_PROMPT,
    CHAT_MEMORY_LABEL_SAFETY_PROMPT,
    CHAT_RED_PACKET_REPLY_PROMPT,
    CHAT_RED_PACKET_USER_MESSAGE_PROMPT,
    CHAT_GIFT_REPLY_PROMPT,
    CHAT_REMINDER_PENDING_PROMPT,
    CHAT_REMINDER_TIME_PASSED_PROMPT,
    CHAT_GIFT_USER_MESSAGE_PROMPT,
    CHAT_AI_MOOD_SECTION_PROMPT,
    CHAT_EXPRESSION_HABITS_SECTION_PROMPT,
    CHAT_MEMORY_SECTION_BODY_PROMPT,
    CHAT_MUSIC_CONTEXT_SECTION_PROMPT,
    CHAT_PERSONALITY_SECTION_PROMPT,
    CHAT_PORTRAIT_SECTION_PROMPT,
    CHAT_REENGAGEMENT_DAY_PROMPT,
    CHAT_REENGAGEMENT_LONG_PROMPT,
    CHAT_REENGAGEMENT_SHORT_PROMPT,
    CHAT_RELATIONSHIP_STAGE_SECTION_PROMPT,
    CHAT_SESSION_RECAP_PROMPT,
    CHAT_SESSION_RECAP_SECTION_PROMPT,
    CHAT_SPECIAL_INSTRUCTION_APPENDIX_PROMPT,
    CHAT_TOPIC_CONTINUATION_JUMP_PROMPT,
    CHAT_TOPIC_CONTINUATION_RETURN_PROMPT,
    CHAT_TOPIC_CONTINUATION_SECTION_PROMPT,
    CHAT_TOPIC_JUMP_DETECT_PROMPT,
    CHAT_STYLE_BASE_RULE_PROMPT,
    CHAT_STYLE_CLOSING_RULE_PROMPT,
    CHAT_TIME_CONTEXT_SECTION_PROMPT,
    CHAT_TIMELINE_SECTION_PROMPT,
    GAME_FINISH_REPLY_PROMPT,
    CHAT_TIME_MEMORIES_SECTION_PROMPT,
    CHAT_TOPIC_CONTEXT_SECTION_PROMPT,
    CONSISTENCY_RULES_PROMPT,
    CONVERSATION_END_FALLBACK_INSTRUCTION_PROMPT,
    CRISIS_FOLLOWUP_CLASSIFY_PROMPT,
    CRISIS_FOLLOWUP_REPLY_PROMPT,
    CRISIS_MESSAGE_CLASSIFY_PROMPT,
    CRISIS_REPLY_PROMPT,
    CURRENT_STATE_REPLY_PROMPT,
    DAILY_SCHEDULE_PROMPT,
    DELAY_EXPLANATION_FALLBACK_INSTRUCTION_PROMPT,
    DELAY_EXPLANATION_PROMPT,
    DELETION_CONFIRM_PROMPT,
    DELETION_INTENT_PROMPT,
    DELETION_REPLY_PROMPT,
    END_REPLY_PROMPT,
    EXPRESSION_LEARN_STYLE_PROMPT,
    PERSONALITY_SCORING_PROMPT,
    INTENT_SPLIT_PROMPT,
    INTENT_UNIFIED_PROMPT,
    L3_MEMORY_REPLY_PROMPT,
    L3_TRIGGER_PROMPT,
    WEB_SEARCH_DECISION_PROMPT,
    WEB_SEARCH_RECENT_TITLES_PROMPT,
    WEB_SEARCH_USAGE_PROMPT,
    CHAT_REPETITION_GUARD_PROMPT,
    CHAT_PREVIOUS_REPLY_ACK_PROMPT,
    CHAT_PREVIOUS_REPLY_OVERLAP_PROMPT,
    CHAT_PREVIOUS_REPLY_OTHER_PROMPT,
    CHAT_PREVIOUS_REPLY_RETRY_PROMPT,
    LIFE_OVERVIEW_PROMPT,
    LIGHT_ATTACK_REPLY_PROMPT,
    LOW_PATIENCE_REPLY_PROMPT,
    MEDIUM_ATTACK_REPLY_PROMPT,
    MEDIUM_MEMORY_REPLY_PROMPT,
    MEDIUM_PATIENCE_REPLY_PROMPT,
    OFFLINE_ACTIVITY_CARD_PROMPT,
    OFFLINE_ACTIVITY_COMPANION_CASUAL_PROMPT,
    OFFLINE_ACTIVITY_COMPANION_DECISION_PROMPT,
    OFFLINE_ACTIVITY_COMPANION_FEELING_PROMPT,
    OFFLINE_ACTIVITY_COMPANION_MESSAGE_PROMPT,
    OFFLINE_ACTIVITY_COMPANION_OBSERVE_PROMPT,
    OFFLINE_ACTIVITY_COMPANION_TOPIC_PROMPT,
    OFFLINE_ACTIVITY_RECOMMENDATION_COPY_PROMPT,
    OFFLINE_ACTIVITY_INVITE_MESSAGE_PROMPT,
    OFFLINE_ARRIVAL_GUIDE_PROMPT,
    OFFLINE_FRAGMENT_PREWRITE_PROMPT,
    OFFLINE_FRAGMENT_VERBALIZE_PROMPT,
    OFFLINE_MEMORY_NOTE_PROMPT,
    OFFLINE_MISS_HINT_PROMPT,
    OFFLINE_PHOTO_FOLLOWUP_FREE_ROAM_PROMPT,
    OFFLINE_PHOTO_FOLLOWUP_NEAR_PROMPT,
    OFFLINE_PHOTO_FOLLOWUP_TRANSITION_PROMPT,
    OFFLINE_PHOTO_MATCH_PROMPT,
    OFFLINE_PHOTO_SUBJECTS_PROMPT,
    OFFLINE_SAFE_REWRITE_PROMPT,
    OFFLINE_SHOOTING_ITEMS_PROMPT,
    OFFLINE_GIFT_ADMIN_RECOMMENDATIONS_PROMPT,
    OFFLINE_GIFT_CANDIDATE_PICK_PROMPT,
    OFFLINE_GIFT_FIRST_ADDRESS_REQUEST_PROMPT,
    OFFLINE_GIFT_OUT_FOR_DELIVERY_MESSAGE_PROMPT,
    OFFLINE_GIFT_RECEIVED_MESSAGE_PROMPT,
    OFFLINE_GIFT_SELECTION_PROMPT,
    OFFLINE_GIFT_SENT_MESSAGE_PROMPT,
    OFFLINE_GIFT_SHIPPED_MESSAGE_PROMPT,
    OFFLINE_GIFT_THANKS_REPLY_PROMPT,
    MUSIC_ACCEPT_INVITE_PROMPT,
    MUSIC_AGENT_JOIN_AFTER_BUSY_PROMPT,
    MUSIC_AGENT_LATE_MISSED_PROMPT,
    MUSIC_BUSY_EXIT_PROMPT,
    MUSIC_BUSY_REJECT_PROMPT,
    MUSIC_CO_LISTENING_CONTEXT_PROMPT,
    MUSIC_PROACTIVE_RECOMMEND_PROMPT,
    MUSIC_SLEEP_REJECT_PROMPT,
    MUSIC_SWITCH_TRACK_PROMPT,
    MUSIC_TRACK_CHANGED_AUTO_PROMPT,
    MUSIC_TRACK_CHANGED_MANUAL_PROMPT,
    MUSIC_USER_ABSENT_EXIT_PROMPT,
    MUSIC_USER_EXIT_PROMPT,
    MUSIC_USER_PAUSE_EXIT_PROMPT,
    MUSIC_USER_PAUSE_FOLLOWUP_DECISION_PROMPT,
    MEMORY_CONTRADICTION_ANALYSIS_PROMPT,
    MEMORY_CONTRADICTION_DETECTION_PROMPT,
    MEMORY_CONTRADICTION_INQUIRY_PROMPT,
    MEMORY_CONTRADICTION_REPLY_PROMPT,
    MEMORY_EXTRACTION_AI_PROMPT,
    MEMORY_EXTRACTION_USER_PROMPT,
    MEMORY_CONSOLIDATION_PROMPT,
    MEMORY_PAIRWISE_CONTRADICTION_PROMPT,
    MEMORY_RECONCILIATION_PROMPT,
    MEMORY_RELEVANCE_PROMPT,
    PERSONALITY_RULES_PROMPT,
    PORTRAIT_GENERATION_PROMPT,
    PORTRAIT_TAGS_PROMPT,
    POSITIVE_INTERACTION_PROMPT,
    PORTRAIT_UPDATE_PROMPT,
    PROACTIVE_SILENCE_PLAIN_PROMPT,
    PROACTIVE_SILENCE_AI_MEMORY_PROMPT,
    PROACTIVE_SILENCE_USER_MEMORY_PROMPT,
    PROACTIVE_SILENCE_SCHEDULE_PROMPT,
    PROACTIVE_MEMORY_AI_PROMPT,
    PROACTIVE_MEMORY_USER_PROMPT,
    PROACTIVE_MEMORY_TOPIC_RERANK_PROMPT,
    PROACTIVE_SCHEDULED_SCENE_PROMPT,
    PROACTIVE_DECAY_FINAL_PROMPT,
    PROACTIVE_FOLLOWUP_UNFINISHED_PROMPT,
    PROACTIVE_RECENT_DIALOGUE_PROMPT,
    PROACTIVE_TOPIC_COMPLETION_JUDGE_PROMPT,
    PROACTIVE_TRENDING_CHAT_PROMPT,
    PROACTIVE_TRENDING_PICK_INTEREST_PROMPT,
    PROACTIVE_TRENDING_PICK_RANDOM_PROMPT,
    PROACTIVE_TRENDING_SECTION_PROMPT,
    PROACTIVE_FIRST_GREETING_PROMPT,
    PROACTIVE_SPECIAL_HOLIDAY_PROMPT,
    PROACTIVE_SPECIAL_BIRTHDAY_PROMPT,
    PROACTIVE_SPECIAL_REMINDER_PROMPT,
    PROACTIVE_SPECIAL_COMBINED_PROMPT,
    RECORD_ASK_TIME_PROMPT,
    RECORD_CONFIRM_REPLY_PROMPT,
    REMINDER_MESSAGE_PROMPT,
    REMINDER_PRE_CHECK_PROMPT,
    REPLY_DELAY_REASON_BUSY_PROMPT,
    REPLY_DELAY_REASON_CONVERSATION_MODE_PROMPT,
    REPLY_DELAY_REASON_DEFAULT_PROMPT,
    REPLY_DELAY_REASON_HIGH_EMOTION_PROMPT,
    REPLY_DELAY_REASON_SLEEP_PROMPT,
    REPLY_DELAY_REASON_VERY_BUSY_PROMPT,
    RESPONSE_INSTRUCTION_PROMPT,
    SCHEDULE_MISSING_CONTEXT_PROMPT,
    DAILY_SCHEDULE_WITH_USER_MEMORY_PROMPT,
    SCHEDULE_ROUTINE_DERIVE_PROMPT,
    SCHEDULE_ROUTINE_CONSTRAINTS_PROMPT,
    SCHEDULE_ROUTINE_RETRY_PROMPT,
    MEMORY_JUDGEMENT_AI_PROMPT,
    MEMORY_JUDGEMENT_USER_PROMPT,
    SCHEDULE_ADJUST_REPLY_PROMPT,
    SCHEDULE_DAILY_SUMMARY_MEMORIES_PROMPT,
    SCHEDULE_DAILY_SUMMARY_PROMPT,
    SCHEDULE_QUERY_REPLY_PROMPT,
    SEVERE_ATTACK_REPLY_PROMPT,
    STRONG_MEMORY_REPLY_PROMPT,
    SYSTEM_BASE_PROMPT,
    USER_EMOTION_LABEL_PROMPT,
    WEAK_MEMORY_REPLY_PROMPT,
)


@dataclass(frozen=True)
class PromptDefinition:
    key: str
    title: str
    stage: str
    category: str
    description: str
    default_text: str
    default_enabled: bool = True
    # Q01.01: 变量契约。required_vars 是调用方保证会填的占位符；optional_vars
    # 是按条件注入的占位符（empty 时 compact_optional_reference_rows 会删行）。
    # 两者均为空时前端不展示变量面板（无大括号的原样拼接模板）。
    required_vars: tuple[str, ...] = ()
    optional_vars: tuple[str, ...] = ()


# spec 文档来源标记约定 (description 内统一格式):
#   《记忆部分产品手册》       — 背景 + 记忆模块 (录入/检索/矛盾/删除)
#   《终稿·第一部分》         — 生活画像 / AI 作息 / 昨日总结
#   《终稿·第三部分 交互系统》 — 聊天热路径 / 边界 / 意图 / 回复加工 / 异步回复
#   《终稿·第四部分 主动交流》 — 沉默唤醒 / 衰减 / 特殊日期 / 开场首句
#   《终稿·第五部分 时间日期系统》— 节日 / 提醒 / 作息时间映射
#   《终稿·指令模版 4.19》    — 各 prompt 的页编号 (P20/P23/P25/P26 等)
# 工程项以 【工程补丁】/【工程附加】/【工程扩展】/【工程主导】 前缀标识, 不带 spec 引用.

PROMPT_DEFINITIONS = [
    PromptDefinition(
        "llm.format_repair", "结构化输出格式修复", "模型调用", "系统",
        "【工程】结构化调用（invoke_structured）首次输出解析或校验失败时，追加给同一模型的唯一一次格式修复；"
        "再失败即报错，不把缺失字段补成成功。停用时回落代码默认文案。占位符: {error} {schema}。",
        LLM_FORMAT_REPAIR_PROMPT, required_vars=("error", "schema"),
    ),
    PromptDefinition("chat.dialogue_history_header", "最近对话标题", "聊天热路径", "聊天",
                     "【工程】8 个登记回复模板的历史标题；停用任一结构标题恢复原布局。", DIALOGUE_HISTORY_HEADER),
    PromptDefinition("chat.dialogue_current_message_header", "本轮用户消息标题", "聊天热路径", "聊天",
                     "【工程】历史之后的本轮消息标题；正文仅注入一次。", DIALOGUE_CURRENT_MESSAGE_HEADER),
    PromptDefinition("chat.dialogue_continuation_hint", "本轮回复承接提示", "聊天热路径", "聊天",
                     "【工程】末尾承接句（配对评测选定候选 B，默认启用）；只追加在轻量回复与询问当前状态回复后，告别、日程查询和作息调整不追加。",
                     DIALOGUE_CONTINUATION_HINT),
    PromptDefinition(
        "chat.temporal_recall", "回忆问答与来源匹配", "聊天热路径", "聊天",
        "【工程】有界只读回忆问答，关联已有候选与人物/日期；不执行记忆或业务写入。材料以独立用户消息传入，无占位符。",
        CHAT_TEMPORAL_RECALL_PROMPT,
    ),
    PromptDefinition(
        "chat.temporal_recall_check", "回忆回答事实核对", "聊天热路径", "聊天",
        "【工程】核对回忆回答的事实、人物、日期及操作声明；失败使用保守回复。材料以独立用户消息传入，无占位符。",
        CHAT_TEMPORAL_RECALL_CHECK_PROMPT,
    ),
    PromptDefinition(
        "chat.temporal_check", "回复事件时间核验", "聊天热路径", "聊天",
        "【工程】仅在日期查询存在证据缺口时核验具体事件断言。占位符 {date}/{question}/{evidence}/{reply}。",
        CHAT_TEMPORAL_CHECK_PROMPT,
    ),
    PromptDefinition(
        "chat.temporal_computation_section", "时间计算结果段落", "聊天热路径", "聊天",
        "【工程】TIME08 次数/先后/间隔问句: 程序按天去重算出的结果及其完整性。占位符 {facts}。"
        "只在命中这类问句且算出结果时出现。",
        CHAT_TEMPORAL_COMPUTATION_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.temporal_fallback", "时间核验兜底回复", "聊天热路径", "聊天",
        "【工程】回复事件时间核验判定无依据或核验不可用时，代替原回复发出的一句短话。无占位符；"
        "按人设口吻写，不带句号。",
        CHAT_TEMPORAL_FALLBACK_PROMPT,
    ),
    PromptDefinition(
        "chat.agent_routine_section", "你的作息段落", "聊天热路径", "聊天",
        "【工程】TIME12 AI 自己的固定作息与此刻所处阶段，时刻差由代码算好。占位符 "
        "{usual}（平时作息）/{today}（今天上不上班、上班时段）/{now_line}（现在几点、离上下班多久）。",
        CHAT_AGENT_ROUTINE_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.temporal_evidence", "事件日期证据约束", "聊天热路径", "聊天",
        "【工程】显式日期查询的事件证据边界。排除不匹配事件后不得编造替代经历。占位符 {date}/{matched}/{excluded}。",
        CHAT_TEMPORAL_EVIDENCE_PROMPT,
    ),
    PromptDefinition(
        "chat.temporal_context", "回合时间与追问边界", "聊天热路径", "聊天",
        "【工程】区分用户离开、主动消息及事件时间；尊重近期停止追问请求。时间缺失保持未知。",
        CHAT_TEMPORAL_CONTEXT_PROMPT,
    ),
    PromptDefinition(
        "persona.grounding_context", "角色事实与主体归属", "聊天热路径", "聊天",
        "【工程】角色档案优先于日程、模型自述和衍生记忆；用户事实不可变成角色事实。占位符 {facts}。",
        PERSONA_GROUNDING_CONTEXT_PROMPT,
    ),
    PromptDefinition(
        "persona.grounding_check", "角色地点事实校验", "记忆录入", "记忆",
        "【工程】批量校验日程、位置自述和自我记忆，完整返回每项判定；主回复还会带对方位置做双边校验。"
        "占位符 {facts}/{user_location}/{kind}/{items}/{question}。",
        PERSONA_GROUNDING_CHECK_PROMPT,
    ),
    # ── 聊天热路径 (Part 3) ──
    PromptDefinition(
        "chat.system_base", "聊天核心规则", "聊天热路径", "聊天",
        "【工程主导】无字面 spec 章节. AI 不暴露 AI 身份 / 像真人聊天的 system 锚点 (《记忆部分产品手册》整体精神, 但具体文案由工程主导). 拼接在每条消息 system prompt 顶部.",
        SYSTEM_BASE_PROMPT,
    ),
    PromptDefinition(
        "chat.response_instruction", "聊天回复规则", "聊天热路径", "聊天",
        "《终稿·第三部分 交互系统》§5.5: 拆分 1-3 条 (均匀随机) + 每条 ≤ 60 字 + 总 ≤ 150 字. 占位符 {n}/{max_per}/{total}. "
        "同时作为所有回复类指令 (含主动消息) 的固定前置 (reply_prefix).",
        RESPONSE_INSTRUCTION_PROMPT,
    ),
    PromptDefinition(
        "chat.reply_emotion_marker", "情绪标记指令", "聊天热路径", "聊天",
        "【工程】W1b: 指令主回复 LLM 末尾输出 [EMO:标签/强度], 解析成功省一次小模型情绪调用. "
        "仅主回复管线拼装 (会剥除标记); 不进 reply_prefix — 其他路径不剥除会漏给用户.",
        CHAT_REPLY_EMOTION_MARKER_PROMPT,
    ),
    PromptDefinition(
        "chat.reply_count_variation", "条数变化约束", "聊天热路径", "聊天",
        "【工程】图灵测试拟人度: 注入上一轮实际气泡数 {y}, 指令本轮条数 1-4 且 ≠ 上一轮, "
        "打破 LLM 长期偏向 2-3 条的节奏同质化. y 由代码权威计数 (Redis 按会话隔离), "
        "仅主回复管线拼装; 不进 reply_prefix (前置需字节级稳定吃 cache).",
        REPLY_COUNT_VARIATION_PROMPT,
    ),
    PromptDefinition(
        "chat.personality_rules", "人格一致性规则", "聊天热路径", "聊天",
        "【工程补丁】无字面 spec 章节. 防 LLM 长对话漂移到客服 / AI 助手语气, 强制保持人设.",
        PERSONALITY_RULES_PROMPT,
    ),
    PromptDefinition(
        "chat.consistency_rules", "对话一致性规则", "聊天热路径", "聊天",
        "【工程补丁】无字面 spec 章节. 防 LLM 重复提问 / 与上文矛盾 / 短情绪话立刻给大道理.",
        CONSISTENCY_RULES_PROMPT,
    ),
    PromptDefinition(
        "chat.anti_hallucination_hard_rule", "反幻觉硬约束", "聊天热路径", "聊天",
        "【工程补丁】无字面 spec 章节, 但呼应《记忆部分产品手册》§3.4 \"若联想记忆为无, 则明确告诉用户不记得\"."
        " v3 升级: 三分判断 (有 X / 有内容但无 X / 段空) + 顶部位置 + 警示用户问句不是记忆,"
        " 防 LLM 顺承预设性问句编造过往. 详见 prompt 顶部注释.",
        ANTI_HALLUCINATION_HARD_RULE_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_card", "线下活动推荐卡生成", "线下互动", "线下活动",
        "【工程扩展】基于区域、记忆标签和核验后的地点/活动事实生成推荐卡。",
        OFFLINE_ACTIVITY_CARD_PROMPT,
    ),
    PromptDefinition(
        "offline.event_extract", "临时活动公告与场次提取", "线下互动", "线下活动",
        "提取有公告原文证据的活动场次；代码再次验证日期、城市及具体举办地点。",
        '来源：{source_url}\n城市：{city}\n当前时间：{now}\n待核验素材：{source_text}\n'
        '活动公告核验模板等待 Web 版本发布。仅输出空 JSON：{{"events":[]}}',
    ),
    PromptDefinition(
        "offline.image_quality", "地点配图视觉质量核验", "线下互动", "线下活动",
        "只判断实景照片与图标/海报/地图/拼图，不从图片推断地点身份。",
        '图片质量模板等待 Web 版本发布。仅输出 JSON：{{"kind":"unknown"}}',
    ),
    PromptDefinition(
        "offline.recommendation_fact_check", "推荐文案事实核验", "线下互动", "线下活动",
        "核验文案中的营业、预约、设施、价格、场景等断言是否来自候选事实；失败使用事实简介。",
        '事实：{facts_json}\n待审文案：{copy_text}\n文案核验模板等待 Web 发布。输出{{"supported":false}}',
    ),
    PromptDefinition(
        "offline.activity_recommendation_message", "活动推荐寄语", "线下互动", "线下活动",
        "仅使用选中候选的原文关联依据生成页内寄语；不替代聊天短消息或地点事实简介。",
        '用户记忆库：{user_memory}\n用户喜好库：{user_preference}\n对话上下文：{dialogue_context}\n'
        '活动名称：{activity_name}\n时间：{date_time}\n地点：{location}\n类别：{category}\n'
        '简介：{description}\n活动摘要：{activity_summary}\n寄语模板等待 Web 版本发布。',
    ),
    PromptDefinition(
        "offline.recommendation_message_check", "活动推荐寄语及关联依据核验", "线下互动", "线下活动",
        "核验原文关联的语义相关性与寄语事实；失败退回不引用用户经历的通用寄语。",
        '已知事实：{facts_json}\n关联依据：{references_json}\n待审寄语：{message}\n'
        '核验模板等待 Web 版本发布。输出{{"supported":false,"relevant_indices":[]}}',
    ),
    PromptDefinition(
        "offline.activity_invite_message", "线下活动朋友式推荐语", "线下互动", "线下活动",
        "【工程扩展】V3 现实世界互动. 给生成的活动卡配一条不像通知模板的主动聊天消息.",
        OFFLINE_ACTIVITY_INVITE_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "offline.shooting_items", "线下打卡拍摄物品生成", "线下互动", "线下活动",
        "【工程扩展】打卡闭环. 到达后由地点/场景生成 3-5 个大类拍摄物品, 供识图匹配, 不展示给用户.",
        OFFLINE_SHOOTING_ITEMS_PROMPT,
    ),
    PromptDefinition(
        "offline.fragment_prewrite", "线下思绪碎片预生成", "线下互动", "线下活动",
        "【工程扩展】打卡闭环. 为每个拍摄物品×档位预生成一段 AI 自己的回忆(取材 AI 经历库), 命中后取用.",
        OFFLINE_FRAGMENT_PREWRITE_PROMPT,
    ),
    PromptDefinition(
        "offline.photo_subjects", "线下现场照片主体判定", "线下互动", "线下活动",
        "【工程扩展】打卡闭环. 依据真实视觉描述判定照片主体及置信度, 供与拍摄物品匹配.",
        OFFLINE_PHOTO_SUBJECTS_PROMPT,
    ),
    PromptDefinition(
        "offline.photo_match", "线下照片与隐藏方向匹配", "线下互动", "线下活动",
        "【工程扩展】自然活动陪伴. 将现场照片与并行隐藏方向判为 exact/near/none, 支持动态切换当前关注点.",
        OFFLINE_PHOTO_MATCH_PROMPT,
    ),
    PromptDefinition(
        "offline.photo_followup_transition", "线下照片自然转场", "线下互动", "线下活动",
        "【工程扩展】自然活动陪伴. 当前照片触发隐藏方向后, 自然承接到下一条安全方向.",
        OFFLINE_PHOTO_FOLLOWUP_TRANSITION_PROMPT,
    ),
    PromptDefinition(
        "offline.photo_followup_near", "线下照片顺势引导", "线下互动", "线下活动",
        "【工程扩展】自然活动陪伴. 照片接近另一隐藏方向时顺着当前画面引导, 不宣布切换.",
        OFFLINE_PHOTO_FOLLOWUP_NEAR_PROMPT,
    ),
    PromptDefinition(
        "offline.photo_followup_free_roam", "线下照片自由闲逛承接", "线下互动", "线下活动",
        "【工程扩展】自然活动陪伴. 隐藏方向均结束后只聊照片本身, 不再继续引导.",
        OFFLINE_PHOTO_FOLLOWUP_FREE_ROAM_PROMPT,
    ),
    PromptDefinition(
        "offline.fragment_verbalize", "线下思绪碎片口语化交付", "线下互动", "线下活动",
        "【工程扩展】打卡闭环. 命中并定档后, 把预生成回忆结合照片/最近对话口语化说给用户.",
        OFFLINE_FRAGMENT_VERBALIZE_PROMPT,
    ),
    PromptDefinition(
        "offline.arrival_guide", "到达后首条主动消息", "线下互动", "线下活动",
        "【活动提示词】用户到达后、尚未开口时，围绕当前地点发一条朋友式主动消息。",
        OFFLINE_ARRIVAL_GUIDE_PROMPT,
    ),
    PromptDefinition(
        "offline.miss_hint", "线下未命中方向暗示", "线下互动", "线下活动",
        "【工程扩展】打卡闭环. 多次拍照未命中后按次数递增地给方向暗示, 不说出具体物品.",
        OFFLINE_MISS_HINT_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_companion_decision", "线下活动持续陪伴决策", "线下互动", "线下活动",
        "【工程扩展】自然活动陪伴. 只决定安静、闲聊、关心或低频提示, 不生成用户文案.",
        OFFLINE_ACTIVITY_COMPANION_DECISION_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_companion_message", "线下活动持续陪伴文案", "线下互动", "线下活动",
        "【工程扩展】旧版陪伴文案。发送路径已改走观察/感受/杂谈，本条保留注册以免覆盖历史版本。",
        OFFLINE_ACTIVITY_COMPANION_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_companion_topic", "活动主动话题判断", "线下互动", "线下活动",
        "【活动提示词】时间窗命中后，判断下一句用观察、感受、杂谈，或均可。",
        OFFLINE_ACTIVITY_COMPANION_TOPIC_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_companion_observe", "观察类主动消息", "线下互动", "线下活动",
        "【活动提示词】引导用户看当前地点的环境、景物、细节或氛围。",
        OFFLINE_ACTIVITY_COMPANION_OBSERVE_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_companion_feeling", "感受类主动消息", "线下互动", "线下活动",
        "【活动提示词】关心用户在此刻此地的情绪、感受、想法或体验。",
        OFFLINE_ACTIVITY_COMPANION_FEELING_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_companion_casual", "杂谈类主动消息", "线下互动", "线下活动",
        "【活动提示词】围绕当前地点做没有明确目的的轻松闲聊。",
        OFFLINE_ACTIVITY_COMPANION_CASUAL_PROMPT,
    ),
    PromptDefinition(
        "offline.activity_recommendation_copy", "活动详情推荐文案", "线下互动", "线下活动",
        "【活动提示词】活动卡片详情页的种草文案，500 字以内、分块展示。",
        OFFLINE_ACTIVITY_RECOMMENDATION_COPY_PROMPT,
    ),
    PromptDefinition(
        "offline.safe_rewrite", "线下陪伴目标泄露重写", "线下互动", "线下活动",
        "【工程扩展】自然活动陪伴. 用户可见文案命中隐藏目标词时重写一次, 仍失败则代码兜底.",
        OFFLINE_SAFE_REWRITE_PROMPT,
    ),
    PromptDefinition(
        "offline.memory_note", "活动总结旅途小记", "线下互动", "线下活动",
        "【活动提示词】把这次外出写成用户和好友的共同回忆，正文 300 字以内。",
        OFFLINE_MEMORY_NOTE_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_selection", "线下礼物选择", "线下互动", "礼物",
        "【工程扩展】V3 现实世界互动. 在预算内基于用户记忆选择 mock provider 可下单的小礼物.",
        OFFLINE_GIFT_SELECTION_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_candidate_pick", "礼物候选精选", "线下互动", "礼物",
        "【工程扩展】真实电商接入. 关键词搜出多个候选时, 小模型语义复核挑出最适合做礼物的一件.",
        OFFLINE_GIFT_CANDIDATE_PICK_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_first_address_request", "首次送礼地址提醒", "线下互动", "礼物",
        "【工程扩展】V3 现实世界互动. 首次想送礼但缺地址时，用朋友口吻提醒用户填写收货信息.",
        OFFLINE_GIFT_FIRST_ADDRESS_REQUEST_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_sent_message", "礼物寄出提示", "线下互动", "礼物",
        "【工程扩展】V3 现实世界互动. 礼物寄出后，用朋友口吻告诉用户有惊喜在路上；签收前保密，"
        "prompt 不提供任何礼物信息. 占位符 {memory}.",
        OFFLINE_GIFT_SENT_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_shipped_message", "礼物发货提醒", "线下互动", "礼物",
        "【工程扩展】V3 现实世界互动. 物流从已下单进入运输中时告诉用户礼物已经出发；不透露礼物，"
        "不催签收. 占位符 {memory}.",
        OFFLINE_GIFT_SHIPPED_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_out_for_delivery_message", "礼物派送提醒签收", "线下互动", "礼物",
        "【工程扩展】V3 现实世界互动. 物流进入派送中时提醒用户收到后去礼物页确认签收；不透露礼物. "
        "占位符 {memory}.",
        OFFLINE_GIFT_OUT_FOR_DELIVERY_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_received_message", "礼物签收揭晓", "线下互动", "礼物",
        "【工程扩展】V3 现实世界互动. 用户确认签收后揭晓礼物并说明心意. "
        "占位符 {gift_name} {gift_reason} {gift_note} {memory}.",
        OFFLINE_GIFT_RECEIVED_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_admin_recommendations", "后台礼物推荐分析", "线下互动", "礼物",
        "【工程扩展】Web 后台礼物管理. 基于用户画像标签与记忆一次生成多个礼物候选，"
        "每个候选用 M/T 编号引用依据（服务端校验编号）. 结构化 JSON 输出.",
        OFFLINE_GIFT_ADMIN_RECOMMENDATIONS_PROMPT,
    ),
    PromptDefinition(
        "offline.gift_thanks_reply", "礼物感谢回应", "线下互动", "礼物",
        "【工程扩展】V3 现实世界互动. 用户收到礼物并发送感谢后生成一句亲密回应.",
        OFFLINE_GIFT_THANKS_REPLY_PROMPT,
    ),
    PromptDefinition(
        "chat.ai_state_constraint", "AI 自洽性隐性约束", "聊天热路径", "聊天",
        "【工程补丁】spec §4 不含 AI 当前作息, 但 ≥1min 延迟主回复路径下 LLM 可能编造"
        "跟真实状态矛盾的活动 (e.g. AI 睡眠中却说\"刚去爬山\"). 这段以约束式注入:"
        "告诉 LLM 状态但禁止主动展开, 避免跟 §3.4.3 询问当前状态分支撞主题. "
        "占位符: {activity} {status}.",
        CHAT_AI_STATE_CONSTRAINT_PROMPT,
    ),
    PromptDefinition(
        "chat.location_context_section", "双方所在地", "聊天热路径", "聊天",
        "【工程扩展】主回复的「你们各自在哪」段: AI 档案城市 + 用户手机定位/说过的现居地, "
        "约束推荐、天气、附近和同城判断都以对方所在地为准, 不知道就不假设同城。地点由代码"
        "按 chat/location_context.py 填入。占位符: {ai_place} {user_place} {relation}.",
        CHAT_LOCATION_CONTEXT_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.offline_activity_section", "线下活动外出情境", "聊天热路径", "聊天",
        "【工程扩展】线下活动进行中时注入主回复的「当前线下活动」段, 让回复贴合"
        "这次外出(地点/已到达状态), 解决现场照片被当普通聊天的割裂感。硬约束: 严禁"
        "泄露拍摄物品/任务目标/通关(spec §3.1/§6 不披露)。占位符: "
        "{activity} {location} {status_line} {progress_line} {safe_hint}.",
        CHAT_OFFLINE_ACTIVITY_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.activity_recommendation_history_section", "推荐过的线下活动", "聊天热路径", "聊天",
        "【工程扩展】VOICE01.10: 用户问起推荐过的地方/活动/去过哪里时注入主回复的「你推荐过的活动」段,"
        " 内容取自推荐记录 (offline_activity_recommendations) 的日期、标题、地点与当前状态, 不经记忆。"
        "只按记录回答、没有就直说, 未回应/取消/过期不能说成去过。占位符: {lines}.",
        CHAT_ACTIVITY_RECOMMENDATION_HISTORY_PROMPT,
    ),
    PromptDefinition(
        "chat.relationship_stage_section", "关系阶段段落", "聊天热路径", "聊天",
        "主回复 system prompt 的「当前情绪」段固定模板。运行时只注入 {intimacy_stage}, "
        "trace 内编辑时只允许修改这段模板文本。",
        CHAT_RELATIONSHIP_STAGE_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.reengagement_short", "重逢感知·小间隔", "聊天热路径", "聊天",
        "【工程扩展·拟人度】用户离开 30min-3h 后回来时注入主回复的「重逢感知」段, "
        "防止 AI 把隔了一段时间的对话当无缝续聊。占位符: {gap_text}。",
        CHAT_REENGAGEMENT_SHORT_PROMPT,
    ),
    PromptDefinition(
        "chat.reengagement_long", "重逢感知·大间隔", "聊天热路径", "聊天",
        "【工程扩展·拟人度】用户离开 3h-24h 后回来时注入主回复的「重逢感知」段, "
        "指引先回应重逢再看话题、不硬接旧话题。占位符: {gap_text}。",
        CHAT_REENGAGEMENT_LONG_PROMPT,
    ),
    PromptDefinition(
        "chat.reengagement_day", "重逢感知·隔天", "聊天热路径", "聊天",
        "【工程扩展·拟人度】用户超过 24h 未联系后回来时注入主回复的「重逢感知」段, "
        "带重逢感但不夸张、不责怪、不接旧话题。占位符: {gap_text}。",
        CHAT_REENGAGEMENT_DAY_PROMPT,
    ),
    PromptDefinition(
        "expression.learn_style", "表达学习提取", "表达学习", "表达学习",
        "【工程扩展·拟人度】后台批量提取用户的说话方式 (situation→style, 含梗/"
        "口头禅), 每 20 条用户消息触发一次。只学用户不学 AI, 只学方式不学私人"
        "事实。占位符: {conversation}。",
        EXPRESSION_LEARN_STYLE_PROMPT,
    ),
    PromptDefinition(
        "chat.ai_mood_section", "AI 心情段落", "聊天热路径", "聊天",
        "【工程扩展·拟人度】W4 AI 情绪连续性: 上一轮回复情绪按 30min 半衰期"
        "衰减后作为「你的心情」注入, 驱动语气/话量。运行时注入 {mood_text}。",
        CHAT_AI_MOOD_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.session_recap", "重逢摘要生成", "聊天热路径", "中期记忆",
        "【工程扩展·拟人度】W2 中期记忆 MVP: 重逢 gap ≥3h 时对间隔前对话生成"
        " 1-2 句摘要 (小模型, Redis 按锚点消息缓存 7 天)。占位符: {conversation}。",
        CHAT_SESSION_RECAP_PROMPT,
    ),
    PromptDefinition(
        "chat.session_recap_section", "上次聊到段落", "聊天热路径", "中期记忆",
        "【工程扩展·拟人度】主回复 system prompt 的「上次聊到」段包装模板, "
        "紧跟重逢感知段注入。运行时注入 {recap}。",
        CHAT_SESSION_RECAP_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.topic_continuation_return", "用户久未回归·时间承接话术", "聊天热路径", "聊天",
        "《主动交流提示词（新增）》用户久未回归时间承接话术: 上一轮判定话题未完结、用户隔 "
        "10min-3h 才回、且本会话未触发过 B 模式追问时生成一句承接短句, 作为独立气泡排在正常"
        "回复之前。占位符: {conversation} {ai_last_send_time} {current_time} {time_gap} "
        "{user_msg} {personality_brief}。",
        CHAT_TOPIC_CONTINUATION_RETURN_PROMPT,
    ),
    PromptDefinition(
        "chat.topic_continuation_jump", "未完结话题·跳转新话题过渡", "聊天热路径", "聊天",
        "《主动交流提示词（新增）》未完结话题跳转新话题过渡: 上一轮判定话题未完结、用户这条"
        "换了全新无关话题 (chat.topic_jump_detect 判定) 时生成一句过渡句, 排在正常回复之前。"
        "占位符: {conversation} {user_new_msg} {personality_brief}。",
        CHAT_TOPIC_CONTINUATION_JUMP_PROMPT,
    ),
    PromptDefinition(
        "chat.topic_jump_detect", "跳话题判定", "聊天热路径", "聊天",
        "【工程补丁】小模型判定用户这条消息是接着上一轮未完结话题还是换了全新无关话题"
        " (输出 接续 / 新话题, 拿不准判接续), 决定要不要生成跳话题过渡句。"
        "占位符: {conversation} {user_msg}。",
        CHAT_TOPIC_JUMP_DETECT_PROMPT,
    ),
    PromptDefinition(
        "chat.topic_continuation_section", "话题接续段落", "聊天热路径", "聊天",
        "【工程补丁】承接短句 / 过渡句已作为独立气泡先发出时, 注入主回复 system prompt 的"
        "「话题接续」段, 让主回复只回对方这条消息、不重复。占位符: {lines}。",
        CHAT_TOPIC_CONTINUATION_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.expression_habits_section", "表达习惯参考段落", "聊天热路径", "表达学习",
        "【工程扩展·拟人度】主回复 system prompt 的「表达习惯参考」段包装模板。"
        "运行时注入 {habits} (已学表达按 count 加权抽样渲染的行)。",
        CHAT_EXPRESSION_HABITS_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_empty_anchor", "无相关记忆锚点", "聊天热路径", "记忆",
        "主回复 system prompt 的「你记得的事情」空结果锚点。用于告诉 LLM 本轮已检索但无相关记忆, "
        "避免顺承用户预设编造事实。",
        CHAT_MEMORY_EMPTY_ANCHOR_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_section_body", "记忆段落说明", "聊天热路径", "记忆",
        "主回复 system prompt 的「你记得的事情」段固定说明。运行时注入 {memory_groups}。",
        CHAT_MEMORY_SECTION_BODY_PROMPT,
    ),
    PromptDefinition(
        "chat.red_packet_reply", "红包回应", "聊天热路径", "红包",
        "【工程扩展】用户把商城钞票作为红包发给 agent 时注入主回复。"
        "运行时注入 {ticket_amount} {agent_value_yuan} {offering_count} "
        "{previous_summary} {blessing} {intimacy_stage}。"
        "金额只给模型感知分量，禁止按档位 hardcode 话术。",
        CHAT_RED_PACKET_REPLY_PROMPT,
    ),
    PromptDefinition(
        "chat.red_packet_user_message", "红包用户消息改写", "聊天热路径", "红包",
        "【工程扩展】红包卡片进入聊天热路径时，改写本轮 LLM 可见的用户消息。"
        "聊天气泡仍是空文本+卡片。运行时注入 {ticket_amount} {agent_value_yuan} "
        "{offering_count} {previous_summary} {blessing}。",
        CHAT_RED_PACKET_USER_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "chat.reminder_pending", "提醒未设上", "聊天热路径", "提醒",
        "【工程扩展】用户要过提醒、但还没给出具体时间时注入主回复，避免模型承诺"
        "一个并不存在的提醒。运行时注入 {summary}（用户原话）。",
        CHAT_REMINDER_PENDING_PROMPT,
        required_vars=("summary",),
    ),
    PromptDefinition(
        "chat.reminder_time_passed", "提醒时间已过", "聊天热路径", "提醒",
        "【工程扩展】用户要设的提醒时间已经过去、没有设上时注入主回复，由主回复"
        "自然地告诉用户，而不是发固定话术。运行时注入 {summary}（用户原话）。",
        CHAT_REMINDER_TIME_PASSED_PROMPT,
        required_vars=("summary",),
    ),
    PromptDefinition(
        "chat.gift_reply", "礼物回应", "聊天热路径", "礼物",
        "【工程扩展】用户把背包礼物发给 agent 时注入主回复。"
        "运行时注入 {product_title} {product_subcategory} {agent_value_yuan} "
        "{offering_count} {previous_summary} {intimacy_stage}。"
        "价值只给模型感知分量，禁止按档位 hardcode 话术，禁止说出价格。",
        CHAT_GIFT_REPLY_PROMPT,
    ),
    PromptDefinition(
        "chat.gift_user_message", "礼物用户消息改写", "聊天热路径", "礼物",
        "【工程扩展】礼物卡片进入聊天热路径时，改写本轮 LLM 可见的用户消息。"
        "聊天气泡仍是空文本+卡片。运行时注入 {product_title} {product_subcategory} "
        "{agent_value_yuan} {offering_count} {previous_summary}。",
        CHAT_GIFT_USER_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "chat.time_memories_section", "时间相关记忆段落", "聊天热路径", "记忆",
        "主回复 system prompt 的「相关时间记忆」段固定模板。运行时注入 {time_memories}。",
        CHAT_TIME_MEMORIES_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.l3_memory_section", "久远记忆段落", "聊天热路径", "记忆",
        "主回复 system prompt 的「久远记忆(L3)」段固定模板。运行时注入 {l3_memories}。",
        CHAT_L3_MEMORY_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.special_instruction_appendix", "特殊指令追加段", "聊天热路径", "聊天",
        "【结构性包装】特殊意图 fallback 复用主回复 system prompt 时追加的固定段。运行时注入 {instruction}"
        "(道别/延迟解释兜底的全部任务指令)。⚠️ 停用时退回代码默认文案, 否则指令整体丢失。",
        CHAT_SPECIAL_INSTRUCTION_APPENDIX_PROMPT,
    ),
    PromptDefinition(
        "chat.personality_section", "身份与性格段落", "聊天热路径", "聊天",
        "主回复 system prompt 的「你的身份」段固定模板。运行时注入 {name}/{gender_text}/"
        "{age_text}/{mbti_line}/{mbti_detail}/{style_rules}——后三者由 MBTI 数值生成，"
        "编辑时不要删除任何 {} 占位符。",
        CHAT_PERSONALITY_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.style_base_rule", "说话风格·通用开头规则", "聊天热路径", "聊天",
        "「你的说话风格」的第一条通用规则（不随 MBTI 变化）。"
        "MBTI 条件性风格片段由 style.py 按性格数值动态生成拼在其后。",
        CHAT_STYLE_BASE_RULE_PROMPT,
    ),
    PromptDefinition(
        "chat.style_closing_rule", "说话风格·通用收尾规则", "聊天热路径", "聊天",
        "「你的说话风格」的收尾通用规则（防万能追问 + 先接情绪，不随 MBTI 变化）。",
        CHAT_STYLE_CLOSING_RULE_PROMPT,
    ),
    PromptDefinition(
        "chat.portrait_section", "用户画像段落", "聊天热路径", "聊天",
        "主回复 system prompt 的「用户画像」段包装模板。运行时注入 {portrait}"
        "（异步画像任务生成的画像文本）。可在占位符前后加指令约束画像的使用方式。",
        CHAT_PORTRAIT_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.delay_context_section", "回复时机说明段落", "聊天热路径", "聊天",
        "《终稿·第三部分 交互系统》§6: 延迟 <1min 时注入主回复的「回复时机说明」段。"
        "运行时注入 {received_at}/{activity}/{status}/{delay_seconds}/{delay_reason}。"
        "≥1min 时由独立的 reply.delay_explanation 承担，本段不注入。",
        CHAT_DELAY_CONTEXT_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.topic_context_section", "话题上下文段落", "聊天热路径", "聊天",
        "【工程补丁】主回复 system prompt 的「话题上下文」段模板（防话题跳跃）。"
        "运行时注入 {topic_category}/{topic_turns}。",
        CHAT_TOPIC_CONTEXT_SECTION_PROMPT,
    ),
    PromptDefinition(
        "game.finish_reply", "游戏结束伴聊", "游戏", "游戏",
        "一局游戏正常打完后的伴聊。运行时注入 {material}（这局的事实清单：结果/"
        "高光/AI 自己的决策理由/客观稀有性）与 {agent_state}（当前作息与心情）。"
        "同时输出 worth_remembering（可为空, 且大多数局应为空）决定要不要留记忆。"
        "只对完局调用, 中断局走轻量硬编码文案。",
        GAME_FINISH_REPLY_PROMPT,
    ),
    PromptDefinition(
        "chat.timeline_section", "事件时间线段落", "聊天热路径", "聊天",
        "聚合类时间问题 (\"上次…是几个月前\" / \"参加过几次…\") 专用段。运行时注入 "
        "{timeline}（按时间排序的「日期 + 事件短标签」列表, 400 token 封顶）。"
        "只在命中聚合特征时出现, 普通消息不注入。",
        CHAT_TIMELINE_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.time_context_section", "时间段落", "聊天热路径", "聊天",
        "PRD §9 时间上下文的「时间」段包装模板。运行时注入 {time_context}"
        "（当前时间/星期/节假日数据文本）。可在占位符前后加使用约束。",
        CHAT_TIME_CONTEXT_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.music_context_section", "一起听音乐段落", "聊天热路径", "音乐共听",
        "主回复 system prompt 的「一起听音乐」段包装模板。运行时注入 {music_context}"
        "（由 music.co_listening_context 渲染的共听上下文）。",
        CHAT_MUSIC_CONTEXT_SECTION_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_label_named_relation", "记忆分组标签·关系命名", "聊天热路径", "记忆",
        "「你记得的事情」段内【你们之间的关系与称呼】分组标签。"
        "【结构性】停用时退回代码默认标签, 不会连带丢弃该组已检索的记忆。",
        CHAT_MEMORY_LABEL_NAMED_RELATION_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_label_literal_task", "记忆分组标签·当前问题", "聊天热路径", "记忆",
        "「你记得的事情」段内【对方问到的事】分组标签。"
        "【结构性】停用时退回代码默认标签, 不会连带丢弃该组已检索的记忆。",
        CHAT_MEMORY_LABEL_LITERAL_TASK_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_label_safety", "记忆分组标签·安全情绪", "聊天热路径", "记忆",
        "「你记得的事情」段内【安全 / 情绪背景】分组标签。"
        "【结构性】停用时退回代码默认标签, 不会连带丢弃该组已检索的记忆。",
        CHAT_MEMORY_LABEL_SAFETY_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_label_profile_context", "记忆分组标签·用户同类资料", "聊天热路径", "记忆",
        "「你记得的事情」段内【用户同类资料（仅用于避免重复追问）】分组标签。"
        "【结构性】停用时退回代码默认标签, 不会连带丢弃该组已检索的记忆。",
        CHAT_MEMORY_LABEL_PROFILE_CONTEXT_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_label_other", "记忆分组标签·其他用户事实", "聊天热路径", "记忆",
        "「你记得的事情」段内【用户告诉过你的其他事情】分组标签。"
        "【结构性】停用时退回代码默认标签, 不会连带丢弃该组已检索的记忆。",
        CHAT_MEMORY_LABEL_OTHER_PROMPT,
    ),
    PromptDefinition(
        "chat.memory_label_ai_self", "记忆分组标签·AI 自身经历", "聊天热路径", "记忆",
        "「你记得的事情」段内【你自己的相关经历 / 人设】分组标签。"
        "【结构性】停用时退回代码默认标签, 不会连带丢弃该组已检索的记忆。",
        CHAT_MEMORY_LABEL_AI_SELF_PROMPT,
    ),
    PromptDefinition(
        "intent.conversation_end_fallback_instruction", "终结意图兜底指令", "意图处理", "意图",
        "【结构性兜底】终结意图在专用回复失败时, 追加到主回复 prompt 的兜底指令。"
        "⚠️ 停用时退回代码默认文案 (道别链路必须产出), 不会从输入中移除。",
        CONVERSATION_END_FALLBACK_INSTRUCTION_PROMPT,
    ),
    PromptDefinition(
        "reply.delay_explanation_fallback_instruction", "延迟解释兜底指令", "异步回复", "回复加工",
        "【结构性兜底】延迟解释回复失败时, 追加到主回复 prompt 的兜底指令。占位符 {delay_minutes}。"
        "⚠️ 停用时退回代码默认文案, 不会从输入中移除。",
        DELAY_EXPLANATION_FALLBACK_INSTRUCTION_PROMPT,
    ),
    PromptDefinition(
        "intent.schedule_missing_context", "计划查询无作息上下文", "意图处理", "意图",
        "【结构性兜底】计划查询命中未来/指定日期但没有缓存作息时注入的固定上下文。占位符 {date_label}。"
        "⚠️ 停用时退回代码默认文案, 不会从输入中移除。",
        SCHEDULE_MISSING_CONTEXT_PROMPT,
    ),
    PromptDefinition(
        "intent.crisis_reply", "危机求助回复", "聊天热路径", "聊天",
        "【工程主导】无字面 spec 章节. 用户消息含自伤/极端念头/对生命负面想法等求救"
        "信号时, intent_handlers.handle_crisis 调本 prompt 短路生成回复. 完全切掉"
        "主 system_prompt 14 段干扰 (delay/ai_state/topic/long history). 触发由 "
        "orchestrator._is_crisis_message 关键字层强制 force IntentType.CRISIS, 不"
        "依赖 LLM 意图分类 (实证 LLM 把'我想跳楼'误归'询问当前状态'). "
        "原则化措辞 (不举具体关键词反例) + 三步顺序 + 强禁项. 详见 defaults.py 注释.",
        CRISIS_REPLY_PROMPT,
    ),
    PromptDefinition(
        "intent.crisis_message_classify", "危机消息语义判定", "聊天热路径", "聊天",
        "【工程主导】关键词安全网没有命中但消息带告别/诀别/世界/最后一次等弱信号时,"
        "在 boundary 前用小模型判定是否为真实危机。用于覆盖含蓄求救, 避免拉黑/低耐心"
        "短路吞掉自杀隐喻。",
        CRISIS_MESSAGE_CLASSIFY_PROMPT,
    ),
    PromptDefinition(
        "intent.crisis_followup_reply", "危机后续跟进回复", "聊天热路径", "聊天",
        "【工程主导】危机后 24 小时陪伴窗口内, 用户不再重复危机关键词时, "
        "intent_handlers.handle_crisis_followup 调用本 prompt: 认真接住当前话题, "
        "安全复核由代码按节奏下发 (每episode最多 2 次), 未下发时不追问安全。",
        CRISIS_FOLLOWUP_REPLY_PROMPT,
    ),
    PromptDefinition(
        "intent.crisis_followup_classify", "危机后续状态判定", "聊天热路径", "聊天",
        "【工程主导】危机后 24 小时陪伴窗口内, 用小模型结合危机后的双方对话判断是否解除。"
        "用户明确安全/好转, 或肯定回答 AI 的安全问句即解除 (一次即可); 含糊/仍有风险判 guard。",
        CRISIS_FOLLOWUP_CLASSIFY_PROMPT,
    ),

    # ── 初始化 (背景生成) ──
    PromptDefinition(
        "agent.personality_scoring", "AI 性格打分", "初始化", "初始化",
        "《记忆部分产品手册》§1.2-1.3 + 《终稿·指令模版 4.19》P25-26「AI性格打分」: "
        "7 维 (活泼/理性/感性/计划/随性/脑洞/幽默) → MBTI 4 轴 (EI/NS/TF/JP) + 性格画像 summary. "
        "agent 创建时后台异步调用, 不阻塞 API 响应.",
        PERSONALITY_SCORING_PROMPT,
    ),
    PromptDefinition(
        "character.generation", "AI 背景单步生成", "初始化", "初始化",
        "《记忆部分产品手册》§1.4「AI背景生成」单步 LLM 调用: 输入姓名/性别/年龄/职业/MBTI/7 维 → "
        "输出全 5 维 L1 记忆 JSON (身份/偏好/生活/情绪/思维). "
        "占位符: {name} {gender_zh} {age} {career_title} {career_duties} {career_clients} "
        "{career_income} {career_social_value} {mbti_type} {mbti_summary} "
        "{ei}/{inv_ei}/{ns}/{inv_ns}/{tf}/{inv_tf}/{jp}/{inv_jp} "
        "{liveliness}/{rationality}/{sensitivity}/{planning}/{spontaneity}/{imagination}/{humor} "
        "—— 编辑时不要删除任何 {} 占位符, 也不要破坏 JSON 结构示意.",
        CHARACTER_GENERATION_PROMPT,
    ),
    PromptDefinition(
        "character.repair_missing_fields", "背景生成·缺字段补齐", "初始化", "初始化",
        "【工程附加】无 spec 出处. character profile 主路径输出 JSON 偶尔被 max_tokens 截断 → "
        "末尾字段缺失. 本 prompt 注入已生成的角色概要 + 缺字段清单, 让 LLM 只补缺. "
        "{persona_summary} / {missing_fields} 运行时填充.",
        CHARACTER_REPAIR_MISSING_FIELDS_PROMPT,
    ),

    # ── 记忆: 录入 (Memory §2) ──
    PromptDefinition(
        "memory.judgement_user", "记忆判断(用户)", "异步记忆", "记忆",
        "《记忆部分产品手册》§2.1.2: 小模型预筛, 二分类判断用户消息是否值得记忆 (记/不记).",
        MEMORY_JUDGEMENT_USER_PROMPT,
    ),
    PromptDefinition(
        "memory.judgement_ai", "AI 信息记忆判断", "异步记忆", "记忆",
        "《记忆部分产品手册》§2.2.2: 小模型预筛, 二分类判断 AI 自身消息是否值得进入自我记忆 (记/不记).",
        MEMORY_JUDGEMENT_AI_PROMPT,
    ),
    PromptDefinition(
        "memory.extraction_user", "用户长期记忆提取", "异步记忆", "记忆",
        "《记忆部分产品手册》§2.1.3: 拆分 + 五类分类 + importance 打分合并一步, "
        "仅抽用户侧, 存 memories_user (B 库).",
        MEMORY_EXTRACTION_USER_PROMPT,
    ),
    PromptDefinition(
        "memory.extraction_ai", "AI 自我长期记忆提取", "异步记忆", "记忆",
        "《记忆部分产品手册》§2.2.3: 拆分 + 五类分类 + importance 打分合并一步, "
        "仅抽 AI 自我记忆, 存 memories_ai (A 库).",
        MEMORY_EXTRACTION_AI_PROMPT,
    ),

    PromptDefinition(
        "memory.extraction_source_contract", "记忆来源与事件时间归因", "异步记忆", "记忆",
        "逐事实关联已校验原消息；原文时间由规则解析，未确定的时间保留未知。",
        MEMORY_EXTRACTION_SOURCE_CONTRACT_PROMPT,
    ),

    # ── 记忆: 矛盾处理 (Memory §4) ──
    PromptDefinition(
        "memory.contradiction_detection", "矛盾检测(交互)", "交互矛盾", "记忆",
        "《记忆部分产品手册》§4.1: 用户消息 vs L1 核心记忆的热路径矛盾判断, 中/强 relevance 时触发.",
        MEMORY_CONTRADICTION_DETECTION_PROMPT,
    ),
    PromptDefinition(
        "memory.contradiction_inquiry", "矛盾询问", "交互矛盾", "记忆",
        "《记忆部分产品手册》§4.2: 友好追问用户确认矛盾原因 (例:「我记得你之前说住在苏州, 是搬家了吗?」).",
        MEMORY_CONTRADICTION_INQUIRY_PROMPT,
    ),
    PromptDefinition(
        "memory.contradiction_analysis", "矛盾判断(回复分析)", "交互矛盾", "记忆",
        "《记忆部分产品手册》§4.3: 分析用户对追问的回答, 输出 变化 / 新增 / 错误 + 调整方案.",
        MEMORY_CONTRADICTION_ANALYSIS_PROMPT,
    ),
    PromptDefinition(
        "memory.contradiction_reply", "矛盾回复", "交互矛盾", "记忆",
        "《记忆部分产品手册》§4.5: 用户解释后 AI 自然把话题拉回正轨.",
        MEMORY_CONTRADICTION_REPLY_PROMPT,
    ),
    PromptDefinition(
        "memory.pairwise_contradiction", "L1 一致性扫描", "交互矛盾", "记忆",
        "《背景信息》§1.4: agent 创建期 L1 记忆两两扫描矛盾对, 自动 drop 低 importance 那条, 防止人设自相矛盾.",
        MEMORY_PAIRWISE_CONTRADICTION_PROMPT,
    ),
    PromptDefinition(
        "memory.reconciliation", "记忆事实演化裁决", "异步记忆", "记忆",
        "写入前对相似旧记忆做事实关系判定: 重复丢弃、更新旧记忆、合并互补事实、保留或确认冲突.",
        MEMORY_RECONCILIATION_PROMPT,
    ),
    PromptDefinition(
        "memory.consolidation", "L3 记忆整合压缩", "异步记忆", "记忆",
        "Phase 2 每周整合: 把同主题的多条 L3 琐事记忆 (优先日总结产物) 压缩成一条摘要记忆, 原始行归档可溯源.",
        MEMORY_CONSOLIDATION_PROMPT,
    ),

    # ── 记忆: 删除 (Memory §5) ──
    PromptDefinition(
        "memory.deletion_intent", "删除记忆意图识别", "异步记忆", "记忆",
        "《记忆部分产品手册》§5.1: 小模型识别用户是否在要求 AI 忘记/删除某条记忆 "
        "(「忘了吧」/「别记了」等关键词 + 语义).",
        DELETION_INTENT_PROMPT,
    ),

    # ── 情绪标签 ──
    PromptDefinition(
        "emotion.user_label", "用户情绪标签判断", "异步情绪", "情绪",
        "从用户消息抽取主要情绪标签、强度和置信度；不再输出三维向量。",
        USER_EMOTION_LABEL_PROMPT,
    ),

    # ── 作息系统 (Part 1) ──
    PromptDefinition(
        "schedule.life_overview", "生活画像生成", "作息系统", "作息",
        "《终稿·第一部分》§2.1 + 《终稿·指令模版 4.19》P20「AI 生活画像」: "
        "200 字纯文本生活画像, 7 个中文性格维度由 MBTI 4 维反推近似值.",
        LIFE_OVERVIEW_PROMPT,
    ),
    PromptDefinition(
        "schedule.daily_schedule", "每日作息生成", "作息系统", "作息",
        "《终稿·第一部分》§2.1: 70% 概率使用, 生成当天作息 (空闲 / 忙碌 / 很忙碌 / 睡眠 4 状态).",
        DAILY_SCHEDULE_PROMPT,
    ),
    PromptDefinition(
        "schedule.routine_derive", "固定作息补全", "作息系统", "作息",
        "【工程】TIME12 人设没写明的起床/上下班/睡觉/休息日按职业补全一次，存到 agent 档案。占位符 "
        "{occupation}/{age}/{city}/{overview}/{known}/{persona_lines}；输出 JSON。",
        SCHEDULE_ROUTINE_DERIVE_PROMPT,
    ),
    PromptDefinition(
        "schedule.routine_constraints", "每日作息固定作息约束", "作息系统", "作息",
        "【工程】TIME12 追加在每日作息生成指令之后，要求服从固定作息并给每段标 kind。占位符 "
        "{rules}（今天的上下班与起床睡觉要求）/{kinds}（kind 取值）。",
        SCHEDULE_ROUTINE_CONSTRAINTS_PROMPT,
    ),
    PromptDefinition(
        "schedule.routine_retry", "每日作息偏差重试", "作息系统", "作息",
        "【工程】TIME12 生成的作息不符合固定作息时追加在原指令之后重试一次。占位符 "
        "{violations}（偏差列表，如 work_end 19:30≠21:00）。",
        SCHEDULE_ROUTINE_RETRY_PROMPT,
    ),
    PromptDefinition(
        "schedule.daily_schedule_with_memory", "每日作息生成(带用户记忆)", "作息系统", "作息",
        "《终稿·第一部分》§2.1: 30% 概率使用, 作息中包含一项与用户记忆有关的事 "
        "(用户感知「AI 在意我」).",
        DAILY_SCHEDULE_WITH_USER_MEMORY_PROMPT,
    ),
    PromptDefinition(
        "schedule.daily_summary", "昨日生活总结(文本)", "作息系统", "作息",
        "《终稿·第一部分》§2.2: 昨日作息 + 调整 + 主动日志 → 200 字第一人称总结文本.",
        SCHEDULE_DAILY_SUMMARY_PROMPT,
    ),
    PromptDefinition(
        "schedule.daily_summary_memories", "昨日总结拆分打分", "作息系统", "记忆",
        "《终稿·第一部分》§2.3: 把总结文本拆分为记忆条目 + 五类分类 + importance 打分 (0-100).",
        SCHEDULE_DAILY_SUMMARY_MEMORIES_PROMPT,
    ),

    # ── 用户画像 ──
    PromptDefinition(
        "portrait.generation", "用户画像生成", "异步画像", "画像",
        "《记忆部分产品手册》§1.6 + 《终稿·指令模版 4.19》P23: "
        "200 字五段式用户画像 (基础认知 / 偏好 / 思维 / 情感 / 生活).",
        PORTRAIT_GENERATION_PROMPT,
    ),
    PromptDefinition(
        "portrait.update", "用户画像更新", "异步画像", "画像",
        "《记忆部分产品手册》§1.6 + 《终稿·指令模版 4.19》P23: "
        "根据记忆变化增量更新画像 (覆盖式重写, 不追加).",
        PORTRAIT_UPDATE_PROMPT,
    ),
    PromptDefinition(
        "portrait.tags", "用户画像标签生成", "异步画像", "画像标签",
        "根据用户画像和 L1/L2 记忆生成结构化 UI 标签, 带置信度和来源记忆 id.",
        PORTRAIT_TAGS_PROMPT,
    ),

    # ── 主动交流 (Part 4) ──
    PromptDefinition(
        "proactive.common_rules", "主动交流通用前提", "主动交流", "共享前置",
        "日常及活动主动消息共用；只约束语气、事实和边界，具体任务保留输出格式。",
        PROACTIVE_COMMON_RULES_PROMPT,
    ),
    PromptDefinition(
        "proactive.silence_plain", "沉默唤醒(无记忆)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§4.1 沉默唤醒: 不涉及记忆的轻打招呼. "
        "cold-start (亲密度 P1/P2) 阶段权重最高.",
        PROACTIVE_SILENCE_PLAIN_PROMPT,
    ),
    PromptDefinition(
        "proactive.silence_ai_memory", "沉默唤醒(AI记忆)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§4.1 沉默唤醒: 基于 AI 自身 L1/L2 记忆轻带一句.",
        PROACTIVE_SILENCE_AI_MEMORY_PROMPT,
    ),
    PromptDefinition(
        "proactive.silence_user_memory", "沉默唤醒(用户记忆)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§4.1 沉默唤醒: 基于用户 L1/L2 记忆轻带一句.",
        PROACTIVE_SILENCE_USER_MEMORY_PROMPT,
    ),
    PromptDefinition(
        "proactive.silence_schedule", "沉默唤醒(作息)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§4.1 沉默唤醒: 基于 AI 当前作息状态分享一句.",
        PROACTIVE_SILENCE_SCHEDULE_PROMPT,
    ),
    PromptDefinition(
        "proactive.memory_ai", "记忆主动(AI记忆)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§4.2 记忆主动: AI 有感而发分享自己的经历.",
        PROACTIVE_MEMORY_AI_PROMPT,
    ),
    PromptDefinition(
        "proactive.memory_user", "记忆主动(用户记忆)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§4.2 记忆主动: AI 忽然想起用户曾说过的事.",
        PROACTIVE_MEMORY_USER_PROMPT,
    ),
    PromptDefinition(
        "proactive.memory_topic_rerank", "记忆主动(话题相关性 rerank)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§3.2/§4.2 记忆抽取需匹配话题方向: "
        "utility model 从 30 条候选中挑出与 topic_theme 最相关的最多 3 条, "
        "失败回退到 importance 倒排.",
        PROACTIVE_MEMORY_TOPIC_RERANK_PROMPT,
    ),
    PromptDefinition(
        "proactive.scheduled_scene", "定时情景(AI作息)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§1.3: 40% 概率定时情景, 基于 AI 当前作息状态分享一句.",
        PROACTIVE_SCHEDULED_SCENE_PROMPT,
    ),
    PromptDefinition(
        "proactive.recent_dialogue", "A模式·带时间感知历史对话搭话", "主动交流", "主动消息",
        "《主动交流提示词（新增）》提示词3: 根据近两天带时间戳的聊天记录生成贴合时间差的"
        "全新搭话, 关心追问后续 / 话题轻度延伸由代码随机二选一。warming/intimate 阶段参与"
        "记忆主动与沉默唤醒抽签, 近两天没聊过时兜底回其他来源。"
        "占位符: {recent_dialogue} {current_time} {approach} {personality_brief}。",
        PROACTIVE_RECENT_DIALOGUE_PROMPT,
    ),
    PromptDefinition(
        "proactive.topic_completion_judge", "话题完结度判定", "主动交流", "主动消息",
        "《主动交流提示词（新增）》提示词1: AI 说完最后一句满 5 分钟用户未回时, 小模型判定"
        "已完结 / 未完结。未完结 → B 模式追问; 已完结 → A 模式。结论同时供被动回复承接使用。"
        "占位符: {conversation} {user_last_time} {current_time}。",
        PROACTIVE_TOPIC_COMPLETION_JUDGE_PROMPT,
    ),
    PromptDefinition(
        "proactive.followup_unfinished", "B模式·话题未完结温柔追问", "主动交流", "主动消息",
        "《主动交流提示词（新增）》提示词2: 话题未完结·对话中断温柔追问, 单会话仅一次。"
        "占位符: {conversation} {ai_last_time} {current_time} {time_scene} {personality_brief}。",
        PROACTIVE_FOLLOWUP_UNFINISHED_PROMPT,
    ),
    PromptDefinition(
        "proactive.decay_final", "衰减最后一次回复", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§8 三级阶梯衰减: "
        "第三阶段 (n=6, 30 天内 1 次) 唯一一次温和告别, n≥7 后永久停止.",
        PROACTIVE_DECAY_FINAL_PROMPT,
    ),
    PromptDefinition(
        "proactive.trending_section", "热点参考段", "主动交流", "主动消息",
        "【工程扩展·V0】主动消息命中 trending 概率或管理员强制联网时, "
        "追加在 silence_wakeup / scheduled_scene / special_date prompt 末尾. "
        "占位符 {trending}. 现仅特殊日期祝福使用; A 模式热点改走 4-1/4-2/4-3 三段.",
        PROACTIVE_TRENDING_SECTION_PROMPT,
    ),
    PromptDefinition(
        "proactive.trending_pick_random", "A模式·随机热点筛选", "主动交流", "主动消息",
        "《主动交流提示词（新增）》提示词4-1: 从 48 小时热点候选中随机筛一条轻松无争议的,"
        " 输出 100 字内摘要 (JSON 带候选序号, 供链接卡片挂同一条)。占位符: {candidates}。",
        PROACTIVE_TRENDING_PICK_RANDOM_PROMPT,
    ),
    PromptDefinition(
        "proactive.trending_pick_interest", "A模式·用户爱好匹配热点筛选", "主动交流", "主动消息",
        "《主动交流提示词（新增）》提示词4-2: 按用户爱好记忆筛匹配的热点, 输出 100 字内摘要;"
        " 无匹配 (index=-1) 自动切换随机热点。占位符: {user_hobbies} {candidates}。",
        PROACTIVE_TRENDING_PICK_INTEREST_PROMPT,
    ),
    PromptDefinition(
        "proactive.trending_chat", "A模式·热点生成闲聊消息", "主动交流", "主动消息",
        "《主动交流提示词（新增）》提示词4-3: 按筛选好的热点摘要生成一句真人随手分享的"
        "闲聊短句。占位符: {hot_summary} {personality_brief}。",
        PROACTIVE_TRENDING_CHAT_PROMPT,
    ),
    PromptDefinition(
        "proactive.first_greeting", "AI首次打招呼", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§12 开场主动第一句话: "
        "用户首次进入聊天 / WS 建联且历史为空时 AI 的开场白.",
        PROACTIVE_FIRST_GREETING_PROMPT,
    ),
    PromptDefinition(
        "music.accept_invite", "音乐共听(接受邀请)", "聊天热路径", "音乐共听",
        "【工程扩展】用户从音乐页发送 music_track 邀请卡片且 AI 当前 idle 时的接受回复.",
        MUSIC_ACCEPT_INVITE_PROMPT,
    ),
    PromptDefinition(
        "music.busy_reject", "音乐共听(忙碌拒绝)", "聊天热路径", "音乐共听",
        "【工程扩展】用户发送 music_track 邀请卡片但 AI 当前 busy/very_busy 时的委婉拒绝.",
        MUSIC_BUSY_REJECT_PROMPT,
    ),
    PromptDefinition(
        "music.sleep_reject", "音乐共听(睡眠拒绝)", "聊天热路径", "音乐共听",
        "【工程扩展】用户发送 music_track 邀请卡片但 AI 当前 sleep 时的睡眠拒绝.",
        MUSIC_SLEEP_REJECT_PROMPT,
    ),
    PromptDefinition(
        "music.co_listening_context", "音乐共听(上下文注入)", "聊天热路径", "音乐共听",
        "【工程扩展】会话处于共听中时注入主聊天 prompt 的当前歌曲上下文.",
        MUSIC_CO_LISTENING_CONTEXT_PROMPT,
    ),
    PromptDefinition(
        "music.user_exit", "音乐共听(用户退出)", "聊天热路径", "音乐共听",
        "【工程扩展】用户主动结束共听时的轻量告别回复.",
        MUSIC_USER_EXIT_PROMPT,
    ),
    PromptDefinition(
        "music.busy_exit", "音乐共听(AI忙碌退出)", "聊天热路径", "音乐共听",
        "【工程扩展】共听中 AI 状态转忙时的被动退出回复.",
        MUSIC_BUSY_EXIT_PROMPT,
    ),
    PromptDefinition(
        "music.user_pause_exit", "音乐共听(用户暂停退出)", "聊天热路径", "音乐共听",
        "【工程扩展】共听中用户暂停超过阈值时的轻量询问回复.",
        MUSIC_USER_PAUSE_EXIT_PROMPT,
    ),
    PromptDefinition(
        "music.user_pause_followup_decision", "音乐共听(暂停追问判断)", "聊天热路径", "音乐共听",
        "【工程扩展】共听中用户暂停超过阈值后，结合最近对话判断是否需要追问.",
        MUSIC_USER_PAUSE_FOLLOWUP_DECISION_PROMPT,
    ),
    PromptDefinition(
        "music.user_absent_exit", "音乐共听(用户离开后AI退出)", "聊天热路径", "音乐共听",
        "【工程扩展】用户暂停/断线退出后未恢复，AI 等待一段时间后退出共听.",
        MUSIC_USER_ABSENT_EXIT_PROMPT,
    ),
    PromptDefinition(
        "music.switch_track", "音乐共听(切歌)", "聊天热路径", "音乐共听",
        "【工程扩展】双方正在共听时用户分享另一首歌，AI 以切歌方式接住.",
        MUSIC_SWITCH_TRACK_PROMPT,
    ),
    PromptDefinition(
        "music.track_changed_manual", "音乐共听(手动切歌)", "聊天热路径", "音乐共听",
        "【工程扩展】双方正在共听时用户手动上一首/下一首或点旧卡切歌，AI 轻量回应.",
        MUSIC_TRACK_CHANGED_MANUAL_PROMPT,
    ),
    PromptDefinition(
        "music.track_changed_auto", "音乐共听(自动连播)", "聊天热路径", "音乐共听",
        "【工程扩展】双方正在共听时歌曲自然播完自动下一首，AI 低频回应.",
        MUSIC_TRACK_CHANGED_AUTO_PROMPT,
    ),
    PromptDefinition(
        "music.agent_join_after_busy", "音乐共听(AI忙后加入)", "聊天热路径", "音乐共听",
        "【工程扩展】用户发起共听但 AI 忙碌，AI 后续空闲时主动加入.",
        MUSIC_AGENT_JOIN_AFTER_BUSY_PROMPT,
    ),
    PromptDefinition(
        "music.agent_late_missed", "音乐共听(AI错过加入)", "聊天热路径", "音乐共听",
        "【工程扩展】用户发起共听后停止播放，AI 后续空闲时表达错过.",
        MUSIC_AGENT_LATE_MISSED_PROMPT,
    ),
    PromptDefinition(
        "music.proactive_recommend", "音乐主动推荐", "主动交流", "音乐共听",
        "【工程扩展】主动交流系统选择音乐作为话题时的推荐语.",
        MUSIC_PROACTIVE_RECOMMEND_PROMPT,
    ),
    PromptDefinition(
        "proactive.special_holiday", "特殊日期(节日)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§10 + 《终稿·第五部分 时间日期系统》§4.1: "
        "春节 / 元旦 / 静态节假日表命中时主动祝福.",
        PROACTIVE_SPECIAL_HOLIDAY_PROMPT,
    ),
    PromptDefinition(
        "proactive.special_birthday", "特殊日期(生日)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§10 + 《终稿·第五部分 时间日期系统》§4.1: "
        "用户 / AI 生日主动祝福 (从 memories 身份/生日 提取).",
        PROACTIVE_SPECIAL_BIRTHDAY_PROMPT,
    ),
    PromptDefinition(
        "proactive.special_reminder", "特殊日期(提醒)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§10 + 《终稿·第五部分 时间日期系统》§4.2: "
        "用户 / AI 提醒日期主动提醒 (memories 生活/提醒 子类 + occur_time 命中).",
        PROACTIVE_SPECIAL_REMINDER_PROMPT,
    ),
    PromptDefinition(
        "proactive.special_combined", "特殊日期(合并)", "主动交流", "主动消息",
        "《终稿·第四部分 主动交流》§10.3: 同日多个特殊日期合并到一条消息 (避免一日多次打扰).",
        PROACTIVE_SPECIAL_COMBINED_PROMPT,
    ),
    PromptDefinition(
        "proactive.reminder_pre_check", "提醒触发前状态判断", "主动交流", "主动消息",
        "【工程扩展】无字面 spec 出处. 统一提醒系统 timetrigger.actionType=\"reminder\" "
        "触发前调用, 看最近 30 min 对话判别 4 种状态 (completed/cancelled/rescheduled/needed) "
        "→ 决定归档 / 改时刻 / 续期 / 发送. 占位符: {summary} {trigger_time} {recent_messages}.",
        REMINDER_PRE_CHECK_PROMPT,
    ),
    PromptDefinition(
        "proactive.reminder_message", "提醒发送消息", "主动交流", "主动消息",
        "【工程扩展】统一提醒系统按精确 occur_time 触发的实际提醒消息. "
        "替代 proactive.special_reminder 的旧「起床后 idle」路径 (后者保留给节日/生日/重要日期). "
        "占位符: {personality_brief} {summary}.",
        REMINDER_MESSAGE_PROMPT,
    ),
    PromptDefinition(
        "intent.record_confirm_reply", "记录请求确认回复", "意图处理", "意图",
        "【工程扩展】RECORD_REQUEST 意图短路回复. 用户说「提醒我X」/「记得X」/「X 月 X 日是我生日」 "
        "时, AI 用 1-2 句确认已记下 (不延展话题, 不查记忆). "
        "占位符: {personality_brief} {summary} {when_text} {is_recurring}.",
        RECORD_CONFIRM_REPLY_PROMPT,
    ),
    PromptDefinition(
        "intent.record_ask_time", "记录请求反问时间", "意图处理", "意图",
        "【工程扩展】RECORD_REQUEST 意图但时间没说清, AI 反问时间补全. "
        "1 句短话, 针对**用户漏掉的时间粒度**问 (年/月/日/时), 不重复已知信息. "
        "失败/超时 fallback 到固定模板'嗯嗯, 大概什么时候呀?'. "
        "占位符: {personality_brief} {user_message}.",
        RECORD_ASK_TIME_PROMPT,
    ),

    # ── 边界系统 (Part 3 §2) ──
    PromptDefinition(
        "boundary.attack_target", "攻击目标识别", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.6 + 《终稿·指令模版 4.19》: "
        "攻击目标四分类 (攻击 AI / 攻击第三方 / 无负面 / 无目标脏话).",
        ATTACK_TARGET_PROMPT,
    ),
    PromptDefinition(
        "boundary.attack_level", "攻击级别识别", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.4-§2.6: 攻击级别判定 K1 (轻) / K2 (中) / K3 (重).",
        ATTACK_LEVEL_PROMPT,
    ),
    PromptDefinition(
        "boundary.banned_word", "违禁词判断", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.6: 判断消息是否含违禁内容 (谐音 / 缩写 / 涉黄涉暴等), "
        "语义级兜底关键词漏判.",
        BANNED_WORD_PROMPT,
    ),
    PromptDefinition(
        "boundary.positive_interaction", "正向互动判断", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.5: 判断消息是否构成正向互动 (感谢/善意/积极反馈/正向情绪), "
        "用于门控 +20 耐心恢复, 防中性应答与普通问询滥发.",
        POSITIVE_INTERACTION_PROMPT,
    ),
    PromptDefinition(
        "boundary.persona_lock", "边界回复人设锁", "边界系统", "边界",
        "【工程补丁】无字面 spec 章节. boundary 短路路径绕开 chat.system_base 主回复 prompt, "
        "K1/K2/K3 / blacklist / final_warning 等模板没有 \"你不是 AI\" 约束, LLM 被骂时容易"
        "退回 \"作为 AI 助手...\" 安全回复. 此前缀在 generate_boundary_reply_llm 内统一注入"
        "到所有 boundary reply prompt 顶部, 一处改动 5 个模板都受益. 占位符: {personality_brief}.",
        BOUNDARY_PERSONA_LOCK_PROMPT,
    ),
    PromptDefinition(
        "boundary.light_attack_reply", "轻度攻击回复(K1)", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§5.4: K1 级别回复——微微不舒服, 表达「以后别这么说」.",
        LIGHT_ATTACK_REPLY_PROMPT,
    ),
    PromptDefinition(
        "boundary.medium_attack_reply", "中度攻击回复(K2)", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§5.4: K2 级别回复——认真但不过激, 让对方感受到情绪.",
        MEDIUM_ATTACK_REPLY_PROMPT,
    ),
    PromptDefinition(
        "boundary.severe_attack_reply", "重度攻击回复(K3)", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§5.4: K3 级别回复——坚定明确表达底线,「再这样我们没法聊」.",
        SEVERE_ATTACK_REPLY_PROMPT,
    ),
    PromptDefinition(
        "boundary.medium_patience_reply", "中耐心回复", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.3: 耐心 30-69 (medium) 区间的正常对话, 自然带出情绪余波.",
        MEDIUM_PATIENCE_REPLY_PROMPT,
    ),
    PromptDefinition(
        "boundary.low_patience_reply", "低耐心回复", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.3: 耐心 1-29 (low) 区间的简短冷淡回复.",
        LOW_PATIENCE_REPLY_PROMPT,
    ),
    PromptDefinition(
        "boundary.final_warning", "最终警告", "边界系统", "边界",
        "【PM 后期补丁】《终稿·指令模版 4.19》【最终警告】段: "
        "攻击 AI 扣分后 patience<20 时覆写 K1/K2/K3. "
        "《终稿·第三部分 交互系统》§2.6 步骤 5.4 未列此档, 是 spec 定稿后追加的 PM 规则.",
        BOUNDARY_FINAL_WARNING_PROMPT,
    ),
    PromptDefinition(
        "boundary.blacklist_reply", "拉黑回复", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.6: 耐心 ≤ 0 (blocked) 状态下的固定拒绝话术.",
        BLACKLIST_REPLY_PROMPT,
    ),
    PromptDefinition(
        "boundary.apology_reply", "道歉/承诺回复", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.6.2.1: "
        "接受用户道歉 / 承诺后的和解回复 (拉黑态可解除, 耐心恢复至 70).",
        APOLOGY_REPLY_PROMPT,
    ),
    PromptDefinition(
        "boundary.patience_instruction_medium", "情绪状态提醒(中耐心)", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.3 / 5B.4: 耐心 30-69 (medium) 时注入主回复"
        " system prompt 的「情绪状态提醒」段——语气带点冷淡。",
        BOUNDARY_PATIENCE_MEDIUM_INSTRUCTION_PROMPT,
    ),
    PromptDefinition(
        "boundary.patience_instruction_low", "情绪状态提醒(低耐心)", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.3 / 5B.4: 耐心 1-29 (low) 时注入主回复"
        " system prompt 的「情绪状态提醒」段——简短冷漠。",
        BOUNDARY_PATIENCE_LOW_INSTRUCTION_PROMPT,
    ),
    PromptDefinition(
        "boundary.patience_instruction_blocked", "情绪状态提醒(拉黑态)", "边界系统", "边界",
        "《终稿·第三部分 交互系统》§2.3 / 5B.4: 拉黑态 (仅道歉消息可达) 时注入主回复"
        " system prompt 的「情绪状态提醒」段——还在生气但不完全无视。",
        BOUNDARY_PATIENCE_BLOCKED_INSTRUCTION_PROMPT,
    ),
    PromptDefinition(
        "boundary.apology", "道歉真诚度检测", "边界系统", "边界",
        "【工程扩展】拉黑态防 spam-unblock: sincerity ≥ 0.5 阈值闸门用户是否真心道歉. "
        "《终稿·第三部分 交互系统》§2.6.2.1 的 intent.unified 仅做意图分类, 不评估真诚度——"
        "本 prompt 是工程补充, 防止反复短道歉刷解封.",
        APOLOGY_PROMPT,
    ),

    # ── 意图识别 + 短路回复 (Part 3 §3) ──
    PromptDefinition(
        "intent.unified", "统一意图识别", "意图识别", "意图",
        "《终稿·第三部分 交互系统》§3.3 step 1: 多选意图识别 "
        "(8 类: 终结 / 计划查询 / 作息调整 / 当前状态 / 道歉承诺 / 删除 / 久远记忆 / 日常交流). "
        "用户消息 > 4 字符时使用.",
        INTENT_UNIFIED_PROMPT,
    ),
    PromptDefinition(
        "intent.split", "用户意图拆分", "意图识别", "意图",
        "《终稿·第三部分 交互系统》§3.3 step 2-3: "
        "多意图消息拆成 {label: fragment} 子意图片段, 主意图先回复, 其余依次 sub-intent 递归.",
        INTENT_SPLIT_PROMPT,
    ),
    PromptDefinition(
        "intent.end_reply", "终结意图回复", "意图处理", "意图",
        "《终稿·第三部分 交互系统》§3 终结意图: 用户表达想结束对话时的告别回复.",
        END_REPLY_PROMPT,
    ),
    PromptDefinition(
        "intent.schedule_query_reply", "计划查询回复", "意图处理", "意图",
        "《终稿·第三部分 交互系统》§3.2: 询问当前计划意图——回答 AI 当前 / 未来日程 (基于 daily_schedule 数据).",
        SCHEDULE_QUERY_REPLY_PROMPT,
    ),
    PromptDefinition(
        "intent.schedule_adjust_reply", "作息调整回复", "意图处理", "意图",
        "《终稿·第三部分 交互系统》§3.2: 作息调整意图——同意用户调整作息并输出 adjustment 写库.",
        SCHEDULE_ADJUST_REPLY_PROMPT,
    ),
    PromptDefinition(
        "intent.current_state_reply", "当前状态回复", "意图处理", "意图",
        "《终稿·第三部分 交互系统》§3.2: 询问当前状态意图——回答 AI 现在在做什么 (调用 get_current_status).",
        CURRENT_STATE_REPLY_PROMPT,
    ),
    PromptDefinition(
        "intent.deletion_confirm", "删除意图确认", "意图处理", "意图",
        "《记忆部分产品手册》§5: 用户表达删除意图后, 询问其具体想删除的内容.",
        DELETION_CONFIRM_PROMPT,
    ),
    PromptDefinition(
        "intent.deletion_reply", "删除回复", "意图处理", "意图",
        "《记忆部分产品手册》§5: 删除执行后表示已忘记并自然带过.",
        DELETION_REPLY_PROMPT,
    ),

    # ── 记忆: 检索 + 分级回复 (Memory §3) ──
    PromptDefinition(
        "memory.relevance", "回忆相关度判断", "日常交流", "记忆",
        "《记忆部分产品手册》§3.1: 判断当前消息与记忆的强 / 中 / 弱相关度. "
        "占位符 {message} (用户当前消息) + {context} (最近几轮对话). "
        "{context} 为 spec 偏离 (spec 仅输入单条用户消息), 工程加入用于解析省略式追问 "
        "(例「颜色呢?」), 见 CLAUDE.md 偏离表 #9.",
        MEMORY_RELEVANCE_PROMPT,
    ),
    PromptDefinition(
        "memory.l3_trigger", "L3 唤醒判断", "日常交流", "记忆",
        "《记忆部分产品手册》§3.2 step 2-3: 是否需要调用 L3 久远记忆 "
        "(输出: 不满纠正 / 请求更久 / 无).",
        L3_TRIGGER_PROMPT,
    ),
    PromptDefinition(
        "chat.web_search_usage", "联网结果使用规则", "聊天热路径", "聊天",
        "【工程扩展】仅在本轮联网搜索命中时注入主回复 system prompt 末尾. "
        "搜索结果作为工具输出落在上下文最末尾, 显著性压过对话历史与记忆, 实测导致: "
        "重复端出刚聊过的内容 / 每轮宣告「刚搜了下」/ 问 AI 偏好却答成榜单播报. "
        "本段贴近生成位置纠正这三点. 无占位符.",
        WEB_SEARCH_USAGE_PROMPT,
    ),
    PromptDefinition(
        "chat.web_search_recent_titles", "刚聊过的作品", "聊天热路径", "聊天",
        "【工程扩展】联网轮附加: 列出最近几轮对话里出现过的作品名 (《》标记), "
        "让模型不要把它们当新信息重复端出. 实测抽象规则「别重复刚聊过的」只把重复率 "
        "3/5 降到 2/5 (模型要自己扫几十条历史), 给出具体清单后降到 0/6. "
        "占位符 {titles}. 用户当前消息里自己提到的标题不列入 (那是他主动问的).",
        WEB_SEARCH_RECENT_TITLES_PROMPT,
    ),
    PromptDefinition(
        "chat.repetition_guard_section", "避免重复", "聊天热路径", "聊天",
        "【工程补丁】主回复会照抄历史里自己刚说过的句子 (2026-10-15 连续 4 条以「你今天"
        "还忙吗」结尾). 代码在最近 6 次 AI 回复里检出出现 ≥2 次的句子 "
        "(chat/repetition_guard), 有才注入, 放在本轮 system 段. 占位符 {phrases}.",
        CHAT_REPETITION_GUARD_PROMPT,
    ),
    PromptDefinition(
        "chat.previous_reply_ack_section", "刚说过的话（对方附和）", "聊天热路径", "聊天",
        "【工程补丁】对方只回了「是呀/嗯/好」这类附和时, 主回复常把上一轮换个说法再说一遍 "
        "(2026-11-02 生产 7 天: 5.2%, 其余轮次 1.8%). 代码判定附和才注入, 放在本轮 system "
        "段末尾. 占位符 {previous} = 上一轮回复原文.",
        CHAT_PREVIOUS_REPLY_ACK_PROMPT,
    ),
    PromptDefinition(
        "chat.previous_reply_overlap_section", "刚说过的话（上一轮在这句之后）", "聊天热路径", "聊天",
        "【工程补丁】对方连发两句, 第二句到时第一句的回复正在生成: 上一轮回复排在当前消息之后, "
        "可能已顺带接过它 (2026-11-02 生产 7 天: 9.8% 复述上一轮). 代码检出才注入. "
        "占位符 {previous} = 上一轮回复原文.",
        CHAT_PREVIOUS_REPLY_OVERLAP_PROMPT,
    ),
    PromptDefinition(
        "chat.previous_reply_other_section", "刚说过的话（普通轮次）", "聊天热路径", "聊天",
        "【工程补丁】对方有新内容 (不是附和、也不是交叠) 时主回复同样常复述上一轮: 2026-10 生产 30 天"
        "普通轮次的复读 64% 复述紧挨着的上一轮、52% 出现在本轮第一条, 21% 是没被接的问题又问一遍. "
        "有上一轮 AI 回复即注入, 放在当前用户消息之后、紧挨生成处 (放在消息之前时回放效果不到一半). 回放评测 8×8 次: "
        "普通轮次复读 -3.1 个百分点 (显著), 回应率不降. 占位符 {previous} = 上一轮回复原文.",
        CHAT_PREVIOUS_REPLY_OTHER_PROMPT,
    ),
    PromptDefinition(
        "chat.previous_reply_retry", "复述上一轮时重写", "聊天热路径", "聊天",
        "【工程补丁】主回复的每一条都是上一轮的复述时 (按相邻两字重合度判定), 回复发出前带着这段"
        "再生成一次, 作为最后一条 system 追加在主 prompt 末尾. 占位符 {previous} = 上一轮回复原文.",
        CHAT_PREVIOUS_REPLY_RETRY_PROMPT,
    ),
    PromptDefinition(
        "chat.web_search_decision", "联网搜索判定", "日常交流", "意图",
        "【工程扩展】判断本条消息是否需要实时公开信息 (输出: 需要联网 / 不需要联网). "
        "仅在后台「联网搜索」开关开启 + 关键词粗筛命中时调用; 命中后主回复走方舟 "
        "Responses API 并强制调用 web_search 工具 — 实测角色模型在完整人设 prompt 下 "
        "自主触发率为 0, 必须由我方判定后强制. 占位符 {message} + {context}.",
        WEB_SEARCH_DECISION_PROMPT,
    ),
    PromptDefinition(
        "memory.weak_reply", "弱记忆回复", "日常交流", "记忆",
        "《记忆部分产品手册》§3.4: 弱相关度回复——不显式引用记忆, 只保持自然.",
        WEAK_MEMORY_REPLY_PROMPT,
    ),
    PromptDefinition(
        "memory.medium_reply", "中记忆回复", "日常交流", "记忆",
        "《记忆部分产品手册》§3.4: 中相关度回复——自然带过记忆中的相关事实.",
        MEDIUM_MEMORY_REPLY_PROMPT,
    ),
    PromptDefinition(
        "memory.strong_reply", "强记忆回复", "日常交流", "记忆",
        "《记忆部分产品手册》§3.4: 强相关度回复——直接基于记忆作出关心式或事实呼应回复.",
        STRONG_MEMORY_REPLY_PROMPT,
    ),
    PromptDefinition(
        "memory.l3_reply", "久远记忆回复", "日常交流", "记忆",
        "《记忆部分产品手册》§3.2 step 4: L3 久远记忆的模糊回复, 语气「我好像记得...」.",
        L3_MEMORY_REPLY_PROMPT,
    ),

    # ── 回复加工 (Part 3 §5 / §6) ──
    PromptDefinition(
        "reply.delay_explanation", "延迟解释回复", "异步回复", "回复加工",
        "《终稿·第三部分 交互系统》§6.5: "
        "实际延迟 ≥ 1 分钟时, 在主回复之前独立推送的延迟解释消息 (例「刚在忙...」).",
        DELAY_EXPLANATION_PROMPT,
    ),
    PromptDefinition(
        "reply.delay_reason_conversation_mode", "延迟原因(交流状态)", "异步回复", "回复加工",
        "《终稿·第三部分 交互系统》§6: 「回复时机说明」段 {delay_reason} 的分场景文案——"
        "连续聊天中回复更快。",
        REPLY_DELAY_REASON_CONVERSATION_MODE_PROMPT,
    ),
    PromptDefinition(
        "reply.delay_reason_high_emotion", "延迟原因(高情绪)", "异步回复", "回复加工",
        "《终稿·第三部分 交互系统》§6: 「回复时机说明」段 {delay_reason} 的分场景文案——"
        "用户高情绪时更快接住。",
        REPLY_DELAY_REASON_HIGH_EMOTION_PROMPT,
    ),
    PromptDefinition(
        "reply.delay_reason_sleep", "延迟原因(睡眠)", "异步回复", "回复加工",
        "《终稿·第三部分 交互系统》§6: 「回复时机说明」段 {delay_reason} 的分场景文案——"
        "睡眠中没看到消息。占位符 {activity}。",
        REPLY_DELAY_REASON_SLEEP_PROMPT,
    ),
    PromptDefinition(
        "reply.delay_reason_very_busy", "延迟原因(很忙碌)", "异步回复", "回复加工",
        "《终稿·第三部分 交互系统》§6: 「回复时机说明」段 {delay_reason} 的分场景文案——"
        "当天最忙时段。占位符 {activity}。",
        REPLY_DELAY_REASON_VERY_BUSY_PROMPT,
    ),
    PromptDefinition(
        "reply.delay_reason_busy", "延迟原因(忙碌)", "异步回复", "回复加工",
        "《终稿·第三部分 交互系统》§6: 「回复时机说明」段 {delay_reason} 的分场景文案——"
        "忙碌导致回复拖后。占位符 {activity}。",
        REPLY_DELAY_REASON_BUSY_PROMPT,
    ),
    PromptDefinition(
        "reply.delay_reason_default", "延迟原因(默认)", "异步回复", "回复加工",
        "《终稿·第三部分 交互系统》§6: 「回复时机说明」段 {delay_reason} 的兜底文案。"
        "占位符 {activity}。",
        REPLY_DELAY_REASON_DEFAULT_PROMPT,
    ),
    PromptDefinition(
        "reply.emotion_detection", "AI 语句情绪识别", "回复加工", "回复加工",
        "《终稿·第三部分 交互系统》§5 step 1: "
        "识别 AI 自身回复的情绪标签 (12 类) + 强度 (0-100), 用于 §5 emoji / sticker 概率计算.",
        AI_REPLY_EMOTION_PROMPT,
    ),
    # Phase: reply.split_2 / reply.split_3 已删除. 历史用小模型二次拆分,
    # 引入截断 + 扩写 2 个 bug. 主 LLM 已在 response_instruction 被指令
    # "分N条||分隔", 信主 LLM 输出 (按 ||/\\n\\n 切, 见 split_and_validate_replies).
]

PROMPT_DEFINITION_MAP = {definition.key: definition for definition in PROMPT_DEFINITIONS}
