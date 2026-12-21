"""Async memory pipeline.

Orchestrates: extract -> score -> dedup -> store -> embed -> entity link.
Runs as FastAPI BackgroundTasks (non-blocking).

Spec 第二部分 §2.1 / §2.2：用户侧与 AI 侧各走一条独立管线，`side` 决定抽取 prompt 与
存储归属（B 库 / A 库）。owner 不再由 LLM 推断。

L1 冲突处理完全走 spec §4 交互矛盾机制（热路径询问用户确认）—
录入期不自动降级/修改 L1，避免绕过用户确认（spec §1.5.1）。
"""

import logging
from datetime import datetime, time
from typing import Literal

from app.observability.events import EVT_MEMORY_IDENTITY_REPAIR, EVT_MEMORY_STORED
from app.services.memory.storage.entity_repo import (
    record_entities_for_memory,
    record_preferences_for_memory,
    record_topics_for_memory,
)
from app.services.memory.recording.call_noise import SourceChannel, call_noise, uses_call_source
from app.services.memory.recording.outcomes import active_checkpoint
from app.services.memory.recording.extraction import extract_memories
from app.services.memory.recording.filter import should_extract_memory
from app.services.memory.recording.pre_filter import (
    is_user_fact_acknowledgement,
    should_memorize,
)
from app.services.memory import provenance as provenance_mod
from app.services.memory.storage.persistence import store_memory, log_memory_changelog
from app.services.memory.lifecycle.quality import log_memory_evidence
from app.services.memory.config import (
    L1_MIN_IMPORTANCE,
    RECURRENCE_PERIODIC,
    level_for_importance,
)
from app.services.memory.recording.identity_repair import (
    repair_identity_classification,
)
from app.services.memory.taxonomy import (
    LEGACY_TYPE_TO_MAIN_CATEGORY,
    SUBCATEGORY_ALIASES,
    l1_promotion_requirement,
)
from app.services.time_domain.parser import has_explicit_time, parse_with_statement_time
from app.services.time_domain.clock import _now_corrected, ensure_aware
from app.services.workspace.workspaces import get_active_workspace, resolve_workspace_id

logger = logging.getLogger(__name__)

Side = Literal["user", "ai"]


class MemoryExtractionError(RuntimeError):
    """Raised when the extraction LLM hard-fails (timeout / provider error).

    Distinct from a legitimately empty extraction: the caller must NOT advance
    the per-side watermark on this error, otherwise the un-extracted messages
    are lost forever. A later batch will re-cover them.
    """

    def __init__(self, message: str, *, kind: str = "extraction_failed",
                 confirmed_write_count: int | None = None):
        super().__init__(message)
        # Only documented categories reach admin diagnostics. Provider errors
        # and source text must never be used as an API-visible reason.
        self.kind = kind if kind in {"prompt_disabled", "source_invalid", "processing_failed",
            "memory_write_conflict", "memory_write_failed", "memory_followup_failed", "memory_receipt_conflict"} else "extraction_failed"
        # Lower bound only: an interrupted write or a split may have committed
        # additional rows before returning. Never treat this as a replay receipt.
        self.confirmed_write_count = confirmed_write_count

async def _create_reminder_timetrigger(
    *,
    user_id: str,
    memory_id: str,
    summary: str,
    occur_time: datetime,
    recurrence: str,
    side: Side,
    require_stored_clock: bool = False,
) -> None:
    """统一提醒系统 (Phase 4.1): 提醒入库 → 同步建 timetrigger.

    spec §4.2 字面是"凌晨扫记忆 → 起床后 idle 触发", 但跟 §5.2 自相矛盾且不支持
    短期闹钟. 改为按精确 occur_time 直接调度 timetrigger; 若 parser 把"明天提醒
    我X"解析为全天范围 (00:00:00) → 退化到起床后第一个空闲段 (复用 special_dates
    的 find_first_idle_after_wakeup, 跟节日/生日触发对齐).

    agent_id 通过 user_id 反查当前 active workspace 取得. 无 active workspace →
    memory 仍入库, 但 trigger 不会创建; Phase 4.2 起 special_dates 路径已删除提醒
    扫描, 没有 fallback. 这里以 WARNING 记录方便 admin 排查丢失的提醒.
    """
    from app.db import db

    try:
        workspace = await get_active_workspace(user_id=user_id)
    except Exception as e:
        logger.warning(f"[MEM-{side}] reminder timetrigger: workspace lookup failed: {e}")
        return
    if not workspace:
        logger.warning(
            f"[MEM-{side}] reminder timetrigger SKIPPED: no active workspace for "
            f"user={user_id[:8]} memory={memory_id[:8]}; reminder will NOT fire"
        )
        return

    agent_id = getattr(workspace, "agentId", None) or getattr(workspace, "ai_agent_id", None)
    if not agent_id:
        logger.warning(
            f"[MEM-{side}] reminder timetrigger SKIPPED: workspace has no agentId "
            f"user={user_id[:8]} memory={memory_id[:8]}"
        )
        return

    if require_stored_clock:
        # Reconciliation/splitting can invalidate the incoming fact clock.
        # Never schedule from an extraction value the write did not retain.
        memory = await db.usermemory.find_first(where={
            "id": memory_id, "userId": user_id, "workspaceId": workspace.id,
            "isArchived": False, "subCategory": "提醒", "occurTime": occur_time,
        })
        if memory is None:
            logger.warning("Reminder clock no longer matches stored memory")
            return

    trigger_time = occur_time
    # Heuristic: parser's _day_range emits start=00:00:00 with no time component.
    # Real "提醒我 0 点喝水" is rare enough we accept the edge case (still fires
    # at the next idle slot, off by ~30min — better than waking at midnight).
    if occur_time.time() == time(0, 0, 0):
        try:
            from app.services.proactive.special_dates import find_first_idle_after_wakeup
            from app.services.schedule_domain.schedule import get_cached_schedule
            schedule = await get_cached_schedule(agent_id)
            trigger_time = find_first_idle_after_wakeup(schedule, occur_time.date())
        except Exception as e:
            logger.warning(
                f"[MEM-{side}] reminder timetrigger: idle fallback failed ({e}); "
                f"using raw occur_time {occur_time}"
            )

    # upsert: 已有 (agent, memory_id) active trigger → update triggerTime + reset
    # lastFired (重设语义); 否则 create. 完整逻辑在 services/reminder/scheduling.py
    # 收口 — 三处历史调用 (pipeline / handler / cancel) 共享一致行为.
    from app.services.reminder.scheduling import upsert_reminder_trigger
    await upsert_reminder_trigger(
        user_id=user_id,
        agent_id=agent_id,
        memory_id=memory_id,
        summary=summary,
        trigger_time=trigger_time,
        recurrence=recurrence,
        side=side,  # type: ignore[arg-type]
    )


# Spec §1.5.2: keywords indicating user expressed that information is important.
# Detected once per pipeline call (on new_conversation), tagged on all extracted
# memories so L2→L1 promotion can verify the condition.
_IMPORTANCE_EXPRESSIONS = (
    "很重要", "一定要记住", "千万别忘", "记住了", "别忘了",
    "这很关键", "非常重要", "特别重要", "务必记住",
)
_AI_EPISTEMIC_UNCERTAINTY_MARKERS = (
    "记不清", "记不太清", "不太记得", "没印象", "没有印象",
    "不确定", "不太确定", "好像", "大概", "可能", "应该", "似乎",
    "印象里", "猜", "估计",
)

# Anti-drift: the AI's stable persona (preferences + identity) is seeded once
# from the creation profile. Chat-time extraction must NEVER mint a NEW 偏好/身份
# self-memory from the AI's own generated replies — that is exactly how a
# hallucinated "我喜欢浅紫色" / "我今年30岁" gets fossilized into a fake persona
# fact that then contradicts the real profile and compounds drift. Episodic
# self-memory (生活/情绪 experiences, e.g. the daily life summary) is unaffected.
_AI_SELF_AUTHORED_BLOCKED_CATEGORIES = frozenset({"偏好", "身份"})


def _compact_text(text: str | None) -> str:
    return "".join((text or "").split())


def _is_uncertain_ai_self_memory(
    *,
    side: Side,
    new_conversation: str,
    content: str,
) -> bool:
    """Guard against persisting epistemically weak AI self claims.

    The extraction model may turn a conversational hedge ("记不清/好像/可能")
    into a structured self-memory. Those claims are not stable facts; keeping
    them out of memories_ai is safer than later asking retrieval to distinguish
    truth from a previous guess.
    """
    if side != "ai":
        return False
    text = _compact_text(f"{new_conversation}\n{content}")
    return any(marker in text for marker in _AI_EPISTEMIC_UNCERTAINTY_MARKERS)


_DEFAULT_IMPORTANCE = 0.5
# 录入即 L1 的最高分以下一档: 不配当核心事实的记忆打再高分也只落 L2。
_NON_CORE_IMPORTANCE_CAP = round(L1_MIN_IMPORTANCE - 0.01, 2)


def _l1_on_insert_allowed(side: str, main: str | None, sub: str | None) -> bool:
    """录入时能否直接落 L1, 跟生命周期的 L1 晋升闸门同一口径。

    用户侧按 taxonomy.l1_promotion_requirement: 情景 / 当下状态 / "其他" 类不进 L1。
    AI 侧聊天自述只有关系里程碑 (生活/交互) 能录入即 L1 —— L1 AI 是人设核心,
    其余由建号种子决定 (见 extraction_ai 规则 10/11)。
    """
    if side == "ai":
        return (main, sub) == ("生活", "交互")
    return l1_promotion_requirement(main, sub) != "never"


def _coerce_importance(raw: object) -> float:
    """LLM 给的 importance → 可比较的 float, 坏值退回默认.

    退回 0.5 而不是丢弃: 0.5 落 L2, 是"存下来但不当核心"的保守选择 —— 抽取
    已经判定这条值得记, 不该因为一个字段格式问题整条丢掉.
    """
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return _DEFAULT_IMPORTANCE
    if value != value or value in (float("inf"), float("-inf")):  # NaN / inf
        return _DEFAULT_IMPORTANCE
    return min(1.0, max(0.0, value))


def _last_ai_line(context_conversation: str) -> str:
    """从 `role: content` 格式的上下文里取最后一句 AI 的话 —— 仅作兜底.

    ⚠️ 记忆管线跑在 AI 回复**之后**, 所以用户侧的 context 末尾往往是 AI 对这句话
    的**回复**, 而不是引出这句话的**提问**:

        assistant: 你今天还好吗      ← 判断 "不好" 需要的是这句
        user: 不好                   (进 new_conversation)
        assistant: 怎么了跟我说说    ← 这一行才是 context 的末尾

    所以调用方应当显式传入正确的那一句 (post_process 知道真实顺序). 这个函数只在
    调用方没传时兜底 —— 后一句同样透露了上文语气, 比完全没有上下文强, 但召回不是
    按它测的.
    """
    for line in reversed((context_conversation or "").splitlines()):
        prefix, sep, content = line.partition(": ")
        if sep and prefix.strip() == "assistant" and content.strip():
            return content.strip()
    return ""


async def process_memory_pipeline(user_id: str, new_conversation: str, *,
    context_conversation: str = "", statement_time: datetime | None = None,
    side: Side = "user", workspace_id: str | None = None,
    evidence_message_ids: list[str] | None = None, evidence_conversation_id: str | None = None,
    prev_ai_line: str | None = None, source_channel: SourceChannel = None) -> list[str]:
    kwargs = dict(user_id=user_id, new_conversation=new_conversation,
        context_conversation=context_conversation, statement_time=statement_time, side=side,
        workspace_id=workspace_id, evidence_message_ids=evidence_message_ids,
        evidence_conversation_id=evidence_conversation_id, prev_ai_line=prev_ai_line,
        source_channel=source_channel)
    if evidence_conversation_id and evidence_message_ids:
        from app.services.memory.recording import receipts
        kwargs['workspace_id'] = await resolve_workspace_id(workspace_id=workspace_id, user_id=user_id)
        try:
            return await receipts.process(execute=_process_memory_pipeline, **kwargs)
        except MemoryExtractionError:
            raise
        except receipts.ExecutionScopeUnavailable as exc:
            raise MemoryExtractionError("Memory source validation failed", kind="source_invalid") from exc
        except receipts.MemoryReceiptError as exc:
            if str(exc) == "memory_plan_source_changed":
                raise MemoryExtractionError("Memory source validation failed", kind="source_invalid") from exc
            raise MemoryExtractionError("Durable memory processing did not complete",
                kind="memory_receipt_conflict") from exc
        except Exception as exc:
            raise MemoryExtractionError("Durable memory processing did not complete",
                kind="memory_receipt_conflict") from exc
    return await _process_memory_pipeline(**kwargs)


async def _process_memory_pipeline(
    user_id: str,
    new_conversation: str,
    *,
    context_conversation: str = "",
    statement_time: datetime | None = None,
    side: Side = "user",
    workspace_id: str | None = None,
    evidence_message_ids: list[str] | None = None,
    evidence_conversation_id: str | None = None,
    prev_ai_line: str | None = None,
    source_channel: SourceChannel = None,
    _durable_batch: dict | None = None,
) -> list[str]:
    """Run the full memory extraction and storage pipeline for one side.

    Args:
        new_conversation: Dialogue to extract from (post-watermark messages).
            Pre-filter + heuristic filter run against this block only.
        context_conversation: Prior dialogue for LLM disambiguation only (no
            extraction). Empty string when no pre-watermark history.
        side: "user" → spec §2.1，抽取用户记忆，存入 memories_user；
              "ai"   → spec §2.2，抽取 AI 自我记忆，存入 memories_ai。
        statement_time: Part 5 §3.1 说出这句话的时间（消息接收时刻）。
            未提供时由 store_memory 取 now() 作为最佳估计。

    Returns list of stored memory IDs.
    """
    workspace_id = await resolve_workspace_id(workspace_id=workspace_id, user_id=user_id)

    from app.services.memory.evidence import EvidenceSource, snapshot_message_sources
    origins = (EvidenceSource("unlinked", "chat_without_message_ids"),)
    async def snapshot_sources():
        try:
            return await snapshot_message_sources(user_id=user_id, workspace_id=workspace_id,
                side=side, message_ids=evidence_message_ids, extraction_input=new_conversation,
                conversation_id=evidence_conversation_id)
        except ValueError as exc:
            raise MemoryExtractionError("Memory source validation failed", kind="source_invalid") from exc

    if evidence_conversation_id and not evidence_message_ids:
        raise MemoryExtractionError("Chat source identities missing", kind="source_invalid")
    if evidence_message_ids:
        # Even a filtered/no-op input must be a valid source before the caller
        # may acknowledge progress. Pin the exact input before either model.
        origins = await snapshot_sources()

    async def validate_sources():
        if evidence_message_ids and await snapshot_sources() != origins:
            raise MemoryExtractionError("Memory source changed", kind="source_invalid")

    strict_clock = bool(evidence_conversation_id and evidence_message_ids)
    from app.services.memory.recording.temporal_sources import source_table, resolve_fact_clock

    frozen = _durable_batch.get("extraction") if _durable_batch else None
    if frozen is not None:
        extraction = frozen
    else:
        extraction = None
        prefilter_provenance: dict = {}
        # A filter decision is also a candidate. The first frozen candidate
        # wins, even if a concurrent worker reaches a different model verdict.
        if not should_extract_memory(new_conversation):
            logger.debug(f"[MEM-{side}] filtered by heuristic filter")
            extraction = {"memories": [], "_empty_reason": "heuristic_filtered",
                          "_provenance": {"stage": "heuristic", "model_called": False}}
        from app.config import settings
        if extraction is None and settings.enable_memory_prefilter:
            memorize = True
            try:
                memorize = await should_memorize(
                    new_conversation, side=side,
                    prev_ai=prev_ai_line if prev_ai_line is not None else _last_ai_line(context_conversation),
                    provenance=prefilter_provenance,
                )
            except Exception as e:
                logger.warning(f"[MEM-{side}] pre-filter failed ({e}), proceeding")
            if not memorize:
                extraction = {"memories": [], "_empty_reason": "prefilter_rejected",
                              "_provenance": {**prefilter_provenance, "stage": "prefilter", "extraction_model_called": False}}
        if extraction is None:
            extraction = await extract_memories(
                new_conversation, context_conversation=context_conversation, side=side,
                **({"source_messages": source_table(origins)} if strict_clock else {}),
            )
            if prefilter_provenance:
                extraction.setdefault("_provenance", {})["prefilter"] = prefilter_provenance
        if extraction.get("_extraction_error"):
            kind = extraction.get("_extraction_error_kind", "llm_failure")
            raise MemoryExtractionError(
                f"extraction did not run for side={side} ({kind}); "
                "watermark must not advance", kind=kind,
            )
        if _durable_batch is not None:
            await validate_sources()
            from app.services.memory.recording.receipts import freeze
            extraction = await freeze(_durable_batch, extraction, origins)
            _durable_batch['extraction'] = extraction
    memories = extraction.get("memories", [])
    await validate_sources()

    if not memories:
        logger.info(f"[MEM-{side}] no memories extracted")
        return []

    # Spec Part 5 §3.1: 解析过程不调大模型。规则引擎作为权威源；只有当
    # 消息里唯一匹配到 1 个时间表述时才覆盖 LLM 的 occur_time — 否则
    # 无法把单个时间归因到多条记忆中的哪一条，回退到 LLM 抽取字段。
    rule_based_occur_time: datetime | None = None
    if not strict_clock and len(memories) == 1 and has_explicit_time(new_conversation):
        parsed = parse_with_statement_time(new_conversation, now=statement_time)
        if len(parsed.event_times) == 1:
            rule_based_occur_time = ensure_aware(parsed.event_times[0].start)

    stored_ids: list[str] = []

    # Batch-level entity type hints (name → type) recovered from the extraction
    # aggregate; per-memory entities are bare names, so we resolve their type
    # here without linking the whole aggregate to every memory.
    entity_type_by_name: dict[str, str] = {}
    for ent in extraction.get("entities", []):
        if isinstance(ent, dict):
            name = str(ent.get("name") or "").strip()
            if name:
                entity_type_by_name[name] = str(ent.get("type") or "other")
    batch_preferences = [
        pref for pref in extraction.get("preferences", []) if isinstance(pref, dict)
    ]

    # Spec §1.5.2 user emphasis only drives user-side L2→L1 promotion.
    user_emphasized = side == "user" and any(
        kw in new_conversation for kw in _IMPORTANCE_EXPRESSIONS
    )

    # Step 3: Store each memory with dedup and conflict check
    write_phase = "preparing"
    try:
        for fact_index, mem in enumerate(memories):
            if mem.get("_erased") is True:
                continue
            write_token = None
            if _durable_batch is not None:
                from app.services.memory.recording.receipts import WriteToken
                from app.services.runtime.execution_scope import ExecutionScope
                write_token = WriteToken(_durable_batch['id'], fact_index, _durable_batch['epoch'],
                    ExecutionScope.from_record(_durable_batch['scope']), side)
            async def skip_fact():
                if write_token is not None:
                    from app.services.memory.recording.receipts import record_skip, fingerprint
                    await record_skip(write_token, fingerprint({'policy_skip': mem}))
            write_phase = "preparing"
            content = mem.get("content", "")
            previous = (_durable_batch or {}).get("_prior_inputs", {}).get(fact_index)
            if previous is not None:
                # Preserve the policy decision of an already committed fact
                # across the change from batch to per-source channel checks.
                from app.services.memory.recording.receipts import fingerprint
                filter_call = previous == fingerprint({"policy_skip": mem})
            else:
                filter_call = uses_call_source(source_channel, mem.get("source_indices"))
            if filter_call and (noise := call_noise(side, content)):
                # VOICE01.04: 通话本身的状态、提问和此刻状态不是事实
                logger.info(f"[MEM-{side}] skipped call noise ({noise}), content_len={len(content)}")
                await skip_fact()
                if (checkpoint := active_checkpoint()) is not None:
                    checkpoint.skipped += 1
                continue
            from app.services.persona_grounding import generated_stable_self_claim
            if side == "ai" and generated_stable_self_claim(content):
                logger.info("[MEM-ai] skipped stable self-claim regardless of category")
                await skip_fact()
                continue
            if side == "ai" and is_user_fact_acknowledgement(content):
                logger.info(
                    f"[MEM-{side}] skipped user-fact acknowledgement: {content[:40]}"
                )
                await skip_fact()
                continue
            if _is_uncertain_ai_self_memory(
                side=side,
                new_conversation=new_conversation,
                content=content,
            ):
                logger.info(
                    f"[MEM-{side}] skipped uncertain self-memory: {content[:40]}"
                )
                await skip_fact()
                continue
            # LLM 偶尔把 importance 输出成字符串 ("0.8") 或 null. 下面的分层比较和
            # clamp 都按数字走, 类型不对会抛 TypeError —— 而这个异常会被上层当成抽取
            # 失败, 水位线卡住不动, 整批消息反复重试同一条坏数据. 在边界收口一次.
            importance = _coerce_importance(mem.get("importance"))
            memory_type = mem.get("type")
            main_category = mem.get("main_category")
            sub_category = mem.get("sub_category")
            # ③ Block self-authored persona claims: the AI must not "learn" new
            # preferences/identity about itself from its own chat output (that is the
            # fabrication→fossilization drift vector). The profile is the sole source
            # of stable persona facts; episodic 生活/情绪 self-memory still flows.
            if side == "ai" and main_category in _AI_SELF_AUTHORED_BLOCKED_CATEGORIES:
                logger.info(
                    f"[MEM-{side}] skipped self-authored persona claim "
                    f"({main_category}/{sub_category}): {content[:40]}"
                )
                await skip_fact()
                continue
            # 提前解 alias: 否则 LLM 输出"备忘"/"提醒我"等别名时, 下游 sub_category=="提醒"
            # 比对会漏判 → recurrence 检测被跳过 → store_memory 把已 alias 解析的"提醒"
            # 行写入但 recurrence=NULL, 一次性提醒过去时间不被降级.
            if sub_category and sub_category in SUBCATEGORY_ALIASES:
                sub_category = SUBCATEGORY_ALIASES[sub_category]

            # 身份事实兜底: LLM 对「用户叫X」这类句式的分类不稳定, 分错时姓名会落进
            # 身份/其他 并被压到 L2, 同时绕过 L1 singleton 保护 (详见 identity_repair).
            if side == "user":
                main_category, sub_category, importance, repair = (
                    repair_identity_classification(
                        summary=content,
                        main_category=main_category,
                        sub_category=sub_category,
                        importance=importance,
                    )
                )
                if repair:
                    logger.info(
                        f"[MEM-{side}] identity repair ({repair}): {content[:40]}",
                        extra={"event": EVT_MEMORY_IDENTITY_REPAIR, "repair": repair},
                    )

            # Reminder importance clamp: extraction prompt asks 0.4-0.6, but LLM
            # drifts upward; without the clamp 1 reminder/week could ride the L2
            # frequency factor up to L1 over a year. Upper bound 0.49 (NOT 0.6) so
            # importance always lands in L3 (level derivation: ≥0.50 → L2). Triggering
            # is by timetrigger directly (key by sub_category="提醒"), so layer
            # demotion is harmless to the reminder feature itself.
            if sub_category == "提醒":
                importance = max(0.4, min(0.49, float(importance)))

            if importance >= L1_MIN_IMPORTANCE and not _l1_on_insert_allowed(
                side,
                main_category or LEGACY_TYPE_TO_MAIN_CATEGORY.get(memory_type or ""),
                sub_category,
            ):
                importance = _NON_CORE_IMPORTANCE_CAP

            # Per spec《产品手册·背景信息》§2.3 — level is derived from importance
            # score (0-100), not whatever level the LLM may have guessed:
            #   ≥ 0.85 → L1   |   0.50-0.84 → L2   |   0.10-0.49 → L3   |   < 0.10 → drop
            if importance < 0.10:
                logger.debug(f"Memory dropped (importance={importance:.2f} < 0.10), content_len={len(content)}")
                await skip_fact()
                continue
            else:
                level = level_for_importance(importance)

            # Rule engine wins when it's unambiguous; LLM occur_time is fallback.
            # 必须 ensure_aware: LLM 输出 ISO 经常没 tz, fromisoformat 解出来是
            # naive, 跟下面 ref_now (aware) 比较时崩 "can't compare offset-naive
            # and offset-aware datetimes". 在边界统一规范化, 避免每个比较点打补丁.
            if _durable_batch is not None:
                from app.services.memory.recording.receipts import saved_clock
                clock = saved_clock(mem)
            else:
                clock = resolve_fact_clock({**mem, "sub_category": sub_category}, origins) if strict_clock else None
            fact_statement_time = clock.statement_time if clock else statement_time
            fact_origins = clock.bind(origins) if clock else origins
            occur_time: datetime | None = clock.occur_time if clock else rule_based_occur_time
            if occur_time is None and not strict_clock:
                raw_time = mem.get("occur_time")
                if raw_time and isinstance(raw_time, str):
                    try:
                        occur_time = ensure_aware(datetime.fromisoformat(raw_time))
                    except ValueError:
                        pass

            # spec Part 5 §4.2: 提醒重复规则 (once|yearly|monthly|weekly|daily).
            # 仅 sub_category="提醒" 有效, 其他子类强制 None (store_memory 也兜底).
            recurrence: str | None = None
            if sub_category == "提醒":
                raw_rec = mem.get("recurrence")
                recurrence = raw_rec if raw_rec in RECURRENCE_PERIODIC else "once"

            # spec Part 5 §4.2: 一次性提醒 (recurrence=once) 必须含未来 event_time.
            # 周期提醒 (yearly/monthly/weekly/daily) occur_time 是首次发生时间,
            # 后续按 recurrence 自动重复, 不要求未来 (e.g. yearly 的 1995-03-20 合法).
            # 用 _now_corrected (tz-aware + NTP), 否则 datetime.now() 是 naive,
            # 跟 parser 的 tz-aware occur_time 比较会 TypeError.
            reminder_demoted_reason: str | None = None
            if sub_category == "提醒" and recurrence == "once":
                ref_now = (ensure_aware(datetime.fromisoformat(_durable_batch["prepared_at"]) if isinstance(_durable_batch["prepared_at"], str) else _durable_batch["prepared_at"]) if _durable_batch else _now_corrected() if strict_clock else statement_time or _now_corrected())
                if occur_time is None or occur_time <= ref_now:
                    reminder_demoted_reason = (
                        "missing_occur_time" if occur_time is None
                        else f"past_occur_time={occur_time.isoformat()}"
                    )
                    logger.warning(
                        f"[MEM-{side}] 提醒记忆 occur_time 缺失或非未来 "
                        f"({occur_time}); 改归生活/其他: {content[:40]}"
                    )
                    sub_category = "其他"
                    # recurrence 不重置: store_memory 的 sub_category!="提醒" 闸门会丢弃

            write_phase = "write"
            memory_id = await store_memory(
                user_id=user_id,
                content=content,
                level=level,
                importance=importance,
                memory_type=memory_type,
                main_category=main_category,
                sub_category=sub_category,
                occur_time=occur_time,
                statement_time=fact_statement_time,
                **({"infer_time": False} if strict_clock else {}),
                workspace_id=workspace_id,
                source=side,
                recurrence=recurrence,
                entities=[str(e) for e in mem.get("entities", []) if e],
                topics=[str(t) for t in mem.get("topics", []) if t],
                # Provenance is decided by the pipeline side, not the LLM: user
                # utterances → user_stated, the AI's own replies → ai_authored.
                provenance=(
                    provenance_mod.USER_STATED if side == "user"
                    else provenance_mod.AI_AUTHORED
                ),
                evidence_sources=fact_origins,
                extractor_version="memory-extraction-time-v2" if strict_clock else "memory-extraction-v1",
                **({"write_receipt": write_token} if write_token is not None else {}),
            )

            write_phase = "followup"
            if memory_id:
                stored_ids.append(memory_id)
                if write_token is not None:
                    from app.services.memory.recording.receipt_followups import finish_followups
                    await finish_followups(write_token, mem=mem, entity_types=entity_type_by_name,
                        batch_preferences=batch_preferences, user_emphasized=user_emphasized,
                        reminder_demoted_reason=reminder_demoted_reason)
                    continue
                try:
                    await log_memory_evidence(
                        user_id=user_id,
                        memory_id=memory_id,
                        # All batch inputs are guarded, but only attributed inputs
                        # may increase this fact's evidence count.
                        message_ids=([origins[i - 1].ref for i in clock.indices]
                                     if clock is not None else evidence_message_ids or []),
                        workspace_id=workspace_id,
                        source=side,
                        evidence_sources=fact_origins,
                        **({"sources_already_bound": True} if strict_clock else {}),
                    )
                except Exception as e:
                    logger.debug(f"[MEM-{side}] evidence link failed for {memory_id}: {e}")

                # 提醒入库 → 同步建 timetrigger (统一提醒系统).
                # 限 side=="user": 用户主动设置的事项才该建实际的提醒计划.
                # AI-side 反思 (e.g. "我差点又忘记提醒用户喝水") extraction LLM 偶尔
                # 误归 sub_category=="提醒" + 给一个 occur_time, 不能据此真的发提醒
                # — AI 的内省不该变成产品行为. 严格限制 side="user" 避免这类误触发.
                # once 已经在前面校验过必须是未来; 周期性 (yearly/monthly/weekly/daily)
                # 即使 occur_time 是历史(首次发生时间)也合法, trigger handler 会按
                # recurrence 续期到下次.
                if (
                    side == "user"
                    and sub_category == "提醒"
                    and occur_time is not None
                    and recurrence
                ):
                    await _create_reminder_timetrigger(
                        user_id=user_id,
                        memory_id=memory_id,
                        summary=content,
                        occur_time=occur_time,
                        recurrence=recurrence,
                        side=side,
                        **({"require_stored_clock": True} if strict_clock else {}),
                    )

                # Log user emphasis so L2→L1 promotion can verify the condition
                if user_emphasized:
                    try:
                        await log_memory_changelog(
                            user_id, memory_id, "user_emphasized",
                            new_value="用户表达了该信息的重要性",
                            workspace_id=workspace_id,
                        )
                    except Exception:
                        pass

                # spec Part 5 §4.2: 提醒降级审计 trail, 让 admin 能 grep 看到
                if reminder_demoted_reason:
                    try:
                        await log_memory_changelog(
                            user_id, memory_id, "reminder_past_time_demoted",
                            new_value=reminder_demoted_reason,
                            workspace_id=workspace_id,
                        )
                    except Exception:
                        pass

                # Step 3: Link entities / topics / preferences to THIS memory.
                # Must use the memory's own entities/topics (not the batch-level
                # aggregate) — otherwise a batch that extracts N memories links
                # every entity/topic/preference to all N rows, polluting the entity
                # graph and entity-recall (e.g. a "cat" memory tagged with "work").
                # Best-effort: failure here is advisory (retrieval still works from
                # the memory row + pgvector) so we log-and-continue.
                try:
                    mem_entities = [
                        {"name": name, "type": entity_type_by_name.get(name, "other")}
                        for name in mem.get("entities", [])
                        if name
                    ]
                    await record_entities_for_memory(
                        memory_id=memory_id,
                        memory_source=side,
                        user_id=user_id,
                        workspace_id=workspace_id,
                        entities=mem_entities,
                    )
                    await record_topics_for_memory(
                        memory_id=memory_id,
                        memory_source=side,
                        user_id=user_id,
                        workspace_id=workspace_id,
                        topics=[str(t) for t in mem.get("topics", []) if t],
                    )
                    # Preferences have no per-memory field in the schema; attribute
                    # each batch preference only to the memory whose text actually
                    # mentions its value (no cross-memory pollution).
                    mem_prefs = [
                        pref for pref in batch_preferences
                        if str(pref.get("value") or "").strip()
                        and str(pref.get("value")).strip() in content
                    ]
                    if mem_prefs:
                        await record_preferences_for_memory(
                            memory_id=memory_id,
                            memory_source=side,
                            user_id=user_id,
                            workspace_id=workspace_id,
                            preferences=mem_prefs,
                        )
                except Exception as e:
                    logger.warning(f"Entity linking failed for memory {memory_id}: {e}")

    except Exception as exc:
        from app.services.memory.manual_write import MemoryWriteError
        kind = ("memory_write_conflict" if isinstance(exc, MemoryWriteError)
                else "memory_write_failed" if write_phase == "write"
                else "memory_followup_failed" if write_phase == "followup"
                else "processing_failed")
        raise MemoryExtractionError("Memory processing did not complete", kind=kind,
                                    confirmed_write_count=len(stored_ids)) from exc

    logger.info(
        f"Pipeline complete: {len(stored_ids)}/{len(memories)} memories stored",
        extra={
            "event": EVT_MEMORY_STORED,
            "n_extracted": len(memories),
            "n_stored": len(stored_ids),
            "side": side,
        },
    )
    return stored_ids
