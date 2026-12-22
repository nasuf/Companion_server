"""Spec §4 step 5 + §5.5：主回复生成。

三条路径（按优先级）：
1. 若有 contradiction inquiry → 直接用 inquiry 当回复（跳过 LLM）
2. 纯日常交流 + 无额外上下文 → 走记忆分级 prompt（weak/medium/strong/L3）
3. 兜底 → 主 LLM 流式 + §5.5 句数拆分

不 yield 事件；纯返回 `(replies, raw_response)` 供调用方发布。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Awaitable, Callable

from app.observability.events import EVT_REPLY_LLM, EVT_REPLY_SPLIT, EVT_REPLY_TIER
from app.services.chat.intent_dispatcher import IntentResult, IntentType
from app.services.chat.live_dialogue import cancellation_for_chat
from app.services.chat.prompt_builder import fold_trailing_system
from app.services.llm.models import convert_messages, get_chat_model, get_fallback_for
from app.services.llm.resilience import (
    LLMFailedError,
    collect_stream,
    get_profile,
    provider_name,
)
from app.services.chat.reply_formatting import enforce_count_variation
from app.services.chat.session_recap import RECAP_GAP_SECONDS
from app.services.memory.retrieval.context_selector import split_by_source
from app.services.prompts.system_prompts import MAX_PER_REPLY

logger = logging.getLogger(__name__)


# 两级 LLM (primary + Ollama) 全挂时的静态兜底回复. 措辞刻意保持"走神"风格,
# 让用户意识到异常又不吓到. 搭配 reply metadata {reply_failed: true},
# 前端未来可选提供"重新回答"按钮.
_MAIN_REPLY_ULTIMATE_FALLBACK = "诶,我这会儿有点走神……你刚说的是什么?"

# W1b: 主 LLM 情绪标记 [EMO:标签/强度]. 标签集必须与 EMOJI_MAP / sticker
# _KNOWN_EMOTIONS 的 12 类对齐 (spec §5 step 1), 否则 emoji/sticker 选择失配.
# 解析 (严格) 与剥除 (宽松) 分开: LLM 输出畸形标签时解析失败回退小模型,
# 但畸形标记本身也必须从正文剥除 — 防泄漏优先于防误伤.
_EMOTION_MARKER_RE = re.compile(
    r"[\[【]\s*EMO\s*[:：]\s*([一-鿿]{1,3})\s*[/／]\s*(\d{1,3})\s*[\]】]",
)
_EMOTION_MARKER_STRIP_RE = re.compile(r"[\[【]\s*EMO\s*[:：][^\]】]{0,24}[\]】]")
_VALID_REPLY_EMOTIONS = frozenset({
    "高兴", "悲伤", "愤怒", "惊讶", "恐惧", "厌恶",
    "中性", "焦虑", "失望", "欣慰", "感激", "戏谑",
})


def extract_emotion_marker(raw: str) -> tuple[str, dict | None]:
    """从主 LLM 输出中解析并剥除 [EMO:标签/强度] 情绪标记。

    返回 (剥除标记后的正文, {"emotion","intensity"} 或 None)。
    - 无论解析成功与否，所有 EMO 标记都从正文剥除（防泄漏给用户）。
    - 多个标记取最后一个（LLM 偶尔会在拆分段各写一个）。
    - 标签不在 12 类集合内 → 视为解析失败返回 None（调用方回退小模型）。
    """
    matches = list(_EMOTION_MARKER_RE.finditer(raw or ""))
    cleaned = _EMOTION_MARKER_STRIP_RE.sub("", raw or "").strip()
    if not matches:
        return cleaned, None
    label, intensity_str = matches[-1].group(1), matches[-1].group(2)
    if label not in _VALID_REPLY_EMOTIONS:
        return cleaned, None
    return cleaned, {
        "emotion": label,
        "intensity": max(0, min(100, int(intensity_str))),
    }


def can_use_tier_reply(
    *,
    intent: IntentType,
    memory_relevance: str,
    relational_context: str | None,
    schedule_context: str | None,
    delay_context: dict | None,
    reengagement_gap_seconds: float | None = None,
) -> bool:
    """spec §4：纯聊天 + 无关系/延迟特殊处理时可走轻量分级 prompt.

    schedule_context 是作息查询分支的参考信息；§4 主回复 prompt 已不再注入它，
    因此不能用它阻塞 tier reply。真正的作息类消息由 intent 条件拦截。

    重逢豁免 (时间感知收口): gap ≥3h 的重逢轮必须走主 prompt — tier 轻量
    prompt 没有「重逢感知/上次聊到」段, 会让 AI 把隔了半天的对话当无缝续聊
    (正是时间感知改造要消灭的体感). 30min-3h 小间隔档只有可选寒暄语义,
    tier 丢失可接受; 阈值与话题栈重置/重逢摘要同线 (RECAP_GAP_SECONDS).
    """
    if reengagement_gap_seconds is not None and reengagement_gap_seconds >= RECAP_GAP_SECONDS:
        return False
    return (
        intent in (IntentType.NONE, IntentType.L3_RECALL)
        and not relational_context
        and not delay_context
        and memory_relevance in ("weak", "medium", "strong")
    )


def _build_tier_call(
    memory_relevance: str,
    l3_memories: list[str],
    *,
    user_memory: str,
    ai_memory: str,
    tier_fns: dict[str, Callable[..., Awaitable[str | None]]],
) -> tuple[Callable[..., Awaitable[str | None]], dict[str, Any]]:
    """选择 tier 函数 + 它需要的额外参数. 见 ClassifiedMemory.source 分流原因."""
    if l3_memories:
        return tier_fns["l3"], {"l3_memory": "\n".join(f"- {t}" for t in l3_memories)}
    if memory_relevance == "strong":
        return tier_fns["strong"], {"user_memory": user_memory, "ai_memory": ai_memory}
    if memory_relevance == "medium":
        return tier_fns["medium"], {"user_memory": user_memory, "ai_memory": ai_memory}
    return tier_fns["weak"], {}


async def _try_web_search_reply(
    chat_messages: list[dict], user_location: dict[str, str] | None = None,
) -> str | None:
    """联网搜索增强主回复 — 仅在 data_fetch 判定需要实时信息时调用.

    判定 (关键词粗筛 + 小模型) 在 llm/web_search_gate, 开关/路由校验也在那里,
    所以到这里只剩发请求. 任何失败返回 None, 调用方继续原流式路径 —
    该功能永远不能把主回复打挂 (fail-open).
    """
    from app.services.llm.ark_web_search import generate_with_web_search
    from app.services.runtime_config import resolve_for_current

    try:
        resolved = resolve_for_current()
    except Exception:  # noqa: BLE001 — 配置读取失败不阻塞主回复
        return None
    # 只在知道对方城市时才带, 保持旧签名的调用方 (测试替身) 不受影响
    extra = {"user_location": user_location} if user_location else {}
    return await generate_with_web_search(
        fold_trailing_system(chat_messages), model=resolved.remote_chat_model, **extra,
    )


async def _run_main_llm(
    chat_messages: list[dict], *, needs_web_search: bool = False,
    web_search_location: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """主 LLM 流式调用，收集完整响应。

    三级降级策略 (resilience.astream_with_resilience):
    1. primary (Dashscope / Claude / 或配置指定的其他) 流式, 首 chunk 在
       first_chunk_timeout_s 内到达 → commit 到 primary
    2. 首 chunk 未到 → 无副作用切配置的云端备选模型 流
    3. 备选模型也挂 → 抛 LLMFailedError, 我们落到静态兜底文本

    返回 (text, is_fallback). is_fallback=True 表示走了静态兜底 (两级 LLM 全挂),
    调用方可据此给 reply metadata 打 `{reply_failed: true}` 让前端显示重试按钮等.

    needs_web_search=True (data_fetch 判定本轮需要实时信息) 时先走 Responses API
    强制联网 (下游 EMO 标记解析 / 拆分 / 计数变化逻辑完全复用); 失败自动落回
    流式路径. False 时完全不带工具声明, 不产生额外 token.
    """
    from app.services.llm.models import _resolve_usage_model_key

    if needs_web_search:
        web_search_text = await _try_web_search_reply(chat_messages, web_search_location)
        if web_search_text:
            return web_search_text, False

    primary = get_chat_model()
    primary_prov = provider_name(primary)
    if primary_prov == "claude":
        # Anthropic rejects a system message after the conversation has started.
        chat_messages = fold_trailing_system(chat_messages)
    lc_messages = convert_messages(chat_messages)

    # 离线模式不访问云端；同一供应商同一模型不重复作为备选。
    fallback = get_fallback_for(primary)

    def _primary_stream():
        return primary.astream(lc_messages)

    def _fallback_stream():
        return fallback.astream(lc_messages)

    try:
        text = await collect_stream(
            _primary_stream,
            primary_provider=primary_prov,
            profile=get_profile("chat_stream"),
            op="reply_stream",
            fallback_factory=(_fallback_stream if fallback is not None else None),
            primary_model_name=_resolve_usage_model_key(primary),
            fallback_model_name=_resolve_usage_model_key(fallback) if fallback else "",
            fallback_provider=provider_name(fallback) if fallback is not None else "",
        )
        return text, False
    except LLMFailedError as e:
        logger.warning(f"[LLM-FALLBACK] reply_stream total failure (primary + backup both failed): {e}")
        return _MAIN_REPLY_ULTIMATE_FALLBACK, True


async def _split_replies(
    raw_response: str,
    max_reply_count: int,
    max_per_reply: int,
    max_total: int,
    truncate_fn: Callable[[str, int], str],
    pipe_fallback_fn: Callable[[str, int, int, int], list[str]],
) -> tuple[list[str], str]:
    """主 LLM 输出按 || / \\n\\n 切分.

    历史 (split_llm 路径) 已删: 主回复 LLM 在 chat.response_instruction 已被指令
    "分N条||分隔", 直接信主 LLM 输出. 不再额外调小模型拆分 (省 1 次 LLM call +
    消除截断/扩写 2 个 bug 源).
    - 主 LLM 给"句1||句2" → 拆 2 条
    - 主 LLM 给单句 → 单条 (LLM 不听话或内容确实简短)

    truncate_fn 仍保留以约束单条最长字数 (max_per_reply).
    """
    parts = pipe_fallback_fn(raw_response, max_reply_count, max_per_reply, max_total)
    parts = [truncate_fn(p, max_per_reply) for p in parts]
    source = "single" if len(parts) <= 1 else "main_split"
    return parts, source


async def generate_reply(
    *,
    contradiction_inquiry: str | None,
    detected_intent: IntentResult,
    memory_relevance: str,
    relational_context: str | None,
    schedule_context: str | None,
    delay_context: dict | None,
    l3_memories: list[str],
    classified_memories: list,
    messages_dicts: list[dict],
    portrait: Any,
    prompt_user_emotion: dict | None,
    user_message: str,
    agent: Any,
    reply_count: int,
    max_reply_count: int,
    max_total: int,
    last_reply_count: int | None = None,
    allow_count_variation: bool = True,
    tier_fns: dict[str, Callable[..., Awaitable[str | None]]],
    truncate_fn: Callable[[str, int], str],
    pipe_fallback_fn: Callable[[str, int, int, int], list[str]],
    chat_messages: list[dict] | None = None,
    chat_messages_factory: Callable[[], Awaitable[list[dict]]] | None = None,
    tier_expression_factory: Callable[[], Awaitable[str]] | None = None,
    reply_emotion_fn: Callable[[str], Awaitable[dict]] | None = None,
    reengagement_gap_seconds: float | None = None,
    force_main_prompt: bool = False,
    temporal_instructions: str = "",
    temporal_evidence: str = "",
    temporal_validity_records: dict | None = None,
    timeline: str | None = None,
    user_id: str | None = None,
    workspace_id: str | None = None,
    activity_history: list[str] | None = None,
    needs_web_search: bool = False,
    web_search_location: dict[str, str] | None = None,
    diagnostics: dict[str, Any] | None = None,
    exclude_message_ids: set[str] | None = None,
) -> tuple[list[str], str, bool, dict | None]:
    """返回 (replies, raw_response, is_fallback, reply_emotion).

    is_fallback=True 表示主 LLM 和 Ollama 都挂, 走了静态兜底文本;
    调用方可据此在 reply metadata 加 `{reply_failed: true}` 供前端显示重试按钮.
    tier 分级回复和 contradiction inquiry 路径始终 is_fallback=False.

    reply_emotion_fn (可选): 主 LLM 流式完成后, 立刻并行启动情绪识别小模型,
    跟 _split_replies 同时跑 (两者都只依赖 raw_response, 互不依赖). 命中时
    返回 dict; 未传 / tier 路径短路 / contradiction_inquiry 路径返 None,
    调用方需 fallback 自行调 _ai_reply_emotion.

    chat_messages_factory 用于懒构建主 prompt；只有兜底到主 LLM 时才会被 await。
    """

    async def _get_chat_messages() -> list[dict]:
        if chat_messages is not None:
            return chat_messages
        if chat_messages_factory is None:
            raise ValueError("generate_reply requires chat_messages or chat_messages_factory")
        return await chat_messages_factory()

    if contradiction_inquiry:
        if diagnostics is not None:
            diagnostics["reply_path"] = "contradiction"
        return [contradiction_inquiry], contradiction_inquiry, False, None

    tier_reply_text: str | None = None
    # 需要实时信息时必须走主 prompt: tier 是轻量记忆 prompt, 走普通 LLM,
    # 拿不到联网结果, 只会答"我帮你查下"然后没有下文.
    tier_eligible = (
        not force_main_prompt
        and not needs_web_search
        # Date evidence requires the full evidence-aware prompt. A weak tier
        # explicitly describes empty recall and can contradict this excerpt.
        # This selects one model path; it does not call both models.
        and not timeline
        and can_use_tier_reply(
            intent=detected_intent.intent,
            memory_relevance=memory_relevance,
            relational_context=relational_context,
            schedule_context=schedule_context,
            delay_context=delay_context,
            reengagement_gap_seconds=reengagement_gap_seconds,
        )
    )
    if diagnostics is not None and force_main_prompt:
        diagnostics["tier_blocked_by_special_context"] = True
    if diagnostics is not None and timeline:
        diagnostics["tier_blocked_by_date_evidence"] = True
    if diagnostics is not None and (
        reengagement_gap_seconds is not None
        and reengagement_gap_seconds >= RECAP_GAP_SECONDS
    ):
        diagnostics["tier_blocked_by_reengagement"] = True
    if diagnostics is not None:
        diagnostics["tier_eligible"] = tier_eligible
        diagnostics["memory_relevance"] = memory_relevance
        diagnostics["needs_web_search"] = needs_web_search
    temporal_recall_selected = False
    # Historical validity must not depend on the incidental tier/main choice.
    # The main model can otherwise ignore an outside interval or turn a plan
    # into an accomplished fact. Reuse the existing bounded, checked answer
    # route; crisis/contradiction paths never supply these assertion records.
    operation = (
        (diagnostics or {}).get("temporal_context", {}).get("query", {}).get("operation", {})
    )
    # 按"问的是过去的状态"推断出的历史问答, 查不到依据时回到原来的回复路径;
    # 用户明说了"当时/截至"的才坚持用兜底句, 不让未经核对的答案出去。
    inferred_scope = operation.get("inferred") is True
    historical_recall = bool(
        temporal_validity_records is not None
        and diagnostics is not None
        and diagnostics.get("temporal_context", {})
        .get("query", {})
        .get("operation", {})
        .get("type")
        == "as_of"
        and detected_intent.intent == IntentType.NONE
        and not needs_web_search
    )
    if tier_eligible or historical_recall:
        if historical_recall and diagnostics is not None:
            diagnostics["historical_recall_required"] = True
        # Reuse the same managed identity/personality section as the main reply.
        # A name alone makes known age/job/city inaccessible on the tier path.
        # The optional expression sections share the main reply’s live reads.
        from app.services.chat.prompt_builder import _build_personality_section

        from app.services.chat.dialogue_context import render_dialogue

        dialogue = render_dialogue(
            messages_dicts, exclude_ids=exclude_message_ids, purpose="tier"
        )
        context_text = dialogue.text
        if cue := cancellation_for_chat(user_message, messages_dicts):
            context_text += "\n【本轮衔接】" + cue
        if diagnostics is not None:
            diagnostics["dialogue_context"] = dialogue.metrics
        portrait_text = str(portrait) if portrait else "(未知)"
        user_lines, ai_lines = split_by_source(classified_memories)
        user_memory_text = (
            "\n".join(f"- {t}" for t in user_lines) if user_lines else "(无)"
        )
        ai_memory_text = "\n".join(f"- {t}" for t in ai_lines) if ai_lines else "(无)"
        base_params = {
            "message": user_message,
            "context": context_text,
            "temporal_instructions": temporal_instructions,
            "temporal_evidence": temporal_evidence,
            "user_emotion": prompt_user_emotion,
            "user_portrait": portrait_text,
            # Phase: 让 tier reply 也享受 random 1-3 条 (跟主回复一致, 微信多条体感).
            # tier prompt 已加 {n}/{max_per}/{total} 占位符 + || 分隔指令.
            "n": reply_count,
            "max_per": MAX_PER_REPLY,
            "max_total": max_total,
        }
        tier_fn, extra = _build_tier_call(
            memory_relevance, l3_memories,
            user_memory=user_memory_text, ai_memory=ai_memory_text,
            tier_fns=tier_fns,
        )
        if diagnostics is not None:
            diagnostics["tier_kind"] = (
                "l3" if l3_memories else memory_relevance
            )
        try:
            # Tier prompts skip the main activity section. Inject the same live
            # cancellation facts through their existing context placeholder.
            if user_id and workspace_id:
                from app.services.offline.repository import get_cancelled_activity_plans

                cancelled = await get_cancelled_activity_plans(user_id, workspace_id)
                if cancelled:
                    base_params[
                        "context"
                    ] += "\n出行计划取消记录（当前业务状态）：" + json.dumps(
                        cancelled, ensure_ascii=False
                    )
            # 时间回忆分支也可能接住"上次推荐我去哪了": 推荐记录同样经 context 给它
            if activity_history:
                base_params["context"] += "\n你推荐过的线下活动（推荐记录）：\n" + "\n".join(
                    f"- {line}" for line in activity_history
                )
            personality_section = await _build_personality_section(agent)
            base_params["personality_brief"] = (
                personality_section.body
                if personality_section
                else (getattr(agent, "name", "") or "")
            )
            if personality_section and tier_expression_factory and (expression := await tier_expression_factory()):
                base_params["personality_brief"] += "\n" + expression
            if (not l3_memories or historical_recall) and diagnostics is not None:
                from app.services.time_domain.recall import answer_temporal_recall

                tier_reply_text = await answer_temporal_recall(
                    user_message,
                    classified_memories,
                    diagnostics,
                    max_chars=max_total,
                    recent_context=base_params["context"],
                    personality=base_params["personality_brief"],
                    recent_user_context=dialogue.user_text,
                    validity_records=temporal_validity_records,
                )
                temporal_recall_selected = tier_reply_text is not None
            if historical_recall and not temporal_recall_selected and not inferred_scope:
                from app.services.time_domain.recall import _FALLBACK

                # Disabled/oversized evidence cannot fall through to an
                # unchecked main answer about the same historical facts.
                tier_reply_text = _FALLBACK
                temporal_recall_selected = True
            if historical_recall and not temporal_recall_selected and diagnostics is not None:
                diagnostics["historical_recall_fallthrough"] = "inferred_scope_without_answer"
            if not temporal_recall_selected and tier_eligible:
                tier_reply_text = await tier_fn(**base_params, **extra)
        except Exception as e:
            logger.warning(
                f"Memory tier reply failed, falling back to main prompt: {e}"
            )
            tier_reply_text = None
            if diagnostics is not None:
                diagnostics["tier_error"] = type(e).__name__
            if historical_recall and not inferred_scope:
                from app.services.time_domain.recall import _FALLBACK

                tier_reply_text = _FALLBACK
                temporal_recall_selected = True

    if tier_reply_text:
        if diagnostics is not None:
            diagnostics["reply_path"] = (
                "temporal_recall" if temporal_recall_selected else "tier"
            )
        # Phase: tier reply 输出可能含 || 多条 (n≥2 时), 走 split_and_validate_replies
        # 拆分. n=1 单条时也走 (含 || 时仍能正确切, 不含时返单条).
        tier_replies = pipe_fallback_fn(
            tier_reply_text,
            max_reply_count,
            MAX_PER_REPLY,
            max_total,
        )
        logger.info(
            f"[REPLY-TIER] memory_relevance={memory_relevance} "
            f"raw_len={len(tier_reply_text)} n_target={reply_count} actual={len(tier_replies)}",
            extra={
                "event": EVT_REPLY_TIER,
                "memory_relevance": memory_relevance,
                "reply_text_len": len(tier_reply_text),
                "has_l3": bool(l3_memories),
                "n_target": reply_count,
                "n_actual": len(tier_replies),
            },
        )
        if allow_count_variation:
            tier_replies, _ = enforce_count_variation(
                tier_replies, last_reply_count,
                max_count=max_reply_count, max_per=MAX_PER_REPLY,
            )
        temporal_fallback = False
        if temporal_recall_selected:
            from app.services.time_domain.recall import _FALLBACK

            temporal_fallback = tier_reply_text == _FALLBACK
        return tier_replies, tier_reply_text, temporal_fallback, None

    if diagnostics is not None:
        diagnostics["reply_path"] = "main_llm"
        if tier_eligible:
            diagnostics["tier_empty_or_failed"] = True
    raw_response, is_fallback = await _run_main_llm(
        await _get_chat_messages(), needs_web_search=needs_web_search,
        **({"web_search_location": web_search_location} if web_search_location else {}),
    )
    logger.info(
        f"[REPLY-LLM] main reply len={len(raw_response)} fallback={is_fallback}",
        extra={
            "event": EVT_REPLY_LLM,
            "raw_response_len": len(raw_response),
            "is_fallback": is_fallback,
        },
    )

    # W1b: 主 LLM 已被指令在末尾输出 [EMO:标签/强度] 情绪标记 — 解析成功即省掉
    # 串行的 ai_reply_emotion 小模型调用 (关键路径 -300~600ms + 每条消息 -1 次
    # LLM). 解析失败 (LLM 漏输出/格式不对/admin 覆盖模板没有该指令) → 回退原
    # 小模型路径, 行为不变. 任何情况下标记都会从正文剥除, 不会泄漏给用户.
    raw_response, marker_emotion = extract_emotion_marker(raw_response)
    if diagnostics is not None:
        diagnostics["reply_emotion_source"] = (
            "main_marker" if marker_emotion else "fallback_llm"
        )

    # split + emotion 都只依赖 raw_response, 互不依赖 → 并行执行.
    # is_fallback=True (主+本地全挂) 时 raw_response 是静态兜底文案, 仍可情绪识别.
    split_coro = _split_replies(
        raw_response, max_reply_count, MAX_PER_REPLY,
        max_total, truncate_fn, pipe_fallback_fn,
    )
    if marker_emotion is not None:
        replies, split_source = await split_coro
        reply_emotion = marker_emotion
    elif reply_emotion_fn is not None:
        emotion_coro = reply_emotion_fn(raw_response)
        (replies, split_source), reply_emotion = await asyncio.gather(
            split_coro, emotion_coro, return_exceptions=False,
        )
    else:
        replies, split_source = await split_coro
        reply_emotion = None

    logger.info(
        f"[REPLY-SPLIT] n_target={reply_count} actual={len(replies)} "
        f"source={split_source} is_fallback={is_fallback}",
        extra={
            "event": EVT_REPLY_SPLIT,
            "n_target": reply_count,
            "n_actual": len(replies),
            "split_source": split_source,
            "is_fallback": is_fallback,
        },
    )
    # 图灵测试硬兜底: 主 LLM 常不遵从"≠上一轮"指令, 切分后强制打破精确重复.
    # is_fallback (静态兜底文案) 也放行——它是单条固定文本, enforce 对单条无从调整,
    # 自然 no-op, 不会破坏兜底语义.
    if allow_count_variation:
        replies, _ = enforce_count_variation(
            replies, last_reply_count,
            max_count=max_reply_count, max_per=MAX_PER_REPLY,
        )
    return replies, raw_response, is_fallback, reply_emotion
