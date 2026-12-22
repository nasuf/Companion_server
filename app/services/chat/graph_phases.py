"""Adapters for the production chat phases (baseline 51a1501).

Domain decisions and prompt calls stay in the existing services. This module
only adapts their results and events to the invocation-owned graph context.
It deliberately has no checkpoint or replay implementation.
"""

from __future__ import annotations

import asyncio

from app.services.chat.memory_usage import submit_memory_usage
from app.services.chat.live_dialogue import (
    author_words, cancellation_for_chat, current_evidence, current_memories, voice_row,
)
from app.services.memory.retrieval.live_check import keep_live_memories
from app.services.chat import reply_repetition, token_budget
from app.services.chat.reply_repetition import review as repetition_review
from app.services.chat.reply_repetition import semantic as semantic_repetition
from app.services.time_domain.query import resolve_temporal_query
from app.services.time_domain.context import prepare_reply_time, dated_dialogue, build_turn_clock, scope_event_memories, render_event_scope, dated_active_dialogue
from app.services.time_domain.followup import guard_optional_questions


async def load_turn(ctx):
    services = ctx.services
    from app.services.chat import context_policy
    from app.services.memory.recording.chat_sources import interrupted_voice_reply

    from app.services.realtime_voice.lock import wait_for_transcripts

    drain = await wait_for_transcripts(ctx.conversation_id)
    ctx.history_fetch_limit = context_policy.history_fetch_limit(
        context_policy.current().main_history_tokens
    )
    ctx.recent_messages = await services.db.message.find_many(
        where={"conversationId": ctx.conversation_id},
        order={"createdAt": "desc"},
        take=ctx.history_fetch_limit,
    )
    ctx.recent_messages = [
        m for m in reversed(ctx.recent_messages)
        if not interrupted_voice_reply(m.role, m.metadata)
    ]
    ctx.messages_dicts = [
        {
            "id": getattr(m, "id", None),
            "role": m.role,
            "metadata": m.metadata if isinstance(m.metadata, dict) else None,
            **({"evidence_text": author_words(m)} if isinstance(m.metadata, dict)
               and (m.metadata.get("attachments") or m.metadata.get("link_card")) else {}),
            "content": services.render_message_content_for_prompt(
                m.content, m.metadata if isinstance(m.metadata, dict) else None
            ),
            "createdAt": m.createdAt.isoformat()
            if getattr(m, "createdAt", None)
            else None,
        }
        for m in ctx.recent_messages
        if not services.is_offering_received_notice(
            m.metadata if isinstance(m.metadata, dict) else None
        )
    ]
    ctx.messages_dicts = services._ensure_current_user_message(
        ctx.messages_dicts,
        user_message=ctx.user_message,
        user_message_id=ctx.user_message_id,
        reply_context=ctx.reply_context,
    )
    ctx.response_diagnostics["channel_handoff"] = {
        "transcript_drain": drain,
        "history_voice_rows": sum(voice_row(message) for message in ctx.messages_dicts),
    }
    ctx.current_turn_ids = services._current_turn_message_ids(
        ctx.reply_context, ctx.user_message_id
    )
    if ctx.current_turn_ids:
        ctx.reply_context = dict(ctx.reply_context or {})
        ctx.reply_context["turn_message_ids"] = sorted(ctx.current_turn_ids)
    ctx.aggregated_turn_text = ctx.user_message
    ctx.current_achievement_turn_id = services._achievement_turn_id(
        ctx.current_turn_ids
    )
    ctx.covered_until_user_ts = services._max_user_created_at(ctx.messages_dicts)
    ctx.turn_clock = build_turn_clock(ctx.messages_dicts, exclude_ids=ctx.current_turn_ids, received_at=(ctx.reply_context or {}).get("received_at"))
    from app.services.time_domain.topic_store import record_turn_preferences
    topic_write = await record_turn_preferences(
        user_id=ctx.user_id, conversation_id=ctx.conversation_id,
        message_ids=ctx.current_turn_ids, current_message=ctx.user_message,
        statement_at=ctx.turn_clock.statement_at,
    )
    if topic_write["status"] != "not_requested":
        ctx.response_diagnostics["topic_preference_write"] = topic_write
    from app.services.chat.context_policy import observation
    if observation() is not None:
        observation()["message_received_at"] = ctx.turn_clock.now.isoformat()
    ctx.reengagement_gap_seconds = services.compute_reengagement_gap_seconds(
        ctx.messages_dicts, exclude_ids=ctx.current_turn_ids, now=ctx.turn_clock.now
    )
    ctx.session_recap_task: services.asyncio.Task | None = None
    ctx.previous_assistant = None
    if not ctx.sub_intent_mode:
        ctx.previous_assistant = services._previous_assistant_message(
            ctx.recent_messages, ctx.user_message_id
        )
        if ctx.previous_assistant is not None:
            retrieval_turn = ctx.previous_assistant.retrieval_view()
            services._fire_background(
                services._record_memory_retrieval_feedback(
                    assistant_message_id=retrieval_turn.id,
                    assistant_reply=retrieval_turn.content,
                    user_message=ctx.user_message,
                    user_message_id=ctx.user_message_id,
                )
            )
    yield ctx.completed("load_turn")


async def guard(ctx):
    services = ctx.services
    ctx.crisis_decision = await services.run_crisis_guard(
        conversation_id=ctx.conversation_id,
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
        agent_id=ctx.agent_id,
        user_message=ctx.user_message,
        sub_intent_mode=ctx.sub_intent_mode,
        messages_dicts=ctx.messages_dicts,
        user_message_id=ctx.user_message_id,
        exclude_message_ids=ctx.current_turn_ids,
        now=ctx.turn_clock.now,
    )
    ctx.crisis_force_intent = ctx.crisis_decision.crisis_force_intent
    ctx.crisis_followup_active = ctx.crisis_decision.crisis_followup_active
    ctx.crisis_care_turn = ctx.crisis_decision.crisis_care_turn
    ctx.recent_crisis_context = ctx.crisis_decision.recent_crisis_context
    ctx.crisis_followup_check_mode = ctx.crisis_decision.crisis_followup_check_mode
    ctx.cached_patience = (
        ctx.crisis_decision.cached_patience
        if ctx.crisis_decision.cached_patience is not None
        else ctx.parent_patience
        if ctx.parent_patience is not None
        else services.PATIENCE_MAX
    )
    ctx.recent_context_text = services.format_recent_context(
        ctx.messages_dicts,
        exclude_message_id=ctx.user_message_id,
        exclude_message_ids=ctx.current_turn_ids,
    )
    if not ctx.crisis_decision.skip_boundary:
        ctx.boundary_ctx = services.BoundaryPhaseCtx(
            conversation_id=ctx.conversation_id,
            agent_id=ctx.agent_id,
            user_id=ctx.user_id,
            agent=ctx.agent,
            user_message=ctx.user_message,
            sub_intent_mode=ctx.sub_intent_mode,
            parent_patience=ctx.parent_patience,
            tracer=ctx.tracer,
            short_circuit_fn=ctx.boundary_reply,
            fire_background_fn=services._fire_background,
            bg_memory_pipeline_fn=services._bg_memory_pipeline,
            recent_context=ctx.recent_context_text,
            source_message_ids=sorted(ctx.current_turn_ids),
            workspace_id=ctx.workspace_id,
        )
        async for evt in services.run_boundary(ctx.boundary_ctx):
            yield evt
        if ctx.boundary_ctx.stopped:
            return
        ctx.cached_patience = ctx.boundary_ctx.cached_patience
    yield ctx.completed("guard")


async def pending(ctx):
    services = ctx.services
    if ctx.crisis_care_turn and (not ctx.sub_intent_mode):
        await services.discard_pending_states_for_crisis(ctx.conversation_id)
    if not ctx.sub_intent_mode and (not ctx.crisis_care_turn):
        ctx.preflight_ctx = services.PreflightCtx(
            turn_clock=ctx.turn_clock,
            response_diagnostics=ctx.response_diagnostics,
            workspace_id=ctx.workspace_id, message_ids=tuple(sorted(ctx.current_turn_ids)),
            conversation_id=ctx.conversation_id,
            agent_id=ctx.agent_id,
            user_id=ctx.user_id,
            agent=ctx.agent,
            tracer=ctx.tracer,
            short_circuit_fn=services.functools.partial(
                ctx.system_reply,
                turn_user_message_ids=sorted(ctx.current_turn_ids),
                workspace_id=ctx.workspace_id,
            ),
        )
        async for evt in services.resolve_reminder_pause(
            ctx.user_message, ctx.preflight_ctx
        ):
            yield evt
        if ctx.preflight_ctx.stopped:
            return
        async for evt in services.resolve_recent_undo(
            ctx.user_message, ctx.preflight_ctx
        ):
            yield evt
        if ctx.preflight_ctx.stopped:
            return
        async for evt in services.resolve_pending_contradiction(
            ctx.user_message, ctx.preflight_ctx
        ):
            yield evt
        if ctx.preflight_ctx.stopped:
            return
        async for evt in services.resolve_pending_deletion(
            ctx.user_message, ctx.preflight_ctx
        ):
            yield evt
        if ctx.preflight_ctx.stopped:
            return
        async for evt in services.resolve_retrieval_feedback_correction(
            user_message=ctx.user_message,
            previous_assistant=(
                ctx.previous_assistant.retrieval_view()
                if ctx.previous_assistant is not None else None
            ),
            ctx=ctx.preflight_ctx,
            workspace_id=ctx.workspace_id,
        ):
            yield evt
        if ctx.preflight_ctx.stopped:
            return
        filler_emoji = services.build_filler_emoji_reply(
            ctx.user_message,
            previous_assistant=ctx.previous_assistant,
            received_at=ctx.turn_clock.statement_at,
            diagnostics=ctx.response_diagnostics,
        )
        if filler_emoji is not None:
            services.logger.info(
                f"[FILLER-EMOJI] reply={filler_emoji}",
                extra={
                    "event": services.EVT_FILLER_EMOJI,
                    "filler_preview": ctx.user_message[:10],
                    "emoji": filler_emoji,
                },
            )
            ctx.preflight_ctx.last_short_circuit_reply = filler_emoji
            for evt in await ctx.short_reply(
                filler_emoji,
                ctx.conversation_id,
                ctx.agent_id,
                ctx.user_id,
                trace_id=ctx.tracer.safe_trace_id,
                turn_user_message_ids=sorted(ctx.current_turn_ids),
                workspace_id=ctx.workspace_id,
            ):
                yield evt
            ctx.tracer.close()
            return
    yield ctx.completed("pending")


async def prepare_reads(ctx):
    services = ctx.services
    ctx.current_state_fast_path = (
        ctx.forced_intent is None
        and (not ctx.sub_intent_mode)
        and (not ctx.crisis_care_turn)
        and services.detect_current_state_fast_path(ctx.user_message)
    )
    ctx.response_diagnostics: dict[str, services.Any] = {
        **ctx.response_diagnostics,
        "version": 1,
        "reply_path": None,
        "memory_relevance": None,
        "main_prompt_built": False,
        "main_prompt_build_ms": None,
        "memory_retrieval_skipped_reason": None,
        "empty_prompt_sections_removed_count": None,
        "intent_fast_path": "current_state_phrase"
        if ctx.current_state_fast_path
        else None,
        "crisis_guard_status": ctx.crisis_decision.status,
        "crisis_guard_reason": ctx.crisis_decision.reason,
        "crisis_semantic_checked": ctx.crisis_decision.semantic_checked,
        "crisis_semantic_detected": ctx.crisis_decision.semantic_detected,
        "crisis_boundary_attack_present": ctx.crisis_decision.boundary_attack_present
        if ctx.crisis_decision.crisis_care_turn
        else None,
    }
    ctx.temporal_query = resolve_temporal_query(ctx.user_message, anchor=ctx.turn_clock.statement_at,
        anchor_source=ctx.turn_clock.anchor_source, anchor_end=ctx.turn_clock.statement_end_at,
        context_text=_previous_user_text(ctx), bare_months=True)
    ctx.turn_clock, ctx.followup_policy, ctx.temporal_instructions = await prepare_reply_time(
        ctx.messages_dicts, exclude_ids=ctx.current_turn_ids,
        current_message=ctx.user_message, diagnostics=ctx.response_diagnostics,
        now=ctx.turn_clock.now, clock=ctx.turn_clock, temporal_query=ctx.temporal_query,
        user_id=ctx.user_id, workspace_id=ctx.workspace_id, conversation_id=ctx.conversation_id,
    )
    ctx.fetch_task: services.asyncio.Task | None = None
    ctx.crisis_memory_task: services.asyncio.Task | None = None
    ctx.crisis_portrait_task: services.asyncio.Task | None = None
    early_parsed_times: list = []
    if ctx.crisis_force_intent or ctx.crisis_followup_active:
        from app.services.memory.retrieval.safety import (
            retrieve_crisis_followup_memories,
            retrieve_crisis_memories,
        )

        ctx.retrieve_crisis_followup_memories = retrieve_crisis_followup_memories
        ctx.retrieve_crisis_memories = retrieve_crisis_memories
        from app.services.portrait import get_latest_portrait

        ctx.get_latest_portrait = get_latest_portrait
        ctx.continuation_not_spawned = "crisis_care"
        if ctx.crisis_followup_active:
            ctx.crisis_memory_task = ctx.spawn(
                ctx.retrieve_crisis_followup_memories(
                    ctx.user_message,
                    ctx.user_id,
                    recent_context=ctx.recent_crisis_context,
                    workspace_id=ctx.workspace_id,
                )
            )
        else:
            ctx.crisis_memory_task = ctx.spawn(
                ctx.retrieve_crisis_memories(
                    ctx.user_message, ctx.user_id, workspace_id=ctx.workspace_id
                )
            )
        if ctx.agent_id:
            ctx.crisis_portrait_task = ctx.spawn(
                ctx.get_latest_portrait(ctx.user_id, ctx.agent_id)
            )
    elif ctx.forced_intent is None and (not ctx.current_state_fast_path):
        early_parsed_times = (
            ctx.temporal_query.parsed_times()
            if not ctx.skip_time_memory_lookup
            and services.has_explicit_time(ctx.user_message)
            else []
        )
        ctx.fetch_task = ctx.spawn(
            services.fetch_parallel_context(
                user_id=ctx.user_id,
                agent_id=ctx.agent_id,
                workspace_id=ctx.workspace_id,
                user_message=ctx.user_message,
                messages_dicts=ctx.messages_dicts,
                parsed_times=early_parsed_times,
                exclude_message_ids=ctx.current_turn_ids,
                temporal_query=ctx.temporal_query,
            )
        )
        ctx.session_recap_task = ctx.spawn(
            services.get_or_build_session_recap(
                ctx.conversation_id,
                ctx.messages_dicts,
                gap_seconds=ctx.reengagement_gap_seconds,
                exclude_ids=ctx.current_turn_ids,
            )
        )
        if ctx.crisis_care_turn:
            ctx.continuation_not_spawned = "crisis_care"
        elif ctx.previous_assistant is None:
            ctx.continuation_not_spawned = "sub_intent" if ctx.sub_intent_mode else "no_previous_turn"
        else:
            ctx.continuation_task = ctx.spawn(
                services.build_topic_continuation(
                    conversation_id=ctx.conversation_id,
                    previous_assistant=ctx.previous_assistant,
                    replied_at=services._turn_started_at(
                        ctx.messages_dicts, ctx.current_turn_ids
                    ),
                    user_message=ctx.user_message,
                    history=ctx.recent_messages,
                    current_turn_ids=ctx.current_turn_ids,
                    agent=ctx.agent,
                    offering_turn=bool(ctx.offering_context),
                    patience_low=ctx.cached_patience < services.PATIENCE_NORMAL_MIN,
                )
            )
    else:
        ctx.continuation_not_spawned = (
            "sub_intent" if ctx.forced_intent is not None else "current_state_fast_path"
        )
    yield ctx.completed("prepare_reads")


async def identify(ctx):
    services = ctx.services
    if ctx.forced_intent is not None:
        ctx.detected_intent = services.IntentResult(
            intent=ctx.forced_intent, confidence=1.0
        )
    elif ctx.crisis_force_intent:
        ctx.detected_intent = services.IntentResult(
            intent=services.IntentType.CRISIS, confidence=1.0
        )
    elif ctx.crisis_followup_active:
        ctx.detected_intent = services.IntentResult(
            intent=services.IntentType.CRISIS,
            confidence=1.0,
            metadata=ctx.crisis_decision.intent_metadata,
        )
    elif ctx.current_state_fast_path:
        ctx.detected_intent = services.IntentResult(
            intent=services.IntentType.CURRENT_STATE,
            confidence=1.0,
            metadata={"fast_path": "current_state_phrase"},
        )
    else:
        context_text = await services._fetch_intent_context(
            ctx.conversation_id,
            exclude_id=ctx.user_message_id,
            exclude_ids=ctx.current_turn_ids,
            exclude_content=ctx.user_message if not ctx.user_message_id else None,
        )
        ctx.detected_intent = await services.detect_intent_unified(
            ctx.user_message, context=context_text
        )
        if ctx.detected_intent.intent != services.IntentType.NONE:
            services.logger.info(
                f"[INTENT-LLM] '{ctx.user_message[:30]}' → {ctx.detected_intent.intent.value} (labels={ctx.detected_intent.metadata.get('llm_labels')})"
            )
        ctx.detected_intent = services._downgrade_non_explicit_current_schedule_query(
            ctx.detected_intent, ctx.user_message, ctx.response_diagnostics
        )
    if ctx.detected_intent.intent != services.IntentType.CRISIS:
        ctx.detected_intent = services._downgrade_non_explicit_schedule_adjust(
            ctx.detected_intent,
            ctx.user_message,
            ctx.response_diagnostics,
            previous_assistant_text=getattr(ctx.previous_assistant, "content", None),
        )
    yield ctx.completed("identify")


async def prepare_routes(ctx):
    services = ctx.services

    async def _cancel_fetch_task() -> None:
        """短路 / 异常时调用: cancel + 等待 propagate, 避免 orphan task warning.

        session_recap_task 一并取消 (review 发现): 意图短路路径不消费摘要,
        让它跑完是浪费一次 LLM 调用. 模块内部全链路吞异常, cancel 安全.
        """
        for task in (ctx.fetch_task, ctx.session_recap_task, ctx.continuation_task):
            if task is None or task.done():
                continue
            task.cancel()
            try:
                await task
            except (services.asyncio.CancelledError, Exception):
                pass

    ctx._cancel_fetch_task = _cancel_fetch_task
    if ctx.forced_intent is None and (not ctx.crisis_care_turn):
        fragments = (
            ctx.detected_intent.metadata.get("fragments")
            if ctx.detected_intent.metadata
            else None
        )
        if fragments and len(fragments) > 1:
            fragments = services._filter_non_explicit_sub_fragments(
                fragments, ctx.response_diagnostics
            )
            if len(fragments) <= 1:
                fragments = None
        if fragments and len(fragments) > 1:
            primary_label = next(
                (
                    lb
                    for lb, it in services.LABEL_TO_INTENT.items()
                    if it == ctx.detected_intent.intent and lb in fragments
                ),
                None,
            )
            if primary_label and fragments.get(primary_label):
                ctx.user_message = (
                    str(fragments[primary_label]).strip() or ctx.user_message
                )
            ctx.pending_sub_fragments = {
                lb: str(txt).strip()
                for lb, txt in fragments.items()
                if lb != primary_label and str(txt).strip()
            }
            if ctx.pending_sub_fragments:
                services.logger.info(
                    f"[INTENT-MULTI] primary={ctx.detected_intent.intent.value} sub={list(ctx.pending_sub_fragments.keys())}",
                    extra={
                        "event": services.EVT_INTENT_SPLIT,
                        "intent_primary": ctx.detected_intent.intent.name,
                        "sub_intents": list(ctx.pending_sub_fragments.keys()),
                        "n_sub": len(ctx.pending_sub_fragments),
                    },
                )
    ctx.sc_ctx = services.ShortCircuitCtx(
        conversation_id=ctx.conversation_id,
        agent_id=ctx.agent_id,
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
        agent=ctx.agent,
        reply_context=ctx.reply_context,
        tracer=ctx.tracer,
        save_replies_fn=ctx.save_replies,
        pending_sub_fragments=ctx.pending_sub_fragments,
        sub_intent_mode=ctx.sub_intent_mode,
        reply_index_offset=ctx.reply_index_offset,
        cached_patience=ctx.cached_patience,
        recent_context=(ctx.recent_context_text if ctx.crisis_care_turn else
                        ctx.temporal_instructions + "\n" + dated_active_dialogue(
                            ctx.messages_dicts, now=ctx.turn_clock.now, exclude_ids=ctx.current_turn_ids)),
        followup_policy=ctx.followup_policy,
        turn_clock=ctx.turn_clock,
        message_ids=tuple(ctx.current_turn_ids),
        response_diagnostics=ctx.response_diagnostics,
        covered_until_user_ts=ctx.covered_until_user_ts,
        achievement_turn_final=ctx.achievement_turn_final,
        defer_turn_finalization=True,
    )
    ctx.response_diagnostics["crisis_followup_check_mode"] = (
        ctx.crisis_followup_check_mode if ctx.crisis_followup_active else None
    )
    if ctx.agent_id:
        try:
            from app.services.achievements.service import handle_intent_event

            intent_metadata = dict(ctx.detected_intent.metadata or {})
            intent_metadata["confidence"] = ctx.detected_intent.confidence
            intent_metadata["source"] = "chat_intent"
            services._fire_background(
                handle_intent_event(
                    intent=ctx.detected_intent.intent.value,
                    user_id=ctx.user_id,
                    agent_id=ctx.agent_id,
                    workspace_id=ctx.workspace_id,
                    conversation_id=ctx.conversation_id,
                    message_id=ctx.user_message_id,
                    metadata=intent_metadata,
                )
            )
        except Exception as achievement_err:
            services.logger.debug(f"[ACH] intent event hook skipped: {achievement_err}")
    yield ctx.completed("prepare_routes")


async def early_route(ctx):
    services = ctx.services
    if ctx.detected_intent.intent == services.IntentType.CONVERSATION_END:
        await ctx._cancel_fetch_task()
        async for evt in services.handle_conversation_end(
            ctx.user_message, ctx.sc_ctx, services._intent_llm_reply
        ):
            yield evt
        return
    if ctx.detected_intent.intent == services.IntentType.APOLOGY_PROMISE:
        handled, events = await services.handle_apology_promise(
            ctx.user_message, ctx.sc_ctx
        )
        if handled and events is not None:
            await ctx._cancel_fetch_task()
            async for evt in events:
                yield evt
            return
    elif ctx.detected_intent.intent == services.IntentType.DELETION:
        handled, events = await services.handle_deletion(ctx.user_message, ctx.sc_ctx)
        if handled and events is not None:
            await ctx._cancel_fetch_task()
            async for evt in events:
                yield evt
            return
    if ctx.detected_intent.intent == services.IntentType.CRISIS:
        await ctx._cancel_fetch_task()
        if ctx.crisis_memory_task is None:
            from app.services.memory.retrieval.safety import (
                retrieve_crisis_followup_memories,
                retrieve_crisis_memories,
            )

            ctx.retrieve_crisis_followup_memories = retrieve_crisis_followup_memories
            ctx.retrieve_crisis_memories = retrieve_crisis_memories
            if ctx.detected_intent.metadata.get("followup"):
                ctx.crisis_memory_task = ctx.spawn(
                    ctx.retrieve_crisis_followup_memories(
                        ctx.user_message,
                        ctx.user_id,
                        recent_context=ctx.recent_crisis_context,
                        workspace_id=ctx.workspace_id,
                    )
                )
            else:
                ctx.crisis_memory_task = ctx.spawn(
                    ctx.retrieve_crisis_memories(
                        ctx.user_message, ctx.user_id, workspace_id=ctx.workspace_id
                    )
                )
        if ctx.crisis_portrait_task is None and ctx.agent_id:
            from app.services.portrait import get_latest_portrait

            ctx.get_latest_portrait = get_latest_portrait
            ctx.crisis_portrait_task = ctx.spawn(
                ctx.get_latest_portrait(ctx.user_id, ctx.agent_id)
            )
        crisis_classified: list = []
        crisis_portrait: services.Any = None
        if ctx.crisis_memory_task is not None:
            try:
                retrieval_result = await ctx.crisis_memory_task
                if isinstance(retrieval_result, dict):
                    crisis_classified = retrieval_result.get("memories") or []
                elif isinstance(retrieval_result, list):
                    crisis_classified = retrieval_result
            except Exception as e:
                services.logger.warning(f"Crisis memory fetch failed: {e}")
        if ctx.crisis_portrait_task is not None:
            try:
                crisis_portrait = await ctx.crisis_portrait_task
            except Exception as e:
                services.logger.warning(f"Crisis portrait fetch failed: {e}")
        crisis_accessed_ids = [
            getattr(m, "id", "") for m in crisis_classified if getattr(m, "id", "")
        ]
        ctx.response_diagnostics["memory_usage_submission"] = submit_memory_usage(
            event_id=ctx.memory_usage_event_id, user_id=ctx.user_id,
            workspace_id=ctx.workspace_id, selected_ids=crisis_accessed_ids,
            fire_background=services._fire_background,
        )
        ctx.sc_ctx.response_diagnostics = ctx.response_diagnostics
        if ctx.detected_intent.metadata.get("followup"):
            async for evt in services.handle_crisis_followup(
                ctx.user_message,
                ctx.sc_ctx,
                classified_memories=crisis_classified,
                portrait=crisis_portrait,
                safety_check_mode=ctx.detected_intent.metadata.get(
                    "safety_check_mode", "none"
                ),
            ):
                yield evt
        else:
            async for evt in services.handle_crisis(
                ctx.user_message,
                ctx.sc_ctx,
                classified_memories=crisis_classified,
                portrait=crisis_portrait,
            ):
                yield evt
        return
    yield ctx.completed("early_route")


async def prepare_context(ctx):
    services = ctx.services
    topic_info = await services.push_topic(
        ctx.conversation_id, ctx.user_message, gap_seconds=ctx.reengagement_gap_seconds
    )
    ctx.topic_context = topic_info or None
    ctx.mbti = services.get_mbti(ctx.agent)
    ctx.l3_task: services.asyncio.Task[tuple[list[str], str]] | None = None
    if ctx.fetch_task is not None:
        ctx.fetched = await ctx.fetch_task
        ctx.l3_task = ctx.spawn(
            services.maybe_awaken_l3(
                ctx.user_message,
                ctx.user_id,
                ctx.workspace_id,
                ctx.detected_intent,
                ctx.fetched.memory_relevance,
                services._l3_trigger_analyze,
                enhanced_query=ctx.fetched.enhanced_query,
                l1_l2_count=len(ctx.fetched.classified_memories or []),
                recent_context=services.format_recent_context(
                    ctx.messages_dicts, exclude_message_ids=ctx.current_turn_ids
                ),
            )
        )
    elif ctx.current_state_fast_path:
        ctx.schedule = (
            await services.get_cached_schedule(ctx.agent_id) if ctx.agent_id else None
        )
        ctx.ai_status = (
            await services.current_status_with_routine(ctx.agent_id, ctx.schedule)
            if ctx.schedule else None
        )
        ctx.schedule_context = (
            services.format_schedule_context(ctx.ai_status) if ctx.ai_status else None
        )
        ctx.fetched = services.FetchedContext(
            memory_relevance="weak",
            classified_memories=[],
            memory_strings=[],
            schedule=ctx.schedule,
            ai_status=ctx.ai_status,
            schedule_context=ctx.schedule_context,
        )
        ctx.response_diagnostics["memory_retrieval_skipped_reason"] = (
            "current_state_fast_path"
        )
    else:
        parsed_times = (
            ctx.temporal_query.parsed_times()
            if not ctx.skip_time_memory_lookup
            and services.has_explicit_time(ctx.user_message)
            else []
        )
        ctx.fetched = await services.fetch_parallel_context(
            user_id=ctx.user_id,
            agent_id=ctx.agent_id,
            workspace_id=ctx.workspace_id,
            user_message=ctx.user_message,
            messages_dicts=ctx.messages_dicts,
            parsed_times=parsed_times,
            detected_intent=ctx.detected_intent,
            l3_trigger_classify_fn=services._l3_trigger_analyze,
            exclude_message_ids=ctx.current_turn_ids,
            temporal_query=ctx.temporal_query,
        )
    ctx.response_diagnostics["temporal_context"]["timeline"] = ctx.fetched.timeline_diagnostics
    ctx.memory_relevance = ctx.fetched.memory_relevance
    ctx.classified_memories = ctx.fetched.classified_memories if ctx.crisis_care_turn else scope_event_memories(
        ctx.fetched.classified_memories, ctx.user_message,
        now=ctx.turn_clock.now, diagnostics=ctx.response_diagnostics,
        temporal_query=ctx.temporal_query,
    )
    ctx.temporal_evidence = await render_event_scope(ctx.response_diagnostics)
    ctx.prompt_user_emotion = ctx.fetched.user_emotion
    ctx.portrait = ctx.fetched.portrait
    ctx.schedule = ctx.fetched.schedule
    ctx.topic_intimacy = ctx.fetched.topic_intimacy
    ctx.time_memories = ctx.fetched.time_memories
    ctx.l3_memories = ctx.fetched.l3_memories
    ctx.ai_status = ctx.fetched.ai_status
    ctx.schedule_context = ctx.fetched.schedule_context
    ctx.needs_web_search = ctx.fetched.needs_web_search
    ctx.response_diagnostics.update(
        {
            "memory_relevance": ctx.memory_relevance,
            "memory_retrieval_skipped_reason": ctx.response_diagnostics.get(
                "memory_retrieval_skipped_reason"
            )
            or ("weak_relevance" if ctx.memory_relevance == "weak" else None),
        }
    )

    async def _cancel_l3_task() -> None:
        """短路 / 异常时调用: cancel L3 task + 等待 propagate, 防 orphan task warning."""
        if ctx.l3_task is None or ctx.l3_task.done():
            return
        ctx.l3_task.cancel()
        try:
            await ctx.l3_task
        except (services.asyncio.CancelledError, Exception):
            pass

    ctx._cancel_l3_task = _cancel_l3_task
    ctx.delay_context = None
    if ctx.reply_context:
        received_status = ctx.reply_context.get("received_status") or {}
        received_activity = (
            str(received_status.get("activity", "")).strip() or "处理自己的事"
        )
        received_status_label = str(received_status.get("status", "idle"))
        received_at = str(ctx.reply_context.get("received_at", ""))
        elapsed = services.actual_delay_seconds(ctx.reply_context)
        if elapsed is not None and elapsed < 60:
            rounded_delay = max(1, round(elapsed))
            delay_reason_text = await services.explain_delay_reason(
                str(ctx.reply_context.get("delay_reason", "")),
                activity=received_activity,
                status=received_status_label,
            )
            ctx.delay_context = {
                "received_at": received_at,
                "activity": received_activity,
                "status": received_status_label,
                "delay_seconds": rounded_delay,
                "delay_reason": delay_reason_text,
            }
    ctx.relational_context = services.detect_relational_context(
        ctx.user_message, ctx.prompt_user_emotion
    )
    ctx.time_context = services.build_time_context()
    ctx.intimacy_stage = services.get_relationship_stage(ctx.topic_intimacy)
    yield ctx.completed("prepare_context")


async def temporal_reasoning(ctx):
    """TIME09 独立节点: 次数/先后/间隔问句的程序计算 (time_domain/compute)。

    放在取完上下文之后、选回复路由之前: 结果决定主回复要不要带「时间计算结果」段,
    以及能不能走轻量 tier。危机照护轮不算。失败只是这段为空, 不影响回复。
    """
    ctx.temporal_computation = "" if ctx.crisis_care_turn else await _temporal_computation(ctx)
    yield ctx.completed("temporal_reasoning")


async def special_route(ctx):
    services = ctx.services
    if ctx.detected_intent.intent == services.IntentType.SCHEDULE_ADJUST:
        handled, events = await services.handle_schedule_adjust(
            ctx.user_message,
            ctx.sc_ctx,
            schedule=ctx.schedule,
            ai_status=ctx.ai_status,
            portrait=ctx.portrait,
            user_emotion=ctx.prompt_user_emotion,
            topic_intimacy=ctx.topic_intimacy,
            mbti=ctx.mbti,
        )
        if handled and events is not None:
            async for evt in events:
                yield evt
            await ctx._cancel_l3_task()
            return
    if ctx.detected_intent.intent == services.IntentType.RECORD_REQUEST:
        handled, events = await services.handle_record_request(
            ctx.user_message, ctx.sc_ctx
        )
        if handled and events is not None:
            async for evt in events:
                yield evt
            await ctx._cancel_l3_task()
            return
    ctx.detected_intent = services._route_current_schedule_query_to_current_state(
        ctx.detected_intent, ctx.user_message, ctx.response_diagnostics
    )
    if ctx.detected_intent.intent == services.IntentType.SCHEDULE_QUERY:
        query_type = ctx.detected_intent.metadata.get("query_type", "current")
        handled, events, schedule_ctx_for_prompt = await services.handle_schedule_query(
            ctx.user_message,
            ctx.sc_ctx,
            schedule=ctx.schedule,
            ai_status=ctx.ai_status,
            portrait=ctx.portrait,
            user_emotion=ctx.prompt_user_emotion,
            query_type=query_type,
        )
        if schedule_ctx_for_prompt is not None:
            ctx.schedule_context = schedule_ctx_for_prompt
        if handled and events is not None:
            async for evt in events:
                yield evt
            await ctx._cancel_l3_task()
            return
    ctx.detected_intent = services._downgrade_non_explicit_current_state(
        ctx.detected_intent, ctx.user_message, ctx.response_diagnostics
    )
    if ctx.detected_intent.intent == services.IntentType.CURRENT_STATE:
        handled, events = await services.handle_current_state(
            ctx.user_message,
            ctx.sc_ctx,
            ai_status=ctx.ai_status,
            schedule_context=ctx.schedule_context,
            portrait=ctx.portrait,
            user_emotion=ctx.prompt_user_emotion,
        )
        if handled and events is not None:
            async for evt in events:
                yield evt
            await ctx._cancel_l3_task()
            return
    yield ctx.completed("special_route")


def _main_reply_model(web_search: bool) -> str | None:
    """Model the main reply goes to, for calibrated counting only."""
    try:
        if web_search:
            from app.services.runtime_config import resolve_for_current
            return resolve_for_current().remote_chat_model
        from app.services.llm.models import _chat_model_name
        return _chat_model_name()
    except Exception:  # noqa: BLE001 - unknown model counts with the uncalibrated bound
        return None


def _finish_main_messages(ctx, services, system_prompt, reply_messages):
    """Main reply history at the configured length; the window goes to the Trace."""
    from app.services.chat import context_policy

    drop_older = (
        services.RECAP_GAP_SECONDS
        if ctx.reengagement_gap_seconds is not None
        and ctx.reengagement_gap_seconds >= services.RECAP_GAP_SECONDS
        else None
    )
    window: dict = {}
    budget = context_policy.main_history_budget(
        context_policy.current(), web_search=bool(ctx.needs_web_search)
    )

    def build(history_budget):
        window.clear()
        return services.build_chat_messages(
            system_prompt, reply_messages, drop_older_than_seconds=drop_older,
            token_budget=history_budget, metrics=window,
        )

    model = _main_reply_model(bool(ctx.needs_web_search))
    chat_messages, search_cap = None, None
    if ctx.needs_web_search:
        try:
            chat_messages, search_cap = token_budget.fit_search_cap(build, budget, model)
        except Exception as exc:  # the cap is a cost guard; never block the reply
            services.logger.warning(f"[token-budget] search cap failed: {type(exc).__name__}")
    if chat_messages is None:
        chat_messages = build(budget)
    try:
        window["measured"] = token_budget.measure(chat_messages, model)
        if search_cap is not None:
            window["search_cap"] = search_cap
    except Exception as exc:  # measurement must never take the reply down
        services.logger.warning(f"[token-budget] measure failed: {type(exc).__name__}")
    # The row limit was the bound only when every fetched row fit, none were
    # dropped by the gap boundary and older rows may still exist.
    window["fetch_limited"] = (
        len(ctx.recent_messages) >= ctx.history_fetch_limit
        and not window["truncated"]
        and window["dropped_by_gap"] == 0
    )
    context_policy.note_window("main", window)
    return chat_messages


async def _load_activity_history(ctx) -> list[str] | None:
    """用户这句像在问推荐过的活动/去过哪时, 从推荐记录读 (VOICE01.10); 否则 None。"""
    from app.services.offline import recommendation_history

    if not recommendation_history.asks_about_recommendations(ctx.user_message):
        return None
    diag = ctx.response_diagnostics.setdefault("activity_history", {"asked": True})
    try:
        from app.services.offline.module_settings import is_activity_enabled

        if not await is_activity_enabled():
            diag["status"] = "module_disabled"
            return None
        rows = await recommendation_history.load_recent(ctx.user_id, ctx.workspace_id)
    except Exception as exc:
        ctx.services.logger.warning(f"[activity-history] read failed: {type(exc).__name__}")
        diag["status"] = "read_failed"
        return None
    lines = recommendation_history.render_lines(rows)
    diag.update(status="injected", records=len(lines))
    # 没有推荐记录也要明说, 否则模型会照常编一个地方出来
    return lines or ["（还没有给对方推荐过任何线下活动）"]


async def _detect_contradiction(ctx, steps: dict[str, float]) -> str | None:
    """L1 矛盾检测; 命中时存待确认并返回追问句, 失败当未命中。"""
    services = ctx.services
    started = services.perf_counter()
    try:
        conflict = await services.detect_l1_contradiction(
            ctx.user_message, ctx.user_id, workspace_id=ctx.workspace_id,
            recent_context=ctx.recent_context_text,
        )
        if not conflict:
            return None
        inquiry = await services.generate_contradiction_inquiry(
            conflict, agent_name=ctx.agent.name if ctx.agent else "AI",
            recent_context=ctx.recent_context_text,
            personality_brief=(
                services.build_personality_brief(ctx.agent) if ctx.agent else ""
            ),
            user_portrait=str(ctx.portrait) if ctx.portrait else "",
        )
        await services.save_pending_contradiction(ctx.conversation_id, conflict,
            user_id=ctx.user_id, workspace_id=ctx.workspace_id, agent_id=ctx.agent_id,
            message_ids=sorted(ctx.current_turn_ids), user_message=ctx.aggregated_turn_text)
        services.logger.info(
            f"L1 contradiction detected: {conflict.get('conflict_description', '')}",
            extra={
                "event": services.EVT_MEMORY_CONTRADICTION,
                "conflict_summary": (
                    conflict.get("conflict_description") or ""
                )[:80],
            },
        )
        return inquiry
    except Exception as e:
        services.logger.warning(f"Contradiction detection failed: {e}")
        return None
    finally:
        steps["contradiction"] = round((services.perf_counter() - started) * 1000, 1)


async def prepare_reply(ctx):
    services = ctx.services
    # LAT01.02: 这一步各段耗时 (毫秒), 进诊断 prepare_reply_ms; 刻意停顿单列, 不算处理
    steps: dict[str, float] = {}
    ctx.response_diagnostics["prepare_reply_ms"] = steps
    mark = services.perf_counter()

    def lap(name: str) -> None:
        nonlocal mark
        now = services.perf_counter()
        steps[name] = round((now - mark) * 1000, 1)
        mark = now

    patience_instruction = await services.get_patience_prompt_instruction(
        ctx.cached_patience
    )
    lap("patience")
    ctx.contradiction_inquiry: str | None = None
    # LAT01.03: 矛盾检测 (生产 p50 1.1s) 与下面的回复前停顿并行, 用到结果前才等;
    # 检测自身耗时记 contradiction, 停顿之后还要等的部分记 contradiction_await
    contradiction_task = (
        ctx.spawn(_detect_contradiction(ctx, steps))
        if ctx.memory_relevance in ("strong", "medium")
        else None
    )
    # 双方所在地: 主 prompt、联网检索、地点校验共用这一份 (读失败退回"不知道")
    ctx.location_context = await services.load_location_context(
        ctx.agent, ctx.user_id, ctx.workspace_id
    )
    ctx.response_diagnostics["location_context"] = ctx.location_context.diagnostics()
    lap("location")
    ctx.activity_history = await _load_activity_history(ctx)
    lap("activity_history")
    ctx.last_reply_count = (
        await services.load_last_reply_count(ctx.conversation_id)
        if ctx.conversation_id
        else None
    )
    lap("last_reply_count")
    if ctx.l3_task is not None:
        try:
            ctx.l3_memories, l3_trigger_label = await ctx.l3_task
            ctx.fetched.l3_memories = ctx.l3_memories
            ctx.fetched.l3_trigger_label = l3_trigger_label
        except (services.asyncio.CancelledError, Exception) as e:
            services.logger.warning(f"L3 awakening failed: {e}")
        lap("l3_await")
    ctx.response_diagnostics.update(
        {
            "memory_relevance": ctx.memory_relevance,
            "memory_retrieval_skipped_reason": ctx.response_diagnostics.get(
                "memory_retrieval_skipped_reason"
            )
            or ("weak_relevance" if ctx.memory_relevance == "weak" else None),
            "empty_prompt_sections_removed_count": None,
        }
    )

    # Read once after deliberate pacing. Tier, fallback and rewrites all
    # see the same expression inputs. A failed optional read loses only that
    # section; cancellation of the parent turn still propagates.
    inputs = None

    async def expression_inputs():
        nonlocal inputs
        if inputs is None:
            async def optional(read, default):
                try:
                    async with asyncio.timeout(0.18):
                        return await read()
                except Exception as exc:  # noqa: BLE001 - isolate optional sources
                    services.logger.debug("[expression] unavailable (%s)", type(exc).__name__)
                    return default

            async def meta():
                return services.format_relation_meta_line(
                    await services.get_relation_meta(ctx.conversation_id)
                )

            async def mood():
                return services.format_ai_mood_text(await services.load_ai_mood(ctx.conversation_id))

            inputs = await asyncio.gather(
                optional(lambda: services.sample_expression_habits(ctx.agent_id, ctx.user_id), []),
                optional(meta, ""), optional(mood, ""),
            )
        return inputs

    async def _build_tier_expression() -> str:
        from app.services.chat.prompt_builder import tier_expression

        habits, relation, mood = await expression_inputs()
        return await tier_expression(
            habits=habits, stage=ctx.intimacy_stage, relation=relation,
            mood=mood, patience=patience_instruction,
        )

    ctx._build_tier_expression = _build_tier_expression

    async def _build_main_chat_messages() -> list[dict]:
        started = services.perf_counter()
        prompt_diagnostics: dict[str, services.Any] = {}
        music_context = None
        try:
            from app.services import music as music_service

            active_music = await music_service.get_active_co_listening(
                conversation_id=ctx.conversation_id
            )
            if active_music and active_music.track:
                tpl = await services.get_prompt_text("music.co_listening_context")
                music_context = services.safe_format(
                    tpl,
                    {
                        "current_song": active_music.track.title,
                        "current_artist": active_music.track.artist,
                    },
                )
        except Exception as music_context_err:
            services.logger.debug(
                f"[MUSIC] co-listening context skipped: {music_context_err}"
            )
        expression_habits, relation_meta_line, ai_mood_text = await expression_inputs()
        session_recap = None
        if ctx.session_recap_task is not None:
            try:
                session_recap = await ctx.session_recap_task
            except Exception as recap_err:
                services.logger.debug(f"[RECAP] session recap skipped: {recap_err}")
        offline_activity = None
        try:
            from app.services.offline.module_settings import is_activity_enabled

            if await is_activity_enabled():
                from app.services.offline import repository as _offline_repo

                offline_activity = await _offline_repo.get_active_activity_brief(
                    ctx.user_id, ctx.workspace_id
                )
        except Exception as _off_err:
            services.logger.debug(f"[offline-ctx] skipped: {_off_err}")
            offline_activity = None
        repeated_phrases, previous_reply = reply_repetition.prompt_inputs(
            ctx.messages_dicts, ctx.current_turn_ids, ctx.user_message,
            diagnostics=ctx.response_diagnostics,
        )
        system_prompt = await services.build_system_prompt(
            agent=ctx.agent,
            memories=ctx.classified_memories,
            delay_context=ctx.delay_context,
            portrait=ctx.portrait,
            topic_context=ctx.topic_context,
            music_context=music_context,
            user_emotion=ctx.prompt_user_emotion,
            ai_status=ctx.ai_status,
            patience_instruction=patience_instruction,
            reply_count=ctx.reply_count,
            reply_total=ctx.max_total,
            intimacy_stage=ctx.intimacy_stage,
            time_context=ctx.time_context,
            temporal_instructions="\n".join(filter(None, (
                ctx.temporal_instructions, cancellation_for_chat(ctx.user_message, ctx.messages_dicts),
            ))),
            temporal_evidence=ctx.temporal_evidence,
            time_memories=ctx.time_memories or None,
            timeline=getattr(ctx.fetched, "timeline", None),
            temporal_computation=getattr(ctx, "temporal_computation", ""),
            l3_memories=ctx.l3_memories or None,
            memory_relevance=ctx.memory_relevance,
            reengagement_gap_seconds=ctx.reengagement_gap_seconds,
            topic_continuation=topic_continuation,
            session_recap=session_recap,
            relation_meta_line=relation_meta_line,
            ai_mood_text=ai_mood_text,
            expression_habits=expression_habits or None,
            red_packet_context=ctx.red_packet_context,
            gift_context=ctx.gift_context,
            reminder_pending=ctx.response_diagnostics.get("reminder_pending"),
            offline_activity=offline_activity,
            location_context=ctx.location_context,
            activity_history=ctx.activity_history,
            last_reply_count=ctx.last_reply_count,
            repeated_phrases=repeated_phrases,
            previous_reply=previous_reply,
            needs_web_search=ctx.needs_web_search,
            discussed_titles=services.extract_discussed_titles(
                ctx.messages_dicts, current_message=ctx.user_message
            )
            if ctx.needs_web_search
            else None,
            diagnostics=prompt_diagnostics,
        )
        ctx.response_diagnostics["main_prompt_built"] = True
        ctx.response_diagnostics["main_prompt_build_ms"] = round(
            (services.perf_counter() - started) * 1000, 3
        )
        ctx.response_diagnostics.update(prompt_diagnostics)
        reply_messages = services.collapse_turn_fragments(
            ctx.messages_dicts,
            turn_message_ids=ctx.current_turn_ids,
            combined_text=ctx.aggregated_turn_text,
            combined_id=ctx.user_message_id,
        )
        return _finish_main_messages(ctx, services, system_prompt, reply_messages)

    ctx._build_main_chat_messages = _build_main_chat_messages
    from app.services.interaction.chat_management import (
        clamp_reply_delay_seconds,
    )
    from app.services.interaction.chat_management import (
        reply_delay_enabled as _reply_delay_enabled,
    )

    if _reply_delay_enabled():
        reply_delay = services.calculate_reply_delay(
            len(ctx.user_message), mbti=ctx.mbti
        )
        queued_delay = clamp_reply_delay_seconds(
            float((ctx.reply_context or {}).get("delay_seconds", 0.0) or 0.0)
        )
        conceptual_delay = clamp_reply_delay_seconds(max(reply_delay, queued_delay))
        if ctx.delivered_from_queue:
            actual_sleep = min(reply_delay, 1.5)
        else:
            actual_sleep = min(conceptual_delay, 2.0)
            if conceptual_delay > 5.0:
                yield {
                    "event": "delay",
                    "data": services.json.dumps({"duration": conceptual_delay}),
                }
        if actual_sleep > 0:
            # Intentional pacing; reply timing reports it apart from processing.
            with ctx.owner.timing.deliberate_wait():
                await services.asyncio.sleep(actual_sleep)
    lap("deliberate_pause")
    if contradiction_task is not None:
        ctx.contradiction_inquiry = await contradiction_task
        lap("contradiction_await")
    if ctx.relational_context:
        ctx.reply_count = 1
        ctx.allow_count_variation = False
    elif ctx.contradiction_inquiry:
        ctx.reply_count = 1
        ctx.allow_count_variation = False
    else:
        ctx.reply_count = services.pick_reply_count_target(
            ctx.last_reply_count, services.MAX_REPLY_COUNT
        )
        ctx.allow_count_variation = True
    ctx.max_reply_count = services.MAX_REPLY_COUNT
    ctx.max_total = services.MAX_TOTAL_CHARS
    # M02.04.04: 召回可能来自缓存, 或早于停顿期间的遗忘。分级 prompt、主 prompt
    # 和使用登记都读这份列表, 在它们之前按库再核一遍。
    ctx.classified_memories = await keep_live_memories(
        ctx.classified_memories, user_id=ctx.user_id, workspace_id=ctx.workspace_id,
        diagnostics=ctx.response_diagnostics,
    )
    # One selection for the tier prompt, main prompt and usage receipts.
    # Keep explicit historical questions free to recover the prior version.
    focus = current_evidence(
        ctx.messages_dicts, now=getattr(getattr(ctx, "turn_clock", None), "now", None),
        historical=ctx.response_diagnostics.get("temporal_context", {}).get("query", {})
        .get("operation", {}).get("type") == "as_of",
    )
    before = len(ctx.classified_memories or [])
    ctx.classified_memories = current_memories(focus, ctx.classified_memories)
    ctx.l3_memories = current_memories(focus, ctx.l3_memories)
    ctx.time_memories = current_memories(focus, getattr(ctx, "time_memories", None))
    ctx.response_diagnostics.setdefault("channel_handoff", {}).update(
        corrections=len(focus.changes), historical=focus.historical,
        stale_suppressed=before - len(ctx.classified_memories or []),
    )
    lap("memory_live_check")
    selected_ids = [getattr(m, "id", "") for m in ctx.classified_memories or []]
    candidate_ids = list(getattr(ctx.fetched, "candidate_ids", None) or [])
    if ctx.contradiction_inquiry:
        # 矛盾追问直接作为本轮回复, 主 prompt 不构建: 选中的记忆没有被用上, 只记候选。
        selected_ids, candidate_ids = [], selected_ids + candidate_ids
    ctx.response_diagnostics["memory_usage_submission"] = submit_memory_usage(
        event_id=ctx.memory_usage_event_id, user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
        selected_ids=selected_ids,
        candidate_ids=candidate_ids,
        fire_background=services._fire_background,
    )
    lap("memory_usage")
    if ctx.relational_context:
        # 用户正低落/抱怨: 先接情绪, 不提旧话题
        topic_continuation = None
        services.record_topic_continuation(ctx.response_diagnostics, "user_low")
    else:
        topic_continuation = await services.await_topic_continuation(
            ctx.continuation_task, ctx.response_diagnostics,
            not_spawned_detail=ctx.continuation_not_spawned,
        )
    lap("topic_continuation_await")
    ctx.continuation_lines = topic_continuation.lines if topic_continuation else []
    if ctx.continuation_lines:
        ctx.max_reply_count = max(
            1, services.MAX_REPLY_COUNT - len(ctx.continuation_lines)
        )
        ctx.reply_count = min(ctx.reply_count, ctx.max_reply_count)
    yield ctx.completed("prepare_reply")


_FOLLOWUP_CONTEXT_SECONDS = 600


_COMPUTE_TIMEOUT_SECONDS = 1.5


async def _temporal_computation(ctx) -> str:
    """次数/先后/间隔问句: 程序算好的结果 (TIME08)。失败或超时只是没有这段。"""
    import asyncio
    from app.services.time_domain.compute import plan_for_question, render_plan

    diagnostics = ctx.response_diagnostics.setdefault("temporal_context", {})
    try:
        plan = await asyncio.wait_for(plan_for_question(
            ctx.user_message, ctx.temporal_query, user_id=ctx.user_id,
            workspace_id=ctx.workspace_id, now=ctx.turn_clock.now,
        ), timeout=_COMPUTE_TIMEOUT_SECONDS)
    except Exception as exc:  # 超时也在这里: 只是少一段, 不影响回复
        diagnostics["computation"] = {"version": 1, "status": "unavailable",
                                      "reason": type(exc).__name__}
        return ""
    if plan is None:
        diagnostics["computation"] = {"version": 1, "status": "not_requested"}
        return ""
    diagnostics["computation"] = plan.diagnostics()
    return render_plan(plan)


def _previous_user_text(ctx) -> str | None:
    """上一条用户消息 (不含本轮, 10 分钟内), 给 "那上个月呢" 这类追问补谓语。

    卡片/系统通知这类行不算; 太久以前的问题不再是"这句追问"的上下文。
    """
    from app.services.time_domain.timestamps import parse_time

    for message in reversed(ctx.messages_dicts or []):
        if message.get("id") in ctx.current_turn_ids:
            continue
        if message.get("role") != "user":
            continue
        metadata = message.get("metadata") or {}
        if isinstance(metadata, dict) and ("component_card" in metadata or metadata.get("system_notice")):
            return None
        said = parse_time(message.get("createdAt"))
        now = ctx.turn_clock.statement_at or ctx.turn_clock.now
        if said is None or now is None or (now - said).total_seconds() > _FOLLOWUP_CONTEXT_SECONDS:
            return None
        return str(message.get("content") or "")[:200]
    return None


async def generate_reply(ctx):
    services = ctx.services
    # New assertions are consumed by the source-checked historical route.
    # Other routes keep their existing memory/date context. Broad date words
    # in casual statements are not requests to revisit old personal events.
    temporal_request = ctx.temporal_query.operation.type == "as_of"
    # Read historical sources after deliberate pacing and immediately before
    # constructing the reply prompt, rather than retaining an earlier snapshot.
    if not ctx.crisis_care_turn and not ctx.contradiction_inquiry and temporal_request:
        from app.services.time_domain.validity_context import load_validity_context

        _validity_excerpt, ctx.temporal_validity_records, validity_diagnostics = (
            await load_validity_context(
                ctx.classified_memories,
                user_id=ctx.user_id,
                workspace_id=ctx.workspace_id,
                query=ctx.temporal_query,
                recent_messages=[
                    m
                    for m in ctx.messages_dicts
                    if m.get("id") not in ctx.current_turn_ids
                ],
            )
        )
        ctx.response_diagnostics["temporal_context"]["validity"] = validity_diagnostics
    elif not temporal_request:
        from app.services.time_domain.validity_context import TOKEN_BUDGET

        # Ordinary chat already receives selected memories. Repeating their
        # source quotes in a final evidence block overweights old topics and
        # can provoke unrelated follow-up questions. Leave that input intact.
        ctx.response_diagnostics["temporal_context"]["validity"] = {
            "version": 1,
            "status": "not_requested",
            "reason": "no_temporal_request",
            "candidate_count": min(len(ctx.classified_memories or []), 500),
            "assertion_count": 0,
            "shown_count": 0,
            "token_budget": TOKEN_BUDGET,
            "estimated_tokens": 0,
            "truncated": len(ctx.classified_memories or []) > 500,
            "complete_history": False,
        }
    generate_kwargs = dict(
        user_id=ctx.user_id,
        workspace_id=ctx.workspace_id,
        contradiction_inquiry=ctx.contradiction_inquiry,
        detected_intent=ctx.detected_intent,
        memory_relevance=ctx.memory_relevance,
        relational_context=ctx.relational_context,
        schedule_context=ctx.schedule_context,
        delay_context=ctx.delay_context,
        l3_memories=ctx.l3_memories,
        classified_memories=ctx.classified_memories or [],
        messages_dicts=ctx.messages_dicts,
        portrait=ctx.portrait,
        prompt_user_emotion=ctx.prompt_user_emotion,
        user_message=ctx.user_message,
        agent=ctx.agent,
        chat_messages_factory=ctx._build_main_chat_messages,
        tier_expression_factory=getattr(ctx, "_build_tier_expression", None),
        needs_web_search=ctx.needs_web_search,
        web_search_location=ctx.location_context.web_search_location(),
        reply_count=ctx.reply_count,
        max_reply_count=ctx.max_reply_count,
        max_total=ctx.max_total,
        last_reply_count=ctx.last_reply_count,
        allow_count_variation=ctx.allow_count_variation,
        tier_fns={
            "weak": services._memory_weak_reply,
            "medium": services._memory_medium_reply,
            "strong": services._memory_strong_reply,
            "l3": services._memory_l3_reply,
        },
        truncate_fn=lambda text, max_len: services.truncate_at_sentence(
            services._clean_reply_part(text), max_len
        ),
        pipe_fallback_fn=services.split_and_validate_replies,
        reply_emotion_fn=services._ai_reply_emotion,
        reengagement_gap_seconds=ctx.reengagement_gap_seconds,
        temporal_instructions=ctx.temporal_instructions,
        temporal_evidence=ctx.temporal_evidence,
        temporal_validity_records=getattr(ctx, "temporal_validity_records", None),
        timeline=ctx.fetched.timeline,
        activity_history=ctx.activity_history,
        # 问到双方在哪时必须走带「你们各自在哪」段的主 prompt, tier 轻量 prompt 没有它
        force_main_prompt=bool(ctx.offering_context)
        # 问到推荐过的活动: 主 prompt 才有「你推荐过的活动」段
        or ctx.activity_history is not None
        or bool(ctx.continuation_lines)
        or bool(getattr(ctx, "temporal_computation", ""))
        or services.asks_about_user_location(ctx.user_message),
        diagnostics=ctx.response_diagnostics,
        exclude_message_ids=ctx.current_turn_ids,
    )
    (
        ctx.replies,
        _raw_response,
        ctx.reply_is_fallback,
        ctx.reply_emotion_pre,
    ) = await services._generate_reply(**generate_kwargs)
    await repetition_review.rewrite_if_restated(ctx, services, generate_kwargs)
    # 向量在后台算, 和回复规范化并行; 发出前 (normalize_reply) 再判定
    semantic_repetition.start(ctx)
    if getattr(ctx, "temporal_validity_records", None):
        from app.services.time_domain.validity_context import assertions_still_available

        current = await assertions_still_available(
            ctx.temporal_validity_records,
            ctx.classified_memories,
            user_id=ctx.user_id,
            workspace_id=ctx.workspace_id,
            query=ctx.temporal_query,
            recent_messages=[
                m for m in ctx.messages_dicts if m.get("id") not in ctx.current_turn_ids
            ],
        )
        ctx.response_diagnostics["temporal_context"]["validity"][
            "post_generation_source_check"
        ] = ("unchanged" if current else "changed_or_unavailable")
        if not current:
            ctx.replies = ["这件事的时间和细节，我还没完全对上，先不乱说。"]
            ctx.reply_is_fallback = True
            ctx.reply_emotion_pre = None
    yield ctx.completed("generate_reply")


async def normalize_reply(ctx):
    services = ctx.services
    historical_answer = bool(ctx.response_diagnostics.get("historical_recall_required"))
    if ctx.continuation_lines and (not ctx.reply_is_fallback) and not historical_answer:
        ctx.replies = [*ctx.continuation_lines, *ctx.replies]
    ctx.full_response = " ".join(ctx.replies)
    from app.services.chat.intent_handlers import unbacked_reminder_promise

    if unbacked_reminder_promise(ctx.full_response, ctx.response_diagnostics):
        ctx.response_diagnostics["reminder_promise_unbacked"] = True
    from app.services.persona_grounding import guard_reply

    if historical_answer:
        # The historical route checked subject, source and validity together.
        # Today's location verifier must not overwrite an accepted past place
        # with the Agent's current city, nor rewrite its fixed unknown fallback.
        # No unverified continuation text is appended to this checked answer.
        guarded, corrected = ctx.full_response, False
        ctx.response_diagnostics["historical_location_guard"] = (
            "source_and_validity_check"
        )
        ctx.response_diagnostics["temporal_context"]["validity"][
            "reply_guard"
        ] = "historical_source_check"
    else:
        guarded, corrected = await guard_reply(
            ctx.agent,
            ctx.full_response,
            question=ctx.user_message,
            user_location=ctx.location_context,
        )
    if corrected:
        ctx.replies = [guarded]
        ctx.full_response = guarded
        ctx.reply_emotion_pre = None
        ctx.response_diagnostics["persona_location_corrected"] = True
    if (
        not ctx.crisis_care_turn
        and not ctx.reply_is_fallback
        and not ctx.contradiction_inquiry
        and not historical_answer
    ):
        from app.services.time_domain.guard import guard_temporal_reply
        from app.services.memory.retrieval.context_selector import format_memory_time
        from app.services.schedule_domain.schedule import agent_day_evidence

        temporal_state = ctx.response_diagnostics.get("temporal_context", {})
        agent_evidence = ""
        agent_day_in_prompt = False
        if temporal_state.get("out_of_window_event_count") and not temporal_state.get("in_window_event_count"):
            target_date = temporal_state.get("requested_event_date")
            agent_day_in_prompt = (
                ctx.response_diagnostics.get("agent_routine", {}).get("status") == "injected"
                and target_date == ctx.turn_clock.now.date().isoformat()
            )
            try:
                agent_evidence = await agent_day_evidence(
                    ctx.agent_id,
                    routine_view=(ctx.ai_status or {}).get("routine") if isinstance(ctx.ai_status, dict) else None,
                    target_date=target_date,
                    today_schedule=ctx.schedule,
                )
            except Exception as exc:  # 证据只是补充, 读不到照常核验
                services.logger.warning("[TEMPORAL] agent evidence unavailable: %s", type(exc).__name__)
        temporal_checked = await guard_temporal_reply(
            " ".join(ctx.replies),
            question=ctx.user_message,
            evidence="\n".join(
                [
                    dated_dialogue(ctx.messages_dicts, max_chars=3000),
                    *[format_memory_time(m) for m in (ctx.classified_memories or [])],
                    *(ctx.time_memories or []),
                    *(ctx.l3_memories or []),
                    # TIME08 全量扫描算出的提及日子也是证据, 不能被 top-k 检索的缺口否掉
                    getattr(ctx, "temporal_computation", "") or "",
                ]
            ),
            diagnostics=ctx.response_diagnostics,
            agent_evidence=agent_evidence,
            agent_day_in_prompt=agent_day_in_prompt,
        )
        if temporal_checked != " ".join(ctx.replies):
            ctx.replies = [temporal_checked]
            ctx.reply_emotion_pre = None
    computation = ctx.response_diagnostics.get("temporal_context", {}).get("computation")
    if isinstance(computation, dict) and computation.get("status") == "computed":
        from app.services.time_domain.compute import check_reply

        computation["reply_check"] = check_reply(computation, " ".join(ctx.replies or []))
    if (
        ctx.followup_policy is not None
        and not ctx.crisis_care_turn
        and not ctx.reply_is_fallback
        and not ctx.contradiction_inquiry
    ):
        ctx.replies, suppressed = guard_optional_questions(
            ctx.replies, ctx.followup_policy
        )
        from app.services.time_domain.followup_decision import guard_reply_followups

        before_followup_guard = list(ctx.replies)
        ctx.replies, followup_decision = await guard_reply_followups(
            ctx.replies,
            user_id=ctx.user_id,
            workspace_id=ctx.workspace_id,
            now=ctx.turn_clock.now,
            current_user_message=ctx.user_message,
        )
        suppressed += followup_decision["suppressed_count"]
        if ctx.replies != before_followup_guard:
            # Emotion/sticker must follow the text actually sent.
            ctx.reply_emotion_pre = None
        ctx.response_diagnostics["temporal_context"][
            "suppressed_question_count"
        ] = suppressed
        ctx.response_diagnostics["temporal_context"][
            "followup_decision"
        ] = followup_decision
    if not historical_answer:
        repetition_review.drop_restated(ctx)
        await semantic_repetition.apply(ctx)
    ctx.full_response = " ".join(ctx.replies)
    if ctx.reply_emotion_pre is not None:
        reply_emotion = ctx.reply_emotion_pre
    else:
        reply_emotion = await services._ai_reply_emotion(ctx.full_response)
    if reply_emotion.get("emotion"):
        services.logger.info(
            f"[REPLY-EMO] emotion={reply_emotion['emotion']} intensity={reply_emotion.get('intensity', 0)}",
            extra={
                "event": services.EVT_REPLY_EMOTION,
                "ai_emotion": reply_emotion["emotion"],
                "intensity": reply_emotion.get("intensity", 0),
                "reply_text_len": len(ctx.full_response),
            },
        )
    ctx.emitted_replies: list[dict] = []
    ctx.prepared_voice = None
    from app.services.speech_output.policy import VoiceContext, should_generate_voice

    client_supports_voice = bool((ctx.reply_context or {}).get("client_supports_voice"))
    elapsed_for_voice = services.actual_delay_seconds(ctx.reply_context)
    if elapsed_for_voice is not None and elapsed_for_voice >= 60:
        voice_context = VoiceContext.SYSTEM
    else:
        voice_context = VoiceContext.NORMAL_CHAT
    if not ctx.reply_is_fallback and await should_generate_voice(
        context=voice_context,
        client_supports_voice=client_supports_voice,
        agent_id=ctx.agent_id,
    ):
        try:
            from app.services.speech_output.delivery import prepare_voice_output

            ctx.prepared_voice = await prepare_voice_output(
                text=ctx.full_response,
                user_id=ctx.user_id,
                agent=ctx.agent,
                conversation_id=ctx.conversation_id,
                source="chat",
                emotion=reply_emotion.get("emotion"),
                intensity=reply_emotion.get("intensity"),
            )
        except Exception as voice_error:
            services.logger.warning(
                "[TTS] chat synthesis failed; falling back to text: %s",
                type(voice_error).__name__,
            )
    if ctx.prepared_voice is not None:
        # Synthesis can take several seconds. A correction, including a
        # spoken turn on the same conversation, supersedes an unsent answer.
        from app.services.chat.reply_post_process import (
            TurnSuperseded, _reply_decoration_signal, has_newer_user_message,
        )

        if ctx.reply_index_offset == 0 and await has_newer_user_message(
            ctx.conversation_id, ctx.covered_until_user_ts,
        ):
            raise TurnSuperseded()  # graph cleanup discards the unbound audio
        ctx.voice_data: dict = {
            "text": ctx.prepared_voice.transcript,
            "index": ctx.reply_index_offset,
            "display_mode": "voice",
            "attachments": [ctx.prepared_voice.metadata],
        }
        label, intensity = _reply_decoration_signal(reply_emotion)
        if label:
            ctx.voice_data["ai_emotion"] = label
            ctx.voice_data["emotion_intensity"] = intensity
        ctx.emitted_replies.append(ctx.voice_data)
    else:
        async for evt in services._emit_replies(
            ctx.replies,
            reply_context=ctx.reply_context,
            reply_index_offset=ctx.reply_index_offset,
            sub_intent_mode=ctx.sub_intent_mode,
            agent=ctx.agent,
            user_message=ctx.user_message,
            delay_reply_fn=services._delay_explanation_reply,
            fallback_fn=services._intent_llm_reply,
            emitted_replies=ctx.emitted_replies,
            reply_emotion=reply_emotion,
            reply_is_fallback=ctx.reply_is_fallback,
            conversation_id=ctx.conversation_id,
            persona_checked=True,
            covered_until_user_ts=ctx.covered_until_user_ts,
        ):
            yield evt
    yield ctx.completed("normalize_reply")


async def persist_reply(ctx):
    services = ctx.services
    if ctx.emitted_replies and ctx.covered_until_user_ts is not None:
        first = ctx.emitted_replies[0]
        if isinstance(first, dict):
            first.setdefault(
                "covered_until_user_ts", ctx.covered_until_user_ts.isoformat()
            )
    if ctx.emitted_replies:
        first = ctx.emitted_replies[0]
        if isinstance(first, dict):
            first.setdefault("response_diagnostics", ctx.response_diagnostics)
        else:
            ctx.emitted_replies[0] = {
                "text": str(first),
                "response_diagnostics": ctx.response_diagnostics,
            }
        prompt_render_traces = services.snapshot_prompt_render_traces()
        if prompt_render_traces:
            first = ctx.emitted_replies[0]
            if isinstance(first, dict):
                first.setdefault("prompt_render_traces", prompt_render_traces)
            else:
                ctx.emitted_replies[0] = {
                    "text": str(first),
                    "prompt_render_traces": prompt_render_traces,
                }
        from app.services.memory.retrieval.trace import (
            build_retrieval_quality_analysis,
            snapshot_retrieval_traces,
        )

        retrieval_traces = snapshot_retrieval_traces()
        if retrieval_traces:
            retrieval_analysis = build_retrieval_quality_analysis(
                retrieval_traces,
                assistant_reply=ctx.full_response,
                user_message=ctx.user_message,
            )
            first = ctx.emitted_replies[0]
            if isinstance(first, dict):
                first.setdefault("memory_retrievals", retrieval_traces)
                if retrieval_analysis:
                    first.setdefault("memory_retrieval_analysis", retrieval_analysis)
            else:
                ctx.emitted_replies[0] = {
                    "text": str(first),
                    "memory_retrievals": retrieval_traces,
                }
                if retrieval_analysis:
                    ctx.emitted_replies[0]["memory_retrieval_analysis"] = (
                        retrieval_analysis
                    )
    ctx.first_assistant_message_id = await ctx.save_replies(
        ctx.conversation_id,
        ctx.emitted_replies,
        trace_id=ctx.tracer.trace_id if ctx.tracer.is_active else None,
        turn_user_message_ids=list(ctx.current_turn_ids),
        achievement_turn_id=ctx.current_achievement_turn_id,
        achievement_turn_final=ctx.achievement_turn_final
        and (not ctx.pending_sub_fragments),
    )
    if ctx.offering_context and (not ctx.sub_intent_mode):
        try:
            from app.services import offerings as offerings_svc

            await offerings_svc.mark_offering_received(
                offering_id=str(ctx.offering_context["offering_id"]),
                user_id=ctx.user_id,
                conversation_id=ctx.conversation_id,
            )
        except Exception:
            services.logger.exception("offering receive mark failed")
    if ctx.prepared_voice is not None:
        if ctx.first_assistant_message_id:
            from app.services.relationship.ai_mood import save_ai_mood

            await save_ai_mood(
                ctx.conversation_id, ctx.voice_data.get("ai_emotion"),
                ctx.voice_data.get("emotion_intensity", 0),
            )
            try:
                from app.services.speech_output.delivery import (
                    bind_prepared_voice_output,
                )

                await bind_prepared_voice_output(
                    ctx.prepared_voice, message_id=ctx.first_assistant_message_id
                )
                ctx.voice_attachment_bound = True
                ctx.voice_data = ctx.emitted_replies[0]
                ctx.voice_data["assistant_message_id"] = ctx.first_assistant_message_id
                public_voice_data = {
                    key: ctx.voice_data[key]
                    for key in (
                        "text",
                        "index",
                        "display_mode",
                        "attachments",
                        "assistant_message_id",
                        "ai_emotion",
                        "emotion_intensity",
                    )
                    if key in ctx.voice_data
                }
                yield {"event": "reply", "data": services.json.dumps(public_voice_data)}
            except Exception as voice_bind_error:
                services.logger.warning(
                    "[TTS] chat attachment bind failed; falling back to text: %s",
                    type(voice_bind_error).__name__,
                )
                from app.services.speech_output.delivery import (
                    discard_prepared_voice_output,
                )

                await discard_prepared_voice_output(ctx.prepared_voice)
                await services.db.execute_raw(
                    "\n                        UPDATE messages\n                        SET metadata = COALESCE(metadata, '{}'::jsonb)\n                            - 'attachments' - 'display_mode'\n                        WHERE id = $1\n                        ",
                    ctx.first_assistant_message_id,
                )
                yield {
                    "event": "reply",
                    "data": services.json.dumps(
                        {
                            "text": ctx.prepared_voice.transcript,
                            "index": ctx.reply_index_offset,
                            "assistant_message_id": ctx.first_assistant_message_id,
                        }
                    ),
                }
        else:
            from app.services.speech_output.delivery import (
                discard_prepared_voice_output,
            )

            await discard_prepared_voice_output(ctx.prepared_voice)
            yield {
                "event": "reply",
                "data": services.json.dumps(
                    {
                        "text": ctx.prepared_voice.transcript,
                        "index": ctx.reply_index_offset,
                    }
                ),
            }
    services.logger.info(
        f"[REPLY-EMIT] n={len(ctx.emitted_replies)} sub_intent_mode={ctx.sub_intent_mode}",
        extra={
            "event": services.EVT_REPLY_EMITTED,
            "n_replies": len(ctx.emitted_replies),
            "sub_intent_mode": ctx.sub_intent_mode,
            "is_fallback": ctx.reply_is_fallback,
        },
    )
    sentence_bubble_count = sum(
        (1 for r in ctx.emitted_replies if not r.get("delay_explanation"))
    )
    if sentence_bubble_count > 0:
        services._fire_background(
            services.save_last_reply_count(
                ctx.conversation_id, ctx.reply_index_offset + sentence_bubble_count
            )
        )
    yield ctx.completed("persist_reply")
