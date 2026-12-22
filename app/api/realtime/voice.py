"""Bidirectional voice calls over a dedicated websocket.

Text chat stays on ``/ws/{conversation_id}``. This endpoint proxies PCM16 to
DashScope's Qwen-Omni realtime model. Server VAD finds the end of each turn;
the bridge fetches memories, then asks for the reply (bridge.py).

Client handshake matches text chat: subprotocols ``companion.chat.v1`` and
``companion.ticket.<ticket>``. Audio is mono little-endian PCM16 at the
sample rate in the ``ready`` event (24 kHz). Send binary frames, or JSON
``{"type":"audio.append","audio":"<base64>"}``.

Other client events: ``interrupt``, ``greet``, ``ping``.
Server events: ``ready``, ``speech.started``, ``speech.stopped``,
``transcript.user``, ``transcript.assistant``, ``audio.delta``, ``audio.done``,
``response.started``, ``response.done``, ``interrupted``, ``warning``,
``error``, ``session.expiring``, ``pong``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from app.config import settings
from app.db import db
from app.redis_client import is_redis_healthy
from app.services.interaction.boundary import get_patience, get_patience_zone
from app.services.mbti import get_mbti
from app.services.realtime_voice.billing import tokens_by_model
from app.services.realtime_voice.bridge import MemoryResult, VoiceBridge
from app.services.realtime_voice.context import load_call_context
from app.services.realtime_voice.dialogue_sync import DialogueSync
from app.services.realtime_voice.feature_gate import is_voice_call_enabled
from app.services.realtime_voice.instructions import (
    clock_line,
    is_small_talk,
    memory_lines,
    spoken_key,
    turn_voice_hint,
)
from app.services.realtime_voice.lock import (
    acquire_call,
    draining,
    refresh_call,
    release_call,
)
from app.services.realtime_voice.persist import (
    CallMemoryBuffer,
    save_assistant_transcript,
    save_user_transcript,
    schedule_user_present,
)
from app.services.realtime_voice.protocol import SAMPLE_RATE
from app.services.realtime_voice.provider import (
    RealtimeSetupError,
    RealtimeSocket,
    configure_session,
    connect_realtime,
    realtime_url,
)
from app.services.realtime_voice.turn_state import TurnState
from app.services.runtime.ws_auth import (
    CHAT_PROTOCOL,
    SocketPrincipal,
    TicketInvalid,
    TicketUnavailable,
    consume_ticket,
    offered_ticket,
    origin_allowed,
)
from app.services.speech_output.client import SpeechSynthesisError
from app.services.speech_output.style import build_call_delivery_hint
from app.services.speech_output.voices import (
    get_agent_tts_settings,
    resolve_agent_tts_model,
)
from app.services.style import expression_quadrant

logger = logging.getLogger(__name__)

router = APIRouter(tags=["realtime-voice"])

# Max call duration: 28 minutes
_MAX_CALL_SECONDS = 28 * 60
# Only finish VAD segments observed before client disconnect. Keep this
# plus the bounded DB drain within the cross-worker marker lifetime.
_FINAL_ASR_WAIT_S = 0.35
# Warn client 60s before forced disconnect
_EXPIRY_WARNING_SECONDS = 60
# Idle timeout: close if no audio or event for this long
_IDLE_TIMEOUT_SECONDS = 120
_DESKTOP_CHECK_SECONDS = 3


async def _desktop_access(principal: SocketPrincipal, conversation_id: str, *, verify_owner: bool) -> bool:
    """An unexpired ticket alone must not survive revocation on the phone."""
    from app.services.desktop_login import desktop_session_active

    if not principal.desktop_id or principal.expires_at <= time.time():
        return False
    try:
        async with asyncio.timeout(2):
            return await desktop_session_active(
                principal.user_id, principal.desktop_id, conversation_id, verify_owner=verify_owner,
            )
    except Exception:  # noqa: BLE001 - desktop authorization check unavailable
        logger.warning("[realtime-voice] desktop authorization check unavailable")
        return False


@dataclass(frozen=True)
class _AdminCall:
    principal: SocketPrincipal
    target: dict

    async def current(self) -> bool:
        return self.target == await _admin_scope(self.principal, self.target["conversation_id"])


async def _admin_scope(principal: SocketPrincipal, conversation_id: str) -> dict | None:
    """Keep the admin voice exception bound to this user's live SQL ownership."""
    from app.services.desktop_login import admin_voice_target

    try:
        async with asyncio.timeout(2):
            scope = await admin_voice_target(principal.user_id, conversation_id)
        return scope if principal.expires_at > time.time() else None
    except Exception:  # noqa: BLE001 - a failed scope check must close the privileged call
        logger.warning("[realtime-voice] admin authorization check unavailable")
        return None


@router.websocket("/ws/voice/{conversation_id}")
async def voice_websocket(websocket: WebSocket, conversation_id: str):
    # --- Pre-accept checks ---
    if not is_redis_healthy():
        await websocket.close(code=1011, reason="redis_unavailable")
        return
    try:
        ticket = offered_ticket(websocket.scope.get("subprotocols", []))
        if not origin_allowed(websocket.headers.get("origin")):
            raise TicketInvalid()
        principal = await consume_ticket(ticket, conversation_id, "voice")
    except TicketInvalid:
        await websocket.close(code=4401, reason="authentication_required")
        return
    except TicketUnavailable:
        await websocket.close(code=1011, reason="authentication_unavailable")
        return

    desktop = principal if getattr(principal, "desktop_id", None) else None
    if desktop and not await _desktop_access(desktop, conversation_id, verify_owner=True):
        await websocket.close(code=4401, reason="desktop_authorization_ended")
        return
    platform = _client_platform(websocket, desktop=bool(desktop))
    conv = await db.conversation.find_unique(
        where={"id": conversation_id},
        include={"agent": True},
    )
    if not conv or conv.isDeleted or not conv.agent:
        await websocket.close(code=4004, reason="conversation_not_found")
        return
    if principal.user_id != conv.userId or conv.agent.userId != conv.userId:
        await websocket.close(code=4403, reason="conversation_access_denied")
        return
    if conv.agent.status == "provisioning":
        await websocket.close(code=1013, reason="agent_initializing")
        return
    try:
        patience = await get_patience(str(conv.agent.id), conv.userId)
    except Exception:  # noqa: BLE001 - patience lookup failed
        logger.warning("[realtime-voice] patience lookup failed")
        await websocket.close(code=1011, reason="patience_unavailable")
        return
    if get_patience_zone(patience) == "blocked":
        await websocket.close(code=4403, reason="agent_unavailable")
        return
    if principal.expires_at <= time.time():
        await websocket.close(code=4401, reason="session_expired")
        return
    if not await _accounts_current(principal, conv.userId):
        await websocket.close(code=4401, reason="authentication_required")
        return
    from app.services.identity import realname
    if await realname.chat_block_reason(principal.user_id, role=None if desktop else principal.role):
        await websocket.close(code=4403, reason="realname_required")
        return
    from app.services.authenticity import chat_block
    if await chat_block.is_blocked(conv.userId, role=principal.role):
        await websocket.close(code=4403, reason="ai_relay_blocked")
        return
    # Only a current admin calling their own active companion may bypass the
    # ordinary switch. Text takeover and the request's platform grant no access.
    admin = None
    if not desktop and principal.role == "admin":
        target = await _admin_scope(principal, conversation_id)
        if (not target or target["agent_id"] != conv.agent.id
                or target["workspace_id"] != getattr(conv, "workspaceId", None)):
            await websocket.close(code=4403, reason="conversation_access_denied")
            return
        admin = _AdminCall(principal, target)
    elif not desktop and not await is_voice_call_enabled():
        await websocket.close(code=4403, reason="voice_call_disabled")
        return

    # --- Accept ---
    await websocket.accept(subprotocol=CHAT_PROTOCOL)
    if not settings.dashscope_api_key.strip():
        await _fail(websocket, "not_configured", "实时语音未配置，服务端需要 DASHSCOPE_API_KEY")
        return

    # --- Acquire per-conversation call lock ---
    try:
        token = await acquire_call(conversation_id)
    except Exception:  # noqa: BLE001 - call lock unavailable
        logger.warning("[realtime-voice] call lock unavailable")
        await _fail(websocket, "unavailable", "实时语音暂时不可用")
        return
    if token is None:
        await _fail(websocket, "busy", "这个会话已经有一通语音通话")
        return

    bridge: VoiceBridge | None = None
    memory = CallMemoryBuffer(
        user_id=conv.userId, workspace_id=getattr(conv, "workspaceId", None),
        conversation_id=conversation_id, agent_id=str(conv.agent.id),
        conversation_generation=getattr(conv, "executionGeneration", None),
    )
    model = ""
    try:
        logger.info(
            "[realtime-voice] call starting conv=%s user=%s agent=%s platform=%s",
            conversation_id[:8], conv.userId[:8], str(conv.agent.id)[:8], platform,
        )
        # Pin the same model, speaker and expression settings as a voice
        # message, once for the entire call, including tool continuations.
        try:
            model = await resolve_agent_tts_model()
            profile = await get_agent_tts_settings(str(conv.agent.id))
            delivery = {
                "instruction": profile.instruction, "rate": profile.rate,
                "enabled": profile.auto_emotion, "scale": profile.emotion_scale,
            }
            voice_hint = build_call_delivery_hint(**delivery)
            turn_hint = build_call_delivery_hint(**delivery, compact=True)
        except LookupError:
            await _fail(websocket, "not_configured", "音色库没有可用音色")
            return
        except (SpeechSynthesisError, ValueError):
            logger.warning("[realtime-voice] incompatible model or voice settings")
            await _fail(websocket, "not_configured", "实时语音模型或音色配置不可用")
            return
        voice = profile.voice_id
        sync = DialogueSync(
            conversation_id, conv.userId, str(conv.agent.id), getattr(conv, "workspaceId", None),
            generation=getattr(conv, "executionGeneration", None),
        )
        turn_state = TurnState(
            conversation_id=conversation_id,
            agent_id=str(conv.agent.id),
            user_id=conv.userId,
            auto_emotion=profile.auto_emotion,
            emotion_scale=profile.emotion_scale,
        )
        persona, instructions, history, greet_cue = await load_call_context(
            sync=sync,
            turn_state=turn_state,
            agent=conv.agent,
            user_id=conv.userId,
            workspace_id=getattr(conv, "workspaceId", None),
            conversation_id=conversation_id,
            voice_hint=voice_hint,
            auto_emotion=turn_state.enabled,
        )
        if turn_state.blocked.is_set():
            await _fail(websocket, "agent_unavailable", "当前无法继续通话。")
            return
        logger.info("[realtime-voice] using agent voice model=%s", model)

        async with connect_realtime(realtime_url(model), settings.dashscope_api_key.strip()) as raw:
            sock = RealtimeSocket(raw)
            await configure_session(
                sock,
                instructions=instructions,
                voice=voice,
                history=history,
                silence_duration_ms=settings.dashscope_realtime_silence_ms,
                vad_threshold=settings.dashscope_realtime_vad_threshold,
                temperature=settings.dashscope_realtime_temperature,
            )
            if desktop and not await _desktop_access(desktop, conversation_id, verify_owner=True):
                await _fail(websocket, "desktop_authorization_ended", "请用伴生 App 重新扫码授权")
                return
            if admin and not await admin.current():
                await _fail(websocket, "voice_authorization_ended", "语音授权已失效，请重新登录")
                return
            from app.services.realtime_voice.call_stats import CallStats
            stats = CallStats(
                platform=platform, model=model,
                vad_threshold=settings.dashscope_realtime_vad_threshold,
                silence_ms=settings.dashscope_realtime_silence_ms,
            )
            stats.ensure_continuity()
            style_status = getattr(sync, "style_status", None)
            if style_status in ("loaded", "disabled", "degraded"):
                stats.continuity("persona_" + style_status)
            if style_status == "loaded":
                turn_state.quadrant = expression_quadrant(get_mbti(conv.agent))
            habit_count = getattr(sync, "habit_count", None)
            if habit_count is not None:
                stats.continuity("habit_lines", habit_count)
            voice_segments = sync.channels.count("realtime_voice")
            stats.continuity("history_voice", voice_segments)
            stats.continuity("history_text", len(sync.channels) - voice_segments)
            memory.stats = stats
            bridge = _bridge(
                sync=sync,
                turn_state=turn_state,
                memory=memory,
                sock=sock,
                websocket=websocket,
                conversation_id=conversation_id,
                user_id=conv.userId,
                workspace_id=getattr(conv, "workspaceId", None),
                model=model,
                instructions=instructions,
                greet_cue=greet_cue,
                voice_hint=turn_hint,
                output_volume=profile.volume,
                initial_topic=_recent_topic(history),
                earlier_replies=[t["text"] for t in history if t["role"] == "assistant"],
                stats=stats,
            )
            await websocket.send_json({
                "type": "ready",
                "sample_rate": SAMPLE_RATE,
                "encoding": "pcm16",
                "channels": 1,
                "voice": voice,
                "model": model,
                "agent_name": persona.name,
            })
            schedule_user_present(conversation_id)
            await _run_pumps(
                websocket=websocket,
                sock=sock,
                bridge=bridge,
                conversation_id=conversation_id,
                token=token,
                desktop=desktop,
                admin=admin,
                blocked=turn_state.blocked,
            )
    except RealtimeSetupError as exc:
        logger.warning("[realtime-voice] setup failed: %s", exc)
        await _fail(websocket, "provider_unavailable", "实时语音暂时连不上")
    except Exception:
        logger.warning("[realtime-voice] call failed", exc_info=True)
        await _fail(websocket, "provider_unavailable", "实时语音中断了")
    finally:
        try:
            if bridge is not None:
                n_pairs = len(bridge.transcript_pairs)
                logger.info(
                    "[realtime-voice] call ended conv=%s transcript_pairs=%d mic %s",
                    conversation_id[:8], n_pairs, bridge.mic_summary,
                )
                await bridge.aclose()
                await _record_call_usage(
                    bridge.usage,
                    model=model,
                    conversation_id=conversation_id,
                    agent_id=str(conv.agent.id),
                    user_id=conv.userId,
                )
                from app.services.realtime_voice.call_stats import (
                    persist as persist_call_stats,
                )
                await persist_call_stats(
                    bridge.stats, bridge.stats_summary,
                    user_id=conv.userId, workspace_id=getattr(conv, "workspaceId", None),
                    conversation_id=conversation_id, agent_id=str(conv.agent.id),
                )
        finally:
            try:
                memory.finish()
            except Exception:
                logger.warning("[realtime-voice] memory flush scheduling failed", exc_info=True)
            try:
                await release_call(conversation_id, token)
            except Exception:  # noqa: BLE001 - lease expiry remains the fallback
                logger.warning("[realtime-voice] call lock release failed")


async def _record_call_usage(
    usage: dict[str, int],
    *,
    model: str,
    conversation_id: str,
    agent_id: str,
    user_id: str,
) -> None:
    """One llm_usage row per call; text and audio tokens priced separately."""
    if not usage.get("responses"):
        return
    from app.services.llm.usage_repo import persist_usage

    input_tokens = usage["input_text"] + usage["input_audio"]
    output_tokens = usage["output_text"] + usage["output_audio"]
    summary = {
        "tokens_by_model": tokens_by_model(model, usage),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": 0,
        "call_count": usage["responses"],
        "web_search_calls": 0,
        "latency_ms_total": 0,
        "latency_count": 0,
        "failure_count": 0,
        "fallback_count": 0,
        "circuit_open_count": 0,
    }
    logger.info(
        "[realtime-voice] usage conv=%s responses=%d input_text=%d input_audio=%d"
        " output_text=%d output_audio=%d",
        conversation_id[:8], usage["responses"], usage["input_text"],
        usage["input_audio"], usage["output_text"], usage["output_audio"],
    )
    try:
        await persist_usage(
            summary=summary,
            conversation_id=conversation_id,
            agent_id=agent_id,
            user_id=user_id,
            trace_id=None,
            scope="realtime_voice",
        )
    except Exception:
        logger.warning("[realtime-voice] usage metering failed", exc_info=True)


# ---------------------------------------------------------------------------
# Bridge factory
# ---------------------------------------------------------------------------

def _client_platform(websocket, *, desktop: bool = False) -> str:
    """The app sends ?platform=android|ios; older builds send nothing."""
    params = getattr(websocket, "query_params", None) or {}
    value = str(params.get("platform") or "").strip().lower()
    if desktop:
        return value if value in {"macos", "windows"} else "desktop"
    return value if value in {"android", "ios"} else "unknown"


_SHORT_FOLLOW_UP_CHARS = 8
_FOLLOW_UP_CONTEXT_CHARS = 60


def _recent_topic(history: list[dict[str, str]]) -> str:
    """Take the latest exchange, not an earlier session recap or call greeting."""
    lines = []
    for item in reversed(history):
        text = item.get("text", "").strip()
        if item.get("role") not in {"user", "assistant"} or not spoken_key(text) or is_small_talk(text):
            continue
        lines.append(text[-(_FOLLOW_UP_CONTEXT_CHARS // 2):])
        if len(lines) == 2 or item["role"] == "user":
            break
    return " ".join(reversed(lines))


def _bridge(
    *,
    sock,
    websocket,
    conversation_id,
    user_id,
    workspace_id,
    model,
    instructions: str | None = None,
    greet_cue: str | None = None,
    voice_hint: str = "",
    output_volume: int = 50,
    initial_topic: str = "",
    memory: CallMemoryBuffer | None = None,
    sync: DialogueSync | None = None,
    turn_state: TurnState | None = None,
    earlier_replies: list[str] | None = None,
    stats=None,
) -> VoiceBridge:
    from app.services.realtime_voice.call_stats import CallStats

    stats = stats or CallStats()

    async def retrieve(text: str, previous: str | None) -> MemoryResult:
        from app.services.memory.retrieval.hybrid import hybrid_retrieve
        from app.services.memory.retrieval.live_check import keep_live_memories

        # Short follow-ups ("那后来呢") name nothing; borrow the topic from
        # the agent's last line for the embedding, keep the user's words for
        # time parsing.
        enhanced = None
        key = spoken_key(text)
        if (previous and len(key) <= _SHORT_FOLLOW_UP_CHARS and key.startswith((
            "那", "这", "他", "她", "它", "然后", "后来", "刚才", "刚刚", "接着", "继续",
            "怎么", "为什么", "哪个", "你觉得", "你说呢", "说到哪", "还有呢", "再说说",
        ))):
            enhanced = f"{previous[-_FOLLOW_UP_CONTEXT_CHARS:]} {text}"
        found = await hybrid_retrieve(
            text,
            user_id,
            workspace_id=workspace_id,
            token_budget=500,
            enhanced_query=enhanced,
        )
        memories = found.get("memories") if isinstance(found, dict) else None
        live = await keep_live_memories(
            memories if isinstance(memories, list) else [], user_id=user_id, workspace_id=workspace_id,
        )
        entries = memory_lines(live)
        candidates = list(found.get("candidate_ids") or []) if isinstance(found, dict) else []
        stats.retrieval_result(candidates=len(candidates), selected=len(entries))
        return MemoryResult(entries, candidates)

    def record_usage(event_id: str, selected_ids: list[str], candidate_ids: list[str]) -> None:
        from app.services.chat.memory_usage import submit_memory_usage

        submit_memory_usage(
            event_id=event_id, user_id=user_id, workspace_id=workspace_id,
            selected_ids=selected_ids, candidate_ids=candidate_ids,
        )

    async def save_user(text: str) -> str | None:
        message_id = await save_user_transcript(
            conversation_id=conversation_id,
            user_id=user_id,
            workspace_id=workspace_id,
            model=model,
            text=text,
            **({"spoken_at": sync.spoken_at, "conversation_generation": sync.generation,
                "agent_id": sync.agent_id} if sync else {}),
        )
        if memory is not None:
            memory.record(message_id, user=True)
        return message_id

    async def save_assistant(text: str, user_message_id: str | None, interrupted: bool) -> str | None:
        message_id = await save_assistant_transcript(
            conversation_id=conversation_id,
            user_id=user_id,
            workspace_id=workspace_id,
            model=model,
            text=text,
            **({"spoken_at": sync.spoken_at, "conversation_generation": sync.generation,
                "agent_id": sync.agent_id} if sync else {}),
            user_message_id=user_message_id,
            interrupted=interrupted,
        )
        if memory is not None and not interrupted:
            memory.record(message_id, user=False)
        return message_id

    return VoiceBridge(
        send_provider=sock.send_event,
        sync=sync,
        turn_state=turn_state,
        send_client=websocket.send_json,
        retrieve_memories=retrieve,
        record_usage=record_usage,
        save_user_line=save_user,
        save_assistant_line=save_assistant,
        retrieval_timeout_s=settings.dashscope_realtime_retrieval_timeout_s,
        memory_wait_s=settings.dashscope_realtime_memory_wait_s,
        instructions=instructions,
        greet_cue=greet_cue,
        earlier_replies=earlier_replies,
        clock_line=clock_line,
        voice_hint=(lambda: voice_hint) if voice_hint else turn_voice_hint,
        output_volume=output_volume,
        initial_topic=initial_topic,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Pump loop
# ---------------------------------------------------------------------------

async def _run_pumps(
    *, websocket, sock, bridge, conversation_id: str, token: str,
    desktop: SocketPrincipal | None = None,
    admin: _AdminCall | None = None,
    blocked: asyncio.Event | None = None,
) -> None:
    """Run client, provider, refresh and idle-timeout pumps concurrently."""

    last_activity = time.monotonic()
    client_left = False

    async def pump_client():
        nonlocal last_activity, client_left
        try:
            while True:
                message = await websocket.receive()
                last_activity = time.monotonic()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data is not None:
                    await bridge.feed_audio(data)
                    continue
                text = message.get("text")
                if isinstance(text, str):
                    await bridge.feed_client_text(text)
        except WebSocketDisconnect:
            pass
        client_left = True
        bridge.begin_close()

    async def pump_provider():
        nonlocal last_activity
        async for event in sock:
            last_activity = time.monotonic()
            if client_left:
                # Continue receiving only the final text of existing input.
                # Do not dispatch new speech, tools or client broadcasts.
                if not bridge.capture_close_final(event):
                    return
                await asyncio.sleep(0)
                continue
            await bridge.feed_provider_event(event)

    async def refresh():
        while True:
            await asyncio.sleep(10)
            if not await refresh_call(conversation_id, token):
                await _send(websocket, {"type": "error", "code": "call_lock_lost"})
                return

    async def pump_dialogue():
        while True:
            await bridge.sync_dialogue()
            await asyncio.sleep(1.5)

    async def idle_watchdog():
        """Close if no activity for _IDLE_TIMEOUT_SECONDS."""
        while True:
            await asyncio.sleep(15)
            if time.monotonic() - last_activity > _IDLE_TIMEOUT_SECONDS:
                await _send(websocket, {
                    "type": "warning",
                    "message": "通话因长时间无活动自动结束",
                })
                return

    async def watch_admin(grant: _AdminCall):
        while True:
            await asyncio.sleep(min(_DESKTOP_CHECK_SECONDS, max(0, grant.principal.expires_at - time.time())))
            if not await grant.current():
                return

    async def watch_desktop(grant: SocketPrincipal):
        checks = 0
        while True:
            await asyncio.sleep(min(_DESKTOP_CHECK_SECONDS, max(0, grant.expires_at - time.time())))
            checks += 1
            if not await _desktop_access(grant, conversation_id, verify_owner=checks % 10 == 0):
                return

    max_seconds = min(
        settings.dashscope_realtime_max_seconds,
        _MAX_CALL_SECONDS,
    )

    stalled = asyncio.create_task(bridge.provider_stalled.wait())
    client = asyncio.create_task(pump_client())
    provider = asyncio.create_task(pump_provider())
    tasks = {
        client,
        provider,
        asyncio.create_task(refresh()),
        asyncio.create_task(idle_watchdog()),
        asyncio.create_task(pump_dialogue()),
        stalled,
    }
    authorization = None
    if desktop:
        authorization = asyncio.create_task(watch_desktop(desktop))
    elif admin:
        authorization = asyncio.create_task(watch_admin(admin))
    if authorization:
        tasks.add(authorization)
    unavailable = asyncio.create_task(blocked.wait()) if blocked is not None else None
    if unavailable:
        tasks.add(unavailable)
    done = set()
    try:
        done, _ = await asyncio.wait(tasks, timeout=max_seconds, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Freeze estimated playback at disconnect, not after provider cleanup.
        # A committed user turn still belongs to this conversation.
        bridge.begin_close()
        async with draining(conversation_id, token):
            try:
                if client_left and done == {client} and bridge.awaiting_final:
                    # A revoked lease or desktop authorization also ends the grace period.
                    await asyncio.wait(tasks - {client}, timeout=_FINAL_ASR_WAIT_S,
                                       return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await bridge.aclose()
    if authorization in done:
        if desktop:
            await _send(websocket, {"type": "error", "code": "desktop_authorization_ended"})
        else:
            await _send(websocket, {"type": "error", "code": "voice_authorization_ended",
                                    "message": "语音授权已失效，请重新登录"})
    elif unavailable in done:
        await _send(websocket, {
            "type": "error", "code": "agent_unavailable", "message": "当前无法继续通话。",
        })
    elif stalled in done:
        await _send(websocket, {
            "type": "error", "code": "voice_stream_stalled",
            "message": "语音连接中断了，请重新拨打",
        })
    elif not done:
        await _send(websocket, {"type": "session.expiring"})
    for task in done:
        if task.cancelled():
            continue
        exc = task.exception()
        if exc is not None:
            logger.warning("[realtime-voice] pump ended: %s", exc)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _accounts_current(principal, owner_id: str) -> bool:
    if principal.user_id != owner_id:
        return False
    try:
        owner = await db.user.find_unique(where={"id": owner_id})
    except Exception:  # noqa: BLE001 - failed SQL identity reads always refuse the call
        return False
    if (not owner or owner.status != "active" or owner.archivedAt is not None
            or getattr(owner, "deletionRequestedAt", None) is not None
            or getattr(owner, "deletionDueAt", None) is not None):
        return False
    if getattr(principal, "desktop_id", None):
        # A paired device is always an ordinary, conversation-scoped principal.
        return principal.role == "user" and owner.role in ("user", "admin")
    return owner.role == principal.role


async def _fail(websocket: WebSocket, code: str, message: str) -> None:
    await _send(websocket, {"type": "error", "code": code, "message": message})
    try:
        await websocket.close(code=1011)
    except RuntimeError:
        pass


async def _send(websocket: WebSocket, payload: dict) -> None:
    try:
        await websocket.send_json(payload)
    except RuntimeError:
        pass
