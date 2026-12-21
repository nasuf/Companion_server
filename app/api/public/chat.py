import json
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from prisma import Json
from sse_starlette.sse import EventSourceResponse

from app.api.deps import require_redis
from app.api.jwt_auth import require_user
from app.api.ownership import require_agent_owner_any_status, require_user_self
from app.db import db
from app.models.message import ChatRequest
from app.services.interaction.delayed_queue import enqueue_or_append_delayed
from app.services.relationship.emotion import quick_emotion_estimate
from app.services.interaction.reply_context import build_reply_timing_context
from app.services.interaction.user_turn_aggregation import (
    enqueue_planned_user_message,
    plan_user_message_aggregation,
)
from app.services.schedule_domain.schedule import generate_daily_schedule, get_cached_schedule, get_current_status
from app.services.mbti import get_mbti
from app.services.proactive import get_proactive_history
from app.services.proactive.sender import send_manual_or_triggered_proactive
from app.services.proactive.state import mark_user_replied_for_conversation
from app.services.runtime.tasks import fire_background
from app.services.workspace.workspaces import resolve_workspace_id
from app.services.runtime.chat_ingress_activation import sql_chat_ingress_enabled

router = APIRouter(prefix="/chat", tags=["chat"])


@router.get("/features")
async def chat_features(response: Response, user: Annotated[dict, Depends(require_user)]) -> dict:
    """Return effective eligibility. require_user refreshes the role from SQL on every read."""
    from app.services.realtime_voice.feature_gate import is_voice_call_enabled

    response.headers["Cache-Control"] = "no-store"
    role = user.get("role")
    enabled = role == "admin" or (role == "user" and await is_voice_call_enabled())
    return {"voice_call_enabled": enabled}


async def _empty_stream() -> AsyncGenerator[dict, None]:
    """空SSE流：用户消息已进入聚合窗口，暂无AI回复。"""
    yield {"event": "pending", "data": json.dumps({"status": "aggregating"})}
    yield {"event": "done", "data": json.dumps({"message_id": "pending"})}


async def _queued_stream(delay_seconds: float) -> AsyncGenerator[dict, None]:
    """SSE queue acknowledgement stream for delayed delivery."""
    if delay_seconds > 5:
        yield {"event": "delay", "data": json.dumps({"duration": delay_seconds})}
    yield {"event": "pending", "data": json.dumps({"status": "queued", "delay": delay_seconds})}
    yield {"event": "done", "data": json.dumps({"message_id": "queued"})}


async def _accepted_sql_stream(receipt) -> AsyncGenerator[dict, None]:
    from app.services.runtime.chat_entrypoint import accepted_chat_events

    for event in accepted_chat_events(receipt):
        yield {"event": event["type"], "data": json.dumps(event["data"])}
    # Close this SSE request. SQL execution/durable replies have their own owner.
    yield {"event": "done", "data": json.dumps({"message_id": receipt.message_id,
        "run_id": receipt.run_id, "acceptance_only": True})}


async def _persist_user_message(
    conversation_id: str,
    text: str,
    *,
    metadata: dict | None = None,
    workspace_id: str | None = None,
    user_id: str | None = None,
) -> str:
    saved = await db.message.create(
        data={
            "conversation": {"connect": {"id": conversation_id}},
            "role": "user",
            "content": text,
            **({"metadata": Json(metadata)} if metadata else {}),
        }
    )
    await mark_user_replied_for_conversation(conversation_id)
    # The message INSERT registers durable statistics in the same transaction.
    return saved.id



async def require_realname(user: dict) -> None:
    """实名门槛 (services/identity/realname.py); 403 detail 带缺的步骤供客户端跳转。"""
    from app.services.identity import realname

    reason = await realname.chat_block_reason(str(user.get("sub")), role=user.get("role"))
    if reason:
        raise HTTPException(status_code=403, detail={
            "reason": "realname_required", "step": reason,
            "message": "未满18周岁不能使用本服务" if reason == "minor_blocked" else "请先完成实名认证"})


@router.post("/{conversation_id}/ws-ticket", dependencies=[Depends(require_redis)])
async def websocket_ticket(conversation_id: str, request: Request, response: Response,
                           user: dict = Depends(require_user)):
    from app.services.runtime.ws_auth import (
        TicketInvalid, TicketRateLimited, TicketUnavailable, issue_ticket,
    )

    conv = await db.conversation.find_unique(where={"id": conversation_id}, include={"agent": True})
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if user.get("role") != "admin" and conv.userId != user.get("sub"):
        raise HTTPException(status_code=403, detail="Not your conversation")
    if conv.isDeleted:
        raise HTTPException(status_code=410, detail="Conversation deleted")
    if not conv.agent:
        raise HTTPException(status_code=404, detail="Conversation agent not found")
    if conv.agent.userId != conv.userId:
        raise HTTPException(status_code=403, detail="Conversation agent owner mismatch")
    if conv.agent.status == "provisioning":
        raise HTTPException(status_code=503, detail="AI 正在初始化中，请稍等...")
    await require_realname(user)
    try:
        result = await issue_ticket(conversation_id, user)
    except TicketInvalid:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from None
    except TicketRateLimited:
        raise HTTPException(status_code=429, detail="Too many connection attempts", headers={"Retry-After": "60"}) from None
    except TicketUnavailable:
        raise HTTPException(status_code=503, detail="Connection authentication unavailable") from None
    response.headers["Cache-Control"] = "no-store"
    from app.services.authenticity.signals import observe_network

    # Every chat (re)connection takes a ticket: the app's network is seen here.
    if user.get("role") != "admin":
        observe_network(str(user.get("sub")), request.headers,
                        request.client.host if request.client else None, source="ws_ticket")
    return result


@router.post("/{conversation_id}", dependencies=[Depends(require_redis)])
async def chat(conversation_id: str, data: ChatRequest, user: dict = Depends(require_user)):
    from app.services.interaction.reply_telemetry import utc_now

    received_at = utc_now()
    conv = await db.conversation.find_unique(
        where={"id": conversation_id},
        include={"agent": True},
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if user.get("role") != "admin" and conv.userId != user.get("sub"):
        raise HTTPException(status_code=403, detail="Not your conversation")
    if conv.isDeleted:
        raise HTTPException(status_code=410, detail="Conversation deleted")
    if not conv.agent:
        raise HTTPException(status_code=404, detail="Conversation agent not found")
    if conv.agent.userId != conv.userId:
        raise HTTPException(status_code=403, detail="Conversation agent owner mismatch")
    await require_realname(user)

    from app.services.authenticity.chat_block import ChatBlocked, require_not_blocked

    try:  # AI 代聊封禁: 在排队和调模型之前拦掉, 不花 token
        await require_not_blocked(str(user.get("sub")), role=user.get("role"))
    except ChatBlocked:
        raise HTTPException(status_code=403, detail={
            "reason": "ai_relay_blocked", "message": "检测到异常使用，已暂停服务"}) from None

    # 阻断: agent 还在初始化中（人生经历生成未完成）
    if conv.agent and conv.agent.status == "provisioning":
        raise HTTPException(
            status_code=503,
            detail="AI 正在初始化中，请稍等...",
        )

    user_id = conv.userId

    from app.services.admin_takeover.service import is_conversation_taken_over, record_takeover_user_message
    if await is_conversation_taken_over(conversation_id):
        from app.services.runtime.chat_ingress import ChatRequestConflict
        from app.services.runtime.chat_ingress_effects import ChatIngressQuotaBlocked, ChatIngressResourceInvalid
        from app.services.runtime.execution_scope import ExecutionScopeUnavailable
        try:
            saved = await record_takeover_user_message(
                conversation_id=conversation_id, user_id=user_id, text=data.message,
                metadata={"client_id": data.client_id, "component_card": data.component_card,
                          "attachments": data.attachments}, paid_confirmed=data.paid_confirmed,
            )
        except ChatIngressQuotaBlocked as error:
            raise HTTPException(429, detail={"code": "quota_blocked", **error.result}) from None
        except ChatRequestConflict:
            raise HTTPException(409, detail={"code": "request_conflict"}) from None
        except ExecutionScopeUnavailable:
            raise HTTPException(403, detail={"code": "conversation_access_denied"}) from None
        except (ValueError, ChatIngressResourceInvalid):
            raise HTTPException(422, detail={"code": "invalid_resource"}) from None
        async def accepted_takeover():
            yield {"event": "ack", "data": json.dumps({"message_id": saved["message_id"],
                "client_id": data.client_id, "duplicate": saved.get("duplicate", False),
                "human_takeover": True})}
            yield {"event": "done", "data": json.dumps({"message_id": saved["message_id"], "acceptance_only": True})}
        return EventSourceResponse(accepted_takeover(), headers={"Cache-Control": "no-store"})

    if sql_chat_ingress_enabled():
        from app.services.runtime.chat_entrypoint import ChatIngressInputInvalid, receive_client_chat
        from app.services.runtime.chat_ingress import ChatRequestConflict
        from app.services.runtime.chat_ingress_effects import ChatIngressQuotaBlocked, ChatIngressResourceInvalid
        from app.services.runtime.execution_scope import ExecutionScopeUnavailable

        try:
            receipt = await receive_client_chat(
                actor_user_id=user["sub"], conversation_id=conversation_id,
                payload={"message": data.message, "client_id": data.client_id,
                         "paid_confirmed": data.paid_confirmed,
                         "attachments": data.attachments, "component_card": data.component_card},
            )
        except ChatRequestConflict:
            raise HTTPException(409, detail={"code": "request_conflict"}) from None
        except ChatIngressQuotaBlocked as error:
            raise HTTPException(429, detail={"code": "quota_blocked",
                "reason": error.result["reason"], "per_msg_cost": error.result["per_msg_cost"],
                "spendable_tickets": error.result["spendable_tickets"]}) from None
        except ChatIngressResourceInvalid:
            raise HTTPException(422, detail={"code": "invalid_resource"}) from None
        except ExecutionScopeUnavailable:
            raise HTTPException(403, detail={"code": "conversation_access_denied"}) from None
        except ChatIngressInputInvalid:
            raise HTTPException(422, detail={"code": "invalid_request"}) from None
        except Exception:
            raise HTTPException(503, detail={"code": "storage_unavailable"}) from None
        return EventSourceResponse(_accepted_sql_stream(receipt), headers={"Cache-Control": "no-store"})

    # This legacy HTTP route only queues text. Cards/media are admitted by the
    # authenticated WebSocket path; never acknowledge a request after dropping
    # its resource payload. Human takeover and staged SQL have their own adapters.
    if data.component_card is not None or data.attachments:
        raise HTTPException(422, detail={
            "code": "unsupported_transport_payload",
            "message": "卡片和附件请通过聊天连接发送",
            "client_id": data.client_id,
        })

    # --- 用户回合聚合：fragment/turn 策略由 user_turn_aggregation 统一决定 ---
    schedule = await get_cached_schedule(conv.agent.id)
    if not schedule:
        schedule = await generate_daily_schedule(
            conv.agent.id, conv.agent.name, get_mbti(conv.agent), user_id=user_id,
        )
    received_status = get_current_status(schedule) if schedule else {"activity": "自由时间", "type": "leisure", "status": "idle"}
    current_context = await build_reply_timing_context(
        agent_id=conv.agent.id,
        user_id=user_id,
        received_status=received_status,
        user_emotion=quick_emotion_estimate(data.message),
        telemetry_received_at=received_at,
    )

    plan = await plan_user_message_aggregation(
        agent_id=conv.agent.id,
        user_id=user_id,
        conversation_id=conversation_id,
        text=data.message,
        reply_context=current_context,
    )
    message_id = await _persist_user_message(
        conversation_id,
        data.message,
        metadata=plan.metadata,
        workspace_id=getattr(conv, "workspaceId", None),
        user_id=user_id,
    )
    from app.services.authenticity.signals import observe_input

    observe_input(message_id, user_id, conversation_id, data.message, received_at)
    if plan.should_wait:
        pushed = await enqueue_planned_user_message(plan, message_id=message_id)
        if pushed:
            return EventSourceResponse(_empty_stream())
        # Redis 挂 → 聚合失败, 当作完整消息入延迟队列 (跳聚合, 不合并)
        delay_seconds = float((plan.fallback_context or {}).get("delay_seconds", 0.0) or 0.0)
        await enqueue_or_append_delayed(
            conversation_id,
            {
                "conversation_id": conversation_id,
                "agent_id": conv.agent.id,
                "user_id": user_id,
                "message": plan.fallback_message,
                "message_id": message_id,
                "reply_context": plan.fallback_context,
            },
            delay_seconds,
        )
        return EventSourceResponse(_queued_stream(delay_seconds))

    delay_seconds = float((plan.final_context or {}).get("delay_seconds", 0.0) or 0.0)
    # 原子入队：若已有待处理消息则追加（不延长等待），否则新建
    await enqueue_or_append_delayed(
        conversation_id,
        {
            "conversation_id": conversation_id,
            "agent_id": conv.agent.id,
            "user_id": user_id,
            "message": plan.final_message,
            "message_id": message_id,
            "reply_context": plan.final_context,
        },
        delay_seconds,
    )

    return EventSourceResponse(_queued_stream(delay_seconds))


async def _require_proactive_target(
    user_id: str,
    _user: dict = Depends(require_user_self),
    agent=Depends(require_agent_owner_any_status),
):
    # Admin may act for another user, but the selected user/agent pair must
    # still describe the same owner. Never trust the query user_id alone.
    if agent.userId != user_id:
        raise HTTPException(status_code=403, detail="Agent and user do not match")
    return agent


@router.post("/proactive/{agent_id}", dependencies=[Depends(require_redis)])
async def trigger_proactive(agent_id: str, user_id: str, _agent=Depends(_require_proactive_target)):
    """触发AI主动消息。"""
    workspace_id = await resolve_workspace_id(user_id=user_id, agent_id=agent_id)
    if not workspace_id:
        return {"message": None, "reason": "workspace_not_found"}
    result = await send_manual_or_triggered_proactive(
        workspace_id=workspace_id,
        trigger_type="manual_trigger",
    )
    if not result["ok"]:
        return {"message": None, "reason": "no_content_or_limit_reached"}
    return {"message": result["message"]}


@router.get("/proactive/{agent_id}/history")
async def proactive_history(agent_id: str, user_id: str, limit: int = 10, _agent=Depends(_require_proactive_target)):
    """获取主动消息历史。"""
    workspace_id = await resolve_workspace_id(user_id=user_id, agent_id=agent_id)
    history = await get_proactive_history(agent_id, user_id, limit, workspace_id=workspace_id)
    return {"history": history}
