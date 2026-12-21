"""Pair a desktop with the signed-in phone user's current character, for voice only."""
from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError

from app.api.deps import require_redis
from app.api.jwt_auth import bearer_scheme, require_user
from app.redis_client import get_redis
from app.services.desktop_login import Pairing, desktop_allowed


class _PrivateRoute(APIRoute):
    """Never echo a malformed code/poll secret in FastAPI's validation body."""
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def private(request: Request) -> Response:
            try:
                response = await handle(request)
            except RequestValidationError:
                raise HTTPException(422, "扫码参数格式不正确") from None
            except (RedisError, TimeoutError, OSError):
                raise HTTPException(503, "扫码登录暂不可用，请稍后再试") from None
            response.headers["Cache-Control"] = "no-store"
            return response

        return private


router = APIRouter(prefix="/auth/desktop", tags=["desktop login"], route_class=_PrivateRoute,
                   dependencies=[Depends(require_redis)])


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    platform: Literal["mac", "windows"] = "mac"


class Scan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{32}$")


class DesktopProof(Scan):
    poll_secret: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


class Confirmation(Scan):
    code: str = Field(pattern=r"^[0-9]{6}$")


class Revocation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    device_id: str = Field(pattern=r"^[A-Za-z0-9_-]{32}$")


async def _phone(user: Annotated[dict, Depends(require_user)]) -> dict:
    if user.get("role") not in ("user", "admin"):
        raise HTTPException(403, "账号角色不支持桌面语音")
    exp = user.get("exp")
    if not isinstance(exp, (float, int)) or not math.isfinite(exp):
        raise HTTPException(401, "登录信息失效")
    return user


def _device(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)]) -> str:
    if auth is None or not re.fullmatch(r"[A-Za-z0-9_-]{43}", auth.credentials):
        raise HTTPException(401, "请重新扫码")
    return auth.credentials


async def _service(request: Request) -> Pairing:
    service = Pairing(await get_redis())
    # Use the ASGI peer (Uvicorn applies the configured proxy trust policy).
    # Keep the limiter cardinality independent of attacker-supplied identifiers.
    peer = request.client.host if request.client else "unknown"
    action = request.url.path.rsplit("/", 1)[-1]
    await service.limit(action, peer, {"start": 12, "poll": 240}.get(action, 60))
    return service


_Service = Annotated[Pairing, Depends(_service)]
_PhoneUser = Annotated[dict, Depends(_phone)]
_DeviceGrant = Annotated[str, Depends(_device)]


@router.post("/start")
async def start(service: _Service, data: Start | None = None):
    return await service.start(data.platform if data else "mac")


@router.post("/poll")
async def poll(data: DesktopProof, service: _Service):
    return await service.poll(data.session_id, data.poll_secret)


@router.post("/cancel")
async def cancel(data: DesktopProof, service: _Service):
    await service.cancel(data.session_id, data.poll_secret)
    return {"ok": True}


@router.post("/inspect")
async def inspect(data: Scan, user: _PhoneUser, service: _Service):
    return await service.inspect(data.session_id, user["sub"])


@router.post("/approve")
async def approve(data: Confirmation, user: _PhoneUser, service: _Service):
    await service.limit("approval", user["sub"], 12)
    await service.approve(data.session_id, user["sub"], data.code, user["exp"])
    return {"ok": True}


@router.post("/deny")
async def deny(data: Scan, user: _PhoneUser, service: _Service):
    await service.deny(data.session_id, user["sub"])
    return {"ok": True}


@router.get("/active")
async def active(user: _PhoneUser, service: _Service):
    result = await service.active(user["sub"])
    # Keep existing grants visible for revocation even after access is disabled.
    if not result["active"] and not await desktop_allowed(service.redis, user["sub"], user["role"]):
        raise HTTPException(403, "桌面语音暂未向此账号开放")
    return result


@router.post("/revoke")
async def revoke(data: Revocation, user: _PhoneUser, service: _Service):
    await service.revoke(user["sub"], data.device_id)
    return {"ok": True}


@router.post("/ticket")
async def ticket(token: _DeviceGrant, service: _Service):
    return await service.ticket(token)


@router.post("/status")
async def status(token: _DeviceGrant, service: _Service):
    return await service.status(token)


@router.post("/logout")
async def logout(token: _DeviceGrant, service: _Service):
    await service.logout(token)
    return {"ok": True}
