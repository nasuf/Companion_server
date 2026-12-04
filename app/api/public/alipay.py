"""安卓 App 支付宝 APP 支付的公开路由。

与 `/iap/apple/*`、`/pay/wechat/*` 平行且互不影响。

两道开关都要过才能下单：
* `ALIPAY_ENABLED`（部署级，密钥齐备才打开）
* `system_config.alipay_purchases_enabled`（运营级，与 Apple / 微信的开关分开）
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.datastructures import UploadFile

from app.api.deps import require_redis
from app.api.jwt_auth import require_user
from app.config import ALIPAY_NOTIFY_ROUTE_PATH, settings
from app.models.alipay import (
    AlipayOrderRequest,
    AlipayOrderResponse,
    AlipayOrderStatusResponse,
)
from app.observability import bind_context
from app.observability.events import (
    EVT_PAYMENT_NOTIFICATION_FAIL,
    EVT_PAYMENT_VERIFY_FAIL,
)
from app.redis_client import get_redis
from app.services import wallet
from app.services.payments.alipay import notifications, orders
from app.services.payments.alipay.errors import (
    AlipayConfigError,
    AlipaySignatureError,
    AlipayTrialUsedError,
    AlipayUnknownProductError,
)
from app.services.payments.availability import require_alipay_purchases
from app.services.payments.rate_limit import incr_window

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pay/alipay", tags=["alipay"])

# 通知体上限：正常通知不到 4KB，给足余量同时挡住超大 body。
_MAX_NOTIFY_BODY_BYTES = 64 * 1024

# 每分钟最多下几单：挡住刷单堆积订单行。
_ORDER_RATE_PER_MINUTE = 10


def _require_enabled() -> None:
    if not settings.alipay_enabled:
        raise HTTPException(status_code=503, detail="alipay_disabled")


async def _enforce_order_rate_limit(user_id: str) -> None:
    redis = await get_redis()
    key = f"alipay:order:minute:{user_id}"
    count = await incr_window(redis, key, seconds=60)
    if count > _ORDER_RATE_PER_MINUTE:
        raise HTTPException(status_code=429, detail="too_many_orders")


@router.post(
    "/orders",
    response_model=AlipayOrderResponse,
    dependencies=[Depends(require_redis)],
)
async def create_alipay_order(
    data: AlipayOrderRequest,
    payload: dict = Depends(require_user),
):
    """创建订单并返回拉起支付宝所需的 orderStr。价格一律由服务端目录决定。"""
    _require_enabled()
    await require_alipay_purchases()
    user_id = str(payload["sub"])
    await _enforce_order_rate_limit(user_id)

    with bind_context(user_id=user_id):
        try:
            result = await orders.create_order(user_id=user_id, product_id=data.product_id)
        except AlipayUnknownProductError as exc:
            raise HTTPException(status_code=404, detail="unknown_product") from exc
        except AlipayTrialUsedError as exc:
            raise HTTPException(status_code=409, detail="trial_already_used") from exc
        except AlipayConfigError as exc:
            logger.exception("alipay misconfigured")
            raise HTTPException(status_code=503, detail="alipay_unavailable") from exc
    return AlipayOrderResponse(**result)


@router.get("/orders/{out_trade_no}", response_model=AlipayOrderStatusResponse)
async def alipay_order_status(
    out_trade_no: str,
    response: Response,
    payload: dict = Depends(require_user),
):
    """App 支付后轮询。只能查自己的订单。"""
    response.headers["Cache-Control"] = "no-store"
    user_id = str(payload["sub"])
    order = await orders.find_order(out_trade_no)
    # 不是自己的订单与不存在返回同一个 404，避免探测他人订单号。
    if order is None or str(order.get("user_id")) != user_id:
        raise HTTPException(status_code=404, detail="order_not_found")
    snapshot = await wallet.full_wallet(user_id)
    return AlipayOrderStatusResponse(
        out_trade_no=out_trade_no,
        status=str(order["status"]),
        product_title=str(order["product_title"]),
        amount_fen=int(order["amount_fen"] or 0),
        vip_is_active=bool(snapshot.get("is_vip")),
        vip_until=snapshot.get("vip_until"),
        ticket_balance=int(snapshot.get("ticket_balance") or 0),
    )


def _text(content: str, status_code: int = 200) -> Response:
    return Response(status_code=status_code, media_type="text/plain", content=content)


@router.post("/notifications")
async def alipay_notification(request: Request):
    """支付宝异步通知。无鉴权入口，安全完全依赖验签 + app_id 校验。

    必须回纯文本 ``success`` 支付宝才停止重推；语义见
    `payments/alipay/notifications` 模块注释。
    """
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > _MAX_NOTIFY_BODY_BYTES:
        raise HTTPException(status_code=413, detail="payload_too_large")
    raw = await request.body()
    if len(raw) > _MAX_NOTIFY_BODY_BYTES:
        raise HTTPException(status_code=413, detail="payload_too_large")
    form = await request.form()
    # 只接受纯文本字段；同名参数取第一个（支付宝不会重复发同名参数）。
    params: dict[str, str] = {}
    for key, value in form.multi_items():
        if isinstance(value, UploadFile):
            return _text("fail", 400)
        params.setdefault(key, value)

    try:
        verified = notifications.verify(params)
    except AlipaySignatureError as exc:
        logger.warning(
            "alipay notification rejected: %s",
            exc,
            extra={"event": EVT_PAYMENT_NOTIFICATION_FAIL, "provider": "alipay"},
        )
        # 验签失败回 fail：重推也过不了验签，到账由 cron 查单兜底。
        return _text("fail", 400)
    except AlipayConfigError as exc:
        logger.exception("alipay notification misconfigured")
        raise HTTPException(status_code=503, detail="alipay_unavailable") from exc

    try:
        result = await notifications.handle_notification(verified)
    except Exception:
        # 让支付宝重推。审计行已落库，process_error 记了原因。
        return _text("fail", 500)
    if result.get("status") == "unknown_order":
        logger.warning(
            "alipay notification for unknown order",
            extra={"event": EVT_PAYMENT_VERIFY_FAIL, "provider": "alipay"},
        )
    return _text("success")


# 回调路由的实际 path；启动自检用 config 里的同名常量比对 ALIPAY_NOTIFY_URL。
NOTIFY_ROUTE_PATH = f"{router.prefix}/notifications"
assert NOTIFY_ROUTE_PATH == ALIPAY_NOTIFY_ROUTE_PATH

__all__ = ["router", "NOTIFY_ROUTE_PATH"]
