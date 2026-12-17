from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.api.deps import require_redis
from app.api.jwt_auth import require_user
from app.observability import bind_context
from app.observability.events import EVT_PAYMENT_VERIFY_FAIL, EVT_PAYMENT_VERIFY_OK
from app.models.payment_settings import ApplePurchasePermissionRequest, PaymentSettings
from app.services.payments.availability import get_apple_purchase_settings, require_real_money_payments
from app.models.iap import IapVerifyRequest, IapVerifyResponse
from app.services import wallet
from app.services.payments import catalog, grant, notifications
from app.services.payments.errors import (
    AppleVerificationError,
    PaymentError,
    TransactionOwnerMismatchError,
    UnknownProductError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/iap/apple", tags=["iap"])


@router.get("/availability", response_model=PaymentSettings)
async def purchase_availability(response: Response, payload: dict = Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    return await get_apple_purchase_settings()


@router.post("/purchase-permission", response_model=PaymentSettings)
async def authorize_new_purchase(
    data: ApplePurchasePermissionRequest | None = None,
    payload: dict = Depends(require_user),
):
    # A fresh database read immediately before calling StoreKit. Verification,
    # restoration and notifications below must still honour paid transactions.
    settings = await require_real_money_payments()
    # ¥1 体验已下架；在售时账号终身限购 1 次（两个渠道共用一个标记），会员期内
    # 也不卖。必须在拉起 StoreKit 之前拦下：Apple 扣款后服务端没法替用户退款。
    if data is not None and data.product_id == catalog.TRIAL_PRODUCT_ID:
        snapshot = await wallet.full_wallet(str(payload["sub"]))
        if not snapshot.get("vip_trial_available"):
            raise HTTPException(status_code=409, detail="trial_already_used")
    return settings


@router.post(
    "/verify",
    response_model=IapVerifyResponse,
    dependencies=[Depends(require_redis)],
)
async def verify_purchase(
    data: IapVerifyRequest,
    payload: dict = Depends(require_user),
):
    """客户端购买/恢复成功后提交 transaction_id，服务端向 Apple 校验并幂等到账。"""
    user_id = str(payload["sub"])
    with bind_context(user_id=user_id):
        try:
            result = await grant.verify_and_grant(
                user_id,
                data.transaction_id,
                signed_transaction=data.signed_transaction,
            )
        except UnknownProductError as exc:
            logger.warning(
                "iap verify unknown product",
                extra={"event": EVT_PAYMENT_VERIFY_FAIL, "product_id": exc.product_id},
            )
            raise HTTPException(status_code=404, detail="unknown_product") from exc
        except AppleVerificationError as exc:
            logger.warning(
                "iap verify apple rejected txn",
                extra={
                    "event": EVT_PAYMENT_VERIFY_FAIL,
                    "transaction_id": data.transaction_id,
                },
            )
            raise HTTPException(status_code=402, detail="verification_failed") from exc
        except TransactionOwnerMismatchError as exc:
            logger.warning(
                "iap verify owner mismatch",
                extra={
                    "event": EVT_PAYMENT_VERIFY_FAIL,
                    "transaction_id": data.transaction_id,
                },
            )
            raise HTTPException(status_code=403, detail="transaction_owner_mismatch") from exc
        except PaymentError as exc:
            raise HTTPException(status_code=422, detail="payment_error") from exc
        logger.info(
            "iap verify ok",
            extra={
                "event": EVT_PAYMENT_VERIFY_OK,
                "transaction_id": data.transaction_id,
                "kind": result.get("kind"),
            },
        )
        return result


@router.post("/notifications")
async def app_store_notifications(request: Request):
    """App Store Server Notifications V2 webhook。无用户 JWT，鉴权=JWS 验签。

    验签失败 → 401 拒绝伪造；已落库前提下处理异常也回 200（幂等重放补处理），
    避免 Apple 因非 2xx 无限重推。
    """
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid_body") from exc
    signed = body.get("signedPayload") if isinstance(body, dict) else None
    if not signed:
        raise HTTPException(status_code=400, detail="missing_signed_payload")
    try:
        await notifications.apply_notification(signed)
    except AppleVerificationError as exc:
        logger.warning(
            "iap notification signature rejected: %s",
            exc,
            extra={"event": EVT_PAYMENT_VERIFY_FAIL, "reason": str(exc)[:120]},
        )
        raise HTTPException(status_code=401, detail="invalid_signature") from exc
    except Exception:
        # 已在 apply_notification 内落库；此处兜底不让非验签异常打成非 2xx。
        logger.exception("iap notification handler error")
    return {"ok": True}
