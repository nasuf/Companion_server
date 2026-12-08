"""微信 / 支付宝后台共用的审计接口：订单详情、异常汇总、官方对账单核对。

两个渠道的路由前缀不同，接口完全一致，由各自的 router 调 `register` 挂上。
"""

from __future__ import annotations

import logging
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from app.api.jwt_auth import require_admin_jwt
from app.models.payment_audit import (
    AdminPaymentBillReconcileResult,
    AdminPaymentBillResolveRequest,
    AdminPaymentBills,
    AdminPaymentExceptions,
    AdminPaymentOrderDetail,
)
from app.services.payments import audit, bills

logger = logging.getLogger(__name__)


def register(router: APIRouter, *, channel: audit.Channel, bill_channel: str) -> None:
    @router.get("/orders/{out_trade_no}", response_model=AdminPaymentOrderDetail)
    async def get_order_detail(out_trade_no: str = Path(min_length=1, max_length=64)):
        """单笔订单的完整链路：订单原值、全部通知、全部退款尝试、钱包流水。"""
        detail = await audit.get_order_detail(channel, out_trade_no)
        if detail is None:
            raise HTTPException(status_code=404, detail="order_not_found")
        return detail

    @router.get("/exceptions", response_model=AdminPaymentExceptions)
    async def list_exceptions():
        """待人工处理的异常汇总（钱收了没发货、通知失败、退款卡住 / 失败等）。"""
        return await audit.list_exceptions(channel)

    @router.get("/bills", response_model=AdminPaymentBills)
    async def list_bills(include_resolved: bool = Query(default=False)):
        """最近 30 个账单日的官方对账单核对结果，以及差异明细。"""
        return await bills.list_bills(bill_channel, include_resolved=include_resolved)

    @router.post("/bills/{bill_date}/reconcile", response_model=AdminPaymentBillReconcileResult)
    async def reconcile_bill(bill_date: date):
        """手动重新下载并核对某天的账单（只核对，不改账）。"""
        try:
            bills.validate_bill_date(bill_date)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            return await bills.reconcile_bill_date(bill_channel, bill_date)
        except bills.BillFormatError as exc:
            raise HTTPException(status_code=502, detail=f"bill_format_error:{exc}") from exc
        except Exception as exc:
            logger.warning("%s bill reconcile failed: %s", bill_channel, type(exc).__name__)
            raise HTTPException(
                status_code=502, detail=f"bill_download_failed:{type(exc).__name__}"
            ) from exc

    @router.post("/bills/diffs/{diff_id}/resolve", status_code=204)
    async def resolve_bill_diff(
        data: AdminPaymentBillResolveRequest,
        diff_id: str = Path(min_length=1, max_length=64),
        payload: dict = Depends(require_admin_jwt),
    ):
        """标记差异已人工处理（只改差异记录，不碰订单 / 退款 / 钱包）。"""
        resolved = await bills.resolve_diff(
            bill_channel, diff_id, actor_id=str(payload.get("sub") or ""), note=data.note
        )
        if not resolved:
            raise HTTPException(status_code=404, detail="diff_not_found")
