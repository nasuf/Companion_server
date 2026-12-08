"""微信 / 支付宝后台共用的订单详情与异常汇总模型（见 `services/payments/audit.py`）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AdminPaymentNotification(BaseModel):
    notify_id: str
    # 微信是 event_type（TRANSACTION.SUCCESS / REFUND.*），支付宝是 trade_status。
    kind: str | None = None
    received_at: str
    processed_at: str | None = None
    process_error: str | None = None
    payload: dict[str, Any] = {}


class AdminPaymentRefund(BaseModel):
    # 我方退款单号：微信 out_refund_no，支付宝 out_request_no。
    refund_no: str
    # 渠道侧退款单号（微信 refund_id；支付宝没有）。
    provider_refund_no: str | None = None
    amount_fen: int
    status: str
    reason: str | None = None
    actor_id: str | None = None
    fail_reason: str | None = None
    success_time: str | None = None
    payload: dict[str, Any] = {}
    created_at: str
    updated_at: str


class AdminPaymentLedgerEntry(BaseModel):
    id: str
    currency: str
    delta: int
    balance_after: int
    source: str
    source_id: str | None = None
    metadata: dict[str, Any] = {}
    created_at: str


class AdminPaymentOrderDetail(BaseModel):
    # 订单表整行（不含付款人 openid），两个渠道列不同，前端按键值展示。
    order: dict[str, Any]
    username: str | None = None
    nickname: str | None = None
    notifications: list[AdminPaymentNotification]
    refunds: list[AdminPaymentRefund]
    ledger: list[AdminPaymentLedgerEntry]


class AdminPaymentExceptionItem(BaseModel):
    # 订单号 / 通知 id / 退款单号，取决于异常类型。
    ref: str
    out_trade_no: str | None = None
    status: str | None = None
    detail: str | None = None
    at: str | None = None


class AdminPaymentExceptionGroup(BaseModel):
    kind: str
    total: int
    items: list[AdminPaymentExceptionItem]


class AdminPaymentExceptions(BaseModel):
    groups: list[AdminPaymentExceptionGroup]
    total: int


class AdminPaymentBillRun(BaseModel):
    bill_date: str
    # ok | no_bill（渠道说没有账单且我方当天无成交）| pending（账单还没出）| failed
    status: str
    payment_count: int
    payment_fen: int
    refund_count: int
    refund_fen: int
    fee_fen: int
    diff_count: int
    error: str | None = None
    # 连续得到同一结果（status + error）的次数，结果变了从 1 重新计。
    attempts: int
    checked_at: str


class AdminPaymentBillDiff(BaseModel):
    id: str
    bill_date: str
    kind: str
    ref: str
    out_trade_no: str | None = None
    bill_amount_fen: int | None = None
    our_amount_fen: int | None = None
    our_status: str | None = None
    detail: str | None = None
    resolved_at: str | None = None
    resolved_by: str | None = None
    resolution_note: str | None = None


class AdminPaymentBills(BaseModel):
    runs: list[AdminPaymentBillRun]
    diffs: list[AdminPaymentBillDiff]


class AdminPaymentBillReconcileResult(BaseModel):
    status: str
    diff_count: int


class AdminPaymentBillResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str | None = Field(default=None, max_length=200)
