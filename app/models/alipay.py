"""支付宝 APP 支付的请求/应答模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AlipayOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(min_length=1, max_length=64)


class AlipayOrderResponse(BaseModel):
    out_trade_no: str
    amount_fen: int
    # 交给安卓原生支付宝 SDK（PayTask.payV2）的完整已签名串。
    order_string: str
    sandbox: bool = False


class AlipayOrderStatusResponse(BaseModel):
    """App 从支付宝返回后轮询这个接口：以服务端结算为准，不信 SDK 的 resultStatus。"""

    out_trade_no: str
    status: Literal["created", "paid", "granted", "closed", "refunded", "failed"]
    product_title: str
    amount_fen: int
    vip_is_active: bool = False
    vip_until: str | None = None
    ticket_balance: int = 0


class AdminAlipayOrderItem(BaseModel):
    out_trade_no: str
    trade_no: str | None = None
    user_id: str
    username: str | None = None
    nickname: str | None = None
    product_id: str
    product_title: str
    amount_fen: int
    paid_amount_fen: int | None = None
    vip_days: int = 0
    ticket_amount: int = 0
    status: str
    trade_status: str | None = None
    refunded_fen: int = 0
    fail_reason: str | None = None
    # 最近一张退款单：pending 表示结果待确认（cron 会查询 / 原号重提）。
    refund_status: str | None = None
    refund_fail_reason: str | None = None
    # 通知是否到达、是否处理成功——区分"没收到通知"和"收到但处理失败"。
    notification_count: int = 0
    last_notification_at: str | None = None
    last_notification_error: str | None = None
    success_time: str | None = None
    granted_at: str | None = None
    created_at: str


class AdminAlipayOrderList(BaseModel):
    items: list[AdminAlipayOrderItem]
    total: int
    granted_count: int
    paid_amount_fen_total: int
    gross_fen_total: int = 0
    refunded_fen_total: int = 0
    net_amount_fen_total: int = 0


class AdminAlipayRefundRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    out_trade_no: str = Field(min_length=1, max_length=64)
    reason: str | None = Field(default=None, max_length=200)


class AdminAlipayRefundResponse(BaseModel):
    out_request_no: str
    status: str
    replay: bool = False
