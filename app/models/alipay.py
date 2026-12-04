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
