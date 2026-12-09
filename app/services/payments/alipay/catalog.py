"""支付宝 APP 支付的商品目录（代码常量，价格以「分」为单位）。

与 `payments/catalog.py`（Apple IAP）、`payments/wechat/catalog.py`（服务号 H5）
**完全独立**：三个渠道各有自己的商品 id、各自的交易表，互不读写。共享的只有最终
权益语义（VIP 天数 / 钞票数），以及 `vip/entitlements.py` 里合并出 `vip_until`
的那一步。

价格与微信渠道逐项一致（月卡 ¥9.9、季卡 ¥19.9、年卡 ¥69、3年卡 ¥99、体验 ¥1、钞票
1/8/18/30/98/198 元）：同一档位在安卓上两种付款方式必须同价，否则用户换个支付
方式就看到另一个价钱。改价必须同步改这里、微信 catalog 和 Flutter。

不做连续包月：APP 支付是一次性收款，周期扣款要单独签约「商家扣款」产品，退订与
对账链路需要另行设计。所有商品都是一次性购买（kind=consumable）。
"""

from __future__ import annotations

from dataclasses import dataclass

PROVIDER_ALIPAY = "alipay"

# wallet_ledger 的 source（配 source_id=out_trade_no 做幂等回链）。
SOURCE_ALIPAY = "alipay"
SOURCE_ALIPAY_REFUND = "alipay_refund"

KIND_CONSUMABLE = "consumable"


@dataclass(frozen=True)
class AlipayProduct:
    product_id: str
    title: str  # 支付页商品名与支付宝账单 subject 共用
    price_fen: int  # 实付金额（分）；服务端唯一价格来源
    list_price_fen: int = 0  # 划线原价（分），0 表示不展示
    vip_days: int = 0
    ticket_amount: int = 0
    badge: str | None = None  # 支付页角标，如「最划算」

    @property
    def grants_vip(self) -> bool:
        return self.vip_days > 0

    @property
    def grants_tickets(self) -> bool:
        return self.ticket_amount > 0

    @property
    def kind(self) -> str:
        return KIND_CONSUMABLE


_VIP_PRODUCTS: tuple[AlipayProduct, ...] = (
    AlipayProduct("ali.vip.month", "月卡", 990, vip_days=31),
    AlipayProduct("ali.vip.quarter", "季卡", 1990, vip_days=93),
    AlipayProduct("ali.vip.year", "年卡", 6900, vip_days=372),
    AlipayProduct("ali.vip.year3", "3年卡", 9900, vip_days=1095, badge="最划算"),
)

# ¥1 体验：账号级限购一次，由 user_wallets.vip_trial_used 软控（见 orders.py），
# 与 Apple 的 `com.bansheng.vip.trial`、微信的 `wx.vip.trial` 共用同一个标记位
# ——用户在任一渠道体验过，就不能在另一渠道再买一次。
_TRIAL_PRODUCT = AlipayProduct("ali.vip.trial", "月度 VIP 体验", 100, vip_days=30)

_TICKET_PRODUCTS: tuple[AlipayProduct, ...] = (
    AlipayProduct("ali.ticket.10", "10 钞票", 100, ticket_amount=10),
    AlipayProduct("ali.ticket.80", "80 钞票", 800, ticket_amount=80),
    AlipayProduct("ali.ticket.180", "180 钞票", 1800, ticket_amount=180),
    AlipayProduct("ali.ticket.300", "300 钞票", 3000, ticket_amount=300),
    AlipayProduct("ali.ticket.980", "980 钞票", 9800, ticket_amount=980),
    AlipayProduct("ali.ticket.1980", "1980 钞票", 19800, ticket_amount=1980),
)

VIP_PRODUCTS = _VIP_PRODUCTS
TRIAL_PRODUCT = _TRIAL_PRODUCT
TICKET_PRODUCTS = _TICKET_PRODUCTS

ALIPAY_PRODUCTS: dict[str, AlipayProduct] = {
    product.product_id: product
    for product in (*_VIP_PRODUCTS, _TRIAL_PRODUCT, *_TICKET_PRODUCTS)
}

TRIAL_PRODUCT_ID = _TRIAL_PRODUCT.product_id


def product_for(product_id: str) -> AlipayProduct | None:
    return ALIPAY_PRODUCTS.get(product_id)
