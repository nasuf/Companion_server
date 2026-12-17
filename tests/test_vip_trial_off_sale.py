"""¥1 月度 VIP 体验下架 (2026-12-17)：两个现金渠道的下单前检查都直接拒绝，不查钱包。"""

import pytest

from app.services import wallet
from app.services.payments.alipay import orders as alipay_orders
from app.services.payments.wechat import orders as wechat_orders


class _NoDb:
    async def query_raw(self, *args, **kwargs):
        raise AssertionError("off-sale check must not touch the wallet")


@pytest.mark.asyncio
@pytest.mark.parametrize("orders", [alipay_orders, wechat_orders])
async def test_trial_unavailable_while_off_sale(monkeypatch, orders):
    assert wallet.VIP_TRIAL_ON_SALE is False
    monkeypatch.setattr(orders, "db", _NoDb())
    assert await orders._trial_unavailable("user-1") is True
