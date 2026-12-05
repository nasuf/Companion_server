"""支付宝异步通知入口的拒绝与重推分支（不碰 DB，验签与处理都打桩）。"""

from __future__ import annotations

import pytest

from app.services.payments.alipay import notifications
from app.services.payments.alipay.errors import AlipayConfigError, AlipaySignatureError

URL = "/pay/alipay/notifications"
FORM = {"out_trade_no": "AL1", "trade_status": "TRADE_SUCCESS", "sign": "S"}


def test_oversized_body_is_rejected_before_parsing(api_client):
    body = "a=" + "x" * (64 * 1024)
    r = api_client.post(URL, content=body, headers={"content-type": "application/x-www-form-urlencoded"})
    assert r.status_code == 413


def test_file_upload_is_rejected(api_client):
    r = api_client.post(URL, files={"sign": ("a.txt", b"x")})
    assert (r.status_code, r.text) == (400, "fail")


def test_bad_signature_replies_fail(api_client, monkeypatch):
    def reject(params):
        raise AlipaySignatureError("bad")

    monkeypatch.setattr(notifications, "verify", reject)
    r = api_client.post(URL, data=FORM)
    assert (r.status_code, r.text) == (400, "fail")


def test_missing_merchant_config_is_503(api_client, monkeypatch):
    def unconfigured(params):
        raise AlipayConfigError("ALIPAY_PUBLIC_KEY_PATH 未配置")

    monkeypatch.setattr(notifications, "verify", unconfigured)
    assert api_client.post(URL, data=FORM).status_code == 503


@pytest.mark.parametrize(
    "outcome,expected",
    [(RuntimeError("db down"), (500, "fail")), ({"status": "unknown_order"}, (200, "success"))],
)
def test_handling_outcome_decides_reply(api_client, monkeypatch, outcome, expected):
    """处理抛错回 fail 让支付宝重推；未知订单记日志但回 success 停止重推。"""
    monkeypatch.setattr(notifications, "verify", lambda params: dict(params))

    async def handle(verified):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(notifications, "handle_notification", handle)
    r = api_client.post(URL, data=FORM)
    assert (r.status_code, r.text) == expected
