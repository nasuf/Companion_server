"""支付宝传输层：签名串构造、orderStr 编码、通知验签、应答截取、金额换算。

用临时生成的 RSA 密钥对自签自验，不碰网络与 DB。
"""

from __future__ import annotations

import base64
import json
from urllib.parse import parse_qsl

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from app.config import settings
from app.services.payments.alipay import transport
from app.services.payments.alipay.errors import (
    AlipayConfigError,
    AlipaySignatureError,
    AlipayUpstreamError,
)

APP_ID = "2021000000000001"


def _bare_b64(pem: bytes) -> bytes:
    """模拟开放平台复制出来的格式：去掉 PEM 头尾与换行。"""
    lines = [line for line in pem.decode().splitlines() if not line.startswith("-----")]
    return "".join(lines).encode()


@pytest.fixture(scope="module")
def app_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def alipay_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def keys(monkeypatch, tmp_path, app_key, alipay_key):
    private_pem = app_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public_pem = alipay_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    (tmp_path / "app_private.txt").write_bytes(_bare_b64(private_pem))
    (tmp_path / "alipay_public.txt").write_bytes(_bare_b64(public_pem))
    monkeypatch.setattr(settings, "alipay_app_id", APP_ID)
    monkeypatch.setattr(settings, "alipay_private_key_path", str(tmp_path / "app_private.txt"))
    monkeypatch.setattr(settings, "alipay_public_key_path", str(tmp_path / "alipay_public.txt"))
    transport.reset_key_cache()
    yield
    transport.reset_key_cache()


def _alipay_sign(key: rsa.RSAPrivateKey, content: str) -> str:
    return base64.b64encode(
        key.sign(content.encode(), padding.PKCS1v15(), hashes.SHA256())
    ).decode()


def test_sign_content_sorts_drops_sign_and_empty_and_keeps_raw_values():
    content = transport.sign_content(
        {"b": "x y&z", "a": "1", "sign": "S", "empty": "", "none": None, "sign_type": "RSA2"}
    )
    assert content == "a=1&b=x y&z&sign_type=RSA2"


def test_verify_content_drops_sign_sign_type_and_empty_values():
    content = transport.verify_content(
        {"b": "2", "sign": "S", "sign_type": "RSA2", "a": "1", "passback_params": ""}
    )
    assert content == "a=1&b=2"


def test_verify_notification_accepts_blank_fields(keys, alipay_key):
    # 支付宝签名时不含空参数；表单解析却会把 "k=" 保留成 ""。
    params = {"app_id": APP_ID, "notify_id": "N1", "trade_status": "TRADE_SUCCESS"}
    signature = _alipay_sign(alipay_key, transport.verify_content(params))
    transport.verify_notification(
        {**params, "passback_params": "", "sign": signature, "sign_type": "RSA2"}
    )


def test_order_string_is_signed_over_raw_values_and_url_encoded(keys, app_key):
    order = transport.build_app_pay_order_string(
        biz_content={"out_trade_no": "AL1", "total_amount": "39.00", "subject": "伴生 · 月卡"},
        notify_url="https://example.com/api/pay/alipay/notifications",
    )
    # 值必须逐个编码：原文里的空格与中文不能裸露在串里。
    assert " " not in order and "伴生" not in order
    params = dict(parse_qsl(order, keep_blank_values=True))
    assert params["method"] == "alipay.trade.app.pay"
    assert params["sign_type"] == "RSA2"
    assert params["app_id"] == APP_ID
    assert json.loads(params["biz_content"])["subject"] == "伴生 · 月卡"
    # 用应用公钥能验过 = 支付宝侧能验过（签名基于编码前的原值）。
    app_key.public_key().verify(
        base64.b64decode(params["sign"]),
        transport.sign_content(params).encode(),
        padding.PKCS1v15(),
        hashes.SHA256(),
    )


def test_verify_notification_accepts_alipay_signature(keys, alipay_key):
    params = {"out_trade_no": "AL1", "total_amount": "1.00", "trade_status": "TRADE_SUCCESS"}
    params["sign"] = _alipay_sign(alipay_key, transport.verify_content(params))
    params["sign_type"] = "RSA2"
    transport.verify_notification(params)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(total_amount="0.01"),  # 篡改金额
        lambda p: p.update(sign_type="RSA"),  # 降级算法
        lambda p: p.pop("sign"),
        lambda p: p.update(sign="not base64!!"),
    ],
)
def test_verify_notification_rejects_tampering(keys, alipay_key, mutate):
    params = {"out_trade_no": "AL1", "total_amount": "1.00", "trade_status": "TRADE_SUCCESS"}
    params["sign"] = _alipay_sign(alipay_key, transport.verify_content(params))
    params["sign_type"] = "RSA2"
    mutate(params)
    with pytest.raises(AlipaySignatureError):
        transport.verify_notification(params)


def test_notification_signed_with_app_key_is_rejected(keys, app_key):
    """用应用私钥（而非支付宝私钥）签的通知必须验不过：防止把公钥配反。"""
    params = {"out_trade_no": "AL1", "trade_status": "TRADE_SUCCESS"}
    params["sign"] = _alipay_sign(app_key, transport.verify_content(params))
    params["sign_type"] = "RSA2"
    with pytest.raises(AlipaySignatureError):
        transport.verify_notification(params)


def test_missing_key_path_is_config_error(monkeypatch):
    monkeypatch.setattr(settings, "alipay_private_key_path", "")
    transport.reset_key_cache()
    with pytest.raises(AlipayConfigError):
        transport.sign("x")


def test_short_rsa_key_is_rejected(monkeypatch, tmp_path):
    weak = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    path = tmp_path / "weak.pem"
    path.write_bytes(
        weak.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    monkeypatch.setattr(settings, "alipay_private_key_path", str(path))
    transport.reset_key_cache()
    try:
        with pytest.raises(AlipayConfigError):
            transport.sign("x")
    finally:
        transport.reset_key_cache()


def test_extract_signed_response_keeps_raw_substring():
    raw_inner = '{"code":"10000","msg":"Success","subject":"a\\/b {x}"}'
    text = f'{{"alipay_trade_query_response":{raw_inner},"sign":"SIG"}}'
    content, signature = transport.extract_signed_response(text, "alipay.trade.query")
    assert content == raw_inner  # 转义与字符串里的花括号原样保留
    assert signature == "SIG"


def test_extract_signed_response_requires_sign():
    with pytest.raises(AlipaySignatureError):
        transport.extract_signed_response(
            '{"alipay_trade_query_response":{"code":"10000"}}', "alipay.trade.query"
        )


def test_extract_signed_response_rejects_missing_method_key():
    with pytest.raises(AlipayUpstreamError):
        transport.extract_signed_response('{"other_response":{},"sign":"S"}', "alipay.trade.query")


@pytest.mark.parametrize("fen,expected", [(1, "0.01"), (100, "1.00"), (3900, "39.00"), (24990, "249.90")])
def test_yuan(fen, expected):
    assert transport.yuan(fen) == expected
    assert transport.fen_from_yuan(expected) == fen


@pytest.mark.parametrize("value", ["", "1.001", "-1.00", "1e2", "abc", "1.", None, 1.0])
def test_fen_from_yuan_rejects_malformed(value):
    assert transport.fen_from_yuan(value) is None


def test_fen_from_yuan_accepts_one_decimal_and_integers():
    assert transport.fen_from_yuan("39.9") == 3990
    assert transport.fen_from_yuan("39") == 3900


def test_time_roundtrip_is_beijing_time():
    from datetime import datetime, timezone

    moment = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
    text = transport.format_time(moment)
    assert text == "2026-12-04 08:00:00"
    assert transport.parse_time(text) == moment
    assert transport.parse_time("garbage") is None


# ── 密钥加载与网关调用的失败分支 ─────────────────────────────


def _use_private_key_file(monkeypatch, path):
    monkeypatch.setattr(settings, "alipay_private_key_path", str(path))
    transport.reset_key_cache()


def _use_public_key_file(monkeypatch, path):
    monkeypatch.setattr(settings, "alipay_public_key_path", str(path))
    transport.reset_key_cache()


def test_unreadable_private_key_is_config_error(monkeypatch, tmp_path):
    _use_private_key_file(monkeypatch, tmp_path / "missing.pem")
    with pytest.raises(AlipayConfigError, match="不可读"):
        transport.sign("x")
    transport.reset_key_cache()


def test_garbage_private_key_is_config_error(monkeypatch, tmp_path):
    (tmp_path / "bad.txt").write_text("not-a-key")
    _use_private_key_file(monkeypatch, tmp_path / "bad.txt")
    with pytest.raises(AlipayConfigError, match="无法解析"):
        transport.sign("x")
    transport.reset_key_cache()


def test_non_rsa_private_key_is_rejected(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    (tmp_path / "ec.pem").write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    _use_private_key_file(monkeypatch, tmp_path / "ec.pem")
    with pytest.raises(AlipayConfigError, match="不是 RSA 私钥"):
        transport.sign("x")
    transport.reset_key_cache()


def test_public_key_errors_are_config_errors(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives.asymmetric import ec

    monkeypatch.setattr(settings, "alipay_public_key_path", "")
    transport.reset_key_cache()
    with pytest.raises(AlipayConfigError, match="未配置"):
        transport.verify("x", "c2ln")

    (tmp_path / "bad.txt").write_text("not-a-key")
    _use_public_key_file(monkeypatch, tmp_path / "bad.txt")
    with pytest.raises(AlipayConfigError, match="无法解析"):
        transport.verify("x", "c2ln")

    ec_public = ec.generate_private_key(ec.SECP256R1()).public_key()
    (tmp_path / "ec.pem").write_bytes(
        ec_public.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    _use_public_key_file(monkeypatch, tmp_path / "ec.pem")
    with pytest.raises(AlipayConfigError, match="不是 RSA 公钥"):
        transport.verify("x", "c2ln")
    transport.reset_key_cache()


def test_missing_app_id_is_config_error(monkeypatch):
    monkeypatch.setattr(settings, "alipay_app_id", " ")
    with pytest.raises(AlipayConfigError, match="ALIPAY_APP_ID"):
        transport.build_app_pay_order_string(biz_content={}, notify_url="https://x/y")


def test_gateway_url_follows_sandbox_switch(monkeypatch):
    monkeypatch.setattr(settings, "alipay_use_sandbox", True)
    assert transport.gateway_url() == settings.alipay_sandbox_gateway.strip()
    monkeypatch.setattr(settings, "alipay_use_sandbox", False)
    assert transport.gateway_url() == settings.alipay_gateway.strip()


def test_parse_time_truncates_refund_milliseconds():
    """退款通知的 gmt_refund 带毫秒。"""
    assert transport.parse_time("2026-12-04 08:00:00.340") == transport.parse_time(
        "2026-12-04 08:00:00"
    )


@pytest.mark.parametrize("value", [None, "", "  ", "2026/12/04 08:00", 123])
def test_parse_time_returns_none_for_bad_input(value):
    assert transport.parse_time(value) is None


@pytest.mark.parametrize("fen", [0, -1])
def test_yuan_rejects_non_positive(fen):
    with pytest.raises(ValueError):
        transport.yuan(fen)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"alipay_trade_query_response":"x","sign":"S"}',
        '{"alipay_trade_query_response" :{"code":"10000"',
    ],
)
def test_extract_signed_response_rejects_malformed(text):
    with pytest.raises(AlipayUpstreamError):
        transport.extract_signed_response(text, "alipay.trade.query")


class _FakeHttpx:
    """只替换 transport 模块里的 httpx.AsyncClient。"""

    def __init__(self, handler):
        import httpx

        self._httpx = httpx
        self._transport = httpx.MockTransport(handler)

    def __getattr__(self, name):
        return getattr(self._httpx, name)

    def AsyncClient(self, **kwargs):  # noqa: N802 (与 httpx 同名)
        return self._httpx.AsyncClient(transport=self._transport, **kwargs)


def _signed_gateway_body(alipay_key, inner: dict) -> str:
    content = json.dumps(inner, separators=(",", ":"))
    return json.dumps(
        {"alipay_trade_query_response": "__INNER__", "sign": _alipay_sign(alipay_key, content)}
    ).replace('"__INNER__"', content)


async def test_call_returns_verified_response(keys, alipay_key, monkeypatch):
    import httpx

    inner = {"code": "10000", "msg": "Success", "trade_status": "TRADE_SUCCESS"}
    monkeypatch.setattr(
        transport,
        "httpx",
        _FakeHttpx(lambda request: httpx.Response(200, text=_signed_gateway_body(alipay_key, inner))),
    )
    result = await transport.call("alipay.trade.query", biz_content={"out_trade_no": "AL1"})
    assert result["trade_status"] == "TRADE_SUCCESS"


async def test_call_raises_business_error_with_sub_code(keys, alipay_key, monkeypatch):
    import httpx

    inner = {"code": "40004", "msg": "Business Failed", "sub_code": "ACQ.TRADE_NOT_EXIST",
             "sub_msg": "交易不存在"}
    monkeypatch.setattr(
        transport,
        "httpx",
        _FakeHttpx(lambda request: httpx.Response(200, text=_signed_gateway_body(alipay_key, inner))),
    )
    with pytest.raises(AlipayUpstreamError) as info:
        await transport.call("alipay.trade.query", biz_content={"out_trade_no": "AL1"})
    assert info.value.sub_code == "ACQ.TRADE_NOT_EXIST"


async def test_call_maps_transport_and_http_errors(keys, monkeypatch):
    import httpx

    def boom(request):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(transport, "httpx", _FakeHttpx(boom))
    with pytest.raises(AlipayUpstreamError, match="ConnectError"):
        await transport.call("alipay.trade.query", biz_content={})

    monkeypatch.setattr(
        transport, "httpx", _FakeHttpx(lambda request: httpx.Response(502, text="bad gateway"))
    )
    with pytest.raises(AlipayUpstreamError, match="HTTP 502"):
        await transport.call("alipay.trade.query", biz_content={})
