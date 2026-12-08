"""后台支付宝订单路由：鉴权、错误到 HTTP 状态码的映射（不可逆出款，语义必须清楚）。"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from app.services.payments.alipay.errors import (
    AlipayConfigError,
    AlipayOrderStateError,
    AlipaySignatureError,
    AlipayUpstreamError,
)


@pytest.fixture
def admin_app():
    from app.api.jwt_auth import require_admin_jwt
    from app.main import app

    app.dependency_overrides[require_admin_jwt] = lambda: {"sub": "admin-1", "role": "admin"}
    try:
        yield app
    finally:
        app.dependency_overrides.pop(require_admin_jwt, None)


def test_routes_require_admin(api_client):
    assert api_client.get("/admin-api/alipay/orders").status_code in (401, 403)
    assert api_client.post(
        "/admin-api/alipay/refunds", json={"out_trade_no": "AL1"}
    ).status_code in (401, 403)


def test_list_orders_passes_filters(api_client, admin_app):
    listing = AsyncMock(
        return_value={"items": [], "total": 0, "granted_count": 0, "paid_amount_fen_total": 0}
    )
    with patch("app.api.admin.alipay.alipay_admin.list_orders", new=listing):
        resp = api_client.get("/admin-api/alipay/orders?status=granted&query=AL&limit=20&offset=40")
    assert resp.status_code == 200 and resp.json()["total"] == 0
    listing.assert_awaited_once_with(
        status="granted", user_id=None, query="AL", limit=20, offset=40
    )


def test_refund_passes_actor_and_returns_result(api_client, admin_app):
    refund = AsyncMock(return_value={"out_request_no": "AR1", "status": "success", "replay": False})
    with patch("app.api.admin.alipay.alipay_admin.refund_order", new=refund):
        resp = api_client.post(
            "/admin-api/alipay/refunds", json={"out_trade_no": "AL1", "reason": "用户申请"}
        )
    assert resp.status_code == 200
    assert resp.json() == {"out_request_no": "AR1", "status": "success", "replay": False}
    refund.assert_awaited_once_with(out_trade_no="AL1", actor_id="admin-1", reason="用户申请")


def test_refund_rejects_amount_field(api_client, admin_app):
    """金额只能由服务端取订单实付，请求体带金额直接 422。"""
    resp = api_client.post(
        "/admin-api/alipay/refunds", json={"out_trade_no": "AL1", "amount_fen": 1}
    )
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "error,status,detail",
    [
        (AlipayOrderStateError("订单已全额退款"), 409, "订单已全额退款"),
        (AlipayConfigError("missing"), 503, "alipay_unavailable"),
        (
            AlipayUpstreamError("x", code="40004", sub_code="ACQ.TRADE_HAS_FINISHED"),
            502,
            "alipay_refund_failed:ACQ.TRADE_HAS_FINISHED",
        ),
        (AlipayUpstreamError("timeout"), 502, "alipay_refund_uncertain"),
        (AlipaySignatureError("bad"), 502, "alipay_refund_uncertain"),
    ],
)
def test_refund_error_mapping(api_client, admin_app, error, status, detail):
    with patch(
        "app.api.admin.alipay.alipay_admin.refund_order", new=AsyncMock(side_effect=error)
    ):
        resp = api_client.post("/admin-api/alipay/refunds", json={"out_trade_no": "AL1"})
    assert resp.status_code == status
    assert resp.json()["detail"] == detail
