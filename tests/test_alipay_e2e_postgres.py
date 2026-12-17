"""支付宝 APP 支付端到端：真实路由 + 真实 PostgreSQL/Redis，只把支付宝网关换成假的。

假网关不 mock 签名：用应用公钥校验每个请求，用"支付宝私钥"给应答和异步通知
签名——与线上的密码学路径一致。下单、通知、结算、查单、关单、VIP 重算全部走
生产代码和真实 SQL。

需要隔离库：PROACTIVE_E2E_DATABASE_URL（/companion_proactive_e2e，已跑迁移）与
PROACTIVE_E2E_REDIS_URL（本机）。
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import secrets
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi import FastAPI
from prisma import Prisma

from app.config import settings

APP_ID = "2021000000000e2e"
SELLER_ID = "2088000000000e2e"
NOTIFY_URL = "https://e2e.test/api/pay/alipay/notifications"
CST = timezone(timedelta(hours=8))


def _sign(key: rsa.RSAPrivateKey, content: str) -> str:
    return base64.b64encode(key.sign(content.encode(), padding.PKCS1v15(), hashes.SHA256())).decode()


def _verify(key: rsa.RSAPublicKey, content: str, signature: str) -> None:
    # 抛 InvalidSignature 即测试失败：应用签名必须能被支付宝验过。
    key.verify(base64.b64decode(signature), content.encode(), padding.PKCS1v15(), hashes.SHA256())


@dataclass
class FakeAlipay:
    """openapi.alipay.com 的替身：验应用签名、签应答、造异步通知。"""

    app_public: rsa.RSAPublicKey
    alipay_key: rsa.RSAPrivateKey
    # out_trade_no → 支付宝侧交易（用户打开收银台后才存在）
    trades: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)
    # out_request_no → 退款请求（支付宝按请求号幂等，同号只退一次）
    refunds: dict[str, dict[str, Any]] = field(default_factory=dict)
    # 下一次退款：受理并退款，但应答在网络上丢了（我方只看到连接错误）。
    lose_next_refund_response: bool = False

    def _response(self, method: str, payload: dict[str, Any]) -> httpx.Response:
        inner = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        key = method.replace(".", "_") + "_response"
        body = f'{{"{key}":{inner},"sign":"{_sign(self.alipay_key, inner)}"}}'
        return httpx.Response(200, content=body.encode(), headers={"Content-Type": "application/json"})

    async def handle(self, request: httpx.Request) -> httpx.Response:
        from app.services.payments.alipay import transport

        params = dict(parse_qsl(request.url.query.decode(), keep_blank_values=True))
        params.update(parse_qsl(request.content.decode(), keep_blank_values=True))
        assert params["app_id"] == APP_ID and params["sign_type"] == "RSA2"
        _verify(self.app_public, transport.sign_content(params), params["sign"])
        method = params["method"]
        self.calls.append(method)
        biz = json.loads(params["biz_content"])
        trade = self.trades.get(biz["out_trade_no"])
        if trade is None:
            return self._response(
                method,
                {"code": "40004", "msg": "Business Failed", "sub_code": "ACQ.TRADE_NOT_EXIST",
                 "sub_msg": "交易不存在"},
            )
        if method == "alipay.trade.query":
            return self._response(method, {"code": "10000", "msg": "Success", **trade})
        if method == "alipay.trade.refund":
            return self._refund(method, biz, trade)
        if method == "alipay.trade.fastpay.refund.query":
            refund = self.refunds.get(biz["out_request_no"])
            body = {"code": "10000", "msg": "Success", "out_trade_no": biz["out_trade_no"],
                    "out_request_no": biz["out_request_no"]}
            if refund is not None:
                body.update(refund_status="REFUND_SUCCESS", refund_amount=refund["amount"],
                            gmt_refund_pay=refund["gmt"])
            return self._response(method, body)
        if method == "alipay.trade.close":
            if trade["trade_status"] != "WAIT_BUYER_PAY":
                return self._response(
                    method, {"code": "40004", "msg": "Business Failed",
                             "sub_code": "ACQ.TRADE_STATUS_ERROR", "sub_msg": "x"},
                )
            trade["trade_status"] = "TRADE_CLOSED"
            return self._response(method, {"code": "10000", "msg": "Success",
                                           "out_trade_no": biz["out_trade_no"]})
        raise AssertionError(f"unexpected method {method}")

    def _refund(self, method: str, biz: dict[str, Any], trade: dict[str, Any]) -> httpx.Response:
        if trade["trade_status"] not in ("TRADE_SUCCESS", "TRADE_CLOSED"):
            return self._response(method, {"code": "40004", "msg": "Business Failed",
                                           "sub_code": "ACQ.TRADE_STATUS_ERROR", "sub_msg": "x"})
        first = biz["out_request_no"] not in self.refunds
        if first:
            refunded = sum(r["fen"] for r in self.refunds.values()
                           if r["out_trade_no"] == biz["out_trade_no"])
            fen = int(biz["refund_amount"].replace(".", ""))
            if refunded + fen > int(trade["total_amount"].replace(".", "")):
                return self._response(method, {"code": "40004", "msg": "Business Failed",
                                               "sub_code": "ACQ.REFUND_AMT_NOT_EQUAL_TOTAL",
                                               "sub_msg": "退款金额超限"})
            self.refunds[biz["out_request_no"]] = {
                "out_trade_no": biz["out_trade_no"], "amount": biz["refund_amount"], "fen": fen,
                "gmt": datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S"),
            }
            trade["trade_status"] = "TRADE_CLOSED"  # 全额退款后交易关闭
        if self.lose_next_refund_response:
            self.lose_next_refund_response = False
            raise httpx.ReadTimeout("refund response lost")
        refund = self.refunds[biz["out_request_no"]]
        return self._response(method, {
            "code": "10000", "msg": "Success", "out_trade_no": biz["out_trade_no"],
            "trade_no": trade.get("trade_no", ""), "buyer_logon_id": "138****0000",
            "fund_change": "Y" if first else "N", "refund_fee": refund["amount"],
            "gmt_refund_pay": refund["gmt"],
        })

    # ── 用户在支付宝里打开收银台 / 付款 ────────────────────
    def open_cashier(self, order_string: str) -> dict[str, str]:
        """模拟客户端 SDK 把 orderStr 交给支付宝：先验签，再建交易。"""
        from app.services.payments.alipay import transport

        params = dict(parse_qsl(order_string, keep_blank_values=True))
        _verify(self.app_public, transport.sign_content(params), params["sign"])
        assert params["notify_url"] == NOTIFY_URL
        biz = json.loads(params["biz_content"])
        datetime.strptime(biz["time_expire"], "%Y-%m-%d %H:%M:%S")
        self.trades[biz["out_trade_no"]] = {
            "out_trade_no": biz["out_trade_no"],
            "total_amount": biz["total_amount"],
            "trade_status": "WAIT_BUYER_PAY",
        }
        return params

    def pay(self, out_trade_no: str) -> None:
        trade = self.trades[out_trade_no]
        trade["trade_status"] = "TRADE_SUCCESS"
        trade["trade_no"] = "2026" + secrets.token_hex(12)
        trade["send_pay_date"] = datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")

    def notification(self, out_trade_no: str, /, **override: str) -> dict[str, str]:
        trade = self.trades[out_trade_no]
        params = {
            "notify_type": "trade_status_sync",
            "notify_id": secrets.token_hex(16),
            "notify_time": datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S"),
            "app_id": APP_ID,
            "seller_id": SELLER_ID,
            "charset": "utf-8",
            "version": "1.0",
            "out_trade_no": out_trade_no,
            "trade_no": trade.get("trade_no", ""),
            "trade_status": trade["trade_status"],
            "total_amount": trade["total_amount"],
            "buyer_logon_id": "138****0000",
            "gmt_payment": trade.get("send_pay_date", ""),
            "subject": "伴生 · e2e",
            **override,
        }
        from app.services.payments.alipay import transport

        params["sign"] = _sign(self.alipay_key, transport.verify_content(params))
        params["sign_type"] = "RSA2"
        return params


class _HttpxProxy:
    """只替换 transport 模块里的 httpx.AsyncClient，测试自己的 ASGI 客户端不受影响。"""

    def __init__(self, handler):
        self._transport = httpx.MockTransport(handler)

    def __getattr__(self, name):
        return getattr(httpx, name)

    def AsyncClient(self, **kwargs):  # noqa: N802 (与 httpx 同名)
        return httpx.AsyncClient(transport=self._transport, **kwargs)


@dataclass
class World:
    db: Prisma
    http: httpx.AsyncClient
    alipay: FakeAlipay
    users: list[str]

    def auth(self, user_id: str, role: str = "user") -> dict[str, str]:
        from app.services.auth import create_jwt

        return {"Authorization": f"Bearer {create_jwt(user_id, role)}"}

    async def make_user(self, *, role: str = "user") -> str:
        user = await self.db.user.create(data={"username": f"alipay-e2e-{uuid4().hex}", "role": role})
        self.users.append(user.id)
        return user.id

    async def order(self, user_id: str, product_id: str, *, expect: int = 200) -> dict[str, Any]:
        resp = await self.http.post(
            "/pay/alipay/orders", json={"product_id": product_id}, headers=self.auth(user_id)
        )
        assert resp.status_code == expect, resp.text
        return resp.json()

    async def paid_order(self, user_id: str, product_id: str) -> str:
        """下单 → 付款 → 通知到账，返回 out_trade_no。"""
        order = await self.order(user_id, product_id)
        self.alipay.open_cashier(order["order_string"])
        self.alipay.pay(order["out_trade_no"])
        assert (await self.notify(self.alipay.notification(order["out_trade_no"]))).text == "success"
        await self.settle_background()
        return order["out_trade_no"]

    async def refund(self, admin: str, out_trade_no: str) -> httpx.Response:
        return await self.http.post(
            "/admin-api/alipay/refunds", json={"out_trade_no": out_trade_no, "reason": "e2e"},
            headers=self.auth(admin, "admin"),
        )

    async def notify(self, params: dict[str, str]) -> httpx.Response:
        return await self.http.post("/pay/alipay/notifications", data=params)

    async def status(self, user_id: str, out_trade_no: str) -> httpx.Response:
        return await self.http.get(f"/pay/alipay/orders/{out_trade_no}", headers=self.auth(user_id))

    async def row(self, sql: str, *args) -> dict[str, Any]:
        rows = await self.db.query_raw(sql, *args)
        assert rows, sql
        return rows[0]

    async def age_order(self, out_trade_no: str, minutes: int) -> None:
        await self.db.execute_raw(
            "UPDATE alipay_orders SET created_at = created_at - make_interval(mins => $2::int),"
            " updated_at = updated_at - make_interval(mins => $2::int) WHERE out_trade_no = $1",
            out_trade_no, minutes,
        )

    async def settle_background(self) -> None:
        from app.services.runtime.tasks import pending_background_tasks

        pending = pending_background_tasks()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


@pytest.fixture
def trial_on_sale(monkeypatch):
    """¥1 体验已下架 (VIP_TRIAL_ON_SALE=False)；限购与发放复核的逻辑保留，测试时临时上架。"""
    from app.services import wallet as wallet_service

    monkeypatch.setattr(wallet_service, "VIP_TRIAL_ON_SALE", True)


@pytest.fixture
async def world(monkeypatch, tmp_path):
    url = os.environ.get("PROACTIVE_E2E_DATABASE_URL", "")
    redis_url = os.environ.get("PROACTIVE_E2E_REDIS_URL", "")
    if not url or not redis_url:
        pytest.skip("Alipay e2e requires isolated PostgreSQL + Redis")
    assert urlsplit(url).hostname in {"localhost", "127.0.0.1"}
    assert urlsplit(url).path == "/companion_proactive_e2e"
    assert urlsplit(redis_url).hostname in {"localhost", "127.0.0.1"}

    import app.db as app_db
    from app import redis_client
    from app.api.admin import alipay as admin_route
    from app.api.public import alipay as pay_route
    from app.services.payments.alipay import transport

    database = Prisma(datasource={"url": url}, http={"trust_env": False})
    await database.connect()
    for module in list(sys.modules.values()):
        if (getattr(module, "__name__", "") or "").startswith(("app.", "jobs.")) and isinstance(
            getattr(module, "db", None), Prisma
        ):
            monkeypatch.setattr(module, "db", database)
    monkeypatch.setattr(app_db, "db", database)
    monkeypatch.setattr(redis_client, "_client", None)
    monkeypatch.setattr(redis_client, "_pool", None)
    monkeypatch.setattr(settings, "redis_url", redis_url)

    app_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    alipay_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    (tmp_path / "app_private.pem").write_bytes(
        app_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    (tmp_path / "alipay_public.pem").write_bytes(
        alipay_key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    for name, value in {
        "jwt_secret": "alipay-e2e-" + "x" * 40,
        "alipay_enabled": True,
        "alipay_app_id": APP_ID,
        "alipay_seller_id": SELLER_ID,
        "alipay_private_key_path": str(tmp_path / "app_private.pem"),
        "alipay_public_key_path": str(tmp_path / "alipay_public.pem"),
        "alipay_notify_url": NOTIFY_URL,
    }.items():
        monkeypatch.setattr(settings, name, value)
    transport.reset_key_cache()

    alipay = FakeAlipay(app_public=app_key.public_key(), alipay_key=alipay_key)
    monkeypatch.setattr(transport, "httpx", _HttpxProxy(alipay.handle))

    fields = ("realMoneyPaymentsEnabled", "wechatPayPurchasesEnabled", "alipayPurchasesEnabled")
    gate = await database.systemconfig.find_unique(where={"id": 1})
    previous_gates = {f: bool(getattr(gate, f, False)) for f in fields}
    # 只开支付宝：同时证明三个渠道的开关互不牵连。
    gates = {"realMoneyPaymentsEnabled": False, "wechatPayPurchasesEnabled": False,
             "alipayPurchasesEnabled": True}
    await database.systemconfig.upsert(
        where={"id": 1}, data={"create": {"id": 1, **gates}, "update": gates}
    )

    app = FastAPI()
    app.include_router(pay_route.router)
    app.include_router(admin_route.router)
    users: list[str] = []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://e2e.test"
    ) as http:
        world = World(database, http, alipay, users)
        try:
            yield world
        finally:
            await world.settle_background()
            if users:
                await database.execute_raw(
                    "DELETE FROM alipay_notifications WHERE out_trade_no IN "
                    "(SELECT out_trade_no FROM alipay_orders WHERE user_id = ANY($1::text[]))",
                    users,
                )
                await database.execute_raw(
                    "DELETE FROM wallet_ledger WHERE user_id = ANY($1::text[])", users
                )
                await database.execute_raw("DELETE FROM users WHERE id = ANY($1::text[])", users)
            await database.systemconfig.update(where={"id": 1}, data=previous_gates)
            await redis_client.close_redis()
            transport.reset_key_cache()
            await database.disconnect()


# ── 用例 ───────────────────────────────────────────────────────


async def test_buy_vip_and_tickets_via_notification(world: World):
    user = await world.make_user()

    vip = await world.order(user, "ali.vip.month")
    assert vip["amount_fen"] == 990
    params = world.alipay.open_cashier(vip["order_string"])
    biz = json.loads(params["biz_content"])
    assert biz["total_amount"] == "9.90" and biz["product_code"] == "QUICK_MSECURITY_PAY"
    assert (await world.status(user, vip["out_trade_no"])).json()["status"] == "created"

    world.alipay.pay(vip["out_trade_no"])
    notice = world.alipay.notification(vip["out_trade_no"])
    resp = await world.notify(notice)
    assert resp.status_code == 200 and resp.text == "success"
    await world.settle_background()

    state = (await world.status(user, vip["out_trade_no"])).json()
    assert state["status"] == "granted" and state["vip_is_active"]
    order = await world.row(
        "SELECT trade_no, paid_amount_fen, raw_payload::text AS raw FROM alipay_orders "
        "WHERE out_trade_no = $1", vip["out_trade_no"],
    )
    assert order["paid_amount_fen"] == 990 and order["trade_no"]
    assert "138****0000" not in order["raw"], "买家账号不能落库"
    wallet = await world.row("SELECT vip_until FROM user_wallets WHERE user_id = $1", user)
    assert wallet["vip_until"] is not None

    # 同一通知重放：仍回 success，不重复发放。
    again = await world.notify(notice)
    assert again.text == "success"

    tickets = await world.order(user, "ali.ticket.80")
    world.alipay.open_cashier(tickets["order_string"])
    world.alipay.pay(tickets["out_trade_no"])
    assert (await world.notify(world.alipay.notification(tickets["out_trade_no"]))).text == "success"
    # 支付宝重推一条新 notify_id 的同一笔：业务层按订单幂等。
    assert (await world.notify(world.alipay.notification(tickets["out_trade_no"]))).text == "success"
    ledger = await world.row(
        "SELECT COUNT(*)::int AS n FROM wallet_ledger "
        "WHERE user_id = $1 AND source = 'alipay'", user,
    )
    assert ledger["n"] == 1
    balance = await world.row("SELECT ticket_balance FROM user_wallets WHERE user_id = $1", user)
    assert int(balance["ticket_balance"]) >= 80


async def test_forged_or_mismatched_notifications_never_grant(world: World):
    user = await world.make_user()
    order = await world.order(user, "ali.ticket.10")
    world.alipay.open_cashier(order["order_string"])
    world.alipay.pay(order["out_trade_no"])

    # 1. 签名后篡改金额 → 验签失败
    tampered = world.alipay.notification(order["out_trade_no"])
    tampered["total_amount"] = "0.01"
    resp = await world.notify(tampered)
    assert resp.status_code == 400 and resp.text == "fail"

    # 2. 合法签名但发给别的应用 → 拒绝
    other_app = world.alipay.notification(order["out_trade_no"], app_id="2021999999999999")
    assert (await world.notify(other_app)).text == "fail"

    # 3. 合法签名、金额不符 → 落 failed，不发放，回 success 让支付宝停推
    wrong_amount = world.alipay.notification(order["out_trade_no"], total_amount="2.00")
    assert (await world.notify(wrong_amount)).text == "success"
    row = await world.row(
        "SELECT status, fail_reason FROM alipay_orders WHERE out_trade_no = $1", order["out_trade_no"]
    )
    assert row == {"status": "failed", "fail_reason": "amount_mismatch"}
    ledger = await world.row(
        "SELECT COUNT(*)::int AS n FROM wallet_ledger WHERE user_id = $1 AND source = 'alipay'", user
    )
    assert ledger["n"] == 0

    # 4. 未知订单号 → 回 success（不让支付宝无限重推），不产生任何发放
    unknown = world.alipay.notification(order["out_trade_no"], out_trade_no="AL_NOT_OURS")
    assert (await world.notify(unknown)).text == "success"


async def test_notification_without_seller_id_is_rejected(world: World):
    user = await world.make_user()
    order = await world.order(user, "ali.ticket.10")
    world.alipay.open_cashier(order["order_string"])
    world.alipay.pay(order["out_trade_no"])
    notice = world.alipay.notification(order["out_trade_no"], seller_id="")
    resp = await world.notify(notice)
    assert resp.status_code == 400 and resp.text == "fail"
    row = await world.row("SELECT status FROM alipay_orders WHERE out_trade_no = $1", order["out_trade_no"])
    assert row["status"] == "created"


async def test_order_rate_limit_window_always_expires(world: World):
    from app.redis_client import get_redis
    from app.services.payments.rate_limit import incr_window

    redis = await get_redis()
    key = f"alipay-e2e:rate:{uuid4().hex}"
    # 模拟旧写法留下的无 TTL 计数：下一次计数要把过期时间补上。
    await redis.set(key, 3)
    assert await incr_window(redis, key, seconds=60) == 4
    assert 0 < await redis.ttl(key) <= 60
    assert await incr_window(redis, key, seconds=60) == 5
    await redis.delete(key)


async def test_seller_mismatch_is_rejected(world: World):
    user = await world.make_user()
    order = await world.order(user, "ali.ticket.10")
    world.alipay.open_cashier(order["order_string"])
    world.alipay.pay(order["out_trade_no"])
    notice = world.alipay.notification(order["out_trade_no"], seller_id="2088111111111111")
    assert (await world.notify(notice)).text == "success"
    row = await world.row(
        "SELECT status, fail_reason FROM alipay_orders WHERE out_trade_no = $1", order["out_trade_no"]
    )
    assert row == {"status": "failed", "fail_reason": "seller_id_mismatch"}


async def test_trial_off_sale_is_rejected(world: World):
    """¥1 体验下架：旧版 App 直接下体验单也 409，不建单。"""
    user = await world.make_user()
    await world.order(user, "ali.vip.trial", expect=409)
    count = await world.row("SELECT count(*)::int AS n FROM alipay_orders WHERE user_id = $1", user)
    assert count["n"] == 0


async def test_trial_is_once_per_account_even_with_two_open_orders(world: World, trial_on_sale):
    user = await world.make_user()
    first = await world.order(user, "ali.vip.trial")
    second = await world.order(user, "ali.vip.trial")  # 先下两单再分别付款
    for order in (first, second):
        world.alipay.open_cashier(order["order_string"])
        world.alipay.pay(order["out_trade_no"])
        assert (await world.notify(world.alipay.notification(order["out_trade_no"]))).text == "success"
    await world.settle_background()

    statuses = [
        (await world.row("SELECT status, fail_reason FROM alipay_orders WHERE out_trade_no = $1",
                         o["out_trade_no"]))
        for o in (first, second)
    ]
    assert statuses[0]["status"] == "granted"
    assert statuses[1] == {"status": "failed", "fail_reason": "trial_already_used"}
    # 已体验 + 当前是 VIP：再下单直接 409。
    await world.order(user, "ali.vip.trial", expect=409)


async def test_trial_paid_after_becoming_vip_elsewhere_is_not_granted(world: World, trial_on_sale):
    """下体验单时还不是会员，付款前在别的渠道买了会员：结算按下单同一判据拒发。"""
    user = await world.make_user()
    order = await world.order(user, "ali.vip.trial")
    await world.db.execute_raw(
        "UPDATE user_wallets SET vip_until = NOW() + INTERVAL '30 days' WHERE user_id = $1", user
    )
    world.alipay.open_cashier(order["order_string"])
    world.alipay.pay(order["out_trade_no"])
    assert (await world.notify(world.alipay.notification(order["out_trade_no"]))).text == "success"
    await world.settle_background()
    row = await world.row(
        "SELECT status, fail_reason FROM alipay_orders WHERE out_trade_no = $1", order["out_trade_no"]
    )
    assert row == {"status": "failed", "fail_reason": "trial_already_used"}
    wallet = await world.row("SELECT vip_trial_used FROM user_wallets WHERE user_id = $1", user)
    assert wallet["vip_trial_used"] is False


async def test_lost_notification_is_settled_by_reconcile_and_stale_orders_close(world: World):
    from app.services.payments.alipay import reconcile

    user = await world.make_user()
    paid = await world.order(user, "ali.vip.quarter")
    world.alipay.open_cashier(paid["order_string"])
    world.alipay.pay(paid["out_trade_no"])  # 付了，但通知丢了

    never_opened = await world.order(user, "ali.ticket.10")  # 从没打开收银台
    abandoned = await world.order(user, "ali.ticket.80")  # 打开了没付
    world.alipay.open_cashier(abandoned["order_string"])

    for order in (paid, never_opened, abandoned):
        await world.age_order(order["out_trade_no"], 5)
    counts = await reconcile.reconcile_pending_orders()
    assert counts["settled"] == 1 and counts["failed"] == 0
    assert (await world.status(user, paid["out_trade_no"])).json()["status"] == "granted"

    # 超过关单阈值：没开过收银台的直接关；开了没付的先调支付宝关单再落 closed。
    for order in (never_opened, abandoned):
        await world.age_order(order["out_trade_no"], reconcile.CLOSE_AFTER_MINUTES + 1)
    counts = await reconcile.reconcile_pending_orders()
    assert counts["closed"] == 2 and counts["failed"] == 0
    assert world.alipay.trades[abandoned["out_trade_no"]]["trade_status"] == "TRADE_CLOSED"
    for order in (never_opened, abandoned):
        assert (await world.status(user, order["out_trade_no"])).json()["status"] == "closed"


async def test_payment_after_local_close_still_grants(world: World):
    """关单与付款竞态：我方已 closed，支付宝随后确认付款成功，必须照常发放。"""
    from app.services.payments.alipay import orders

    user = await world.make_user()
    order = await world.order(user, "ali.ticket.10")
    world.alipay.open_cashier(order["order_string"])
    await orders.mark_order_closed(order["out_trade_no"], reason="test")
    world.alipay.pay(order["out_trade_no"])
    assert (await world.notify(world.alipay.notification(order["out_trade_no"]))).text == "success"
    assert (await world.status(user, order["out_trade_no"])).json()["status"] == "granted"


async def test_order_access_and_switches(world: World, monkeypatch):
    owner = await world.make_user()
    stranger = await world.make_user()
    order = await world.order(owner, "ali.ticket.10")
    assert (await world.status(stranger, order["out_trade_no"])).status_code == 404
    await world.order(owner, "ali.nope", expect=404)

    await world.db.systemconfig.update(where={"id": 1}, data={"alipayPurchasesEnabled": False})
    await world.order(owner, "ali.ticket.10", expect=403)

    monkeypatch.setattr(settings, "alipay_enabled", False)
    await world.order(owner, "ali.ticket.10", expect=503)


# ── 后台退款 ───────────────────────────────────────────────────


async def test_admin_refunds_vip_once_and_revokes_membership(world: World):
    user = await world.make_user()
    admin = await world.make_user(role="admin")
    out_trade_no = await world.paid_order(user, "ali.vip.month")
    assert (await world.status(user, out_trade_no)).json()["vip_is_active"]

    # 普通用户不能调后台退款。
    forbidden = await world.http.post(
        "/admin-api/alipay/refunds", json={"out_trade_no": out_trade_no}, headers=world.auth(user)
    )
    assert forbidden.status_code == 403

    resp = await world.refund(admin, out_trade_no)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "success" and body["replay"] is False
    state = (await world.status(user, out_trade_no)).json()
    assert state["status"] == "refunded" and not state["vip_is_active"]

    # 后台双击：回放同一张退款单，支付宝侧只有一笔退款。
    again = await world.refund(admin, out_trade_no)
    assert again.status_code == 409  # 订单已是 refunded
    assert len(world.alipay.refunds) == 1
    (refund,) = world.alipay.refunds.values()
    assert refund["amount"] == "9.90"

    row = await world.row(
        "SELECT r.status, r.actor_id, r.raw_payload::text AS raw, o.refunded_fen "
        "FROM alipay_refunds r JOIN alipay_orders o USING (out_trade_no) "
        "WHERE r.out_trade_no = $1", out_trade_no,
    )
    assert row["status"] == "success" and row["actor_id"] == admin
    assert row["refunded_fen"] == 990
    assert "138****0000" not in row["raw"], "付款人账号不能落库"

    listing = await world.http.get(
        "/admin-api/alipay/orders", params={"user_id": user}, headers=world.auth(admin, "admin")
    )
    assert listing.status_code == 200
    (item,) = listing.json()["items"]
    assert item["status"] == "refunded" and item["refund_status"] == "success"
    assert item["notification_count"] == 1


async def test_ticket_refund_takes_back_what_is_left(world: World):
    from app.services import wallet

    user = await world.make_user()
    admin = await world.make_user(role="admin")
    out_trade_no = await world.paid_order(user, "ali.ticket.80")
    # 用户已经花掉一部分，只剩 30。
    await world.db.execute_raw(
        "UPDATE user_wallets SET ticket_balance = $2 WHERE user_id = $1",
        user, wallet.ticket_subunits(30),
    )
    resp = await world.refund(admin, out_trade_no)
    assert resp.status_code == 200 and resp.json()["status"] == "success"

    balance = await world.row("SELECT ticket_balance FROM user_wallets WHERE user_id = $1", user)
    assert int(balance["ticket_balance"]) == 0
    ledger = await world.row(
        "SELECT delta, source_id FROM wallet_ledger WHERE user_id = $1 AND source = 'alipay_refund'",
        user,
    )
    assert ledger["delta"] == -wallet.ticket_subunits(30)
    assert ledger["source_id"] == resp.json()["out_request_no"]


async def test_lost_refund_response_is_settled_by_reconcile_without_double_refund(world: World):
    from app.services.payments.alipay import refunds

    user = await world.make_user()
    admin = await world.make_user(role="admin")
    out_trade_no = await world.paid_order(user, "ali.vip.quarter")

    world.alipay.lose_next_refund_response = True
    resp = await world.refund(admin, out_trade_no)
    assert resp.status_code == 502 and resp.json()["detail"] == "alipay_refund_uncertain"
    # 支付宝其实已经退了，但我方不确定：不回收权益，退款单留在 pending。
    assert (await world.status(user, out_trade_no)).json()["vip_is_active"]
    pending = await world.row(
        "SELECT out_request_no, status FROM alipay_refunds WHERE out_trade_no = $1", out_trade_no
    )
    assert pending["status"] == "pending"

    await world.db.execute_raw(
        "UPDATE alipay_refunds SET updated_at = updated_at - interval '5 minutes' "
        "WHERE out_trade_no = $1", out_trade_no,
    )
    counts = await refunds.reconcile_pending_refunds()
    assert counts["settled"] == 1 and counts["failed"] == 0
    state = (await world.status(user, out_trade_no)).json()
    assert state["status"] == "refunded" and not state["vip_is_active"]
    assert list(world.alipay.refunds) == [pending["out_request_no"]]


async def test_admin_retry_after_lost_response_reuses_request_no(world: World):
    user = await world.make_user()
    admin = await world.make_user(role="admin")
    out_trade_no = await world.paid_order(user, "ali.ticket.10")

    world.alipay.lose_next_refund_response = True
    assert (await world.refund(admin, out_trade_no)).status_code == 502
    # 管理员再点一次：原请求号重提，支付宝回 fund_change=N，查询确认后收尾。
    retry = await world.refund(admin, out_trade_no)
    assert retry.status_code == 200, retry.text
    assert retry.json()["status"] == "success" and retry.json()["replay"] is True
    assert len(world.alipay.refunds) == 1
    assert world.alipay.calls.count("alipay.trade.fastpay.refund.query") == 1


async def test_rejected_refund_fails_cleanly_and_can_be_retried(world: World):
    user = await world.make_user()
    admin = await world.make_user(role="admin")
    out_trade_no = await world.paid_order(user, "ali.ticket.10")

    world.alipay.trades[out_trade_no]["trade_status"] = "WAIT_BUYER_PAY"  # 支付宝侧不让退
    resp = await world.refund(admin, out_trade_no)
    assert resp.status_code == 502
    assert resp.json()["detail"] == "alipay_refund_failed:ACQ.TRADE_STATUS_ERROR"
    failed = await world.row(
        "SELECT status, fail_reason FROM alipay_refunds WHERE out_trade_no = $1", out_trade_no
    )
    assert failed == {"status": "failed", "fail_reason": "ACQ.TRADE_STATUS_ERROR"}
    assert (await world.status(user, out_trade_no)).json()["status"] == "granted"

    world.alipay.trades[out_trade_no]["trade_status"] = "TRADE_SUCCESS"
    retry = await world.refund(admin, out_trade_no)
    assert retry.status_code == 200 and retry.json()["status"] == "success"
    rows = await world.db.query_raw(
        "SELECT status FROM alipay_refunds WHERE out_trade_no = $1 ORDER BY created_at", out_trade_no
    )
    assert [r["status"] for r in rows] == ["failed", "success"]


async def test_failed_order_refund_returns_money_only(world: World):
    """金额不符被拒发的订单：原路退钱，不动钱包。"""
    user = await world.make_user()
    admin = await world.make_user(role="admin")
    order = await world.order(user, "ali.ticket.10")
    world.alipay.open_cashier(order["order_string"])
    world.alipay.pay(order["out_trade_no"])
    # 支付宝侧实收 2.00（与我方订单价不符）：结算拒发，落 failed。
    world.alipay.trades[order["out_trade_no"]]["total_amount"] = "2.00"
    assert (await world.notify(world.alipay.notification(order["out_trade_no"]))).text == "success"
    row = await world.row(
        "SELECT status FROM alipay_orders WHERE out_trade_no = $1", order["out_trade_no"]
    )
    assert row["status"] == "failed"

    resp = await world.refund(admin, order["out_trade_no"])
    assert resp.status_code == 200 and resp.json()["status"] == "success"
    (refund,) = world.alipay.refunds.values()
    assert refund["amount"] == "2.00", "原路退回用户实际付的钱"
    ledger = await world.row(
        "SELECT COUNT(*)::int AS n FROM wallet_ledger WHERE user_id = $1", user
    )
    assert ledger["n"] == 0


async def test_merchant_platform_refund_notification_revokes_membership(world: World):
    """运营在支付宝商家平台直接退款：退款通知到达后补建退款单并收回 VIP。"""
    user = await world.make_user()
    out_trade_no = await world.paid_order(user, "ali.vip.month")
    # 我方先有一张结果不确定、支付宝从没受理的 pending 单（后台退款超时留下的）。
    await world.db.execute_raw(
        "INSERT INTO alipay_refunds (out_request_no, out_trade_no, user_id, amount_fen, status)"
        " VALUES ('AROURS1', $1, $2, 990, 'pending')", out_trade_no, user,
    )
    world.alipay.trades[out_trade_no]["trade_status"] = "TRADE_CLOSED"
    notice = world.alipay.notification(
        out_trade_no, out_biz_no="HZRF001", refund_fee="9.90",
        gmt_refund="2026-12-08 10:34:44.340",
    )
    assert (await world.notify(notice)).text == "success"
    state = (await world.status(user, out_trade_no)).json()
    assert state["status"] == "refunded" and not state["vip_is_active"]
    rows = await world.db.query_raw(
        "SELECT out_request_no, status, reason, fail_reason FROM alipay_refunds"
        " WHERE out_trade_no = $1 ORDER BY out_request_no", out_trade_no,
    )
    assert rows == [
        {"out_request_no": "AROURS1", "status": "failed", "reason": None,
         "fail_reason": "superseded_by_platform_refund"},
        {"out_request_no": "HZRF001", "status": "success", "reason": "merchant_platform",
         "fail_reason": None},
    ]
    # 支付宝重推（新 notify_id）：幂等，不再扣第二次。
    again = world.alipay.notification(out_trade_no, out_biz_no="HZRF001", refund_fee="9.90")
    assert (await world.notify(again)).text == "success"
    assert world.alipay.refunds == {}, "全程没有调用退款接口"


async def test_admin_order_detail_and_exception_summary(world: World, trial_on_sale):
    """后台能看到一笔钱的完整经过，以及需要人工处理的异常。"""
    user = await world.make_user()
    admin = await world.make_user(role="admin")
    headers = world.auth(admin, "admin")
    refunded = await world.paid_order(user, "ali.ticket.80")
    assert (await world.refund(admin, refunded)).json()["status"] == "success"

    resp = await world.http.get(f"/admin-api/alipay/orders/{refunded}", headers=headers)
    assert resp.status_code == 200, resp.text
    detail = resp.json()
    assert detail["order"]["status"] == "refunded" and detail["username"].startswith("alipay-e2e-")
    assert [n["kind"] for n in detail["notifications"]] == ["TRADE_SUCCESS"]
    assert detail["notifications"][0]["processed_at"]
    assert "buyer_logon_id" not in detail["notifications"][0]["payload"]
    (refund,) = detail["refunds"]
    assert refund["status"] == "success" and refund["actor_id"] == admin
    # 发放 +80 与退款扣回 -80 两条流水都挂在这笔订单下。
    assert [(e["source"], e["delta"]) for e in detail["ledger"]] == [
        ("alipay", 80), ("alipay_refund", -80)
    ]
    missing = await world.http.get("/admin-api/alipay/orders/AL404", headers=headers)
    assert missing.status_code == 404
    forbidden = await world.http.get(f"/admin-api/alipay/orders/{refunded}", headers=world.auth(user))
    assert forbidden.status_code == 403

    # 部分退款通知：不自动收回，落进"退款通知没有对应退款单"。
    partial = await world.paid_order(user, "ali.vip.month")
    notice = world.alipay.notification(partial, out_biz_no="HZPART1", refund_fee="5.00")
    assert (await world.notify(notice)).text == "success"
    # 下单后体验资格被用掉再付款：钱收了没发货，落进 paid_not_granted。
    other = await world.make_user()
    trial = await world.order(other, "ali.vip.trial")
    await world.db.execute_raw(
        "UPDATE user_wallets SET vip_trial_used = TRUE WHERE user_id = $1", other
    )
    world.alipay.open_cashier(trial["order_string"])
    world.alipay.pay(trial["out_trade_no"])
    assert (await world.notify(world.alipay.notification(trial["out_trade_no"]))).text == "success"
    # 卡住的退款单：建单超过 30 分钟仍 pending。
    await world.db.execute_raw(
        "INSERT INTO alipay_refunds (out_request_no, out_trade_no, user_id, amount_fen, status,"
        " created_at) VALUES ('ARSTUCK1', $1, $2, 990, 'pending',"
        " CURRENT_TIMESTAMP - make_interval(mins => 31))", partial, user,
    )

    resp = await world.http.get("/admin-api/alipay/exceptions", headers=headers)
    assert resp.status_code == 200, resp.text
    groups = {g["kind"]: g for g in resp.json()["groups"]}
    assert set(groups) == {
        "paid_not_granted", "notification_error", "orphan_notification",
        "refund_stuck", "refund_failed", "refund_unmatched",
    }
    unmatched = [i for i in groups["refund_unmatched"]["items"] if i["out_trade_no"] == partial]
    assert [i["detail"] for i in unmatched] == ["HZPART1"]
    stuck = [i["ref"] for i in groups["refund_stuck"]["items"] if i["out_trade_no"] == partial]
    assert stuck == ["ARSTUCK1"]
    failed = [i for i in groups["paid_not_granted"]["items"]
              if i["out_trade_no"] == trial["out_trade_no"]]
    assert [(i["status"], i["detail"]) for i in failed] == [("failed", "trial_already_used")]
    # 正常退掉的订单不出现在任何异常里。
    assert all(i["out_trade_no"] != refunded for g in groups.values() for i in g["items"])


async def test_official_bill_reconcile_records_diffs_without_touching_orders(world: World, monkeypatch):
    """官方对账单核对：账单与我方订单 / 退款单逐笔比对，差异落库供后台处理，不改账。"""
    from app.services.payments import bills
    from app.services.payments.alipay import bills as alipay_bills
    from app.services.payments.bills import BillEntry

    user = await world.make_user()
    admin = await world.make_user(role="admin")
    headers = world.auth(admin, "admin")
    # 挑一个远离"今天"的账单日，别的用例当天的订单不会混进来。
    bill_date = datetime.now(CST).date() - timedelta(days=60)
    start, _ = bills._utc_window(bill_date)
    matched = await world.paid_order(user, "ali.ticket.80")
    mismatched = await world.paid_order(user, "ali.vip.month")
    refunded = await world.paid_order(user, "ali.ticket.10")
    missing = await world.paid_order(user, "ali.ticket.10")
    unpaid = (await world.order(user, "ali.ticket.80"))["out_trade_no"]
    refund = await world.refund(admin, refunded)
    assert refund.json()["status"] == "success", refund.text
    out_request_no = refund.json()["out_request_no"]
    paid = [matched, mismatched, refunded, missing]
    await world.db.execute_raw(
        "UPDATE alipay_orders SET success_time = $2::timestamp WHERE out_trade_no = ANY($1::text[])",
        paid, start + timedelta(hours=2),
    )
    await world.db.execute_raw(
        "UPDATE alipay_refunds SET success_time = $2::timestamp WHERE out_request_no = $1",
        out_request_no, start + timedelta(hours=3),
    )
    before = await world.db.query_raw(
        "SELECT out_trade_no, status, refunded_fen FROM alipay_orders"
        " WHERE out_trade_no = ANY($1::text[]) ORDER BY out_trade_no", paid + [unpaid],
    )

    bill: dict[str, Any] = {"entries": None}

    async def fake_fetch(day):
        if day != bill_date:
            return None
        if isinstance(bill["entries"], Exception):
            raise bill["entries"]
        return bill["entries"]

    monkeypatch.setattr(alipay_bills, "fetch_trade_bill", fake_fetch)
    days = [bill_date - timedelta(days=offset) for offset in range(3)]
    cleanup = "DELETE FROM {} WHERE channel = 'alipay' AND bill_date = ANY($1::date[])"
    for table in ("payment_bill_diffs", "payment_bill_runs"):
        await world.db.execute_raw(cleanup.format(table), [d.isoformat() for d in days])

    async def reconcile(expect: int = 200) -> dict[str, Any]:
        resp = await world.http.post(
            f"/admin-api/alipay/bills/{bill_date.isoformat()}/reconcile", headers=headers
        )
        assert resp.status_code == expect, resp.text
        return resp.json()

    async def listing(**params) -> dict[str, Any]:
        resp = await world.http.get("/admin-api/alipay/bills", params=params, headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        return {
            "run": next(r for r in body["runs"] if r["bill_date"] == bill_date.isoformat()),
            "diffs": {(d["kind"], d["ref"]): d for d in body["diffs"]
                      if d["bill_date"] == bill_date.isoformat()},
        }

    try:
        # 账单下载失败：记一条 failed 带原因，后台 502。
        bill["entries"] = RuntimeError("network down")
        assert (await reconcile(502))["detail"] == "bill_download_failed:RuntimeError"
        assert (await listing())["run"]["status"] == "failed"
        # 账单格式不对：整份不核。
        bill["entries"] = bills.BillFormatError("账单缺少列: 订单金额")
        assert (await reconcile(502))["detail"].startswith("bill_format_error:")

        # 支付宝说没账单、我方当天却有成交：先当"还没生成"重试两次，之后按空账单核对。
        bill["entries"] = None
        assert await reconcile() == {"status": "pending", "diff_count": 0}
        assert await reconcile() == {"status": "pending", "diff_count": 0}
        empty = await reconcile()
        assert empty["status"] == "ok" and empty["diff_count"] == 5
        kinds = {key[0] for key in (await listing())["diffs"]}
        assert kinds == {"missing_in_bill", "refund_missing_in_bill"}

        bill["entries"] = [
            BillEntry("payment", matched, "T1", None, 800, fee_fen=5),
            BillEntry("payment", matched, "T1", None, 800, fee_fen=5),
            BillEntry("payment", mismatched, "T2", None, 3800, fee_fen=23),
            BillEntry("payment", refunded, "T3", None, 100, fee_fen=1),
            BillEntry("payment", unpaid, "T4", None, 800),
            BillEntry("payment", "ALGHOST1", "T5", None, 500),
            BillEntry("refund", refunded, "T3", out_request_no, 100, fee_fen=1),
            BillEntry("refund", mismatched, "T2", "HZPART9", 1000),
        ]
        result = await reconcile()
        assert result == {"status": "ok", "diff_count": 6}
        state = await listing()
        assert set(state["diffs"]) == {
            ("duplicate_in_bill", f"payment:{matched}"),
            ("amount_mismatch", mismatched),
            ("not_recorded", unpaid),
            ("unknown_order", "ALGHOST1"),
            ("missing_in_bill", missing),
            ("unknown_refund", "HZPART9"),
        }, "上一轮按空账单核出的差异必须被整批替换"
        diff = state["diffs"][("amount_mismatch", mismatched)]
        assert (diff["bill_amount_fen"], diff["our_amount_fen"], diff["our_status"]) == (
            3800, 990, "granted"
        )
        assert state["diffs"][("not_recorded", unpaid)]["our_status"] == "created"
        assert state["diffs"][("unknown_order", "ALGHOST1")]["detail"] == "T5"
        run = state["run"]
        # 汇总按账单原样统计（重复行也算），与渠道后台的数字一致。
        assert (run["payment_count"], run["payment_fen"]) == (6, 6800)
        assert (run["refund_count"], run["refund_fen"], run["fee_fen"]) == (2, 1100, 33)
        assert run["attempts"] == 2 and run["error"] is None  # 连续两次 ok

        # 标记已处理：普通用户不行；处理过的差异重核后保留，未处理的按新账单替换。
        forbidden = await world.http.post(
            f"/admin-api/alipay/bills/diffs/{diff['id']}/resolve", json={},
            headers=world.auth(user),
        )
        assert forbidden.status_code == 403
        resolved = await world.http.post(
            f"/admin-api/alipay/bills/diffs/{diff['id']}/resolve",
            json={"note": "已在商家平台核实"}, headers=headers,
        )
        assert resolved.status_code == 204, resolved.text
        again = await world.http.post(
            f"/admin-api/alipay/bills/diffs/{diff['id']}/resolve", json={}, headers=headers
        )
        assert again.status_code == 404
        bill["entries"] = [e for e in bill["entries"] if e.out_trade_no != "ALGHOST1"]
        assert (await reconcile())["diff_count"] == 5
        open_diffs = (await listing())["diffs"]
        assert ("unknown_order", "ALGHOST1") not in open_diffs
        assert ("amount_mismatch", mismatched) not in open_diffs
        kept = (await listing(include_resolved="true"))["diffs"][("amount_mismatch", mismatched)]
        assert kept["id"] == diff["id"] and kept["resolved_by"] == admin
        assert kept["resolution_note"] == "已在商家平台核实" and kept["resolved_at"]

        # cron：已核成的那天跳过，前两天支付宝没账单、我方也没成交 → no_bill。
        counts = await bills.reconcile_recent("alipay", today=bill_date + timedelta(days=1))
        assert counts == {"checked": 2, "diffs": 0, "pending": 0, "failed": 0}
        runs = {r["bill_date"]: r["status"] for r in
                (await world.http.get("/admin-api/alipay/bills", headers=headers)).json()["runs"]}
        assert [runs[d.isoformat()] for d in days] == ["ok", "no_bill", "no_bill"]

        # 只核对、不改账。
        after = await world.db.query_raw(
            "SELECT out_trade_no, status, refunded_fen FROM alipay_orders"
            " WHERE out_trade_no = ANY($1::text[]) ORDER BY out_trade_no", paid + [unpaid],
        )
        assert after == before
        assert (await world.http.post(
            "/admin-api/alipay/bills/2000-01-01/reconcile", headers=headers
        )).status_code == 422
    finally:
        for table in ("payment_bill_diffs", "payment_bill_runs"):
            await world.db.execute_raw(cleanup.format(table), [d.isoformat() for d in days])
