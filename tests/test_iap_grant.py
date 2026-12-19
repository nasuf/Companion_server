"""IAP 到账服务（grant.py）：幂等、消耗型到账、订阅激活。

DB 用最小 fake（tx()/query_raw/execute_raw），Apple 校验/钱包/VIP 发放在
seam 处 monkeypatch，不碰真实网络与库。
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.services.payments import grant


class _FakeTx:
    def __init__(self, db: "_FakeDb"):
        self._db = db

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def query_raw(self, query: str, *args):
        return self._db._query(query, args)

    async def execute_raw(self, query: str, *args):
        return self._db._execute(query, args)


class _FakeDb:
    def __init__(self, *, existing=None, insert_returns=None, locked_status="granted", trial_used=False):
        self.existing = existing  # _find_transaction 结果行 or None
        self.trial_used = trial_used
        self.insert_returns = [{"id": "row1"}] if insert_returns is None else insert_returns
        self.locked_status = locked_status
        self.vip_until_written = "unset"
        self.iap_insert_args: tuple | None = None
        self.sub_state_args: tuple | None = None
        self.calls: list[tuple[str, str]] = []
        self.vip_until: datetime | None = None
        self._iap_rows: list[dict[str, Any]] = []

    def tx(self):
        return _FakeTx(self)

    async def query_raw(self, query: str, *args):
        return self._query(query, args)

    async def execute_raw(self, query: str, *args):
        return self._execute(query, args)

    def _query(self, query: str, args):
        self.calls.append(("q", query))
        if "SELECT status, kind, product_id, user_id" in query:
            return [self.existing] if self.existing else []
        if "INSERT INTO iap_transactions" in query:
            self.iap_insert_args = args
            self._iap_rows.append(
                {
                    "product_id": args[4],
                    "kind": args[5],
                    "quantity": args[8],
                    "purchase_date": args[9],
                    "expires_date": args[10],
                    "status": "pending",
                }
            )
            return list(self.insert_returns)
        if "SELECT status FROM iap_transactions" in query and "FOR UPDATE" in query:
            return [{"status": self.locked_status}]
        if "kind = $2" in query and len(args) >= 2 and args[1] == grant.catalog.KIND_CONSUMABLE:
            return [
                {
                    "product_id": row["product_id"],
                    "quantity": row["quantity"],
                    "purchase_date": row["purchase_date"],
                }
                for row in self._iap_rows
                if row["status"] == "granted" and row["kind"] == grant.catalog.KIND_CONSUMABLE
            ]
        if "MAX(expires_date)" in query and "kind = $2" in query:
            expires = [
                row["expires_date"]
                for row in self._iap_rows
                if row["status"] == "granted" and row["kind"] == grant.catalog.KIND_SUBSCRIPTION
            ]
            return [{"max_expires": max(expires) if expires else None}]
        if "SELECT vip_trial_used FROM user_wallets" in query:
            return [{"vip_trial_used": self.trial_used}]
        if "SELECT vip_until FROM user_wallets" in query:
            return [{"vip_until": self.vip_until}]
        return []

    def _execute(self, query: str, args):
        self.calls.append(("e", query))
        if "UPDATE iap_transactions" in query and "status = 'granted'" in query:
            for row in self._iap_rows:
                row["status"] = "granted"
        if "UPDATE user_wallets" in query and "vip_until" in query:
            self.vip_until_written = args[1]
            self.vip_until = grant._as_utc(args[1])
        if "INSERT INTO iap_subscription_state" in query:
            self.sub_state_args = args
        return 1


def _payload(product_id: str, *, txn="t1", otxn="t1", expires_ms=None, quantity=1):
    return SimpleNamespace(
        productId=product_id,
        transactionId=txn,
        originalTransactionId=otxn,
        webOrderLineItemId=None,
        expiresDate=expires_ms,
        purchaseDate=1_700_000_000_000,
        quantity=quantity,
        type=SimpleNamespace(value="Consumable"),
        environment="Sandbox",
    )


@pytest.fixture(autouse=True)
def close_unexecuted_background_test_coroutines():
    yield
    for coro in getattr(grant, "_bg_coros_for_tests", []):
        coro.close()
    grant._bg_coros_for_tests = []


def _wire(monkeypatch, fake_db, *, fetch_payload):
    monkeypatch.setattr(grant, "db", fake_db)
    monkeypatch.setattr(
        grant.apple_env,
        "fetch_and_verify_transaction",
        AsyncMock(return_value=(fetch_payload, "Sandbox")),
    )
    monkeypatch.setattr(
        grant.apple_env,
        "env_strings_to_try",
        lambda: ["Sandbox"],
    )
    monkeypatch.setattr(
        grant.apple_env,
        "verify_signed_transaction",
        lambda jws, env: fetch_payload,
    )
    grant._bg_coros_for_tests = []

    def _fire(coro):
        grant._bg_coros_for_tests.append(coro)

    monkeypatch.setattr(grant, "fire_background", _fire)
    import app.services.vip.entitlements as entitlements

    monkeypatch.setattr(entitlements, "db", fake_db)
    monkeypatch.setattr(grant.wallet, "ensure_wallet", AsyncMock())
    monkeypatch.setattr(
        grant.wallet,
        "get_balance",
        AsyncMock(return_value={"ticket_balance": 10, "point_balance": 0, "achievement_points_synced": 0}),
    )
    monkeypatch.setattr(
        grant.wallet,
        "full_wallet",
        AsyncMock(
            return_value={
                "is_vip": True,
                "vip_until": None,
                "vip_trial_available": False,
                "gift_ticket_balance": 0,
                "ticket_balance": 10,
                "point_balance": 0,
                "spendable_tickets": 10,
            }
        ),
    )
    monkeypatch.setattr(grant.vip_grants, "grant_monthly", AsyncMock())


@pytest.mark.asyncio
async def test_consumable_grant_credits_tickets(monkeypatch):
    fake = _FakeDb(existing=None)
    payload = _payload("com.bansheng.ticket.80", txn="txn-abc")
    _wire(monkeypatch, fake, fetch_payload=payload)
    credit = AsyncMock(return_value={"ticket_balance": 90, "point_balance": 0, "achievement_points_synced": 0})
    monkeypatch.setattr(grant.wallet, "credit_tickets", credit)

    result = await grant.verify_and_grant("u1", "txn-abc")

    assert result["status"] == "granted"
    assert result["kind"] == "consumable"
    credit.assert_awaited_once()
    args, kwargs = credit.call_args
    assert args[0] == "u1" and args[1] == 80  # ticket_amount * quantity
    assert kwargs["source"] == "iap_apple"
    assert kwargs["source_id"] == "txn-abc"
    # VIP 月度发放不该在纯充值时触发
    grant.vip_grants.grant_monthly.assert_not_awaited()


@pytest.mark.asyncio
async def test_grant_is_idempotent_fast_path(monkeypatch):
    fake = _FakeDb(existing={"status": "granted", "kind": "consumable", "product_id": "x", "user_id": "u1"})
    # fetch 不该被调用（已 granted 直接回放）
    _wire(monkeypatch, fake, fetch_payload=_payload("com.bansheng.ticket.10"))
    credit = AsyncMock()
    monkeypatch.setattr(grant.wallet, "credit_tickets", credit)

    result = await grant.verify_and_grant("u1", "txn-dup")

    assert result["status"] == "granted"
    assert result["replay"] is True
    grant.apple_env.fetch_and_verify_transaction.assert_not_awaited()
    credit.assert_not_awaited()


@pytest.mark.asyncio
async def test_grant_conflict_replays_without_double_credit(monkeypatch):
    # INSERT 命中 ON CONFLICT（并发/重放）→ 锁行读到 granted → 回放，不重复到账
    fake = _FakeDb(existing=None, insert_returns=[], locked_status="granted")
    _wire(monkeypatch, fake, fetch_payload=_payload("com.bansheng.ticket.10", txn="txn-x"))
    credit = AsyncMock()
    monkeypatch.setattr(grant.wallet, "credit_tickets", credit)

    result = await grant.verify_and_grant("u1", "txn-x")

    assert result["status"] == "granted"
    credit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refunded_transaction_is_not_regranted(monkeypatch):
    # 已退款的交易被再次 verify（INSERT 命中冲突，锁行读到 refunded）→ 绝不二次到账
    fake = _FakeDb(existing=None, insert_returns=[], locked_status="refunded")
    _wire(monkeypatch, fake, fetch_payload=_payload("com.bansheng.ticket.10", txn="txn-r"))
    credit = AsyncMock()
    monkeypatch.setattr(grant.wallet, "credit_tickets", credit)

    result = await grant.verify_and_grant("u1", "txn-r")

    assert result["status"] == "refunded"
    credit.assert_not_awaited()


@pytest.mark.asyncio
async def test_subscription_activation_sets_vip_until_from_apple(monkeypatch):
    expires = datetime(2027, 1, 1, tzinfo=timezone.utc)
    expires_ms = int(expires.timestamp() * 1000)
    fake = _FakeDb(existing=None)
    payload = _payload("com.bansheng.vip.monthly.auto", txn="sub-1", expires_ms=expires_ms)
    _wire(monkeypatch, fake, fetch_payload=payload)
    monkeypatch.setattr(grant.wallet, "credit_tickets", AsyncMock())

    result = await grant.verify_and_grant("u1", "sub-1")

    assert result["kind"] == "subscription"
    # vip_until 以 Apple expires_date 为准（存 naive UTC）
    assert fake.vip_until_written == expires.replace(tzinfo=None)
    assert len(grant._bg_coros_for_tests) == 1
    await grant._bg_coros_for_tests[0]
    grant.vip_grants.grant_monthly.assert_awaited_once()


@pytest.mark.asyncio
async def test_verify_uses_signed_transaction_without_apple_api(monkeypatch):
    fake = _FakeDb(existing=None)
    payload = _payload("com.bansheng.ticket.10", txn="txn-jws")
    _wire(monkeypatch, fake, fetch_payload=payload)
    credit = AsyncMock(return_value={"ticket_balance": 20, "point_balance": 0, "achievement_points_synced": 0})
    monkeypatch.setattr(grant.wallet, "credit_tickets", credit)

    await grant.verify_and_grant(
        "u1", "txn-jws", signed_transaction="signed-jws-payload"
    )

    grant.apple_env.fetch_and_verify_transaction.assert_not_awaited()
    credit.assert_awaited_once()


@pytest.mark.asyncio
async def test_insert_timestamps_are_naive(monkeypatch):
    """回归：purchase_date/expires_date 落库必须是 naive datetime。

    aware datetime 会被 prisma 序列化成带偏移的字符串 → PG 报 "timestamp vs
    text" → 整个到账事务回滚（充值不到账、VIP 不生效）。
    """
    expires = datetime(2027, 6, 1, tzinfo=timezone.utc)
    expires_ms = int(expires.timestamp() * 1000)
    fake = _FakeDb(existing=None)
    # 订阅走 _apply_vip → 同时覆盖 iap_transactions 和 iap_subscription_state 两处绑定
    payload = _payload("com.bansheng.vip.monthly.auto", txn="sub-tz", expires_ms=expires_ms)
    _wire(monkeypatch, fake, fetch_payload=payload)
    monkeypatch.setattr(grant.wallet, "credit_tickets", AsyncMock())

    await grant.verify_and_grant("u1", "sub-tz")

    # iap_transactions: $10 purchase_date (idx 9), $11 expires_date (idx 10)
    assert fake.iap_insert_args is not None
    purchase_bound = fake.iap_insert_args[9]
    expires_bound = fake.iap_insert_args[10]
    assert isinstance(purchase_bound, datetime) and purchase_bound.tzinfo is None
    assert isinstance(expires_bound, datetime) and expires_bound.tzinfo is None
    assert expires_bound == expires.replace(tzinfo=None)

    # iap_subscription_state: $6 expires_date (idx 5)
    assert fake.sub_state_args is not None
    sub_expires = fake.sub_state_args[5]
    assert isinstance(sub_expires, datetime) and sub_expires.tzinfo is None


@pytest.mark.asyncio
async def test_as_utc_parses_iso_strings():
    parsed = grant._as_utc("2026-09-06T10:07:40+00:00")
    assert parsed == datetime(2026, 9, 6, 10, 7, 40, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_unknown_product_raises(monkeypatch):
    from app.services.payments.errors import UnknownProductError

    fake = _FakeDb(existing=None)
    _wire(monkeypatch, fake, fetch_payload=_payload("com.bansheng.NOPE"))

    with pytest.raises(UnknownProductError):
        await grant.verify_and_grant("u1", "txn-unknown")


@pytest.mark.asyncio
async def test_consumable_vip_floor_stacks_by_purchase_order():
    from datetime import timedelta

    month_at = datetime(2026, 9, 6, 10, 7, 40, tzinfo=timezone.utc)
    quarter_at = datetime(2026, 9, 6, 10, 37, 50, tzinfo=timezone.utc)
    rows = [
        {"product_id": "com.bansheng.vip.month", "quantity": 1, "purchase_date": month_at},
        {"product_id": "com.bansheng.vip.quarter", "quantity": 1, "purchase_date": quarter_at},
    ]

    class _FloorDb:
        async def query_raw(self, query: str, *args):
            if "kind = $2" in query and args[1] == grant.catalog.KIND_CONSUMABLE:
                return rows
            return []

    floor = await grant._consumable_vip_floor("u1", client=_FloorDb())
    expected_end = month_at + timedelta(days=31 + 93)
    assert floor == expected_end


@pytest.mark.asyncio
async def test_recompute_sets_vip_until_to_entitlement_end(monkeypatch):
    from datetime import timedelta

    month_at = datetime.now(timezone.utc) - timedelta(days=1)
    short_until = datetime(2026, 9, 6, 14, 14, 56, tzinfo=timezone.utc)
    expected = month_at + timedelta(days=31)

    class _RecomputeDb:
        def __init__(self):
            self.vip_until = short_until
            self.updated = False

        async def query_raw(self, query: str, *args):
            if "kind = $2" in query and args[1] == grant.catalog.KIND_CONSUMABLE:
                return [{"product_id": "com.bansheng.vip.month", "quantity": 1, "purchase_date": month_at}]
            if "MAX(expires_date)" in query:
                return [{"max_expires": None}]
            if "SELECT vip_until FROM user_wallets" in query:
                return [{"vip_until": self.vip_until}]
            if "FROM vip_code_redemptions" in query:
                return []
            return []

        async def execute_raw(self, query: str, *args):
            if "UPDATE user_wallets" in query and "vip_until" in query:
                self.updated = True
                self.vip_until = grant._as_utc(args[1])
            return 1

    fake = _RecomputeDb()
    monkeypatch.setattr(grant, "db", fake)
    import app.services.vip.entitlements as entitlements

    monkeypatch.setattr(entitlements, "db", fake)

    changed = await grant.recompute_vip_entitlements("u1")

    assert changed is True
    assert fake.updated is True
    assert grant._naive(fake.vip_until) == grant._naive(expected)


@pytest.mark.asyncio
async def test_refund_consumable_month_keeps_quarter_floor(monkeypatch):
    from datetime import timedelta

    # 相对当前时间取购买日：季卡权益必须还没到期，否则重算会落到 now。
    month_at = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=30)
    quarter_at = month_at + timedelta(minutes=30)
    expected = month_at + timedelta(days=31 + 93)
    long_until = expected + timedelta(days=1)

    class _RefundDb:
        def __init__(self):
            self.vip_until = long_until
            self.rows = [
                {
                    "product_id": "com.bansheng.vip.month",
                    "quantity": 1,
                    "purchase_date": month_at,
                    "status": "refunded",
                    "kind": grant.catalog.KIND_CONSUMABLE,
                },
                {
                    "product_id": "com.bansheng.vip.quarter",
                    "quantity": 1,
                    "purchase_date": quarter_at,
                    "status": "granted",
                    "kind": grant.catalog.KIND_CONSUMABLE,
                },
            ]

        async def query_raw(self, query: str, *args):
            if "kind = $2" in query and args[1] == grant.catalog.KIND_CONSUMABLE:
                return [
                    {
                        "product_id": row["product_id"],
                        "quantity": row["quantity"],
                        "purchase_date": row["purchase_date"],
                    }
                    for row in self.rows
                    if row["status"] == "granted" and row["kind"] == grant.catalog.KIND_CONSUMABLE
                ]
            if "MAX(expires_date)" in query:
                return [{"max_expires": None}]
            if "SELECT vip_until FROM user_wallets" in query:
                return [{"vip_until": self.vip_until}]
            if "FROM vip_code_redemptions" in query:
                return []
            return []

        async def execute_raw(self, query: str, *args):
            if "UPDATE user_wallets" in query and "vip_until" in query:
                self.vip_until = grant._as_utc(args[1])
            return 1

    fake = _RefundDb()
    monkeypatch.setattr(grant, "db", fake)
    import app.services.vip.entitlements as entitlements

    monkeypatch.setattr(entitlements, "db", fake)
    monkeypatch.setattr(grant.vip_grants, "clear_on_lapse", AsyncMock())

    changed = await grant.recompute_vip_entitlements("u1")

    assert changed is True
    assert grant._naive(fake.vip_until) == grant._naive(quarter_at + timedelta(days=93))
    grant.vip_grants.clear_on_lapse.assert_not_awaited()


@pytest.mark.asyncio
async def test_subscription_vip_end_uses_txn_and_active_state():
    future_txn = datetime(2026, 12, 1, tzinfo=timezone.utc)
    future_state = datetime(2027, 1, 1, tzinfo=timezone.utc)

    class _SubEndDb:
        async def query_raw(self, query: str, *args):
            if "MAX(expires_date)" in query:
                return [{"max_expires": future_txn}]
            if "iap_subscription_state" in query:
                return [{"expires_date": future_state}]
            return []

    end = await grant._subscription_vip_end("u1", client=_SubEndDb())
    assert end == future_state


@pytest.mark.asyncio
async def test_subscription_vip_end_ignores_past_expires():
    past = datetime(2020, 1, 1, tzinfo=timezone.utc)

    class _PastDb:
        async def query_raw(self, query: str, *args):
            if "MAX(expires_date)" in query:
                return [{"max_expires": past}]
            if "iap_subscription_state" in query:
                return []
            return []

    end = await grant._subscription_vip_end("u1", client=_PastDb())
    assert end is None


@pytest.mark.asyncio
async def test_heal_subscription_states_refreshes_each_row(monkeypatch):
    calls: list[str] = []

    async def fake_refresh(original_txn_id: str, user_id: str, *, client=None):
        calls.append(original_txn_id)

    class _HealDb:
        async def query_raw(self, query: str, *args):
            if "FROM iap_subscription_state" in query:
                return [
                    {"original_transaction_id": "otxn-a"},
                    {"original_transaction_id": "otxn-b"},
                ]
            return []

    monkeypatch.setattr(grant, "refresh_subscription_state_from_grants", fake_refresh)
    await grant.heal_subscription_states_for_user("u1", client=_HealDb())
    assert calls == ["otxn-a", "otxn-b"]


@pytest.mark.asyncio
async def test_vip_grant_calls_recompute_once(monkeypatch):
    expires = datetime(2027, 1, 1, tzinfo=timezone.utc)
    expires_ms = int(expires.timestamp() * 1000)
    fake = _FakeDb(existing=None)
    payload = _payload("com.bansheng.vip.monthly.auto", txn="sub-once", expires_ms=expires_ms)
    _wire(monkeypatch, fake, fetch_payload=payload)
    monkeypatch.setattr(grant.wallet, "credit_tickets", AsyncMock())
    recompute = AsyncMock(return_value=True)
    monkeypatch.setattr(grant, "recompute_vip_entitlements", recompute)

    await grant.verify_and_grant("u1", "sub-once")

    assert recompute.await_count == 1
    _, kwargs = recompute.call_args
    assert kwargs.get("clear_lapse") is False


@pytest.mark.asyncio
async def test_verify_rejects_transaction_owned_by_another_user(monkeypatch):
    fake = _FakeDb(existing=None)
    payload = _payload("com.bansheng.ticket.80", txn="txn-other")
    payload.appAccountToken = "11111111-1111-1111-1111-111111111111"
    _wire(monkeypatch, fake, fetch_payload=payload)
    credit = AsyncMock()
    monkeypatch.setattr(grant.wallet, "credit_tickets", credit)

    with pytest.raises(grant.TransactionOwnerMismatchError):
        await grant.verify_and_grant("22222222-2222-2222-2222-222222222222", "txn-other")

    credit.assert_not_awaited()
    assert fake.iap_insert_args is None


@pytest.mark.asyncio
async def test_verify_accepts_matching_app_account_token(monkeypatch):
    fake = _FakeDb(existing=None)
    payload = _payload("com.bansheng.ticket.80", txn="txn-mine")
    payload.appAccountToken = "22222222-2222-2222-2222-222222222222"
    _wire(monkeypatch, fake, fetch_payload=payload)
    monkeypatch.setattr(grant.wallet, "credit_tickets", AsyncMock())

    result = await grant.verify_and_grant("22222222-2222-2222-2222-222222222222", "txn-mine")

    assert result["status"] == "granted"


def test_require_owner_rejects_malformed_uuid():
    with pytest.raises(grant.TransactionOwnerMismatchError):
        grant._require_owner('not-a-uuid', '11111111-1111-1111-1111-111111111111')
    with pytest.raises(grant.TransactionOwnerMismatchError):
        grant._require_owner('11111111-1111-1111-1111-111111111111', 'garbage')


def test_require_owner_allows_missing_token():
    grant._require_owner('u1', None)


@pytest.mark.asyncio
async def test_repeat_trial_is_not_granted_and_marked_failed(monkeypatch):
    # 已在任一渠道体验过（vip_trial_used=TRUE）再买 Apple 体验：不发 VIP、落 failed，
    # 客户端据此不当作成功。
    fake = _FakeDb(existing=None, trial_used=True)
    _wire(monkeypatch, fake, fetch_payload=_payload("com.bansheng.vip.trial", txn="txn-t2"))
    recompute = AsyncMock()
    monkeypatch.setattr(grant, "recompute_vip_entitlements", recompute)

    result = await grant.verify_and_grant("u1", "txn-t2")

    assert result["status"] == "failed"
    recompute.assert_not_awaited()
    executed = [q for kind, q in fake.calls if kind == "e"]
    assert any("status = 'failed'" in q for q in executed)
    assert not any("status = 'granted'" in q for q in executed)
    assert not any("vip_trial_used = TRUE" in q for q in executed)
    grant.vip_grants.grant_monthly.assert_not_awaited()


@pytest.mark.asyncio
async def test_first_trial_is_granted_and_marks_the_flag(monkeypatch):
    fake = _FakeDb(existing=None, trial_used=False)
    _wire(monkeypatch, fake, fetch_payload=_payload("com.bansheng.vip.trial", txn="txn-t1"))
    monkeypatch.setattr(grant, "recompute_vip_entitlements", AsyncMock())

    result = await grant.verify_and_grant("u1", "txn-t1")

    assert result["status"] == "granted"
    executed = [q for kind, q in fake.calls if kind == "e"]
    assert any("vip_trial_used = TRUE" in q for q in executed)
    assert any("status = 'granted'" in q for q in executed)


@pytest.mark.asyncio
async def test_production_grant_alerts_admins_but_sandbox_does_not(monkeypatch):
    monkeypatch.setattr(grant.wallet, "credit_tickets", AsyncMock())
    alert = AsyncMock()
    monkeypatch.setattr(grant.admin_alerts, "notify_payment_succeeded", alert)

    sandbox = _FakeDb(existing=None)
    payload = _payload("com.bansheng.ticket.80", txn="txn-sb")
    _wire(monkeypatch, sandbox, fetch_payload=payload)
    await grant.record_and_grant("u1", payload, "Sandbox", grant.catalog.product_for("com.bansheng.ticket.80"))
    assert grant._bg_coros_for_tests == []

    prod = _FakeDb(existing=None)
    payload = _payload("com.bansheng.ticket.80", txn="txn-prod", quantity=2)
    payload.price, payload.currency = 8000, "CNY"
    _wire(monkeypatch, prod, fetch_payload=payload)
    await grant.record_and_grant("u1", payload, "Production", grant.catalog.product_for("com.bansheng.ticket.80"))
    assert len(grant._bg_coros_for_tests) == 1
    await grant._bg_coros_for_tests.pop()
    alert.assert_awaited_once_with(
        provider="apple", order_id="txn-prod", user_id="u1", amount_text="16元", product_title="80 钞票",
    )
