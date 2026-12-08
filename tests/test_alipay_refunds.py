"""支付宝退款：出款幂等（原请求号重提）、结果不确定时不误判、确认成功后才回收权益。"""

from __future__ import annotations

import pytest

from app.services.payments.alipay import catalog, refunds
from app.services.payments.alipay.errors import (
    AlipayOrderStateError,
    AlipaySignatureError,
    AlipayUpstreamError,
)


class _FakeDb:
    """query_raw 按调用顺序弹出预置结果；tx() 返回自身，便于一起断言。"""

    def __init__(self, *rows):
        self._rows = list(rows)
        self.queries: list[tuple[str, tuple]] = []
        self.executes: list[tuple[str, tuple]] = []

    def tx(self):
        fake = self

        class _Ctx:
            async def __aenter__(self):
                return fake

            async def __aexit__(self, *exc):
                return False

        return _Ctx()

    async def query_raw(self, sql, *args):
        self.queries.append((sql, args))
        return self._rows.pop(0) if self._rows else []

    async def execute_raw(self, sql, *args):
        self.executes.append((sql, args))
        return 1

    def executed(self, needle):
        return [args for sql, args in self.executes if needle in sql]


def _order(status="granted", amount=3900, paid: int | None = 3900, refunded=0):
    return {
        "user_id": "u1",
        "status": status,
        "amount_fen": amount,
        "paid_amount_fen": paid,
        "refunded_fen": refunded,
    }


@pytest.fixture
def calls(monkeypatch):
    """替换网关：按 method 返回预置应答或抛预置异常，记录每次请求。"""
    script: dict[str, list] = {}
    seen: list[tuple[str, dict]] = []

    async def fake_call(method, *, biz_content):
        seen.append((method, biz_content))
        outcome = script[method].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(refunds.transport, "call", fake_call)
    return script, seen


@pytest.fixture
def settled(monkeypatch):
    done: list[str] = []

    async def fake_settle(*, out_request_no, success_time, payload=None):
        done.append(out_request_no)
        return {"status": "success", "replay": False}

    monkeypatch.setattr(refunds, "settle_refund_success", fake_settle)
    return done


# ── create_refund ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_order("created")],
        [_order("closed")],
        [_order("refunded")],
        [_order(refunded=3900)],
    ],
)
async def test_refund_rejects_orders_without_refundable_money(monkeypatch, rows):
    """不存在、未付、已关、已退的订单都不能退。"""
    monkeypatch.setattr(refunds, "db", _FakeDb(rows))
    with pytest.raises(AlipayOrderStateError):
        await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1")


async def test_new_refund_locks_order_and_refunds_paid_amount(monkeypatch, calls, settled):
    """在订单行锁内建单；金额取实付，调用方无法指定。fund_change=Y 立即收尾。"""
    script, seen = calls
    fake = _FakeDb([_order(paid=100, amount=100)], [])
    monkeypatch.setattr(refunds, "db", fake)
    script["alipay.trade.refund"] = [{"code": "10000", "fund_change": "Y"}]

    result = await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1", reason="r")

    assert "FOR UPDATE" in fake.queries[0][0]
    (inserted,) = fake.executed("INSERT INTO alipay_refunds")
    out_request_no = inserted[0]
    assert out_request_no.startswith("AR") and inserted[3] == 100
    method, biz = seen[0]
    assert method == "alipay.trade.refund"
    assert biz == {
        "out_trade_no": "AL001",
        "out_request_no": out_request_no,
        "refund_amount": "1.00",
        "refund_reason": "r",
    }
    assert settled == [out_request_no]
    assert result == {"out_request_no": out_request_no, "status": "success", "replay": False}


async def test_failed_order_is_refundable_at_order_price_when_paid_missing(
    monkeypatch, calls, settled
):
    """钱收了但没发货的订单要能原路退回；没记到实付时按订单价。"""
    script, seen = calls
    monkeypatch.setattr(refunds, "db", _FakeDb([_order("failed", paid=None)], []))
    script["alipay.trade.refund"] = [{"code": "10000", "fund_change": "Y"}]

    result = await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1")

    assert seen[0][1]["refund_amount"] == "39.00"
    assert seen[0][1]["refund_reason"] == "用户申请退款"
    assert result["status"] == "success"


async def test_succeeded_refund_is_replayed_without_calling_alipay(monkeypatch, calls):
    """已成功的退款直接回放——重复出款是不可逆的损失。"""
    _, seen = calls
    monkeypatch.setattr(
        refunds,
        "db",
        _FakeDb([_order()], [{"out_request_no": "AR1", "status": "success", "amount_fen": 3900}]),
    )
    result = await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1")
    assert result == {"out_request_no": "AR1", "status": "success", "replay": True}
    assert seen == []


async def test_pending_refund_resubmits_same_request_no_and_amount(monkeypatch, calls, settled):
    """上次结果不确定：沿用原请求号和原金额重提，支付宝保证只退一次。"""
    script, seen = calls
    fake = _FakeDb(
        [_order(paid=8900, amount=8900)],
        [{"out_request_no": "AR1", "status": "pending", "amount_fen": 8900}],
    )
    monkeypatch.setattr(refunds, "db", fake)
    script["alipay.trade.refund"] = [{"code": "10000", "fund_change": "Y"}]

    result = await refunds.create_refund(out_trade_no="AL001", actor_id="admin-2")

    assert seen[0][1]["out_request_no"] == "AR1"
    assert seen[0][1]["refund_amount"] == "89.00"
    assert fake.executed("INSERT INTO alipay_refunds") == []
    assert result == {"out_request_no": "AR1", "status": "success", "replay": True}


async def test_rejected_refund_is_marked_failed(monkeypatch, calls, settled):
    """支付宝明确拒绝（如退款期已过）：确定没退，落 failed，下次换新请求号。"""
    script, _ = calls
    fake = _FakeDb([_order()], [])
    monkeypatch.setattr(refunds, "db", fake)
    script["alipay.trade.refund"] = [
        AlipayUpstreamError("x", code="40004", sub_code="ACQ.TRADE_HAS_FINISHED")
    ]

    with pytest.raises(AlipayUpstreamError):
        await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1")

    (failed,) = fake.executed("SET status = 'failed'")
    assert failed[1] == "ACQ.TRADE_HAS_FINISHED"
    assert settled == []


@pytest.mark.parametrize(
    "error",
    [
        AlipayUpstreamError("timeout"),
        AlipayUpstreamError("http", status_code=502),
        AlipayUpstreamError("sys", code="20000", sub_code="isp.unknow-error"),
        AlipayUpstreamError("sys", code="40004", sub_code="ACQ.SYSTEM_ERROR"),
        AlipaySignatureError("bad sign"),
    ],
)
async def test_uncertain_refund_stays_pending(monkeypatch, calls, settled, error):
    """超时 / 5xx / 系统错误 / 应答验签失败：支付宝可能已退，不能落 failed。"""
    script, _ = calls
    fake = _FakeDb([_order()], [])
    monkeypatch.setattr(refunds, "db", fake)
    script["alipay.trade.refund"] = [error]

    with pytest.raises(type(error)):
        await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1")

    assert fake.executed("SET status = 'failed'") == []
    (noted,) = fake.executed("SET fail_reason = $2")
    assert noted[1].startswith("submit_uncertain:")
    assert settled == []


async def test_no_fund_change_is_confirmed_by_refund_query(monkeypatch, calls, settled):
    """fund_change=N 不代表失败：可能早已退过，以退款查询为准。"""
    script, seen = calls
    monkeypatch.setattr(refunds, "db", _FakeDb([_order()], []))
    script["alipay.trade.refund"] = [{"code": "10000", "fund_change": "N"}]
    script["alipay.trade.fastpay.refund.query"] = [
        {"code": "10000", "refund_status": "REFUND_SUCCESS", "gmt_refund_pay": "2026-12-08 10:00:00"}
    ]

    result = await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1")

    assert [method for method, _ in seen] == [
        "alipay.trade.refund",
        "alipay.trade.fastpay.refund.query",
    ]
    assert seen[1][1]["out_trade_no"] == "AL001"
    assert result["status"] == "success" and len(settled) == 1


@pytest.mark.parametrize(
    "query_outcome",
    [{"code": "10000"}, AlipayUpstreamError("timeout")],
)
async def test_unconfirmed_no_fund_change_stays_pending(
    monkeypatch, calls, settled, query_outcome
):
    """查询还没成功或查询失败：保持 pending 交给 cron，不回收权益。"""
    script, _ = calls
    monkeypatch.setattr(refunds, "db", _FakeDb([_order()], []))
    script["alipay.trade.refund"] = [{"code": "10000", "fund_change": "N"}]
    script["alipay.trade.fastpay.refund.query"] = [query_outcome]

    result = await refunds.create_refund(out_trade_no="AL001", actor_id="admin-1")

    assert result["status"] == "pending"
    assert settled == []


@pytest.mark.parametrize(
    "error,rejected",
    [
        (AlipayUpstreamError("x", code="40004", sub_code="ACQ.TRADE_NOT_EXIST"), True),
        (AlipayUpstreamError("x", code="40002", sub_code="isv.invalid-signature"), True),
        (AlipayUpstreamError("x", code="40004", sub_code="ACQ.SYSTEM_ERROR"), False),
        (AlipayUpstreamError("x", code="20000"), False),
        (AlipayUpstreamError("x", status_code=503), False),
    ],
)
def test_is_rejected_only_for_definite_business_failures(error, rejected):
    assert refunds.is_rejected(error) is rejected


# ── reconcile_pending_refunds ─────────────────────────────────


async def test_reconcile_settles_queries_resubmits_and_isolates_failures(
    monkeypatch, calls, settled
):
    script, seen = calls
    rows = [
        {"out_request_no": "AR1", "out_trade_no": "AL1", "amount_fen": 100, "reason": None},
        {"out_request_no": "AR2", "out_trade_no": "AL2", "amount_fen": 3900, "reason": "r"},
        {"out_request_no": "AR3", "out_trade_no": "AL3", "amount_fen": 100, "reason": None},
    ]
    fake = _FakeDb(rows)
    monkeypatch.setattr(refunds, "db", fake)
    script["alipay.trade.fastpay.refund.query"] = [
        {"code": "10000", "refund_status": "REFUND_SUCCESS"},  # AR1：已退
        {"code": "10000"},  # AR2：支付宝没收到 → 原号重提
        AlipayUpstreamError("timeout"),  # AR3：查询失败
    ]
    script["alipay.trade.refund"] = [{"code": "10000", "fund_change": "Y"}]

    counts = await refunds.reconcile_pending_refunds(limit=10)

    assert counts == {"scanned": 3, "settled": 2, "pending": 0, "failed": 1}
    resubmit = [biz for method, biz in seen if method == "alipay.trade.refund"]
    assert resubmit == [
        {"out_trade_no": "AL2", "out_request_no": "AR2", "refund_amount": "39.00",
         "refund_reason": "r"}
    ]
    assert settled == ["AR1", "AR2"]
    touched = [args[0] for args in fake.executed("SET updated_at = CURRENT_TIMESTAMP")]
    assert touched == ["AR1", "AR2", "AR3"]


async def test_reconcile_counts_still_pending_and_survives_touch_failure(
    monkeypatch, calls, settled
):
    script, _ = calls

    class _TouchFails(_FakeDb):
        async def execute_raw(self, sql, *args):
            if "SET updated_at = CURRENT_TIMESTAMP " in sql:
                raise RuntimeError("db down")
            return await super().execute_raw(sql, *args)

    fake = _TouchFails(
        [{"out_request_no": "AR1", "out_trade_no": "AL1", "amount_fen": 100, "reason": None}]
    )
    monkeypatch.setattr(refunds, "db", fake)
    script["alipay.trade.fastpay.refund.query"] = [{"code": "10000"}, {"code": "10000"}]
    script["alipay.trade.refund"] = [{"code": "10000", "fund_change": "N"}]

    counts = await refunds.reconcile_pending_refunds()

    assert counts == {"scanned": 1, "settled": 0, "pending": 1, "failed": 0}


# ── apply_refund_notification（退款通知 / 商家平台外部退款） ────


def _notify(**override):
    params = {
        "out_trade_no": "AL1",
        "out_biz_no": "AR1",
        "trade_status": "TRADE_CLOSED",
        "refund_fee": "39.00",
        "gmt_refund": "2026-12-08 10:00:00",
    }
    params.update(override)
    return params


@pytest.mark.parametrize("missing", ["out_biz_no", "out_trade_no"])
async def test_refund_notification_without_keys_is_ignored(monkeypatch, missing):
    """付款通知（没有 out_biz_no）或缺订单号的通知不走退款分支。"""
    fake = _FakeDb()
    monkeypatch.setattr(refunds, "db", fake)
    assert await refunds.apply_refund_notification(_notify(**{missing: ""})) == {
        "status": "ignored"
    }
    assert fake.executes == []


async def test_merchant_platform_refund_is_adopted(monkeypatch, settled):
    """商家平台直接退的款：补建退款单再回收，而不是当未知单号丢掉。"""
    fake = _FakeDb([{"amount_fen": 3900, "paid_amount_fen": 3900}])
    monkeypatch.setattr(refunds, "db", fake)

    result = await refunds.apply_refund_notification(_notify())

    # 先作废我方从未受理的 pending 单（否则撞"一单一张进行中退款"的唯一索引）。
    (superseded,) = fake.executed("superseded_by_platform_refund")
    assert superseded == ("AL1", "AR1")
    (inserted,) = fake.executed("INSERT INTO alipay_refunds")
    assert inserted[0] == "AR1" and inserted[1] == 3900 and inserted[2] == "AL1"
    assert settled == ["AR1"]
    assert result == {"status": "success", "replay": False}


async def test_refund_notification_for_unknown_order_is_reported(monkeypatch, settled):
    fake = _FakeDb([])  # 订单查不到
    monkeypatch.setattr(refunds, "db", fake)
    assert await refunds.apply_refund_notification(_notify()) == {"status": "unknown_order"}
    assert fake.executed("INSERT INTO alipay_refunds") == [] and settled == []


async def test_partial_refund_is_not_adopted(monkeypatch, settled):
    """部分退款不符合全额退规则：只留审计，不补建、不回收权益。"""
    fake = _FakeDb([{"amount_fen": 3900, "paid_amount_fen": 3900}])
    monkeypatch.setattr(refunds, "db", fake)
    result = await refunds.apply_refund_notification(
        _notify(trade_status="TRADE_SUCCESS", refund_fee="10.00")
    )
    assert result == {"status": "partial_refund_unhandled"}
    assert fake.executed("INSERT INTO alipay_refunds") == [] and settled == []


# ── settle_refund_success ─────────────────────────────────────


def _refund_row(order_status="granted", vip_days=0, tickets=0, status="pending"):
    return {
        "out_trade_no": "AL1",
        "user_id": "u1",
        "amount_fen": 800,
        "status": status,
        "ticket_amount": tickets,
        "vip_days": vip_days,
        "order_status": order_status,
    }


async def test_settle_unknown_and_replayed_refunds_change_nothing(monkeypatch):
    fake = _FakeDb([], [_refund_row(status="success")])
    monkeypatch.setattr(refunds, "db", fake)
    assert await refunds.settle_refund_success(out_request_no="X", success_time=None) == {
        "status": "unknown_refund"
    }
    assert await refunds.settle_refund_success(out_request_no="AR1", success_time=None) == {
        "status": "success",
        "replay": True,
    }
    assert fake.executes == []


async def test_settle_ticket_refund_reverses_tickets_with_floor_zero(monkeypatch):
    """钞票已花掉一部分：扣到 0 为止，实际扣减量落流水，订单置 refunded。"""
    from app.services import wallet

    balance_rows = [{"ticket_balance": 0, "point_balance": 0, "achievement_points_synced": 0}]
    fake = _FakeDb(
        [_refund_row(tickets=80)],
        [],  # 流水去重：没扣过
        [{"ticket_balance": wallet.ticket_subunits(30)}],  # 只剩 30
        balance_rows,
    )
    monkeypatch.setattr(refunds, "db", fake)
    recomputed: list[str] = []

    async def fake_recompute(user_id, **kwargs):
        recomputed.append(user_id)

    monkeypatch.setattr(refunds, "recompute_vip_entitlements", fake_recompute)

    payload = {"code": "10000", "buyer_logon_id": "138****0000", "refund_fee": "8.00"}
    result = await refunds.settle_refund_success(
        out_request_no="AR1", success_time=None, payload=payload
    )

    assert result == {"status": "success", "replay": False}
    (update,) = [args for sql, args in fake.queries if "UPDATE user_wallets" in sql]
    assert update == ("u1", 0)
    (ledger,) = fake.executed("INSERT INTO wallet_ledger")
    assert ledger[2] == -wallet.ticket_subunits(30)
    assert ledger[4] == catalog.SOURCE_ALIPAY_REFUND and ledger[5] == "AR1"
    (refund_update,) = fake.executed("UPDATE alipay_refunds")
    assert "138****0000" not in refund_update[2], "付款人账号不能落库"
    (order_update,) = fake.executed("UPDATE alipay_orders")
    assert order_update == ("AL1", 800)
    assert recomputed == []


async def test_settle_vip_refund_recomputes_entitlements(monkeypatch):
    fake = _FakeDb([_refund_row(vip_days=31)])
    monkeypatch.setattr(refunds, "db", fake)
    recomputed: list[str] = []

    async def fake_recompute(user_id, **kwargs):
        recomputed.append(user_id)

    monkeypatch.setattr(refunds, "recompute_vip_entitlements", fake_recompute)

    await refunds.settle_refund_success(out_request_no="AR1", success_time=None)

    assert recomputed == ["u1"]
    assert fake.executed("UPDATE alipay_orders")


async def test_settle_failed_order_only_returns_money(monkeypatch):
    """failed 订单（钱收了没发货）没有权益可回收。"""
    fake = _FakeDb([_refund_row(order_status="failed", tickets=80, vip_days=31)])
    monkeypatch.setattr(refunds, "db", fake)

    async def fail_recompute(user_id, **kwargs):
        raise AssertionError("must not recompute")

    monkeypatch.setattr(refunds, "recompute_vip_entitlements", fail_recompute)

    await refunds.settle_refund_success(out_request_no="AR1", success_time=None)

    assert fake.executed("INSERT INTO wallet_ledger") == []
    assert fake.executed("UPDATE alipay_orders")


@pytest.mark.parametrize("rows", [[[{"?column?": 1}]], [[], []]])
async def test_reverse_tickets_is_idempotent_and_skips_missing_wallet(monkeypatch, rows):
    fake = _FakeDb(*rows)
    await refunds._reverse_tickets(
        fake, user_id="u1", amount=80, out_request_no="AR1", out_trade_no="AL1"
    )
    assert fake.executes == []
