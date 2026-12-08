"""后台订单详情 / 异常汇总的只读查询：两个渠道同一套 SQL，结果整形口径一致。"""

from __future__ import annotations

from datetime import datetime

import pytest

from app.services.payments import audit


class _FakeDb:
    def __init__(self, *rows):
        self._rows = list(rows)
        self.queries: list[tuple[str, tuple]] = []

    async def query_raw(self, sql, *args):
        self.queries.append((sql, args))
        return self._rows.pop(0) if self._rows else []


@pytest.mark.parametrize(
    "value,expected",
    [
        ({"a": 1}, {"a": 1}),
        ('{"a": 1}', {"a": 1}),
        ("[1]", {}),
        ("not json", {}),
        ("", {}),
        (None, {}),
    ],
)
def test_jsonb_tolerates_driver_shapes(value, expected):
    assert audit._jsonb(value) == expected


def test_iso_accepts_strings_and_datetimes():
    assert audit._iso("2026-12-08T10:00:00") == "2026-12-08T10:00:00"
    assert audit._iso("") is None and audit._iso(None) is None
    assert audit._iso(datetime(2026, 12, 8, 10)) == "2026-12-08T10:00:00"


async def test_missing_order_returns_none(monkeypatch):
    fake = _FakeDb([])
    monkeypatch.setattr(audit, "db", fake)
    assert await audit.get_order_detail(audit.ALIPAY, "AL404") is None
    assert len(fake.queries) == 1


@pytest.mark.parametrize(
    "channel,refund_col,ledger_sources",
    [
        (audit.WECHAT, "out_refund_no", ("wechat_pay", "wechat_pay_refund")),
        (audit.ALIPAY, "out_request_no", ("alipay", "alipay_refund")),
    ],
)
async def test_detail_shapes_rows_for_each_channel(
    monkeypatch, channel, refund_col, ledger_sources
):
    fake = _FakeDb(
        [{"order_json": '{"status": "refunded"}', "username": "u", "nickname": None}],
        [{"notify_id": "N1", "kind": "K", "received_at": "t1", "processed_at": None,
          "process_error": "boom", "decoded_payload": {"x": 1}}],
        [{"refund_no": "R1", "provider_refund_no": None, "amount_fen": 100, "status": "failed",
          "reason": None, "actor_id": "a", "fail_reason": "f", "success_time": None,
          "raw_payload": "{}", "created_at": "t2", "updated_at": "t3"}],
        [{"id": "L1", "currency": "ticket", "delta": 800, "balance_after": 800,
          "source": ledger_sources[0], "source_id": "O1", "metadata": {}, "created_at": "t4"}],
    )
    monkeypatch.setattr(audit, "db", fake)

    detail = await audit.get_order_detail(channel, "O1")

    assert detail["order"] == {"status": "refunded"} and detail["username"] == "u"
    assert detail["notifications"][0]["process_error"] == "boom"
    assert detail["refunds"][0]["refund_no"] == "R1"
    assert detail["ledger"][0]["delta"] == 80  # 钞票按子单位存，展示还原
    assert refund_col in fake.queries[2][0]
    assert fake.queries[3][1] == ("O1", *ledger_sources)


async def test_exceptions_report_totals_beyond_the_page(monkeypatch):
    kinds = list(audit._exception_sql(audit.WECHAT))
    rows = [[{"ref": "O1", "out_trade_no": "O1", "status": "failed", "detail": "d",
              "at": "t", "total": 120}]] + [[] for _ in kinds[1:]]
    monkeypatch.setattr(audit, "db", _FakeDb(*rows))

    result = await audit.list_exceptions(audit.WECHAT)

    assert [g["kind"] for g in result["groups"]] == kinds
    assert result["groups"][0]["total"] == 120 and len(result["groups"][0]["items"]) == 1
    assert result["total"] == 120
