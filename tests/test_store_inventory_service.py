from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from app.services import store_inventory
from app.services.store_catalog import EXCHANGE_PRODUCTS, _PRODUCTS


class _FakeTx:
    def __init__(self, rows_by_query: list[list[dict]]):
        self.rows_by_query = rows_by_query
        self.query_calls: list[tuple[str, tuple]] = []
        self.execute_calls: list[tuple[str, tuple]] = []

    async def query_raw(self, query: str, *args):
        self.query_calls.append((query, args))
        return self.rows_by_query.pop(0)

    async def execute_raw(self, query: str, *args):
        self.execute_calls.append((query, args))
        return 1


class _TxContext:
    def __init__(self, tx: _FakeTx):
        self.tx = tx

    async def __aenter__(self):
        return self.tx

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeDb:
    def __init__(self, *, list_rows=None, tx_rows=None, unbound_rows=None, batch_rows=None):
        self.list_rows = list_rows or []
        self.unbound_rows = unbound_rows or []
        self.batch_rows = batch_rows or []
        self.fake_tx = _FakeTx(tx_rows or [])
        self.query_calls: list[tuple[str, tuple]] = []

    async def query_raw(self, query: str, *args):
        self.query_calls.append((query, args))
        if "user_offerings" in query:
            return list(self.unbound_rows)
        if "user_consumable_batch" in query:
            return list(self.batch_rows)
        return self.list_rows

    def tx(self):
        return _TxContext(self.fake_tx)


def test_catalog_covers_exchange_tabs_and_gift_subcategories():
    gifts = [p for p in EXCHANGE_PRODUCTS.values() if p.category == "gift"]
    blinds = [p for p in EXCHANGE_PRODUCTS.values() if p.category == "blind"]
    outfits = [p for p in EXCHANGE_PRODUCTS.values() if p.category == "outfit"]
    assert len(gifts) == 70
    assert len(blinds) == 7
    assert len(outfits) == 7
    assert {p.subcategory for p in gifts} == {
        "奢享",
        "数码",
        "生活",
        "美食",
        "配饰",
        "饮品",
        "饰品",
        "鲜花",
    }
    assert len(_PRODUCTS) == len(EXCHANGE_PRODUCTS) == 84
    for product in EXCHANGE_PRODUCTS.values():
        assert product.member_price > 0
        assert product.list_price >= product.member_price
    coffee = EXCHANGE_PRODUCTS["gift_1"]
    assert coffee.title == "美式咖啡"
    assert coffee.price_for(False) == 25
    assert coffee.price_for(True) == 18
    assert EXCHANGE_PRODUCTS["outfit_theme"].title == "主题皮肤"


@pytest.mark.asyncio
async def test_list_inventory_returns_owned_items(monkeypatch):
    acquired_at = datetime(2026, 7, 1, tzinfo=UTC)
    fake_db = _FakeDb(
        list_rows=[
            {
                "product_kind": "gift_1",
                "quantity": 2,
                "acquired_at": acquired_at,
                "updated_at": acquired_at,
            }
        ]
    )
    monkeypatch.setattr(store_inventory, "db", fake_db)

    result = await store_inventory.list_inventory("user-1")

    assert result["items"] == [
        {
            "product_kind": "gift_1",
            "quantity": 2,
            "acquired_at": acquired_at.isoformat(),
            "updated_at": acquired_at.isoformat(),
            "expires_at": None,
            "is_gift": False,
        }
    ]
    assert fake_db.query_calls[0][1] == ("user-1",)
    assert fake_db.query_calls[1][1] == ("user-1",)


@pytest.mark.asyncio
async def test_list_inventory_includes_unbound_gifts(monkeypatch):
    fake_db = _FakeDb(
        list_rows=[],
        unbound_rows=[{"product_kind": "gift_1", "n": 1}],
    )
    monkeypatch.setattr(store_inventory, "db", fake_db)

    result = await store_inventory.list_inventory("user-1")

    assert result["items"] == [
        {
            "product_kind": "gift_1",
            "quantity": 1,
            "acquired_at": None,
            "updated_at": None,
            "expires_at": None,
            "is_gift": False,
        }
    ]


@pytest.mark.asyncio
async def test_exchange_product_charges_list_price_when_not_vip(monkeypatch):
    updated_at = datetime(2026, 7, 1, tzinfo=UTC)
    fake_db = _FakeDb(
        tx_rows=[
            [{"point_balance": 1000, "vip_until": None, "vip_trial_used": False}],
            [
                {
                    "ticket_balance": 0,
                    "point_balance": 975,
                    "achievement_points_synced": 0,
                }
            ],
            [
                {
                    "product_kind": "gift_1",
                    "quantity": 1,
                    "acquired_at": updated_at,
                    "updated_at": updated_at,
                }
            ],
        ]
    )
    monkeypatch.setattr(store_inventory, "db", fake_db)

    async def fake_ensure_wallet(user_id: str):
        assert user_id == "user-1"
        return {
            "ticket_balance": 0,
            "point_balance": 1000,
            "achievement_points_synced": 0,
        }

    monkeypatch.setattr(store_inventory.wallet, "ensure_wallet", fake_ensure_wallet)

    result = await store_inventory.exchange_product("user-1", "gift_1")

    assert result["wallet"]["point_balance"] == 975
    assert result["inventory_item"]["product_kind"] == "gift_1"
    assert fake_db.fake_tx.query_calls[1][1] == ("user-1", 25)
    assert fake_db.fake_tx.query_calls[2][1] == ("user-1", "gift_1", 1)
    ledger_args = fake_db.fake_tx.execute_calls[0][1]
    assert ledger_args[1:4] == (-25, 975, "gift_1")
    assert json.loads(ledger_args[4]) == {
        "product_kind": "gift_1",
        "price": 25,
        "member_price": 18,
        "list_price": 25,
        "is_vip": False,
    }


@pytest.mark.asyncio
async def test_exchange_product_charges_member_price_when_vip(monkeypatch):
    updated_at = datetime(2026, 7, 1, tzinfo=UTC)
    fake_db = _FakeDb(
        tx_rows=[
            [
                {
                    "point_balance": 1000,
                    "vip_until": datetime.now(UTC) + timedelta(days=10),
                    "vip_trial_used": True,
                }
            ],
            [
                {
                    "ticket_balance": 0,
                    "point_balance": 982,
                    "achievement_points_synced": 0,
                }
            ],
            [
                {
                    "product_kind": "gift_1",
                    "quantity": 1,
                    "acquired_at": updated_at,
                    "updated_at": updated_at,
                }
            ],
        ]
    )
    monkeypatch.setattr(store_inventory, "db", fake_db)

    async def fake_ensure_wallet(user_id: str):
        return {
            "ticket_balance": 0,
            "point_balance": 1000,
            "achievement_points_synced": 0,
        }

    monkeypatch.setattr(store_inventory.wallet, "ensure_wallet", fake_ensure_wallet)

    result = await store_inventory.exchange_product("user-1", "gift_1")

    assert result["wallet"]["point_balance"] == 982
    assert fake_db.fake_tx.query_calls[1][1] == ("user-1", 18)
    payload = json.loads(fake_db.fake_tx.execute_calls[0][1][4])
    assert payload["price"] == 18
    assert payload["is_vip"] is True


@pytest.mark.asyncio
async def test_exchange_product_rejects_unknown_product():
    with pytest.raises(ValueError, match="unknown_product"):
        await store_inventory.exchange_product("user-1", "tea")


@pytest.mark.asyncio
async def test_get_catalog_marks_vip_status(monkeypatch):
    fake_db = _FakeDb(
        list_rows=[{"vip_until": None, "vip_trial_used": False}]
    )
    monkeypatch.setattr(store_inventory, "db", fake_db)

    async def fake_ensure_wallet(user_id: str):
        return {
            "ticket_balance": 0,
            "point_balance": 1000,
            "achievement_points_synced": 0,
        }

    monkeypatch.setattr(store_inventory.wallet, "ensure_wallet", fake_ensure_wallet)

    result = await store_inventory.get_catalog("user-1")

    assert result["is_vip"] is False
    # ¥1 体验已下架：符合资格的账号也不可购买。
    assert result["vip_trial_available"] is False
    by_kind = {item["product_kind"]: item for item in result["products"]}
    assert by_kind["gift_1"]["price"] == 25
    assert by_kind["gift_1"]["member_price"] == 18
    assert result["bundles"]["vip_trial"]["available"] is False
    assert result["bundles"]["music"]["tiers"][0]["ticket_price"] == 10


@pytest.mark.asyncio
async def test_consume_inventory_decrements_owned_stack():
    tx = _FakeTx(
        [
            [
                {
                    "product_kind": "gift_1",
                    "quantity": 2,
                    "acquired_at": datetime.now(UTC),
                    "updated_at": datetime.now(UTC),
                }
            ]
        ]
    )

    result = await store_inventory.consume_inventory(
        "user-1", "gift_1", quantity=1, client=tx
    )

    assert result["product_kind"] == "gift_1"
    assert result["quantity"] == 2
    assert "quantity = quantity -" in tx.query_calls[0][0]
    assert tx.query_calls[0][1] == ("user-1", "gift_1", 1)


@pytest.mark.asyncio
async def test_consume_inventory_rejects_empty_stack():
    tx = _FakeTx([[]])
    with pytest.raises(ValueError, match="insufficient_inventory"):
        await store_inventory.consume_inventory(
            "user-1", "gift_1", quantity=1, client=tx
        )


@pytest.mark.asyncio
async def test_list_inventory_merges_batch_backed_coupons_and_cards(monkeypatch):
    expires = datetime(2026, 9, 1, tzinfo=UTC)
    fake_db = _FakeDb(
        list_rows=[],
        batch_rows=[
            {"quantity": 3, "source": "purchase", "expires_at": expires},
            {"quantity": 20, "source": "vip_grant", "expires_at": expires},
        ],
    )
    monkeypatch.setattr(store_inventory, "db", fake_db)

    result = await store_inventory.list_inventory("user-1")

    kinds = {item["product_kind"]: item for item in result["items"]}
    assert kinds["music_hour_coupon"]["quantity"] == 23
    assert kinds["music_hour_coupon"]["is_gift"] is True
    assert kinds["music_hour_coupon"]["expires_at"] == expires.isoformat()
    assert kinds["makeup_card"]["quantity"] == 23


@pytest.mark.asyncio
async def test_consume_batch_units_drains_earliest_expiring_batch_first():
    # Query already returns rows ORDER BY expires_at ASC (earliest first);
    # the fake just supplies them in that order to test the drain logic.
    tx = _FakeTx([[{"id": "batch-early", "quantity": 2}, {"id": "batch-late", "quantity": 5}]])

    consumed = await store_inventory.consume_batch_units(
        "user-1", "music_hour_coupon", 3, client=tx
    )

    assert consumed == 3
    assert tx.execute_calls == [
        ("UPDATE user_consumable_batch SET quantity = quantity - $2 WHERE id = $1", ("batch-early", 2)),
        ("UPDATE user_consumable_batch SET quantity = quantity - $2 WHERE id = $1", ("batch-late", 1)),
    ]


@pytest.mark.asyncio
async def test_consume_batch_units_raises_when_unexpired_total_is_short():
    tx = _FakeTx([[{"id": "batch-1", "quantity": 1}]])

    with pytest.raises(ValueError, match="insufficient_inventory"):
        await store_inventory.consume_batch_units(
            "user-1", "music_hour_coupon", 3, client=tx
        )

    assert tx.execute_calls == []
