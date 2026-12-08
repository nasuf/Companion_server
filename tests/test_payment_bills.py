"""官方对账单：解析（按列名、整份失败不跳行）与核对口径（只记差异，不改账）。"""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import date, datetime

import pytest

from app.services.payments import bills
from app.services.payments.alipay import bills as alipay_bills
from app.services.payments.alipay.errors import AlipayUpstreamError
from app.services.payments.bills import BillEntry, BillFormatError
from app.services.payments.wechat import bills as wechat_bills
from app.services.payments.wechat.errors import WechatPayUpstreamError

# ── 金额与列定位 ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "text,expected",
    [("39.00", 3900), ("`0.01", 1), ("-8.00", 800), ("0.00600", 1), ("0.00400", 0),
     ("", 0), (None, 0), ("1,234.50", 123450)],
)
def test_fen_parses_bill_amounts(text, expected):
    assert bills.fen(text) == expected


def test_fen_rejects_garbage():
    with pytest.raises(BillFormatError):
        bills.fen("abc")


def test_column_index_by_name_with_optional_columns():
    cols = bills.column_index(
        ["订单金额（元）", "商户订单号"], {"amount": ("订单金额",), "?x": ("不存在",),
                                       "no": ("商户订单号",)}
    )
    assert cols == {"amount": 0, "no": 1}
    with pytest.raises(BillFormatError, match="商户订单号"):
        bills.column_index(["订单金额"], {"no": ("商户订单号",)})


def test_bill_dates_and_validation():
    today = date(2026, 12, 8)
    assert bills.default_bill_dates(today) == [date(2026, 12, 7), date(2026, 12, 6),
                                               date(2026, 12, 5)]
    bills.validate_bill_date(date(2026, 12, 7), today)
    for bad in (today, date(2026, 12, 9), date(2026, 9, 1)):
        with pytest.raises(ValueError):
            bills.validate_bill_date(bad, today)


def test_utc_window_is_beijing_day():
    start, end = bills._utc_window(date(2026, 12, 8))
    assert start == datetime(2026, 12, 7, 16) and end == datetime(2026, 12, 8, 16)


# ── 微信账单解析 ─────────────────────────────────────────────

_WX_HEADER = (
    "交易时间,公众账号ID,商户号,特约商户号,设备号,微信订单号,商户订单号,用户标识,交易类型,"
    "交易状态,付款银行,货币种类,应结订单金额,代金券金额,微信退款单号,商户退款单号,退款金额,"
    "充值券退款金额,退款类型,退款状态,商品名称,商户数据包,手续费,费率,订单金额,申请退款金额,费率备注"
)


def _wx_row(state, out_trade_no, *, txn="4200", refund_id="", refund_no="", refund="0.00",
            amount="39.00", fee="0.23400"):
    cells = ["2026-12-07 10:00:00", "wxapp", "mch", "0", "", txn, out_trade_no, "openid",
             "JSAPI", state, "CMB", "CNY", amount, "0.00", refund_id, refund_no, refund, "0.00",
             "ORIGINAL" if refund_no else "", "SUCCESS" if refund_no else "", "月卡", "", fee,
             "0.60%", amount, refund, ""]
    return "`" + ",`".join(cells)


def _wx_bill(*rows):
    summary = ("总交易单数,应结订单总金额,退款总金额,充值券退款总金额,手续费总金额,订单总金额,"
               "申请退款总金额\n`2,`39.00,`39.00,`0.00,`0.00,`39.00,`39.00")
    return "\n".join([_WX_HEADER, *rows, summary]) + "\n"


def test_wechat_bill_parses_payments_and_refunds_and_stops_at_summary():
    entries = wechat_bills.parse_trade_bill(_wx_bill(
        _wx_row("SUCCESS", "BS1", txn="4201"),
        _wx_row("REFUND", "BS1", txn="4201", refund_id="5001", refund_no="RF1", refund="39.00",
                fee="-0.23400"),
    ))
    assert entries == [
        BillEntry("payment", "BS1", "4201", None, 3900, 23),
        BillEntry("refund", "BS1", "5001", "RF1", 3900, 23),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        _wx_bill(_wx_row("REVOKED", "BS1")),
        _wx_bill(_wx_row("SUCCESS", "BS1") + ",`extra"),
        _wx_bill("2026-12-07,no-backticks"),
        "交易时间,商户订单号\n",
    ],
)
def test_wechat_bill_rejects_unexpected_structure(text):
    with pytest.raises(BillFormatError):
        wechat_bills.parse_trade_bill(text)


async def test_wechat_fetch_verifies_hash(monkeypatch):
    content = _wx_bill(_wx_row("SUCCESS", "BS1")).encode()
    seen = []

    async def fake_request(method, url_path, **kwargs):
        seen.append(url_path)
        return {"hash_type": "SHA1", "hash_value": hashlib.sha1(content).hexdigest().upper(),
                "download_url": "https://api.mch.weixin.qq.com/v3/billdownload/file?token=t"}

    async def fake_download(url):
        return content

    monkeypatch.setattr(wechat_bills.transport, "request", fake_request)
    monkeypatch.setattr(wechat_bills.transport, "download", fake_download)
    entries = await wechat_bills.fetch_trade_bill(date(2026, 12, 7))
    assert [e.out_trade_no for e in entries] == ["BS1"]
    assert seen == ["/v3/bill/tradebill?bill_date=2026-12-07&bill_type=ALL"]

    async def tampered(url):
        return content + b"x"

    monkeypatch.setattr(wechat_bills.transport, "download", tampered)
    with pytest.raises(BillFormatError, match="哈希"):
        await wechat_bills.fetch_trade_bill(date(2026, 12, 7))


@pytest.mark.parametrize(
    "meta",
    [{"download_url": "https://x"}, {"hash_type": "MD5", "hash_value": "a", "download_url": "u"}],
)
async def test_wechat_fetch_rejects_bad_meta(monkeypatch, meta):
    async def fake_request(method, url_path, **kwargs):
        return meta

    monkeypatch.setattr(wechat_bills.transport, "request", fake_request)
    with pytest.raises(BillFormatError):
        await wechat_bills.fetch_trade_bill(date(2026, 12, 7))


@pytest.mark.parametrize("code,outcome", [("NO_STATEMENT_EXIST", None),
                                          ("STATEMENT_CREATING", bills.BillNotReady),
                                          ("SYSTEM_ERROR", WechatPayUpstreamError)])
async def test_wechat_fetch_maps_upstream_errors(monkeypatch, code, outcome):
    async def fake_request(method, url_path, **kwargs):
        raise WechatPayUpstreamError("x", status_code=400, code=code)

    monkeypatch.setattr(wechat_bills.transport, "request", fake_request)
    if outcome is None:
        assert await wechat_bills.fetch_trade_bill(date(2026, 12, 7)) is None
    else:
        with pytest.raises(outcome):
            await wechat_bills.fetch_trade_bill(date(2026, 12, 7))


# ── 支付宝账单解析 ───────────────────────────────────────────

ALIPAY_HEADER = [
    "支付宝交易号", "商户订单号", "业务类型", "商品名称", "创建时间", "完成时间", "门店编号",
    "门店名称", "操作员", "终端号", "对方账户", "订单金额（元）", "商家实收（元）",
    "支付宝红包（元）", "集分宝（元）", "支付宝优惠（元）", "商家优惠（元）", "券核销金额（元）",
    "券名称", "商家红包消费金额（元）", "卡消费金额（元）", "退款批次号/请求号", "服务费（元）",
    "分润（元）", "备注",
]


def alipay_row(trade_no, out_trade_no, business_type, amount, *, request_no="", fee="0.00"):
    row = [""] * len(ALIPAY_HEADER)
    row[0], row[1], row[2], row[11], row[12] = trade_no, out_trade_no, business_type, amount, amount
    row[21], row[22] = request_no, fee
    return row


class _GbkZipInfo(zipfile.ZipInfo):
    """像支付宝那样把文件名按 GBK 原样写入、不置 UTF-8 标志位。"""

    def _encodeFilenameFlags(self):  # noqa: N802 (覆盖 zipfile 私有方法)
        # 3.13.18 起 writestr 默认置 UTF-8 位，要显式清掉。
        return self.filename.encode("gbk"), self.flag_bits & ~0x800


def alipay_bill_zip(rows, *, detail_name="20881234_20261207_业务明细.csv", extra_files=()):
    """支付宝账单压缩包：GBK CSV，# 开头的说明 / 合计行，字段尾部带 tab。"""
    lines = ["#支付宝交易记录明细查询", "#账号：[20881234]", "#----------业务明细列表----------",
             ",".join(f"{c}\t" for c in ALIPAY_HEADER)]
    lines += [",".join(f"{c}\t" for c in row) for row in rows]
    lines += ["#----------业务明细列表结束----------", "#交易合计：1笔"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in ((detail_name, "\r\n".join(lines)), *extra_files):
            info = _GbkZipInfo(name)
            archive.writestr(info, text.encode("gbk"))
    return buffer.getvalue()


def test_alipay_bill_parses_detail_csv_from_gbk_zip():
    content = alipay_bill_zip(
        [alipay_row("2026A", "AL1", "交易", "39.00", fee="0.23"),
         alipay_row("2026A", "AL1", "退款", "-39.00", request_no="AR1", fee="-0.23")],
        extra_files=[("20881234_20261207_业务明细(汇总).csv", "#汇总")],
    )
    entries = alipay_bills.parse_trade_bill(alipay_bills.extract_detail_csv(content))
    assert entries == [
        BillEntry("payment", "AL1", "2026A", None, 3900, 23),
        BillEntry("refund", "AL1", "2026A", "AR1", 3900, 23),
    ]


@pytest.mark.parametrize(
    "content",
    [
        b"not a zip",
        alipay_bill_zip([], detail_name="other.csv"),
        alipay_bill_zip([alipay_row("2026A", "AL1", "冻结", "1.00")]),
        alipay_bill_zip([alipay_row("2026A", "AL1", "交易", "1.00")[:10]]),
    ],
)
def test_alipay_bill_rejects_unexpected_structure(content):
    with pytest.raises(BillFormatError):
        alipay_bills.parse_trade_bill(alipay_bills.extract_detail_csv(content))


async def test_alipay_fetch_maps_no_bill_and_errors(monkeypatch):
    outcomes = [AlipayUpstreamError("x", code="40004", sub_code="isp.bill_not_exist"),
                AlipayUpstreamError("x", code="40004", sub_code="isv.invalid-app-id"),
                {"code": "10000"}]

    async def fake_call(method, *, biz_content):
        assert method == "alipay.data.dataservice.bill.downloadurl.query"
        assert biz_content == {"bill_type": "trade", "bill_date": "2026-12-07"}
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(alipay_bills.transport, "call", fake_call)
    assert await alipay_bills.fetch_trade_bill(date(2026, 12, 7)) is None
    with pytest.raises(AlipayUpstreamError):
        await alipay_bills.fetch_trade_bill(date(2026, 12, 7))
    with pytest.raises(BillFormatError):
        await alipay_bills.fetch_trade_bill(date(2026, 12, 7))


async def test_alipay_fetch_downloads_and_parses(monkeypatch):
    content = alipay_bill_zip([alipay_row("2026A", "AL1", "交易", "8.00")])

    async def fake_call(method, *, biz_content):
        return {"bill_download_url": "https://dwbillcenter.alipay.com/bill"}

    async def fake_download(url):
        assert url == "https://dwbillcenter.alipay.com/bill"
        return content

    monkeypatch.setattr(alipay_bills.transport, "call", fake_call)
    monkeypatch.setattr(alipay_bills.transport, "download", fake_download)
    assert await alipay_bills.fetch_trade_bill(date(2026, 12, 7)) == [
        BillEntry("payment", "AL1", "2026A", None, 800, 0)
    ]


def test_alipay_zip_edge_cases(monkeypatch):
    # 带 UTF-8 标志位的文件名照常识别。
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("x_业务明细.csv", "商户订单号".encode("gbk"))
    assert alipay_bills.extract_detail_csv(buffer.getvalue()) == "商户订单号"
    # cp437 还原不出 GBK 的文件名保持原样（不当作明细）。
    info = zipfile.ZipInfo("\u4e1a.csv")
    assert alipay_bills._zip_name(info) == "\u4e1a.csv"
    # 明细不是 GBK、超过上限、内容为空：整份失败。
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(_GbkZipInfo("x_业务明细.csv"), b"\xff\xff\xff")
    with pytest.raises(BillFormatError, match="GBK"):
        alipay_bills.extract_detail_csv(buffer.getvalue())
    monkeypatch.setattr(alipay_bills, "_MAX_DETAIL_BYTES", 1)
    with pytest.raises(BillFormatError, match="过大"):
        alipay_bills.extract_detail_csv(alipay_bill_zip([]))
    with pytest.raises(BillFormatError, match="为空"):
        alipay_bills.parse_trade_bill("#只有说明\n#合计\n")


def test_bill_helpers():
    assert bills._as_date(datetime(2026, 12, 7, 3)) == date(2026, 12, 7)
    assert bills._as_date("2026-12-07T00:00:00") == date(2026, 12, 7)
    assert bills._as_date(None) is None and bills._as_date("") is None
    assert bills._iso("") is None and bills._iso(None) is None
    assert bills._iso(date(2026, 12, 7)) == "2026-12-07"
    assert bills._field(type("Row", (), {"a": 1})(), "a") == 1
    with pytest.raises(ValueError):
        bills._channel("paypal")


@pytest.mark.parametrize("url", ["http://dwbillcenter.alipay.com/x", "https://evil.example/x",
                                 "https://alipay.com.evil.example/x"])
async def test_alipay_download_only_from_alipay_hosts(url):
    from app.services.payments.alipay import transport

    with pytest.raises(AlipayUpstreamError):
        await transport.download(url)


@pytest.mark.parametrize("url", ["http://api.mch.weixin.qq.com/x", "https://evil.example/x"])
async def test_wechat_download_only_from_wechat_host(url):
    from app.services.payments.wechat import transport

    with pytest.raises(WechatPayUpstreamError):
        await transport.download(url)
