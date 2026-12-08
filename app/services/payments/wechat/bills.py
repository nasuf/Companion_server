"""微信支付交易账单：申请 → 下载 → 校验哈希 → 解析成 `BillEntry`。

官方格式（GET /v3/bill/tradebill，bill_type=ALL）：第一行表头，随后每行一笔，
每个字段前加反引号防 Excel 科学计数；明细之后是以「总交易单数」开头的汇总段。
交易状态 SUCCESS 是收款行，REFUND 是退款行（退款按**申请日**进账单）。
不压缩下载：哈希直接对下载到的字节校验，没有"压缩前还是压缩后"的歧义。
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import date

from app.services.payments.bills import BillEntry, BillFormatError, BillNotReady, column_index, fen
from app.services.payments.wechat import transport
from app.services.payments.wechat.errors import WechatPayUpstreamError

_SUMMARY_MARKER = "总交易单数"

_COLUMNS = {
    "transaction_id": ("微信订单号",),
    "out_trade_no": ("商户订单号",),
    "trade_state": ("交易状态",),
    "settle_amount": ("应结订单金额",),
    "?order_amount": ("订单金额",),
    "refund_id": ("微信退款单号",),
    "out_refund_no": ("商户退款单号",),
    "refund_amount": ("退款金额",),
    "?apply_refund_amount": ("申请退款金额",),
    "fee": ("手续费",),
}


def parse_trade_bill(text: str) -> list[BillEntry]:
    lines = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    if not lines:
        raise BillFormatError("账单为空")
    header = [cell.strip() for cell in lines[0].split(",")]
    cols = column_index(header, _COLUMNS)
    entries: list[BillEntry] = []
    for line in lines[1:]:
        if line.startswith(_SUMMARY_MARKER):
            break
        if not line.startswith("`"):
            raise BillFormatError("账单明细行格式不对")
        cells = [cell.strip() for cell in line[1:].split(",`")]
        if len(cells) != len(header):
            raise BillFormatError(f"账单明细列数 {len(cells)} 与表头 {len(header)} 不符")
        state = cells[cols["trade_state"]]
        fee_fen = fen(cells[cols["fee"]])
        if state == "SUCCESS":
            amount_col = cols.get("order_amount", cols["settle_amount"])
            entries.append(
                BillEntry(
                    kind="payment",
                    out_trade_no=cells[cols["out_trade_no"]],
                    provider_trade_no=cells[cols["transaction_id"]] or None,
                    refund_no=None,
                    amount_fen=fen(cells[amount_col]),
                    fee_fen=fee_fen,
                )
            )
        elif state == "REFUND":
            amount_col = cols.get("apply_refund_amount", cols["refund_amount"])
            entries.append(
                BillEntry(
                    kind="refund",
                    out_trade_no=cells[cols["out_trade_no"]],
                    provider_trade_no=cells[cols["refund_id"]] or None,
                    refund_no=cells[cols["out_refund_no"]],
                    amount_fen=fen(cells[amount_col]),
                    fee_fen=fee_fen,
                )
            )
        else:
            # JSAPI 不会有撤销（REVOKED 是付款码场景）；出现了说明账单语义变了，整份不核。
            raise BillFormatError(f"未知交易状态: {state[:20]}")
    return entries


async def fetch_trade_bill(bill_date: date) -> list[BillEntry] | None:
    """返回当天账单条目；渠道说这天没有账单返回 None。"""
    try:
        meta = await transport.request(
            "GET", f"/v3/bill/tradebill?bill_date={bill_date.isoformat()}&bill_type=ALL"
        )
    except WechatPayUpstreamError as exc:
        if exc.code == "NO_STATEMENT_EXIST":
            return None
        if exc.code == "STATEMENT_CREATING":
            raise BillNotReady() from exc
        raise
    download_url = meta.get("download_url")
    hash_value = meta.get("hash_value")
    if not isinstance(download_url, str) or not isinstance(hash_value, str):
        raise BillFormatError("申请账单应答缺少 download_url / hash_value")
    if str(meta.get("hash_type") or "SHA1").upper() != "SHA1":
        raise BillFormatError(f"不支持的哈希类型: {meta.get('hash_type')}")
    content = await transport.download(download_url)
    if not hmac.compare_digest(hashlib.sha1(content).hexdigest(), hash_value.strip().lower()):
        raise BillFormatError("账单文件哈希与申请应答不符")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BillFormatError("账单不是 UTF-8 文本") from exc
    return parse_trade_bill(text)
