"""支付宝交易账单：申请下载地址 → 下载 ZIP → 解析「业务明细.csv」成 `BillEntry`。

官方格式（alipay.data.dataservice.bill.downloadurl.query，bill_type=trade）：ZIP 里
一般有业务明细与业务汇总两份 GBK 编码的 CSV；明细以 ``#`` 开头的行是说明与合计，
其余是表头 + 每行一条记录。业务类型「交易」是收款行，「退款」是退款行（金额为负，
退款按**完成时间**进账单），退款行的「退款批次号/请求号」就是我方 out_request_no。
商户可在商家中心调整列顺序，所以按列名定位。
"""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import date

from app.services.payments.alipay import transport
from app.services.payments.alipay.errors import AlipayUpstreamError
from app.services.payments.bills import BillEntry, BillFormatError, column_index, fen

# 账单日没有账单：线上实际返回 isp.bill_not_exist，规范写的是 BILL_NOT_EXIST。
_NO_BILL_SUB_CODES = frozenset({"isp.bill_not_exist", "BILL_NOT_EXIST", "NO_BILL_DATA"})
_DETAIL_SUFFIX = "业务明细.csv"
# 解压后的上限：日账单远小于这个量级，超过按损坏处理（防压缩炸弹）。
_MAX_DETAIL_BYTES = 50 * 1024 * 1024

_COLUMNS = {
    "trade_no": ("支付宝交易号",),
    "out_trade_no": ("商户订单号",),
    "business_type": ("业务类型",),
    "amount": ("订单金额",),
    "out_request_no": ("退款批次号/请求号",),
    "fee": ("服务费",),
}


def _zip_name(info: zipfile.ZipInfo) -> str:
    # 没有 UTF-8 标志位的文件名 zipfile 按 cp437 解码；支付宝实际是 GBK。
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("gbk")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def extract_detail_csv(content: bytes) -> str:
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise BillFormatError("账单不是合法 ZIP") from exc
    with archive:
        details = [info for info in archive.infolist() if _zip_name(info).endswith(_DETAIL_SUFFIX)]
        if len(details) != 1:
            raise BillFormatError(f"账单压缩包里有 {len(details)} 份业务明细")
        if details[0].file_size > _MAX_DETAIL_BYTES:
            raise BillFormatError("业务明细过大")
        raw = archive.read(details[0])
    try:
        return raw.decode("gbk")
    except UnicodeDecodeError as exc:
        raise BillFormatError("业务明细不是 GBK 文本") from exc


def parse_trade_bill(text: str) -> list[BillEntry]:
    rows = [
        [cell.strip() for cell in row]
        for row in csv.reader(line for line in text.splitlines() if not line.startswith("#"))
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        raise BillFormatError("业务明细为空")
    header = rows[0]
    cols = column_index(header, _COLUMNS)
    entries: list[BillEntry] = []
    for row in rows[1:]:
        if len(row) != len(header):
            raise BillFormatError(f"业务明细列数 {len(row)} 与表头 {len(header)} 不符")
        business_type = row[cols["business_type"]]
        if business_type == "交易":
            entries.append(
                BillEntry(
                    kind="payment",
                    out_trade_no=row[cols["out_trade_no"]],
                    provider_trade_no=row[cols["trade_no"]] or None,
                    refund_no=None,
                    amount_fen=fen(row[cols["amount"]]),
                    fee_fen=fen(row[cols["fee"]]),
                )
            )
        elif business_type == "退款":
            entries.append(
                BillEntry(
                    kind="refund",
                    out_trade_no=row[cols["out_trade_no"]],
                    provider_trade_no=row[cols["trade_no"]] or None,
                    refund_no=row[cols["out_request_no"]],
                    amount_fen=fen(row[cols["amount"]]),
                    fee_fen=fen(row[cols["fee"]]),
                )
            )
        else:
            raise BillFormatError(f"未知业务类型: {business_type[:20]}")
    return entries


async def fetch_trade_bill(bill_date: date) -> list[BillEntry] | None:
    """返回当天账单条目；支付宝说这天没有账单返回 None。"""
    try:
        response = await transport.call(
            "alipay.data.dataservice.bill.downloadurl.query",
            biz_content={"bill_type": "trade", "bill_date": bill_date.isoformat()},
        )
    except AlipayUpstreamError as exc:
        if exc.sub_code in _NO_BILL_SUB_CODES:
            return None
        raise
    url = response.get("bill_download_url")
    if not isinstance(url, str) or not url:
        raise BillFormatError("申请账单应答缺少 bill_download_url")
    return parse_trade_bill(extract_detail_csv(await transport.download(url)))
