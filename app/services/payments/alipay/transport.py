"""支付宝开放平台传输层（公钥模式 + RSA2）：请求签名、通知与应答验签、网关调用。

安全红线（这些是支付资金安全的地基，改动必须 review）：
* 请求签名：取全部参数，剔除 ``sign`` 与空值，按参数名 ASCII 升序拼成
  ``k=v&k=v``（**原始值，不做 URL 编码**），用应用私钥 SHA256withRSA 签名后
  base64。``sign_type`` 参与签名。签完才对每个值做 URL 编码。
  （https://opendocs.alipay.com/common/057k53）
* 通知验签：剔除 ``sign`` **和** ``sign_type``，其余参数（已解码）按字典序拼接，
  用**支付宝公钥**（不是应用公钥）验签。验签失败一律拒绝，绝不"先发货再说"。
  （https://opendocs.alipay.com/common/02mse7）
* 同步应答验签：只对 ``<method>_response`` 的**原始 JSON 子串**验签，必须从原始
  响应文本截取，解析后重新序列化会改变转义导致验签失败。

用公钥模式而非证书模式：只做 APP 收款与查单，不调资金支出类接口（官方规定那类
接口才强制证书模式），公钥模式没有证书序列号的计算与轮换问题。

**本模块不碰 DB、不做业务判断**，便于单测直接构造签名。
"""

from __future__ import annotations

import base64
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping
from urllib.parse import quote_plus, urlsplit

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from app.config import settings
from app.services.payments.alipay.errors import (
    AlipayConfigError,
    AlipaySignatureError,
    AlipayUpstreamError,
)

logger = logging.getLogger(__name__)

SIGN_TYPE = "RSA2"
CHARSET = "utf-8"
API_VERSION = "1.0"

_CST = timezone(timedelta(hours=8))
# 支付宝网关的 timestamp 与 time_expire 都是北京时间 "yyyy-MM-dd HH:mm:ss"。
_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _read_key_file(path: str, *, label: str) -> bytes:
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as exc:
        raise AlipayConfigError(f"{label} 不可读: {path}") from exc


def _as_pem(raw: bytes, *, private: bool) -> bytes:
    """开放平台复制出来的密钥是不带头尾的裸 base64：补上 PEM 头尾再加载。

    已经是 PEM 的原样返回。私钥按 PKCS8（密钥工具默认格式）补头。
    """
    text = raw.decode("ascii", errors="strict").strip()
    if text.startswith("-----BEGIN"):
        return text.encode("ascii")
    body = "".join(text.split())
    label = "PRIVATE KEY" if private else "PUBLIC KEY"
    lines = [body[i : i + 64] for i in range(0, len(body), 64)]
    return ("\n".join([f"-----BEGIN {label}-----", *lines, f"-----END {label}-----"]) + "\n").encode(
        "ascii"
    )


def _load_private_key() -> rsa.RSAPrivateKey:
    """应用私钥，用于请求签名。进程内缓存，避免每次下单读盘。"""
    cached = _load_private_key.cache  # type: ignore[attr-defined]
    if cached is not None:
        return cached
    path = settings.alipay_private_key_path.strip()
    if not path:
        raise AlipayConfigError("ALIPAY_PRIVATE_KEY_PATH 未配置")
    try:
        key = serialization.load_pem_private_key(
            _as_pem(_read_key_file(path, label="支付宝应用私钥"), private=True),
            password=None,
        )
    except (ValueError, UnicodeDecodeError) as exc:
        raise AlipayConfigError("支付宝应用私钥格式无法解析") from exc
    if not isinstance(key, rsa.RSAPrivateKey):
        raise AlipayConfigError("支付宝应用私钥不是 RSA 私钥")
    if key.key_size < 2048:
        raise AlipayConfigError("支付宝 RSA2 要求密钥至少 2048 位")
    _load_private_key.cache = key  # type: ignore[attr-defined]
    return key


_load_private_key.cache = None  # type: ignore[attr-defined]


def _load_public_key() -> rsa.RSAPublicKey:
    """支付宝公钥（开放平台「支付宝公钥」，不是应用公钥），用于通知与应答验签。"""
    cached = _load_public_key.cache  # type: ignore[attr-defined]
    if cached is not None:
        return cached
    path = settings.alipay_public_key_path.strip()
    if not path:
        raise AlipayConfigError("ALIPAY_PUBLIC_KEY_PATH 未配置")
    try:
        key = serialization.load_pem_public_key(
            _as_pem(_read_key_file(path, label="支付宝公钥"), private=False)
        )
    except (ValueError, UnicodeDecodeError) as exc:
        raise AlipayConfigError("支付宝公钥格式无法解析") from exc
    if not isinstance(key, rsa.RSAPublicKey):
        raise AlipayConfigError("支付宝公钥不是 RSA 公钥")
    _load_public_key.cache = key  # type: ignore[attr-defined]
    return key


_load_public_key.cache = None  # type: ignore[attr-defined]


def reset_key_cache() -> None:
    """测试用：切换 settings 中的密钥路径后清缓存。"""
    _load_private_key.cache = None  # type: ignore[attr-defined]
    _load_public_key.cache = None  # type: ignore[attr-defined]


def _app_id() -> str:
    app_id = settings.alipay_app_id.strip()
    if not app_id:
        raise AlipayConfigError("ALIPAY_APP_ID 未配置")
    return app_id


def gateway_url() -> str:
    return (
        settings.alipay_sandbox_gateway if settings.alipay_use_sandbox else settings.alipay_gateway
    ).strip()


def format_time(moment: datetime) -> str:
    """北京时间 "yyyy-MM-dd HH:mm:ss"（支付宝 timestamp / time_expire 的格式）。"""
    return moment.astimezone(_CST).strftime(_TIME_FORMAT)


def parse_time(value: Any) -> datetime | None:
    """解析通知里的 gmt_payment 等北京时间。失败不致命，置空即可。

    退款通知的 gmt_refund 带毫秒（``2018-08-26 10:34:44.340``），按秒截断。
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.strptime(value.strip().split(".")[0], _TIME_FORMAT).replace(tzinfo=_CST)
    except ValueError:
        logger.warning("alipay unparsable timestamp")
        return None


def yuan(fen: int) -> str:
    """分 → 支付宝 total_amount（单位元，两位小数的字符串）。"""
    if fen <= 0:
        raise ValueError("amount must be positive")
    return f"{fen // 100}.{fen % 100:02d}"


def fen_from_yuan(value: Any) -> int | None:
    """支付宝回调/查单里的元金额 → 分。格式不对返回 None（调用方按"金额缺失"处理）。

    只接受 "整数" 或 "整数.一到两位小数"，不走 float，避免 0.1+0.2 式的精度误差。
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    whole, sep, frac = text.partition(".")
    if not whole.isdigit() or (sep and not (frac.isdigit() and 1 <= len(frac) <= 2)):
        return None
    return int(whole) * 100 + (int(frac.ljust(2, "0")) if sep else 0)


def sign_content(params: Mapping[str, Any]) -> str:
    """请求待签名串：剔除 sign 与空串，按参数名 ASCII 升序，原始值拼接。

    只剔除空串、不剔除纯空白（与官方 SDK getSignContent 一致）：orderStr 里会
    带上这个值，支付宝验签时也会算进去。
    """
    items = sorted(
        (key, str(value))
        for key, value in params.items()
        if key != "sign" and value is not None and str(value) != ""
    )
    return "&".join(f"{key}={value}" for key, value in items)


def verify_content(params: Mapping[str, Any]) -> str:
    """通知待验签串：剔除 sign、sign_type 与空值，其余参与（值为已解码的原文）。

    空值必须剔除：支付宝签名时不含空参数（与官方 SDK getSignCheckContentV1 一致），
    而表单解析会把 ``passback_params=`` 保留成 ""，带进来就永远验不过。
    """
    items = sorted(
        (key, str(value))
        for key, value in params.items()
        if key not in ("sign", "sign_type") and value is not None and str(value) != ""
    )
    return "&".join(f"{key}={value}" for key, value in items)


def sign(content: str) -> str:
    signature = _load_private_key().sign(
        content.encode(CHARSET), padding.PKCS1v15(), hashes.SHA256()
    )
    return base64.b64encode(signature).decode("ascii")


def verify(content: str, signature: str) -> None:
    """用支付宝公钥验签。失败抛 AlipaySignatureError。"""
    try:
        signature_bytes = base64.b64decode(signature, validate=True)
    except (ValueError, TypeError) as exc:
        raise AlipaySignatureError("签名不是合法 base64") from exc
    # 公钥配错要报配置错误，不能被下面的 except 吞成"验签未通过"误导排查。
    public_key = _load_public_key()
    try:
        public_key.verify(
            signature_bytes, content.encode(CHARSET), padding.PKCS1v15(), hashes.SHA256()
        )
    except Exception as exc:  # InvalidSignature 及其它 crypto 异常
        raise AlipaySignatureError("验签未通过") from exc


def _common_params(method: str, *, biz_content: dict[str, Any]) -> dict[str, str]:
    return {
        "app_id": _app_id(),
        "method": method,
        "format": "JSON",
        "charset": CHARSET,
        "sign_type": SIGN_TYPE,
        "timestamp": format_time(datetime.now(timezone.utc)),
        "version": API_VERSION,
        "biz_content": json.dumps(biz_content, ensure_ascii=False, separators=(",", ":")),
    }


def build_app_pay_order_string(*, biz_content: dict[str, Any], notify_url: str) -> str:
    """alipay.trade.app.pay 的 orderStr：本地签名，不请求网关，交给客户端 SDK。

    形式与官方响应示例一致：全部参数（含 sign）按键名升序，每个值单独
    quote_plus 编码后用 & 连接。签名基于编码**前**的原始值。
    """
    params = _common_params("alipay.trade.app.pay", biz_content=biz_content)
    params["notify_url"] = notify_url
    params["sign"] = sign(sign_content(params))
    return "&".join(
        f"{key}={quote_plus(value, encoding=CHARSET)}" for key, value in sorted(params.items())
    )


def verify_notification(params: Mapping[str, str]) -> None:
    """异步通知验签。sign_type 必须是 RSA2，防止被降级成别的算法。"""
    signature = params.get("sign")
    if not signature:
        raise AlipaySignatureError("通知缺少 sign")
    if params.get("sign_type") != SIGN_TYPE:
        raise AlipaySignatureError(f"不支持的 sign_type: {params.get('sign_type') or '(空)'}")
    verify(verify_content(params), signature)


def extract_signed_response(text: str, method: str) -> tuple[str, str]:
    """从网关原始应答文本截取 ``<method>_response`` 的 JSON 子串与 sign。

    必须按原文截取：支付宝对原始字节签名，重新序列化会改变 ``\\/`` 之类的
    转义而验签失败。先用 json 解析定位，再在原文里找出对应子串。
    """
    key = method.replace(".", "_") + "_response"
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AlipayUpstreamError("支付宝应答不是合法 JSON") from exc
    if not isinstance(decoded, dict) or not isinstance(decoded.get(key), dict):
        raise AlipayUpstreamError(f"支付宝应答缺少 {key}")
    signature = decoded.get("sign")
    marker = f'"{key}"'
    start = text.find(marker)
    if start < 0:
        raise AlipayUpstreamError(f"支付宝应答缺少 {key}")
    brace = text.find("{", start + len(marker))
    if brace < 0:
        raise AlipayUpstreamError(f"支付宝应答缺少 {key}")
    end = _matching_brace(text, brace)
    if not isinstance(signature, str) or not signature:
        raise AlipaySignatureError("支付宝应答缺少 sign")
    return text[brace : end + 1], signature


def _matching_brace(text: str, start: int) -> int:
    """从 start 处的 { 找配对的 }，跳过字符串里的括号与转义。"""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    raise AlipayUpstreamError("支付宝应答 JSON 不完整")


async def call(method: str, *, biz_content: dict[str, Any]) -> dict[str, Any]:
    """调用网关接口（查单等）。应答先验签再解析，返回 ``<method>_response`` 对象。

    网关返回业务失败（code != 10000）时抛 AlipayUpstreamError，带上 code /
    sub_code 供调用方区分（如查单的 ACQ.TRADE_NOT_EXIST 表示"还没付"）。
    """
    params = _common_params(method, biz_content=biz_content)
    params["sign"] = sign(sign_content(params))
    # biz_content 放 body，其余公共参数放 query（官方推荐；charset 必须在 query）。
    body = {"biz_content": params.pop("biz_content")}
    timeout = httpx.Timeout(settings.alipay_timeout_s, connect=3.0)
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(
                gateway_url(),
                params=params,
                data=body,
                headers={"User-Agent": "companion-server/alipay"},
            )
    except httpx.HTTPError as exc:
        raise AlipayUpstreamError(f"支付宝请求失败: {type(exc).__name__}") from exc

    text = response.text or ""
    if response.status_code >= 400:
        raise AlipayUpstreamError(
            f"支付宝网关返回 HTTP {response.status_code}", status_code=response.status_code
        )
    content, signature = extract_signed_response(text, method)
    verify(content, signature)
    result = json.loads(content)
    code = str(result.get("code") or "")
    if code != "10000":
        raise AlipayUpstreamError(
            f"支付宝接口返回 {code or 'unknown'}: {result.get('sub_code') or ''}",
            status_code=response.status_code,
            code=code or None,
            sub_code=result.get("sub_code") if isinstance(result.get("sub_code"), str) else None,
            message=result.get("sub_msg") if isinstance(result.get("sub_msg"), str) else None,
        )
    return result


# 账单下载地址的域名白名单（生产 dwbillcenter.alipay.com，沙箱在 alipaydev.com 下）。
_BILL_HOST_SUFFIXES = (".alipay.com", ".alipaydev.com")


async def download(url: str) -> bytes:
    """下载 bill_download_url 指向的账单压缩包（地址自带签名，30 秒内有效）。"""
    host = (urlsplit(url.strip()).hostname or "").lower()
    if urlsplit(url.strip()).scheme != "https" or not host.endswith(_BILL_HOST_SUFFIXES):
        raise AlipayUpstreamError("账单下载地址不是支付宝域名")
    timeout = httpx.Timeout(settings.alipay_timeout_s, connect=3.0)
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.get(url.strip(), headers={"User-Agent": "companion-server/alipay"})
    except httpx.HTTPError as exc:
        raise AlipayUpstreamError(f"支付宝账单下载失败: {type(exc).__name__}") from exc
    if response.status_code >= 400:
        raise AlipayUpstreamError(
            f"支付宝账单下载返回 HTTP {response.status_code}", status_code=response.status_code
        )
    return response.content
