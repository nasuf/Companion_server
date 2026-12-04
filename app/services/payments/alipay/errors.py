"""支付宝支付模块的错误类型（与微信 payments/wechat/errors.py 平行，互不依赖）。"""

from __future__ import annotations


class AlipayError(Exception):
    """支付宝支付模块的错误基类。"""


class AlipayConfigError(AlipayError):
    """缺少或非法的配置（appid、密钥路径等）。属于运维问题。"""


class AlipaySignatureError(AlipayError):
    """回调或应答验签失败。一律拒绝处理，绝不"先发货再说"。"""


class AlipayUpstreamError(AlipayError):
    """支付宝网关返回错误。``code``/``sub_code`` 仅用于后台排查与日志。"""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        sub_code: str | None = None,
        message: str | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.sub_code = sub_code
        self.message = message


class AlipayUnknownProductError(AlipayError):
    """下单请求里的 product_id 不在服务端目录中。"""

    def __init__(self, product_id: str) -> None:
        super().__init__(f"unknown product: {product_id}")
        self.product_id = product_id


class AlipayTrialUsedError(AlipayError):
    """¥1 体验账号级限购一次（与 Apple / 微信渠道共用同一标记）。"""


class AlipayOrderStateError(AlipayError):
    """订单状态不允许当前操作（如对未支付订单发起退款）。"""
