"""支付宝生产配置自检：缺凭证或地址写错必须启动失败，而不是上线后每笔支付报错。"""

from __future__ import annotations

import pytest


def _production_settings(**overrides):
    """构造一份打开支付宝的生产配置。"""
    from app.config import Settings

    base = {
        "app_env": "production",
        "jwt_secret": "x" * 48,
        "cors_allowed_origins": "https://banshengcomp.com",
        # 只测支付宝分支：本地 .env 可能打开 Apple / 微信，会先抛它们的错。
        "apple_iap_enabled": False,
        "wechatpay_enabled": False,
        "alipay_enabled": True,
        "alipay_app_id": "2021000000000001",
        "alipay_private_key_path": "/app/companion-secrets/alipay/app_private_key.txt",
        "alipay_public_key_path": "/app/companion-secrets/alipay/alipay_public_key.txt",
        "alipay_notify_url": "https://banshengcomp.com/api/pay/alipay/notifications",
        "alipay_seller_id": "2088000000000001",
        "alipay_use_sandbox": False,
    }
    base.update(overrides)
    return Settings(**base)


@pytest.mark.parametrize(
    "field,name",
    [
        ("alipay_app_id", "ALIPAY_APP_ID"),
        ("alipay_private_key_path", "ALIPAY_PRIVATE_KEY_PATH"),
        ("alipay_public_key_path", "ALIPAY_PUBLIC_KEY_PATH"),
        ("alipay_seller_id", "ALIPAY_SELLER_ID"),
    ],
)
def test_production_requires_each_credential(field, name):
    with pytest.raises(RuntimeError, match=name):
        _production_settings(**{field: "  "}).validate_security_config()


@pytest.mark.parametrize("url", ["", "http://banshengcomp.com/api/pay/alipay/notifications"])
def test_production_requires_https_notify_url(url):
    with pytest.raises(RuntimeError, match=r"ALIPAY_NOTIFY_URL\(https\)"):
        _production_settings(alipay_notify_url=url).validate_security_config()


@pytest.mark.parametrize(
    "url",
    ["https://banshengcomp.com/api/pay/alipay/notify", "https://banshengcomp.com/"],
)
def test_production_requires_notify_url_pointing_at_route(url):
    """path 写错时回调全部 404，只能靠查单兜底，必须启动时拦住。"""
    with pytest.raises(RuntimeError, match=r"ALIPAY_NOTIFY_URL\(path"):
        _production_settings(alipay_notify_url=url).validate_security_config()


def test_production_rejects_sandbox_gateway():
    with pytest.raises(RuntimeError, match="ALIPAY_USE_SANDBOX=false"):
        _production_settings(alipay_use_sandbox=True).validate_security_config()


def test_production_passes_with_complete_config():
    _production_settings().validate_security_config()
    # 末尾带斜杠也认。
    _production_settings(
        alipay_notify_url="https://banshengcomp.com/api/pay/alipay/notifications/"
    ).validate_security_config()


def test_disabled_alipay_skips_validation():
    """未启用时不校验：商户配置下来之前，生产照常启动。"""
    _production_settings(
        alipay_enabled=False, alipay_app_id="", alipay_notify_url=""
    ).validate_security_config()
