"""Execute the Alipay deploy preflight against fake .env files."""
from pathlib import Path
import os
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/deploy_alipay_preflight.sh"
REQUIRED = ("ALIPAY_APP_ID", "ALIPAY_NOTIFY_URL", "ALIPAY_SELLER_ID")
NOTIFY_URL = "https://banshengcomp.com/api/pay/alipay/notifications"


def _run(tmp_path, values):
    env_file = tmp_path / ".env"
    env_file.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    # No sudo on CI runners; the script reads the key paths as the current user.
    return subprocess.run(["bash", str(SCRIPT), str(env_file)], text=True, capture_output=True,
                          env={**os.environ, "SUDO": ""}, timeout=10)


def _enabled(tmp_path):
    for name in ("app_private_key.txt", "alipay_public_key.txt"):
        (tmp_path / name).write_text("key")
    return {"ALIPAY_ENABLED": "true", "ALIPAY_APP_ID": "2021000000000001",
            "ALIPAY_NOTIFY_URL": NOTIFY_URL, "ALIPAY_SELLER_ID": "2088000000000001",
            "ALIPAY_USE_SANDBOX": "false",
            "ALIPAY_PRIVATE_KEY_PATH": str(tmp_path / "app_private_key.txt"),
            "ALIPAY_PUBLIC_KEY_PATH": str(tmp_path / "alipay_public_key.txt")}


@pytest.mark.parametrize("flag", ["false", "", None])
def test_disabled_checks_nothing(tmp_path, flag):
    values = {} if flag is None else {"ALIPAY_ENABLED": flag}
    assert _run(tmp_path, values).returncode == 0


def test_complete_config_passes(tmp_path):
    result = _run(tmp_path, _enabled(tmp_path))
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("key", REQUIRED)
def test_missing_value_blocks_deploy(tmp_path, key):
    values = _enabled(tmp_path)
    values[key] = ""
    result = _run(tmp_path, values)
    assert result.returncode == 1
    assert f"{key} is required" in result.stdout


@pytest.mark.parametrize("url", ["http://banshengcomp.com/api/pay/alipay/notifications",
                                 "https://banshengcomp.com/api/pay/alipay/notify"])
def test_bad_notify_url_blocks_deploy(tmp_path, url):
    values = {**_enabled(tmp_path), "ALIPAY_NOTIFY_URL": url}
    result = _run(tmp_path, values)
    assert result.returncode == 1
    assert "ALIPAY_NOTIFY_URL must be https" in result.stdout


def test_sandbox_blocks_deploy(tmp_path):
    result = _run(tmp_path, {**_enabled(tmp_path), "ALIPAY_USE_SANDBOX": "true"})
    assert result.returncode == 1
    assert "ALIPAY_USE_SANDBOX must be false" in result.stdout


@pytest.mark.parametrize("key", ["ALIPAY_PRIVATE_KEY_PATH", "ALIPAY_PUBLIC_KEY_PATH"])
@pytest.mark.parametrize("path", ["", "/nonexistent/key.txt"])
def test_unreadable_key_blocks_deploy(tmp_path, key, path):
    values = _enabled(tmp_path)
    values[key] = path
    result = _run(tmp_path, values)
    assert result.returncode == 1
    assert f"{key} must point to a readable key file" in result.stdout


def test_workflow_runs_preflight_before_production_stop():
    workflow = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text())
    step = next(s for s in workflow["jobs"]["deploy"]["steps"]
                if s["name"] == "Deploy server stack on VPS")
    script = step["with"]["script"]
    assert script.index("bash scripts/deploy_alipay_preflight.sh") < script.index(
        'echo "==> Stopping server before migrations"')
    for key in ("ALIPAY_ENABLED=", "ALIPAY_APP_ID=", "ALIPAY_PRIVATE_KEY_PATH=",
                "ALIPAY_PUBLIC_KEY_PATH=", "ALIPAY_NOTIFY_URL=", "ALIPAY_SELLER_ID=",
                "ALIPAY_USE_SANDBOX="):
        assert key in script
