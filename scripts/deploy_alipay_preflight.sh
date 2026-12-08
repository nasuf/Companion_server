#!/usr/bin/env bash
# Run by deploy.yml from the server directory after .env is regenerated and
# before production stops. With ALIPAY_ENABLED=true the app refuses to start on
# an incomplete config (Settings.validate_security_config), so a half-configured
# Alipay must fail the deploy instead of taking the server down. Disabled (the
# default) checks nothing.
set -euo pipefail

env_file="${1:-.env}"
env_value() { grep -E "^$1=" "$env_file" | cut -d= -f2- || true; }

if [ "$(env_value ALIPAY_ENABLED)" != "true" ]; then
  exit 0
fi
for key in ALIPAY_APP_ID ALIPAY_NOTIFY_URL ALIPAY_SELLER_ID; do
  if [ -z "$(env_value "$key")" ]; then
    echo "$key is required when ALIPAY_ENABLED=true"
    exit 1
  fi
done
notify_url="$(env_value ALIPAY_NOTIFY_URL)"
case "$notify_url" in
  https://*/pay/alipay/notifications | https://*/pay/alipay/notifications/) ;;
  *)
    echo "ALIPAY_NOTIFY_URL must be https and end with /pay/alipay/notifications"
    exit 1
    ;;
esac
if [ "$(env_value ALIPAY_USE_SANDBOX)" = "true" ]; then
  echo "ALIPAY_USE_SANDBOX must be false in production"
  exit 1
fi
for key in ALIPAY_PRIVATE_KEY_PATH ALIPAY_PUBLIC_KEY_PATH; do
  path_value="$(env_value "$key")"
  if [ -z "$path_value" ] || ! ${SUDO-sudo} test -r "$path_value"; then
    echo "$key must point to a readable key file on the VPS when ALIPAY_ENABLED=true"
    exit 1
  fi
done
