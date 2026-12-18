# Payments

Three real-money channels share one wallet and VIP model. Each channel has a
deploy-level switch (environment, keys present) and an operations-level switch
(`system_config`, changed in the admin console 系统设置 / 支付管理). Both must be on
before a user can place an order. Settlement of already-paid orders never depends on
the operations switch (`app/services/payments/availability.py`).

| Channel | Client | Deploy switch | Operations switch | Public routes |
|---|---|---|---|---|
| Apple IAP | iOS app | `APPLE_IAP_ENABLED` | `real_money_payments_enabled` (historical name, released builds read it) | `/iap/apple/availability`, `/purchase-permission`, `/verify`, `/notifications` |
| WeChat Pay JSAPI | Official Account H5 (`m.html`) | `WECHATPAY_ENABLED` | `wechat_pay_purchases_enabled` | `/pay/wechat/catalog`, `/authorize`, `/orders`, `/orders/{out_trade_no}`, `/notifications` |
| WeChat Pay APP | Android app | `WECHATPAY_ENABLED` | `wechat_app_pay_enabled` | `/pay/wechat/app-orders` |
| Alipay APP | Android app | `ALIPAY_ENABLED` | `alipay_purchases_enabled` (defaults **on** when the row is missing) | `/pay/alipay/orders`, `/orders/{out_trade_no}`, `/notifications` |

Android reads its three switches in one call: `/store/android-settings`.

## Granting

- Apple: only the `transactionId` is trusted; entitlement fields come from the
  Apple-verified payload. `iap_transactions (provider, transaction_id)` is unique and
  `record_and_grant` (`grant.py`) inserts with `ON CONFLICT DO NOTHING` in one
  transaction with the wallet ledger, so verify calls and renewal webhooks are
  idempotent.
- WeChat and Alipay: orders, notifications and refunds use parallel tables per
  channel (`payments/wechat/`, `payments/alipay/`). A paid notification or a query
  result grants once per order.
- The ¥1 monthly VIP trial is **off sale** since 2026-12-17
  (`wallet.VIP_TRIAL_ON_SALE = False`). Every channel rejects new trial orders;
  existing trial members keep their days.

## Background jobs (`jobs/scheduler.py`)

| Job | Schedule (Beijing) | Purpose |
|---|---|---|
| `wechat_pay_reconcile`, `alipay_reconcile` | every 5 min | query unsettled orders when a notification was lost; close expired unpaid orders |
| `payment_bill_reconcile` | 10:30 and 15:30 | download T+1 official bills and compare with our orders and refunds (`bills.py`); writes only `payment_bill_runs` / `payment_bill_diffs` |
| `iap_notification_retry` | every 10 min | retry failed Apple server notifications |
| `vip_monthly_grant` | 02:45 | monthly VIP benefits |
| `vip_expire_clear` | 02:50 | clear expired VIP state |

Bill reconciliation never changes orders, refunds or wallets. A difference is resolved
by a person in the admin console (`/bills/diffs/{diff_id}/resolve`).

## Refunds (admin only)

`POST /admin-api/wechat-pay/refunds` and `POST /admin-api/alipay/refunds`. The rule
(2026-11-25) is a full refund of the amount paid, regardless of use. Coins are
reclaimed as far as the balance allows (floor 0); VIP days are recomputed after the
order leaves `granted`. Alipay refunds are synchronous and idempotent by
`out_request_no`; a retry must reuse the original number. Apple refunds arrive as
Apple notifications.

## Admin console

支付管理 lists transactions, subscriptions, notifications, VIP members and recharges
(`/admin-api/payments/*`), WeChat and Alipay orders, and the audit pages
(`payment_audit.py`: order detail, exception summary, bill runs and manual
re-reconcile within three months).

## Configuration

See the "Feature modules" table in `DEPLOYMENT.md`. Private keys and certificates are
placed by hand under `/app/companion-secrets/{iap,wechatpay,alipay}/`; the deploy
preflight scripts fail the deploy when a channel is enabled with missing or unreadable
files.
