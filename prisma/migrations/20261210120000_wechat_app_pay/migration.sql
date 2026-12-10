-- 安卓 App 内微信支付（APP 支付）。
-- 1. 新下单开关，默认关闭；关闭时安卓仍走服务号付款引导。
-- 2. APP 支付不需要服务号 openid（权益发给下单时 JWT 里的账号），openid 改为可空。
-- 连续包月已下架，android_auto_renew_enabled 列代码不再读写；这里先不删列，
-- 部署失败回滚到旧版本时旧代码仍能读到它。
ALTER TABLE "system_config"
ADD COLUMN IF NOT EXISTS "wechat_app_pay_enabled" BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE "wechat_pay_orders" ALTER COLUMN "openid" DROP NOT NULL;
