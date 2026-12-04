-- 支付宝 APP 支付（alipay.trade.app.pay）：订单主账、回调审计、新下单开关。
-- 与微信支付、Apple IAP 三者完全分表：wechat_pay_* 与 iap_* 一行不动。共享的只有
-- user_wallets（vip_until / ticket_balance / vip_trial_used）与 wallet_ledger 流水，
-- 以及 vip/entitlements.py 里合并 vip_until 的那一步。
-- 沿用项目 raw-SQL + IF NOT EXISTS 幂等惯例（见 20261125010000_wechat_pay）。
--
-- 没有 openid 映射表：支付宝 APP 支付由客户端拉起支付宝 App，付款人身份由支付宝
-- 侧确认，我方不需要、也拿不到付款人标识。发给谁只认下单时写定的 user_id。

-- 1. 订单主账。out_trade_no 由服务端生成且唯一 = 到账幂等地基。
--    金额、商品、user_id 全部在下单时由服务端写定；回调只按 out_trade_no 回链，
--    回调里的金额仅用于校验（不等则拒绝发放并留痕），绝不用于决定发多少。
CREATE TABLE IF NOT EXISTS alipay_orders (
    id                TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    out_trade_no      TEXT NOT NULL,                 -- 商户订单号，幂等键
    trade_no          TEXT,                          -- 支付宝交易号（支付成功后才有）
    app_id            TEXT NOT NULL,                 -- 下单时的开放平台应用 id
    seller_id         TEXT,                           -- 收款方 pid，回调校验用
    user_id           TEXT NOT NULL,
    product_id        TEXT NOT NULL,
    product_title     TEXT NOT NULL,
    kind              TEXT NOT NULL,                 -- consumable（APP 支付不做签约扣款）
    amount_fen        INTEGER NOT NULL,              -- 应付金额（分），服务端定价
    paid_amount_fen   INTEGER,                        -- 实付金额（分），来自回调
    currency          TEXT NOT NULL DEFAULT 'CNY',
    vip_days          INTEGER NOT NULL DEFAULT 0,    -- 下单时快照的权益，改价不影响历史单
    ticket_amount     INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL,                 -- created|paid|granted|closed|refunded|failed
    trade_status      TEXT,                          -- 支付宝侧 trade_status 原值
    success_time      TIMESTAMP(3),                  -- 支付宝侧支付完成时间（gmt_payment）
    granted_at        TIMESTAMP(3),                  -- 我方权益发放时间
    closed_at         TIMESTAMP(3),
    refunded_at       TIMESTAMP(3),
    refunded_fen      INTEGER NOT NULL DEFAULT 0,
    wallet_ledger_source_id TEXT,                    -- 回链 wallet_ledger.(source, source_id)
    fail_reason       TEXT,                          -- 发放失败原因（后台排查用）
    notify_id         TEXT,                          -- 最后一次处理的回调 notify_id
    raw_payload       JSONB NOT NULL DEFAULT '{}',   -- 最近一次查单/回调的脱敏明文
    created_at        TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at        TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- 与 iap_transactions / wechat_pay_orders 一致随用户级联删除：账号注销
    -- （user_erasure.verify_erasure）要求不残留任何 user_id 行。对账以支付宝
    -- 商家平台的交易记录为准。
    CONSTRAINT alipay_orders_user_id_fkey
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT alipay_orders_out_trade_no_unique UNIQUE (out_trade_no),
    CONSTRAINT alipay_orders_kind_check CHECK (kind IN ('consumable')),
    CONSTRAINT alipay_orders_status_check
        CHECK (status IN ('created', 'paid', 'granted', 'closed', 'refunded', 'failed')),
    CONSTRAINT alipay_orders_amount_check CHECK (amount_fen > 0),
    CONSTRAINT alipay_orders_refunded_check
        CHECK (refunded_fen >= 0 AND refunded_fen <= amount_fen)
);
-- 支付宝交易号在有值时也必须唯一（同一笔支付不能回链到两张订单）。
CREATE UNIQUE INDEX IF NOT EXISTS alipay_orders_trade_no_unique
    ON alipay_orders(trade_no) WHERE trade_no IS NOT NULL;
CREATE INDEX IF NOT EXISTS alipay_orders_user_idx
    ON alipay_orders(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS alipay_orders_status_idx
    ON alipay_orders(status, created_at DESC);
-- 未支付订单的查单兜底扫描（回调丢失时由 cron 主动查单）。
CREATE INDEX IF NOT EXISTS alipay_orders_pending_idx
    ON alipay_orders(status, updated_at) WHERE status = 'created';

-- 2. 回调原始审计 + 幂等。收到即落库、再处理，失败留 process_error 供后台查。
--    notify_id 由支付宝生成且全局唯一，作为幂等键（与微信的 notify_id 同角色）。
CREATE TABLE IF NOT EXISTS alipay_notifications (
    id              TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    notify_id       TEXT NOT NULL,                   -- 支付宝通知校验 id，幂等键
    notify_type     TEXT,                            -- trade_status_sync 等
    trade_status    TEXT,                            -- TRADE_SUCCESS / TRADE_CLOSED …
    out_trade_no    TEXT,
    trade_no        TEXT,
    decoded_payload JSONB NOT NULL DEFAULT '{}',     -- 验签通过后的脱敏表单参数
    processed_at    TIMESTAMP(3),
    process_error   TEXT,
    received_at     TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT alipay_notifications_notify_id_unique UNIQUE (notify_id)
);
CREATE INDEX IF NOT EXISTS alipay_notifications_status_idx
    ON alipay_notifications(trade_status, received_at DESC);
CREATE INDEX IF NOT EXISTS alipay_notifications_unprocessed_idx
    ON alipay_notifications(processed_at, received_at DESC);
CREATE INDEX IF NOT EXISTS alipay_notifications_order_idx
    ON alipay_notifications(out_trade_no, received_at DESC);

-- 3. 新下单开关，与 Apple / 微信各自独立：一个渠道关着另一个仍可开。
--    默认 TRUE：真正能否下单还取决于部署开关 ALIPAY_ENABLED（密钥、签约就位
--    才会打开），这个开关只给后台在出问题时单独关掉支付宝。
ALTER TABLE "system_config"
ADD COLUMN IF NOT EXISTS "alipay_purchases_enabled" BOOLEAN NOT NULL DEFAULT TRUE;

-- 4. wallet_ledger 的 source 没有白名单约束（见 20260905120000_apple_iap），
--    新 source 'alipay' / 'alipay_refund' 无需迁移即可写入。
