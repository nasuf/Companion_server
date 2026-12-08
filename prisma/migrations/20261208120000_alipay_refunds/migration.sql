-- 支付宝退款单（后台人工发起 alipay.trade.refund）。与 wechat_pay_refunds 平行。
-- 沿用项目 raw-SQL + IF NOT EXISTS 幂等惯例；alipay_orders 已有 refunded_at /
-- refunded_fen / status='refunded'，wallet_ledger 的 source 'alipay_refund' 无需迁移。
--
-- out_request_no 是支付宝的退款请求号：重试必须沿用同一个，支付宝保证同一请求号
-- 只退一次。所以"结果不确定"的退款单一直留在 pending，由 cron 查询或原号重提。
CREATE TABLE IF NOT EXISTS alipay_refunds (
    id              TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    out_request_no  TEXT NOT NULL,                   -- 退款请求号，支付宝侧幂等键
    out_trade_no    TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    amount_fen      INTEGER NOT NULL,
    status          TEXT NOT NULL,                   -- pending|success|failed
    reason          TEXT,
    actor_id        TEXT,                            -- 发起退款的管理员
    fail_reason     TEXT,
    success_time    TIMESTAMP(3),                    -- 支付宝 gmt_refund_pay
    raw_payload     JSONB NOT NULL DEFAULT '{}',     -- 最近一次应答的脱敏字段
    created_at      TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT alipay_refunds_out_request_no_unique UNIQUE (out_request_no),
    -- 随订单级联删除（订单随用户级联），账号注销不残留 user_id 行。
    CONSTRAINT alipay_refunds_order_fkey
        FOREIGN KEY (out_trade_no) REFERENCES alipay_orders(out_trade_no)
        ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT alipay_refunds_amount_check CHECK (amount_fen > 0),
    CONSTRAINT alipay_refunds_status_check
        CHECK (status IN ('pending', 'success', 'failed'))
);
CREATE INDEX IF NOT EXISTS alipay_refunds_order_idx
    ON alipay_refunds(out_trade_no, created_at DESC);
-- cron 扫描卡在 pending 的退款单。
CREATE INDEX IF NOT EXISTS alipay_refunds_pending_idx
    ON alipay_refunds(status, updated_at) WHERE status = 'pending';
-- 同一订单只能有一张进行中或已成功的退款单：后台双击、两人同时点都不会出两笔款。
CREATE UNIQUE INDEX IF NOT EXISTS alipay_refunds_open_unique
    ON alipay_refunds(out_trade_no) WHERE status IN ('pending', 'success');
