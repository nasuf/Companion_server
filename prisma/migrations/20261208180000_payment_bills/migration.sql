-- 微信 / 支付宝官方对账单核对（T+1 日账单 vs 我方订单与退款单）。
-- 只记核对结果与差异，不改订单、不发起退款、不写钱包。

CREATE TABLE IF NOT EXISTS payment_bill_runs (
    id              TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    channel         TEXT NOT NULL,                   -- wechat_pay | alipay
    bill_date       DATE NOT NULL,                   -- 账单日（北京时间）
    status          TEXT NOT NULL,                   -- ok|no_bill|pending|failed
    payment_count   INTEGER NOT NULL DEFAULT 0,      -- 账单里的收款笔数
    payment_fen     INTEGER NOT NULL DEFAULT 0,
    refund_count    INTEGER NOT NULL DEFAULT 0,
    refund_fen      INTEGER NOT NULL DEFAULT 0,
    fee_fen         INTEGER NOT NULL DEFAULT 0,      -- 渠道手续费（退款返还的已抵扣）
    diff_count      INTEGER NOT NULL DEFAULT 0,      -- 本次核对出的差异数
    error           TEXT,
    attempts        INTEGER NOT NULL DEFAULT 0,
    checked_at      TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at      TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT payment_bill_runs_unique UNIQUE (channel, bill_date),
    CONSTRAINT payment_bill_runs_channel_check CHECK (channel IN ('wechat_pay', 'alipay')),
    CONSTRAINT payment_bill_runs_status_check
        CHECK (status IN ('ok', 'no_bill', 'pending', 'failed'))
);
CREATE INDEX IF NOT EXISTS payment_bill_runs_recent_idx
    ON payment_bill_runs(channel, bill_date DESC);

CREATE TABLE IF NOT EXISTS payment_bill_diffs (
    id              TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    channel         TEXT NOT NULL,
    bill_date       DATE NOT NULL,
    kind            TEXT NOT NULL,                   -- 差异类型，见 services/payments/bills.py
    ref             TEXT NOT NULL,                   -- 订单号或退款单号
    out_trade_no    TEXT,
    bill_amount_fen INTEGER,
    our_amount_fen  INTEGER,
    our_status      TEXT,
    detail          TEXT,
    resolved_at     TIMESTAMP(3),
    resolved_by     TEXT,                            -- 标记已处理的管理员
    resolution_note TEXT,
    created_at      TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT payment_bill_diffs_unique UNIQUE (channel, bill_date, kind, ref),
    CONSTRAINT payment_bill_diffs_channel_check CHECK (channel IN ('wechat_pay', 'alipay'))
);
CREATE INDEX IF NOT EXISTS payment_bill_diffs_open_idx
    ON payment_bill_diffs(channel, bill_date DESC) WHERE resolved_at IS NULL;
