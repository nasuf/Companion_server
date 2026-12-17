-- 阻止疑似 AI 代聊用户使用聊天（省 token）。
-- 由后台「用户管理」手动封禁 / 解除；拦截发生在排队和调模型之前。
CREATE TABLE IF NOT EXISTS "user_chat_block" (
    "user_id" TEXT NOT NULL,
    "reason" TEXT NOT NULL DEFAULT 'ai_relay',
    "source" TEXT NOT NULL DEFAULT 'manual',
    "note" TEXT,
    "probability" DOUBLE PRECISION,
    "created_by" TEXT,
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "user_chat_block_pkey" PRIMARY KEY ("user_id"),
    CONSTRAINT "user_chat_block_user_fk" FOREIGN KEY ("user_id") REFERENCES "users"("id") ON DELETE CASCADE ON UPDATE CASCADE
);
