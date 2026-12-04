from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

# 微信支付回调路由（app/api/public/wechat_pay.py 挂在 /pay/wechat 下）。定义在这里
# 是为了让启动自检能校验 WECHATPAY_NOTIFY_URL，又不让配置模块反向依赖路由。
WECHATPAY_NOTIFY_ROUTE_PATH = "/pay/wechat/notifications"
# 支付宝回调路由（app/api/public/alipay.py 挂在 /pay/alipay 下）。同理由。
ALIPAY_NOTIFY_ROUTE_PATH = "/pay/alipay/notifications"


class Settings(BaseSettings):
    # Administrative evaluation only; these limits never alter chat routing.
    ops_new_checks_notify_enabled: bool = False  # observe until natural evidence qualifies
    quality_daily_turns: int = Field(default=50, ge=1, le=500)
    quality_review_limit: int = Field(default=10, ge=1, le=50)
    quality_daily_cny: float = Field(default=1, gt=0, le=100)
    quality_prompt_run_cny: float = Field(default=.5, gt=0, le=100)
    quality_prompt_daily_cny: float = Field(default=5, gt=0, le=100)
    quality_full_run_cny: float = Field(default=5, gt=0, le=100)  # full run settles ~2.92; 4 parallel ceilings add up to ~1.3
    quality_monthly_cny: float = Field(default=120, gt=0, le=1000)  # ~31 full nightly runs (~93) + daily/prompt
    quality_prompt_debounce_seconds: int = Field(default=600, ge=60, le=3600)
    quality_noise_rate: float = Field(default=1/92, ge=0, le=1)
    quality_noise_min_cases: int = Field(default=2, ge=0, le=50)
    quality_critical_repeats: int = Field(default=3, ge=1, le=5)
    # Majority-vote regressions tolerated per critical case set; see quality/gates.py.
    quality_critical_noise_rate: float = Field(default=0.08, ge=0, le=0.5)
    # Samples whose exact input can no longer be replayed are reported apart
    # from the gate; above this share of all samples the run is incomplete.
    quality_max_unknown_rate: float = Field(default=0.05, ge=0, le=0.5)
    quality_judge_model: str = "qwen3.5-plus"
    quality_enabled: bool = True  # qualified admin-only worker; QUALITY_ENABLED=false stops dispatch
    quality_oidc_repository: str = "nasuf/Companion_server"
    quality_oidc_repository_id: str = "1180603795"
    # CHAT01.10.2 复读门禁 (手动工作流): 一次 = 两组各 8 次回放 × 259 例 × 5 次采样 + 评判,
    # 实测估算约 45 元; 月度单独计, 不占上面夜间/抽检共用的月度额度。
    quality_repetition_gate_run_cny: float = Field(default=60, gt=0, le=200)
    quality_repetition_gate_monthly_cny: float = Field(default=240, gt=0, le=2000)
    # 百炼 text-embedding-v4 (元/百万 token); 模型价格表没有向量模型的价, 门禁按这里计
    quality_embedding_cny_per_million: float = Field(default=0.5, gt=0, le=10)

    # Android JPush: JSON keyed by package name, values app_key/master_secret.
    # None enables sending when matching credentials exist; False is a kill switch.
    jpush_enabled: bool | None = None
    jpush_apps: str = "{}"
    jiguang_push_app_key: str = ""
    jiguang_push_master_secret: SecretStr = SecretStr("")
    jiguang_push_package_name: str = "com.bansheng.prod"

    # Runtime environment
    app_env: str = "development"
    # integrated preserves the existing deployment until role handover is accepted.
    app_runtime_role: Literal["integrated", "api", "scheduler", "background"] = "integrated"
    # Total LLM-capable processes in a split topology; independent of API workers.
    llm_process_count: int | None = None

    # SQL entrypoint adapters are staged until consumers/delivery/handover qualify.
    chat_ingress_backend: Literal["redis", "sql"] = "redis"

    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/companion"
    direct_database_url: str = ""
    migration_database_url: str = ""
    db_connection_limit: int = 3
    db_connection_limit_max: int = 5
    db_max_concurrent_queries: int = 3
    db_query_max_retries: int = 4

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Availability alerts: config-only thresholds; observations flush off the hot path.
    provider_failing_window_seconds: int = Field(600, ge=30, le=3600)
    provider_failing_count: int = Field(5, ge=1, le=10000)
    provider_failing_ratio: float = Field(0.5, gt=0, le=1)
    provider_failing_route_limit: int = Field(64, ge=1, le=128)
    provider_failing_buffer_limit: int = Field(4096, ge=1, le=20000)
    provider_failing_stale_seconds: int = Field(120, ge=60, le=600)
    provider_failing_receipt_limit: int = Field(128, ge=16, le=1024)
    provider_failing_receipt_seconds: int = Field(86400, ge=7200, le=86400)
    # An alerting route with no calls this long (a backup the primary no longer
    # needs, a retired model) stops alerting and is shown as unconfirmed.
    provider_failing_dormant_seconds: int = Field(3600, ge=600, le=86400)

    # Administrator-only monitoring; thresholds never alter chat execution.
    ops_recovery_seconds: int = Field(600, ge=60, le=3600)
    ops_recovery_samples: int = Field(5, ge=2, le=60)
    ops_unknown_samples: int = Field(3, ge=2, le=10)
    ops_backlog_seconds: int = Field(300, ge=60, le=7200)
    ops_backlog_page_size: int = Field(100, ge=10, le=200)
    ops_worker_heartbeat_seconds: int = Field(90, ge=60, le=300)
    ops_worker_startup_grace_seconds: int = Field(180, ge=90, le=1800)
    ops_worker_exit_window_seconds: int = Field(900, ge=300, le=3600)
    ops_worker_samples: int = Field(2, ge=2, le=10)
    ops_reply_window_seconds: int = Field(1800, ge=300, le=7200)
    ops_reply_slow_seconds: int = Field(20, ge=1, le=300)
    ops_reply_slow_count: int = Field(3, ge=1, le=100)
    ops_reply_p90_seconds: int = Field(15, ge=1, le=300)
    ops_reply_p90_min_samples: int = Field(20, ge=5, le=200)
    ops_reply_recovery_samples: int = Field(3, ge=2, le=20)

    # Ollama
    ollama_base_url: str = "http://localhost:11434"

    # DashScope / Alibaba Cloud Bailian (OpenAI-compatible)
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    # Qwen-Character uses a workspace-specific Model Studio endpoint. Leave
    # blank to reuse DASHSCOPE_BASE_URL for accounts where that endpoint works.
    dashscope_character_base_url: str = ""
    dashscope_enable_thinking: bool = False
    # Semantic subject/location verification needs the calibrated reasoning
    # model, independently of the conversational small-model choice.
    persona_grounding_model: str = "qwen3.5-plus"
    # Independent of the primary route and the local embedding service.
    fallback_chat_provider: str = "dashscope"
    fallback_chat_model: str = "qwen3.5-plus"
    # Utility requests normally use DashScope; their backup must be independent.
    fallback_utility_provider: str = "deepseek"
    fallback_utility_model: str = "deepseek-v4-flash"
    # Short voice messages in chat use the native DashScope multimodal HTTP
    # endpoint.  Keep this separate from the OpenAI-compatible LLM base URL.
    dashscope_asr_endpoint: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/aigc/"
        "multimodal-generation/generation"
    )
    dashscope_asr_model: str = "fun-asr-flash-2026-06-15"
    dashscope_asr_timeout_s: float = 30.0
    # Voice calls, voice messages and voice cloning all run on one DashScope
    # realtime model (DASHSCOPE_API_KEY), so an agent has one voice id for
    # both: voice messages are the call model reading the reply aloud.
    # With DASHSCOPE_WORKSPACE_ID set, requests use the workspace endpoint
    # (recommended by DashScope); otherwise the shared endpoint.
    dashscope_workspace_id: str = ""
    dashscope_realtime_model: str = "qwen3.8-omni-flash-realtime"
    dashscope_realtime_transcription_model: str = "qwen3-asr-flash-realtime"
    # server_vad threshold (-1..1). Speech from -30 to -50 dBFS was detected
    # at every value from 0.5 to 0.99, and the agent's own voice leaking back
    # was detected at all of them too (2026-11-06): echo is filtered by
    # transcript instead (bridge.py), not by this threshold.
    dashscope_realtime_vad_threshold: float = 0.5
    dashscope_realtime_silence_ms: int = 600
    # Sampling temperature; DashScope's default for this model is 0.6.
    dashscope_realtime_temperature: float = 0.7
    # How long a reply may wait for this turn's memory retrieval after the
    # user's transcript arrives. Retrieval starts when the user stops
    # speaking, about 0.2 s before the transcript; past this, the reply goes
    # out with the memories already in hand.
    dashscope_realtime_memory_wait_s: float = 0.6
    dashscope_realtime_retrieval_timeout_s: float = 1.5
    dashscope_realtime_max_seconds: int = 28 * 60
    # Voice messages: one realtime session reads one reply aloud.
    tts_timeout_s: float = 30.0
    tts_max_concurrency: int = 16
    tts_max_bytes: int = 8 * 1024 * 1024
    tts_voice_enrollment_max_bytes: int = 15 * 1024 * 1024
    # Safe rollout default. The admin SystemConfig value overrides this at
    # runtime and is constrained to 0..100.
    tts_output_probability: int = 0
    chat_voice_min_seconds: float = 0.5
    chat_voice_max_seconds: int = 60
    chat_voice_max_requests_per_minute: int = 20
    chat_voice_silence_threshold_dbfs: float = -45.0
    chat_voice_min_active_milliseconds: int = 240
    chat_voice_analysis_timeout_s: float = 5.0
    # Base64 adds roughly 33%; 2 MiB of source audio stays well below the
    # provider's 10 MB encoded-payload limit.
    chat_voice_max_bytes: int = 2 * 1024 * 1024

    # DeepSeek direct API (OpenAI-compatible)
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"

    # Volcengine Ark / Doubao vision (OpenAI-compatible chat completions)
    ark_api_key: str = ""
    ark_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    doubao_vision_model: str = "doubao-seed-2-0-mini-260428"
    # Web search for main replies via Ark Responses API web_search tool.
    # Env default only; admins toggle it at runtime (SystemConfig.webSearchEnabled).
    # Requires the 联网内容插件 activated on the Ark account (per-call billing).
    web_search_enabled: bool = False
    # Plugin billing is per call, not per token, so it cannot ride the
    # model-registry pricing path. Ark 联网资源: 20k free calls per calendar
    # month, then ¥4 per 1000. Verify against the console before trusting the
    # dashboard number — these are list prices, not a contract.
    web_search_price_cny_per_k: float = 4.0
    web_search_free_calls_monthly: int = 20000
    # Fun-ASR bills by audio duration, so it cannot ride the token price table
    # either. Default is the 百炼 list price for fun-asr-flash-2026-06-15 in
    # 华北2. 0 disables the estimate (the dashboard then shows "未配置单价"
    # instead of a misleading ¥0.00). The 36,000s onboarding quota is one-off,
    # not monthly, so it is deliberately not modelled here.
    asr_price_cny_per_second: float = 0.00022

    # MiniMax Open Platform (OpenAI-compatible)
    minimax_api_key: str = ""
    minimax_base_url: str = "https://api.minimaxi.com/v1"

    # Simple model switch
    online_model: bool = False
    # Legacy shared remote provider. New deployments can split the main reply
    # and utility models; blank role fields fall back to this value.
    remote_provider: str = "dashscope"
    remote_chat_provider: str = ""
    remote_small_provider: str = ""
    local_chat_model: str = "qwen2.5:14b"
    local_small_model: str = "qwen2.5:7b"
    remote_chat_model: str = "qwen3.5-plus"
    remote_small_model: str = "qwen3.5-flash"

    # Embedding (always via Ollama, set EMBEDDING_MODEL in .env).
    # 换模型必须同时重算存量向量并重标相似度阈值 —— 两个模型的向量不在同一
    # 空间, 混用等于拿噪声排序. 步骤见 scripts/reembed_memories.py.
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dimensions: int = 1024

    # Advanced / legacy overrides
    chat_model: str = ""
    utility_model: str = ""
    enable_memory_prefilter: bool = True  # Spec §2.1.2: small model "记/不记" before big model extraction
    # When a message hits a high-precision emotion keyword, skip the utility LLM
    # emotion call (~300-400 tok + 200-600ms saved). Ambiguous messages (no
    # keyword) still use the LLM. Emotion is a soft signal (emoji/tone), so the
    # coarser keyword estimate is an acceptable trade for the latency/cost win.
    emotion_keyword_fast_path: bool = True
    ollama_model: str = ""
    llm_provider: str = ""
    chat_provider: str = ""
    utility_provider: str = ""
    embedding_provider: str = ""

    # Anthropic (when llm_provider == "claude")
    anthropic_api_key: str = ""

    # Schedule
    schedule_timezone: str = "Asia/Shanghai"

    # 回复延迟开关 (spec §6 异步回复机制).
    # False (默认): compute_delay_profile 直接返 0, ws 走同步快路径 (跳过 delayed
    #   queue + scheduler 调度), 用户看不到 "已排队" 提示, 测试时反馈即时.
    # True (生产): 走 spec §6 完整流程 — 按用户情绪标签/作息计算 delay_seconds,
    #   入 delayed queue, scheduler 每秒扫到期推送, 模拟真人间隔回复.
    reply_delay_enabled: bool = False
    # Explicit active admin IDs, comma-separated; empty means alerts unconfigured.
    redis_memory_alert_user_ids: str = ""
    # Upper bound for compute_delay_profile / delayed-queue seconds when delay is on.
    reply_delay_max_seconds: int = 300
    # Short-message aggregation (fragment + turn windows). False = every message immediate.
    user_message_aggregation_enabled: bool = True

    # Phase E1 (拟人度): 错别字生成器 — 以 typo_rate 概率给回复注入一个高频
    # 同音错字. 不再追加 "*正确字" 纠正气泡, 避免用户误解为脏话打码.
    # 2026-07-03 产品决策: 默认开启 (rate=0.05, 每 20 条约 1 条错字).
    # 用户负反馈时可 .env TYPO_ENABLED=false 一键关闭.
    typo_enabled: bool = True
    typo_rate: float = 0.05

    # 记忆整合: 每周把同主题 L3 记忆簇 (优先 daily_summary 琐事) 压缩成 1 条摘要,
    # 原始行归档可溯源。
    #
    # 2026-07-28 起默认开启。它是唯一会归档原始数据的维护任务, 所以开之前补齐了四
    # 件事: 归档改批量语句 (消除"摘要已建、原行还在"的半失败态)、hygiene 排除摘要
    # (防有损产物被吸进更高层)、run 级审计 + 按 changelog 反归档的撤销脚本、以及
    # workspace 灰度白名单。生产单 workspace 实跑并撤销验证过一轮。
    #
    # 实际影响面很小: 25 个 workspace 里只有 1 个能聚出簇 (共 5 条原行), 因为
    # 候选要求龄 ≥30 天且同题 ≥5 条。规模会随日常琐事积累慢慢长起来。
    memory_consolidation_enabled: bool = True

    # 灰度白名单: 逗号分隔的 workspace id。非空时整合**只**对这些 workspace 生效,
    # 其余照常跳过。因为整合是全部记忆维护任务里唯一会归档原始数据的一个, 直接
    # 全量开等于拿所有用户的记忆做第一次真实验证。留个白名单才谈得上"灰度"。
    # 空 = 对所有 workspace 生效 (需 memory_consolidation_enabled 同时为 true)。
    memory_consolidation_workspaces: str = ""

    # Achievement system runtime mode (H5 chat-only launch, 2026-07-20;
    # silent semantics adjusted 2026-07-22):
    # - "on" (default): full evaluation + all user-facing surfaces.
    # - "silent": evaluation, unlock persistence, the achievement page API,
    #   and wallet point sync all keep running; only the unlock *moments*
    #   are muted — chat WS popups, conversation-timeline achievement rows,
    #   and APNs/system push. Switching back to "on" restores chat-timeline
    #   history automatically (unlocked_at/conversation_id were persisted).
    # - "off": emergency kill switch — no evaluation, achievement page
    #   hidden, daily rollup skipped with its checkpoint frozen so a later
    #   re-enable replays missed days.
    # This env value is only the fallback default. The effective mode can be
    # overridden at runtime from the admin console (系统设置) via the
    # SystemConfig.achievement_mode column — see
    # app/services/achievements/mode.py for the resolution order.
    achievement_mode: str = "on"

    # Trace backend: "local" (self-hosted trace_runs collection, default) /
    # "langsmith" (legacy cloud path, needs langsmith_* below) / "off".
    # Local mode requires LANGSMITH_TRACING=false, otherwise langchain's env
    # auto-tracer would still upload runs to LangSmith and burn quota.
    trace_backend: str = "local"
    # Days to keep trace_runs rows; viewed traces persist in message_traces.
    # <= 0 disables the daily purge.
    trace_retention_days: int = 30

    # LangSmith tracing (legacy backend, kept for old traces / opt-in)
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""

    # Axiom 结构化日志 (https://app.axiom.co). 字段在此声明仅为通过 Settings 校验
    # (避免 extra_forbidden); 实际运行 app/observability/axiom_setup.py 走 os.getenv.
    axiom_token: str = ""
    axiom_dataset: str = ""
    axiom_org_id: str = ""
    axiom_log_level: str = "INFO"

    # JWT authentication
    jwt_secret: str = ""
    jwt_expiry_hours: int = 168  # 7 days
    # WebSocket-only platform origins; HTTP CORS remains independently scoped.
    ws_allowed_origins: str = "https://servicewechat.com"
    # Optional separate key for last-will content/contact encryption. If unset,
    # production falls back to the strong JWT secret enforced below.
    last_will_encryption_key: str = ""

    # WeChat Open Platform mobile app login. AppSecret must stay server-side.
    wechat_login_enabled: bool = False
    wechat_mobile_app_id: str = ""
    wechat_mobile_app_secret: str = ""
    wechat_oauth_timeout_s: float = 6.0
    # WeChat Mini Program login (jscode2session). Uses the Mini Program's own
    # AppID/AppSecret. UnionID is only returned when the Mini Program is bound to
    # the same WeChat Open Platform account as the mobile app, which is required
    # for cross-platform account/conversation continuity.
    wechat_mini_app_id: str = ""
    wechat_mini_app_secret: str = ""
    # WeChat Official Account (服务号) credentials for the H5 web-page OAuth
    # login (公众号网页授权). Same sns/oauth2 flow as the mobile app but with the
    # OA's appid/secret; unionid continuity likewise requires the OA to be bound
    # to the same WeChat Open Platform account.
    wechat_h5_app_id: str = ""
    wechat_h5_app_secret: str = ""
    # 微信 H5 JS-SDK 页面签名只允许这些 origin。逗号分隔，必须写协议，
    # 例如 https://banshengcomp.com。与「网页授权域名」/CORS 是独立配置。
    wechat_jssdk_allowed_origins: str = ""

    # Tencent Cloud SMS (verification-code login/binding). Secrets belong to a
    # CAM sub-account scoped to SMS only. sms_mock_enabled short-circuits the
    # Tencent call and logs the code instead — for local/dev environments; it is
    # ignored (treated as False) when app_env is production.
    sms_enabled: bool = False
    sms_mock_enabled: bool = False
    tencent_sms_secret_id: str = ""
    tencent_sms_secret_key: str = ""
    tencent_sms_sdk_app_id: str = ""
    tencent_sms_sign_name: str = ""
    tencent_sms_template_id: str = ""
    # Last-will contact notification template. Expected params (audit with Tencent):
    # {1} contact name, {2} inactivity days, {3} will content preview (<=20 chars).
    tencent_sms_last_will_template_id: str = ""
    tencent_sms_region: str = "ap-guangzhou"
    # Real-name gate (拟人化互动服务管理暂行办法: identify and exclude minors).
    # off = no gate; phone = SMS-verified phone required before chatting;
    # id_card = phone + name/ID two-factor check, adults only. Admins are exempt.
    realname_mode: str = "off"
    # Local/dev only: accept any well-formed ID without calling Tencent. Ignored
    # (treated as False) in production, like sms_mock_enabled.
    realname_mock_enabled: bool = False
    # HMAC key for the stored ID-number digest (one ID binds one account). The
    # raw number is never stored. Must stay stable: rotating it breaks dedupe.
    realname_hash_key: str = ""
    # CAM sub-account scoped to faceid:IdCardVerification only.
    tencent_realname_secret_id: str = ""
    tencent_realname_secret_key: str = ""
    tencent_realname_region: str = "ap-guangzhou"
    realname_daily_attempts: int = 5
    # Master switch for last-will contact SMS (dispatch + admin test). Off until the
    # dedicated Tencent template is approved.
    last_will_sms_enabled: bool = False

    # Optional: a fully-provisioned "template" agent id. When set, a brand-new
    # user (e.g. first WeChat Mini Program login) is given an instant clone of
    # this agent (persona + L1 memory + embeddings copied, no LLM), so they can
    # chat immediately. Each clone is fully isolated per user. Empty = disabled
    # (new users stay agent-less until they build one via the normal flow).
    default_template_agent_id: str = ""

    # iOS remote notifications via APNs. Disabled unless APNS_ENABLED=true and
    # token-auth credentials are configured.
    apns_enabled: bool = False
    apns_team_id: str = ""
    apns_key_id: str = ""
    apns_auth_key: str = ""
    apns_auth_key_path: str = ""
    apns_topic: str = ""
    apns_use_sandbox: bool = True
    notification_max_attempts: int = 3
    notification_dispatch_batch_size: int = 50

    # Apple IAP / App Store Server API（Direct Apple 自建：收据校验 + Server
    # Notifications V2）。镜像 APNs 的 .p8 双通道惯例（内容优先，其次路径）。
    apple_iap_enabled: bool = False
    apple_iap_bundle_id: str = ""              # 商品所属 app 记录的 bundle（prod=com.bansheng.prod）
    apple_iap_issuer_id: str = ""              # App Store Connect API issuer（UUID）
    apple_iap_key_id: str = ""                 # In-App Purchase .p8 Key ID
    apple_iap_private_key: str = ""            # .p8 内容（优先）
    apple_iap_private_key_path: str = ""       # 或 .p8 文件路径
    apple_iap_app_apple_id: int = 0            # 数字 App Apple ID（prod 校验/通知需要）
    # Apple Root CA-G3（链校验根，公开证书，随仓库分发）。
    apple_iap_root_ca_path: str = "app/services/payments/certs/AppleRootCA-G3.cer"
    apple_iap_environment: str = "auto"        # auto | production | sandbox

    # 服务号 H5 微信支付（JSAPI，APIv3）。与 Apple IAP 完全独立：各自的商品目录、
    # 各自的交易表，只在 vip_until / 钞票余额上汇合。appid 复用 WECHAT_H5_APP_ID
    # （服务号），因为 JSAPI 的 openid 是服务号 appid 下的。
    # 私钥/公钥按 APNs 的惯例走服务器文件路径，密钥文件不进仓库也不进 .env。
    wechatpay_enabled: bool = False
    wechatpay_mch_id: str = ""                   # 商户号
    wechatpay_cert_serial_no: str = ""           # 商户 API 证书序列号（请求签名用）
    wechatpay_private_key_path: str = ""         # apiclient_key.pem 路径
    wechatpay_public_key_id: str = ""            # 微信支付公钥 ID（PUB_KEY_ID_…）
    wechatpay_public_key_path: str = ""          # pub_key.pem 路径（应答/回调验签）
    wechatpay_api_v3_key: str = ""               # APIv3 密钥（32 字节，回调解密）
    wechatpay_notify_url: str = ""               # 支付/退款回调地址（必须 https）
    wechatpay_timeout_s: float = 8.0

    # 支付宝 APP 支付（alipay.trade.app.pay）。安卓端在 App 内直接拉起支付宝，
    # 与微信（服务号 H5）、Apple IAP 三者互不影响：各自商品目录、各自交易表，
    # 只在 vip_until / 钞票余额上汇合。
    # 私钥与支付宝公钥按微信支付的惯例走服务器文件路径，不进仓库也不进 .env。
    alipay_enabled: bool = False
    # 换 appid 前要先等在途订单到账或关单：通知和查单都只认当前 appid。
    alipay_app_id: str = ""                      # 开放平台移动应用 appid
    alipay_private_key_path: str = ""            # 应用私钥 PEM 路径（请求签名用）
    alipay_public_key_path: str = ""             # 支付宝公钥 PEM 路径（回调/应答验签）
    alipay_notify_url: str = ""                  # 异步通知地址（必须 https）
    alipay_gateway: str = "https://openapi.alipay.com/gateway.do"
    alipay_sandbox_gateway: str = "https://openapi-sandbox.dl.alipaydev.com/gateway.do"
    alipay_use_sandbox: bool = False             # True 时走沙箱网关（签约前联调用）
    alipay_seller_id: str = ""                   # 收款账号 pid（2088 开头），回调校验收款方
    alipay_timeout_s: float = 8.0

    # Jamendo music integration. The client id is configured on the server;
    # Flutter receives normalized metadata plus Jamendo file endpoint URLs.
    jamendo_client_id: str = ""
    jamendo_base_url: str = "https://api.jamendo.com/v3.0"
    jamendo_default_libraries: str = "focus,ambient,sleep"

    # Link-card proactive recommendations. The search endpoint is optional: if
    # configured it should return JSON with `results: [{url: "..."}]` for a
    # query/platform payload. Candidate URLs are a deterministic fallback pool.
    proactive_link_recommendation_enabled: bool = True
    proactive_link_recommendation_probability: float = 0.03
    # Proactive trending defaults (env only). Admins override via SystemConfig
    # (runtime-config API); hot path reads runtime_config, not these directly.
    proactive_trending_enabled: bool = False
    proactive_trending_probability: float = 0.30
    proactive_trending_cache_ttl_s: int = 3600
    proactive_trending_link_probability: float = 0.30
    # 注: V3 三档 dispatch 之前用 proactive_trending_v3_dispatch_enabled 灰度,
    # 2026-09-14 完整版上线后 (卡片同源硬耦合 fix 后) 转为默认路径, 不再需要 flag.
    # 关闭整个 trending 用 proactive_trending_enabled=False (DB SystemConfig) 即可.
    #
    # 2026-09-14 (task#6) 内容源升级: tavily 通用搜索返老 SEO 内容 ("50个热门讨论
    # 话题" 2021 文章) 是硬伤. 加两层修:
    #   1) freshness filter: 太老的候选丢掉 (默认 7 天, 靠 URL 里的年份启发)
    #   2) 可选结构化热榜 API: 若设了 proactive_hot_api_url, 用它拿结构化 hot items
    #      (title/url/platform/published_at), tavily 作 fallback. API 契约见
    #      trending_context._hot_api_snippets docstring.
    proactive_hot_api_url: str = ""
    proactive_hot_api_key: str = ""  # 可选 bearer token, 有些自建 API 要
    # 《主动交流提示词》4-1/4-2: 素材限 48 小时内的热点; 超过这个天数的候选被过滤 (0=关闭)
    proactive_hot_max_age_days: int = 2
    proactive_link_candidate_urls: str = ""
    chat_link_search_provider: str = "custom"
    chat_link_search_endpoint: str = ""
    chat_link_search_api_key: str = ""
    chat_link_search_timeout_s: float = 8.0
    # Activity discovery is separate from chat's web search provider.
    offline_search_provider: Literal["cleversee", "tavily"] = "cleversee"
    offline_tavily_fallback: bool = False
    ali_cloud_access_key_id: str = ""
    ali_cloud_access_key_secret: str = ""
    ali_cleversee_api_key: str = ""
    cleversee_poi_coordinate_system: Literal["gcj02", "wgs84"] = "gcj02"
    offline_discovery_radius_m: float = 15000
    offline_event_horizon_days: int = 30
    # "runtime": activity copy uses the system chat and small models chosen in
    # the admin model management page (offline jobs bind no agent, so per-agent
    # overrides do not apply). A provider name pins offline_chat_model /
    # offline_small_model instead.
    offline_model_provider: str = "runtime"
    offline_chat_model: str = "qwen3.5-plus"
    offline_small_model: str = "qwen3.5-flash"
    tavily_api_key: str = ""
    tavily_search_endpoint: str = "https://api.tavily.com/search"
    brave_search_api_key: str = ""
    brave_search_endpoint: str = "https://api.search.brave.com/res/v1/web/search"

    # 线下活动地理编码：地址 -> 经纬度，供「我已经抵达这里」≤200m 到达校验。
    # 未配置 key 时 geocode.py 优雅降级（返回 None），推荐照常生成但到达校验按
    # offline_arrival_require_geocode 决定拦截或放行（见 geocode.py / arrive）。
    amap_geocode_key: str = ""
    amap_geocode_endpoint: str = "https://restapi.amap.com/v3/geocode/geo"
    offline_geocode_timeout_s: float = 8.0
    # 到达半径（米），spec = 200
    offline_arrival_radius_m: float = 200.0
    # 无经纬度时是否拒绝到达确认：True=拦截并提示，False=放行（体验优先，跳过距离校验）
    offline_arrival_require_geocode: bool = False
    # Friend-like companionship during an active offline activity.
    # Send timing is the probability table in activity_companion.py.
    offline_activity_companion_enabled: bool = True
    offline_activity_photo_exact_threshold: float = 0.78
    offline_activity_photo_near_threshold: float = 0.55

    # Real-world gift commerce/logistics. Keep the default mock provider for
    # local/dev. In production, point custom_http at a buyer-side purchasing
    # service that can legally search, order, pay, and track gifts.
    gift_commerce_provider: str = "mock"
    gift_commerce_base_url: str = ""
    gift_commerce_api_key: str = ""
    gift_commerce_timeout_s: float = 12.0
    gift_logistics_provider: str = "mock"
    gift_logistics_base_url: str = ""
    gift_logistics_api_key: str = ""
    gift_logistics_timeout_s: float = 10.0

    # 1688 开放平台采购接入（gift_commerce_provider / gift_logistics_provider = "ali1688"）。
    # app_key/app_secret 在 open.1688.com 创建应用获得；access_token 走 OAuth 授权采购账号后获得，
    # 会过期，需用 refresh_token 定期续期（建议另起 cron 刷新后写回此处）。
    ali1688_app_key: str = ""
    ali1688_app_secret: str = ""
    ali1688_access_token: str = ""
    ali1688_refresh_token: str = ""  # OAuth 授权得到，cron 用它定期换新 access_token
    ali1688_search_recall: int = 40  # 关键词召回条数（再做硬过滤+粗排）
    ali1688_require_one_piece: bool = True  # 是否强制只要支持一件代发/起订量<=1 的商品

    # CORS. Comma-separated list, e.g. "https://app.example.com,https://admin.example.com".
    # Development defaults to "*" for local convenience; production must configure
    # an explicit allowlist.
    cors_allowed_origins: str = ""

    # LLM resilience layer (app/services/llm/resilience.py)
    # 紧急 kill switch: 设为 False 时, 所有 LLM 调用只保留 per-profile timeout,
    # 跳过 circuit breaker + retry + Ollama fallback (回到原始行为)
    llm_resilience_enabled: bool = True
    # uvicorn worker 进程数。同时也是若干"进程内上限"的分母 —— 见
    # resilience._per_worker_share: 配置项的语义要始终是整个服务的量, 不能因为
    # 多起了一个进程就翻倍。
    #
    # 2 的取舍: 主要买的是"一个 worker 崩了另一个还在", 而不是吞吐 (实测目标规模
    # 下峰值并发约 2.7 轮对话, 单进程绰绰有余)。往上加受两处约束 —— 每 worker 占
    # 约 1.2G 内存而机器只剩 4G, 且每 worker 占 12 个 DB 连接而 postgres 上限 50
    # (4 worker 即超限)。
    web_concurrency: int = 2
    # 每个 provider 的在途请求上限 (0 = 关闭限流)。
    #
    # 熔断器是事后止损, 这个是事前不让洪峰发生: provider 抖一下 → 在途调用集体
    # 重试 → 请求量翻几倍 → 真的撞上 rate limit → 熔断器打开 → 全员降级。
    #
    # 64 的来历: dashscope 默认 QPS≈60, 单次调用平均约 5s, 64 并发 ≈ 13 QPS, 离
    # 限额有充足余量; 而按目标规模 (日 2100 条消息 × 每条 7.2 次 LLM) 估算的峰值
    # 并发在 30-50, 所以正常流量不会排队, 只在异常放大时才夹住。
    llm_max_concurrency: int = 64
    # 上面这些槽位里, 后台任务 (夜间 cron / post_process / 主动消息) 最多占几个。
    # 剩下的 64-16=48 个是前台聊天的保底 —— 没有这条, 一次夜间任务就能把槽位占满,
    # 白天聊天的人排在后面, 那是拿真实用户的延迟去换后台吞吐。
    llm_background_max_concurrency: int = 16
    # Circuit breaker: 滑动窗口内连续失败次数达到 threshold 则 open
    # threshold=10 容许一次 chat (data_fetch_phase 7 并发 utility 调用) 的 burst
    # 失败而不立刻开 CB — provider 真挂时 10 次失败仍能短时间内累计.
    llm_cb_failure_threshold: int = 10
    llm_cb_window_sec: float = 10.0
    # open 状态持续 cooldown_sec 后进入 half_open, 放 1 个 probe
    llm_cb_cooldown_sec: float = 30.0
    # Per-profile timeout (秒). 小模型快分类 / 大模型抽取 / 大模型流式
    # utility=12s: dev 跨地域到 dashscope 网络抖动时 8s 容易超, 给点 buffer.
    llm_utility_timeout_s: float = 12.0
    llm_chat_extract_timeout_s: float = 45.0
    llm_chat_stream_timeout_s: float = 90.0
    # 流式首 chunk 超时 (连不上 / 模型未加载时触发 fallback, 防用户长时间无响应)
    llm_chat_stream_first_chunk_timeout_s: float = 30.0

    # Redis client resilience (app/redis_client.py)
    # socket_timeout 防止 Redis 卡顿永久阻塞 asyncio event loop; 超时触发后抛
    # redis.TimeoutError, 继承自 RedisError, 下游 try/except 可捕获走降级.
    # 5s 是所有 Lua 脚本/单 op 的合理上限; 连接阶段给 2s 足够 (内网 < 100ms).
    redis_socket_timeout_s: float = 5.0
    redis_connect_timeout_s: float = 2.0
    redis_max_connections: int = 50

    # Proactive: a state claimed into `processing` that never reaches a terminal
    # transition (instance OOM/killed mid-send) would stall that workspace's
    # proactive messaging forever. The scan reclaims `processing` states whose
    # last claim is older than this many seconds back to a re-eligible status.
    proactive_processing_timeout_s: int = 300

    # fire_background concurrency ceiling. Each user turn fans out several
    # background tasks (memory extraction, PAD, trait, achievements, ...); under
    # a storm this bounds concurrent execution (tasks queue, never drop) so the
    # event loop / memory can't be overwhelmed. Set high enough that normal
    # traffic never queues; crossing the high-water mark logs a warning.
    background_task_max_concurrency: int = 256

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    def is_production(self) -> bool:
        return self.app_env.strip().lower() in {"prod", "production"}

    def cors_origins(self) -> list[str]:
        raw = self.cors_allowed_origins.strip()
        if not raw:
            return [] if self.is_production() else ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    def wechat_jssdk_origins(self) -> list[str]:
        raw = self.wechat_jssdk_allowed_origins.strip()
        if not raw:
            return []
        return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]

    def validate_security_config(self) -> None:
        """Fail fast on unsafe production security settings.

        Development stays permissive so local tests and prototypes do not need a
        full deployment secret set. Production must be explicit.
        """
        if not self.is_production():
            return

        weak_jwt_values = {"", "change_me", "changeme", "secret", "dev", "development"}
        jwt_secret = self.jwt_secret.strip()
        if jwt_secret.lower() in weak_jwt_values or len(jwt_secret) < 32:
            raise RuntimeError(
                "Unsafe production config: JWT_SECRET must be set to a strong value "
                "with at least 32 characters."
            )

        origins = self.cors_origins()
        if not origins or "*" in origins:
            raise RuntimeError(
                "Unsafe production config: CORS_ALLOWED_ORIGINS must be an explicit "
                "comma-separated allowlist."
            )

        if self.wechat_login_enabled and (
            not self.wechat_mobile_app_id.strip()
            or not self.wechat_mobile_app_secret.strip()
        ):
            raise RuntimeError(
                "Unsafe production config: WECHAT_LOGIN_ENABLED=true requires "
                "WECHAT_MOBILE_APP_ID and WECHAT_MOBILE_APP_SECRET."
            )

        if self.wechat_jssdk_origins() and (
            not self.wechat_h5_app_id.strip()
            or not self.wechat_h5_app_secret.strip()
        ):
            raise RuntimeError(
                "Unsafe production config: WECHAT_JSSDK_ALLOWED_ORIGINS requires "
                "WECHAT_H5_APP_ID and WECHAT_H5_APP_SECRET."
            )

        mode = self.realname_mode.strip().lower()
        if mode not in {"off", "phone", "id_card"}:
            raise RuntimeError("Unsafe production config: REALNAME_MODE must be off, phone or id_card.")
        if mode in {"phone", "id_card"} and not self.sms_enabled:
            raise RuntimeError("Unsafe production config: REALNAME_MODE requires SMS_ENABLED=true.")
        if mode == "id_card":
            missing = [name for name, value in (
                ("REALNAME_HASH_KEY", self.realname_hash_key.strip()),
                ("TENCENT_REALNAME_SECRET_ID", self.tencent_realname_secret_id.strip()),
                ("TENCENT_REALNAME_SECRET_KEY", self.tencent_realname_secret_key.strip()),
            ) if not value]
            if missing or len(self.realname_hash_key.strip()) < 32:
                raise RuntimeError(
                    "Unsafe production config: REALNAME_MODE=id_card requires "
                    + (", ".join(missing) if missing else "REALNAME_HASH_KEY of at least 32 characters")
                    + "."
                )

        if self.apple_iap_enabled:
            missing = [
                name
                for name, value in (
                    ("APPLE_IAP_BUNDLE_ID", self.apple_iap_bundle_id.strip()),
                    ("APPLE_IAP_ISSUER_ID", self.apple_iap_issuer_id.strip()),
                    ("APPLE_IAP_KEY_ID", self.apple_iap_key_id.strip()),
                    (
                        "APPLE_IAP_PRIVATE_KEY(_PATH)",
                        self.apple_iap_private_key.strip()
                        or self.apple_iap_private_key_path.strip(),
                    ),
                    # Production SignedDataVerifier raises ValueError without it,
                    # which would surface as a 500 on every verify/notification.
                    ("APPLE_IAP_APP_APPLE_ID", self.apple_iap_app_apple_id > 0),
                )
                if not value
            ]
            if missing:
                raise RuntimeError(
                    "Unsafe production config: APPLE_IAP_ENABLED=true requires "
                    + ", ".join(missing)
                    + "."
                )

        if self.wechatpay_enabled:
            missing = [
                name
                for name, value in (
                    ("WECHATPAY_MCH_ID", self.wechatpay_mch_id.strip()),
                    ("WECHATPAY_CERT_SERIAL_NO", self.wechatpay_cert_serial_no.strip()),
                    ("WECHATPAY_PRIVATE_KEY_PATH", self.wechatpay_private_key_path.strip()),
                    ("WECHATPAY_PUBLIC_KEY_PATH", self.wechatpay_public_key_path.strip()),
                    # 32 字节是 AES-256-GCM 的硬要求；长度不对时回调一律解不开，
                    # 等于每笔支付都丢，必须在启动时就拦住。
                    ("WECHATPAY_API_V3_KEY", len(self.wechatpay_api_v3_key.strip()) == 32),
                    # JSAPI 的 openid 属于服务号 appid，缺它无法下单。
                    ("WECHAT_H5_APP_ID", self.wechat_h5_app_id.strip()),
                )
                if not value
            ]
            notify_url = self.wechatpay_notify_url.strip()
            if not notify_url.startswith("https://"):
                missing.append("WECHATPAY_NOTIFY_URL(https)")
            # 必须指向回调路由（app/api/public/wechat_pay.py 的 NOTIFY_ROUTE_PATH），
            # 写错 path 时微信回调全部 404，只能靠查单兜底。
            elif not urlparse(notify_url).path.rstrip("/").endswith(
                WECHATPAY_NOTIFY_ROUTE_PATH
            ):
                missing.append(f"WECHATPAY_NOTIFY_URL(path *{WECHATPAY_NOTIFY_ROUTE_PATH})")
            if not self.wechatpay_public_key_id.strip().startswith("PUB_KEY_ID_"):
                missing.append("WECHATPAY_PUBLIC_KEY_ID(PUB_KEY_ID_…)")
            if missing:
                raise RuntimeError(
                    "Unsafe production config: WECHATPAY_ENABLED=true requires "
                    + ", ".join(missing)
                    + "."
                )

        if self.alipay_enabled:
            missing = [
                name
                for name, value in (
                    ("ALIPAY_APP_ID", self.alipay_app_id.strip()),
                    ("ALIPAY_PRIVATE_KEY_PATH", self.alipay_private_key_path.strip()),
                    ("ALIPAY_PUBLIC_KEY_PATH", self.alipay_public_key_path.strip()),
                    # 官方要求到账时校验 seller_id；留空会整段跳过收款方校验。
                    ("ALIPAY_SELLER_ID", self.alipay_seller_id.strip()),
                )
                if not value
            ]
            notify_url = self.alipay_notify_url.strip()
            if not notify_url.startswith("https://"):
                missing.append("ALIPAY_NOTIFY_URL(https)")
            # 写错 path 时支付宝回调全部 404，只能靠查单兜底。
            elif not urlparse(notify_url).path.rstrip("/").endswith(
                ALIPAY_NOTIFY_ROUTE_PATH
            ):
                missing.append(f"ALIPAY_NOTIFY_URL(path *{ALIPAY_NOTIFY_ROUTE_PATH})")
            # 沙箱网关收的是沙箱商户的钱：生产开着它等于真实用户付不了款。
            if self.alipay_use_sandbox:
                missing.append("ALIPAY_USE_SANDBOX=false")
            if missing:
                raise RuntimeError(
                    "Unsafe production config: ALIPAY_ENABLED=true requires "
                    + ", ".join(missing)
                    + "."
                )


settings = Settings()
