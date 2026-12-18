# Companion Server Deployment

This repo deploys to the Tencent Cloud CVM through GitHub Actions.

## What the workflow deploys

Pushes to `main` run `ci.yml`; `deploy.yml` starts only after that exact commit's CI
succeeded. It deploys:

- `companion-server` bound to `127.0.0.1:8000` (`APP_RUNTIME_ROLE=integrated`,
  `WEB_CONCURRENCY` workers, default 2)
- Self-hosted Postgres + pgvector, Redis and Ollama on the CVM data disk
- The embedding model named by `CALIBRATED_EMBEDDING_MODEL` in
  `app/services/memory/config.py` (currently `qwen3-embedding:0.6b`), pulled into
  Ollama if missing. Semantic repetition checks use DashScope
  `text-embedding-v4` separately (`app/services/chat/reply_repetition/semantic.py`).
- Prompt templates are seeded at server startup (`ensure_prompt_templates`), not by
  the deploy script. Keys already saved in the admin console keep their saved text.

Server path on the VPS: `/app/companion-server`.

## Deploy steps (`deploy.yml`, "Deploy server stack on VPS")

1. Sync the repo to `/app/companion-server` and build the candidate image.
2. Regenerate `.env` from GitHub secrets and variables (the whole file is replaced on
   every deploy; edits made on the host are lost).
3. Preflight checks; any failure stops the deploy before the server is touched:
   required keys (below), WeChat JSSDK, Tavily, APNs, Apple IAP, WeChat Pay
   (`scripts/deploy_wechatpay_preflight.sh`), Alipay
   (`scripts/deploy_alipay_preflight.sh`), JPush, chat-graph flags and Redis alert
   recipients.
4. Start Postgres, Redis and Ollama; pull the embedding model if needed.
5. If the running image equals the candidate and all workers are healthy, reuse it;
   otherwise stop the server. **This is a service outage until step 7 finishes**
   (single container, no zero-downtime deploy).
6. `prisma migrate deploy` with `MIGRATION_DATABASE_URL`. A failed migration stops the
   deploy and needs inspected recovery.
7. Start the server, wait for `/health`, then verify every worker
   (`scripts/verify_server_workers.py`).
8. Host maintenance (`scripts/deploy_host_maintenance.sh`): release archive and
   rotation (see `docs/release-rollback-artifacts.md`).
9. `cleanup-artifacts` deletes artifacts of the successful run.

## GitHub configuration

Use repository `Secrets` and `Variables`. `deploy.yml` is the source of truth; the
lists below are the ones that matter for a first setup.

### Required for every production deploy

The deploy exits if any of these is empty in the generated `.env`:

- Secrets: `VPS_HOST`, `VPS_SSH_KEY`, `POSTGRES_PASSWORD`, `JWT_SECRET`,
  `DASHSCOPE_API_KEY`, `ARK_API_KEY`, `JAMENDO_CLIENT_ID`
- Variables: `VPS_USERNAME`, `VPS_PORT`, `CORS_ALLOWED_ORIGINS`, `OLLAMA_BASE_URL`,
  `EMBEDDING_PROVIDER`
- With deploy defaults (set only to override): `DASHSCOPE_ASR_ENDPOINT`,
  `DASHSCOPE_ASR_MODEL`, `JAMENDO_BASE_URL`, `JAMENDO_DEFAULT_LIBRARIES`,
  `ARK_BASE_URL`, `DOUBAO_VISION_MODEL`

`DATABASE_URL`, `MIGRATION_DATABASE_URL` and `REDIS_URL` are built by the workflow.

### Models

- Variables: `ONLINE_MODEL`, `REMOTE_PROVIDER`, `REMOTE_CHAT_PROVIDER`,
  `REMOTE_SMALL_PROVIDER`, `REMOTE_CHAT_MODEL`, `REMOTE_SMALL_MODEL`,
  `LOCAL_CHAT_MODEL`, `LOCAL_SMALL_MODEL`, `DASHSCOPE_BASE_URL`,
  `DASHSCOPE_CHARACTER_BASE_URL`, `DASHSCOPE_ENABLE_THINKING`,
  `DASHSCOPE_WORKSPACE_ID`, `DEEPSEEK_BASE_URL`, `MINIMAX_BASE_URL`
- Secrets: `DEEPSEEK_API_KEY`, `MINIMAX_API_KEY`, `ANTHROPIC_API_KEY` (optional)

Voice (ASR, TTS and voice calls) uses `DASHSCOPE_API_KEY` plus the optional
`DASHSCOPE_WORKSPACE_ID`; there is no separate TTS key.

### Tracing and logs

- Variables: `TRACE_BACKEND` (default `local`), `TRACE_RETENTION_DAYS` (default 30),
  `LANGSMITH_TRACING` (keep `false` unless `TRACE_BACKEND=langsmith`), `AXIOM_DATASET`,
  `AXIOM_ORG_ID`, `AXIOM_LOG_LEVEL`
- Secrets (optional): `LANGSMITH_API_KEY`, `AXIOM_TOKEN`

### Feature modules

| Module | Switch | Other settings | Notes |
|---|---|---|---|
| Apple IAP | `APPLE_IAP_ENABLED` | `APPLE_IAP_*` vars, secrets `APPLE_IAP_ISSUER_ID`, `APPLE_IAP_KEY_ID` | `.p8` placed by hand at `/app/companion-secrets/iap/SubscriptionKey.p8` |
| WeChat Pay | `WECHATPAY_ENABLED` | `WECHATPAY_*` vars, secret `WECHATPAY_API_V3_KEY`, `WECHAT_H5_APP_ID` | PEM files placed by hand under `/app/companion-secrets/wechatpay/` |
| Alipay | `ALIPAY_ENABLED` | `ALIPAY_*` vars | key files placed by hand under `/app/companion-secrets/alipay/` |
| WeChat login / H5 | `WECHAT_LOGIN_ENABLED`, `WECHAT_JSSDK_ALLOWED_ORIGINS` | `WECHAT_{MOBILE,MINI,H5}_APP_ID` vars and `_APP_SECRET` secrets | JSSDK origins require the H5 app id and secret |
| SMS | `SMS_ENABLED` | `TENCENT_SMS_*` | required by any real-name mode |
| Real name | `REALNAME_MODE` (`off` / `phone` / `id_card`, default `off`) | secrets `TENCENT_REALNAME_SECRET_ID/KEY`, `REALNAME_HASH_KEY` | see `docs/realname.md`; never rotate `REALNAME_HASH_KEY` |
| Push | `APNS_ENABLED`, `JPUSH_ENABLED` | `APNS_*`, `JIGUANG_PUSH_*` | see "iOS remote notifications" below and `docs/android-jpush.md` |
| Offline activities | `OFFLINE_SEARCH_PROVIDER` (default `cleversee`) | secrets `ALI_CLOUD_ACCESS_KEY_ID/SECRET`, `ALI_CLEVERSEE_API_KEY`; `OFFLINE_MODEL_PROVIDER` (default `runtime`) | cleversee keys are required when it is the provider |
| Proactive trending | — | `PROACTIVE_HOT_API_URL`, secret `PROACTIVE_HOT_API_KEY`, `PROACTIVE_HOT_MAX_AGE_DAYS` | |

Purchase switches per channel, the voice-call switch (`voice_call_enabled`, default
off) and AI-relay chat blocks are database settings changed in the admin console, not
environment variables. See `docs/payments.md` and `docs/user-authenticity.md`.

## Recommended current values

### Database

The workflow writes these URLs itself. `DB_CONNECTION_LIMIT*`,
`DB_MAX_CONCURRENT_QUERIES` and `DB_QUERY_MAX_RETRIES` come from
`docker-compose.deploy.yml` (defaults shown), not from GitHub.

```env
POSTGRES_USER=companion
POSTGRES_DB=companion
POSTGRES_PASSWORD=<strong-url-safe-password>
DATABASE_URL=postgresql://companion:<password>@postgres:5432/companion?connection_limit=12&pool_timeout=30&connect_timeout=30
DIRECT_DATABASE_URL=postgresql://companion:<password>@postgres:5432/companion?connection_limit=1&pool_timeout=60&connect_timeout=30
MIGRATION_DATABASE_URL=postgresql://companion:<password>@postgres:5432/companion?connection_limit=1&pool_timeout=60&connect_timeout=30
DB_CONNECTION_LIMIT=12
DB_CONNECTION_LIMIT_MAX=15
DB_MAX_CONCURRENT_QUERIES=10
DB_QUERY_MAX_RETRIES=4
```

### Redis

```env
REDIS_URL=redis://redis:6379/0
```

### Model switch

For Alibaba Cloud Bailian / DashScope:

```env
VPS_PORT=22
VPS_USERNAME=ubuntu
ONLINE_MODEL=true
REMOTE_PROVIDER=dashscope
OLLAMA_BASE_URL=http://ollama:11434
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_ENABLE_THINKING=false
LOCAL_CHAT_MODEL=qwen2.5:14b
LOCAL_SMALL_MODEL=qwen2.5:7b
REMOTE_CHAT_MODEL=qwen3.5-plus
REMOTE_SMALL_MODEL=qwen3.5-flash
TRACE_BACKEND=local
LANGSMITH_TRACING=false
CORS_ALLOWED_ORIGINS=https://your-web-domain.example.com
WECHAT_LOGIN_ENABLED=false
WECHAT_MOBILE_APP_ID=
WECHAT_MOBILE_APP_SECRET=
```

For DeepSeek direct API:

```env
ONLINE_MODEL=true
REMOTE_PROVIDER=deepseek
DEEPSEEK_BASE_URL=https://api.deepseek.com
LOCAL_CHAT_MODEL=qwen2.5:14b
LOCAL_SMALL_MODEL=qwen2.5:7b
REMOTE_CHAT_MODEL=deepseek-v4-pro
REMOTE_SMALL_MODEL=deepseek-v4-flash
```

### Music provider

Jamendo is configured on the server during GitHub Actions deploy. Store the
client id as a GitHub secret and keep non-secret provider defaults as GitHub
variables:

```env
# GitHub Secret
JAMENDO_CLIENT_ID=<client-id>

# GitHub Variables
JAMENDO_BASE_URL=https://api.jamendo.com/v3.0
JAMENDO_DEFAULT_LIBRARIES=focus,ambient,sleep
```

`deploy.yml` writes these values into the server `.env` on the VPS. `JAMENDO_CLIENT_ID`
is required for production deploy; the base URL and default libraries have deploy
fallbacks matching the values above.

### Chat link cards and proactive link search

Link cards are created when users paste/share links from Xiaohongshu, Weibo,
Toutiao, Douyin, and Zhihu. Proactive link recommendations can also search
those platforms and send an `external_link` card from the agent. The agent
never invents URLs: search results are filtered to supported platform domains
before the backend fetches metadata and creates a card.

`deploy.yml` passes only `CHAT_LINK_SEARCH_PROVIDER` (default `custom`),
`CHAT_LINK_SEARCH_TIMEOUT_S`, `TAVILY_SEARCH_ENDPOINT` and `TAVILY_API_KEY`.
`CHAT_LINK_SEARCH_ENDPOINT`, `CHAT_LINK_SEARCH_API_KEY` and the Brave settings are
not written to the generated `.env`, so the custom and Brave providers below are
for local or manual setups only.

Choose one provider:

```env
# Disable live search and use only PROACTIVE_LINK_CANDIDATE_URLS fallback.
CHAT_LINK_SEARCH_PROVIDER=custom
CHAT_LINK_SEARCH_ENDPOINT=

# Custom internal provider. It must accept:
#   POST <endpoint> {"query": "...", "platforms": [...], "limit": 5}
# and return either {"results": [{"url": "..."}]} or a list of URLs/items.
CHAT_LINK_SEARCH_PROVIDER=custom
CHAT_LINK_SEARCH_ENDPOINT=https://your-search-service.example.com/chat-links
CHAT_LINK_SEARCH_API_KEY=<secret>

# Tavily Search API.
CHAT_LINK_SEARCH_PROVIDER=tavily
TAVILY_API_KEY=<secret>
TAVILY_SEARCH_ENDPOINT=https://api.tavily.com/search

# Brave Web Search API.
CHAT_LINK_SEARCH_PROVIDER=brave
BRAVE_SEARCH_API_KEY=<secret>
BRAVE_SEARCH_ENDPOINT=https://api.search.brave.com/res/v1/web/search
```

Recommended defaults:

```env
PROACTIVE_LINK_RECOMMENDATION_ENABLED=true
PROACTIVE_LINK_RECOMMENDATION_PROBABILITY=0.03
PROACTIVE_LINK_CANDIDATE_URLS=
CHAT_LINK_SEARCH_TIMEOUT_S=8
```

To check a provider with real search, run the smoke script locally or in a
disposable container with the provider key; do not start extra processes inside the
serving API container (see `docs/production-verification.md`):

```bash
python scripts/smoke_chat_link_provider.py --query "周末咖啡 分享" --require-live
```

Expected success output includes `"status": "ok"`, at least one supported
platform URL in `results`, and a `first_card` with `platform`, `title`,
`final_url`, and `has_content`.

### iOS remote notifications

Remote notifications use APNs token-based authentication. Store the `.p8`
private key file on the VPS at
`/app/companion-secrets/apns/AuthKey_SG87KSNWZH.p8` and set the GitHub secret
`APNS_AUTH_KEY` to that exact server-side file path. The deploy workflow writes
that path into `APNS_AUTH_KEY_PATH` in the generated `.env`.
`docker-compose.deploy.yml` mounts `/app/companion-secrets` read-only into the
server container, so the same path is readable both on the host and inside the
container.

```env
# GitHub Secrets
APNS_KEY_ID=SG87KSNWZH
APNS_AUTH_KEY=/app/companion-secrets/apns/AuthKey_SG87KSNWZH.p8

# GitHub Variables
APNS_ENABLED=true
APNS_TEAM_ID=F3FB94L862
APNS_TOPIC=com.bansheng.dev
APNS_USE_SANDBOX=false
NOTIFICATION_MAX_ATTEMPTS=3
NOTIFICATION_DISPATCH_BATCH_SIZE=50
```

Use `APNS_USE_SANDBOX=true` only for a development server that sends to Debug
builds installed directly from Xcode/Flutter. TestFlight and App Store builds
use the production APNs environment, so the production deploy should keep
`APNS_USE_SANDBOX=false`.

### Local Ollama models

```env
ONLINE_MODEL=false
OLLAMA_BASE_URL=http://ollama:11434
LOCAL_CHAT_MODEL=qwen2.5:14b
LOCAL_SMALL_MODEL=qwen2.5:7b
```

## Notes

- Postgres runtime guidance:
  - `DATABASE_URL` is for the long-running server process and should keep `connection_limit` small on the 4C/8G CVM.
  - `DB_CONNECTION_LIMIT_MAX` is a hard runtime cap for accidental oversized values. Increase it only after the database connection budget has been increased.
  - Keep `DB_MAX_CONCURRENT_QUERIES` less than or equal to `DB_CONNECTION_LIMIT` so request bursts queue in the app instead of exhausting database sessions.
  - `MIGRATION_DATABASE_URL` is for Prisma CLI / migrations only and should use `connection_limit=1`.
  - Do not run Prisma migrations through a transaction pooler because Prisma Migrate needs a stable database connection.
- The embedding model is fixed in code (`CALIBRATED_EMBEDDING_MODEL`); changing it requires re-embedding stored memories and recalibrating thresholds (`scripts/reembed_memories.py`). `EMBEDDING_PROVIDER` is still a required variable.
- `ONLINE_MODEL=true` means chat / utility calls use `REMOTE_CHAT_PROVIDER` / `REMOTE_SMALL_PROVIDER` (blank falls back to `REMOTE_PROVIDER`; `dashscope`, `deepseek`, `ark`, `minimax` or `claude`) plus `REMOTE_*` model ids. Model settings saved in the admin console (模型管理) take priority over these variables.
- `ONLINE_MODEL=false` means chat / utility calls use local Ollama defaults.
- Embeddings stay on the embedding provider path and are not switched to DeepSeek by `REMOTE_PROVIDER`.
- The backend API is not exposed directly to the public internet in this deploy shape; the host nginx site `/etc/nginx/sites-enabled/banshengcomp.com` proxies `/api/` and `/api/ws/` to `127.0.0.1:8000` (see `Companion_web/DEPLOYMENT.md`).
- Admin APIs, including the prompt console endpoints, are protected by JWT admin role checks.
- This deployment uses Redis DB 0 because the Tencent CVM Redis instance is dedicated to Companion.
  - local tunnel: `redis://localhost:6380/0`
  - production container network: `redis://redis:6379/0`
