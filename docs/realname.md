# Real-name gate (实名)

Required by the 《人工智能拟人化互动服务管理暂行办法》 (in force 2026-07-15): virtual
companion services must identify and exclude minors. A verified phone number alone
gives no age, so the strict mode adds a name + ID-number check, and age is computed
from the ID number (`app/services/identity/realname.py`).

## Policy

Changed live in the admin console 系统设置 → 实名认证
(`/admin-api/realname-policy`, stored in `system_config.realname_policy`, effective in
all processes within about 2 s). `REALNAME_MODE` is used only when the policy was never
saved.

- `mode`: `off` (no gate), `phone` (SMS-verified phone), `id_card` (phone + Tencent
  Cloud ID verification, adults only)
- `scope`: `all`, or `users` for a listed set of accounts (used to trial the gate on
  new app builds without affecting old builds)
- Admins are exempt.

Any mode other than `off` requires `SMS_ENABLED=true`. `id_card` requires
`TENCENT_REALNAME_SECRET_ID/KEY` and a `REALNAME_HASH_KEY` of at least 32 characters;
the server refuses to start otherwise.

## Where it is enforced

`chat_block_reason` returns the first missing step (`phone`, `id_card` or
`minor_blocked`). It is checked on WebSocket connect and every message, HTTP `/chat`,
voice-call entry and the proactive gate (`stop realname_required`).

User routes: `GET /auth/realname`, `POST /auth/realname/verify`. Admin:
`GET /admin-api/users/realname/summary`, `POST /admin-api/users/{user_id}/realname/reset`.

## Storage

Only for verified adults: birth date, gender, household region code and province in
plain text; name and ID number only as AES-GCM ciphertext with a key derived from
`REALNAME_HASH_KEY`. An HMAC digest of the ID number makes one ID bind one account.
An account judged a minor is locked; a different ID cannot retry it. Only an admin
reset unlocks it.

**Never rotate `REALNAME_HASH_KEY`.** Rotating it breaks the one-ID-one-account
check and makes stored ciphertext unreadable.
