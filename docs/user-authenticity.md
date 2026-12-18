# User authenticity (真人判定) and AI-relay chat blocks

Some accounts paste every AI reply into another AI and send its answer back, which
burns model tokens. The admin console shows a per-user probability of this and lets
an operator block such an account from chatting.

## Signals (`app/services/authenticity/signals.py`)

Collected best effort; a failed write never affects chat. Never stored: raw IP
addresses or any draft text.

- Network: `user_network_observations` keeps a keyed hash of the IP, its /24 (IPv6
  /48) prefix and an offline region/ISP lookup (`ip_region.py`). The hash key is
  derived from `JWT_SECRET`. **Rotating `JWT_SECRET` changes every new hash**, so
  shared-IP matching across the rotation stops working until old rows expire.
- Compose timing: `user_input_signals` records time from the first typing ping to
  send, and what the app reports (compose time, largest paste, edit count).
- Retention: 180 days. `authenticity_retention` deletes older rows at 05:20 Beijing.

## Probability (`scoring.py`)

`authenticity-heuristic-v1` is a hand-weighted logistic sum over 30 days of compose
speed, share of very short messages, Chinese punctuation, median length, quick
replies and shared IPs. It was set against one suspected relay account in
2026-10/11 and has no labeled data. It ranks and explains accounts; it is not
evidence on its own. A feature is left out when the user has too little data for it
(for example fewer than 20 text messages).

## Blocking (`chat_block.py`)

Manual only: admin user detail page → 真人判定 panel → 阻止聊天 / 解除阻止
(`PUT` / `DELETE /admin-api/users/{user_id}/chat-block`; list:
`GET /admin-api/users/chat-block`). There is no automatic blocking; the decision on
2026-12-17 was to watch manual blocks for 1–2 weeks first.

A block stops model calls before queueing:

| Path | Result for a blocked user |
|---|---|
| HTTP `/chat` | 403 `ai_relay_blocked` with message 「检测到异常使用，已暂停服务」 |
| SQL ingress `receive_client_chat` | generic 403 (same as access denied) |
| WebSocket `message` frame | `error` frame `ai_relay_blocked`; the connection stays open so history still loads |
| Voice call | closed with 4403 `ai_relay_blocked` before accept |
| Proactive messages | windows (`stop ai_relay_blocked`), triggers, manual proactive endpoint, first greeting, reminders and special dates all skip |

Admins are never blocked. A database read failure lets the request through.

Known gaps (2026-12-18): native game finish replies, offline activity
recommendations and arrival messages, and one music tool call still call models for
a blocked user. The Web H5 chat marks the message failed but does not show the block
text.
