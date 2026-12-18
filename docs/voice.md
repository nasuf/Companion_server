# Voice calls (实时语音通话)

Text chat stays on `/ws/{conversation_id}`. A voice call uses
`/ws/voice/{conversation_id}` (`app/api/realtime/voice.py`), which proxies PCM16 audio
to the DashScope Qwen-Omni realtime model (`DASHSCOPE_REALTIME_MODEL`, default
`qwen3.8-omni-flash-realtime`). Server VAD finds the end of each turn; the bridge
(`app/services/realtime_voice/bridge.py`) retrieves memories and then requests the
reply. The DashScope key never leaves the server.

## Switch

`system_config.voice_call_enabled` is **off by default** and is changed in the admin
console (系统设置). Reads are uncached and a read failure counts as off. Clients poll
`GET /chat/features` to show or hide the call button; iOS and Android follow the same
switch.

## Entry checks (in order)

Ticket (4401) → conversation exists (4004) → ownership (4403
`conversation_access_denied`) → agent not provisioning (1013) → patience not blocked
(4403 `agent_unavailable`) → session not expired and accounts current (4401) → real
name (4403 `realname_required`) → AI-relay block (4403 `ai_relay_blocked`) → voice
switch (4403 `voice_call_disabled`). After accept: `DASHSCOPE_API_KEY` configured, and
one live call per conversation across workers (Redis lock, `lock.py`; otherwise
`busy`).

Closing before accept reaches real clients as a handshake HTTP 403, so the app only
sees a generic error, not the reason.

## Limits and data

- Maximum call length 28 minutes; the client gets `session.expiring` first.
- Transcripts are saved on the same conversation as text chat with
  `hiddenFromTimeline=true`: chat history does not list them, but chat context and
  memory extraction use them. Memories are extracted in batch at call end through the
  normal text-chat pipeline (`persist.py`).
- Each reply gets a rolling block of relevant memories (`memory_slot.py`).
- Per-call diagnostics (retrieval counts and timings, first-audio latency,
  interruptions, repeats, VAD settings) go to `realtime_call_sessions`
  (`call_stats.py`).
- Token cost is metered with separate text and audio prices (`billing.py`;
  `<model>:audio` price rows).

## Configuration

`DASHSCOPE_API_KEY` and the optional `DASHSCOPE_WORKSPACE_ID`. Voice messages in text
chat (ASR) use `DASHSCOPE_ASR_*` and `CHAT_VOICE_*`; see `docs/FUN_ASR_FLASH.md`.
