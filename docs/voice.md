# Voice messages and calls (语音消息和实时通话)

Text chat stays on `/ws/{conversation_id}`. A voice call uses
`/ws/voice/{conversation_id}` (`app/api/realtime/voice.py`), which proxies PCM16 audio
to the DashScope Qwen-Omni realtime model (`DASHSCOPE_REALTIME_MODEL`, default
`qwen3.8-omni-flash-realtime`). Server VAD finds the end of each turn; the bridge
(`app/services/realtime_voice/bridge.py`) retrieves memories and then requests the
reply. The DashScope key never leaves the server.

## Speaker identity and delivery

Both paths resolve the same model and per-agent settings in
`speech_output/voices.py`. The call snapshots those settings at pickup. The next
voice message or call sees a later admin edit. Disabling an existing voice keeps
its owners, but excludes it from new assignments. A missing non-empty binding
requires an explicit replacement unless it belongs to a known retired library.
The enabled gender default wins. Random selection applies when no default exists.

Messages take the completed chat reply and ask Omni to say it verbatim. The
provider transcript is compared with that reply after typography and digit
normalization. Mismatches get one retry, then text fallback. This is a check
of the provider transcript, not independent speech recognition of the waveform.
Calls let the model formulate the reply in the live audio session. Both set
`audio.output.voice`, use 24 kHz mono PCM16 and reject explicit format or
speaker mismatches. See the [DashScope session contract](https://help.aliyun.com/zh/model-studio/client-events).

Rate is a prompt hint (0.9 means slightly slower). Emotion controls expressiveness,
not factual content. Volume is PCM gain, with 50 unchanged. Library previews are
for bare voices. The Agent preview reflects the draft profile and selected emotion.

## Switch

`system_config.voice_call_enabled` is **off by default** and is changed in the admin
console (系统设置). Reads are uncached and a read failure counts as off. Clients poll
`GET /chat/features` to show or hide the call button; iOS and Android follow the same
switch.

The paired desktop supports a separate single-account trial. The Redis key
`desktop:voice:pilot:v1` holds only the lowercase SHA-256 hex digest of the
verified internal user ID, never a display name. While set, paired desktop voice
requires that exact account. Leave the global switch off for a private trial.
Removing the key ends trial access. With no key, ordinary users follow the global
switch and admins are ineligible for desktop pairing. The trial never changes
the phone voice feature or grants administrative rights. Recheck the configured
account after Redis maintenance. A failed Redis check stops desktop access.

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
- Recent messages stay in their original roles. Up to 40 rows feed the latest
  eight merged turns. Long turns keep the opening and tail. An active topic
  skips older recap generation. After a three-hour gap only a dated recap of
  the earlier session can be supplied. A failed history read or incomplete
  history acknowledgement stops setup rather than seeding a partial conversation.
- Confirmed transcripts on the same conversation use `hiddenFromTimeline=true`.
  The UI hides them. Chat context can use them before long-term extraction
  finishes. An assistant reply is eligible only after estimated playback
  (PCM duration plus 250 ms). The client does not acknowledge individual samples.
  A cancelled reply is removed from provider history when its item ID is known.
- The live session carries immediate context. ASR drafts can start a speculative
  lookup. Only matching final text can use that result. Explicit corrections
  and immediate recall use live context first. Other turns have a bounded
  memory wait (default 600 ms), a rolling block and a separate recall tool.
- Long-term extraction runs serially in the background after three final user
  segments and a reply, after 45 seconds from the first pending user segment,
  or at 60 rows. Hang-up flushes the tail. The shared cursor and SQL receipts
  own deduplication and recovery. Earlier messages for disambiguation are
  context only. No new independent retry queue is introduced.
- If a started response stops sending PCM for 12 seconds, the client receives
  `voice_stream_stalled` and the call closes. Do not automatically replay the
  last reply. The monitor is independent of microphone and ping traffic.
- Per-call diagnostics (retrieval counts and timings, first-audio latency,
  interruptions, repeats, VAD settings) go to `realtime_call_sessions`
  (`call_stats.py`).
- Token cost is metered with separate text and audio prices (`billing.py`;
  `<model>:audio` price rows).

## Configuration

`DASHSCOPE_API_KEY` and the optional `DASHSCOPE_WORKSPACE_ID`. Voice messages in text
chat (ASR) use `DASHSCOPE_ASR_*` and `CHAT_VOICE_*`; see `docs/FUN_ASR_FLASH.md`.

## Desktop pairing

Deploy the desktop login API and voice workers together before enabling the new
mobile, macOS and Windows clients. The routes below use the existing API base and the
same Redis as the voice workers. No database migration or prompt change is needed.

1. The computer calls POST `/auth/desktop/start`. The optional `platform` field
   accepts `mac` (the legacy default) or `windows`. It sets the phone's device
   label only and never controls access. The computer keeps the polling secret in
   memory and encodes only `bansheng://desktop-login/<session_id>` in a QR.
   The request expires in 120 seconds. POST `/poll` and `/cancel` under the
   same prefix require both the ID and the separate secret in the JSON body.
2. An authenticated phone calls POST `/inspect`, shows the current agent
   and six-digit comparison code, and explicitly calls `/approve` or `/deny`.
   Approval replaces the prior device. Only the originating computer may redeem
   the result once. The resulting opaque credential expires at the earlier of
   the phone JWT deadline and 24 hours. Pairing does not sign into a full
   account or cancel an account-deletion request.
3. Approved `/poll` replies include `conversation_id`, `agent_name`, `avatar_code`
   and `is_admin` from the active account and character. The code preserves the
   original artwork number (for example, `companion-female-06` maps to `F06`).
   Use the logo for null or unknown codes. Show the local override control only
   for a true administrator flag. This flag never changes a voice ticket's scope.
4. The device bearer is accepted only by POST `/status`, `/ticket` and `/logout`.
   A desktop can send `{}` to `/status` once a minute to refresh the four display
   fields, without renewing its grant or consuming a ticket. Revocation, expiry,
   a changed role or lost ownership returns 401. Loss of pilot eligibility returns
   403. In either case, discard the local session and return to the logo.
   Earlier server versions lack `/status` and the two new display fields.
   Only the voice socket reads the separate single-use desktop ticket namespace.
   The owner's actual role determines the existing real-name policy. Even a
   trial admin receives a user-only ticket for their own character. Account,
   relay blocking, desktop eligibility and concurrency checks still apply.
   The phone uses GET `/active` and POST `/revoke` with the displayed device ID.
   Replacing or revoking a grant invalidates unconsumed voice tickets as well.
5. The voice worker checks the grant at handshake and again before ready.
   During calls it checks Redis every 3 seconds and rechecks SQL ownership and
   lifecycle generations every tenth check. A failed check ends the call.
   Existing call diagnostics mark these sessions as `desktop` based on the
   validated ticket. Operators should use the existing bounded call baseline.
   Never log request bodies, authorization headers, codes, tickets or tokens.
