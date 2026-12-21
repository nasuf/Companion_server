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

`system_config.voice_call_enabled` is off by default for ordinary users.
The admin console (系统设置) reads and writes that global setting. Both iOS
and Android read their own effective eligibility from `GET /chat/features`.
A failed read hides the call button.

An active SQL administrator can call their own live companion on mobile
and authorize a paired desktop even when the ordinary switch is off. The
role from an old JWT, a platform parameter and an admin text takeover cannot
authorize another account's call. Both clients recheck the active account,
workspace, character and conversation before ready and periodically during
the call. Revocation, demotion or a lifecycle change ends the exception.
A paired desktop always receives an ordinary voice-only ticket.

The existing `desktop:voice:pilot:v1` key stays in Redis. While present,
ordinary desktop pairing remains closed. Its digest cannot restore a former
administrator's privileges. Without that key, ordinary users follow the global
switch. No account list or global flag is rewritten by this release.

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
- One authenticated conversation supplies text chat, mobile calls and a
  paired desktop. The desktop remains bound to the approved conversation.
  At setup, the newest 80 rows supply up to 16 merged speaker segments,
  preserving the first and latest words within 300 characters per segment.
  The call can include up to four additional recent corrections displaced by
  the window. Setup waits for the provider to acknowledge the history.
- After a three-hour gap, an earlier session can supply a dated recap. If no
  recap is available, a substantive user line from the last day may be used
  in the **user** role with its timestamp. Text can resume a dated prior line
  when explicitly asked. A new topic does not replay the entire old session.
- The live call reads at most 24 additional committed chat rows per poll,
  normally every 1.5 seconds while idle and again before a voice answer.
  Each page is scoped to the original owner, character, workspace, conversation
  and generation. Text, available image descriptions, recorded-audio transcripts
  and link titles go to the model as dialogue, without a second response request.
  No raw media, card destination or voice transcript is echoed by this reader.
  A read failure leaves the cursor eligible for a later catch-up.
- The current conversation supplies explicit corrections separately from
  long-term extraction. Only user-authored words qualify. Event time orders
  delayed changes. Competing recalled facts are suppressed from the rolling
  voice slot, new searches, tool outputs and text response inputs, while
  explicitly historical questions retain their timeline. Bounded language
  rules can miss ambiguous changes. They do not rewrite stored history.
- Confirmed transcripts use hiddenFromTimeline=true. The ordinary timeline
  hides them. Both text reply routes can use them immediately. On hang-up
  the client stops recording, the server freezes the estimated playback
  boundary and waits at most 350 ms for pending speech ends, then up to
  1.2 seconds for the serial writer. A short Redis lease coordinates readers
  on different workers. No provisional transcript is committed. A played
  reply still relies on PCM duration plus a buffer, not a speaker receipt.
- ASR drafts can prefetch memories and interrupt playback. Final transcripts
  are checked again for echo, including negations and small corrections.
  Retrieval has a bounded wait (600 ms default), with timeouts counted.
- Background extraction starts after three confirmed user segments and a
  reply, 45 seconds from the first pending user segment, 60 rows or hang-up.
  A mixed batch filters noise by fact provenance. The existing SQL receipts
  and per-side cursors account for late sources and prevent duplicate writes.
  Transient failures retry at 1, 4 and 12 seconds; hang-up interrupts backoff
  and has two final retries at 1 and 4 seconds. Disabled and expired scopes
  are not retried. A sustained outage is visible as incomplete processing.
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
   lifecycle generations on every check for administrators and every tenth
   check otherwise. A failed check ends the call. Diagnostics distinguish
   `macos`, `windows` and unspecified `desktop` after verifying the grant.
   Operators should use the existing bounded call baseline.
   Never log request bodies, authorization headers, codes, tickets or tokens.
