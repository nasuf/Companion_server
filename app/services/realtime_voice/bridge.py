"""Voice call bridge: client audio ↔ DashScope Qwen-Omni realtime ↔ memory.

Server VAD finds the end of each user turn but neither replies nor cancels
on its own (see protocol.py). For every turn the bridge:
  1. starts memory retrieval as soon as the user stops talking, from the
     live transcript;
  2. drops turns that are only the agent's own voice leaking back into the
     microphone, or a one-word backchannel while the agent is talking;
  3. waits briefly for the retrieval, sends this turn's memories as a system
     note (none for small talk such as "喂喂" or "嗯"), asks for the reply,
     and deletes the note once the reply is done;
  4. relays audio and persists confirmed turns for memory processing.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import math
import re
import time
from array import array
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher

from app.services.chat.live_dialogue import LiveDialogue, cancellation_cue, clip_dialogue
from app.services.realtime_voice.billing import split_usage
from app.services.realtime_voice.call_stats import CallStats
from app.services.realtime_voice.dialogue_sync import DialogueSync, spoken_row
from app.services.realtime_voice.instructions import (
    format_turn_memories,
    is_small_talk,
    spoken_key,
)
from app.services.realtime_voice.memory_slot import MemorySlot
from app.services.realtime_voice.protocol import (
    SAMPLE_RATE,
    append_audio_event,
    assistant_transcript,
    decode_client_pcm,
    function_call_output_event,
    history_item_event,
    item_delete_event,
    parse_client_message,
    response_cancel_event,
    response_create_event,
    system_note_event,
)
from app.services.realtime_voice.turn_state import TurnState
from app.services.speech_output.client import apply_volume
from app.services.time_domain.timestamps import parse_time

logger = logging.getLogger(__name__)

# A bare response.create gives no greeting to answer, so a one-off user cue
# makes the agent open the call; it is deleted once the greeting is done.
# The endpoint passes a cue that knows how long ago the two last talked.
_GREET_CUE = "（用户给你打来电话，你接起来先开口，简短自然地打个招呼。）"

# A reply this close to one of the last few is a repeat. The 2026-11-05 call
# repeated a 43-character line differing by one character (ratio 0.99);
# short acknowledgements ("对呀") are allowed to recur.
_REPEAT_WINDOW = 3
_REPEAT_RATIO = 0.8
_REPEAT_MIN_CHARS = 8

# Server VAD hears the agent's own voice leaking back from the speaker at any
# threshold (2026-11-06), so speech that starts while the agent is audible is
# held until its transcript shows whether it is the user or the echo. The
# client plays audio after it is generated: playback is estimated from the
# audio sent (plus the client's start-up buffer), and held for this tail.
_CLIENT_LEAD_S = 0.25
_ECHO_TAIL_S = 0.5
# speech_started is placed on the local clock from its audio_start_ms; a
# result further back than this means the provider counts differently.
_MAX_VAD_LAG_S = 3.0
# Echo cannot precede the agent's first audio; the speech start is only an
# estimate, so the audible window opens this much earlier.
_VAD_SLACK_S = 0.3
# Share of a transcript's characters found, in order, in what the agent just
# said. Recognition of echo swaps homophones ("喂，枫，你找我啊" came back as
# "风，你找我啊", 0.8; 2026-11-06), so the bar sits below that.
_ECHO_MATCH = 0.75
# In the tail, only a transcript this long can be echo: a quick "吃了" right
# after "你吃了吗" is an answer.
_TAIL_ECHO_MIN_CHARS = 4
# Characters of live transcript that confirm the user talks over the agent.
# Echo from the speaker is often garbled ("喂，枫" heard as "外封",
# 2026-11-06), so a short fragment that matches nothing proves nothing.
_BARGE_IN_MIN_CHARS = 4
# A requested reply normally starts within a second.
_REPLY_START_TIMEOUT_S = 8.0
# A session can acknowledge the reply and then stall before or during PCM.
_AUDIO_STALL_S = 12.0
# Longest stretch of user speech before the segment is ended without a stop.
_SEGMENT_MAX_S = 60.0
# When the next segment is already final, limit how long a missing previous
# ASR result can hold it. Preserve VAD order even when ASR finishes out of order.
_ASR_REORDER_GRACE_S = 0.35
# One deadline for the whole close, including any write that began in a pump.
_DRAIN_TIMEOUT_S = 1.2
_FINAL_EVENT = "conversation.item.input_audio_transcription.completed"
# Explicit interruptions, always recognised even on live ASR.
_STOP_WORDS = frozenset({
    "等等", "等一下", "等下", "等会", "等会儿", "停", "停一下", "停停", "打住", "别说了",
    "不是", "不对", "什么", "慢着",
})
_BACKCHANNEL = re.compile(r"(?:嗯|哦|噢|喔|啊|哈|嘿|唔|对|好|行|是|呀|吧|呢|的|OK|ok)+")

# These turns refer to the conversation in progress. Injecting an older
# plan/preference into them invites the model to dispute a correction.
_LOCAL_TURN = re.compile(
    r"^(?:不对|改口|我说错了|我刚才说|刚才我说|我刚说|按刚才|我是说|再改一下|更正一下)"
    r"|^(?:我|我们)(?:这次|这回|今天|待会儿?|等会儿?|现在|准备|打算)(?:就|想|要|准备|打算)?(?:带|穿|拿|选|换|用)"
    r"|(?:改到|改成|改为|现在定在|最后定的|最后说的)"
)


def _prefer_live_context(key: str) -> bool:
    # An explicit question about past plans still needs long-term retrieval.
    return bool(_LOCAL_TURN.search(key)) and not any(
        marker in key for marker in ("上次", "以前", "之前", "原来", "去年", "上周", "昨天",
                                     "记不记得", "还记得", "推荐", "哪", "合适吗")
    )


@dataclass(frozen=True)
class MemoryResult:
    entries: list[dict[str, str]]
    candidate_ids: list[str]


@dataclass(frozen=True)
class _PendingPlayback:
    text: str
    reply_to: str | None
    item_ids: tuple[str, ...]
    until: float
    use_as_topic: bool


SendProvider = Callable[[dict], Awaitable[None]]
SendClient = Callable[[dict], Awaitable[None]]
# The live ASR preview can be revised. No usage is submitted by retrieval.
RetrieveMemories = Callable[[str, str | None], Awaitable[MemoryResult | list[dict[str, str]]]]
RecordUsage = Callable[[str, list[str], list[str]], None]
SaveUserLine = Callable[[str], Awaitable[str | None]]
SaveAssistantLine = Callable[[str, str | None, bool], Awaitable[str | None]]

def _echo_share(heard: str, said: str) -> float:
    """Share of ``heard`` that appears, in order, in ``said`` (both keys)."""
    if not heard or not said:
        return 0.0
    matcher = SequenceMatcher(None, heard, said, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(heard)


class _Segment:
    """One stretch of microphone speech found by server VAD."""

    __slots__ = (
        "arrived",
        "done",
        "echo_key",
        "final",
        "item_id",
        "live",
        "mid_reply",
        "prefetch",
        "query",
        "stopped_at",
        "surfaced",
    )

    def __init__(self, item_id: str | None, *, held: bool, mid_reply: bool = False) -> None:
        self.item_id = item_id
        self.arrived = time.monotonic()
        # Started while the agent was playing (not just in the tail after it).
        self.mid_reply = mid_reply
        # The client was told (speech.started) and has stopped playback. Held
        # segments (started while the agent was audible) wait for their live
        # transcript: they may be the agent's own voice in the microphone.
        self.surfaced = not held
        # None for ordinary speech. A live interruption may already have
        # cleared the audio history by the time we receive the final ASR.
        self.echo_key: str | None = "" if held else None
        self.live = ""
        # Text the memory retrieval for this segment was started with.
        self.query = ""
        self.prefetch: asyncio.Task[MemoryResult | None] | None = None
        self.final: tuple[str, bool] | None = None
        self.done = False
        # When server VAD reported the end of this speech (monotonic seconds).
        self.stopped_at: float | None = None


class VoiceBridge:
    """Stateful bridge for one voice call.

    Thread safety: all public methods acquire ``_lock`` so concurrent
    calls from the client pump and provider pump are serialized. Waiting
    for memories happens in a task outside the lock, so audio keeps flowing.
    """

    def __init__(
        self,
        *,
        send_provider: SendProvider,
        send_client: SendClient,
        retrieve_memories: RetrieveMemories,
        save_user_line: SaveUserLine,
        save_assistant_line: SaveAssistantLine,
        retrieval_timeout_s: float = 1.5,
        memory_wait_s: float = 0.6,
        instructions: str | None = None,
        greet_cue: str | None = None,
        clock_line: Callable[[], str] | None = None,
        voice_hint: Callable[[], str] | None = None,
        output_volume: int = 50,
        initial_topic: str = "",
        record_usage: RecordUsage | None = None,
        earlier_replies: list[str] | None = None,
        stats: CallStats | None = None,
        sync: DialogueSync | None = None,
        turn_state: TurnState | None = None,
    ) -> None:
        self._sync = sync
        self._turn_state = turn_state
        self._focus = sync.focus if sync else LiveDialogue()
        self._cancellation_cue = ""
        self._send_provider = send_provider
        self._send_client = send_client
        self._retrieve_memories = retrieve_memories
        self._record_memory_usage = record_usage
        self._save_user_line = save_user_line
        self._save_assistant_line = save_assistant_line
        self._retrieval_timeout_s = retrieval_timeout_s
        self._memory_wait_s = memory_wait_s
        # None: replies carry no memory note (tests, tools only).
        self._slot = MemorySlot(instructions) if instructions else None
        # Current time for each reply's note; the call instructions only
        # carry the hour at connect time.
        self._clock_line = clock_line
        # Voice baseline repeated with every reply (static instructions fade).
        self._voice_hint = voice_hint
        self._output_volume = output_volume
        self._pcm_tail = b""
        self._audio_damaged = False
        self._pcm_forwarded = False
        # Per-call diagnostics (VOICE01.01); the endpoint stores them at call end.
        self.stats = stats or CallStats()
        self._turn = 0
        # The turn being answered is only small talk: its reply gets no memories.
        self._quiet_turn = False
        self._local_turn = False
        self._last_assistant_text = initial_topic
        # Unlike the retrieval topic (which can contain both roles), only an
        # assistant reply can have offered to wait for an update.
        prior = earlier_replies[-1] if earlier_replies else ""
        self._prior_reply = prior[-160:] if prior and initial_topic.endswith(prior[-30:]) else ""
        self._recent_replies: deque[str] = deque(maxlen=_REPEAT_WINDOW)
        # The agent's lines from the seeded history count as said for the
        # repeat check only (echo checks use _recent_replies): on 2026-11-09
        # it reused a 2-day-old apology word for word.
        self._earlier_replies = [
            key for key in (spoken_key(line) for line in earlier_replies or [])
            if len(key) >= _REPEAT_MIN_CHARS
        ]

        self._lock = asyncio.Lock()
        self._closed = False
        self._ended_at: float | None = None
        self._drain_task: asyncio.Task[None] | None = None
        # Only one pump holds the bridge lock at a time. Its DB operation
        # survives pump cancellation, but never runs past the drain deadline.
        self._writer: asyncio.Task[str | None] | None = None
        self._waiting_finals: dict[int, dict] = {}
        self._accepted: deque[tuple[str, float]] = deque()

        # Transcript tracking: speech segments by provider item id
        self._segments: dict[str, _Segment] = {}
        # Ended segments: a transcript arriving after the watchdog gave up
        # on it must not become a second turn.
        self._finished: deque[str] = deque(maxlen=32)
        self._watchdogs: set[asyncio.Task] = set()
        self._user_message_id: str | None = None
        self._assistant_parts: list[str] = []
        self._finished_responses: deque[str] = deque(maxlen=32)
        self._response_id: str | None = None
        self._audio_item_ids: set[str] = set()
        self._pending_playback: deque[_PendingPlayback] = deque()

        # Reply and audio output tracking
        self._audio_seq = 0
        self._output_active = False
        # A reply was requested and has not finished (covers the gap before
        # response.created, so a second request is never sent alongside).
        self._responding = False
        # A user turn was committed and has not been answered yet; the reply
        # goes out once this turn's memories are in (or the wait ran out).
        self._unanswered = False
        self._memory_ready = False
        # recall_memory is running between a reply and its follow-up.
        self._tool_running = False
        # response.created seen for the requested reply; an error before it
        # means the reply never started.
        self._reply_seen = False
        self._reply_progress = 0.0
        self.provider_stalled = asyncio.Event()
        # Waits for this turn's memories, then asks for the reply.
        self._reply_task: asyncio.Task | None = None
        # Runs recall_memory between a tool call and its follow-up reply.
        self._tool_task: asyncio.Task | None = None
        self._tool_search: asyncio.Task[MemoryResult | None] | None = None
        # Estimated client playback of the latest reply (monotonic seconds).
        self._playback_started = 0.0
        self._playback_until = 0.0
        # Local time of the first microphone audio sent to the provider.
        self._mic_t0: float | None = None
        # Set on barge-in: audio and the final transcript of the interrupted
        # response are dropped until the provider starts the next one.
        self._discarding = False

        # Per-reply system note: text sent, then its provider item id.
        self._note_text: str | None = None
        self._note_id: str | None = None
        # event_id of the pending response.create; a reply that has not
        # started within _REPLY_START_TIMEOUT_S is released (errors are not
        # matched to requests: DashScope omits event_id on most of them).
        self._create_event_id: str | None = None
        # Barge-in before response.created: DashScope rejects that cancel,
        # so it is sent once the reply has started.
        self._cancel_pending = False
        # Item deletes wait while a reply is generating: deleting an item it
        # builds on closes the session ("previous item id does not exist").
        self._pending_deletes: list[tuple[str, str]] = []

        # Greeting cue: sent, then its provider item id once created
        self._greet_cue = greet_cue or _GREET_CUE
        self._greet_cue_sent = False
        self._greet_cue_id: str | None = None

        # Tool calls of the current response, run once it is done
        self._ready_calls: list[dict] = []

        # Only a confirmed transcript can promote a speculative search to
        # this turn. Its result is consumed once, when requesting the reply.
        self._prefetch_result: MemoryResult | None = None
        self._prefetch_task: asyncio.Task[MemoryResult | None] | None = None
        self._prefetch_message_id: str | None = None

        # Turn diagnostics. The endpoint checkpoints the confirmed IDs.
        self._transcript_pairs: list[dict] = []
        self._message_ids: list[str] = []

        # Microphone input seen by the server, for diagnosing silent calls
        self._mic = _MicMeter()
        self._speech_turns = 0
        self._echo_dropped = 0
        self._memory_skipped = 0  # small-talk turns that injected no memories

        # Provider token usage per modality, summed over every response.done
        self._usage = {
            "input_text": 0, "input_audio": 0,
            "output_text": 0, "output_audio": 0,
            "responses": 0,
        }

    # ------------------------------------------------------------------
    # Public entry points (all acquire lock)
    # ------------------------------------------------------------------

    async def sync_dialogue(self, *, force: bool = False) -> None:
        """Passive input only. Text chat still owns its reply and side effects."""
        sync = self._sync
        if sync is None or self._closed or self._responding or self._tool_running:
            return
        async with sync.guard:
            page = await sync.poll(self.stats, force=force)
            if not page:
                return
            async with self._lock:
                if self._closed or self._responding or self._user_speaking() or self._tool_running:
                    return
                await self._apply_page(sync,page)

    async def _apply_page(self, sync: DialogueSync, page: list[dict]) -> None:
        for row in page:
            if self._closed:
                return
            if row["id"] not in sync.seen:
                await self._send_chat_row(sync, row)
            sync.accepted(row)
        if page and len(page) < 24 and sync.cursor[0] is not None:
            stamp = max(sync.since, sync.cursor[0] - timedelta(seconds=2))
            sync.cursor = (stamp, "")

    async def _send_chat_row(self, sync: DialogueSync, source: dict) -> None:
        row = spoken_row(source)
        if row is None:
            self.stats.continuity("sync_skipped")
            return
        stamp = parse_time(row["createdAt"])
        earlier = self._focus.latest_at and (stamp is None or stamp < self._focus.latest_at)
        label = "【先前聊天消息，早于当前发言】" if earlier else "【聊天消息】"
        text = clip_dialogue(row["content"], 640)
        sync.sequence += 1
        event = history_item_event(item_id=f"chat_{sync.sequence}", role=row["role"], text=label + text)
        try:
            await self._send_provider(event)
        except Exception:
            self.stats.continuity("sync_failed")
            raise
        meta = source["metadata"]
        media = isinstance(meta,dict) and (meta.get("attachments") or meta.get("link_card"))
        self.stats.continuity("sync_media" if media else "sync_text")
        authored = row.get("evidence_text", text)
        self._observe(row["role"], authored, channel="text", at=stamp)
        if row["role"] == "user" and stamp is not None and not earlier:
            self._cancellation_cue = cancellation_cue(authored, self._prior_reply)
            if self._turn_state:
                self._turn_state.newer_text(authored)
        if not earlier:
            self._last_assistant_text = text[-180:]
            self._prior_reply = text[-160:] if row["role"] == "assistant" else ""

    def _observe(self, role: str, text: str, *, channel: str, at=None) -> None:
        if self._focus.observe(role, text, channel=channel, at=at):
            self.stats.continuity("corrections")
        if self._slot and self._focus.changes and not self._focus.historical:
            removed = self._slot.suppress(self._focus.blocks)
            if removed:
                self.stats.continuity("stale_suppressed", removed)

    def _filtered(self, result: MemoryResult | None) -> MemoryResult | None:
        if not result or not self._focus.changes:
            return result
        fresh = [entry for entry in result.entries
                 if not self._focus.blocks(entry.get("raw") or entry["line"])]
        if len(fresh) != len(result.entries):
            self.stats.continuity("stale_suppressed", len(result.entries) - len(fresh))
        return MemoryResult(fresh, result.candidate_ids)

    async def feed_audio(self, pcm: bytes) -> None:
        """Forward raw PCM from client to provider."""
        async with self._lock:
            await self._feed_audio(pcm)

    async def feed_client_text(self, text: str) -> None:
        """Handle a JSON text frame from the client."""
        async with self._lock:
            await self._feed_client_text(text)

    async def feed_provider_event(self, event: dict) -> None:
        """Handle an event from the DashScope realtime session."""
        if not self._closed and isinstance(event, dict) and event.get("type") == _FINAL_EVENT:
            # A final can arrive while a client write owns the lock. Remember
            # it before the first suspension so close can still classify it.
            self._waiting_finals[id(event)] = event
        async with self._lock:
            if self._closed:
                return
            self._waiting_finals.pop(id(event), None)
            await self._feed_provider_event(event)

    def begin_close(self) -> None:
        """Freeze the audible boundary before provider/socket cleanup."""
        if self._closed:
            return
        self._closed = True
        self._ended_at = time.monotonic()
        if self._turn_state:
            self._turn_state.cancel()
        for task in (self._reply_task, self._tool_task, self._tool_search, self._prefetch_task,
                     *(segment.prefetch for segment in self._segments.values()), *self._watchdogs):
            if task is not None and not task.done():
                task.cancel()

    @property
    def awaiting_final(self) -> bool:
        return any(s.final is None for s in self._segments.values())

    def capture_close_final(self, event: dict) -> bool:
        """Provider pump only, after disconnect. Never add a new segment."""
        segment = self._segment_for(event)
        if segment is not None and segment.final is None:
            if event.get("type") == _FINAL_EVENT:
                text = event.get("transcript")
                segment.final = (text.strip() if isinstance(text, str) else "", True)
            elif event.get("type") == "conversation.item.input_audio_transcription.failed":
                segment.final = ("", False)
        return self.awaiting_final

    async def aclose(self) -> None:
        """Persist accepted turns once. Never synthesize a reply during close."""
        self.begin_close()
        # The endpoint also closes in its outer finally. Both callers join
        # the same bounded drain, even if a waiter was itself cancelled.
        if self._drain_task is None:
            self._drain_task = asyncio.create_task(self._drain_transcripts())
        await asyncio.shield(self._drain_task)

    async def _drain_transcripts(self) -> None:
        try:
            async with asyncio.timeout(_DRAIN_TIMEOUT_S):
                async with self._lock:
                    self._queue_close_finals()
                    if self._writer is not None:
                        await asyncio.shield(self._writer)
                    await self._settle_playback()
                    while self._accepted:
                        await self._persist(*self._accepted.popleft(), user=True)
        except TimeoutError:
            self.stats.continuity("drain_timeout")
            logger.warning("[realtime-voice] transcript drain deadline reached")
        finally:
            if self._writer is not None and not self._writer.done():
                self._writer.cancel()
                await asyncio.wait({self._writer}, timeout=0.05)
            if self._accepted:
                self.stats.continuity("final_failed", len(self._accepted))
            self._accepted.clear()
            self._segments.clear()
            self._waiting_finals.clear()
            self._pending_playback.clear()

    def _queue_close_finals(self) -> None:
        """Skip missing ASR slots instead of letting them hide later finals."""
        queued = list(self._segments.values())
        seen = set(self._finished)
        for event in self._waiting_finals.values():
            item = event.get("item_id")
            if isinstance(item, str) and item in seen:
                continue
            segment = self._segment_for(event)
            if segment is None:
                segment = self._unannounced_segment(event)
                queued.append(segment)
            if segment.item_id:
                seen.add(segment.item_id)
            if segment.final is None:
                text = event.get("transcript")
                segment.final = (text.strip() if isinstance(text, str) else "", True)
        for segment in queued:
            if not segment.final or not segment.final[1]:
                continue  # Neither ASR drafts nor failed segments are evidence.
            text = segment.final[0]
            if self._accept_segment(segment, text, confirmed=True) and segment.mid_reply:
                self._pending_playback.clear()  # Never promote a cut tail.
            segment.done = True

    @property
    def message_ids(self) -> list[str]:
        """Ids of the transcript rows this call stored, oldest first."""
        return list(self._message_ids)

    @property
    def transcript_pairs(self) -> list[dict]:
        """Collected user/assistant transcript pairs for diagnostics."""
        return list(self._transcript_pairs)

    @property
    def stats_summary(self) -> dict:
        """This call's diagnostics, for the realtime_call_sessions row."""
        return self.stats.summary(
            turns=self._turn, speech_turns=self._speech_turns, echo_dropped=self._echo_dropped,
            memory_skipped=self._memory_skipped, mic=self._mic.as_dict(), usage=dict(self._usage),
        )

    @property
    def mic_summary(self) -> str:
        """One log line: how much microphone audio arrived and how loud."""
        return (
            f"{self._mic.summary()} speech_turns={self._speech_turns}"
            f" echo_dropped={self._echo_dropped} memory_skipped={self._memory_skipped}"
        )

    @property
    def usage(self) -> dict[str, int]:
        """Token usage the provider reported for this call, per modality."""
        return dict(self._usage)

    # ------------------------------------------------------------------
    # Audio forwarding
    # ------------------------------------------------------------------

    async def _feed_audio(self, pcm: bytes) -> None:
        if self._closed:
            return
        pcm = decode_client_pcm(pcm) or b""
        if not pcm:
            return
        if self._mic_t0 is None:
            self._mic_t0 = time.monotonic()
        if self._mic.add(pcm):
            logger.info("[realtime-voice] mic first 3s %s", self._mic.summary())
        await self._send_provider(append_audio_event(pcm))

    # ------------------------------------------------------------------
    # Client text messages
    # ------------------------------------------------------------------

    async def _feed_client_text(self, text: str) -> None:
        if self._closed:
            return
        payload = parse_client_message(text)
        if payload is None:
            return
        kind = payload["type"]
        if kind == "ping":
            await self._send_client({"type": "pong"})
            return
        if kind == "audio.append":
            pcm = decode_client_pcm(payload.get("audio"))
            if pcm:
                await self._feed_audio(pcm)
            return
        if kind == "interrupt":
            await self._interrupt()
            return
        if kind == "greet":
            await self._greet()
            return

    # ------------------------------------------------------------------
    # Provider event dispatch
    # ------------------------------------------------------------------

    async def _feed_provider_event(self, event: dict) -> None:
        if self._closed or not isinstance(event, dict):
            return
        kind = event.get("type")

        # --- User speech (server VAD + live transcription) ---
        if kind == "input_audio_buffer.speech_started":
            await self._on_speech_started(event)
            return
        if kind == "conversation.item.input_audio_transcription.delta":
            await self._on_transcription_delta(event)
            return
        if kind == "input_audio_buffer.speech_stopped":
            await self._on_speech_stopped(event)
            return
        if kind == _FINAL_EVENT:
            await self._on_user_transcript(event)
            return
        if kind == "conversation.item.input_audio_transcription.failed":
            segment = self._segment_for(event)
            if segment and not segment.done:
                await self._finish_segment(segment, segment.live.strip(), confirmed=False)
            return

        # --- Response lifecycle ---
        if isinstance(kind, str) and kind.startswith("response."):
            response = event.get("response")
            rid = (response.get("id") if isinstance(response, dict) else None) or event.get("response_id")
            if isinstance(rid, str) and rid:
                # Late packets from a cancelled reply must not leak into a
                # new one or close it and corrupt its transcript.
                if rid in self._finished_responses or self._response_id not in (None, rid):
                    return
                self._response_id = rid
        if kind == "response.created":
            # Replies are only ever requested by this bridge; mark defensively.
            self._responding = True
            self._reply_seen = True
            self._reply_progress = time.monotonic()
            if self._cancel_pending:
                self._cancel_pending = False
                await self._send_cancel()
            return
        if kind == "response.audio.delta":
            if isinstance(event.get("item_id"), str):
                self._audio_item_ids.add(event["item_id"])
            await self._on_audio_delta(event.get("delta"))
            return
        if kind == "response.audio_transcript.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta and not self._discarding:
                self._assistant_parts.append(delta)
            return
        if kind == "response.audio_transcript.done":
            transcript = assistant_transcript(event)
            if transcript and not self._discarding:
                self._assistant_parts = [transcript]
            return
        if kind == "response.audio.done":
            if self._pcm_tail:
                self._audio_damaged = True
                self._pcm_tail = b""
            if self._output_active:
                self._output_active = False
                await self._send_client({"type": "audio.done"})
            return
        if kind == "response.function_call_arguments.done":
            if not self._discarding and event.get("call_id"):
                self._ready_calls.append({
                    "call_id": str(event["call_id"]),
                    "name": str(event.get("name") or ""),
                    "arguments": str(event.get("arguments") or ""),
                })
            return
        if kind == "response.done":
            await self._on_response_done(event)
            return

        # --- Items we add for one reply: greeting cue, memory note ---
        if kind == "conversation.item.created":
            await self._on_item_created(event.get("item"))
            return

        if kind == "error":
            await self._on_provider_error(event)
            return

    def _speech_time(self, event: dict) -> float:
        """When the speech began, from the provider's own audio timeline.

        speech_started can arrive over a second after the speech it reports
        (2026-11-06); the client streams in real time, so audio_start_ms
        from the first audio sent places it on the local clock.
        """
        now = time.monotonic()
        start_ms = event.get("audio_start_ms")
        if self._mic_t0 is None or not isinstance(start_ms, (int, float)) or start_ms < 0:
            return now
        at = self._mic_t0 + start_ms / 1000
        # Outside a plausible lag the timeline is not the one assumed here.
        return at if now - _MAX_VAD_LAG_S <= at <= now else now

    def _agent_state(self, at: float | None = None) -> tuple[bool, bool]:
        """(playing, in_tail) at ``at``: generating or playing, or just finished."""
        if self._output_volume == 0:
            return False, False
        now = time.monotonic() if at is None else at
        started = self._playback_started
        playing = bool(started) and started - _VAD_SLACK_S <= now < self._playback_until
        in_tail = not playing and self._playback_until <= now < self._playback_until + _ECHO_TAIL_S
        return playing, in_tail

    def _agent_key(self) -> str:
        # Echo is of what is playing: the reply in progress or the one before.
        last = self._recent_replies[-1] if self._recent_replies else ""
        pending = "".join(p.text for p in self._pending_playback)
        return last + spoken_key(pending + "".join(self._assistant_parts))

    def _echo_reference(self, segment: _Segment) -> str:
        """Pin the audible text before cancellation clears its buffers."""
        if segment.surfaced:
            return segment.echo_key or ""
        if segment.mid_reply:
            current = self._agent_key()
        else:
            current = (spoken_key(self._pending_playback[-1].text) if self._pending_playback
                       else self._recent_replies[-1] if self._recent_replies else "")
        return current or segment.echo_key or ""

    def _unannounced_segment(self, event: dict) -> _Segment:
        # Some providers send a final without VAD. A verbatim match while
        # audio is playing must still be checked for speaker leakage.
        playing, tail = self._agent_state(self._ended_at)
        item = event.get("item_id")
        return _Segment(item if isinstance(item, str) else None, held=playing or tail, mid_reply=playing)

    # ------------------------------------------------------------------
    # User speech: barge-in, echo and backchannel filtering
    # ------------------------------------------------------------------

    def _segment_for(self, event: dict) -> _Segment | None:
        item_id = event.get("item_id")
        return self._segments.get(item_id) if isinstance(item_id, str) else None

    def _user_speaking(self) -> bool:
        return any(seg.surfaced and not seg.done for seg in self._segments.values())

    async def _on_speech_started(self, event: dict) -> None:
        item_id = event.get("item_id") if isinstance(event.get("item_id"), str) else None
        if item_id and (item_id in self._segments or item_id in self._finished):
            return
        playing, in_tail = self._agent_state(self._speech_time(event))
        segment = _Segment(item_id, held=playing or in_tail, mid_reply=playing)
        if not segment.surfaced:
            segment.echo_key = self._echo_reference(segment)
        if item_id:
            self._segments[item_id] = segment
            # Bounds a segment whose speech_stopped never comes, which would
            # otherwise hold every later reply.
            self._watch_segment(segment, after_s=_SEGMENT_MAX_S)
        self._speech_turns += 1
        if segment.surfaced:
            await self._settle_playback()
            if self._responding:
                # The user talks before the reply is audible: stop it.
                await self._barge_in(segment)
            else:
                # A pending reply waits until this segment ends
                # (_maybe_reply): more words join the turn.
                await self._send_client({"type": "speech.started"})
        # Speech over the agent is held: it may be the agent's own voice
        # coming back through the microphone. Live transcription decides.

    async def _on_transcription_delta(self, event: dict) -> None:
        segment = self._segment_for(event)
        if segment is None:
            return
        segment.live = f"{event.get('text') or ''}{event.get('stash') or ''}"
        if segment.surfaced:
            return
        key = spoken_key(segment.live)
        reference = self._echo_reference(segment)
        if (key in _STOP_WORDS and key != reference) or (
            len(key) >= _BARGE_IN_MIN_CHARS and not self._likely_echo(key, reference)
        ):
            await self._barge_in(segment)

    async def _barge_in(self, segment: _Segment) -> None:
        """The user talks over the agent: stop the reply and let them finish."""
        if not segment.surfaced:
            segment.echo_key = self._echo_reference(segment)
        segment.surfaced = True
        if self._responding or self._output_active or self._agent_state()[0] or self._pending_playback:
            self.stats.barge_ins += 1
        # Detach unheard audio now. Deleting it at the provider must not
        # delay stopping the speaker or let teardown promote a cut tail.
        discarded = self._take_playback() if segment.mid_reply else ()
        generating = self._responding
        cancelled = await self._cut_reply() if generating else False
        self._output_active = False
        self._playback_started = self._playback_until = 0.0
        logger.info(
            "[realtime-voice] speech started generating=%s cancelled=%s",
            generating, cancelled,
        )
        await self._send_client({"type": "speech.started"})
        if segment.stopped_at is not None:
            # Some interruptions are only clear from the final transcript.
            await self._send_client({"type": "speech.stopped"})
        for item in discarded:
            await self._delete_item(item, "interrupted playback")

    async def _cut_reply(self) -> bool:
        """Cancel the reply in progress and store what was said before the cut."""
        if self._discarding:
            return False
        self._pcm_tail = b""
        cancelled = False
        if self._responding and not self._reply_seen:
            self._cancel_pending = True
        else:
            cancelled = await self._send_cancel()
        self._discarding = True
        partial = "".join(self._assistant_parts).strip()
        if partial:
            await self._store_assistant(partial, interrupted=True)
        self._assistant_parts = []
        return cancelled

    async def _send_cancel(self) -> bool:
        try:
            await self._send_provider(response_cancel_event())
            return True
        except Exception:  # noqa: BLE001 - a closed socket must not block a user interruption
            logger.warning("[realtime-voice] cancel failed")
            return False

    async def _on_speech_stopped(self, event: dict) -> None:
        segment = self._segment_for(event)
        if segment is None:
            return
        segment.stopped_at = time.monotonic()
        self._watch_segment(segment)
        if not segment.surfaced:
            return
        await self._send_client({"type": "speech.stopped"})
        # Retrieval starts now, from the live transcript; the final one
        # arrives about 0.2 s later and restarts it only if it differs.
        if (segment.echo_key is None and spoken_key(segment.live) and not is_small_talk(segment.live)
                and not _prefer_live_context(spoken_key(segment.live)) and segment.prefetch is None):
            segment.query = segment.live
            segment.prefetch = self._prefetch(segment.live)

    def _watch_segment(self, segment: _Segment, *, after_s: float = 4) -> None:
        """A stopped segment whose transcript never arrives still ends."""
        async def watch() -> None:
            await asyncio.sleep(after_s)
            async with self._lock:
                if (not segment.done and segment.final is None
                        and segment.item_id in self._segments):
                    logger.warning("[realtime-voice] transcript missing; using live text")
                    await self._finish_segment(segment, segment.live.strip(), confirmed=False)

        task = asyncio.create_task(watch())
        self._watchdogs.add(task)
        task.add_done_callback(self._watchdogs.discard)

    async def _on_user_transcript(self, event: dict) -> None:
        transcript = event.get("transcript")
        text = transcript.strip() if isinstance(transcript, str) else ""
        if event.get("item_id") in self._finished:
            return
        segment = self._segment_for(event)
        if segment is None:
            segment = self._unannounced_segment(event)
        await self._finish_segment(segment, text)

    async def _finish_segment(self, segment: _Segment, text: str, *, confirmed: bool = True) -> None:
        """Commit consecutive final transcripts in the order they were spoken."""
        if segment.done or segment.final is not None:
            return
        if not segment.item_id:
            await self._commit_segment(segment, text, confirmed=confirmed)
            return
        segment.final = text, confirmed
        self._segments.setdefault(segment.item_id, segment)
        while self._segments and not self._closed:
            first = next(iter(self._segments.values()))
            if first.final is None:
                if any(s.final is not None for s in self._segments.values()):
                    self._watch_segment(first, after_s=_ASR_REORDER_GRACE_S)
                return
            final, verified = first.final
            await self._commit_segment(first, final, confirmed=verified)

    def _accept_segment(self, segment: _Segment, text: str, *, confirmed: bool) -> bool:
        key = spoken_key(text)
        if not key:
            return False
        # Stopping playback is reversible UX. Only the final ASR can decide
        # who spoke, including when a misleading live prefix caused the cut.
        if segment.echo_key is not None:
            verdict = self._held_verdict(segment, key)
            if verdict != "user":
                if verdict == "echo":
                    self._echo_dropped += 1
                    if confirmed:
                        self.stats.continuity("echo_rejected")
                logger.info("[realtime-voice] %s dropped len=%d", verdict, len(key))
                return False
        if confirmed:
            self.stats.continuity("final_received")
            self._accepted.append((text, segment.stopped_at or segment.arrived))
        return True

    async def _commit_segment(self, segment: _Segment, text: str, *, confirmed: bool) -> None:
        segment.done = True
        if segment.item_id:
            self._segments.pop(segment.item_id, None)
            self._finished.append(segment.item_id)
        key = spoken_key(text)
        # A one-character correction can reverse a fact (去/不去, 周五/周六).
        # Ignore only trailing sentence punctuation, never signs or decimals.
        if segment.prefetch is not None and (
            not confirmed or not key or segment.query.rstrip(" ，。！？,.!?") != text.rstrip(" ，。！？,.!?")
        ):
            segment.prefetch.cancel()
            segment.prefetch = None
        if not self._accept_segment(segment, text, confirmed=confirmed):
            await self._discard_item(segment.item_id)
            if segment.surfaced and segment.echo_key is not None:
                # Retract the provisional interruption so the client leaves
                # its waiting state even if no new response will be generated.
                await self._send_client({"type": "interrupted"})
            await self._settle_playback()
            await self._maybe_reply()
            return
        if not segment.surfaced:
            await self._barge_in(segment)

        await self._settle_playback()
        if self._closed:
            return  # A pending accepted final belongs to the drain.
        if self._tool_search and not self._tool_search.done():
            self._tool_search.cancel()

        logger.info("[realtime-voice] user transcript len=%d", len(text))
        self._user_message_id = None
        self._cancellation_cue = cancellation_cue(text, self._prior_reply) if confirmed else ""
        if confirmed:
            self._prior_reply = ""
            self._observe(
                "user", text, channel="realtime_voice",
                at=datetime.now(UTC) - timedelta(seconds=max(0, time.monotonic() - (segment.stopped_at or segment.arrived))),
            )
        quiet = is_small_talk(text)
        if not quiet or not self._unanswered:
            self._local_turn = _prefer_live_context(key)
            if self._prefetch_task is not None:
                self._prefetch_task.cancel()
            self._prefetch_result = None
            self._prefetch_task = None
            self._prefetch_message_id = None
            if confirmed and not quiet and not self._local_turn:
                self._prefetch_task = segment.prefetch or self._prefetch(text)
        if self._turn_state:
            self._turn_state.start(self._turn + 1, text if confirmed else None, continuation=self._unanswered)
        if confirmed:
            self._user_message_id = await self._persist(*self._accepted.popleft(), user=True)
            if not quiet:
                self._prefetch_message_id = self._user_message_id
        if self._closed:
            return
        self._turn += 1
        self.stats.turn_ended(segment.stopped_at)
        # Small talk after a turn still waiting for its reply keeps that turn's memories.
        self._quiet_turn = not confirmed or (quiet and not self._unanswered)
        if self._quiet_turn:
            self._memory_skipped += 1
        self._unanswered = True
        self._memory_ready = False
        self._reply_task = asyncio.create_task(self._reply_when_ready(self._turn, self._prefetch_task))
        if confirmed and not self._closed:
            await self._send_client({
                "type": "transcript.user",
                "text": text,
                "message_id": self._user_message_id,
            })

    # ASR often alternates between Arabic digits and Chinese numerals. Compare
    # like fields only: a missing detail or a homophone is not a revised plan.
    _ECHO_DIGITS = str.maketrans("零〇一二两三四五六七八九", "001223456789")
    _ECHO_DETAILS = (
        re.compile(r"(?:上|下|本|这)?周[1-7]|今天|明天|后天|今晚|明晚"),
        re.compile(r"[0-9十]{1,3}月[0-9十]{1,3}[日号]"),
        re.compile(r"早上|上午|下午|晚上|中午|凌晨"),
        re.compile(r"[0-9十]{1,3}点半?"),
        re.compile(r"[东南西北正后][门站]|[A-Za-z0-9十]{1,5}号(?:口|线|门)"),
    )
    _ECHO_ACTION = re.compile(r"(不再|不|没(?:有)?|别)?(喜欢|参加|想去|愿意|同意|需要|去|来|带|喝|吃|要|见)")

    @classmethod
    def _likely_echo(cls, key: str, reference: str) -> bool:
        """Allow high-overlap speech only when an audible fact changed."""
        def normalized(text: str) -> str:
            text = text.translate(cls._ECHO_DIGITS).replace("星期", "周").replace("礼拜", "周")
            return text.replace("周日", "周7").replace("周天", "周7")

        heard, said = normalized(key), normalized(reference)
        if heard in said:
            return True
        if _echo_share(heard, said) < _ECHO_MATCH:
            return False
        for pattern in cls._ECHO_DETAILS:
            prior = set(pattern.findall(said))
            if prior and set(pattern.findall(heard)) - prior:
                return False
        actions = {(verb, bool(no)) for no, verb in cls._ECHO_ACTION.findall(said)}
        for no, verb in cls._ECHO_ACTION.findall(heard):
            negative = bool(no)
            if (verb, not negative) in actions and (verb, negative) not in actions:
                return False
        return True

    def _held_verdict(self, segment: _Segment, key: str) -> str:
        """echo, backchannel or user, for speech that began over the agent."""
        reference = self._echo_reference(segment)
        if key == reference:
            return "echo"
        if segment.mid_reply:
            if key in _STOP_WORDS:
                return "user"
            # "周六"/"南门" are corrections. Wait for the final transcript
            # before accepting them and reject exact echo and acknowledgements.
            if is_small_talk(key) or _BACKCHANNEL.fullmatch(key):
                return "backchannel"
            if len(key) < _BARGE_IN_MIN_CHARS:
                if key in reference:
                    return "echo"
                return "user" if len(key) >= 2 or key in {"不", "没", "错"} else "backchannel"
            return "echo" if self._likely_echo(key, reference) else "user"
        # Tail after playback: the reply has finished, so compare with it.
        if not self._likely_echo(key, reference):
            return "user"
        # A short one is echo only if it is how the line ended ("饭呢" after
        # "做晚饭呢"); "吃了" after "你吃了吗" is an answer.
        if len(key) >= _TAIL_ECHO_MIN_CHARS or reference.endswith(key):
            return "echo"
        return "user"

    async def _discard_item(self, item_id: str | None) -> None:
        """Remove a turn that gets no reply, so later replies never see it."""
        await self._delete_item(item_id, "discarded turn")

    async def _delete_item(self, item_id: str | None, what: str) -> None:
        if not item_id:
            return
        if self._responding:
            self._pending_deletes.append((item_id, what))
            return
        try:
            await self._send_provider(item_delete_event(item_id))
        except Exception:  # noqa: BLE001 - provider item deletion is best effort
            logger.warning("[realtime-voice] %s not removed", what)

    async def _flush_deletes(self) -> None:
        pending, self._pending_deletes = self._pending_deletes, []
        for item_id, what in pending:
            await self._delete_item(item_id, what)

    # ------------------------------------------------------------------
    # Replies: memories first, then speak
    # ------------------------------------------------------------------

    async def _reply_when_ready(
        self, turn: int, task: asyncio.Task[MemoryResult | None] | None,
    ) -> None:
        """Wait (bounded) for this turn's retrieval, then ask for the reply."""
        # Catch text sent since the last periodic page without holding the mic
        # lock or serially adding SQL latency to the memory wait.
        deadline = time.monotonic() + self._memory_wait_s
        if self._sync:
            await self.sync_dialogue(force=True)
        if task is not None and not task.done():
            await asyncio.wait({task}, timeout=max(0, deadline - time.monotonic()))
        refresh = None
        if self._turn_state:
            refresh = await self._turn_state.finish(turn, deadline - time.monotonic())
        async with self._lock:
            if self._closed or turn != self._turn:
                return
            if refresh:
                self.stats.continuity(refresh)
            if self._turn_state and self._turn_state.blocked.is_set():
                self._unanswered = False
                return
            if task is not None and task is self._prefetch_task:
                if not task.done():
                    self.stats.continuity("retrieval_late")
                    task.cancel("memory_wait_elapsed")
                elif not task.cancelled():
                    self._prefetch_result = task.result()
            self._memory_ready = True
            await self._maybe_reply()

    async def _maybe_reply(self) -> None:
        if (
            self._closed
            or not self._unanswered
            or not self._memory_ready
            or self._responding
            or self._tool_running
            or self._user_speaking()
        ):
            return
        await self._request_reply()

    async def _request_reply(self, *, with_memories: bool = True) -> None:
        if self._turn_state and self._turn_state.blocked.is_set():
            return
        result, self._prefetch_result = self._filtered(self._prefetch_result), None
        selected: list[str] = []
        if self._slot is not None and with_memories:
            if result and result.entries and not self._quiet_turn:
                self._slot.merge(result.entries, self._turn)
                visible = self._slot.visible_keys
                selected = [e["id"] for e in result.entries if e.get("id") and e["id"] in visible]
            else:
                self._slot.expire(self._turn)
        note = self._reply_note(with_memories=with_memories)
        self._unanswered = False
        self._responding = True
        self._reply_seen = False
        self._pcm_forwarded = False
        self._discarding = False
        self._cancel_pending = False
        if note:
            self._note_text = note
            self._note_id = None
            await self._send_provider(system_note_event(note))
        create = response_create_event()
        self._create_event_id = create["event_id"]
        await self._send_provider(create)
        if self._turn_state and self._turn_state.tone:
            self.stats.continuity("tone_" + self._turn_state.tone)
        self._watch_reply_start(create["event_id"])
        if result and with_memories and not self._quiet_turn and self._slot is not None:
            self._credit_memories(self._prefetch_message_id, selected, result)

    def _credit_memories(self, message_id: str | None, selected: list[str], result: MemoryResult) -> None:
        if message_id and self._record_memory_usage and (selected or result.candidate_ids):
            try:
                self._record_memory_usage(message_id, selected, result.candidate_ids)
            except Exception:  # noqa: BLE001 - optional diagnostics must not block audio
                logger.warning("[realtime-voice] memory usage not recorded")

    def _reply_note(self, *, with_memories: bool = True) -> str:
        """Note for the reply about to be requested; counts the memories as shown.

        The greeting and tool follow-ups carry no memory block but still get
        the time and the voice hint: the 2026-11-09 greeting, sent without a
        note, opened a Monday call with "周末还在加班".
        """
        parts = [self._clock_line() if self._clock_line else ""]
        if self._slot is not None and with_memories:
            show = not self._quiet_turn and not self._local_turn
            parts.append(self._slot.note(with_memories=show))
            self.stats.reply_note(len(self._slot.lines) if show else 0)
            if show:
                self._slot.mark_shown()
        if self._voice_hint:
            parts.append(self._voice_hint())
        if self._turn_state and self._turn_state.note:
            parts.append(self._turn_state.note)
        if self._cancellation_cue:
            parts.append(self._cancellation_cue)
        return "\n\n".join(part for part in parts if part)

    def _watch_reply_start(self, create_id: str) -> None:
        """Bound launch and gaps between PCM packets, even on a busy microphone."""
        async def watch() -> None:
            await asyncio.sleep(_REPLY_START_TIMEOUT_S)
            while True:
                async with self._lock:
                    if self._closed or not self._responding or self._create_event_id != create_id:
                        return
                    if not self._reply_seen:
                        logger.warning("[realtime-voice] reply did not start; released")
                        self._responding = False
                        self._cancel_pending = False
                        await self._flush_deletes()
                        await self._drop_greet_cue()
                        await self._drop_note()
                        await self._maybe_reply()
                        return
                    remaining = _AUDIO_STALL_S - (time.monotonic() - self._reply_progress)
                    if remaining <= 0:
                        # Never replay a partially heard answer. The endpoint
                        # closes the socket and flushes confirmed utterances.
                        self._discarding = True
                        logger.warning("[realtime-voice] provider audio stalled")
                        self.provider_stalled.set()
                        return
                await asyncio.sleep(remaining)

        task = asyncio.create_task(watch())
        self._watchdogs.add(task)
        task.add_done_callback(self._watchdogs.discard)

    # ------------------------------------------------------------------
    # Provider-side items and the end of each reply
    # ------------------------------------------------------------------

    async def _on_item_created(self, item: object) -> None:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            return
        text = _item_text(item)
        if item.get("role") == "user" and text == self._greet_cue and self._greet_cue_sent:
            self._greet_cue_id = item["id"]
        elif item.get("role") == "system" and self._note_text and self._note_id is None:
            # DashScope replaces a client-chosen id but echoes the text as
            # sent (2 of 2, 2026-11-09). Matching on text keeps a late ack of
            # a seeded system item (the earlier-session note) from being
            # taken for this reply's note and deleted in its place.
            if text == self._note_text:
                self._note_id = item["id"]
            else:
                logger.info("[realtime-voice] system item is not this reply's note")

    async def _on_audio_delta(self, delta: object) -> None:
        if self._discarding:
            return
        if delta == "":
            return
        if not isinstance(delta, str):
            self._audio_damaged = True
            return
        try:
            pcm = base64.b64decode(delta, validate=True)
        except (binascii.Error, ValueError):
            self._audio_damaged = True
            self._pcm_tail = b""
            return
        # A WebSocket delta need not end on a PCM16 sample boundary.
        carried = bool(self._pcm_tail)
        if carried:
            pcm = self._pcm_tail + pcm
        self._pcm_tail = pcm[-1:] if len(pcm) % 2 else b""
        if self._pcm_tail:
            pcm = pcm[:-1]
        if not pcm:
            return
        self._reply_progress = time.monotonic()
        if carried or self._pcm_tail or self._output_volume != 50:
            pcm = apply_volume(pcm, self._output_volume)
            delta = base64.b64encode(pcm).decode("ascii")
        if not self._output_active:
            self.stats.first_audio()
            self._output_active = True
            self._audio_seq = 0
            await self._send_client({"type": "response.started"})
        # Generation runs ahead of playback; track when the client will stop
        # playing, so speech in the meantime is checked for echo.
        now = time.monotonic()
        if self._playback_until < now:
            # A new stretch of playback: audible from roughly now (the client
            # buffers briefly first).
            self._playback_started = now
            self._playback_until = now + _CLIENT_LEAD_S
        self._playback_until += len(pcm) / (SAMPLE_RATE * 2)
        self._audio_seq += 1
        await self._send_client({"type": "audio.delta", "seq": self._audio_seq, "audio": delta})
        if not self._pcm_forwarded and pcm.count(0) != len(pcm):
            self._pcm_forwarded = True

    async def _on_response_done(self, event: dict) -> None:
        if self._response_id:
            self._finished_responses.append(self._response_id)
            self._response_id = None
        # A completed transcript alone is not evidence that we sent speech.
        # Never inherit playback from an earlier response or a silent buffer.
        unplayable = self._audio_damaged or bool(self._pcm_tail) or not self._pcm_forwarded
        self._pcm_forwarded = False
        self._audio_damaged = False
        self._pcm_tail = b""
        self._responding = False
        self._output_active = False
        self._cancel_pending = False
        text = assistant_transcript(event) or "".join(self._assistant_parts).strip()
        self._assistant_parts = []
        discarded = self._discarding
        if discarded:
            # The barge-in already stored what was said before the cut.
            self._discarding = False
            text = ""
        response = event.get("response")
        status = response.get("status") if isinstance(response, dict) else None
        cancelled = discarded or status in {"cancelled", "canceled", "failed", "incomplete"}
        interrupted = cancelled or bool(text and unplayable)
        self._record_usage(response)
        item_ids, self._audio_item_ids = self._audio_item_ids, set()
        for item in (response.get("output") or []) if isinstance(response, dict) else []:
            if (isinstance(item, dict) and item.get("type") == "message"
                    and item.get("role") == "assistant" and isinstance(item.get("id"), str)):
                item_ids.add(item["id"])
        # Record the completed response before the first cancellable socket
        # operation, so close can settle it against the disconnect timestamp.
        if text and not interrupted:
            self._pending_playback.append(_PendingPlayback(
                text, self._user_message_id, tuple(item_ids), self._playback_until,
                bool(self._turn and not self._quiet_turn and not is_small_talk(text)),
            ))
        await self._flush_deletes()
        await self._drop_greet_cue()
        await self._drop_note()
        if interrupted:
            for item_id in item_ids:
                await self._delete_item(item_id, "interrupted response")
        if text:
            if interrupted:
                await self._store_assistant(text, interrupted=True)
            else:
                await self._settle_playback()
                if self._pending_playback and not self._closed:
                    self._watch_playback(self._playback_until)
            if not self._closed:
                await self._send_client({
                    "type": "transcript.assistant",
                    "text": text,
                    "interrupted": interrupted,
                })
        if self._closed:
            return
        await self._send_client({"type": "response.done", "interrupted": interrupted})
        calls, self._ready_calls = self._ready_calls, []
        # A successful tool request can be silent, even if the provider attached
        # a text-only preamble. Only the unheard preamble is discarded.
        if calls and not cancelled:
            self._tool_running = True
            self._tool_task = asyncio.create_task(self._run_tools(calls, self._turn, self._user_message_id))
            return
        # A turn that arrived while this reply was going gets its own now.
        await self._maybe_reply()

    def _watch_playback(self, until: float) -> None:
        """A response.done can precede the last audible sample by seconds."""
        async def watch() -> None:
            await asyncio.sleep(max(0, until - time.monotonic()))
            async with self._lock:
                if not self._closed:
                    await self._settle_playback()

        task = asyncio.create_task(watch())
        self._watchdogs.add(task)
        task.add_done_callback(self._watchdogs.discard)

    async def _settle_playback(self) -> None:
        # A held segment might be an interruption. Its final verdict calls
        # this again, so do not commit a line while that verdict is pending.
        if any(s.mid_reply and not s.surfaced and not s.done for s in self._segments.values()):
            return
        now = self._ended_at if self._ended_at is not None else time.monotonic()
        while self._pending_playback and self._pending_playback[0].until <= now:
            played = self._pending_playback.popleft()
            await self._store_assistant(played.text, interrupted=False, reply_to=played.reply_to, at=played.until)
            await self._guard_repeat(played.text)
            if played.use_as_topic:
                self._last_assistant_text = played.text
                self._prior_reply = played.text[-160:]

    def _take_playback(self) -> tuple[str, ...]:
        # Cancelled audio must also leave the provider conversation. Otherwise
        # it can refer to a fact the user never heard after an interruption.
        pending, self._pending_playback = self._pending_playback, deque()
        return tuple(item for cut in pending for item in cut.item_ids)

    async def _persist(self, text: str, at: float, *, user: bool, reply_to: str | None = None) -> str | None:
        """Give the serial writer to close if its pump is cancelled mid-INSERT.

        The task owns the receipt too. A cancellation after the database
        committed must never cause a second insert or lose the message ID.
        """
        async def write() -> str | None:
            message_id = None
            try:
                if self._sync is not None:
                    # A late final belongs before the text typed after hangup.
                    # Derive wall time from the server observation, never a client clock.
                    lag = min(_SEGMENT_MAX_S, max(0, time.monotonic() - at)) if at else 0
                    spoken = datetime.now(UTC) - timedelta(seconds=lag)
                    previous = self._sync.spoken_at
                    self._sync.spoken_at = max(spoken, previous + timedelta(milliseconds=1)) if previous else spoken
                if user:
                    message_id = await self._save_user_line(text)
                else:
                    message_id = await self._save_assistant_line(text, reply_to, False)
            except Exception:  # noqa: BLE001 - count failed writes without exposing transcript data
                logger.warning("[realtime-voice] %s transcript not stored", "user" if user else "assistant")
            finally:
                if not message_id:
                    self.stats.continuity("final_failed" if user else "assistant_failed")
            self._collect_transcript("user" if user else "assistant", text)
            if message_id:
                self._remember_id(message_id)
                self.stats.continuity("final_saved" if user else "assistant_saved")
                if user and self._closed:
                    self.stats.continuity("final_drained")
            return message_id

        self._writer = asyncio.create_task(write())
        return await asyncio.shield(self._writer)

    async def _store_assistant(
        self, text: str, *, interrupted: bool, reply_to: str | None = None, at: float = 0,
    ) -> None:
        logger.info(
            "[realtime-voice] assistant transcript len=%d interrupted=%s",
            len(text), interrupted,
        )
        if not interrupted:
            await self._persist(text, at, user=False, reply_to=reply_to)
            return
        try:
            await self._save_assistant_line(text, self._user_message_id, True)
            self._collect_transcript("assistant", text, interrupted=True)
        except Exception:  # noqa: BLE001 - interrupted content is never memory evidence
            logger.warning("[realtime-voice] assistant transcript not stored")

    async def _drop_note(self) -> None:
        note_id, self._note_id, self._note_text = self._note_id, None, None
        await self._delete_item(note_id, "memory note")

    def _record_usage(self, response: object) -> None:
        usage = response.get("usage") if isinstance(response, dict) else None
        if not isinstance(usage, dict):
            return
        for key, value in split_usage(usage).items():
            self._usage[key] += value
        self._usage["responses"] += 1

    # ------------------------------------------------------------------
    # recall_memory tool
    # ------------------------------------------------------------------

    async def _run_tools(self, calls: list[dict], turn: int, message_id: str | None) -> None:
        """Answer each tool call, then ask for the follow-up reply."""
        outputs: list[tuple[str, str, MemoryResult | None]] = []
        self.stats.tool_calls += len(calls)
        for call in calls:
            call_id = call["call_id"]
            logger.info("[realtime-voice] tool_call name=%s call_id=%s", call["name"], call_id[:16])
            if call["name"] != "recall_memory":
                outputs.append((call_id, json.dumps({"error": "未知工具"}, ensure_ascii=False), None))
                continue
            query = ""
            try:
                args = json.loads(call["arguments"]) if call["arguments"] else {}
                query = str(args.get("query") or "") if isinstance(args, dict) else ""
            except (json.JSONDecodeError, TypeError):
                pass
            # The tool can ask about a different fact, even on the same
            # turn. An unrelated live-transcript result is never an answer.
            result = None
            if query.strip() and turn == self._turn:
                self._tool_search = asyncio.create_task(self._search(query[:500], None))
                try:
                    result = self._filtered(await self._tool_search)
                except asyncio.CancelledError:
                    owner = asyncio.current_task()
                    if self._closed or (owner is not None and owner.cancelling()):
                        raise
                    # A newer turn no longer needs this lookup. Still close
                    # the provider's outstanding function call below.
                finally:
                    self._tool_search = None
            output = format_turn_memories(
                [entry["line"] for entry in result.entries] if result else [], char_budget=1600,
            ) or "没有找到相关记忆。"
            outputs.append((call_id, output, result))
        # A phone edit may land while recall_memory runs. Close the tool
        # before appending the text; never credit an already obsolete result.
        sync = self._sync
        page = []
        if sync:
            async with sync.guard:
                page = await sync.poll(self.stats, force=True)
        async with self._lock:
            self._tool_running = False
            if self._closed:
                return
            newer_voice = turn != self._turn or self._user_speaking() or self._unanswered
            superseded = newer_voice or any(
                row["role"] == "user" and spoken_row(row) is not None for row in page
            )
            for call_id, output, result in outputs:
                if superseded:
                    output = "用户已经继续说话，请以最新话题为准。"
                await self._send_provider(function_call_output_event(call_id=call_id, output=output))
                if result and not superseded:
                    selected = [e["id"] for e in result.entries if e.get("id") and e["line"] in output]
                    self._credit_memories(message_id, selected, result)
            if sync and not newer_voice:
                await self._apply_page(sync, page)
            if self._unanswered:
                # The user moved on; their new turn gets the reply, with the
                # tool output already in context.
                await self._maybe_reply()
            elif not self._user_speaking() and not self._responding:
                await self._request_reply(with_memories=False)

    def _prefetch(self, query: str) -> asyncio.Task[MemoryResult | None]:
        """Speculative results are private to a segment until the final ASR agrees."""
        return asyncio.create_task(self._search(query, self._last_assistant_text or None))

    async def _search(self, query: str, previous: str | None) -> MemoryResult | None:
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(
                self._retrieve_memories(query, previous), timeout=self._retrieval_timeout_s,
            )
            self.stats.retrieval(time.monotonic() - started)
            return result if isinstance(result, MemoryResult) else MemoryResult(result or [], [])
        except TimeoutError:
            self.stats.retrieval(time.monotonic() - started, timed_out=True)
            logger.info("[realtime-voice] memory retrieval timed out")
        except asyncio.CancelledError as exc:
            if exc.args == ("memory_wait_elapsed",):
                self.stats.retrieval(time.monotonic() - started, timed_out=True)
            raise
        except Exception:  # noqa: BLE001 - keep the call open if optional retrieval fails
            logger.warning("[realtime-voice] memory retrieval failed")
        return None

    async def _guard_repeat(self, text: str) -> None:
        """Name a repeated line in the next reply's note so it is avoided.

        The repeat itself is already spoken; this keeps it from a third time.
        """
        key = spoken_key(text)
        repeated = len(key) >= _REPEAT_MIN_CHARS and any(
            SequenceMatcher(None, key, earlier).ratio() >= _REPEAT_RATIO
            for earlier in (*self._recent_replies, *self._earlier_replies)
        )
        self._recent_replies.append(key)
        if repeated:
            self.stats.repeats += 1
        if repeated and self._slot is not None and self._slot.avoid(text):
            logger.info("[realtime-voice] repeat detected len=%d turn=%d", len(text), self._turn)

    # ------------------------------------------------------------------
    # Client-initiated actions
    # ------------------------------------------------------------------

    async def _interrupt(self) -> None:
        """Client requests interruption."""
        if self._responding or self._output_active or self._agent_state()[0]:
            self.stats.client_interrupts += 1
            discarded = self._take_playback()
            if self._responding:
                await self._cut_reply()
            self._output_active = False
            self._playback_started = self._playback_until = 0.0
            await self._send_client({"type": "interrupted"})
            for item in discarded:
                await self._delete_item(item, "interrupted playback")

    async def _greet(self) -> None:
        """Client requests an opening greeting: the agent speaks first."""
        if (self._responding or self._output_active or self._greet_cue_sent
                or self._unanswered or self._turn or self._user_speaking()):
            return
        self._greet_cue_sent = True
        await self._send_provider(history_item_event(item_id="greet_cue", role="user", text=self._greet_cue))
        await self._request_reply(with_memories=False)

    async def _drop_greet_cue(self) -> None:
        cue_id, self._greet_cue_id = self._greet_cue_id, None
        await self._delete_item(cue_id, "greeting cue")

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    async def _on_provider_error(self, event: dict) -> None:
        error = event.get("error")
        message = ""
        if isinstance(error, dict):
            raw = error.get("message")
            if isinstance(raw, str):
                message = raw[:180]
        # Never releases the pending reply: most errors carry no event_id,
        # and a rejected cancel looks like any other. Freeing the reply here
        # deleted its note mid-generation and DashScope closed the call
        # (2026-11-07). _watch_reply_start covers a reply that never starts.
        logger.warning("[realtime-voice] provider error: %s", message or "unknown")
        await self._send_client({
            "type": "warning",
            "message": message or "语音服务返回了一个错误",
        })

    # ------------------------------------------------------------------
    # Transcript collection
    # ------------------------------------------------------------------

    def _remember_id(self, message_id: str | None) -> None:
        if message_id:
            self._message_ids.append(message_id)

    def _collect_transcript(self, role: str, text: str, *, interrupted: bool = False) -> None:
        """Record a transcript pair and its interruption status."""
        self._transcript_pairs.append({
            "role": role,
            "text": text,
            "interrupted": interrupted,
            "ts": time.time(),
        })


def _item_text(item: dict) -> str:
    parts = item.get("content")
    if not isinstance(parts, list):
        return ""
    for part in parts:
        if not isinstance(part, dict):
            continue
        for key in ("text", "transcript"):
            value = part.get(key)
            if isinstance(value, str) and value:
                return value
    return ""


class _MicMeter:
    """Byte count and level of the client's PCM16, sampled every 8th sample.

    A call where the provider never reports speech is either missing audio
    (bytes=0) or too quiet for server VAD (low peak_dbfs); this tells which.
    """

    _STRIDE = 8
    _FIRST_REPORT_BYTES = SAMPLE_RATE * 2 * 3

    def __init__(self) -> None:
        self.bytes = 0
        self.chunks = 0
        self._peak = 0
        self._sum_squares = 0
        self._samples = 0
        self._reported = False

    def add(self, pcm: bytes) -> bool:
        """Count a chunk. True once, when the first 3 s have arrived."""
        self.bytes += len(pcm)
        self.chunks += 1
        samples = array("h")
        samples.frombytes(pcm)
        picked = samples[:: self._STRIDE]
        if picked:
            self._peak = max(self._peak, max(map(abs, picked)))
            self._sum_squares += sum(value * value for value in picked)
            self._samples += len(picked)
        if not self._reported and self.bytes >= self._FIRST_REPORT_BYTES:
            self._reported = True
            return True
        return False

    def as_dict(self) -> dict:
        """Same numbers as summary(), for the per-call stats row; dBFS null when silent."""
        rms = math.sqrt(self._sum_squares / self._samples) if self._samples else 0.0
        return {"seconds": round(self.bytes / (SAMPLE_RATE * 2), 1), "chunks": self.chunks,
                "peak_dbfs": _dbfs_value(self._peak), "rms_dbfs": _dbfs_value(rms)}

    def summary(self) -> str:
        seconds = self.bytes / (SAMPLE_RATE * 2)
        rms = math.sqrt(self._sum_squares / self._samples) if self._samples else 0.0
        return (
            f"bytes={self.bytes} chunks={self.chunks} seconds={seconds:.1f} "
            f"peak_dbfs={_dbfs(self._peak)} rms_dbfs={_dbfs(rms)}"
        )


def _dbfs_value(value: float) -> float | None:
    return round(20 * math.log10(value / 32768), 1) if value > 0 else None


def _dbfs(value: float) -> str:
    if value <= 0:
        return "-inf"
    return f"{20 * math.log10(value / 32768):.1f}"
