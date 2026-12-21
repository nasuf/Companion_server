"""Store voice transcripts on the same conversation as text chat.

Rows are marked hiddenFromTimeline: the call is heard, not read, so the chat
history never lists them, while memory extraction and chat context still do.

Transcripts are persisted immediately. Longer calls checkpoint groups of
completed exchanges in the background and flush the tail at hang-up via
the standard text-chat watermark pipeline (_bg_memory_pipeline). This avoids:
  1. Duplicate extraction (text-chat pipeline would re-extract voice rows)
  2. Context-free extraction (single utterances lack conversation context)
  3. Blocking playback with LLM calls
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from app.config import settings
from app.db import db
from app.services.chat.live_dialogue import clip_dialogue
from app.services.memory.recording.outcomes import (
    CheckpointAttempt,
    active_checkpoint,
    observe_checkpoint,
)
from app.services.runtime.execution_scope import ExecutionScopeExpired
from app.services.runtime.tasks import fire_background
from prisma import Json

if TYPE_CHECKING:
    from app.services.realtime_voice.call_stats import CallStats

logger = logging.getLogger(__name__)


def schedule_user_present(conversation_id: str) -> None:
    fire_background(_mark_present(conversation_id))


_CHECK_TRANSCRIPT = """
SELECT c.id
FROM conversations c
JOIN users u ON u.id = c.user_id AND u.status = 'active' AND u.archived_at IS NULL
  AND u.deletion_requested_at IS NULL AND u.deletion_due_at IS NULL
JOIN ai_agents a ON a.id = c.agent_id AND a.user_id = c.user_id
  AND a.status = 'active' AND a.archived_at IS NULL
WHERE c.id = $1 AND c.user_id = $2 AND c.agent_id = $3
  AND c.workspace_id IS NOT DISTINCT FROM $4::text
  AND c.execution_generation = $5 AND NOT c.is_deleted AND c.archived_at IS NULL
  AND (c.workspace_id IS NULL OR EXISTS (
      SELECT 1 FROM chat_workspaces w
      WHERE w.id = c.workspace_id AND w.user_id = c.user_id AND w.agent_id = c.agent_id
        AND w.status = 'active' AND w.archived_at IS NULL FOR SHARE OF w))
  AND ($6::text IS NULL OR EXISTS (
      SELECT 1 FROM messages m WHERE m.id = $6 AND m.conversation_id = c.id
        AND m.role = 'user' FOR SHARE OF m))
FOR SHARE OF c,u,a
"""


async def _insert_transcript(
    *, conversation_id: str, user_id: str, workspace_id: str | None, agent_id: str | None,
    conversation_generation: str | None, role: str, content: str, metadata: dict,
    spoken_at: datetime | None,
) -> str:
    """Fence an in-flight final against account/agent deletion and conversation reuse."""
    data = {
        "conversation": {"connect": {"id": conversation_id}},
        "role": role,
        "content": clip_dialogue(content, 4000),
        "metadata": Json(metadata),
        "hiddenFromTimeline": True,
        **({"createdAt": spoken_at} if spoken_at else {}),
    }
    # Older standalone fixtures have no call binding. A live session must
    # present the server's original identities, never reload a newer generation.
    if agent_id is None and conversation_generation is None and not settings.is_production():
        return (await db.message.create(data=data)).id
    if not agent_id or not conversation_generation:
        raise ExecutionScopeExpired()

    # End-to-end bound stays below the bridge's whole-call drain deadline.
    # Never retain these locks while waiting on ASR, playback, Redis or a model.
    async with asyncio.timeout(1.0):
        async with db.tx(max_wait=timedelta(milliseconds=250), timeout=timedelta(milliseconds=700)) as tx:
            await tx.execute_raw("SET LOCAL lock_timeout = '250ms'")
            current = await tx.query_raw(
                _CHECK_TRANSCRIPT, conversation_id, user_id, agent_id, workspace_id,
                conversation_generation, metadata.get("reply_to"),
            )
            if not current:
                raise ExecutionScopeExpired()
            return (await tx.message.create(data=data)).id


async def save_user_transcript(
    *,
    conversation_id: str,
    user_id: str,
    workspace_id: str | None,
    model: str,
    text: str,
    spoken_at: datetime | None = None,
    conversation_generation: str | None = None,
    agent_id: str | None = None,
) -> str | None:
    """Persist a user utterance. No memory extraction here."""
    content = " ".join(text.split())
    if not content:
        return None
    message_id = await _insert_transcript(
        conversation_id=conversation_id, user_id=user_id, workspace_id=workspace_id,
        agent_id=agent_id, conversation_generation=conversation_generation,
        role="user", content=content, metadata=_metadata(model), spoken_at=spoken_at,
    )
    fire_background(_mark_present(conversation_id))
    return message_id


async def save_assistant_transcript(
    *,
    conversation_id: str,
    user_id: str,
    workspace_id: str | None,
    model: str,
    text: str,
    spoken_at: datetime | None = None,
    conversation_generation: str | None = None,
    agent_id: str | None = None,
    user_message_id: str | None,
    interrupted: bool,
) -> str | None:
    """Persist an assistant utterance. No memory extraction here."""
    content = " ".join(text.split())
    if not content or interrupted:
        # The server cannot tell how much of a partially played utterance the
        # listener heard. Never turn the unplayed tail into a persona fact.
        return None
    metadata = _metadata(model)
    if user_message_id:
        metadata["reply_to"] = user_message_id
    return await _insert_transcript(
        conversation_id=conversation_id, user_id=user_id, workspace_id=workspace_id,
        agent_id=agent_id, conversation_generation=conversation_generation,
        role="assistant", content=content, metadata=metadata, spoken_at=spoken_at,
    )


# One extraction run reads at most 30 new rows per side, and a source batch
# may name at most 100 rows. 60 ids keep both sides near one run's page.
_EXTRACTION_BATCH = 60
# A 28-minute call stores ~200 rows; leave room for a text backlog before it.
_MAX_EXTRACTION_ROUNDS = 12
_CHECKPOINT_DELAY_S = 45.0
_CHECKPOINT_USER_LINES = 3
_RETRY_DELAYS_S = (1.0, 4.0, 12.0)
_FINAL_RETRY_DELAYS_S = (1.0, 4.0)
_ATTEMPT_TIMEOUT_S = 120.0


class CallMemoryBuffer:
    """One serial consumer per call. Keep IDs, never copies of utterances.

    Only confirmed transcript writes enter the buffer. Ordinary dialogue is
    available to the ongoing Omni session immediately; this worker handles
    longer-term storage without blocking the next reply.
    """

    def __init__(self, *, user_id: str, workspace_id: str | None,
                 conversation_id: str, agent_id: str,
                 conversation_generation: str | None = None) -> None:
        self._conversation_generation = conversation_generation
        self._scope = {"user_id": user_id, "workspace_id": workspace_id,
                       "conversation_id": conversation_id, "agent_id": agent_id}
        self._pending: list[str] = []
        self._worker: asyncio.Task | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._user_lines = 0
        self.stats: CallStats | None = None
        self._closing = asyncio.Event()
        self._seen: set[str] = set()
        self._cooldown = False
        self._retry_pending = False
        self._flush_requested = False

    def record(self, message_id: str | None, *, user: bool) -> None:
        if not message_id or self._closing.is_set() or message_id in self._seen:
            return
        self._seen.add(message_id)
        self._pending.append(message_id)
        self._user_lines += int(user)
        if (user or self._cooldown) and self._timer is None:
            self._timer = asyncio.get_running_loop().call_later(_CHECKPOINT_DELAY_S, self._checkpoint)
        # After a burst of failed retries, more traffic gets a new scheduled
        # checkpoint rather than retrying once per utterance during an outage.
        if not self._cooldown and ((not user and self._user_lines >= _CHECKPOINT_USER_LINES)
                                  or len(self._pending) >= _EXTRACTION_BATCH):
            self._checkpoint()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _checkpoint(self) -> None:
        self._cancel_timer()
        self._cooldown = False
        self._flush_requested = True
        if self._pending and (self._worker is None or self._worker.done()):
            self._worker = fire_background(self._drain())

    def _count(self, key: str, count: int = 1) -> None:
        if self.stats is not None:
            self.stats.continuity(key, count)

    async def _attempt(self, batch: list[str]) -> tuple[bool, CheckpointAttempt]:
        self._count("extraction_started")
        done = False
        with observe_checkpoint(conversation_generation=self._conversation_generation,
                                agent_id=self._scope["agent_id"]) as attempt:
            try:
                async with asyncio.timeout(_ATTEMPT_TIMEOUT_S):
                    done = await _run_extraction(**self._scope, message_ids=batch)
            except Exception as exc:  # noqa: BLE001 - keep the source IDs for bounded retry
                logger.warning("[realtime-voice] checkpoint failed (%s)", type(exc).__name__)
            finally:
                self._count("extraction_ok" if done else "extraction_failed")
                self._count("extraction_noise", attempt.skipped)
        return done, attempt

    async def _drain(self) -> None:
        delay_index = 0
        try:
            while self._pending and (self._flush_requested or self._closing.is_set()):
                final = self._closing.is_set()
                # Hold source IDs until success. New writes append to this same
                # queue while the model runs; another worker never overtakes it.
                initial_count = len(self._pending)
                batch = self._pending[:_EXTRACTION_BATCH]
                self._flush_requested = initial_count > len(batch)
                self._user_lines = 0
                self._cancel_timer()
                if self._retry_pending:
                    self._count("extraction_retries")
                ok, attempt = await self._attempt(batch)
                if attempt.disabled:
                    self._count("extraction_disabled")
                if ok or attempt.permanent:
                    # A disabled prompt, invalid scope or deleted source cannot
                    # be repaired by hammering the provider. No cursor is moved
                    # here. Completed facts are protected by the SQL ledger.
                    del self._pending[:len(batch)]
                    delay_index = 0
                    self._retry_pending = False
                    continue

                self._retry_pending = self._flush_requested = True
                delays = _FINAL_RETRY_DELAYS_S if final else _RETRY_DELAYS_S
                if attempt.round_limit or delay_index >= len(delays):
                    self._count("extraction_exhausted")
                if not final and self._closing.is_set():
                    # Keep a separate final budget and bypass the first wait.
                    delay_index = 0
                    continue
                if delay_index >= len(delays):
                    self._cooldown = True
                    self._cancel_timer()
                    if not final and len(self._pending) > initial_count:
                        # A new utterance arrived during the last attempt.
                        # Existing overflow alone must not cause a retry loop.
                        self._timer = asyncio.get_running_loop().call_later(_CHECKPOINT_DELAY_S, self._checkpoint)
                    return
                delay = delays[delay_index]
                delay_index += 1
                if final:
                    await asyncio.sleep(delay)
                else:
                    try:
                        await asyncio.wait_for(self._closing.wait(), delay)
                    except TimeoutError:
                        pass
                    if self._closing.is_set():
                        delay_index = 0
        finally:
            if self._closing.is_set() and self.stats is not None:
                self.stats.extraction_done()

    def finish(self) -> None:
        if self._closing.is_set():
            return
        self._closing.set()
        self._checkpoint()
        if self.stats is not None and (self._worker is None or self._worker.done()):
            self.stats.extraction_done()


def _metadata(model: str) -> dict:
    return {
        "channel": "realtime_voice",
        "provider": "dashscope",
        "model": model,
    }


async def _mark_present(conversation_id: str) -> None:
    try:
        from app.services.proactive.state import mark_user_replied_for_conversation
        await mark_user_replied_for_conversation(conversation_id)
    except Exception as exc:  # noqa: BLE001 - presence is independent from transcript persistence
        logger.warning("[realtime-voice] presence update failed (%s)", type(exc).__name__)


async def _run_extraction(
    *,
    user_id: str,
    workspace_id: str | None,
    conversation_id: str,
    agent_id: str | None,
    message_ids: list[str],
) -> bool:
    """Extract the call in chronological batches until both sides catch up.

    Each run advances the per-side watermark by one bounded page, so a long
    call needs several runs. A batch's ids are the run's identified sources
    and context; once batches run out, the last one is reused while a side
    still reports more backlog (rows saved before the call).
    """
    from app.services.chat.post_process import _bg_memory_pipeline
    from app.services.llm.usage_tracker import usage_session

    attempt = active_checkpoint() or CheckpointAttempt()
    batches = [
        message_ids[i:i + _EXTRACTION_BATCH]
        for i in range(0, len(message_ids), _EXTRACTION_BATCH)
    ]
    stored = 0
    rounds = 0
    outcome = "completed"
    logger.info(
        "[realtime-voice] transcript extraction conv=%s rows=%d",
        conversation_id[:8], len(message_ids),
    )
    try:
        async with usage_session(
            scope="post_process", conversation_id=conversation_id,
            agent_id=agent_id, user_id=user_id,
        ):
            while rounds < _MAX_EXTRACTION_ROUNDS:
                batch = batches[min(rounds, len(batches) - 1)]
                rounds += 1
                results = await _bg_memory_pipeline(
                    user_id,
                    [],
                    conversation_id=conversation_id,
                    workspace_id=workspace_id,
                    source_message_ids=batch,
                )
                if len(results) != 2 or {r.side for r in results} != {"user", "ai"}:
                    outcome = "incomplete"
                    break
                stored += sum(r.memory_count or 0 for r in results)
                errors = [r for r in results if r.status in {"failed", "disabled"}]
                if errors:
                    attempt.disabled = any(r.status == "disabled" for r in errors)
                    attempt.permanent = all(r.status == "disabled" or r.reason in {
                        "scope_invalid", "source_identity_invalid", "source_invalid", "source_batch_limit",
                    } for r in errors)
                    outcome = ",".join(f"{r.side}:{r.reason}" for r in errors)
                    break
                if rounds >= len(batches) and not any(r.has_more for r in results):
                    break
            else:
                attempt.round_limit = True
                outcome = "round_limit"
    except Exception as exc:  # noqa: BLE001 - classify failure without recording provider output
        outcome = f"error:{type(exc).__name__}"
        logger.warning("[realtime-voice] transcript extraction failed (%s)", type(exc).__name__)
    logger.log(
        logging.INFO if outcome == "completed" else logging.WARNING,
        "[realtime-voice] transcript extraction %s conv=%s rounds=%d memories=%d",
        outcome, conversation_id[:8], rounds, stored,
    )
    return outcome == "completed"
