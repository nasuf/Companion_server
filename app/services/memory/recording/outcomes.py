"""Explicit observations of memory processing, never retry receipts."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class MemorySideOutcome:
    side: Literal["user", "ai"]
    status: Literal["completed", "no_new_messages", "excluded", "failed", "disabled"]
    reason: str
    # Returned memory IDs include updates; None means the count is unknown,
    # notably when a multi-memory write failed after a partial commit.
    memory_count: int | None = None
    progress: Literal["advanced", "unchanged", "not_applicable", "unknown"] = "unchanged"
    source_count: int | None = None
    source_binding: Literal["persisted_messages", "unlinked_input", "unknown"] = "unknown"
    cursor_kind: str = "unknown"
    inspected_count: int | None = None
    has_more: bool | None = None
    # Successfully returned writes before failure, including updates. This is
    # only a lower bound; memory_count remains unknown for a partial batch.
    confirmed_write_count: int | None = None


class MemoryProgressError(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass
class CheckpointAttempt:
    """In-process observations shared only by the two sides of this checkpoint."""
    # Trusted SQL identities bound at call start, never part of a diagnostic.
    conversation_generation: str | None = field(default=None, repr=False)
    agent_id: str | None = field(default=None, repr=False)
    skipped: int = 0
    disabled: bool = False
    permanent: bool = False
    round_limit: bool = False


_attempt: ContextVar[CheckpointAttempt | None] = ContextVar("memory_checkpoint", default=None)


@contextmanager
def observe_checkpoint(*, conversation_generation: str | None = None,
                       agent_id: str | None = None) -> Iterator[CheckpointAttempt]:
    attempt = CheckpointAttempt(conversation_generation=conversation_generation, agent_id=agent_id)
    token = _attempt.set(attempt)
    try:
        yield attempt
    finally:
        _attempt.reset(token)


def active_checkpoint() -> CheckpointAttempt | None:
    return _attempt.get()


def checkpoint_matches(generation: str | None, agent_id: str | None) -> bool:
    attempt = active_checkpoint()
    return (attempt is None or attempt.conversation_generation is None
            or (attempt.conversation_generation == generation and attempt.agent_id == agent_id))
