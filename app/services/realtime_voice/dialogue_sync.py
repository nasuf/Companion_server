"""Per-call incremental SQL reader. No session data or raw media on pub/sub."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from datetime import UTC, datetime, timedelta

from app.db import db
from app.services.chat.live_dialogue import LiveDialogue, author_words, clip_dialogue
from app.services.chat.message_utils import is_offering_received_notice, message_field
from app.services.memory.recording.chat_sources import interrupted_voice_reply
from app.services.time_domain.timestamps import parse_time


def spoken_row(row) -> dict | None:
    """Single selection rule for initial history, redial and live chat changes."""
    role = message_field(row, "role")
    meta = message_field(row, "metadata")
    meta = meta if isinstance(meta, dict) else {}
    channel = meta.get("channel")
    if (
        role not in {"user", "assistant"}
        or interrupted_voice_reply(role, meta)
        or meta.get("component_card")
        or is_offering_received_notice(meta)
        or meta.get("human_takeover")
        or meta.get("memory_confirmation")
        or (message_field(row, "hiddenFromTimeline") and channel != "realtime_voice")
    ):
        return None
    content = author_words(row)
    if role == "user":
        attachments = meta.get("attachments")
        for item in attachments[:4] if isinstance(attachments, list) else []:
            if not isinstance(item, dict):
                continue
            if item.get("kind") == "image" and item.get("vision_summary"):
                content += " [分享的图片：" + clip_dialogue(str(item["vision_summary"]), 180) + "]"
        link = meta.get("link_card")
        if isinstance(link, dict) and link.get("title"):
            content += " [分享的链接标题：" + str(link["title"])[:100] + "]"
    if not content.strip():
        return None
    return {
        "id": message_field(row, "id"),
        "role": role,
        "content": content,
        "createdAt": message_field(row, "createdAt"),
        "channel": channel,
        **({"evidence_text": author_words(row)} if meta.get("attachments") or meta.get("link_card") else {}),
    }


# Cursor lives in this call only. Order by the complete key even when an
# aggregated reply has multiple rows at the same timestamp. Read committed
# messages from all workers; no voice transcript is ever looped back as text.
_CHANGES = """
SELECT m.id, m.role, m.content, m.metadata, m.created_at AS "createdAt"
FROM messages m
JOIN conversations c ON c.id=m.conversation_id
JOIN users u ON u.id=c.user_id AND u.status='active' AND u.archived_at IS NULL
  AND u.deletion_requested_at IS NULL AND u.deletion_due_at IS NULL
JOIN ai_agents a ON a.id=c.agent_id AND a.user_id=c.user_id AND a.status='active' AND a.archived_at IS NULL
LEFT JOIN chat_workspaces w ON w.id=c.workspace_id AND w.user_id=c.user_id AND w.agent_id=a.id
WHERE c.id=$1 AND c.user_id=$2 AND c.agent_id=$3 AND NOT c.is_deleted AND c.archived_at IS NULL
  AND c.workspace_id IS NOT DISTINCT FROM $4::text
  AND (c.workspace_id IS NULL OR (w.status='active' AND w.archived_at IS NULL))
  AND ($7::text IS NULL OR c.execution_generation=$7::text)
  AND m.id NOT IN (SELECT jsonb_array_elements_text($8::jsonb))
  AND m.hidden_from_timeline=false AND m.role IN ('user','assistant')
  AND (m.created_at,m.id)>($5::timestamp,$6::text)
  AND COALESCE(m.metadata->>'channel','')!='realtime_voice'
ORDER BY m.created_at, m.id LIMIT 24
"""


class DialogueSync:
    """A page is acknowledged only when handed to the model or deliberately skipped."""

    def __init__(
        self,
        conversation: str,
        user: str,
        agent: str,
        workspace: str | None,
        *,
        generation: str | None = None,
    ):
        self.generation = generation
        self.scope = (conversation, user, agent, workspace)
        self.agent_id = agent
        self.since = datetime.now(UTC) - timedelta(seconds=3)
        self.cursor = (self.since, "")
        self.seen: deque[str] = deque(maxlen=256)
        self.channels: list[str] = []
        self.focus = LiveDialogue()
        self.style_status = ""
        self.habit_count = 0
        self.guard = asyncio.Lock()

        self.sequence = 0
        self.last_poll = float("-inf")
        # Updated only by the one serial transcript writer, never by polling.
        self.spoken_at: datetime | None = None

    def seed(self, recent: list[dict], current: list[dict]) -> None:
        self.seen.extend(m["id"] for m in recent if m.get("id"))
        self.focus = LiveDialogue.from_rows(current)

    async def poll(self, stats, *, force=False) -> list[dict]:
        # Do not commit the cursor or buffer message bodies until the bridge
        # can consume them. Busy bridge? Re-read live rows next time instead.
        now = asyncio.get_running_loop().time()
        if not force and now - self.last_poll < 0.08:
            return []
        try:
            async with asyncio.timeout(0.22):
                page = await db.query_raw(
                    _CHANGES, *self.scope, *self.cursor, self.generation, json.dumps(list(self.seen))
                )
        except Exception:  # noqa: BLE001 - retain cursor and retry on next poll
            stats.continuity("sync_failed")
            return []
        self.last_poll = now
        return page

    def accepted(self, row: dict) -> None:
        self.cursor = (parse_time(row["createdAt"]), row["id"])
        if row["id"] not in self.seen:
            self.seen.append(row["id"])
