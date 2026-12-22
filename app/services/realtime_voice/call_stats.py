"""每通语音通话的诊断计数 (VOICE01.01), 通话结束时落一行 realtime_call_sessions。

之前只有日志里的零散行 (memory block / usage / mic), 容器重建后就没了, 也无法按会话看、
无法和 StepFun 时期比较。这里在一通电话内累计:

- 检索: 次数、耗时、候选数、门槛后选中数、超时次数;
- 注入: 每次回复带出的记忆条数, 以及寒暄轮次跳过次数;
- 轮次: 用户说完到第一声音频的耗时 (首音延迟), 打断、客户端打断、复读检测、工具调用;
- 环境: 平台、模型、VAD 门槛与静音时长、麦克风电平。

只存计数、耗时和分位数，不存通话原文。已启用的事件计数可以是 0。旧通话没有采集的字段为 null。
挂断后的提取完成回执仅更新原通话的统计，未收到回执时保留未确认状态。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
# 单通电话最多记这么多个样本, 防一通很长的电话把一行撑得很大
_MAX_SAMPLES = 500
# Closed vocabulary shared with the read-side allowlist. No message identifiers,
# utterances, model notes, exception bodies or dynamic keys enter this block.
_COUNTERS = (
    "history_text", "history_voice", "sync_text", "sync_media", "sync_failed", "sync_skipped",
    "corrections", "stale_suppressed", "retrieval_late",
    "final_received", "final_saved", "final_failed", "final_drained", "drain_timeout",
    "echo_rejected", "assistant_saved", "assistant_failed",
    "extraction_started", "extraction_ok", "extraction_failed", "extraction_retries",
    "extraction_noise", "extraction_disabled", "extraction_exhausted",
)
# Optional v2 extension. Older v2 sessions still have complete continuity
# counters, but no persona selection and no measurements for delivery.
_STYLE_COUNTERS = (
    "persona_loaded", "persona_disabled", "persona_degraded", "habit_lines",
    "state_refreshed", "state_late", "state_failed",
    "tone_calm", "tone_bright", "tone_soft", "tone_steady", "tone_disabled",
)
_ALL_COUNTERS = _COUNTERS + _STYLE_COUNTERS
_RECEIPT_GRACE_SECONDS = 15 * 60


def _bounded_append(values: list[int], value: float) -> None:
    if len(values) < _MAX_SAMPLES:
        values.append(max(0, round(value)))


def percentiles(values: list[int]) -> dict[str, int] | None:
    """p50 / p90 / max (最近秩法); 没有样本返回 None。"""
    if not values:
        return None
    ordered = sorted(values)

    def rank(p: float) -> int:
        return ordered[min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))]

    return {"p50": rank(0.5), "p90": rank(0.9), "max": ordered[-1], "n": len(ordered)}


@dataclass
class CallStats:
    platform: str = "unknown"
    model: str = ""
    vad_threshold: float | None = None
    silence_ms: int | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    retrieval_ms: list[int] = field(default_factory=list)
    retrieval_timeouts: int = 0
    candidates: list[int] = field(default_factory=list)
    selected: list[int] = field(default_factory=list)
    injected: list[int] = field(default_factory=list)
    first_audio_ms: list[int] = field(default_factory=list)
    barge_ins: int = 0
    client_interrupts: int = 0
    repeats: int = 0
    tool_calls: int = 0
    _turn_ended_at: float | None = None

    _continuity: dict[str, int] = field(default_factory=dict, init=False)
    _extract_started: float | None = field(default=None, init=False)
    _extract_ms: list[int] = field(default_factory=list, init=False)
    _finished: bool = field(default=False, init=False)
    _stored_id: str | None = field(default=None, init=False)

    def ensure_continuity(self) -> None:
        """Enable collection explicitly. Legacy rows and uninstrumented calls stay unknown."""
        if not self._continuity:
            self._continuity = dict.fromkeys(_ALL_COUNTERS, 0)

    def continuity(self, key: str, count: int = 1) -> None:
        if key not in _ALL_COUNTERS or type(count) is not int or count < 0 or self._finished:
            return
        self.ensure_continuity()
        self._continuity[key] += count
        # One serial memory worker per call. Time each completed attempt separately.
        if key == "extraction_started":
            self._extract_started = time.monotonic()
        elif key in ("extraction_ok", "extraction_failed") and self._extract_started is not None:
            _bounded_append(self._extract_ms, (time.monotonic() - self._extract_started) * 1000)
            self._extract_started = None

    def _snapshot(self) -> dict | None:
        if not self._continuity:
            return None
        return {
            **self._continuity,
            "extraction_finished": self._finished,
            "extraction_ms": percentiles(self._extract_ms),
        }

    def extraction_done(self) -> None:
        """The last worker has stopped. Never wait for diagnostics on the audio path."""
        if self._finished:
            return
        self._finished = True
        if self._stored_id is not None:
            from app.services.runtime.tasks import fire_background
            fire_background(_update_receipt(self._stored_id, self._snapshot()))

    # ── 由 bridge 和端点在通话中调用 ─────────────────────────────────────
    def retrieval(self, elapsed_s: float, *, timed_out: bool = False) -> None:
        """一次预取检索的耗时 (bridge 计); 超时也计耗时。"""
        _bounded_append(self.retrieval_ms, elapsed_s * 1000)
        if timed_out:
            self.retrieval_timeouts += 1

    def retrieval_result(self, *, candidates: int, selected: int) -> None:
        """检索返回时 (端点计): 候选数和门槛后选中数成对记, 两列永远对齐。"""
        if len(self.candidates) < _MAX_SAMPLES:
            self.candidates.append(max(0, candidates))
            self.selected.append(max(0, selected))

    def reply_note(self, memory_lines: int) -> None:
        """一次回复带出的记忆条数 (含 0: 寒暄轮次和没有相关记忆的回复)。"""
        _bounded_append(self.injected, memory_lines)

    def turn_ended(self, at: float | None = None) -> None:
        """用户这一轮说完了 (monotonic 秒); 下一段音频的首包据此计首音延迟。"""
        self._turn_ended_at = time.monotonic() if at is None else at

    def first_audio(self, at: float | None = None) -> None:
        if self._turn_ended_at is None:
            return  # 开场问候、或同一轮的后续回复: 不计
        now = time.monotonic() if at is None else at
        _bounded_append(self.first_audio_ms, (now - self._turn_ended_at) * 1000)
        self._turn_ended_at = None

    # ── 通话结束时汇总 ─────────────────────────────────────────────────
    def summary(self, *, turns: int, speech_turns: int, echo_dropped: int, memory_skipped: int,
                mic: dict[str, Any] | None, usage: dict[str, int] | None) -> dict[str, Any]:
        # 候选里没被选中的 (相关度门槛 / 每侧条数上限 / 去重)
        rejected = sum(c - s for c, s in zip(self.candidates, self.selected)) if self.candidates else None
        return {
            "schema_version": SCHEMA_VERSION,
            "continuity": self._snapshot(),
            "environment": {"platform": self.platform, "model": self.model,
                            "vad_threshold": self.vad_threshold, "silence_ms": self.silence_ms, "mic": mic},
            "turns": {"answered": turns, "speech_segments": speech_turns, "echo_dropped": echo_dropped,
                      "barge_ins": self.barge_ins, "client_interrupts": self.client_interrupts,
                      "repeats": self.repeats, "tool_calls": self.tool_calls},
            "first_audio_ms": percentiles(self.first_audio_ms),
            "retrieval": {
                "count": len(self.retrieval_ms), "timeouts": self.retrieval_timeouts,
                "latency_ms": percentiles(self.retrieval_ms),
                "candidates": percentiles(self.candidates), "selected": percentiles(self.selected),
                "rejected_total": rejected,
            },
            "injection": {"replies": len(self.injected),
                          "replies_with_memories": sum(1 for n in self.injected if n > 0),
                          "lines": percentiles(self.injected), "small_talk_skipped": memory_skipped},
            "usage": usage,
            # 原始样本 (每项最多 _MAX_SAMPLES 个): 后台按窗口合并多通电话算基线分位数
            "samples": {"first_audio_ms": self.first_audio_ms, "retrieval_ms": self.retrieval_ms,
                        "injected": self.injected},
        }


async def persist(stats: CallStats, summary: dict[str, Any], *, user_id: str, workspace_id: str | None,
                  conversation_id: str, agent_id: str) -> None:
    """落一行; 失败只记日志, 绝不影响通话收尾。"""
    from app.db import db

    ended = datetime.now(UTC)
    call_id = str(uuid4())
    snapshot = stats._snapshot()
    try:
        await db.execute_raw(
            """INSERT INTO realtime_call_sessions(id,user_id,workspace_id,conversation_id,agent_id,platform,model,
                 started_at,ended_at,duration_s,stats)
               VALUES($1,$2,$3,$4,$5,$6,$7,$8::timestamptz,$9::timestamptz,$10,$11::jsonb)""",
            call_id, user_id, workspace_id, conversation_id, agent_id, stats.platform, stats.model,
            stats.started_at.isoformat(), ended.isoformat(),
            round((ended - stats.started_at).total_seconds(), 1),
            json.dumps({**summary, "continuity": snapshot}),
        )
        if snapshot and not snapshot["extraction_finished"]:
            stats._stored_id = call_id
            if stats._finished:  # The extraction worker completed during INSERT.
                await _update_receipt(call_id, stats._snapshot())
    except Exception as exc:  # noqa: BLE001 - diagnostics must not break hang-up
        logger.warning("[realtime-voice] call stats not stored: %s", type(exc).__name__)


async def _update_receipt(call_id: str, snapshot: dict | None) -> None:
    """Update only our own random session ID. A deleted row must stay deleted."""
    from app.db import db

    try:
        async with asyncio.timeout(3):
            await db.execute_raw(
                """UPDATE realtime_call_sessions
                   SET stats = jsonb_set(stats, '{continuity}', $2::jsonb)
                   WHERE id=$1 AND stats->'continuity'->>'extraction_finished'='false'""",
                call_id, json.dumps(snapshot),
            )
    except Exception as exc:  # noqa: BLE001 - missing receipt stays unconfirmed on the dashboard
        logger.warning("[realtime-voice] extraction metrics not updated: %s", type(exc).__name__)


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**31 - 1 else None


def _percentile_block(raw: Any) -> dict | None:
    if not isinstance(raw, dict) or not _count(raw.get("n")):
        return None
    fields = {k: _count(raw.get(k)) for k in ("p50", "p90", "max", "n")}
    return fields if None not in fields.values() else None


def _injection(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    return {**{k: _count(raw.get(k)) for k in ("replies", "replies_with_memories", "small_talk_skipped")},
            "lines": _percentile_block(raw.get("lines"))}


def _style(raw: dict) -> dict | None:
    """A single recorded pickup is the marker for an instrumented call."""
    counters = {}
    for key in _STYLE_COUNTERS:
        if (value := _count(raw.get(key))) is None:
            return None
        counters[key] = value
    if counters["persona_loaded"] + counters["persona_disabled"] + counters["persona_degraded"] != 1:
        return None
    return counters


def _continuity(raw: Any, ended_at: datetime | str, now: datetime) -> dict | None:
    # Missing or damaged telemetry is not an all-zero run. All v2 producers
    # record a complete set, and old recordings have no v2 block at all.
    if not isinstance(raw, dict) or type(raw.get("extraction_finished")) is not bool:
        return None
    counters = {k: _count(raw.get(k)) for k in _COUNTERS}
    if None in counters.values():
        return None
    if not raw["extraction_finished"]:
        # Prisma raw TIMESTAMPTZ values can arrive as ISO strings.
        ended = datetime.fromisoformat(ended_at) if isinstance(ended_at, str) else ended_at
        ended = ended if ended.tzinfo else ended.replace(tzinfo=UTC)
        overdue = (now - ended).total_seconds() >= _RECEIPT_GRACE_SECONDS
        state = "unconfirmed" if overdue else "pending"
    elif counters["extraction_disabled"]:
        state = "disabled"
    elif counters["extraction_exhausted"]:
        state = "exhausted"
    elif counters["extraction_started"] != counters["extraction_ok"] + counters["extraction_failed"]:
        state = "incomplete"
    elif not counters["extraction_started"]:
        state = "not_run"
    elif counters["extraction_failed"]:
        state = "retried" if counters["extraction_ok"] else "failed"
    else:
        state = "completed"
    return {**counters, "style": _style(raw), "extraction_state": state,
            "extraction_ms": _percentile_block(raw.get("extraction_ms"))}


_MAX_WINDOW_DAYS = 90
_MAX_CALLS = 2000


async def baseline(*, user_id: str | None = None, days: int = 7, limit: int = 50) -> dict:
    """近 days 天通话的基线: 逐通列表 + 合并各通原始样本后的分位数 (VOICE01.01)。"""
    from app.db import db

    days = max(1, min(days, _MAX_WINDOW_DAYS))
    limit = max(1, min(limit, 200))
    now = datetime.now(UTC)
    since = now - timedelta(days=days)
    params: list = [since.isoformat()]
    scope = ""
    if user_id:
        params.append(user_id)
        scope = " AND user_id = $2"
    rows = await db.query_raw(
        f"""SELECT id, platform, model, started_at, ended_at, duration_s, stats
            FROM realtime_call_sessions
            WHERE started_at >= ($1::timestamptz) {scope}
            ORDER BY started_at DESC, id DESC LIMIT {_MAX_CALLS + 1}""",
        *params,
    )
    merged: dict[str, list[int]] = {"first_audio_ms": [], "retrieval_ms": [], "injected": []}
    calls = []
    sampled = rows[:_MAX_CALLS]
    for row in sampled:
        stats = row["stats"] if isinstance(row["stats"], dict) else {}
        for key, bucket in merged.items():
            samples = stats.get("samples")
            values = samples.get(key) if isinstance(samples, dict) else None
            if isinstance(values, list):
                remaining = _MAX_CALLS * 4 - len(bucket)
                bucket.extend(n for n in values[:min(_MAX_SAMPLES, remaining)] if _count(n) is not None)
        if len(calls) < limit:
            retr = stats["retrieval"] if isinstance(stats.get("retrieval"), dict) else {}
            turns = stats["turns"] if isinstance(stats.get("turns"), dict) else {}
            calls.append({
                "id": row["id"], "platform": row["platform"], "model": row["model"],
                "started_at": row["started_at"].isoformat() if hasattr(row["started_at"], "isoformat")
                else str(row["started_at"]),
                "duration_s": row["duration_s"],
                "turns": _count(turns.get("answered")),
                "first_audio_ms": _percentile_block(stats.get("first_audio_ms")),
                "retrieval_count": _count(retr.get("count")), "retrieval_timeouts": _count(retr.get("timeouts")),
                "rejected_total": _count(retr.get("rejected_total")),
                "injection": _injection(stats.get("injection")),
                "continuity": _continuity(stats.get("continuity"), row["ended_at"], now),
            })
    return {
        "scope": {"user_id": user_id},
        "window": {"days": days, "since": since.isoformat()},
        "call_count": len(sampled),
        "call_limit_reached": len(rows) > _MAX_CALLS,
        "sample_limit_per_metric": _MAX_CALLS * 4,
        "receipt_grace_seconds": _RECEIPT_GRACE_SECONDS,
        "baseline": {key: percentiles(values) for key, values in merged.items()},
        "calls": calls,
        "sampled_at": datetime.now(UTC).isoformat(),
    }
