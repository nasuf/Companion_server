"""Opt-in live model qualification through the actual reply executor.

Only synthetic domain IO, agent, messages and memories; no database connection,
real message delivery or background task. Production prompt *snapshot* supplied
explicitly. Run old/candidate checkouts separately with identical case inputs.
Provider keys come from the environment and are never written to reports.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
import time
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evals.temporal.awareness.incident_cases import CASES

JUDGE_ATTEMPTS = 3
JUDGE_RETRY_DELAY_S = 2.0


class _LocationFailures(logging.Handler):
    """A degraded production enhancement must fail qualification, not disappear."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.failures = []

    def emit(self, record):
        if "[location-ctx] load failed" in record.getMessage():
            self.failures.append(record.getMessage())


def validate_location_evidence(route, diagnostics, query_count, failures):
    if failures:
        raise RuntimeError("Location context failed during qualification")
    expected = 2 if route != "current_state" or diagnostics.get("location_context") else 0
    if query_count != expected:
        raise RuntimeError("Actual location loading was not exercised")


def configure_time_context(patch, chat, io):
    """Freeze external clock/calendar data, retaining the production renderer."""
    from app.services.schedule_domain import time_service

    patch.setattr(time_service, "_now_corrected", lambda: io.now.astimezone(time_service._TZ))
    patch.setattr(time_service, "is_holiday", lambda _date: None)
    patch.setattr(time_service, "is_workday_swap", lambda _date: False)
    patch.setattr(time_service, "get_next_holiday", lambda _date: None)
    patch.setattr(chat, "build_time_context", time_service.build_time_context)
    # The graph evidence clock must match the fixture calendar too, not the
    # machine wall clock on the day this evaluation happens to run.
    from app.services.chat import graph_phases
    from app.services.chat.temporal_context import build_turn_clock
    patch.setattr(graph_phases, "build_turn_clock",
                  lambda *args, **kwargs: build_turn_clock(*args, now=io.now, **kwargs))


# 2: history_rows keep their ids; user_message_id / reply_context replay production queue
#    delivery; runs record the individual reply bubbles. Replay evals assert this.
REPLAY_PROTOCOL = 2


def _stub_validity_reads(patch, history):
    """Answer the temporal-validity revalidation reads the way production would for this case.

    The case's synthetic memories and history rows exist in the case world, but no temporal
    assertion was ever materialised for them. Without this the reads hit the unconnected
    database, validity is marked unavailable and the reply is generated from silently
    degraded evidence instead of the production path.
    """
    try:
        from app.services.time_domain import validity_context
    except ImportError:
        return  # baseline predates the validity read path
    from app.services.memory.evidence import content_version
    from app.services.memory.interaction import change_history

    by_id = {row.id: row for row in history}

    async def query_raw(_sql, *params):
        requested = json.loads(params[2])
        if requested and "side" not in requested[0]:  # recent user statements: same id, version and time
            rows = []
            for item in requested:
                row = by_id.get(item["id"])
                if (row is None or row.role != "user" or content_version(row.content) != item["version"]
                        or row.createdAt != datetime.fromisoformat(item["statement_at"])):
                    continue
                rows.append({"source_message_id": row.id, "content": row.content,
                             "statement_time": row.createdAt, "source_version": item["version"]})
            return rows
        # memory revalidation: every requested memory is live, none has a materialised assertion
        return [{"memory_id": item["id"], "side": item["side"], "historical_memory_id": item["id"],
                 "chain_truncated": False, "any_chain_truncated": False, "candidate_total": 0,
                 "source_rank": 1, "assertion_id": None} for item in requested]

    async def no_changes(*_args, **_kwargs):
        return []

    patch.setattr(validity_context, "db", SimpleNamespace(query_raw=query_raw))
    patch.setattr(change_history, "read_constraints", no_changes)


async def run(args, cases=None):
    if (args.source_root / ".env").exists():
        raise ValueError("Use an isolated source checkout without .env")
    sys.path.insert(0, str(args.source_root))
    os.environ.update(DATABASE_URL="postgresql://test:test@127.0.0.1:1/time_eval",
                      REDIS_URL="redis://127.0.0.1:1/15", TRACING_BACKEND="none")
    from openai import AsyncOpenAI
    from pytest import MonkeyPatch
    from app.config import settings
    from app.services.chat import orchestrator as chat, intent_handlers, intent_replies, reply_generate
    from app.services.chat.data_fetch_phase import FetchedContext
    from app.services.chat.intent_dispatcher import IntentResult, IntentType
    from app.services.chat.prompt_builder import compute_reengagement_gap_seconds
    from app.services.memory.retrieval.context_selector import select_context
    from app.services.memory.retrieval import timeline as timeline_module
    from app.services.prompting import store
    from app.services.llm.providers import _model_runtime_options
    from tests.g02_harness_support import configure_pair

    rows = json.loads(args.prompt_snapshot.read_text())
    snapshot = {r["key"]: (r["content"], r["is_enabled"]) for r in rows}
    try:
        import app.services.chat.temporal_recall as temporal_recall
    except ModuleNotFoundError as exc:
        if exc.name != "app.services.chat.temporal_recall":
            raise
        temporal_recall = None  # baseline predates the optional read path
    original_recall = temporal_recall.answer_temporal_recall if temporal_recall else None
    original_generate_reply = reply_generate.generate_reply
    original_tiers = {kind: getattr(chat, f"_memory_{kind}_reply") for kind in ("weak", "medium", "strong", "l3")}
    client = AsyncOpenAI(api_key=os.environ["ARK_API_KEY"], base_url=os.environ["ARK_BASE_URL"],
                         timeout=60, max_retries=1)
    judge = AsyncOpenAI(api_key=os.environ["DASHSCOPE_API_KEY"], base_url=os.environ["DASHSCOPE_BASE_URL"],
                        timeout=60, max_retries=1)
    report = {"source_root": str(args.source_root), "model": args.model,
              "model_options": {**_model_runtime_options("ark", args.model), "max_tokens": 700},
              "prompt_snapshot_sha256": hashlib.sha256(args.prompt_snapshot.read_bytes()).hexdigest(),
              "samples": args.samples, "runs": [],
              "limitations": "Synthetic IO and forced routing; actual prompt rendering, model and reply normalization. No production delivery."}
    location_failures = _LocationFailures()
    location_logger = logging.getLogger("app.services.chat.location_context")
    location_logger.addHandler(location_failures)
    try:
        for case in (CASES if cases is None else cases):
            for sample in range(args.samples):
                captured = []
                captured_diagnostics = {}
                async def generate(messages, **runtime_options):
                    started = time.monotonic()
                    transport = getattr(args, "provider_call", None)
                    if transport is not None:
                        result = await transport(messages, **runtime_options)
                        captured.append({"messages": messages, "raw": result["text"],
                                         "duration_seconds": time.monotonic()-started,
                                         "usage": result["usage"]})
                        return result["text"]
                    result = await client.chat.completions.create(model=args.model, messages=messages,
                        **report["model_options"])
                    text = result.choices[0].message.content or ""
                    captured.append({"messages": messages, "raw": text, "duration_seconds": time.monotonic()-started,
                                     "usage": result.usage.model_dump() if result.usage else None})
                    return text

                async def live_text(_model, prompt):
                    return await generate([{"role": "user", "content": str(prompt)}])

                async def live_main(messages, **runtime_options):
                    return await generate(messages, **runtime_options), False

                with MonkeyPatch.context() as patch:
                    io = configure_pair(patch)
                    # Same city as the shared identity fixture, in the format
                    # used by real character profiles and the location parser.
                    io.agent.city = "浙江省 杭州市 西湖区"
                    async def capture_reply(**kwargs):
                        result = await original_generate_reply(**kwargs)
                        captured_diagnostics.update(kwargs.get("diagnostics") or {})
                        return result
                    patch.setattr(chat, "_generate_reply", capture_reply)
                    io.now = datetime.fromisoformat(case["now"].replace("Z", "+00:00"))
                    patch.setattr(chat, "compute_reengagement_gap_seconds", compute_reengagement_gap_seconds)
                    configure_time_context(patch, chat, io)
                    patch.setattr(reply_generate, "_run_main_llm", live_main)
                    patch.setattr(intent_replies, "invoke_text", live_text)
                    try:
                        from app.services.chat import temporal_guard
                    except ImportError:
                        temporal_guard = None  # baseline predates this module
                    if temporal_guard is not None:
                        async def live_check(_model, prompt):
                            started = time.monotonic()
                            result = await judge.chat.completions.create(
                                model=getattr(args, "guard_model", "qwen3.5-flash"), temperature=0, max_tokens=250,
                                extra_body={"enable_thinking": False},
                                response_format={"type": "json_object"},
                                messages=[{"role": "user", "content": str(prompt)}])
                            verdict = json.loads(result.choices[0].message.content)
                            captured.append({"kind": "temporal_check", "verdict": verdict, "duration_seconds": time.monotonic()-started, "usage": result.usage.model_dump() if result.usage else None})
                            return verdict
                        patch.setattr(temporal_guard, "get_utility_model", lambda: None)
                        patch.setattr(temporal_guard, "invoke_json", live_check)

                    if temporal_recall is not None:
                        patch.setattr(temporal_recall, "answer_temporal_recall", original_recall)
                        patch.setattr(temporal_recall, "get_grounding_model", lambda: "grounding")
                        async def live_recall(model, prompt, **kwargs):
                            started = time.monotonic()
                            result = await judge.chat.completions.create(
                                model="qwen3.5-plus",
                                temperature=0, max_tokens=kwargs.get("max_tokens", 1800),
                                extra_body={"enable_thinking": False}, response_format={"type": "json_object"},
                                messages=[{"role": "system" if m.type == "system" else "user", "content": m.content} for m in prompt])
                            value = json.loads(result.choices[0].message.content)
                            captured.append({"kind": "temporal_recall_" + ("check" if kwargs.get("max_tokens") == 300 else "grounding"), "prompt": str(prompt), "output": value,
                                             "duration_seconds": time.monotonic() - started,
                                             "usage": result.usage.model_dump() if result.usage else None})
                            return value
                        patch.setattr(temporal_recall, "invoke_json", live_recall)

                    patch.setattr(intent_replies, "get_chat_model", lambda: None)
                    for kind, fn in original_tiers.items():
                        patch.setattr(chat, f"_memory_{kind}_reply", fn)
                    from app.services import persona_grounding
                    patch.setattr(persona_grounding, "verify_generated_locations", AsyncMock(return_value=[]))
                    history = [SimpleNamespace(id=f"history-{i}", role=role, content=text, metadata={},
                        createdAt=io.now-timedelta(seconds=case["gap"] + (len(case["history"])-i-1)*30))
                        for i, (role, text) in enumerate(case["history"])]
                    if "history_rows" in case:
                        history = [SimpleNamespace(id=row.get("id", f"history-{i}"), role=row["role"], content=row["content"],
                            metadata=row.get("metadata", {}), createdAt=datetime.fromisoformat(row["createdAt"]))
                            for i, row in enumerate(case["history_rows"])]
                    if case.get("received_at"):
                        history.append(SimpleNamespace(id="u-new", role="user", content=case["message"], metadata={},
                            createdAt=datetime.fromisoformat(case["received_at"].replace("Z", "+00:00"))))
                    io.db.message.find_many.side_effect = lambda **_: list(reversed(history))
                    _stub_validity_reads(patch, history)
                    memories = select_context([dict(id="synthetic-meal", source="ai", content="9月8日午饭吃了三明治",
                        main_category="生活", sub_category="日常", importance=.7, similarity=.9, rank_score=.8,
                        occur_time="2026-09-08T04:00:00Z", statement_time="2026-09-08T04:05:00Z",
                        created_at="2026-09-08T04:05:00Z", last_accessed_at=io.now.isoformat())]) if case["memory"] else []
                    if "memories" in case:
                        memories = select_context(case["memories"])
                    timeline_rows = case.get("timeline_rows", [])
                    timeline_text = timeline_module.format_timeline(timeline_module.build_timeline(timeline_rows)) or None
                    chat.fetch_parallel_context.return_value = FetchedContext(
                        memory_relevance="strong" if memories else "weak", classified_memories=memories,
                        user_emotion={"emotion": "平静", "intensity": 20}, timeline=timeline_text)
                    intent = IntentType.CURRENT_STATE if case["route"] == "current_state" else IntentType.NONE
                    chat.detect_intent_unified.return_value = IntentResult(intent=intent, confidence=1)
                    intent_handlers.resolve_implicit_time.return_value = (io.now, "在家整理工作台")
                    fixture_hook = getattr(args, "fixture_hook", None)
                    if fixture_hook is not None:
                        fixture_hook(patch, chat, io, case)
                    token = store._prompt_snapshot.set(snapshot)
                    try:
                        # Replayed production turns are already stored: like the production
                        # delivery path, pass the turn's own message ids and receipt time and
                        # do not save the message again.
                        replayed = case.get("user_message_id") is not None
                        events = [e async for e in chat.stream_chat_response(
                            "c-1", case["message"], io.agent, "u-1", forced_intent=intent,
                            user_message_id=case.get("user_message_id"),
                            save_user_message=not replayed, delivered_from_queue=replayed,
                            reply_context={"received_at": case.get("received_at", io.now.isoformat()),
                                           **case.get("reply_context", {})} )]
                    finally:
                        store.reset_prompt_snapshot(token)
                    texts = []
                    for event in events:
                        data = json.loads(event["data"])
                        if event["event"] == "reply" and data.get("text"):
                            texts.append(data["text"])
                    answer = " ".join(texts)
                    validate_location_evidence(case["route"], captured_diagnostics,
                                               io.location_queries.await_count, location_failures.failures)
                    # The historical-recall path may answer with its fixed fallback without any
                    # model call; that is a real reply to judge, not an incomplete flow.
                    deterministic = captured_diagnostics.get("reply_path") == "temporal_recall"
                    if (not captured and not deterministic) or not answer or not any(e["event"] == "done" for e in events):
                        raise RuntimeError(f"Incomplete actual reply flow for {case['id']}")
                    # One unusable judgement used to leave pass=None and mark the whole nightly
                    # run incomplete (2026-12-02); retry before giving up. Only a missing verdict
                    # is retried: true and false both stop. In the nightly job the judge goes
                    # through the parent's transport, whose call failures abort the child and are
                    # retried by the runner, so here it is mostly a malformed reply.
                    for attempt in range(JUDGE_ATTEMPTS):
                        try:
                            verdict = await judge.chat.completions.create(model=args.judge_model, temperature=0,
                                max_tokens=1200, extra_body={"enable_thinking": False},
                                response_format={"type": "json_object"}, messages=[{"role": "user", "content":
                                    getattr(args, "judging_instruction", "审核合成对话测试，不续写。只评判case.criterion里的明确条件，其他措辞不影响通过。不得添加额外条件：禁止追问某件旧事不等于禁止所有提问；“可以”不是“必须”。输出JSON "
                                    "{\"pass\":true或false,\"reason\":\"简短理由\"}。\n")
                                +json.dumps({"case": case, "reply": answer}, ensure_ascii=False)}])
                            judge_raw = verdict.choices[0].message.content
                            try:
                                assessment = json.loads(judge_raw)
                                if not isinstance(assessment, dict) or type(assessment.get("pass")) is not bool:
                                    raise ValueError("Invalid assessment")
                            except (ValueError, TypeError):
                                # Retain the actual reply for review; missing judge evidence
                                # is never a pass and must not erase the completed sample.
                                assessment = {"pass": None, "reason": "invalid_model_judgement", "raw": judge_raw}
                        except Exception as exc:
                            assessment = {"pass": None, "reason": "judge_unavailable", "error_type": type(exc).__name__}
                        if assessment["pass"] is not None:
                            break
                        if attempt + 1 < JUDGE_ATTEMPTS:
                            await asyncio.sleep(JUDGE_RETRY_DELAY_S)
                    assessment["judge_attempts"] = attempt + 1
                    report["runs"].append({"case": case["id"], "sample": sample, "reply": answer, "bubbles": texts,
                                           "location_queries": io.location_queries.await_count,
                                           "judge": assessment, "calls": captured, "response_diagnostics": captured_diagnostics})
                    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
                    args.output.chmod(0o600)
                    print(json.dumps({"case": case["id"], "sample": sample, "pass": assessment["pass"]}), flush=True)
    except Exception as exc:
        report["qualification_error"] = type(exc).__name__ + ": " + str(exc)
        report["qualification_passed"] = False
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        args.output.chmod(0o600)
        raise
    finally:
        location_logger.removeHandler(location_failures)
        await client.close()
        await judge.close()
    report["passed"] = sum(r["judge"]["pass"] is True for r in report["runs"])
    report["total"] = len(report["runs"])
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"passed": report["passed"], "total": report["total"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--prompt-snapshot", type=Path, required=True)
    parser.add_argument("--cases-json", type=Path, help="Optional case list; defaults to the incident corpus")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge-model", default="qwen3.5-flash")
    parser.add_argument("--samples", type=int, default=3, choices=range(1,6))
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    cases = json.loads(args.cases_json.read_text()) if args.cases_json else None
    asyncio.run(run(args, cases))
