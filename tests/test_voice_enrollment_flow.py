from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prisma.errors import RawQueryError

from app.api.admin import tts


@pytest.fixture
def enrollment_flow(monkeypatch):
    profile = {"id": "profile-new", "voice_id": "cloned-new", "source": "cloned"}
    save = AsyncMock(return_value=b"normalized-wav")
    create = AsyncMock(
        return_value=SimpleNamespace(voice_id="cloned-new", request_id="request-1"),
    )
    remove = AsyncMock()
    database = SimpleNamespace(query_raw=AsyncMock(return_value=[profile]))

    monkeypatch.setattr(tts, "prepare_enrollment_audio", save)
    monkeypatch.setattr(tts, "create_cloned_voice", create)
    monkeypatch.setattr(tts, "delete_cloned_voice", remove)
    monkeypatch.setattr(tts, "db", database)

    app = FastAPI()
    app.include_router(tts.router)
    app.dependency_overrides[tts.require_admin_jwt] = lambda: {"sub": "admin-1"}
    with TestClient(app, raise_server_exceptions=False) as client:
        yield SimpleNamespace(
            client=client, save=save, create=create, remove=remove,
            database=database, profile=profile,
        )


def upload(flow, *, consent="true"):
    return flow.client.post(
        "/admin-api/tts/voices/clone",
        data={
            "display_name": "聊天音色", "gender": "female",
            "consent_confirmed": consent,
        },
        files={"file": ("sample.m4a", b"recorded-audio", "audio/mp4")},
    )


def test_multipart_enrollment_uploads_normalized_audio_and_persists_voice(enrollment_flow):
    flow = enrollment_flow
    response = upload(flow)

    assert response.status_code == 200
    assert response.json() == flow.profile
    flow.save.assert_awaited_once_with(
        blob=b"recorded-audio", mime="audio/mp4", filename="sample.m4a",
    )
    flow.create.assert_awaited_once_with(audio=b"normalized-wav")
    args = flow.database.query_raw.await_args.args
    assert args[2:8] == (
        "聊天音色", "dashscope", "qwen3.8-omni-flash-realtime", "cloned-new", "female", "request-1",
    )
    assert args[8] == "admin-1"


def test_enrollment_rejects_missing_consent_before_processing_audio(enrollment_flow):
    flow = enrollment_flow

    assert upload(flow, consent="false").status_code == 422
    flow.save.assert_not_awaited()
    flow.create.assert_not_awaited()


def test_enrollment_rejects_insufficient_speech_before_provider_call(enrollment_flow):
    flow = enrollment_flow
    flow.save.side_effect = ValueError("请录制 10–20 秒清晰人声（5–60 秒可用）")

    response = upload(flow)

    assert response.status_code == 422
    assert "10–20 秒" in response.json()["detail"]
    flow.create.assert_not_awaited()
    flow.database.query_raw.assert_not_awaited()


def test_enrollment_provider_failure_does_not_save_voice(enrollment_flow):
    flow = enrollment_flow
    flow.create.side_effect = tts.SpeechSynthesisError("provider unavailable")

    assert upload(flow).status_code == 502
    flow.database.query_raw.assert_not_awaited()


def test_enrollment_database_failure_rolls_the_clone_back(enrollment_flow, caplog):
    flow = enrollment_flow
    flow.database.query_raw.side_effect = RawQueryError({})

    response = upload(flow)

    assert response.status_code == 503
    assert response.json()["detail"] == "音色保存失败，请重试"
    flow.remove.assert_awaited_once_with("cloned-new")
    assert "orphaned" not in caplog.text


def test_a_failed_rollback_logs_the_orphaned_voice(enrollment_flow, caplog):
    flow = enrollment_flow
    flow.database.query_raw.side_effect = RawQueryError({})
    flow.remove.side_effect = tts.SpeechSynthesisError("offline")

    assert upload(flow).status_code == 503
    assert "orphaned provider voice_id=cloned-new" in caplog.text


@pytest.mark.parametrize("recovered", [False, True])
def test_uncertain_enrollment_never_deletes_a_potentially_committed_voice(enrollment_flow, recovered):
    flow = enrollment_flow
    flow.database.query_raw.side_effect = [
        TimeoutError("lost acknowledgement"),
        [flow.profile] if recovered else RuntimeError("unreachable"),
    ]
    response = upload(flow)
    if recovered:
        assert response.status_code == 200 and response.json() == flow.profile
    else:
        assert response.status_code == 503 and "待确认" in response.json()["detail"]
    insert, read_back = flow.database.query_raw.await_args_list
    assert insert.args[1] == read_back.args[1]
    flow.remove.assert_not_awaited()
