"""Real Prisma migrations + desktop authorization scope, on an isolated DB only."""
from app.services import desktop_login
from tests import test_service_health_postgres

world = test_service_health_postgres.world


async def test_authorized_target_is_the_current_live_account_character_and_conversation(world, monkeypatch):
    database, conversation, workspace, owner, other = world
    monkeypatch.setattr(desktop_login, "db", database)
    target = await desktop_login._target(owner)
    assert target["workspace_id"] == workspace
    assert target["conversation_id"] == conversation
    assert target["agent_name"] == "Synthetic"
    assert "avatar_key" not in target
    display = {"agent_name": "Synthetic", "conversation_id": conversation, "is_admin": False}
    assert await desktop_login._verified_appearance(owner, target) == {**display, "avatar_code": None}
    await database.aiagent.update(where={"id": target["agent_id"]}, data={"avatarKey": "companion-female-22"})
    assert await desktop_login._verified_appearance(owner, target) == {**display, "avatar_code": "F22"}
    assert await desktop_login._verified_appearance(other, target) is None
    assert await desktop_login._valid_owner(owner, target)
    assert not await desktop_login._valid_owner(other, target)
    await database.conversation.update(where={"id": conversation}, data={"isDeleted": True})
    assert not await desktop_login._valid_owner(owner, target)
    await database.conversation.update(where={"id": conversation}, data={"isDeleted": False})
    assert not await desktop_login._valid_owner(owner, target)
