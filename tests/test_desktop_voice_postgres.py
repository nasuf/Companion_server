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


async def test_admin_live_scope_tracks_real_pg_lifecycle_and_ownership(world, monkeypatch):
    import time

    from app.api.realtime import voice
    from app.services.runtime.ws_auth import SocketPrincipal

    database, conversation, workspace, owner, other = world
    for module in (voice, desktop_login):
        monkeypatch.setattr(module, "db", database)
    grant = SocketPrincipal(owner, "admin", time.time()+120)
    assert await desktop_login.admin_voice_target(owner, conversation) is None
    assert await desktop_login.admin_voice_target(other, conversation) is None
    await database.user.update(where={"id": owner}, data={"role": "admin"})
    scope = await voice._admin_scope(grant, conversation)
    assert scope["workspace_id"] == workspace
    assert "agent_name" not in scope and "avatar_key" not in scope
    active = voice._AdminCall(grant, scope)
    assert await voice._accounts_current(grant, owner)
    assert await active.current()
    await database.aiagent.update(where={"id": scope["agent_id"]}, data={"nickname":"另一个昵称"})
    assert await active.current()
    await database.conversation.update(where={"id": conversation}, data={"isDeleted": True})
    assert not await active.current()
    await database.conversation.update(where={"id": conversation}, data={"isDeleted": False})
    assert not await active.current()
    fresh = voice._AdminCall(grant, await voice._admin_scope(grant, conversation))
    assert await fresh.current()
    await database.user.update(where={"id": owner}, data={"role": "user"})
    assert not await voice._accounts_current(grant, owner)
    assert not await fresh.current()
