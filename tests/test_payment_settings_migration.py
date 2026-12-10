"""Upgrade the complete historical Prisma chain in a disposable database."""
import asyncio
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit, urlunsplit
from types import SimpleNamespace
from uuid import uuid4

import pytest
from prisma import Prisma


@pytest.mark.asyncio
async def test_payment_gate_upgrade_defaults_closed_and_preserves_wallet(tmp_path, monkeypatch):
    url = os.environ.get('PROACTIVE_E2E_DATABASE_URL', '')
    if not url:
        pytest.skip('Disposable local pgvector PostgreSQL required')
    parsed = urlsplit(url)
    assert parsed.hostname in {'localhost', '127.0.0.1'} and parsed.path == '/companion_proactive_e2e'
    name = 'payment_gate_migration_' + uuid4().hex
    admin = Prisma(datasource={'url': urlunsplit(parsed._replace(path='/postgres'))}, http={'trust_env': False})
    target = urlunsplit(parsed._replace(path='/' + name))
    await admin.connect()
    client = None
    try:
        await admin.execute_raw(f'CREATE DATABASE "{name}"')
        client = Prisma(datasource={'url': target}, http={'trust_env': False})
        await client.connect()
        await client.execute_raw('CREATE SCHEMA extensions')
        await client.execute_raw('CREATE EXTENSION vector WITH SCHEMA extensions')
        schema = tmp_path / 'prisma'; schema.mkdir()
        shutil.copy2('prisma/schema.prisma', schema / 'schema.prisma')
        migrations = schema / 'migrations'; migrations.mkdir()
        shutil.copy2('prisma/migrations/migration_lock.toml', migrations / 'migration_lock.toml')
        candidate = Path('prisma/migrations/20261019090000_real_money_payment_gate')
        for source in sorted(Path('prisma/migrations').glob('*/migration.sql')):
            if source.parent.name < candidate.name:
                shutil.copytree(source.parent, migrations / source.parent.name)
        env = {**os.environ, 'DATABASE_URL': target, 'DIRECT_DATABASE_URL': target}
        async def deploy():
            result = await asyncio.to_thread(subprocess.run,
                [sys.executable, '-m', 'prisma', 'migrate', 'deploy', '--schema', str(schema / 'schema.prisma')],
                env=env, cwd=tmp_path, text=True, capture_output=True, timeout=90)
            assert result.returncode == 0, result.stdout + result.stderr
        await deploy()
        await client.execute_raw('INSERT INTO system_config (id,offline_activity_enabled,offline_gift_enabled,updated_at) VALUES (1,TRUE,TRUE,CURRENT_TIMESTAMP) ON CONFLICT (id) DO UPDATE SET offline_activity_enabled=TRUE,offline_gift_enabled=TRUE')
        # 历史 schema 没有之后新增的 users 列 (如 is_internal); 只写当时存在的列。
        user = SimpleNamespace(id=str(uuid4()))
        await client.execute_raw(
            "INSERT INTO users (id, username, updated_at) VALUES ($1, $2, CURRENT_TIMESTAMP)",
            user.id, 'synthetic-payment-' + uuid4().hex,
        )
        await client.execute_raw("INSERT INTO user_wallets (id,user_id,ticket_balance,point_balance,vip_until,updated_at) VALUES ($1,$2,123,456,'2030-01-01',CURRENT_TIMESTAMP)", str(uuid4()), user.id)
        before = await client.query_raw('SELECT * FROM user_wallets WHERE user_id=$1', user.id)
        shutil.copytree(candidate, migrations / candidate.name)
        await deploy(); await deploy()  # second deployment is a no-op, not a reset
        # Assert this migration at its own historical boundary without asking
        # today's generated client for columns introduced by later migrations.
        assert (await client.query_raw(
            'SELECT real_money_payments_enabled FROM system_config WHERE id=1'
        ))[0]['real_money_payments_enabled'] is False
        assert await client.query_raw('SELECT * FROM user_wallets WHERE user_id=$1', user.id) == before
        # The WeChat Pay switch splits off later and starts from the shared
        # switch's value, so deploying it does not change what is purchasable.
        split = Path('prisma/migrations/20261125120000_wechat_pay_purchase_gate')
        await client.execute_raw('UPDATE system_config SET real_money_payments_enabled=TRUE WHERE id=1')
        for source in sorted(Path('prisma/migrations').glob('*/migration.sql')):
            if candidate.name < source.parent.name <= split.name:
                shutil.copytree(source.parent, migrations / source.parent.name)
        await deploy(); await deploy()
        assert (await client.query_raw(
            'SELECT real_money_payments_enabled, wechat_pay_purchases_enabled FROM system_config WHERE id=1'
        ))[0] == {'real_money_payments_enabled': True, 'wechat_pay_purchases_enabled': True}
        await client.execute_raw('UPDATE system_config SET real_money_payments_enabled=FALSE, wechat_pay_purchases_enabled=FALSE WHERE id=1')
        # Current application compatibility must use the complete schema.
        for source in sorted(Path('prisma/migrations').glob('*/migration.sql')):
            if source.parent.name > split.name:
                shutil.copytree(source.parent, migrations / source.parent.name)
        await deploy(); await deploy()
        from app.services.payments import availability
        monkeypatch.setattr(availability, 'db', client)
        # 支付宝、App 内微信支付开关是之后新增的列。App 内微信支付升级后默认关闭
        # （能否下单还要部署开关 WECHATPAY_ENABLED）；支付宝默认开启（还要 ALIPAY_ENABLED）。
        defaults = {
            'real_money_payments_enabled': False, 'wechat_pay_purchases_enabled': False,
            'alipay_purchases_enabled': True, 'wechat_app_pay_enabled': False}
        assert await availability.get_payment_settings() == defaults
        for key in defaults:
            for enabled in (not defaults[key], defaults[key]):
                settings = await availability.set_payment_settings(actor_id='synthetic-admin', **{key: enabled})
                assert settings[key] is enabled
                assert all(value is defaults[name] for name, value in settings.items() if name != key)
                assert (await client.systemconfig.find_unique(where={'id': 1})).offlineGiftEnabled is True
                assert (await client.systemconfig.find_unique(where={'id': 1})).offlineActivityEnabled is True
        assert await client.query_raw('SELECT * FROM user_wallets WHERE user_id=$1', user.id) == before
        row = await client.systemconfig.find_unique(where={'id': 1})
        assert row.realMoneyPaymentsEnabled is False and row.wechatPayPurchasesEnabled is False
        assert row.wechatAppPayEnabled is False and row.alipayPurchasesEnabled is True
        # 语音通话全局开关同样是之后新增的列：升级后默认关闭，切换只写它自己。
        from app.services.realtime_voice import feature_gate
        monkeypatch.setattr(feature_gate, 'db', client)
        assert await feature_gate.is_voice_call_enabled() is False
        await feature_gate.set_voice_call_enabled(enabled=True, actor_id='synthetic-admin')
        assert await feature_gate.is_voice_call_enabled() is True
        assert await availability.get_payment_settings() == defaults
        assert (await client.systemconfig.find_unique(where={'id': 1})).offlineGiftEnabled is True
        await feature_gate.set_voice_call_enabled(enabled=False, actor_id='synthetic-admin')
        assert await feature_gate.is_voice_call_enabled() is False
    finally:
        if client is not None: await client.disconnect()
        await admin.execute_raw(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        await admin.disconnect()
