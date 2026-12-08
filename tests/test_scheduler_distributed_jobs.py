from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest

from app.services.runtime.distributed_lock import DistributedLockNotAcquired
from jobs import scheduler as scheduler_mod


@asynccontextmanager
async def _lock_acquired(*_args, **_kwargs):
    yield True


@asynccontextmanager
async def _lock_busy(*_args, **_kwargs):
    raise DistributedLockNotAcquired("busy")
    yield


@pytest.mark.asyncio
async def test_run_distributed_job_executes_body_when_lock_acquired():
    body = AsyncMock()

    with patch.object(scheduler_mod, "distributed_lock", _lock_acquired):
        await scheduler_mod._run_distributed_job("job-a", 30, body)

    body.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_distributed_job_skips_when_lock_busy():
    body = AsyncMock()

    with patch.object(scheduler_mod, "distributed_lock", _lock_busy):
        await scheduler_mod._run_distributed_job("job-a", 30, body)

    body.assert_not_called()


def test_weekly_reflection_is_registered_through_distributed_wrapper():
    jobs = {job.id: job for job in scheduler_mod.scheduler_job_definitions()}
    assert jobs["weekly_reflection"].func is scheduler_mod._run_weekly_reflection


def test_runtime_job_queue_is_registered():
    jobs = {job.id: job for job in scheduler_mod.scheduler_job_definitions()}
    assert jobs["runtime_job_queue"].func is scheduler_mod._run_runtime_job_queue


async def _passthrough_job(name, ttl, fn, **kwargs):
    assert name == 'iap_notification_retry'
    await fn()


@pytest.mark.asyncio
@pytest.mark.parametrize('result,reported', [((3, 0), False), ((1, 2), True)])
async def test_iap_notification_retry_reports_only_when_still_failing(result, reported):
    with patch.object(scheduler_mod, '_run_distributed_job', new=_passthrough_job), \
         patch('app.services.payments.notifications.retry_failed_notifications', new=AsyncMock(return_value=result)), \
         patch.object(scheduler_mod, '_job_failed') as failed:
        await scheduler_mod._run_iap_notification_retry()
    assert failed.called is reported


async def _passthrough_wechat_job(name, ttl, fn, **kwargs):
    assert name == 'wechat_pay_reconcile'
    await fn()


@pytest.mark.asyncio
async def test_wechat_pay_reconcile_is_noop_when_disabled(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, 'wechatpay_enabled', False)
    with patch.object(scheduler_mod, '_run_distributed_job', new=AsyncMock()) as run:
        await scheduler_mod._run_wechat_pay_reconcile()
    run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('order_failed,notify_failed,refund_failed,reported', [
    (0, 0, 0, False), (1, 0, 0, True), (0, 2, 0, True), (0, 0, 1, True),
])
async def test_wechat_pay_reconcile_reports_only_when_still_failing(
        monkeypatch, order_failed, notify_failed, refund_failed, reported):
    from app.config import settings

    monkeypatch.setattr(settings, 'wechatpay_enabled', True)
    counts = {'scanned': 3, 'settled': 1, 'closed': 1, 'pending': 0, 'failed': order_failed}
    refunds = {'scanned': 1, 'settled': 0, 'pending': 1, 'failed': refund_failed}
    with patch.object(scheduler_mod, '_run_distributed_job', new=_passthrough_wechat_job), \
         patch('app.services.payments.wechat.reconcile.reconcile_pending_orders',
               new=AsyncMock(return_value=counts)), \
         patch('app.services.payments.wechat.reconcile.retry_failed_notifications',
               new=AsyncMock(return_value=(1, notify_failed))), \
         patch('app.services.payments.wechat.refunds.reconcile_pending_refunds',
               new=AsyncMock(return_value=refunds)), \
         patch.object(scheduler_mod, '_job_failed') as failed:
        await scheduler_mod._run_wechat_pay_reconcile()
    assert failed.called is reported


def test_wechat_pay_reconcile_is_registered():
    jobs = {job.id: job for job in scheduler_mod.scheduler_job_definitions()}
    assert jobs['wechat_pay_reconcile'].func is scheduler_mod._run_wechat_pay_reconcile


async def _passthrough_alipay_job(name, ttl, fn, **kwargs):
    assert name == 'alipay_reconcile'
    await fn()


@pytest.mark.asyncio
async def test_alipay_reconcile_is_noop_without_merchant_config(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, 'alipay_enabled', False)
    monkeypatch.setattr(settings, 'alipay_app_id', '')
    with patch.object(scheduler_mod, '_run_distributed_job', new=AsyncMock()) as run:
        await scheduler_mod._run_alipay_reconcile()
    run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('missing', [None, 'alipay_private_key_path', 'alipay_public_key_path'])
async def test_alipay_reconcile_runs_after_orders_are_switched_off_only_with_keys(
        monkeypatch, missing):
    """ALIPAY_ENABLED 只管下新单；已付款但丢了通知的在途订单还要靠对账到账。
    缺任何一把密钥时查单必然失败，不跑，免得每 5 分钟报一次警。"""
    from app.config import settings

    monkeypatch.setattr(settings, 'alipay_enabled', False)
    monkeypatch.setattr(settings, 'alipay_app_id', '2021000000000000')
    monkeypatch.setattr(settings, 'alipay_private_key_path', '/keys/app_private.pem')
    monkeypatch.setattr(settings, 'alipay_public_key_path', '/keys/alipay_public.pem')
    if missing:
        monkeypatch.setattr(settings, missing, '')
    with patch.object(scheduler_mod, '_run_distributed_job', new=AsyncMock()) as run:
        await scheduler_mod._run_alipay_reconcile()
    assert run.await_count == (0 if missing else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize('order_failed,notify_failed,refund_failed,reported', [
    (0, 0, 0, False), (1, 0, 0, True), (0, 2, 0, True), (0, 0, 1, True),
])
async def test_alipay_reconcile_reports_only_when_still_failing(
        monkeypatch, order_failed, notify_failed, refund_failed, reported):
    from app.config import settings

    monkeypatch.setattr(settings, 'alipay_enabled', True)
    monkeypatch.setattr(settings, 'alipay_app_id', '2021000000000000')
    monkeypatch.setattr(settings, 'alipay_private_key_path', '/keys/app_private.pem')
    monkeypatch.setattr(settings, 'alipay_public_key_path', '/keys/alipay_public.pem')
    counts = {'scanned': 2, 'settled': 1, 'closed': 1, 'pending': 0, 'failed': order_failed}
    with patch.object(scheduler_mod, '_run_distributed_job', new=_passthrough_alipay_job), \
         patch('app.services.payments.alipay.reconcile.reconcile_pending_orders',
               new=AsyncMock(return_value=counts)), \
         patch('app.services.payments.alipay.reconcile.retry_failed_notifications',
               new=AsyncMock(return_value=(1, notify_failed))), \
         patch('app.services.payments.alipay.refunds.reconcile_pending_refunds',
               new=AsyncMock(return_value={'scanned': 1, 'settled': 0, 'pending': 0,
                                           'failed': refund_failed})), \
         patch.object(scheduler_mod, '_job_failed') as failed:
        await scheduler_mod._run_alipay_reconcile()
    assert failed.called is reported


def test_alipay_reconcile_is_registered():
    jobs = {job.id: job for job in scheduler_mod.scheduler_job_definitions()}
    assert jobs['alipay_reconcile'].func is scheduler_mod._run_alipay_reconcile


async def _passthrough_bill_job(name, ttl, fn, **kwargs):
    assert name == 'payment_bill_reconcile'
    await fn()


@pytest.mark.asyncio
@pytest.mark.parametrize('wechat,alipay,expected', [
    (False, False, []),
    (True, False, ['wechat_pay']),
    (False, True, ['alipay']),
    (True, True, ['wechat_pay', 'alipay']),
])
async def test_payment_bill_reconcile_only_checks_configured_channels(
        monkeypatch, wechat, alipay, expected):
    from app.config import settings

    monkeypatch.setattr(settings, 'wechatpay_enabled', wechat)
    monkeypatch.setattr(settings, 'alipay_app_id', '2021000000000000' if alipay else '')
    monkeypatch.setattr(settings, 'alipay_private_key_path', '/keys/app_private.pem')
    monkeypatch.setattr(settings, 'alipay_public_key_path', '/keys/alipay_public.pem')
    counts = {'checked': 1, 'diffs': 0, 'pending': 0, 'failed': 0}
    reconcile = AsyncMock(return_value=counts)
    with patch.object(scheduler_mod, '_run_distributed_job', new=_passthrough_bill_job) as _, \
         patch('app.services.payments.bills.reconcile_recent', new=reconcile):
        await scheduler_mod._run_payment_bill_reconcile()
    assert [call.args[0] for call in reconcile.await_args_list] == expected


@pytest.mark.asyncio
async def test_payment_bill_reconcile_reports_failed_days(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, 'wechatpay_enabled', True)
    monkeypatch.setattr(settings, 'alipay_app_id', '')
    reconcile = AsyncMock(return_value={'checked': 0, 'diffs': 0, 'pending': 0, 'failed': 1})
    with patch.object(scheduler_mod, '_run_distributed_job', new=_passthrough_bill_job), \
         patch('app.services.payments.bills.reconcile_recent', new=reconcile), \
         patch.object(scheduler_mod, '_job_failed') as failed:
        await scheduler_mod._run_payment_bill_reconcile()
    assert failed.called


def test_payment_bill_reconcile_is_registered():
    jobs = {job.id: job for job in scheduler_mod.scheduler_job_definitions()}
    assert jobs['payment_bill_reconcile'].func is scheduler_mod._run_payment_bill_reconcile
