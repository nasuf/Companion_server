"""Job scheduler for periodic tasks.

Uses APScheduler for:
- Daily: L2 动态分数调整 (spec §1.5.2), reflection, 记忆衰减
- Weekly: weekly reflection, portrait update
"""

import asyncio
import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from app.config import settings
from app.observability.events import EVT_SCHEDULER_JOB
from app.redis_client import get_redis
from app.services.memory.lifecycle.hygiene import run_memory_hygiene
from app.services.memory.lifecycle.l2_dynamics import run_l2_adjustment
from app.services.reflection import run_weekly_reflection
from app.services.portrait import update_portrait_weekly
from app.services.schedule_domain.schedule import (
    generate_and_save_life_overview, generate_daily_schedule, get_cached_schedule,
    get_current_status, get_life_overview, has_cached_schedule, review_daily_schedule,
)
from app.services.mbti import get_mbti
from app.services.interaction.boundary import recover_patience_hourly
from app.services.relationship.intimacy import compute_growth_intimacy, compute_topic_intimacy
from app.services.proactive.orchestrator import scan_proactive_states
from app.services.interaction.delayed_queue import (
    enqueue_delayed_message, due_delayed_conversation_ids, flush_due_delayed_messages, merge_delayed_payloads,
    try_lock_conversation, unlock_conversation,
    mark_reply_inflight, clear_reply_inflight,
)
from app.services.interaction.user_turn_aggregation import scan_due_user_turns
from app.services.proactive.triggers import scan_triggers
from app.services.proactive.special_dates import scan_special_dates_today
from app.services.notifications.capsules import scan_ready_capsule_notifications
from app.services.notifications.dispatcher import dispatch_due_notifications
from app.services.music_status import scan_music_schedule_transitions
from app.services.last_will import dispatch_pending_last_will_deliveries, scan_due_last_wills
from app.services.account_deletion import purge_due as purge_due_account_deletions
from app.services.offline.activity_companion import scan_activity_companions
from app.services.offline.activity_service import auto_archive_due_activities
from app.services.offline.scheduler import scan_offline_triggers
from app.services.offline.providers.ali1688_token import refresh_access_token
from app.services.runtime.distributed_lock import (
    DistributedLockNotAcquired,
    DistributedLockUnavailable,
    distributed_lock,
)
from app.services.runtime.job_queue import process_runtime_jobs

logger = logging.getLogger(__name__)

# 全局时区必须显式给。APScheduler 缺省用**进程所在时区**, 而容器跑在 UTC ——
# 于是所有 cron 的 hour= 都被当成 UTC, 相当于比本意晚 8 小时执行。
#
# 生产实测的后果: 每日作息本该 03:30 生成, 实际 11:30 才跑; 也就是每天 00:00-11:30
# 之间当天没有作息表, 这段时间的聊天走缓存 miss 现场生成, 而那条路径不传
# lifeOverview, 必然退化成通用模板 —— agent 上午的作息不是它自己的。
#
# 15 个 cron 里此前只有 achievement_daily_rollup 一个显式传了 timezone=, 其余 14 个
# 全在漂。设在 scheduler 上而不是逐个 job 传, 是因为逐个传下次新增 job 还会漏。
scheduler = AsyncIOScheduler(timezone=settings.schedule_timezone)
_ACHIEVEMENT_ROLLUP_CHECKPOINT_KEY = "achievement:daily_rollup:last_success"

# 带 LLM 的夜间任务只覆盖最近这些天说过话的 agent。取 7 天是因为"周活跃"是产品
# 侧的常用口径, 而回归用户按需生成一份作息只多花约 6 秒 (且已在 WS 连接时后台
# 预热)。详见 _run_for_all_agents 的 active_within_days 说明。
LLM_CRON_ACTIVE_WINDOW_DAYS = 7


@dataclass
class _JobRun:
    """当前这一轮定时任务的运行态, 供 _job_failed 找到自己属于哪个任务."""

    name: str
    failed: bool = False


# 由 _run_distributed_job 设置, _job_failed 读取。
#
# 存在的理由: 成功和失败原本记在两个名字下 —— 外层用 job_name ('capsule_ready_
# notifications'), 任务体里的 _job_failed 用人类可读标签 ('Capsule ready
# notification scan')。于是"fail_at 比 ok_at 新说明这轮没干成"这条判读对全部 11
# 个任务都永远不成立, 生产上胶囊通知连着崩了一天也看不出来。
#
# 用 ContextVar 而不是把 11 处调用挨个改成蛇形名: 后者靠的是下次加任务的人记得
# 对齐, 这次就是这么错的。asyncio.create_task 会复制当前 context, 所以异步上报
# 也拿得到。
_current_job: ContextVar[_JobRun | None] = ContextVar("_current_job", default=None)


_active_jobs: dict[asyncio.Task, int] = {}


def active_scheduler_tasks() -> tuple[asyncio.Task, ...]:
    """Owned job tasks to drain before an independent role closes its DB."""
    return tuple(_active_jobs)


async def _run_distributed_job(
    job_name: str,
    ttl_s: int,
    fn: Callable[[], object],
    *,
    health_name: str | None = None,
) -> None:
    """Run one scheduler job once across all server instances.

    Development fails open so local Redis outages do not make cron debugging
    painful. Production fails closed: if Redis cannot provide the lock, the job
    skips instead of risking duplicate reminder/proactive sends.

    `health_name` 让同一个任务函数在不同触发方式下分开记健康, 而**共用同一把锁**。
    启动补跑就是这种情况: 它跟定时任务是同一件事 (必须互斥), 但发生在部署时刻而
    不是排程时刻 —— 记到同一个名下会把"上次成功"覆盖成部署时间, 于是每次部署都
    在健康表上留一条持续到次日的假"时刻偏移"。
    """
    run = _JobRun(name=health_name or job_name)
    token = _current_job.set(run)
    owner = asyncio.current_task()
    if owner is not None:
        _active_jobs[owner] = _active_jobs.get(owner, 0) + 1
    try:
        async with distributed_lock(
            f"scheduler:{job_name}",
            ttl_s=ttl_s,
            fail_open=not settings.is_production(),
        ):
            result = fn()
            if asyncio.iscoroutine(result):
                await result
            # 只有这一轮没有任何失败上报才算成功。任务体普遍自己 try/except 吞掉
            # 异常再调 _job_failed, 外层是看不到异常的 —— 若无条件记 ok, 失败和
            # 成功会写在同一秒, 判读永远读成健康。
            if not run.failed:
                await _record_job_outcome(run.name, ok=True)
    except DistributedLockNotAcquired:
        logger.debug(
            f"[CRON] {job_name} skipped: another instance holds the lock",
            extra={"event": EVT_SCHEDULER_JOB, "task_name": job_name, "phase": "skipped_lock"},
        )
    except DistributedLockUnavailable as e:
        logger.warning(
            f"[CRON] {job_name} skipped: distributed lock unavailable ({e})",
            extra={
                "event": EVT_SCHEDULER_JOB,
                "task_name": job_name,
                "phase": "skipped_lock_unavailable",
                "error_type": type(e).__name__,
            },
        )
    except Exception as e:
        # 任务体没自己兜住的异常。之前直接抛给 APScheduler, 健康记录里既没有 ok
        # 也没有 fail —— 表现成"很久没成功"却查不到原因。记完再抛, 不吞掉。
        _job_failed(job_name, e)
        raise
    finally:
        _current_job.reset(token)
        if owner in _active_jobs:
            _active_jobs[owner] -= 1
            if not _active_jobs[owner]:
                del _active_jobs[owner]


async def _run_local_job(job_name: str, fn: Callable[[], object]) -> None:
    """跑一个不需要跨实例互斥的任务, 但同样留下健康记录.

    有两个任务刻意不走分布式锁, 而且不能走: redis_health_recheck 要每个实例各自
    ping 自己的连接 (加锁会让其余实例永远不翻转健康标志), runtime_job_queue 是多
    实例并行消费同一个队列。

    但"不需要锁"不等于"不需要被观测"。这两个任务原本只在失败时留痕, 成功从不记录
    —— 于是健康表上永远是"未观测", 真死了也是同一个显示, 等于完全没有信号。而它们
    恰恰是频率最高的两个, 一停就该立刻看得出来。
    """
    run = _JobRun(name=job_name)
    token = _current_job.set(run)
    owner = asyncio.current_task()
    if owner is not None:
        _active_jobs[owner] = _active_jobs.get(owner, 0) + 1
    try:
        result = fn()
        if asyncio.iscoroutine(result):
            await result
        if not run.failed:
            await _record_job_outcome(job_name, ok=True)
    except Exception as e:
        _job_failed(job_name, e)
        raise
    finally:
        _current_job.reset(token)
        if owner in _active_jobs:
            _active_jobs[owner] -= 1
            if not _active_jobs[owner]:
                del _active_jobs[owner]


_JOB_HEALTH_KEY = "scheduler:health"
_JOB_HEALTH_TTL_S = 90 * 24 * 3600


async def _record_job_outcome(job_name: str, ok: bool, detail: str = "") -> None:
    """记下每个定时任务最近一次成功/失败的时刻.

    存在的理由: L2 动态分级 cron 因为一个 SQL 类型错每晚崩了几个月没人发现. 失败
    走 logger.warning, 成功则默认不出声 —— 于是"从来没成功过"和"这次没事可做"在
    日志里长得一模一样. 只看日志判断不了一个任务是不是活的.

    这里把两种结局都写进 Redis 哈希, 让"上次成功是什么时候"成为可查的事实. 记录
    失败本身不能再抛 —— 掩盖掉原始故障比丢一条健康数据更糟.
    """
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    field = "ok_at" if ok else "fail_at"
    try:
        redis = await get_redis()
        await redis.hset(_JOB_HEALTH_KEY, f"{job_name}:{field}", stamp)
        if not ok and detail:
            await redis.hset(_JOB_HEALTH_KEY, f"{job_name}:fail_reason", detail[:200])
        await redis.expire(_JOB_HEALTH_KEY, _JOB_HEALTH_TTL_S)
    except Exception:
        pass


def _job_failed(label: str, exc: BaseException) -> None:
    """定时任务失败的统一上报口.

    级别定在 error 而不是 warning: 一个定时任务失败意味着某个功能整块没运行, 而
    warning 在这个项目里量大到没人逐条看 —— L2 那次就是这么漏掉的.

    `label` 只用于日志可读性。健康记录一律落在 _run_distributed_job 声明的规范
    任务名下, 否则成功/失败会分记两处 (见 _current_job 的注释)。一个任务里可以有
    多个子步骤各带各的 label, 都归到同一个任务名, 具体是哪一步看 fail_reason。
    """
    run = _current_job.get()
    job_name = run.name if run is not None else label
    if run is not None:
        run.failed = True

    logger.error(
        f"[CRON] {label} failed: {exc}",
        extra={
            "event": EVT_SCHEDULER_JOB, "task_name": job_name,
            "phase": "failed", "error_type": type(exc).__name__,
        },
    )
    detail = str(exc) if label == job_name else f"{label}: {exc}"
    asyncio.create_task(_record_job_outcome(job_name, ok=False, detail=detail))


async def _recently_active_agent_ids(days: int) -> list[str]:
    """最近 `days` 天内有用户发过消息的 agent.

    走 messages 上的 (role, created_at) 索引, 扫描量由这几天的流量决定, 不随历史
    总量增长 —— 这是它能一直用下去的前提。
    """
    from app.db import db

    rows = await db.query_raw(
        """
        SELECT DISTINCT c.agent_id AS id
        FROM messages m
        JOIN conversations c ON c.id = m.conversation_id
        WHERE m.role = 'user'
          AND m.created_at > CURRENT_TIMESTAMP - ($1 || ' days')::interval
        """,
        str(int(days)),
    )
    return [r["id"] for r in rows if r.get("id")]


async def _run_for_all_agents(
    fn: Callable,
    concurrency: int = 3,
    task_name: str = "task",
    *,
    active_within_days: int | None = None,
) -> None:
    """Run an async function for all agents with concurrency control.

    每个 agent 起一个独立 usage session, cron 的 LLM 调用 (作息生成 / 画像更新 /
    月度 overview 等) 按 agent 维度落到 llm_usage 表 (scope=schedule_cron).
    无 LLM 调用的 cron (l2_adjustment 等) flush 返回 None, 不写空行.

    `active_within_days` 把范围收敛到最近还在说话的 agent。带 LLM 的夜间任务必须
    传它, 否则成本随**累计注册数**增长而不是随实际使用量:

        每 agent 每天约 6.5 次 cron LLM、100 秒串行延迟 (2026-07 实测)。并发 3 时,
        全部夜间任务在 648 个 agent 就超过 6 小时窗口, 2592 个就塞不进一天 ——
        按每周 2000 新用户是发布后第 1.3 周。而那时溢出的任务会全天候占用 LLM
        配额, 真正被拖慢的是白天在聊天的真实用户。

    休眠 agent 不预生成, 等用户回来时按需生成 (WS 连接即后台预热, 见 ws.py)。
    纯计算的任务 (亲密度/耐心恢复) 不传: 它们不烧 LLM, 而且漏算会让数值断档。
    """
    from app.db import db
    from app.observability import bind_context
    from app.services.agent_template.registry import get_template_owner_id
    from app.services.llm.usage_tracker import usage_session
    # Only run per-agent crons for real, active agents. Exclude:
    #  - archived/provisioning agents (no live schedule/memory should grow), and
    #  - the template agent (owned by the template system user) — it is a frozen
    #    clone source and must never accumulate its own daily schedule / self-
    #    memory summaries (those would otherwise be copied into every new clone).
    owner_id = await get_template_owner_id()
    where: dict = {"status": "active"}
    if owner_id:
        where["userId"] = {"not": owner_id}

    n_skipped = 0
    if active_within_days is not None:
        active_ids = await _recently_active_agent_ids(active_within_days)
        if not active_ids:
            logger.info(
                f"[CRON] {task_name} skipped: no agent active in the last "
                f"{active_within_days} days",
                extra={"event": EVT_SCHEDULER_JOB, "task_name": task_name,
                       "phase": "completed", "n_agents": 0, "n_failed": 0},
            )
            return
        n_all = await db.aiagent.count(where=where)
        where["id"] = {"in": active_ids}
        n_skipped = max(0, n_all - len(active_ids))

    agents = await db.aiagent.find_many(where=where)
    sem = asyncio.Semaphore(concurrency)
    n_total = len(agents)
    n_failed = 0
    started_at = asyncio.get_event_loop().time()

    logger.info(
        f"[CRON] {task_name} started for {n_total} agents"
        + (f" (跳过 {n_skipped} 个休眠)" if n_skipped else ""),
        extra={"event": EVT_SCHEDULER_JOB, "task_name": task_name,
               "phase": "started", "n_agents": n_total, "n_skipped": n_skipped},
    )

    async def _process(agent):
        nonlocal n_failed
        async with sem:
            async with usage_session(
                scope="schedule_cron", conversation_id=None,
                agent_id=agent.id, user_id=getattr(agent, "userId", None),
            ):
                # 绑 log 上下文 — 整个 cron 任务链 (生成作息/画像/记忆衰减) 的
                # log 都带 agent 字段, 便于 Axiom 按 agent 切分
                with bind_context(
                    agent_id=agent.id,
                    agent_name=getattr(agent, "name", None),
                    user_id=getattr(agent, "userId", None),
                ):
                    try:
                        await fn(agent)
                    except Exception as e:
                        n_failed += 1
                        logger.warning(
                            f"{task_name} failed for agent {agent.id}: {e}",
                            extra={"event": EVT_SCHEDULER_JOB, "task_name": task_name,
                                   "phase": "agent_failed",
                                   "error_type": type(e).__name__},
                        )

    await asyncio.gather(*[_process(a) for a in agents])

    elapsed = asyncio.get_event_loop().time() - started_at
    logger.info(
        f"[CRON] {task_name} done in {elapsed:.1f}s "
        f"({n_total - n_failed}/{n_total} ok)",
        extra={"event": EVT_SCHEDULER_JOB, "task_name": task_name,
               "phase": "completed", "n_agents": n_total, "n_failed": n_failed,
               "elapsed_sec": round(elapsed, 2)},
    )


def register_scheduler_jobs(scheduler):
    """Register definitions without starting timers or executing business tasks."""
    # Daily growth intimacy at 2 AM
    scheduler.add_job(
        _run_daily_intimacy,
        "cron",
        hour=2,
        minute=0,
        id="daily_intimacy",
        replace_existing=True,
    )

    # Achievement exact/end-of-day rollups shortly after local midnight.
    scheduler.add_job(
        _run_achievement_daily_rollup,
        "cron",
        hour=0,
        minute=5,
        timezone=settings.schedule_timezone,
        id="achievement_daily_rollup",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=6 * 3600,
    )
    scheduler.add_job(
        _run_achievement_daily_rollup,
        "date",
        run_date=datetime.now(ZoneInfo(settings.schedule_timezone))
        + timedelta(seconds=30),
        id="achievement_daily_rollup_startup_catchup",
        # 健康记录单独记名: 补跑发生在部署时刻, 记进定时任务名下会把"上次成功"
        # 覆盖掉, 每次部署都在健康表上留一条持续到次日的假"时刻偏移"。
        args=["achievement_daily_rollup_startup_catchup"],
        replace_existing=True,
    )

    # Weekly topic intimacy on Sunday at 2 AM
    scheduler.add_job(
        _run_weekly_topic_intimacy,
        "cron",
        day_of_week="sun",
        hour=2,
        minute=30,
        id="weekly_topic_intimacy",
        replace_existing=True,
    )

    # Daily L2 memory scoring adjustment at 2:30 AM (spec §1.5.2)
    scheduler.add_job(
        _run_l2_adjustment,
        "cron",
        hour=2,
        minute=30,
        id="l2_adjustment",
        replace_existing=True,
        max_instances=1,
    )

    # CLAUDE.md 权益项 3/4/6: VIP 每月发放 (2:45) → 到期清零 (2:50) →
    # 消耗品批次存量清理 (2:55)。顺序错开, 都在 L2 调整 (2:30) 之后。
    scheduler.add_job(
        _run_vip_monthly_grant,
        "cron",
        hour=2,
        minute=45,
        id="vip_monthly_grant",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _run_vip_expire_clear,
        "cron",
        hour=2,
        minute=50,
        id="vip_expire_clear",
        replace_existing=True,
        max_instances=1,
    )
    # Apple 通知处理失败只记 process_error 并回 200，Apple 不会重推；这里补处理。
    scheduler.add_job(
        _run_iap_notification_retry,
        "interval",
        minutes=10,
        id="iap_notification_retry",
        replace_existing=True,
        max_instances=1,
    )
    # 微信支付回调可能迟到或丢失；主动查单是权威真相，兼顾超时未付订单关单。
    scheduler.add_job(
        _run_wechat_pay_reconcile,
        "interval",
        minutes=5,
        id="wechat_pay_reconcile",
        replace_existing=True,
        max_instances=1,
    )
    # 支付宝通知同样可能迟到或丢失；官方要求主动查单兜底，兼顾超时未付订单关单。
    scheduler.add_job(
        _run_alipay_reconcile,
        "interval",
        minutes=5,
        id="alipay_reconcile",
        replace_existing=True,
        max_instances=1,
    )
    # 官方对账单 T+1 生成（微信 8~10 点、支付宝 9 点前）：上午核一次，下午补核没出的。
    scheduler.add_job(
        _run_payment_bill_reconcile,
        "cron",
        hour="10,15",
        minute=30,
        id="payment_bill_reconcile",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _run_expire_consumable_batches,
        "cron",
        hour=2,
        minute=55,
        id="expire_consumable_batches",
        replace_existing=True,
        max_instances=1,
    )

    # Weekly reflection on Sunday at 4 AM
    scheduler.add_job(
        _run_weekly_reflection,
        "cron",
        day_of_week="sun",
        hour=4,
        minute=0,
        id="weekly_reflection",
        replace_existing=True,
        max_instances=1,
    )

    # Weekly memory hygiene after reflection: conservative fact evolution and
    # duplicate cleanup inside each top-level memory category.
    scheduler.add_job(
        _run_memory_hygiene,
        "cron",
        day_of_week="sun",
        hour=4,
        minute=20,
        id="memory_hygiene",
        replace_existing=True,
        max_instances=1,
    )

    # 每周 L3 簇压缩 (周日 05:10, 排在 hygiene 之后)。两者都叫"整合"但做的事不同:
    # hygiene 合并近重复条目、跨全部层级; 这个只压缩 L3 的同题簇并归档原行。
    #
    # 2026-07-28 起默认开启 (settings.memory_consolidation_enabled)。它是唯一会
    # 归档原始数据的维护任务, 所以还有 MEMORY_CONSOLIDATION_WORKSPACES 白名单可以
    # 随时把范围缩回单个 workspace, 而不必整个关掉。
    scheduler.add_job(
        _run_memory_consolidation,
        "cron",
        day_of_week="sun",
        hour=5,
        minute=10,
        id="memory_consolidation",
        replace_existing=True,
        max_instances=1,
    )

    # 用户遗忘后重建画像 (每天 04:40): 旧画像可能复述已遗忘的内容。每对
    # (用户, agent) 一天最多重建一次, 一批有界, 积压由次日继续消化。
    scheduler.add_job(
        _run_portrait_forget_rebuild,
        "cron",
        hour=4,
        minute=40,
        id="portrait_forget_rebuild",
        replace_existing=True,
        max_instances=1,
    )

    # 遗忘后从 Trace / 镜像 / 消息元数据 / 待确认状态里清掉正文 (M02.04.05)。
    # 队列行入队 10 分钟后才处理, 让遗忘时正在进行的回合先写完 Trace。
    scheduler.add_job(
        _run_forget_scrub,
        "interval",
        minutes=5,
        id="memory_forget_scrub",
        replace_existing=True,
        max_instances=1,
    )

    # Weekly portrait update on Sunday at 3:45 AM (staggered from daily reflection)
    scheduler.add_job(
        _run_weekly_portraits,
        "cron",
        day_of_week="sun",
        hour=3,
        minute=45,
        id="weekly_portrait",
        replace_existing=True,
        max_instances=1,
    )

    # Daily schedule generation at 3:30 AM. spec Part 5 §4.3: 内部链式触发
    # special_dates_scan, 保证 scan 读当天新作息. max_instances=1 防 LLM 慢
    # 导致 3:30 跨日叠加.
    scheduler.add_job(
        _run_daily_schedules,
        "cron",
        hour=3,
        minute=30,
        id="daily_schedule",
        replace_existing=True,
        max_instances=1,
    )

    # Monthly life overview refresh on 1st at 5:30 AM
    scheduler.add_job(
        _run_monthly_overview_refresh,
        "cron",
        day=1,
        hour=5,
        minute=30,
        id="monthly_overview",
        replace_existing=True,
        max_instances=1,
    )

    # Daily schedule review at 4 AM
    scheduler.add_job(
        _run_schedule_review,
        "cron",
        hour=4,
        minute=0,
        id="schedule_review",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_proactive_orchestrator_scan,
        "interval",
        minutes=1,
        id="proactive_orchestrator_scan",
        replace_existing=True,
    )

    scheduler.add_job(
        _run_offline_companion_scan,
        "interval",
        minutes=1,
        id="offline_companion_scan",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_music_schedule_transition_scan,
        "interval",
        minutes=1,
        id="music_schedule_transition_scan",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_runtime_job_queue,
        "interval",
        seconds=5,
        id="runtime_job_queue",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_game_memory_sync_retry,
        "interval",
        minutes=1,
        id="game_memory_sync_retry",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_unbound_offering_reclaim,
        "interval",
        minutes=2,
        id="unbound_offering_reclaim",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_notification_dispatch,
        "interval",
        seconds=15,
        id="notification_dispatch",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_capsule_ready_notifications,
        "cron",
        hour=9,
        minute=0,
        id="capsule_ready_notifications",
        replace_existing=True,
        max_instances=1,
    )

    scheduler.add_job(
        _run_offline_trigger_scan,
        "cron",
        hour=10,
        minute=20,
        id="offline_trigger_scan",
        replace_existing=True,
        max_instances=1,
    )

    # 线下活动 24h 自动归档（spec §3.6）：每 30 分钟扫一次到期活动。
    scheduler.add_job(
        _run_offline_auto_archive,
        "cron",
        minute="*/30",
        id="offline_auto_archive",
        replace_existing=True,
        max_instances=1,
    )

    # Patience recovery every hour
    scheduler.add_job(
        _run_patience_recovery,
        "interval",
        hours=1,
        id="patience_recovery",
        replace_existing=True,
    )

    # Redis health recheck: flip app-level readonly mode as Redis recovers/fails
    scheduler.add_job(
        _run_redis_health_recheck,
        "interval",
        seconds=30,
        id="redis_health_recheck",
        replace_existing=True,
    )

    # spec §1.4: 后台定时任务每秒扫描延迟队列
    scheduler.add_job(
        _run_aggregation_scan,
        "interval",
        seconds=1,
        id="aggregation_scan",
        replace_existing=True,
        max_instances=1,  # prevent "max instances reached" warning
    )

    # §9.5: Time trigger scan — 15 秒一次. 之前 1 分钟一次, 配合 reminder
    # "不早响"策略导致 "两分钟后" 的提醒最坏延迟可达 1 分钟. 15s 把最坏延迟
    # 压到 15s, 同时 DB 查询负担可控 (find_many 在 ±15s 窗口, isActive=true
    # 的 timetrigger 数量级很小).
    scheduler.add_job(
        _run_trigger_scan,
        "interval",
        seconds=15,
        id="trigger_scan",
        replace_existing=True,
        # D2: 多实例错峰 — 无 jitter 时所有实例同刻抢分布式锁 (thundering herd).
        # ±3s 不影响 reminder 最坏延迟量级 (15s → 18s), 换取锁竞争均摊.
        jitter=3,
    )

    scheduler.add_job(
        _run_account_deletion_purge,
        "interval",
        minutes=30,
        id="account_deletion_purge",
        replace_existing=True,
        max_instances=1,
        jitter=120,
    )

    scheduler.add_job(
        _run_last_will_scan,
        "interval",
        hours=1,
        id="last_will_scan",
        replace_existing=True,
        max_instances=1,
        jitter=300,
    )

    scheduler.add_job(
        _run_last_will_dispatch,
        "interval",
        minutes=5,
        id="last_will_dispatch",
        replace_existing=True,
        max_instances=1,
        jitter=60,
    )

    # Part 5 §2.1: NTP 校准每 6 小时跑一次
    scheduler.add_job(
        _run_ntp_calibration,
        "cron",
        hour="*/6",
        minute=15,
        id="ntp_calibration",
        replace_existing=True,
    )

    # 节假日 DB 不走定时 cron, 也不走后端批量 refresh: 年度变化 (国务院
    # 11-12 月发布次年安排), 运营需要时在 admin UI "查询外部源" 拉候选挑
    # 选保存即可 — preview + bulk_save 工作流覆盖所有使用场景.

    # 1688 access_token 每 6 小时刷新一次 (token 有效期通常 1 天, 提前续期防过期).
    # 仅在启用 ali1688 provider 时实际执行刷新, 否则空跑跳过.
    scheduler.add_job(
        _run_ali1688_token_refresh,
        "interval",
        hours=6,
        id="ali1688_token_refresh",
        replace_existing=True,
        max_instances=1,
    )

    # 本地 trace 采集保留期清理: 删除超过 trace_retention_days 的 trace_runs 行.
    # 被查看过的 trace 已物化进 message_traces 镜像, 不受影响. 凌晨 5:10 错开
    # 其他日任务 (schedule 3:30 / review 4:00 / hygiene 4:20).
    scheduler.add_job(
        _run_trace_retention,
        "cron",
        hour=5,
        minute=10,
        id="trace_retention",
        replace_existing=True,
        max_instances=1,
    )

    # 真人判定信号 (IP 哈希/归属地、输入耗时) 保留 180 天, 05:20 清理过期行。
    scheduler.add_job(
        _run_authenticity_retention,
        "cron",
        hour=5,
        minute=20,
        id="authenticity_retention",
        replace_existing=True,
        max_instances=1,
    )

    # 数据不变量巡检: 抓"任务报成功但没干成事"。放在 06:00, 夜里的日任务全部跑完
    # 之后, 这时候查到的缺失才是真缺失。
    scheduler.add_job(
        _run_invariant_checks,
        "cron",
        hour=6,
        minute=0,
        id="invariant_checks",
        replace_existing=True,
        max_instances=1,
    )

    # 回复效果指标预热: 紧跟不变量巡检, 同属"昨天到底发生了什么"的日终结算。
    scheduler.add_job(
        _run_effect_refresh,
        "cron",
        hour=6,
        minute=20,
        id="effect_refresh",
        replace_existing=True,
        max_instances=1,
    )

    # 主回复重复表述打分 (CHAT01.10.1): 04:10 给昨天 (及一周内缺的日子) 打分, 赶在
    # 04:40 统计派生表重算之前, 让昨天的指标和复核清单当晚就有。
    scheduler.add_job(
        _run_reply_repetition_scoring,
        "cron",
        hour=4,
        minute=10,
        id="reply_repetition_scoring",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=6 * 3600,
    )

    # 内测统计派生表 (UXM01.02): 04:40 重算最近 3 个已结束的日子和今天, 顺带修补
    # 90 天内缺失或口径过期的日子。排在夜间记忆任务之后、06:00 不变量巡检之前,
    # 巡检时"昨日统计已定型"才查得到今晚这一轮的结果。
    scheduler.add_job(
        _run_daily_facts,
        "cron",
        hour=4,
        minute=40,
        id="daily_facts",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=6 * 3600,
    )
    # 启动补算: 首次上线即从最早数据回填; 之后只补缺失或过期的日子, 通常无事可做。
    scheduler.add_job(
        _run_daily_facts,
        "date",
        run_date=datetime.now(ZoneInfo(settings.schedule_timezone)) + timedelta(seconds=90),
        id="daily_facts_startup_catchup",
        args=["daily_facts_startup_catchup"],
        replace_existing=True,
    )

    # The tick only dispatches an isolated, cluster-leased administrator job.
    scheduler.add_job(_run_quality_evaluation,'interval',seconds=60,id='quality_evaluation',
                      replace_existing=True,max_instances=1,coalesce=True)


def setup_scheduler(*, role="integrated"):
    """Start explicitly selected timers. Independent scheduler excludes consumers."""
    if role not in {"integrated", "scheduler"}:
        raise ValueError("This process may not start the business scheduler")
    register_scheduler_jobs(scheduler)
    if role == "scheduler":
        scheduler.remove_job("runtime_job_queue")
        scheduler.remove_job("redis_health_recheck")
    scheduler.start()
    logger.info("Job scheduler started (role=%s)", role)


def scheduler_job_definitions():
    """Full deployment inventory for API/CLI health reports without a live timer."""
    from apscheduler.triggers.date import DateTrigger

    definitions = AsyncIOScheduler(timezone=settings.schedule_timezone)
    register_scheduler_jobs(definitions)
    return [job for job in definitions.get_jobs() if not isinstance(job.trigger, DateTrigger)]


async def _run_portrait_forget_rebuild():
    from app.services.portrait import rebuild_portraits_after_forget

    await _run_distributed_job("portrait_forget_rebuild", 3600, rebuild_portraits_after_forget)


async def _run_forget_scrub():
    from app.services.memory.interaction.forget_scrub import scrub_forgotten_text

    await _run_distributed_job("memory_forget_scrub", 600, scrub_forgotten_text)


async def _run_weekly_portraits():
    await _run_distributed_job(
        "weekly_portrait",
        3600,
        lambda: _run_for_all_agents(
            lambda a: update_portrait_weekly(a.userId, a.id),
            concurrency=3, task_name="Portrait update",
            active_within_days=LLM_CRON_ACTIVE_WINDOW_DAYS,
        ),
    )


async def _run_achievement_daily_rollup(health_name: str = "achievement_daily_rollup"):
    """成就每日汇总。

    定时触发和启动补跑共用这个函数, 靠 health_name 区分健康记录 —— 锁名保持一致
    以确保两者互斥。详见 _run_distributed_job 的 health_name 说明。
    """
    async def _body():
        from app.services.achievements.mode import achievement_evaluation_enabled
        from app.services.achievements.service import run_daily_rollup

        if not await achievement_evaluation_enabled():
            # "off" freezes the checkpoint so a later re-enable replays the
            # missed days via the existing catch-up loop below.
            logger.info(
                "Achievement daily rollup skipped: achievement_mode=off "
                "(checkpoint frozen for catch-up)"
            )
            return

        target_day = (
            datetime.now(ZoneInfo(settings.schedule_timezone)).date()
            - timedelta(days=1)
        )
        redis = None
        try:
            redis = await get_redis()
            raw_checkpoint = await redis.get(_ACHIEVEMENT_ROLLUP_CHECKPOINT_KEY)
        except Exception as e:
            logger.warning(f"Achievement rollup checkpoint unavailable: {e}")
            raw_checkpoint = None

        checkpoint_text = (
            raw_checkpoint.decode()
            if isinstance(raw_checkpoint, bytes)
            else str(raw_checkpoint or "")
        )
        try:
            last_success = date.fromisoformat(checkpoint_text)
        except ValueError:
            last_success = None

        if last_success and last_success >= target_day:
            return
        first_day = target_day if last_success is None else last_success + timedelta(days=1)
        if (target_day - first_day).days > 365:
            first_day = target_day - timedelta(days=365)
            logger.warning("Achievement rollup catch-up capped at 366 days")

        current_day = first_day
        while current_day <= target_day:
            local_day = datetime.combine(
                current_day,
                time.min,
                tzinfo=ZoneInfo(settings.schedule_timezone),
            )
            await run_daily_rollup(local_day)
            if redis is not None:
                await redis.set(
                    _ACHIEVEMENT_ROLLUP_CHECKPOINT_KEY,
                    current_day.isoformat(),
                )
            current_day += timedelta(days=1)

    await _run_distributed_job(
        "achievement_daily_rollup", 1800, _body, health_name=health_name,
    )


async def _run_weekly_reflection():
    await _run_distributed_job("weekly_reflection", 7200, run_weekly_reflection)


async def _run_daily_schedules():
    async def _body():
        async def _gen(agent):
            # 午夜后有人聊天时, 消息路径已经现场生成了今天的作息, AI 也照着它说过
            # 话了。这里再生成一份会把它整份换掉 —— 刚说「明早要去车间」, 天亮后顶部
            # 和回复却换成了另一套安排。
            if await has_cached_schedule(agent.id):
                return
            overview = await get_life_overview(agent.id)
            mbti = get_mbti(agent)
            await generate_daily_schedule(
                agent.id, agent.name, mbti,
                life_overview=overview, user_id=agent.userId,
            )

        await _run_for_all_agents(
            _gen, concurrency=3, task_name="Daily schedule",
            active_within_days=LLM_CRON_ACTIVE_WINDOW_DAYS,
        )

        # spec Part 5 §4.3: "每日凌晨**生成 AI 作息表时**" 触发特殊日期扫描.
        # 链式 await 保证 scan 一定读到当天新作息 (不是昨天 cache).
        # 历史: 独立 cron 在 3:35 跑, 若 daily_schedule 慢于 5 min 仍读旧 cache.
        try:
            await scan_special_dates_today()
        except Exception as e:
            _job_failed("Special dates scan (chained)", e)

    await _run_distributed_job("daily_schedule", 7200, _body)


async def _run_monthly_overview_refresh():
    async def _refresh(agent):
        await generate_and_save_life_overview(agent)

    await _run_distributed_job(
        "monthly_overview",
        7200,
        lambda: _run_for_all_agents(
            _refresh, concurrency=2, task_name="Monthly overview",
            active_within_days=LLM_CRON_ACTIVE_WINDOW_DAYS,
        ),
    )


async def _run_schedule_review():
    await _run_distributed_job(
        "schedule_review",
        3600,
        lambda: _run_for_all_agents(
            lambda a: review_daily_schedule(a.id, a.userId, a.name),
            concurrency=3, task_name="Schedule review",
            active_within_days=LLM_CRON_ACTIVE_WINDOW_DAYS,
        ),
    )


async def _run_proactive_orchestrator_scan():
    """扫描主动状态机。第一阶段仅做区间推进和互斥检查。"""
    async def _body():
        try:
            await scan_proactive_states()
        except Exception as e:
            _job_failed("Proactive orchestrator scan", e)

    await _run_distributed_job("proactive_orchestrator_scan", 55, _body)


async def _run_music_schedule_transition_scan():
    async def _body():
        try:
            await scan_music_schedule_transitions()
        except Exception as e:
            _job_failed("Music schedule transition scan", e)

    await _run_distributed_job("music_schedule_transition_scan", 55, _body)


async def _run_runtime_job_queue():
    """消费运行时任务队列.

    走 _run_local_job 而非 _run_distributed_job: 多个实例并行消费同一个队列是设计
    如此, 加锁反而会把吞吐压到单实例。
    """
    async def _body():
        try:
            processed = await process_runtime_jobs(max_jobs=20)
            if processed:
                logger.info(
                    f"[CRON] runtime job queue processed {processed} jobs",
                    extra={
                        "event": EVT_SCHEDULER_JOB,
                        "task_name": "runtime_job_queue",
                        "phase": "completed",
                        "processed": processed,
                    },
                )
        except Exception as e:
            # 这里原本是裸 logger.warning: 失败不上报健康记录, 也不按 error 级别
            # 出现 —— 跟当年 L2 动态分级崩几个月没人发现是同一个写法。
            _job_failed("Runtime job queue scan", e)
        # The SQL outbox must not block unrelated Redis jobs during a database
        # outage. Each failure still participates in scheduler health reporting.
        try:
            from app.services.location_memory import dispatch_location_events
            await dispatch_location_events(limit=10)
        except Exception as e:
            _job_failed("Location memory dispatch", e)
        try:
            from app.services.offline.arrival_followups import dispatch_arrival_followups, prune_arrival_followups
            await dispatch_arrival_followups(limit=10)
            await prune_arrival_followups()
        except Exception as e:
            _job_failed("Offline arrival dispatch", e)
        try:
            from app.services.runtime.message_followups import dispatch_message_followups, prune_message_followups
            await dispatch_message_followups(limit=10)
            await prune_message_followups()
        except Exception as e:
            _job_failed("Message statistics dispatch", e)
        try:
            from app.services.runtime.turn_followups import dispatch_turn_followups, prune_turn_followups
            await dispatch_turn_followups(limit=10)
            await prune_turn_followups()
        except Exception as e:
            _job_failed("Turn statistics dispatch", e)


    await _run_local_job("runtime_job_queue", _body)


async def _run_notification_dispatch():
    async def _body():
        try:
            processed = await dispatch_due_notifications()
            if processed:
                logger.info(f"[CRON] notification dispatch processed {processed} events")
        except Exception as e:
            _job_failed("Notification dispatch", e)

    await _run_distributed_job("notification_dispatch", 120, _body)


async def _run_capsule_ready_notifications():
    async def _body():
        try:
            processed = await scan_ready_capsule_notifications()
            if processed:
                logger.info(f"[CRON] capsule ready notifications queued for {processed} scopes")
        except Exception as e:
            _job_failed("Capsule ready notification scan", e)

    await _run_distributed_job("capsule_ready_notifications", 1800, _body)


async def _run_offline_trigger_scan():
    async def _body():
        try:
            stats = await scan_offline_triggers()
            if stats.get("activities") or stats.get("gifts") or stats.get("failed"):
                logger.info(f"[CRON] offline trigger scan: {stats}")
        except Exception as e:
            _job_failed("Offline trigger scan", e)

    await _run_distributed_job("offline_trigger_scan", 3600, _body)


async def _run_offline_companion_scan():
    async def _body():
        try:
            stats = await scan_activity_companions()
            if stats.get("sent") or stats.get("failed"):
                logger.info(f"[CRON] offline companion scan: {stats}")
            if stats.get("failed"):
                _job_failed(
                    "Offline companion scan",
                    RuntimeError(
                        f"{stats['failed']} activity companion item(s) failed"
                    ),
                )
        except Exception as e:  # noqa: BLE001 - scheduler boundary
            _job_failed("Offline companion scan", e)

    await _run_distributed_job("offline_companion_scan", 55, _body)


async def _run_offline_auto_archive():
    async def _body():
        try:
            stats = await auto_archive_due_activities()
            if stats.get("archived"):
                logger.info(f"[CRON] offline auto-archive: {stats}")
        except Exception as e:
            _job_failed("Offline auto archive", e)

    await _run_distributed_job("offline_auto_archive", 1800, _body)


async def _run_l2_adjustment():
    """Spec §1.5.2: recalculate L2 scores, promote/demote.

    Both outcomes are logged on purpose. This job crashed on a SQL type error
    every night for months and nobody noticed, because failure went out at
    warning level and success only spoke up when something was promoted or
    demoted — so a job that had never once worked looked exactly like a job
    with nothing to do. Now silence in the logs means the job did not run at
    all, which is a signal rather than the normal case.
    """
    async def _body():
        try:
            from app.services.memory.lifecycle.lazy_update import purge_usage_receipts

            stats = await run_l2_adjustment()
            swept = {"scanned": stats["total"]}
            await purge_usage_receipts()
            from app.services.memory.lifecycle.capacity import reclaim_consolidated_embeddings

            stats["reclaimed_vectors"] = await reclaim_consolidated_embeddings()
            logger.info(
                f"[CRON] l2_adjustment ok: swept={swept.get('scanned', 0)} {stats}",
                extra={"event": EVT_SCHEDULER_JOB, "task_name": "l2_adjustment",
                       "phase": "ok", "adjusted": stats.get("adjusted", 0),
                       "promoted": stats.get("promoted", 0),
                       "demoted": stats.get("demoted", 0),
                       "swept": swept.get("scanned", 0)},
            )
        except Exception as e:
            logger.error(
                f"[CRON] l2_adjustment failed: {e}",
                extra={"event": EVT_SCHEDULER_JOB, "task_name": "l2_adjustment",
                       "phase": "failed", "error_type": type(e).__name__},
            )
            _job_failed("l2_adjustment", e)
            raise


    await _run_distributed_job("l2_adjustment", 3600, _body)


async def _run_memory_hygiene():
    """Run weekly memory duplicate cleanup, fact evolution, and log retention."""
    async def _body():
        try:
            stats = await run_memory_hygiene()
            if stats.get("archived") or stats.get("merged") or stats.get("updated"):
                logger.info(f"Memory hygiene: {stats}")
        except Exception as e:
            _job_failed("Memory hygiene", e)
        # Retention rides the same weekly slot: purge stale `access` changelog
        # rows (13 months+). Non-access operations are kept forever (audit).
        try:
            from app.services.memory.lifecycle.changelog_retention import (
                purge_stale_access_changelog,
            )
            await purge_stale_access_changelog()
        except Exception as e:
            _job_failed("Access changelog purge", e)

    await _run_distributed_job("memory_hygiene", 7200, _body)


async def _run_memory_consolidation():
    """Phase 2: weekly L3 cluster compression (flag-gated, template-excluded)."""
    from app.config import settings

    if not settings.memory_consolidation_enabled:
        logger.debug("memory consolidation disabled (MEMORY_CONSOLIDATION_ENABLED=false)")
        return

    async def _body():
        from app.services.memory.lifecycle.consolidation import (
            compress_l3_clusters_for_workspace,
        )
        from app.services.workspace.workspaces import resolve_workspace_id

        # 灰度白名单 —— 整合是唯一会归档原始数据的维护任务, 直接全量开等于拿所有
        # 用户的记忆做第一次真实验证。
        canary = {
            w.strip() for w in settings.memory_consolidation_workspaces.split(",")
            if w.strip()
        }
        if canary:
            logger.info(f"[CRON] memory consolidation limited to {len(canary)} workspace(s)")

        async def _one(agent):
            workspace_id = await resolve_workspace_id(
                user_id=agent.userId, agent_id=agent.id,
            )
            if not workspace_id or (canary and workspace_id not in canary):
                return
            await compress_l3_clusters_for_workspace(
                user_id=agent.userId, workspace_id=workspace_id,
            )

        # _run_for_all_agents already excludes the template agent + non-active.
        await _run_for_all_agents(
            _one, concurrency=2, task_name="Memory consolidation",
            active_within_days=LLM_CRON_ACTIVE_WINDOW_DAYS,
        )

    await _run_distributed_job("memory_consolidation", 7200, _body)


async def _run_vip_monthly_grant():
    """CLAUDE.md 权益项 3/4/6: VIP 每月发放限时钞票+音乐畅听券+补签卡.

    发放锚点是 vip_last_grant_at + 30 天 (不是自然月) —— 本项目不含真实订阅
    支付, VIP 主要来自 30 天体验或后台手动发放, 用自然月会让跨月的体验期在
    月初重复发放一次。见 app/services/vip/grants.py 顶部注释。
    """
    from app.services.vip.grants import due_for_monthly_grant, grant_monthly

    async def _body():
        granted = 0
        failed = 0
        while True:
            user_ids = await due_for_monthly_grant(limit=200)
            if not user_ids:
                break
            for user_id in user_ids:
                try:
                    await grant_monthly(user_id)
                    granted += 1
                except Exception as e:
                    failed += 1
                    _job_failed(f"VIP monthly grant user={user_id[:8]}", e)
            if len(user_ids) < 200:
                break
        logger.info(
            f"[CRON] vip_monthly_grant ok: granted={granted} failed={failed}",
            extra={"event": EVT_SCHEDULER_JOB, "task_name": "vip_monthly_grant",
                   "phase": "ok", "granted": granted, "failed": failed},
        )

    await _run_distributed_job("vip_monthly_grant", 3600, _body)


async def _run_vip_expire_clear():
    """CLAUDE.md 权益项 3/4/6: VIP 过期清零限时钞票 + 失效 vip_grant 消耗品批次.

    赠送类资源不结转 —— 过期即清零/失效, 与自购的永久钞票/无过期道具区分。
    """
    from app.services.vip.grants import clear_on_lapse, due_for_expire_clear

    async def _body():
        cleared = 0
        failed = 0
        while True:
            user_ids = await due_for_expire_clear(limit=200)
            if not user_ids:
                break
            for user_id in user_ids:
                try:
                    await clear_on_lapse(user_id)
                    cleared += 1
                except Exception as e:
                    failed += 1
                    _job_failed(f"VIP expire clear user={user_id[:8]}", e)
            if len(user_ids) < 200:
                break
        logger.info(
            f"[CRON] vip_expire_clear ok: cleared={cleared} failed={failed}",
            extra={"event": EVT_SCHEDULER_JOB, "task_name": "vip_expire_clear",
                   "phase": "ok", "cleared": cleared, "failed": failed},
        )

    await _run_distributed_job("vip_expire_clear", 3600, _body)


async def _run_iap_notification_retry():
    """重放处理失败的 App Store Server Notifications（续费/退款到账补偿）."""
    from app.services.payments.notifications import retry_failed_notifications

    async def _body():
        ok, failed = await retry_failed_notifications(limit=50)
        if failed:
            _job_failed(
                "IAP notification retry",
                RuntimeError(f"{failed} notification(s) still failing"),
            )
        logger.info(
            f"[CRON] iap_notification_retry ok: ok={ok} failed={failed}",
            extra={"event": EVT_SCHEDULER_JOB, "task_name": "iap_notification_retry",
                   "phase": "ok", "retried_ok": ok, "failed": failed},
        )

    await _run_distributed_job("iap_notification_retry", 600, _body)


async def _run_wechat_pay_reconcile():
    """微信支付兜底: 主动查单结算丢失回调 + 关掉超时未付订单 + 重放失败回调."""
    from app.config import settings

    if not settings.wechatpay_enabled:
        return

    from app.services.payments.wechat.reconcile import (
        reconcile_pending_orders,
        retry_failed_notifications,
    )
    from app.services.payments.wechat.refunds import reconcile_pending_refunds

    async def _body():
        counts = await reconcile_pending_orders(limit=100)
        retried_ok, retried_failed = await retry_failed_notifications(limit=50)
        refund_counts = await reconcile_pending_refunds(limit=50)
        if counts["failed"] or retried_failed or refund_counts["failed"]:
            _job_failed(
                "WeChat pay reconcile",
                RuntimeError(
                    f"{counts['failed']} order(s), {retried_failed} notification(s) and "
                    f"{refund_counts['failed']} refund(s) still failing"
                ),
            )
        logger.info(
            "[CRON] wechat_pay_reconcile ok: settled=%s closed=%s pending=%s "
            "failed=%s retried_ok=%s retried_failed=%s",
            counts["settled"],
            counts["closed"],
            counts["pending"],
            counts["failed"],
            retried_ok,
            retried_failed,
            extra={
                "event": EVT_SCHEDULER_JOB,
                "task_name": "wechat_pay_reconcile",
                "phase": "ok",
                **counts,
                "retried_ok": retried_ok,
                "retried_failed": retried_failed,
                "refunds_settled": refund_counts["settled"],
                "refunds_pending": refund_counts["pending"],
                "refunds_failed": refund_counts["failed"],
            },
        )

    await _run_distributed_job("wechat_pay_reconcile", 280, _body)


def _alipay_query_configured(settings) -> bool:
    """查单 / 下账单需要的 appid 与两把密钥都配着（与下单开关 ALIPAY_ENABLED 无关）。"""
    return all(
        value.strip()
        for value in (
            settings.alipay_app_id,
            settings.alipay_private_key_path,
            settings.alipay_public_key_path,
        )
    )


async def _run_payment_bill_reconcile():
    """下载微信 / 支付宝官方对账单与我方订单、退款单核对，差异落库供后台处理。

    只核对、不改账。渠道没配齐（查不了账单）就跳过该渠道。
    """
    from app.config import settings
    from app.services.payments import bills

    channels = []
    if settings.wechatpay_enabled:
        channels.append("wechat_pay")
    if _alipay_query_configured(settings):
        channels.append("alipay")
    if not channels:
        return

    async def _body():
        for channel in channels:
            counts = await bills.reconcile_recent(channel)
            if counts["failed"]:
                _job_failed(
                    f"Payment bill reconcile {channel}",
                    RuntimeError(f"{counts['failed']} bill day(s) failed to download or parse"),
                )
            logger.info(
                "[CRON] payment_bill_reconcile %s: checked=%s diffs=%s pending=%s failed=%s",
                channel,
                counts["checked"],
                counts["diffs"],
                counts["pending"],
                counts["failed"],
                extra={
                    "event": EVT_SCHEDULER_JOB,
                    "task_name": "payment_bill_reconcile",
                    "phase": "ok",
                    "channel": channel,
                    **counts,
                },
            )

    await _run_distributed_job("payment_bill_reconcile", 600, _body)


async def _run_alipay_reconcile():
    """支付宝兜底: 主动查单结算丢失通知 + 关掉超时未付订单 + 重放失败通知.

    ALIPAY_ENABLED 只管能不能下新单。关掉它时可能还有已付款、但通知丢了的
    在途订单，所以只要查单需要的 appid 与两把密钥都还配着就继续对账；缺任何
    一项时查单必然失败，跑了只会每 5 分钟报一次警。
    """
    from app.config import settings

    if not _alipay_query_configured(settings):
        return

    from app.services.payments.alipay.reconcile import (
        reconcile_pending_orders,
        retry_failed_notifications,
    )
    from app.services.payments.alipay.refunds import reconcile_pending_refunds

    async def _body():
        counts = await reconcile_pending_orders(limit=100)
        retried_ok, retried_failed = await retry_failed_notifications(limit=50)
        refund_counts = await reconcile_pending_refunds(limit=50)
        if counts["failed"] or retried_failed or refund_counts["failed"]:
            _job_failed(
                "Alipay reconcile",
                RuntimeError(
                    f"{counts['failed']} order(s), {retried_failed} notification(s) and "
                    f"{refund_counts['failed']} refund(s) still failing"
                ),
            )
        logger.info(
            "[CRON] alipay_reconcile ok: settled=%s closed=%s pending=%s "
            "failed=%s retried_ok=%s retried_failed=%s refunds_settled=%s "
            "refunds_pending=%s refunds_failed=%s",
            counts["settled"],
            counts["closed"],
            counts["pending"],
            counts["failed"],
            retried_ok,
            retried_failed,
            refund_counts["settled"],
            refund_counts["pending"],
            refund_counts["failed"],
            extra={
                "event": EVT_SCHEDULER_JOB,
                "task_name": "alipay_reconcile",
                "phase": "ok",
                **counts,
                "retried_ok": retried_ok,
                "retried_failed": retried_failed,
                "refunds_settled": refund_counts["settled"],
                "refunds_pending": refund_counts["pending"],
                "refunds_failed": refund_counts["failed"],
            },
        )

    await _run_distributed_job("alipay_reconcile", 280, _body)


async def _run_expire_consumable_batches():
    """存量清理: 惰性过滤 (WHERE expires_at > now()) 已保证读路径正确性, 这里
    只是把早已作废的批次行清零, 避免表无限增长。
    """
    from app.db import db

    async def _body():
        result = await db.execute_raw(
            """
            UPDATE user_consumable_batch
            SET quantity = 0
            WHERE quantity > 0 AND expires_at IS NOT NULL AND expires_at <= CURRENT_TIMESTAMP
            """,
        )
        logger.info(
            f"[CRON] expire_consumable_batches ok: {result}",
            extra={"event": EVT_SCHEDULER_JOB, "task_name": "expire_consumable_batches",
                   "phase": "ok"},
        )

    await _run_distributed_job("expire_consumable_batches", 3600, _body)


async def _run_daily_intimacy():
    await _run_distributed_job(
        "daily_intimacy",
        3600,
        lambda: _run_for_all_agents(
            lambda a: compute_growth_intimacy(a.id, a.userId, a.createdAt),
            concurrency=3, task_name="Growth intimacy",
        ),
    )


async def _run_weekly_topic_intimacy():
    await _run_distributed_job(
        "weekly_topic_intimacy",
        3600,
        lambda: _run_for_all_agents(
            lambda a: compute_topic_intimacy(a.id, a.userId, a.createdAt),
            concurrency=3, task_name="Topic intimacy",
        ),
    )


async def _run_patience_recovery():
    await _run_distributed_job(
        "patience_recovery",
        900,
        lambda: _run_for_all_agents(
            lambda a: recover_patience_hourly(a.id, a.userId),
            concurrency=5, task_name="Patience recovery",
        ),
    )


async def _run_trigger_scan():
    """§9.5: 扫描到期的时间触发器。"""
    async def _body():
        try:
            await scan_triggers()
        except Exception as e:
            _job_failed("Trigger scan", e)

    await _run_distributed_job("trigger_scan", 120, _body)


async def _run_account_deletion_purge():
    """冷静期满的自助注销申请: 彻底删除账号全部数据。"""
    async def _body():
        try:
            stats = await purge_due_account_deletions()
            if stats.get("due"):
                logger.info(f"Account deletion purge: {stats}")
        except Exception as e:
            _job_failed("Account deletion purge", e)

    await _run_distributed_job("account_deletion_purge", 1800, _body)


async def _run_last_will_scan():
    """Scan inactive-login last wills and create pending deliveries."""
    async def _body():
        try:
            stats = await scan_due_last_wills()
            if stats.get("triggered") or stats.get("deliveries"):
                logger.info(f"Last will scan: {stats}")
        except Exception as e:
            _job_failed("Last will scan", e)

    await _run_distributed_job("last_will_scan", 3600, _body)


async def _run_last_will_dispatch():
    """Send SMS for pending last-will contact deliveries."""
    async def _body():
        try:
            stats = await dispatch_pending_last_will_deliveries()
            if stats.get("sent") or stats.get("failed"):
                logger.info(f"Last will dispatch: {stats}")
        except Exception as e:
            _job_failed("Last will dispatch", e)

    await _run_distributed_job("last_will_dispatch", 300, _body)


async def _run_quality_evaluation():
    # SQL owns polling/execution leases; Redis failure must not stop offline
    # admin evaluation. Each API worker may dispatch, only one can own a job.
    from app.services.quality.worker import tick
    await _run_local_job("quality_evaluation", tick)


async def _run_redis_health_recheck():
    """30s 周期 ping Redis 并更新 _redis_healthy flag. 允许 Redis 故障后自愈
    (修好后下次 tick flip 回 healthy, 写 endpoints 自动重开).

    走 _run_local_job 而非 _run_distributed_job: 每个实例都必须 ping 自己的连接,
    加锁会让抢不到锁的实例永远停在旧的健康标志上。
    """
    async def _body():
        from app.redis_client import recheck_redis_health
        try:
            await recheck_redis_health()
        except Exception as e:
            _job_failed("Redis health recheck", e)
        from app.services.ops.worker_health import heartbeat
        try:
            async with asyncio.timeout(3):
                await heartbeat()
        except Exception as e:
            _job_failed("Worker heartbeat", e)
        # SQL claim/outbox remains usable when Redis writes fail under pressure.
        from app.services.ops.redis_capacity import sample_and_notify
        try:
            await sample_and_notify()
            # This alert must not wait for the general dispatcher's Redis lock.
            async with asyncio.timeout(12):
                await dispatch_due_notifications(limit=10, event_type="admin_redis_capacity")
        except Exception as e:
            _job_failed("Redis capacity monitor", e)
        # Service alerts (no reply / failed replies / blocked memory / failing cron)
        # ride this local job for the same reason: they must run while Redis is down.
        # The SQL row lock and sample interval keep it to one sample per 2 minutes.
        from app.services.ops.service_health import sample_and_notify as sample_service_health
        try:
            await sample_service_health()
            async with asyncio.timeout(12):
                await dispatch_due_notifications(limit=10, event_type="admin_service_health")
        except Exception as e:
            _job_failed("Service health monitor", e)

    await _run_local_job("redis_health_recheck", _body)


async def _run_invariant_checks():
    """数据不变量巡检.

    定时任务的健康记录只能看出任务崩没崩, 看不出"报了成功其实什么都没干成" ——
    作息落库日期错位一天时, daily_schedule 每天报的都是 ok。这个任务从数据侧反过
    来验证: 今天真的有作息行吗? L2 分数真的在动吗? 详见 ops/invariants.py。

    排在 06:00: 夜里的日任务 (作息 3:30 / 整合 4:00 / hygiene 4:20) 都跑完了,
    这时候查到的缺失才是真缺失。
    """
    async def _body():
        from app.services.ops.invariants import run_and_store
        try:
            await run_and_store()
        except Exception as e:
            _job_failed("Data invariant checks", e)

    await _run_distributed_job("invariant_checks", 1800, _body)


async def _run_effect_refresh():
    """回复效果指标预热.

    指标本身是只读聚合 (services/effect/), 页面随时可以现算; 这个任务只是把最近
    几天算好放进缓存, 让后台打开即见, 顺带让"没人看时也在记录"成立。

    排在 06:20, 紧跟数据不变量巡检 —— 两者都是"昨天到底发生了什么"的日终结算。
    """
    async def _body():
        from app.services.effect.store import refresh_recent
        try:
            await refresh_recent()
        except Exception as e:
            _job_failed("Effect metrics refresh", e)

    await _run_distributed_job("effect_refresh", 1800, _body)


async def _run_daily_facts(health_name: str = "daily_facts"):
    """内测统计派生表 user_daily_facts / metrics_daily 的定时重算与启动补算.

    两种触发共用一把锁 (不会同时重算同一天), 健康记录按 health_name 分开: 启动补算
    发生在部署时刻, 记进定时任务名下会让健康表出现假的"时刻偏移"。
    """
    async def _body():
        from app.services.effect.daily_facts import run_catchup, run_nightly

        try:
            if health_name == "daily_facts":
                await run_nightly()
            else:
                await run_catchup()
        except Exception as e:
            _job_failed("Beta daily facts", e)

    await _run_distributed_job("daily_facts", 3600, _body, health_name=health_name)


async def _run_reply_repetition_scoring():
    """主回复重复表述打分: 只读消息、调用 DashScope 向量与评判模型, 写打分表 (不含原文)."""
    async def _body():
        from app.services.effect.repetition import run_nightly

        try:
            await run_nightly()
        except Exception as e:
            _job_failed("Reply repetition scoring", e)

    await _run_distributed_job("reply_repetition_scoring", 3600, _body)


async def _run_trace_retention():
    """本地 trace 采集保留期清理 (trace_backend=local 的 trace_runs 表)."""
    async def _body():
        from app.services.chat.local_tracer import purge_expired_trace_runs
        try:
            deleted = await purge_expired_trace_runs()
            if deleted:
                logger.info(f"Trace retention purge: {deleted} rows deleted")
        except Exception as e:
            _job_failed("Trace retention purge", e)

    await _run_distributed_job("trace_retention", 3600, _body)


async def _run_authenticity_retention():
    """真人判定信号保留期清理 (user_network_observations / user_input_signals)."""
    async def _body():
        from app.services.authenticity.signals import purge_expired
        try:
            deleted = await purge_expired()
            if deleted:
                logger.info(f"Authenticity signal purge: {deleted} rows deleted")
        except Exception as e:
            _job_failed("Authenticity signal purge", e)

    await _run_distributed_job("authenticity_retention", 3600, _body)


async def _run_ntp_calibration():
    """Part 5 §2.1: NTP 校准, 漂移 > 阈值时告警."""
    async def _body():
        import asyncio
        from app.services.time_domain.clock import calibrate_against_ntp
        try:
            # ntplib 是同步阻塞调用, 放线程池
            drift = await asyncio.to_thread(calibrate_against_ntp)
            if drift is None:
                logger.warning("NTP calibration failed (network or lib unavailable)")
                return
            if abs(drift) > 1.0:
                logger.warning(f"NTP drift {drift:+.3f}s exceeds 1s threshold; investigate clock source")
            else:
                logger.info(f"NTP drift {drift:+.3f}s (within threshold)")
        except Exception as e:
            _job_failed("NTP calibration job", e)

    await _run_distributed_job("ntp_calibration", 900, _body)


async def _run_ali1688_token_refresh():
    """每 6h 刷新 1688 access_token；仅在启用 ali1688 provider 时执行。"""
    async def _body():
        if "ali1688" not in {
            settings.gift_commerce_provider,
            settings.gift_logistics_provider,
        }:
            return  # 未启用 1688，空跑跳过
        try:
            result = await refresh_access_token()
            logger.info("ali1688 token refreshed: expires_in=%ss", result.get("expires_in"))
        except Exception as e:
            # 用 error 级别：刷新连续失败会让 Redis 内 token 过期后回退到可能已失效的
            # 初始 token，导致下单全失败——需要运维介入（重新授权拿 refresh_token）。
            logger.error(f"ali1688 token refresh FAILED, gift ordering will break if this persists: {e}")

    await _run_distributed_job("ali1688_token_refresh", 300, _body)


async def _run_game_memory_sync_retry():
    async def _body():
        from app.services.games.native import (
            abort_stale_sessions,
            retry_missing_chat_side_effects,
            retry_pending_memory_sync,
        )

        closed = await abort_stale_sessions()
        retried = await retry_pending_memory_sync(limit=10)
        attempted_chat_repairs = await retry_missing_chat_side_effects(limit=20)
        if closed:
            logger.info("[CRON] closed %s stale native game session(s)", closed)
        if retried:
            logger.info("[CRON] retried %s native game memory sync(s)", retried)
        if attempted_chat_repairs:
            logger.info(
                "[CRON] attempted %s native game chat projection repair(s)",
                attempted_chat_repairs,
            )

    await _run_distributed_job("game_memory_sync_retry", 180, _body)


async def _run_unbound_offering_reclaim():
    """Restore backpack/tickets when a gift or red packet never reached chat."""

    async def _body():
        from app.services.offerings import reclaim_stale_unbound_offerings

        try:
            reclaimed = await reclaim_stale_unbound_offerings()
            if reclaimed:
                logger.info("reclaimed %s unbound offerings", reclaimed)
        except Exception as e:
            _job_failed("Unbound offering reclaim", e)

    await _run_distributed_job("unbound_offering_reclaim", 120, _body)


async def _run_aggregation_scan():
    await _run_distributed_job("aggregation_scan", 120, _run_aggregation_scan_body)


# Per API worker, including claims; excess due work stays in Redis. Two API
# workers therefore generate at most eight delayed replies concurrently.
_DELAYED_REPLY_CONCURRENCY = 4
_delayed_reply_tasks: dict[str, asyncio.Task] = {}


async def _run_aggregation_scan_body():
    """Dispatch bounded claims; never await model generation under the scan lock."""
    from app.services.runtime.tasks import fire_background
    from app.services.runtime.ws_manager import manager

    try:
        due_user_turns = await scan_due_user_turns()
        await _enqueue_scanned_aggregation_results(due_user_turns, manager)
        for conv_id in await due_delayed_conversation_ids():
            if len(_delayed_reply_tasks) >= _DELAYED_REPLY_CONCURRENCY:
                break
            if conv_id in _delayed_reply_tasks:
                continue
            # Acquire and dequeue inside the owned task. Cancellation before its
            # first instruction cannot orphan a lock or a dequeued payload.
            claimed = asyncio.get_running_loop().create_future()
            task = fire_background(_run_due_delayed_reply(conv_id, claimed))
            _delayed_reply_tasks[conv_id] = task
            task.add_done_callback(
                lambda done, cid=conv_id, ready=claimed: _forget_delayed_reply(cid, done, ready)
            )
            # Wait only for claim/dequeue, never for generation. Busy conversations
            # must not consume all slots and starve other due conversations.
            await asyncio.shield(claimed)
    except Exception as e:
        _job_failed("Aggregation scan", e)


def _forget_delayed_reply(conv_id: str, task: asyncio.Task, claimed: asyncio.Future) -> None:
    if _delayed_reply_tasks.get(conv_id) is task:
        del _delayed_reply_tasks[conv_id]
    if not claimed.done():
        claimed.set_result(False)


def _record_delayed_generation_start(conv_id, payloads, merged):
    import math
    import time as clock

    now = clock.time()
    timings = []
    for payload in payloads:
        due_at = payload.get("due_at")
        valid = isinstance(due_at, (int, float)) and not isinstance(due_at, bool) and math.isfinite(due_at)
        waiting = round(max(0.0, now - due_at), 3) if valid else None
        timing = {"message_id": payload.get("message_id"), "due_at": due_at if valid else None,
                  "generation_started_at": now, "due_to_start_seconds": waiting}
        timings.append(timing)
        logger.info("[DELAY-START] conv=%s message=%s due_to_start_seconds=%s reason=%s",
                    conv_id, timing["message_id"], waiting,
                    (payload.get("reply_context") or {}).get("delay_reason", "unknown"))
    merged["reply_context"]["delayed_delivery_timings"] = timings


async def _run_due_delayed_reply(conv_id: str, claimed: asyncio.Future | None = None):
    from app.services.runtime.ws_manager import manager
    from app.services.interaction.delayed_queue import maintain_conversation_lock

    # The lease surrounds dequeue and generation. Renewal failure cancels the
    # owner before another worker can acquire its expired lease.
    if claimed is None:
        claimed = asyncio.get_running_loop().create_future()
    finished = False
    try:
        lock_token = await try_lock_conversation(conv_id, ttl=120)
        if not lock_token:
            return
        try:
            async with maintain_conversation_lock(conv_id, lock_token):
                await _deliver_locked_delayed_reply(conv_id, lock_token, claimed)
                finished = True
        finally:
            try:
                await clear_reply_inflight(conv_id, token=lock_token)
            finally:
                await unlock_conversation(conv_id, lock_token)
    except asyncio.CancelledError:
        logger.warning("[DELAY-CANCELLED] conv=%s", conv_id)
        # Shutdown or lease loss after dequeue: this turn gets no reply, so
        # the user must see a failure instead of waiting silently.
        if _dequeued(claimed) and not finished:
            await _notify_delayed_reply_failed(manager, conv_id)
        raise
    except Exception as exc:
        logger.exception("Delayed reply failed conv=%s type=%s", conv_id, type(exc).__name__)
        await _record_job_outcome("delayed_reply", ok=False, detail=type(exc).__name__)
        # Before dequeue the messages are still in Redis and the next scan
        # retries them; reporting a failure then would be false.
        if _dequeued(claimed) and not finished:
            await _notify_delayed_reply_failed(manager, conv_id)


def _dequeued(claimed: asyncio.Future) -> bool:
    return claimed.done() and not claimed.cancelled() and claimed.result() is True


async def _notify_delayed_reply_failed(manager, conv_id: str) -> None:
    try:
        async with asyncio.timeout(2):
            await manager.send_event(conv_id, "done", {"message_id": "error", "error": "回复生成失败"})
    except Exception:
        logger.warning("Unable to deliver delayed reply failure conv=%s", conv_id)


async def _deliver_locked_delayed_reply(conv_id: str, lock_token: str, claimed: asyncio.Future | None = None):
    from app.services.chat.orchestrator import stream_chat_response
    from app.services.runtime.ws_manager import manager
    from app.api.realtime.ws import stream_to_ws
    from app.db import db

    payloads = await flush_due_delayed_messages(conv_id)
    merged = merge_delayed_payloads(payloads)
    if not merged:
        return
    if claimed is not None and not claimed.done():
        claimed.set_result(True)
    # 去重 gate: ws.py 已用 enqueue_or_append_delayed 关闭主要 race;
    # 这里兜底 "msg1 已被 flush 出队但仍在 LLM 中, msg2 才到达" 窗口:
    # 上一轮 LLM 数据拉取若已隐式包含本 user_msg(写到 reply 的
    # metadata.covered_until_user_ts), 则跳过避免重复回复。
    # 仅看 metadata 显式字段 → 不会因短路/边界 reply 误伤未覆盖消息。
    user_msg_id = merged.get("user_message_id")
    if user_msg_id and await _already_covered(conv_id, user_msg_id):
        logger.info(
            f"[DEDUP-GATE] skip conv={conv_id[:8]} "
            f"user_msg={user_msg_id[:8]} already covered by prior reply"
        )
        return

    conv = await db.conversation.find_unique(
        where={"id": conv_id},
        include={"agent": True},
    )
    if not conv or not conv.agent:
        return

    merged["reply_context"] = dict(merged.get("reply_context") or {})
    gen = stream_chat_response(
        conversation_id=conv_id,
        user_message=merged["user_message"],
        agent=conv.agent,
        user_id=merged["user_id"],
        reply_context=merged.get("reply_context"),
        save_user_message=False,
        user_message_id=merged.get("user_message_id"),
        delivered_from_queue=True,
    )

    # stream_to_ws 内部每条 chunk 走 manager.send_event,
    # fast path 本地命中或 slow path publish 跨 worker, 无需手工查 WS.
    # 离线用户 (无 WS / 跨进程 publish 也无人订阅): 仍 await 消费完
    # generator 触发 LLM + 持久化, 避免漏存回复.
    # 标记回复生成中: 生成期间到达的新消息在 plan_user_message_aggregation
    # 里会被路由到 delayed queue 合并, 而非另起一轮近似重复的回复.
    from app.api.realtime.ui_delay import send_processing_event

    await mark_reply_inflight(conv_id, token=lock_token)
    await send_processing_event(
        lambda payload: manager.send_event(
            conv_id, payload["type"], payload["data"],
        ),
        conversation_id=conv_id,
        message_id=merged.get("user_message_id"),
        reply_context=merged.get("reply_context"),
        ui_delay_seconds=0.0,
    )
    _record_delayed_generation_start(conv_id, payloads, merged)
    from app.services.chat.reply_post_process import TurnSuperseded

    try:
        await stream_to_ws(gen, conv_id)
    except TurnSuperseded:
        # 首气泡发出前发现更新的用户消息: 本轮不回复也不算失败, 新消息已在延迟队列里, 下一轮合并生成.
        logger.info("[DELAY-SUPERSEDED] conv=%s message=%s", conv_id, merged.get("user_message_id"))
        return
    logger.info("[DELAY-COMPLETE] conv=%s message=%s", conv_id, merged.get("user_message_id"))


async def _already_covered(conversation_id: str, user_msg_id: str) -> bool:
    """检查是否已有 assistant 回复在 prompt 中显式覆盖了这条 user 消息.

    依赖 orchestrator 主路径在 save_replies 时写入的 metadata.covered_until_user_ts
    (LLM 数据拉取时刻能看到的最新 user 消息时间). user_msg.createdAt 早于或等于
    任一 assistant 的 covered_until_user_ts → 视为已被覆盖, 跳过避免双发。

    短路/边界回复不写此字段 → 不会误判, 这类回复对应的 user 消息仍按原路处理。
    """
    from app.db import db

    user_msg = await db.message.find_unique(where={"id": user_msg_id})
    if not user_msg or user_msg.createdAt is None:
        return False

    # 拉取此消息之后的所有 assistant 消息 (上限 10 条防长会话扫描过大).
    later_ai = await db.message.find_many(
        where={
            "conversationId": conversation_id,
            "role": "assistant",
            "createdAt": {"gt": user_msg.createdAt},
        },
        order={"createdAt": "asc"},
        take=10,
    )
    for ai_msg in later_ai:
        md = getattr(ai_msg, "metadata", None) or {}
        covered = md.get("covered_until_user_ts") if isinstance(md, dict) else None
        if not covered:
            continue
        try:
            cutoff = datetime.fromisoformat(covered) if isinstance(covered, str) else None
        except ValueError:
            cutoff = None
        if cutoff is None:
            continue
        # 比较时统一带 tz, prisma 默认返回 aware datetime; isoformat 也带 tz.
        if cutoff >= user_msg.createdAt:
            return True
    return False


async def _enqueue_scanned_aggregation_results(results, manager) -> None:
    """Move scanned aggregation windows into the shared delayed reply queue."""
    # scan_due_user_turns() 用 Lua 脚本原子地把每条结果从聚合窗口弹出 —— 弹出
    # 那一刻它就已经从源头消失了。这里如果不逐条兜住异常, 第 N 条入队失败会让
    # 异常冒到外层 _run_aggregation_scan_body 的 try/except, 直接跳过本批次
    # 里排在它后面的所有会话: 那些会话的消息已经被弹出且再也拿不回来, 却因为
    # 跟它们无关的另一条失败被连坐丢弃, 且没有任何事件通知对应用户。
    for agent_id, user_id, combined_text, conv_id, reply_context, latest_message_id in results:
        try:
            delay_seconds = float((reply_context or {}).get("delay_seconds", 0.0) or 0.0)
            await enqueue_delayed_message(
                conv_id,
                {
                    "conversation_id": conv_id,
                    "agent_id": agent_id,
                    "user_id": user_id,
                    "message": combined_text,
                    "message_id": latest_message_id,
                    "reply_context": reply_context,
                },
                delay_seconds,
            )
            from app.api.realtime.ui_delay import send_processing_event

            await send_processing_event(
                lambda payload: manager.send_event(
                    conv_id, payload["type"], payload["data"],
                ),
                conversation_id=conv_id,
                message_id=latest_message_id,
                reply_context=reply_context,
            )
            if delay_seconds > 5:
                await manager.send_event(conv_id, "delay", {"duration": delay_seconds})
            await manager.send_event(
                conv_id, "pending", {"status": "queued", "delay": delay_seconds},
            )
        except Exception as enqueue_err:
            logger.exception(
                f"Aggregation scan: conv {conv_id[:8]} enqueue failed: {enqueue_err}"
            )
            try:
                await manager.send_event(
                    conv_id, "done",
                    {"message_id": "error", "error": str(enqueue_err)},
                )
            except Exception as notify_err:
                logger.warning(
                    f"Failed to notify conv {conv_id[:8]} of enqueue error: {notify_err}"
                )


def shutdown_scheduler():
    """Shutdown the scheduler."""
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("Job scheduler stopped")


async def drain_delayed_replies(timeout: float = 20.0) -> None:
    """Finish owned reply tasks before DB/Redis disconnect; cancel bounded stragglers."""
    tasks = tuple(_delayed_reply_tasks.values())
    if not tasks:
        return
    _, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in pending:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
