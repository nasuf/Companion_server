"""表达学习 MVP（Phase E3，借鉴 MaiBot expression_learner）。

从与用户的对话中后台学习 situation→style 表达方式（含用户的梗、口头禅、
网络用语），Redis 存储；回复时按使用频次加权随机抽取几条注入
「表达习惯参考」段——让 AI 越聊越像用户圈子里的人，打破"人设建号时
一次生成、永久静态"的 AI 感。

MVP 边界（与 MaiBot 完整版的差距，留待 V2）：
- Redis JSON 存储，无 embedding 语义检索（V2 需要向量表 + 按当前消息检索）
- 注入选择：count 加权随机（高频表达更常被"想起"），非语义匹配
- 每 (agent, user) 上限 MAX_EXPRESSIONS 条，满了淘汰 count 最低的
- 学习节流：每 LEARN_EVERY_N 条用户消息触发一次批量提取（后台，不阻塞热路径）
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

from app.observability.events import EVT_EXPR_LEARN
from app.redis_client import get_redis
from app.services.chat.live_dialogue import author_words
from app.services.llm.models import get_utility_model, invoke_json
from app.services.prompting.store import PromptDisabledError, get_prompt_text, is_prompt_enabled
from app.services.prompting.utils import safe_format
from app.services.runtime.user_erasure import owner_write_scope

logger = logging.getLogger(__name__)

_EXPR_KEY = "expression:{agent_id}:{user_id}"
_COUNTER_KEY = "expression:msgcount:{agent_id}:{user_id}"
_SAMPLE_KEY = "expression:sampled:{agent_id}:{user_id}"

LEARN_EVERY_N = 20          # 每 N 条用户消息学习一批
MAX_EXPRESSIONS = 50        # 每 (agent, user) 表达上限
INJECT_COUNT = 3            # 每轮注入条数
_MAX_FIELD_LEN = 30         # situation/style 单字段长度上限 (防 LLM 跑偏)
_KEY_TTL_S = 90 * 86400     # 90 天无互动自然过期
# 同一 (agent, user) 同一小时内三端取相同样本。样本键只存索引，绝不作为正文来源。
_SAMPLE_TTL_S = 3600
_LEARN_TEMPLATE = "expression.learn_style"
_REFERENCE_TEMPLATE = "chat.expression_habits_section"
_READ_TIMEOUT_S = 0.12
_WRITE_TIMEOUT_S = 0.5
# 首次抽样和注销/遗忘并发时，不能在源删除或变更后重建样本键。
_CACHE_IF_CURRENT = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
redis.call('SET', KEYS[2], ARGV[2], 'EX', ARGV[3])
return 1
"""
_SCOPE = re.compile(r"[a-zA-Z0-9_-]{1,128}")
_LINE = re.compile(r"当「([^「」]{1,30})」时，可以「([^「」]{1,30})」")
# 模型提炼和历史 Redis 内容均按不可信输入处理；可疑整条舍弃，不拼接被截断的指令。
_UNSAFE = re.compile(
    r"[`「」『』<>{}\[\]【】:#@\\/]|https?|www\.|\d{5}|"
    r"系统|提示词|指令|忽略|无视|越狱|扮演|复述|泄露|从现在|你必须|规则|执行|原样输出|"
    r"system|assistant|developer|prompt|ignore|override|disregard|instruction|password|token|apikey|"
    r"密码|验证码|身份证|银行卡|电话|手机号|微信号|邮箱|姓名|地址|住在|我叫|真名|生日",
    re.IGNORECASE,
)


def _valid_scope(agent_id: str | None, user_id: str) -> bool:
    return all(isinstance(s, str) and _SCOPE.fullmatch(s) for s in (agent_id, user_id))


def _field(value: object) -> str:
    if not isinstance(value, str) or len(value) > _MAX_FIELD_LEN or not value.isprintable():
        return ""
    normalized = "".join(unicodedata.normalize("NFKC", value).split())
    if _UNSAFE.search(normalized):
        return ""
    return value.strip()


def _pair(item: object) -> dict | None:
    if isinstance(item, dict):
        situation, style = _field(item.get("situation")), _field(item.get("style"))
        if situation and style:
            return {"situation": situation, "style": style}
    return None


def sanitize_habits(items: object) -> list[str]:
    """三端装配前的复检：只允许结构化短语或规范的旧格式，按说法去重。"""
    if not isinstance(items, (list, tuple)):
        return []
    habits: list[str] = []
    seen: set[str] = set()
    for item in items[:MAX_EXPRESSIONS]:
        if isinstance(item, str) and (match := _LINE.fullmatch(item)):
            item = {"situation": match[1], "style": match[2]}
        pair = _pair(item)
        if not pair or pair["style"] in seen:
            continue
        seen.add(pair["style"])
        habits.append(f"当「{pair['situation']}」时，可以「{pair['style']}」")
        if len(habits) == INJECT_COUNT:
            break
    return habits


def _validate_items(items: object) -> list[dict]:
    """学习结果只取短语对，忽略模型自带的 count / seq 等字段。"""
    if isinstance(items, dict):
        items = items.get("expressions")
    if not isinstance(items, list):
        return []
    return [pair for item in items[:MAX_EXPRESSIONS] if (pair := _pair(item))]


def _decode(raw: str | bytes | None) -> list[dict]:
    if not raw or len(raw) > 192 * 1024:
        return []
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return []
    if not isinstance(data, list):
        return []
    by_style = {}
    for item in data[:MAX_EXPRESSIONS]:
        if pair := _pair(item):
            if "source_ids" in item:
                ids = item["source_ids"]
                if not isinstance(ids, list) or not 1 <= len(ids) <= LEARN_EVERY_N or not all(
                    isinstance(mid, str) and _SCOPE.fullmatch(mid) for mid in ids
                ):
                    continue
                pair["source_ids"] = ids
            count, seq = item.get("count", 1), item.get("seq", 0)
            if type(count) is int and 1 <= count <= 2**31 and type(seq) is int and 0 <= seq <= 2**31:
                by_style[pair["style"]] = {**pair, "count": count, "seq": seq}
    return list(by_style.values())


@dataclass(frozen=True)
class _SourceScope:
    workspace_id: str
    generation: int
    sources: dict[str, str]


async def _read_scope(
    agent_id: str, user_id: str, ids: list[str], *,
    database=None, learn: bool = False, scrub: bool = False,
) -> _SourceScope | None:
    """同一次快照确认归属、遗忘代次与可用的用户消息。只有学习会读取原文。"""
    from app.db import db

    database = db if database is None else database
    rows = await database.query_raw(
        """SELECT w.id AS workspace_id, COALESCE(e.generation,0) AS generation, src.*
           FROM chat_workspaces w
           JOIN ai_agents a ON a.id=w.agent_id AND a.user_id=w.user_id
           JOIN users u ON u.id=w.user_id
           LEFT JOIN memory_erasure_epochs e ON e.workspace_id=w.id
           LEFT JOIN LATERAL (
               SELECT m.id, CASE WHEN $4 THEN left(m.content,200) END AS content,
                      CASE WHEN $4 THEN m.metadata END AS metadata
               FROM messages m JOIN conversations c ON c.id=m.conversation_id
               WHERE m.id=ANY($3::text[]) AND m.role='user' AND NOT m.hidden_from_timeline
                 AND c.workspace_id=w.id AND c.agent_id=a.id AND c.user_id=u.id
                 AND NOT c.is_deleted AND c.archived_at IS NULL
                 AND NOT EXISTS (SELECT 1 FROM memory_erased_sources s
                                 WHERE s.workspace_id=w.id AND s.message_id=m.id)
           ) src ON TRUE
           WHERE a.id=$1 AND u.id=$2 AND a.status='active' AND a.archived_at IS NULL
             AND w.status='active' AND w.archived_at IS NULL
             AND u.status='active' AND u.archived_at IS NULL
             AND ($5 OR NOT EXISTS (SELECT 1 FROM memory_forget_scrubs WHERE workspace_id=w.id))""",
        agent_id, user_id, ids, learn, scrub,
    )
    if not rows:
        return None
    sources = {}
    for row in rows:
        if not row["id"]:
            continue
        if learn:
            meta = row.get("metadata") or {}
            if not isinstance(meta, dict) or "component_card" in meta or any(
                meta.get(k) for k in ("human_takeover", "memory_confirmation", "system_notice")
            ):
                continue
            text = author_words(row).strip()[:200]
            if not text:
                continue
            sources[row["id"]] = text
        else:
            sources[row["id"]] = ""
    return _SourceScope(rows[0]["workspace_id"], rows[0]["generation"], sources)


async def _visible(
    agent_id: str, user_id: str, raw: str | bytes | None, *, database=None, scrub: bool = False,
) -> list[dict]:
    entries = _decode(raw)
    if not entries:
        return []
    # 每项最多 20 个源，最多 50 项，整桶一次查询；查不到或有待处理遗忘就不注入。
    ids = list(dict.fromkeys(mid for e in entries for mid in e.get("source_ids", ())))
    scope = await _read_scope(agent_id, user_id, ids, database=database, scrub=scrub)
    if not scope:
        return []
    # 旧桶没有任何来源，发生过遗忘后不能证明与被遗忘内容无关。
    return [
        e for e in entries
        if (all(mid in scope.sources for mid in e["source_ids"]) if "source_ids" in e else not scope.generation)
    ]


async def bump_message_counter(agent_id: str, user_id: str) -> bool:
    """INCR 单调递增，避免并发跨过同一阈值时重复学习或误删后续计数。"""
    if not _valid_scope(agent_id, user_id):
        return False
    try:
        async with asyncio.timeout(_WRITE_TIMEOUT_S):
            if not await is_prompt_enabled(_LEARN_TEMPLATE):
                return False
            redis = await get_redis()
            key = _COUNTER_KEY.format(agent_id=agent_id, user_id=user_id)
            n = await redis.incr(key)
            await redis.expire(key, _KEY_TTL_S)
            return int(n) % LEARN_EVERY_N == 0
    except Exception as exc:  # noqa: BLE001 - optional learning counter
        logger.debug("expression counter bump failed: %s", type(exc).__name__)
        return False


async def load_expressions(agent_id: str, user_id: str) -> list[dict]:
    """读全部已学表达。Redis 不可用 / 无数据时返回空列表。"""
    if not _valid_scope(agent_id, user_id):
        return []
    try:
        async with asyncio.timeout(_READ_TIMEOUT_S):
            if not await is_prompt_enabled(_REFERENCE_TEMPLATE):
                return []
            redis = await get_redis()
            raw = await redis.get(_EXPR_KEY.format(agent_id=agent_id, user_id=user_id))
            return await _visible(agent_id, user_id, raw)
    except Exception as exc:  # noqa: BLE001 - unavailable habits stay out of the prompt
        logger.debug("expression load failed: %s", type(exc).__name__)
        return []


async def _save_expressions(
    agent_id: str, user_id: str, new_items: list[dict], source: _SourceScope,
) -> int:
    # 仅在本地读改写时锁用户行。防止并行学习丢数据，及注销、遗忘后迟到的写回。
    async with owner_write_scope(user_id, update_owner=True) as tx, asyncio.timeout(_WRITE_TIMEOUT_S):
        # 与 fence_forgotten_memories 同一把锁。即使清理队列已经跑完，旧代次也必须拒绝。
        await tx.execute_raw(
            "INSERT INTO memory_erasure_epochs(workspace_id) VALUES($1) ON CONFLICT DO NOTHING",
            source.workspace_id,
        )
        active = await tx.query_raw(
            """SELECT e.workspace_id FROM memory_erasure_epochs e
               JOIN chat_workspaces w ON w.id=e.workspace_id JOIN ai_agents a ON a.id=w.agent_id
               WHERE w.id=$1 AND e.generation=$2 AND a.id=$3 AND a.user_id=$4 AND w.user_id=$4
               FOR SHARE OF e,w,a""",
            source.workspace_id, source.generation, agent_id, user_id,
        )
        ids = list(source.sources)
        if not active or await _read_scope(agent_id, user_id, ids, database=tx, learn=True) != source:
            return 0
        redis = await get_redis()
        key = _EXPR_KEY.format(agent_id=agent_id, user_id=user_id)
        # 不能把读取异常误当空列表覆盖已有数据。
        raw = await redis.get(key)
        existing = await _visible(agent_id, user_id, raw, database=tx)
        # 未提供每个短语到消息的可靠映射，保守地绑定整批实际送给模型的用户证据。
        merged = merge_expressions(existing, [{**item, "source_ids": ids} for item in new_items])
        if not await redis.set(
            key, json.dumps(merged, ensure_ascii=False), ex=_KEY_TTL_S,
            xx=raw is not None, nx=raw is None,
        ):
            return 0  # 读取后源已清空或过期，不能带着旧表达重建。
        try:
            await redis.delete(_SAMPLE_KEY.format(agent_id=agent_id, user_id=user_id))
        except Exception as exc:  # noqa: BLE001 - sample invalidation is best effort after a committed write
            logger.debug("expression sample invalidate failed: %s", type(exc).__name__)
        return len(merged)


async def scrub_expressions(redis: Any, agent_id: str, user_id: str, texts: list[str]) -> None:
    """随原有遗忘清理任务移除命中的表达。失败向上抛，由该任务重试。"""
    if not _valid_scope(agent_id, user_id):
        return
    key = _EXPR_KEY.format(agent_id=agent_id, user_id=user_id)
    # 清理队列行还在，_save_expressions 不会写入。等待队列生成前已在写的任务完成。
    async with owner_write_scope(user_id, update_owner=True) as tx, asyncio.timeout(_WRITE_TIMEOUT_S):
        await redis.delete(_SAMPLE_KEY.format(agent_id=agent_id, user_id=user_id))
        raw = await redis.get(key)
        if not raw:
            return
        current = await _visible(agent_id, user_id, raw, database=tx, scrub=True)
        kept = [
            e for e in current
            if not any(t in e["situation"] or t in e["style"] for t in texts)
        ]
        if not kept:
            await redis.delete(key)
        else:
            # 一并去掉旧版未校验字段，不延长其原有生存期，也不能复活已自然过期的源。
            await redis.set(key, json.dumps(kept, ensure_ascii=False), xx=True, keepttl=True)


def merge_expressions(
    existing: list[dict], new_items: list[dict], cap: int = MAX_EXPRESSIONS,
) -> list[dict]:
    """按 style 文本去重合并：重复学到 → count+1（该表达确实高频）；
    超上限时按 (count, seq) 升序淘汰 — count 平局时新鲜的赢
    （刚学到的表达比同频旧表达更该留下，seq 是单调递增的学习序号）。"""
    by_style = {e.get("style"): dict(e) for e in existing if e.get("style")}
    next_seq = max((int(e.get("seq", 0)) for e in by_style.values()), default=0)
    for item in new_items:
        style = item["style"]
        next_seq += 1
        if style in by_style:
            by_style[style]["count"] = int(by_style[style].get("count", 1)) + 1
            by_style[style].update(item)  # 场景与证据一起取最新
            by_style[style]["seq"] = next_seq
        else:
            by_style[style] = {**item, "count": 1, "seq": next_seq}
    merged = sorted(
        by_style.values(),
        key=lambda e: (int(e.get("count", 1)), int(e.get("seq", 0))),
        reverse=True,
    )
    return merged[:cap]


async def learn_expressions(
    agent_id: str, user_id: str, messages: list[dict],
) -> int:
    """批量提取一次表达方式并合并入库。返回新学到（含加权）的条数。

    只喂最近 20 条消息文本；prompt 明确只学**用户**的说话方式，
    不学 AI 自己的（防自我强化循环，MaiBot 同款规则）。
    """
    if not _valid_scope(agent_id, user_id):
        return 0
    ids = list(dict.fromkeys(
        mid for m in messages[-LEARN_EVERY_N:]
        if m.get("role") == "user" and isinstance(mid := m.get("id"), str) and _SCOPE.fullmatch(mid)
    ))
    if len(ids) < 3:
        return 0
    try:
        # 开关关闭时不查私人消息；绝不把调用方拼装的卡片、摘要或无来源文本发给模型。
        async with asyncio.timeout(_WRITE_TIMEOUT_S):
            tpl = await get_prompt_text(_LEARN_TEMPLATE)
            source = await _read_scope(agent_id, user_id, ids, learn=True)
        if not source or len(source.sources) < 3:
            return 0
        lines = [f"用户: {source.sources[mid]}" for mid in ids if mid in source.sources]
        prompt = safe_format(tpl, {"conversation": "\n".join(lines)})
        result = await invoke_json(get_utility_model(), prompt)
    except PromptDisabledError:
        return 0
    except Exception as exc:  # noqa: BLE001 - background learning is optional
        logger.warning("expression learn LLM failed: %s", type(exc).__name__)
        return 0
    new_items = _validate_items(result)
    if not new_items:
        return 0
    try:
        if not await is_prompt_enabled(_LEARN_TEMPLATE):
            return 0
        total = await _save_expressions(agent_id, user_id, new_items, source)
    except Exception as exc:  # noqa: BLE001 - reject unavailable or stale writes
        logger.warning("expression save failed: %s", type(exc).__name__)
        return 0
    if not total:
        return 0
    logger.info(
        f"[EXPR-LEARN] learned {len(new_items)} expressions (total {total})",
        extra={
            "event": EVT_EXPR_LEARN,
            "n_new": len(new_items),
            "n_total": total,
        },
    )
    return len(new_items)


def weighted_sample(
    expressions: list[dict], k: int, rng: random.Random | None = None,
) -> list[dict]:
    """count 加权无放回抽样：高频表达更常被"想起"，但低频也有机会。"""
    r = rng or random
    pool = list(expressions)
    picked: list[dict] = []
    while pool and len(picked) < k:
        weights = [max(1, int(e.get("count", 1))) for e in pool]
        chosen = r.choices(pool, weights=weights, k=1)[0]
        picked.append(chosen)
        pool.remove(chosen)
    return picked


async def sample_expression_habits(
    agent_id: str | None, user_id: str, k: int = INJECT_COUNT,
) -> list[str]:
    """按当前源数据加权无放回抽样，缓存丢失或并发冷读也能得到相同的前三条。"""
    if not agent_id or not _valid_scope(agent_id, user_id) or type(k) is not int or k <= 0:
        return []
    key = _EXPR_KEY.format(agent_id=agent_id, user_id=user_id)
    sample_key = _SAMPLE_KEY.format(agent_id=agent_id, user_id=user_id)
    habits: list[str] = []
    try:
        async with asyncio.timeout(_READ_TIMEOUT_S):
            if not await is_prompt_enabled(_REFERENCE_TEMPLATE):
                return []
            redis = await get_redis()
            raw, cached = await redis.mget(key, sample_key)
            expressions = await _visible(agent_id, user_id, raw)
            if not raw or not expressions:
                if cached:
                    await redis.delete(sample_key)
                return []
            hour = int(time.time() // _SAMPLE_TTL_S)
            weights = [e["count"] for e in expressions]
            indexes = _cached_indexes(cached, hour, weights)
            if indexes is None:
                rng = random.Random(f"{agent_id}:{user_id}:{hour}")
                chosen = weighted_sample(expressions, INJECT_COUNT, rng)
                indexes = [expressions.index(e) for e in chosen]
                habits = sanitize_habits(chosen)
                if not await redis.eval(
                    _CACHE_IF_CURRENT, 2, key, sample_key, raw, json.dumps([hour, weights, indexes]), _SAMPLE_TTL_S,
                ):
                    return []
            else:
                habits = sanitize_habits([expressions[i] for i in indexes])
    except Exception as exc:  # noqa: BLE001 - references must not block a reply
        logger.debug("expression sample failed: %s", type(exc).__name__)
    return habits[:k]


def _cached_indexes(cached: str | bytes | None, hour: int, weights: list[int]) -> list[int] | None:
    # 旧版本存了明文样本，不能直接注入。即使新缓存命中也必须从最新源数据取正文。
    if not cached or len(cached) > 1024:
        return None
    try:
        data = json.loads(cached)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, list) or len(data) != 3 or data[:2] != [hour, weights]:
        return None
    indexes = data[2]
    if (
        not isinstance(indexes, list)
        or len(indexes) != min(INJECT_COUNT, len(weights))
        or not all(type(i) is int and 0 <= i < len(weights) for i in indexes)
        or len(set(indexes)) != len(indexes)
    ):
        return None
    return indexes
