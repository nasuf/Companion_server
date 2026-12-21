"""通话转写抽出的"事实"里, 哪些只是通话本身的噪声 (VOICE01.04)。

按事实对应的持久化来源判断。纯文字事实保留原有规则，来源不明的混批保守执行通话过滤。
2026-11-07 起的 77 条通话衍生记忆里, 有 35 条属于下面三类, 例如"用户听得清""用户称正在说测试
的事情""用户询问AI是否推荐过地方""我这会儿正换衣服"。它们不是关于用户或 AI 的事实,
存进去只会在下一次聊天里被当成事实带出来。

- call_mechanics: 信号、听不听得清、断线、挂电话、测试、"只是想聊聊"这类通话状态本身;
- question_not_fact: 用户侧"用户询问……"——提问不是事实, 问题里提到的事实 (比如有只猫)
  由同批另一条抽出;
- momentary_state: AI 侧"我刚/我这会儿……"——通话里随口说的此刻状态, 过几分钟就不成立。

情绪类 (心情不好、觉得无聊) 和身份、偏好、经历都保留。
"""

from __future__ import annotations

import re

CALL_CHANNEL = "realtime_voice"

# Positions are 1-based in the extraction result and refer only to the exact
# ordered inputs of this plan. They are never message IDs supplied by a model.
SourceChannel = str | tuple[bool, ...] | None


def call_sources(messages: list[dict]) -> SourceChannel:
    """Compact channel provenance, including a mask only for mixed batches."""
    flags = tuple(
        isinstance(row.get("metadata"), dict) and row["metadata"].get("channel") == CALL_CHANNEL
        for row in messages
    )
    if not any(flags):
        return None
    return CALL_CHANNEL if all(flags) else flags


def uses_call_source(channel: SourceChannel, indices: object) -> bool:
    if not isinstance(channel, tuple):
        return channel == CALL_CHANNEL
    # A missing or malformed attribution must not let a call-mechanics fact
    # through. Text-only batches never reach this fallback.
    if (not isinstance(indices, list) or not 1 <= len(indices) <= len(channel)
            or any(type(i) is not int or not 1 <= i <= len(channel) for i in indices)
            or len(set(indices)) != len(indices)):
        return any(channel)
    return any(channel[i - 1] for i in indices)


# Match the whole fact. Words like “测试”, “信号” and “打电话” also appear
# in professions, appointments and preferences unrelated to this connection.
_CALL_MECHANICS = re.compile(
    r"(?:用户|我|对方|双方)?(?:说|称|表示|确认|反馈|询问)?(?:自己)?(?:刚才|现在|这边|刚刚)*"
    r"(?:"
    r"(?:能|可以|已经|已|没|没有|不太|终于)?听(?:得|不)?(?:清楚|清|到|见)(?:了)?(?:对方|你的?|我的?|AI的?)?(?:的?声音|说话)?"
    r"|(?:这次|本次|当前)?(?:通话|电话|语音|网络)?信号(?:很|不太|有点|太|特别|不)?(?:好|差|稳定|弱|断断续续|正常|不好)"
    r"|(?:想|正在|在|要|只是|准备)?(?:测一?下|测试)(?:一下)?(?:通话|电话|语音|网络)?(?:信号|声音|麦克风|音量|通话质量|通话效果)?"
    r"|(?:电话|通话|网络)?(?:断线|老断|掉线|中断|断开|卡了|挂断|挂了|挂电话|要挂电话|要挂|要挂断电话)"
    r"|(?:对方|你的?|我的?|AI的?)?声音(?:为何|怎么)?(?:这么|很|太|有点)?(?:急促|小|大|卡|断断续续)"
    r"|下次再聊|先不聊|只是想(?:找.{0,4})?聊(?:聊)?|纯粹聊(?:聊)?|想找.{0,4}聊聊|不想说话|是否还在"
    r")(?:了|吗|呢|啊|吧)*[。！？!?]*"
)
_QUESTION = re.compile(r"^用户(?:询问|问|追问|想知道|好奇)")
_AI_MOMENT = re.compile(r"^我(?:刚|这会儿|这时|现在|正在|此刻)")


def call_noise(side: str, content: str) -> str | None:
    """这条通话衍生的记忆该丢弃的原因; 是事实返回 None。"""
    text = (content or "").strip()
    if not text:
        return None
    if _CALL_MECHANICS.fullmatch(text):
        return "call_mechanics"
    if side == "user" and _QUESTION.search(text):
        return "question_not_fact"
    if side == "ai" and _AI_MOMENT.search(text):
        return "momentary_state"
    return None
