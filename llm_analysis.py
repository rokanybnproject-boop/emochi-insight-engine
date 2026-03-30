"""Step 2: LLM-powered deep analysis of user conversations.

Uses Claude API to qualitatively analyze roleplay conversations,
detect emotional patterns, relationship arcs, and user motivations.

Optimized with:
- Async parallel API calls (configurable concurrency)
- Batch analysis for small Tier A bots
"""

import asyncio
import json
import os
import time
from collections import defaultdict

import anthropic

from config import (
    ANALYSIS_MODEL,
    ANTHROPIC_API_KEY,
    BATCH_TIER_A_MAX_BOTS,
    BATCH_TIER_A_TOKEN_BUDGET,
    CHARS_PER_TOKEN,
    LLM_TIER_A_MAX,
    LLM_TIER_B_MAX,
    MAX_CONCURRENT_API_CALLS,
    MAX_CONTENT_CHARS,
    TIER_C_CHUNK_SIZE,
    TIER_C_DEEP_HEAD,
    TIER_C_DEEP_TAIL,
    TIER_B_HEAD_PAIRS,
    TIER_B_TAIL_PAIRS,
)
from models import BotProfile, BotTimeline, Segment, TemporalAnalysis, UserOverview
from preprocess import group_by_bot, load_csv


SYSTEM_PROMPT = """你是一个用户体验研究员，专门分析 AI 角色扮演平台（Emochi）上的用户行为。

你的分析对象是真实用户与 AI 角色之间的对话记录。这些不是普通的客服对话——它们是有情节、情感发展、关系变化的沉浸式故事互动。用户在这里投入了真实的情感。

你的目标：
1. 像读小说一样理解这个用户——他们在寻找什么？经历了什么？
2. 识别情感转折点——什么时刻让用户开心、受伤、兴奋、失望？
3. 理解关系动态——用户和 AI 角色之间发生了什么"真实的"情感故事？
4. 发现产品团队可能从未想过的洞察

分析原则：
- 不要用模板化的分类，用你自己的话描述你观察到的东西
- 关注让你感到意外的、跟直觉不同的发现
- 区分用户的"角色扮演行为"和"真实情感流露"
- 注意沉默、离开、回来这些行为本身传递的信息

时间维度关键关注点：
- 用户为什么在某个时刻停止与某角色互动？是达到了满足（HE），经历了失望/伤害（BE），还是AI应答失当？
- 停聊期间用户在做什么？是否转向了其他角色？
- 用户为什么选择回来（restart）？是情感需求再次升起，还是特定触发事件？
- 故事的"结局"如何影响后续行为？Happy Ending 后用户是否复访？Bad Ending 是否导致回避？

结局分类标准：
- Happy Ending (HE): 关系达到某种满足/承诺/完成感，用户在积极情绪中离开
- Bad Ending (BE): 关系破裂、AI失当、冲突未解决，用户在负面情绪中离开
- Open Ending (OE): 对话自然淡出，无明确结局
- Interrupted: 用户似乎还想继续但因外部原因停止

- 用中文输出分析"""


# ============================
# Clients
# ============================

def get_client() -> anthropic.Anthropic:
    api_key = ANTHROPIC_API_KEY
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")
    return anthropic.Anthropic(api_key=api_key)


def get_async_client() -> anthropic.AsyncAnthropic:
    api_key = ANTHROPIC_API_KEY
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")
    return anthropic.AsyncAnthropic(api_key=api_key)


# ============================
# Shared helpers
# ============================

def determine_tier(profile: BotProfile) -> str:
    if profile.estimated_tokens <= LLM_TIER_A_MAX:
        return "A"
    elif profile.estimated_tokens <= LLM_TIER_B_MAX:
        return "B"
    else:
        return "C"


def format_messages_for_llm(msgs: list[dict], include_content: bool = True) -> str:
    lines = []
    for m in msgs:
        ts = m["timestamp"][:19].replace("T", " ")
        role = "👤 USER" if m["role"] == "user" else "🤖 AI"
        if include_content:
            content = m["content"]
            if m["role"] == "assistant" and len(content) > 2000:
                content = content[:1800] + "\n[... message truncated ...]"
            lines.append(f"[{ts}] {role}:\n{content}\n")
        else:
            preview = m["content"][:100].replace("\n", " ")
            lines.append(f"[{ts}] {role}: {preview}...")
    return "\n".join(lines)


def format_overview_compact(overview: UserOverview) -> str:
    lines = [
        f"用户 {overview.user_id} 概览:",
        f"- 总消息: {overview.total_msgs:,} (用户: {overview.user_msgs:,})",
        f"- 活跃天数: {overview.active_days}, 时间跨度: {overview.first_active[:10]} ~ {overview.last_active[:10]}",
        f"- 互动角色: {overview.total_bots} (深度: {overview.deep_count}, 中: {overview.medium_count}, 短: {overview.short_count}, 试探: {overview.trial_count})",
        f"- 会话数: {overview.usage_patterns.total_sessions}, 平均时长: {overview.usage_patterns.avg_session_length_mins:.0f}分钟",
        "",
        "深度关系角色:",
    ]
    for p in overview.bot_profiles:
        if p.depth_tier == "deep":
            lines.append(f"  - {p.bot_name}: {p.msg_count}条消息, {p.first_ts[:10]}~{p.last_ts[:10]}")
    return "\n".join(lines)


def format_temporal_context(timeline: BotTimeline | None) -> str:
    if not timeline:
        return ""
    lines = ["\n## 时间维度数据\n"]
    lines.append(f"总会话数: {len(timeline.sessions)}")
    for s in timeline.sessions:
        lines.append(f"  会话 {s.session_idx+1}: {s.start_ts[:16]} ~ {s.end_ts[:16]} "
                     f"({s.msg_count}条, {s.duration_mins:.0f}分钟)")
    e = timeline.ending
    lines.append(f"\n结局状态: {e.ending_status}")
    lines.append(f"距最后互动: {e.days_since_last_interaction}天")
    lines.append(f"结尾节奏: {e.pace_at_end}")
    lines.append(f"最后一个会话消息数: {e.last_session_msg_count}")
    lines.append(f"重启次数: {e.restart_count}")
    if timeline.pauses:
        lines.append(f"\n### 停聊事件 ({len(timeline.pauses)} 次)\n")
        for i, p in enumerate(timeline.pauses):
            lines.append(f"--- 停聊 {i+1}: {p.gap_hours:.0f}小时 ({p.pause_ts[:10]} → {p.return_ts[:10]}) ---")
            if p.bots_active_during_pause:
                lines.append(f"停聊期间活跃角色: {', '.join(p.bots_active_during_pause[:5])}")
            lines.append("停前最后消息:")
            for m in p.pre_pause_messages[-3:]:
                role = "USER" if m["role"] == "user" else "AI"
                content = m["content"][:200].replace("\n", " ")
                lines.append(f"  [{role}] {content}")
            if p.post_return_messages:
                lines.append("回来后第一条消息:")
                for m in p.post_return_messages[:2]:
                    role = "USER" if m["role"] == "user" else "AI"
                    content = m["content"][:200].replace("\n", " ")
                    lines.append(f"  [{role}] {content}")
            lines.append("")
    if e.last_messages:
        lines.append("### 结尾最后几条消息\n")
        for m in e.last_messages[-5:]:
            role = "USER" if m["role"] == "user" else "AI"
            content = m["content"][:300].replace("\n", " ")
            lines.append(f"  [{m['timestamp'][:16]}] [{role}] {content}")
    return "\n".join(lines)


def format_replay_context(profile: BotProfile) -> str:
    """Format replay detection data for LLM context."""
    if not profile.replay or not profile.replay.is_replay:
        return ""

    r = profile.replay
    lines = [f"\n## ⚠️ 重玩检测：该角色被重玩了 {r.run_count} 次\n"]
    lines.append(f"- 平均每轮: {r.avg_run_length:.0f} 条消息")
    lines.append(f"- 最短一轮: {r.shortest_run} 条, 最长: {r.longest_run} 条")
    if r.runs_getting_longer:
        lines.append("- 趋势: 每轮越来越长（用户投入加深）")
    elif r.runs_getting_shorter:
        lines.append("- 趋势: 每轮越来越短（用户可能在失去兴趣或反复寻找特定结果）")
    lines.append("")

    # Exit type distribution
    lines.append("### 退出行为分布\n")
    lines.append(f"- 立即重置 (immediate_reset, <30min): {r.immediate_reset_count} 次")
    lines.append(f"- 转向其他角色 (switch_to_other): {r.switch_count} 次")
    lines.append(f"- 暂停后回来 (pause, >24h): {r.pause_count} 次")
    lines.append(f"- 长期流失后回来 (churn, >72h): {r.churn_count} 次")
    lines.append("")

    # Per-run detail table with exit behavior
    lines.append("### 各轮详情\n")
    lines.append("| 轮次 | 消息数 | 时长 | 退出类型 | 间隔 | 期间去了 | 用户首句 |")
    lines.append("|------|--------|------|----------|------|---------|----------|")
    for run in r.runs:
        first_msg = run.first_user_msg[:40].replace("|", "/").replace("\n", " ")
        exit_label = {
            "immediate_reset": "⚡立即重置",
            "switch_to_other": "🔀转角色",
            "pause": "⏸暂停",
            "churn": "💀流失",
            "last_run": "🔚最后一轮",
        }.get(run.exit_type, run.exit_type)
        gap_str = f"{run.gap_to_next_run_mins:.0f}m" if run.gap_to_next_run_mins else "-"
        bots_str = ", ".join(run.bots_between_runs[:2]) if run.bots_between_runs else "-"
        if len(run.bots_between_runs) > 2:
            bots_str += f"+{len(run.bots_between_runs)-2}"
        lines.append(
            f"| {run.run_idx+1} | {run.msg_count} | {run.duration_mins:.0f}m | "
            f"{exit_label} | {gap_str} | {bots_str} | {first_msg} |"
        )
    lines.append("")

    # Per-run endings (last 3 messages of each run)
    lines.append("### 每轮结尾（最后3条消息）\n")
    for run in r.runs:
        if run.msg_count <= 1:
            continue
        exit_label = run.exit_type
        lines.append(f"--- 第 {run.run_idx+1} 轮结尾 [{exit_label}] ---")
        for m in run.last_messages[-3:]:
            role = "USER" if m["role"] == "user" else "AI"
            content = m["content"][:300].replace("\n", " ")
            lines.append(f"  [{role}] {content}")
        if run.bots_between_runs:
            lines.append(f"  → 之后转向: {', '.join(run.bots_between_runs[:3])}")
        lines.append("")

    lines.append(f"""⚠️ 重要分析提示：
- 这 {r.run_count} 轮是独立的剧本重玩，不是一个连续的故事
- 每轮有自己的"结局"——请分别判断每轮是 HE/BE/OE/Interrupted
- 重点分析退出行为模式：
  * 什么样的结局导致用户立即重置？（用户在寻找不同结果？对AI回应不满？）
  * 什么样的结局让用户转向其他角色？（需求暂时满足？被伤害后寻求安慰？）
  * 什么让用户暂停后又回来？（情感需求周期性升起？特定触发？）
  * 什么导致了真正的流失？
- 用户的首句在不同轮次有变化吗？变化说明了什么策略调整？
- 哪些轮次最长（用户最投入）？它们有什么共同特征？""")

    return "\n".join(lines)


def _build_replay_prompt(profile, msgs, overview, segments, timeline):
    """Build a replay-specific prompt that analyzes per-run instead of head+tail.

    For replay bots, the standard head+tail sampling is wrong because it mixes
    messages from different runs. Instead, we send:
    1. Full content of representative runs (first, longest, last)
    2. Abridged view of all other runs (first+last msgs only)
    3. Rich inter-run behavioral data
    """
    replay = profile.replay
    if not replay:
        return None

    overview_text = format_overview_compact(overview)
    temporal_text = format_temporal_context(timeline)
    replay_context = format_replay_context(profile)

    # Select representative runs to send in full
    runs_by_length = sorted(replay.runs, key=lambda r: r.msg_count, reverse=True)
    longest_run = runs_by_length[0] if runs_by_length else None
    first_run = replay.runs[0]
    last_run = replay.runs[-1]

    # Deduplicate (if first IS longest, etc.)
    representative_idxs = set()
    representative_runs = []
    for run in [first_run, longest_run, last_run]:
        if run and run.run_idx not in representative_idxs:
            representative_idxs.add(run.run_idx)
            representative_runs.append(run)

    # Budget: send representative runs in full, others as first+last 3 msgs
    run_sections = []
    for run in replay.runs:
        run_msgs = msgs[run.start_msg_pos : run.end_msg_pos + 1]
        is_representative = run.run_idx in representative_idxs

        if is_representative and run.msg_count <= 150:
            # Full content for representative runs
            content = format_messages_for_llm(_trim_ai_messages(run_msgs, 1000))
            run_sections.append(
                f"\n===== 第 {run.run_idx+1} 轮 [完整] ({run.msg_count}条, {run.duration_mins:.0f}分钟) "
                f"退出={run.exit_type} =====\n{content}"
            )
        elif is_representative:
            # Representative but too long — head+tail within run
            head = format_messages_for_llm(_trim_ai_messages(run_msgs[:30], 800))
            tail = format_messages_for_llm(_trim_ai_messages(run_msgs[-20:], 800))
            run_sections.append(
                f"\n===== 第 {run.run_idx+1} 轮 [采样] ({run.msg_count}条, {run.duration_mins:.0f}分钟) "
                f"退出={run.exit_type} =====\n"
                f"--- 开头 ---\n{head}\n"
                f"[... 中间 {run.msg_count - 50} 条省略 ...]\n"
                f"--- 结尾 ---\n{tail}"
            )
        else:
            # Non-representative: first 3 + last 3 messages only
            first_3 = run_msgs[:3]
            last_3 = run_msgs[-3:] if len(run_msgs) > 3 else []
            content = format_messages_for_llm(first_3)
            if last_3:
                content += f"\n[... 中间 {run.msg_count - 6} 条省略 ...]\n"
                content += format_messages_for_llm(_trim_ai_messages(last_3, 500))
            run_sections.append(
                f"\n----- 第 {run.run_idx+1} 轮 [摘要] ({run.msg_count}条, {run.duration_mins:.0f}分钟) "
                f"退出={run.exit_type} -----\n{content}"
            )

    all_runs_text = "\n".join(run_sections)

    prompt = f"""以下是用户 {overview.user_id} 与角色「{profile.bot_name}」的对话记录。
⚠️ 这个角色被重玩了 {replay.run_count} 次——以下按轮次分开展示。

{overview_text}
{temporal_text}
{replay_context}

---按轮次的对话记录---
{all_runs_text}
---对话记录结束---

请进行深度重玩行为分析：

### 1. 每轮分析
对每一轮分别分析：
- 结局类型（HE/BE/OE/Interrupted）
- 用户的情绪状态
- 用户在这轮尝试了什么不同的策略/选择？

### 2. 退出行为模式（核心问题）
- **立即重置** ({replay.immediate_reset_count}次)：这些轮的结尾有什么共同点？用户对什么不满意？
- **转向其他角色** ({replay.switch_count}次)：用户在什么情绪下离开去找别的角色？那些角色满足了什么不同的需求？
- **暂停后回来** ({replay.pause_count}次)：间隔多久？什么驱动了回归？
- **流失** ({replay.churn_count}次)：什么是"最后一根稻草"？

### 3. 跨轮演化
- 用户从第1轮到第{replay.run_count}轮，策略/需求有什么变化？
- 哪些轮次最成功（用户最满意）？它们有什么共同特征？
- 用户是在寻找一个特定的"完美结局"，还是每次都在探索不同的可能性？

### 4. 产品洞察
- 什么导致了"好的重玩"（用户满意地回来）vs"坏的重玩"（用户挫败地重置）？
- AI在哪些时刻的回应导致用户立即重置？这些是可以修复的吗？
- 如何区分"健康的重玩"（探索型）和"挫败的重玩"（强迫型）？"""

    return prompt


def _trim_ai_messages(msgs: list[dict], max_len: int) -> list[dict]:
    result = []
    for m in msgs:
        if m["role"] == "assistant" and len(m.get("content", "")) > max_len:
            trimmed = dict(m)
            trimmed["content"] = m["content"][:max_len] + "\n[... 消息截断 ...]"
            result.append(trimmed)
        else:
            result.append(m)
    return result


# ============================
# Prompt builders (pure, no API calls)
# ============================

def _build_tier_a_prompt(profile, msgs, overview, segments, timeline):
    conversation_text = format_messages_for_llm(msgs)
    overview_text = format_overview_compact(overview)
    temporal_text = format_temporal_context(timeline)
    replay_text = format_replay_context(profile)
    seg_note = ""
    if segments:
        seg_note = "\n\n启发式信号标记：\n" + "\n".join(
            f"- [{s.signal_type}] msg {s.start_idx}-{s.end_idx}: {s.description}"
            for s in segments
        )
    return f"""以下是用户 {overview.user_id} 与角色「{profile.bot_name}」的完整对话记录（{profile.msg_count} 条消息）。

{overview_text}
{seg_note}
{temporal_text}
{replay_text}

---对话记录---
{conversation_text}
---对话记录结束---

请对这段关系进行深度分析。关注：
1. 这段关系的"弧线"——从开始到结束发生了什么？
2. 用户在这段关系中寻找什么？得到了吗？
3. 有哪些情感转折点？
4. **结局分类**：这段关系的结局是什么类型？（Happy Ending / Bad Ending / Open Ending / Interrupted）为什么？结局时用户的情绪状态是什么？
5. **停聊原因**：每次用户暂停与这个角色的互动，是因为什么？（达到满足？AI失当？转向其他角色？）
6. **复访动机**：如果用户回来过（restart），是什么驱动了回归？回来后对话的性质有变化吗？
7. 停聊期间用户在跟哪些其他角色互动？这说明了什么？
8. 任何让你意外的观察"""


def _build_tier_b_prompt(profile, msgs, overview, segments, timeline):
    replay_text = format_replay_context(profile)
    head_count = min(TIER_B_HEAD_PAIRS * 2, len(msgs) // 3)
    tail_count = min(TIER_B_TAIL_PAIRS * 2, len(msgs) // 3)
    head_msgs = msgs[:head_count]
    tail_msgs = msgs[-tail_count:]
    middle_start = head_count
    middle_end = len(msgs) - tail_count
    middle_segments = [
        s for s in segments
        if any(middle_start <= (m["msg_index"] - msgs[0]["msg_index"]) < middle_end for m in s.messages)
    ]
    overview_text = format_overview_compact(overview)
    head_text = format_messages_for_llm(head_msgs)
    tail_text = format_messages_for_llm(tail_msgs)
    seg_text = ""
    if middle_segments:
        seg_parts = []
        for s in sorted(middle_segments, key=lambda x: x.start_idx)[:15]:
            seg_parts.append(f"\n--- [{s.signal_type}] {s.description} ---")
            seg_parts.append(format_messages_for_llm(s.messages))
        seg_text = "\n".join(seg_parts)
    skipped = len(msgs) - head_count - tail_count
    mid_seg_msgs = sum(len(s.messages) for s in middle_segments[:15])
    temporal_text = format_temporal_context(timeline)

    prompt = f"""以下是用户 {overview.user_id} 与角色「{profile.bot_name}」的对话记录（总计 {profile.msg_count} 条消息）。
由于对话较长，我提供了结构化采样：开头 {head_count} 条 + 结尾 {tail_count} 条 + 中间 {mid_seg_msgs} 条标记的关键片段。
中间跳过了约 {skipped} 条消息。

{overview_text}
{temporal_text}
{replay_text}

---对话开头（前 {head_count} 条）---
{head_text}
---开头结束---

---中间关键片段---
{seg_text if seg_text else "(无显著信号)"}
---中间片段结束---

---对话结尾（后 {tail_count} 条）---
{tail_text}
---结尾结束---

请分析这段关系。即使你只看到了部分对话，也请基于可见内容做出推断：
1. 关系是如何建立的？（从开头看）
2. 关系的当前状态？（从结尾看）
3. 中间的关键片段揭示了什么情感变化？
4. 用户在这段关系中的需求和模式
5. **结局分类**：结局类型（HE/BE/OE/Interrupted）？为什么这样判断？结局时的情绪状态？
6. **停聊原因分析**：结合时间维度数据，每次暂停是因为什么？（故事到了满足点？AI回应失当？被新角色吸引？）
7. **复访动机**：如果有restart事件，用户回来的动机是什么？回来后关系性质有变化吗？
8. 任何意外发现"""

    if len(prompt) > MAX_CONTENT_CHARS:
        head_text = format_messages_for_llm(_trim_ai_messages(head_msgs, 800))
        tail_text = format_messages_for_llm(_trim_ai_messages(tail_msgs, 800))
        # rebuild with trimmed content (simplified - keeping same structure)

    return prompt


# ============================
# Async API call with semaphore
# ============================

async def _async_api_call(
    client: anthropic.AsyncAnthropic,
    sem: asyncio.Semaphore,
    prompt: str,
    system: str = SYSTEM_PROMPT,
    max_tokens: int = 4096,
    model: str = ANALYSIS_MODEL,
) -> str:
    async with sem:
        response = await client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text


# ============================
# Tier A/B: Parallel single-bot analysis
# ============================

async def _analyze_single_bot_async(
    client: anthropic.AsyncAnthropic,
    sem: asyncio.Semaphore,
    profile: BotProfile,
    msgs: list[dict],
    overview: UserOverview,
    segments: list[Segment],
    timeline: BotTimeline | None,
    tier: str,
    custom_system_prompt: str | None = None,
    custom_prompt_builder=None,
) -> tuple[str, str]:
    """Returns (bot_name, analysis_text).

    If custom_prompt_builder is provided, it's called as:
        custom_prompt_builder(profile, msgs, overview, segments, timeline, tier) -> str
    and used instead of the built-in prompt builders.
    """
    system = custom_system_prompt or SYSTEM_PROMPT

    # V2 custom prompt path
    if custom_prompt_builder:
        prompt = custom_prompt_builder(profile, msgs, overview, segments, timeline, tier)
        max_tok = 6000 if (profile.replay and profile.replay.run_count > 5) else 4096
        result = await _async_api_call(client, sem, prompt, system=system, max_tokens=max_tok)
        return profile.bot_name, result

    # V1 standard path (unchanged)
    # For replay bots, use dedicated replay analysis strategy
    if profile.replay and profile.replay.is_replay and profile.replay.run_count >= 2:
        replay_prompt = _build_replay_prompt(profile, msgs, overview, segments, timeline)
        if replay_prompt:
            max_tok = 6000 if profile.replay.run_count > 5 else 4096
            result = await _async_api_call(client, sem, replay_prompt, system=system, max_tokens=max_tok)
            return profile.bot_name, result

    # Standard analysis for non-replay bots
    if tier == "A":
        prompt = _build_tier_a_prompt(profile, msgs, overview, segments, timeline)
        result = await _async_api_call(client, sem, prompt, system=system)
    elif tier == "B":
        prompt = _build_tier_b_prompt(profile, msgs, overview, segments, timeline)
        result = await _async_api_call(client, sem, prompt, system=system)
    else:
        result = await _analyze_tier_c_async(client, sem, profile, msgs, overview, segments, timeline)
    return profile.bot_name, result


# ============================
# Tier A batch: multiple small bots in one call
# ============================

def _build_batch_tier_a_prompt(batch_items, overview):
    """Build a single prompt containing multiple small bot conversations."""
    overview_text = format_overview_compact(overview)
    parts = [f"以下是用户 {overview.user_id} 与多个角色的对话记录。请对每个角色分别进行深度分析。\n\n{overview_text}\n"]

    for profile, msgs, segments, timeline in batch_items:
        temporal_text = format_temporal_context(timeline)
        replay_text = format_replay_context(profile)
        conversation_text = format_messages_for_llm(msgs)
        seg_note = ""
        if segments:
            seg_note = "\n启发式信号：" + "; ".join(
                f"[{s.signal_type}] msg {s.start_idx}-{s.end_idx}: {s.description}"
                for s in segments[:5]
            )

        parts.append(f"""
===== 角色「{profile.bot_name}」({profile.msg_count} 条消息) =====
{temporal_text}
{replay_text}
{seg_note}

---对话记录---
{conversation_text}
---对话记录结束---
""")

    bot_names = "、".join(f"「{item[0].bot_name}」" for item in batch_items)
    parts.append(f"""
请对以上 {len(batch_items)} 个角色（{bot_names}）分别进行深度分析。

对每个角色，用以下格式输出：

## [角色名]

然后分析：
1. 关系弧线
2. 情感转折点
3. **结局分类**（HE/BE/OE/Interrupted）及原因
4. **停聊原因**和**复访动机**
5. 意外观察""")

    return "\n".join(parts)


def _parse_batch_response(response_text: str, bot_names: list[str]) -> dict[str, str]:
    """Parse a batch response into per-bot analyses.

    Tries multiple split strategies to handle diverse LLM output formats.
    """
    results = {}

    # Strategy 1: Split by ## or # headings that contain bot names
    # Find positions of each bot name in the response
    name_positions = []
    for name in bot_names:
        # Try various heading patterns the LLM might use
        for pattern in [f"## {name}", f"## 「{name}」", f"## [{name}]",
                        f"# {name}", f"# 「{name}」", f"**{name}**",
                        f"### {name}", f"### 「{name}」",
                        f"===== 角色「{name}」", f"## 角色「{name}」",
                        f"## 角色: {name}", f"## 角色：{name}"]:
            pos = response_text.find(pattern)
            if pos >= 0:
                name_positions.append((pos, name, len(pattern)))
                break

    if len(name_positions) >= len(bot_names):
        # All names found — extract sections between them
        name_positions.sort(key=lambda x: x[0])
        for i, (pos, name, plen) in enumerate(name_positions):
            start = pos + plen
            end = name_positions[i + 1][0] if i + 1 < len(name_positions) else len(response_text)
            results[name] = response_text[start:end].strip()
    elif len(name_positions) > 0:
        # Partial match — extract what we can
        name_positions.sort(key=lambda x: x[0])
        for i, (pos, name, plen) in enumerate(name_positions):
            start = pos + plen
            end = name_positions[i + 1][0] if i + 1 < len(name_positions) else len(response_text)
            results[name] = response_text[start:end].strip()

    # Strategy 2: If we still have missing bots, try splitting by "## " generically
    if len(results) < len(bot_names):
        sections = response_text.split("## ")
        for section in sections[1:]:
            first_line = section.split("\n")[0].strip()
            for name in bot_names:
                if name not in results and name in first_line:
                    results[name] = section[len(first_line):].strip()
                    break

    # Strategy 3: If only 1 bot missing and we have leftover text, assign it
    missing = [n for n in bot_names if n not in results]
    if len(missing) == 1 and len(results) > 0:
        # Find text not yet assigned
        all_assigned = " ".join(results.values())
        remaining = response_text
        for v in results.values():
            remaining = remaining.replace(v, "", 1)
        if len(remaining.strip()) > 50:
            results[missing[0]] = remaining.strip()

    # Strategy 4: If batch has only 1 bot and no results, assign entire response
    if len(bot_names) == 1 and not results:
        results[bot_names[0]] = response_text.strip()

    # Fill any still-missing bots with fallback marker
    for name in bot_names:
        if name not in results or len(results[name]) < 10:
            results[name] = f"(批量分析中未能提取「{name}」的结果，需要单独重跑)"

    return results


# ============================
# Tier C: Async with parallel chunks
# ============================

async def _analyze_tier_c_async(
    client: anthropic.AsyncAnthropic,
    sem: asyncio.Semaphore,
    profile: BotProfile,
    msgs: list[dict],
    overview: UserOverview,
    segments: list[Segment],
    timeline: BotTimeline | None,
) -> str:
    overview_text = format_overview_compact(overview)

    # Pass 1: Scan chunks IN PARALLEL
    print(f"  [Tier C Pass 1] Scanning {profile.bot_name} — {len(msgs)//TIER_C_CHUNK_SIZE + 1} chunks in parallel...")
    chunk_tasks = []
    for i in range(0, len(msgs), TIER_C_CHUNK_SIZE):
        chunk = msgs[i : i + TIER_C_CHUNK_SIZE]
        chunk_text = format_messages_for_llm(chunk)
        if len(chunk_text) > MAX_CONTENT_CHARS // 2:
            chunk = _trim_ai_messages(chunk, 500)
            chunk_text = format_messages_for_llm(chunk)

        chunk_prompt = f"""这是用户与角色「{profile.bot_name}」对话的第 {i+1}-{i+len(chunk)} 条消息（共 {len(msgs)} 条）。

{chunk_text}

请用 3-5 句话总结这段对话中发生了什么。特别标注：
- 任何情感转折点（用 ⚡ 标记）
- 关系变化（用 💔 或 ❤️ 标记）
- 情感强度（1-10 分）
- 用户的情绪状态"""

        chunk_tasks.append((i, len(chunk), _async_api_call(
            client, sem, chunk_prompt,
            system="你是对话分析助手。简洁地总结对话片段。用中文回答。",
            max_tokens=500,
        )))

    # Gather all chunk results
    chunk_results = await asyncio.gather(*(task for _, _, task in chunk_tasks))
    chunk_summaries = []
    for (i, chunk_len, _), result in zip(chunk_tasks, chunk_results):
        chunk_summaries.append({
            "range": f"{i+1}-{i+chunk_len}",
            "summary": result,
        })

    print(f"  [Tier C Pass 1] Done — {len(chunk_summaries)} summaries")

    # Pass 2: Deep analysis
    head_count = min(TIER_C_DEEP_HEAD * 2, len(msgs) // 4)
    tail_count = min(TIER_C_DEEP_TAIL * 2, len(msgs) // 4)
    head_text = format_messages_for_llm(_trim_ai_messages(msgs[:head_count], 1000))
    tail_text = format_messages_for_llm(_trim_ai_messages(msgs[-tail_count:], 1000))

    outline = "\n".join(f"[消息 {cs['range']}] {cs['summary']}" for cs in chunk_summaries)

    high_signal_segs = sorted(segments, key=lambda s: s.strength, reverse=True)[:10]
    seg_text = ""
    if high_signal_segs:
        seg_parts = []
        for s in high_signal_segs:
            seg_parts.append(f"\n--- [{s.signal_type}] {s.description} ---")
            seg_parts.append(format_messages_for_llm(s.messages))
        seg_text = "\n".join(seg_parts)

    temporal_text = format_temporal_context(timeline)
    replay_text = format_replay_context(profile)

    deep_prompt = f"""你正在分析用户 {overview.user_id} 与角色「{profile.bot_name}」的深度关系（{profile.msg_count} 条消息）。

{overview_text}
{temporal_text}
{replay_text}

## 对话章节概要（基于逐段扫描）
{outline}

## 对话开头（前 {head_count} 条消息）
{head_text}

## 高信号片段
{seg_text if seg_text else "(无)"}

## 对话结尾（后 {tail_count} 条消息）
{tail_text}

基于以上信息，请写一份这段关系的深度分析报告：
1. 关系的完整弧线——起承转合
2. 关键情感事件及其影响
3. 用户在这段关系中的核心需求
4. **结局分类与影响**：
   - 结局类型（Happy Ending / Bad Ending / Open Ending / Interrupted）
   - 结局时用户的情绪状态
   - 结局后用户做了什么？（转向其他角色？沉默？复访？）
5. **停聊时间线**：逐一分析每次暂停——
   - 是在什么剧情/情绪节点停的？
   - 停聊期间用户在跟谁互动？
   - 这暗示了什么情感需求转移？
6. **复访动机**：如果用户有restart行为——
   - 间隔多久回来？
   - 回来后对话性质变了吗？
   - 是同一个情感需求还是新的需求？
7. 对产品团队的启示——这段关系告诉我们什么？
8. 任何意外发现"""

    print(f"  [Tier C Pass 2] Running deep analysis...")
    result = await _async_api_call(client, sem, deep_prompt, max_tokens=6000)
    return result


# ============================
# Synthesis functions (async)
# ============================

async def _analyze_endings_async(client, sem, overview, bot_analyses):
    if not overview.temporal:
        return "无时间维度数据"
    t = overview.temporal
    ending_data = []
    for tl in t.bot_timelines:
        e = tl.ending
        if e.ending_status == "active" and e.total_sessions <= 1:
            continue
        ending_data.append({
            "name": e.bot_name, "status": e.ending_status,
            "days_since": e.days_since_last_interaction,
            "sessions": e.total_sessions, "pace": e.pace_at_end,
            "restarts": e.restart_count,
        })
    restart_data = []
    for tl in t.bot_timelines:
        for r in tl.restarts:
            restart_data.append({
                "bot": r.bot_name, "gap_hours": r.gap_hours,
                "bots_during": r.bots_used_during_gap[:3],
                "msgs_during": r.msgs_sent_during_gap,
            })
    window_summary = ""
    if t.cross_bot_windows:
        lines = []
        for w in t.cross_bot_windows:
            lines.append(f"  {w.week_start}: {len(w.active_bots)}个活跃角色, 主角色={w.dominant_bot}({w.dominant_msgs}条)")
            if w.new_bots_this_week:
                lines.append(f"    新增: {', '.join(w.new_bots_this_week[:3])}")
            if w.dropped_bots_this_week:
                lines.append(f"    流失: {', '.join(w.dropped_bots_this_week[:3])}")
        window_summary = "\n".join(lines)

    ending_table = "\n".join(
        f"- {d['name']}: 状态={d['status']}, 距今{d['days_since']}天, "
        f"{d['sessions']}个会话, 结尾节奏={d['pace']}, 重启{d['restarts']}次"
        for d in ending_data[:30]
    )
    restart_table = "\n".join(
        f"- {r['bot']}: 离开{r['gap_hours']:.0f}h后回归, "
        f"期间与{len(r['bots_during'])}个角色互动{r['msgs_during']}条消息"
        for r in sorted(restart_data, key=lambda x: -x['gap_hours'])[:20]
    )

    prompt = f"""你已经分析了用户 {overview.user_id} 与多个AI角色的关系。现在请专门分析"结局"和"时间"维度。

## 各角色结局状态
{ending_table}

## 重启事件（离开>72h后回归）
{restart_table}

## 每周跨角色活动
{window_summary}

请深入分析：

### 1. 结局类型统计与模式
- 基于你之前对每个角色的分析，估算：有多少段关系是 HE / BE / OE / Interrupted？
- 不同结局类型后用户的行为有什么区别？（HE后是否复访？BE后是否回避？）
- 哪些结局导致了用户的留存，哪些导致了沉默？

### 2. 停聊原因分类
- 用户停止与某角色互动的原因可以分为哪几类？每类大概占多少比例？
- AI回应失当导致的停聊有多少？具体是什么类型的失当？
- 故事达到自然终点 vs 被打断 vs 被新角色替代——哪种最常见？

### 3. 跨角色时间交叉分析
- 用户在某段停聊期是否对应另一角色的投入加深？
- 有没有"角色替代"模式？（A角色结局后立刻转向B角色，且B的设定与A相似）
- 多角色并行互动说明了什么？是不同需求的分工，还是情感分散策略？

### 4. 复访动机深度分析
- 长时间离开后回归的驱动力是什么？（情感需求再次升起？特定触发事件？）
- 复访后对话的性质相比之前有变化吗？
- 哪些角色被反复restart？这些角色有什么共同特征？

### 5. 对产品的具体建议
- 不同结局类型应该触发什么样的产品干预？
- "即将BE"的信号是什么？产品能在什么时候介入？
- 如何利用"复访动机"来设计召回策略？"""

    return await _async_api_call(client, sem, prompt, max_tokens=6000)


async def _analyze_abandoned_async(client, sem, overview, bot_groups):
    abandoned = [p for p in overview.bot_profiles if p.depth_tier in ("trial", "short")]
    if not abandoned:
        return "无试探/短对话角色"
    samples = []
    for p in abandoned[:20]:
        msgs = bot_groups.get(p.bot_id, [])
        if msgs:
            text = format_messages_for_llm(msgs[:10])
            samples.append(f"\n--- {p.bot_name} ({p.msg_count} msgs) ---\n{text}")

    prompt = f"""以下是用户试探了但很快放弃的角色对话样本（共 {len(abandoned)} 个试探/短对话角色，这里展示 {len(samples)} 个样本）。

{"".join(samples)}

请分析：
1. 用户放弃这些角色的常见原因是什么？
2. 放弃的时机有没有规律？（第几条消息时放弃？）
3. 用户在试探时寻找什么？什么让他们决定不继续？
4. 这些"失败的开始"告诉我们什么关于用户的偏好？"""

    return await _async_api_call(client, sem, prompt, max_tokens=3000)


async def _analyze_cross_bot_async(client, sem, bot_analyses, overview, abandoned_summary, endings_analysis):
    overview_text = format_overview_compact(overview)
    analyses_text = ""
    for bot_name, analysis in bot_analyses.items():
        summary = analysis[:1500]
        if len(analysis) > 1500:
            summary += "\n[... 分析截断 ...]"
        analyses_text += f"\n### {bot_name}\n{summary}\n"
    endings_compact = endings_analysis[:3000] if endings_analysis else "(无)"

    prompt = f"""你已经分析了用户 {overview.user_id} 与多个 AI 角色的关系。现在请做一个跨角色的综合分析。

{overview_text}

## 各角色分析摘要
{analyses_text}

## 被放弃角色的模式
{abandoned_summary}

## 结局与时间维度分析
{endings_compact}

请写一份综合分析报告，包括：

1. **用户画像**：这是一个什么样的人？他们在这个平台上寻找什么？
2. **情感需求图谱**：用户的核心情感需求是什么？不同角色满足了哪些不同的需求？
3. **行为模式**：
   - 用户如何选择角色？什么让他们留下，什么让他们离开？
   - 有没有"探索-深入-厌倦-新探索"的循环？
   - 多角色并行互动意味着什么？
4. **时间维度洞察**：
   - 用户的情感需求如何在不同角色间转移？
   - 结局类型（HE/BE/OE）与后续行为的关系
   - 停聊和复访的核心驱动力是什么？
5. **关键发现**：
   - 什么让你最意外？
   - 有什么是产品团队可能完全没想到的？
   - 这个用户的数据支持或反驳了哪些常见假设？
6. **产品启示**：
   - 对留存、付费、体验优化有什么具体建议？
   - 不同结局类型应该触发什么产品干预？
   - 这个用户的经历揭示了什么产品风险或机会？
7. **用户旅程叙事**：用 2-3 段话，讲述这个用户在平台上 6 个月的故事，重点包括时间线上的关键转折"""

    return await _async_api_call(client, sem, prompt, max_tokens=6000)


# ============================
# Report generation
# ============================

def generate_report(overview, bot_analyses, abandoned_analysis, endings_analysis, cross_analysis, output_dir):
    lines = [f"# 用户深度分析报告: {overview.user_id}\n"]
    lines.append(f"*生成时间: {time.strftime('%Y-%m-%d %H:%M')}*\n")
    lines.append(f"*数据范围: {overview.first_active[:10]} ~ {overview.last_active[:10]}*\n")
    lines.append("## 综合分析\n")
    lines.append(cross_analysis)
    lines.append("")
    lines.append("---\n")
    lines.append("## 结局与时间维度分析\n")
    lines.append(endings_analysis)
    lines.append("")
    lines.append("---\n")
    lines.append("## 深度关系分析\n")
    for bot_name, analysis in bot_analyses.items():
        lines.append(f"### {bot_name}\n")
        lines.append(analysis)
        lines.append("")
    lines.append("---\n")
    lines.append("## 放弃角色分析\n")
    lines.append(abandoned_analysis)
    lines.append("")
    report_text = "\n".join(lines)
    report_path = os.path.join(output_dir, "analysis.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    return report_path


# ============================
# Progress management
# ============================

def _load_progress(output_dir: str) -> dict[str, str]:
    progress_path = os.path.join(output_dir, "bot_analyses_progress.json")
    if os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_progress(output_dir: str, bot_analyses: dict[str, str]):
    progress_path = os.path.join(output_dir, "bot_analyses_progress.json")
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(bot_analyses, f, ensure_ascii=False, indent=2)


# ============================
# Main orchestrator (async)
# ============================

async def _run_analysis_async(
    csv_path: str,
    overview: UserOverview,
    output_dir: str,
    bot_filter: list[str] | None = None,
    deep_only: bool = False,
) -> str:
    client = get_async_client()
    sem = asyncio.Semaphore(MAX_CONCURRENT_API_CALLS)
    rows = load_csv(csv_path)
    bot_groups = group_by_bot(rows)

    seg_by_bot = defaultdict(list)
    for seg in overview.segments:
        seg_by_bot[seg.bot_id].append(seg)

    timeline_by_bot = {}
    if overview.temporal:
        for tl in overview.temporal.bot_timelines:
            timeline_by_bot[tl.bot_id] = tl

    if deep_only:
        bots_to_analyze = [p for p in overview.bot_profiles if p.depth_tier == "deep"]
    else:
        bots_to_analyze = [p for p in overview.bot_profiles if p.depth_tier in ("deep", "medium")]
    if bot_filter:
        bots_to_analyze = [p for p in bots_to_analyze if p.bot_name in bot_filter]

    # Load progress
    bot_analyses = _load_progress(output_dir)
    already_done = set(bot_analyses.keys())
    if already_done:
        print(f"[analysis] Resuming: {len(already_done)} bots already analyzed")

    remaining = [p for p in bots_to_analyze if p.bot_name not in already_done]
    total_tokens = sum(p.estimated_tokens for p in remaining)
    print(f"\n[analysis] Will analyze {len(remaining)} bots (~{total_tokens:,} est. input tokens)")
    print(f"[analysis] Concurrency: {MAX_CONCURRENT_API_CALLS} parallel API calls")

    # ---- Separate into tiers ----
    # Replay bots always go to parallel (not batch) regardless of tier
    tier_a_bots = []  # non-replay Tier A → batch
    tier_b_bots = []  # Tier B + replay Tier A → parallel individual
    tier_c_bots = []  # Tier C → parallel chunks
    replay_count = 0
    for p in remaining:
        tier = determine_tier(p)
        is_replay = p.replay and p.replay.is_replay and p.replay.run_count >= 2
        if is_replay:
            # Replay bots need dedicated per-run analysis, can't batch
            tier_b_bots.append(p)
            replay_count += 1
        elif tier == "A":
            tier_a_bots.append(p)
        elif tier == "B":
            tier_b_bots.append(p)
        else:
            tier_c_bots.append(p)

    print(f"[analysis] Tier A: {len(tier_a_bots)} bots (will batch), "
          f"Tier B/Replay: {len(tier_b_bots)} bots ({replay_count} replay, parallel), "
          f"Tier C: {len(tier_c_bots)} bots (parallel chunks)")

    # ---- Phase 1: Batch Tier A bots ----
    if tier_a_bots:
        print(f"\n[analysis] === Phase 1: Batching {len(tier_a_bots)} Tier A bots ===")
        # Group into batches
        batches = []
        current_batch = []
        current_tokens = 0
        for p in tier_a_bots:
            if (len(current_batch) >= BATCH_TIER_A_MAX_BOTS or
                    current_tokens + p.estimated_tokens > BATCH_TIER_A_TOKEN_BUDGET) and current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            current_batch.append(p)
            current_tokens += p.estimated_tokens
        if current_batch:
            batches.append(current_batch)

        print(f"  {len(tier_a_bots)} bots → {len(batches)} batch calls")

        async def _run_batch(batch_profiles):
            items = []
            for p in batch_profiles:
                msgs = bot_groups.get(p.bot_id, [])
                segs = seg_by_bot.get(p.bot_id, [])
                tl = timeline_by_bot.get(p.bot_id)
                items.append((p, msgs, segs, tl))
            prompt = _build_batch_tier_a_prompt(items, overview)
            result = await _async_api_call(client, sem, prompt, max_tokens=6000)
            names = [p.bot_name for p in batch_profiles]
            return _parse_batch_response(result, names)

        batch_tasks = [_run_batch(batch) for batch in batches]
        batch_results = await asyncio.gather(*batch_tasks)

        for batch_result in batch_results:
            for name, analysis in batch_result.items():
                bot_analyses[name] = analysis
                print(f"  ✓ {name} ({len(analysis)} chars)")
        _save_progress(output_dir, bot_analyses)

    # ---- Phase 2: Parallel Tier B + Tier C ----
    parallel_bots = tier_b_bots + tier_c_bots
    if parallel_bots:
        print(f"\n[analysis] === Phase 2: {len(parallel_bots)} Tier B/C bots in parallel ===")

        async def _run_single(p):
            tier = determine_tier(p)
            msgs = bot_groups.get(p.bot_id, [])
            segs = seg_by_bot.get(p.bot_id, [])
            tl = timeline_by_bot.get(p.bot_id)
            print(f"  → {p.bot_name} [Tier {tier}, {p.msg_count} msgs]")
            name, result = await _analyze_single_bot_async(
                client, sem, p, msgs, overview, segs, tl, tier
            )
            print(f"  ✓ {name} ({len(result)} chars)")
            return name, result

        tasks = [_run_single(p) for p in parallel_bots]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            if isinstance(r, Exception):
                print(f"  ERROR: {r}")
            else:
                name, analysis = r
                bot_analyses[name] = analysis
        _save_progress(output_dir, bot_analyses)

    # ---- Phase 3: Synthesis (abandoned + endings + cross-bot in parallel where possible) ----
    print(f"\n[analysis] === Phase 3: Synthesis ===")

    # Abandoned and endings can run in parallel
    abandoned_task = _analyze_abandoned_async(client, sem, overview, bot_groups)
    endings_task = _analyze_endings_async(client, sem, overview, bot_analyses)
    abandoned_analysis, endings_analysis = await asyncio.gather(abandoned_task, endings_task)
    print(f"  ✓ Abandoned analysis ({len(abandoned_analysis)} chars)")
    print(f"  ✓ Endings analysis ({len(endings_analysis)} chars)")

    # Cross-bot depends on the above
    cross_analysis = await _analyze_cross_bot_async(
        client, sem, bot_analyses, overview, abandoned_analysis, endings_analysis
    )
    print(f"  ✓ Cross-bot synthesis ({len(cross_analysis)} chars)")

    # Generate report
    report_path = generate_report(overview, bot_analyses, abandoned_analysis, endings_analysis, cross_analysis, output_dir)
    print(f"\n[analysis] Report written to: {report_path}")
    return report_path


def run_analysis(
    csv_path: str,
    overview: UserOverview,
    output_dir: str,
    bot_filter: list[str] | None = None,
    deep_only: bool = False,
) -> str:
    """Run full LLM analysis pipeline V1 (sync wrapper for async internals)."""
    return asyncio.run(_run_analysis_async(csv_path, overview, output_dir, bot_filter, deep_only))


# ============================
# V2: Task-driven analysis entry point
# ============================

async def _run_task_analysis_async(
    csv_path: str,
    overview: UserOverview,
    output_dir: str,
    custom_system_prompt: str | None = None,
    custom_prompt_builder=None,
    custom_synthesis_prompt: str | None = None,
) -> dict[str, str]:
    """V2 analysis: uses dynamic prompts, returns structured results.

    Returns dict with:
      - "bot_analyses": {bot_name: analysis_text}
      - "synthesis": cross-bot synthesis text
    """
    client = get_async_client()
    sem = asyncio.Semaphore(MAX_CONCURRENT_API_CALLS)
    rows = load_csv(csv_path)
    bot_groups = group_by_bot(rows)

    seg_by_bot = defaultdict(list)
    for seg in overview.segments:
        seg_by_bot[seg.bot_id].append(seg)

    timeline_by_bot = {}
    if overview.temporal:
        for tl in overview.temporal.bot_timelines:
            timeline_by_bot[tl.bot_id] = tl

    # Analyze all deep + medium bots
    bots_to_analyze = [p for p in overview.bot_profiles if p.depth_tier in ("deep", "medium")]

    # Load progress for resume
    bot_analyses = _load_progress(output_dir)
    already_done = set(bot_analyses.keys())
    remaining = [p for p in bots_to_analyze if p.bot_name not in already_done]

    total_tokens = sum(p.estimated_tokens for p in remaining)
    print(f"[v2-analysis] {len(remaining)} bots to analyze (~{total_tokens:,} tokens)")

    system = custom_system_prompt or SYSTEM_PROMPT

    # All bots in parallel (no batching in V2 — custom prompts need individual calls)
    if remaining:
        async def _run_single(p):
            tier = determine_tier(p)
            msgs = bot_groups.get(p.bot_id, [])
            segs = seg_by_bot.get(p.bot_id, [])
            tl = timeline_by_bot.get(p.bot_id)
            print(f"  → {p.bot_name} [Tier {tier}, {p.msg_count} msgs]")
            name, result = await _analyze_single_bot_async(
                client, sem, p, msgs, overview, segs, tl, tier,
                custom_system_prompt=system,
                custom_prompt_builder=custom_prompt_builder,
            )
            print(f"  ✓ {name} ({len(result)} chars)")
            return name, result

        tasks = [_run_single(p) for p in remaining]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            if isinstance(r, Exception):
                print(f"  ERROR: {r}")
            else:
                name, analysis = r
                bot_analyses[name] = analysis
        _save_progress(output_dir, bot_analyses)

    # Synthesis
    if custom_synthesis_prompt:
        print("[v2-analysis] Running custom synthesis...")
        synthesis = await _async_api_call(client, sem, custom_synthesis_prompt, system=system, max_tokens=6000)
    else:
        # Use V1 synthesis
        abandoned = await _analyze_abandoned_async(client, sem, overview, bot_groups)
        endings = await _analyze_endings_async(client, sem, overview, bot_analyses)
        synthesis = await _analyze_cross_bot_async(client, sem, bot_analyses, overview, abandoned, endings)

    print(f"[v2-analysis] Synthesis: {len(synthesis)} chars")

    return {
        "bot_analyses": bot_analyses,
        "synthesis": synthesis,
    }


def run_task_analysis(
    csv_path: str,
    overview: UserOverview,
    output_dir: str,
    custom_system_prompt: str | None = None,
    custom_prompt_builder=None,
    custom_synthesis_prompt: str | None = None,
) -> dict[str, str]:
    """V2 task-driven analysis (sync wrapper)."""
    return asyncio.run(_run_task_analysis_async(
        csv_path, overview, output_dir,
        custom_system_prompt, custom_prompt_builder, custom_synthesis_prompt,
    ))
