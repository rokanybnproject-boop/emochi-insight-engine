"""V2 Dynamic Prompt Generator.

Decomposes V1 handcrafted prompts into composable blocks per dimension × depth.
Assembles task-specific prompts based on AnalysisPlan.

Reuses V1 data preparation functions (format_messages_for_llm, etc.) from llm_analysis.py.
"""

from models_v2 import AnalysisPlan, AnalysisDimension, DepthLevel, UserTag


# ============================
# Base system prompt (shared core)
# ============================

SYSTEM_PROMPT_BASE = """你是一个用户体验研究员，专门分析 AI 角色扮演平台（Emochi）上的用户行为。

你的分析对象是真实用户与 AI 角色之间的对话记录。这些不是普通的客服对话——它们是有情节、情感发展、关系变化的沉浸式故事互动。用户在这里投入了真实的情感。

分析原则：
- 不要用模板化的分类，用你自己的话描述你观察到的东西
- 关注让你感到意外的、跟直觉不同的发现
- 区分用户的"角色扮演行为"和"真实情感流露"
- 注意沉默、离开、回来这些行为本身传递的信息
- 用中文输出分析"""


# ============================
# Prompt blocks per dimension × depth
# Extracted and decomposed from V1 handcrafted prompts
# ============================

PROMPT_BLOCKS = {
    "emotional_arc": {
        "deep": """**关系弧线与情感转折（深度分析）**：
1. 这段关系的完整"弧线"——从开始到结束发生了什么？
2. 用户在这段关系中寻找什么？得到了吗？
3. 有哪些关键情感转折点？每个转折点的触发原因是什么？
4. 用户的情绪在对话过程中如何变化？""",
        "medium": "**关系弧线**：简述这段关系的发展弧线、关键转折点和用户情绪变化。",
        "light": "**关系弧线**：一句话概括这段关系的性质和走向。",
    },

    "ending_patterns": {
        "deep": """**结局分类与影响（深度分析）**：
1. 结局类型（Happy Ending / Bad Ending / Open Ending / Interrupted）？为什么这样判断？
2. 结局时用户的情绪状态是什么？
3. 结局后用户做了什么？（转向其他角色？沉默？复访？）
4. 这个结局对用户后续行为的影响是什么？""",
        "medium": "**结局分类**：判断结局类型(HE/BE/OE/Interrupted)并简述原因和对后续行为的影响。",
        "light": "**结局**：标注结局类型(HE/BE/OE/Interrupted)。",
    },

    "replay_behavior": {
        "deep": """**重玩行为深度分析**：
1. 每轮重玩的结局分别是什么类型？
2. 退出行为模式：立即重置 vs 转角色 vs 暂停 vs 流失各占多少？
3. 什么样的结局导致立即重置？什么让用户暂停后回来？
4. 用户的策略在不同轮次间如何演化？
5. 哪些轮次最成功（用户最满意）？共同特征是什么？
6. 区分"健康重玩"（探索型）和"挫败重玩"（强迫型）""",
        "medium": "**重玩行为**：统计重玩轮次和退出类型分布，分析用户策略的跨轮演化趋势。",
        "light": "**重玩**：标注重玩次数和主要退出类型。",
    },

    "temporal_dynamics": {
        "deep": """**时间维度深度分析**：
1. 每次停聊的原因：是在什么剧情/情绪节点停的？
2. 停聊期间用户在跟谁互动？这暗示了什么情感需求转移？
3. 复访动机：间隔多久回来？回来后对话性质变了吗？
4. 会话节奏变化说明了什么？加速意味着什么？减速呢？""",
        "medium": "**时间维度**：分析主要的停聊原因和复访动机，标注跨角色切换模式。",
        "light": "**时间**：标注主要停聊/复访事件。",
    },

    "user_needs": {
        "deep": """**用户情感需求深度分析**：
1. 用户的核心情感需求是什么？（被保护？被理解？被挑战？逃避现实？探索幻想？）
2. 不同角色满足了哪些不同层次的需求？
3. 需求是否随时间变化？如何变化？
4. 用户的需求与其角色选择策略之间的关系是什么？""",
        "medium": "**情感需求**：识别用户的1-3个核心情感需求及其在不同角色中的表现。",
        "light": "**需求**：一句话标注用户的核心情感需求。",
    },

    "bot_selection": {
        "deep": """**角色选择策略深度分析**：
1. 用户的前5个角色选择了什么类型？什么让用户点进去？
2. 试探后留下 vs 放弃的决定因素是什么？
3. 入坑路径是什么？（什么题材→什么深度→什么付费点？）
4. 角色描述/开场白中哪些元素最能吸引这个用户？""",
        "medium": "**角色选择**：分析用户的角色偏好类型和试探/留下/放弃的规律。",
        "light": "**角色偏好**：标注用户偏好的角色类型/题材。",
    },

    "ai_quality": {
        "deep": """**AI回应质量影响分析**：
1. AI在哪些时刻的回应导致了用户不满或离开？
2. 具体的AI失当模式：角色不一致？情节记忆缺失？情感发展不连贯？回应过于模板化？
3. 用户对AI质量问题的反应方式：直接表达不满？沉默离开？立即重置？
4. 哪些AI表现让用户最投入？""",
        "medium": "**AI质量**：识别主要的AI失当模式及其对用户行为的影响。",
        "light": "**AI质量**：是否有明显的AI失当事件？",
    },

    "engagement_depth": {
        "deep": """**投入度深度分析**：
1. 消息长度模式：用户在什么时候写更长的消息？长消息的内容特征？
2. 会话时长分布：最长的会话在做什么？
3. 用户投入度的变化趋势：是在增加还是减少？
4. 什么信号预示着用户即将深度投入或即将离开？""",
        "medium": "**投入度**：分析消息长度趋势和会话时长模式，识别投入度变化信号。",
        "light": "**投入度**：标注用户的平均投入水平(高/中/低)。",
    },

    "cross_bot_dynamics": {
        "deep": """**跨角色动态深度分析**：
1. 用户同时使用多个角色是什么模式？是需求分工还是替代？
2. 是否存在"角色替代"现象？（A结束后转向设定类似的B）
3. 情感需求如何在不同角色间转移？
4. 多角色并行互动说明了什么关于用户的情感策略？""",
        "medium": "**跨角色动态**：分析多角色使用模式和角色间的替代/分工关系。",
        "light": "**跨角色**：标注是否有明显的角色替代或需求分工模式。",
    },
}


# ============================
# System Prompt Builder
# ============================

def build_system_prompt(
    plan: AnalysisPlan,
    user_tags: list[UserTag] | None = None,
) -> str:
    """Build task-adapted system prompt.

    - Core persona from V1
    - Task-specific focus injected
    - User history context if available
    """
    parts = [SYSTEM_PROMPT_BASE]

    # Task focus
    parts.append(f"\n\n本次分析任务：{plan.task_description}")
    if plan.task_context:
        parts.append(f"任务背景：{plan.task_context}")

    # Active dimensions
    active = [(name, dim) for name, dim in plan.dimensions.items() if dim.depth != DepthLevel.SKIP]
    if active:
        focus_list = ", ".join(f"{dim.description}({dim.depth.value})" for _, dim in active)
        parts.append(f"\n本次重点关注维度：{focus_list}")

    skipped = [name for name, dim in plan.dimensions.items() if dim.depth == DepthLevel.SKIP]
    if skipped:
        parts.append(f"本次不需要分析的维度：{', '.join(skipped)}")

    # User history
    if user_tags:
        tag_summary = "; ".join(f"{t.tag}({t.category}, confidence={t.confidence})" for t in user_tags[:10])
        parts.append(f"\n该用户已有历史标签：{tag_summary}")
        parts.append("请在此基础上做增量分析，验证或修正已有标签，补充新发现。")

    return "\n".join(parts)


# ============================
# Per-Bot Analysis Prompt Builder
# ============================

def build_analysis_instructions(plan: AnalysisPlan) -> str:
    """Build the analysis instruction section based on plan dimensions.

    Only includes dimensions with depth != SKIP.
    Orders by depth (deep first) for token priority.
    """
    depth_order = {DepthLevel.DEEP: 0, DepthLevel.MEDIUM: 1, DepthLevel.LIGHT: 2}

    active_dims = [
        (name, dim) for name, dim in plan.dimensions.items()
        if dim.depth != DepthLevel.SKIP
    ]
    active_dims.sort(key=lambda x: depth_order.get(x[1].depth, 3))

    if not active_dims:
        return "请对这段关系进行自由分析，关注任何有趣的发现。"

    parts = ["请分析以下维度：\n"]
    for name, dim in active_dims:
        block = PROMPT_BLOCKS.get(name, {}).get(dim.depth.value)
        if block:
            parts.append(block)
            parts.append("")  # blank line between blocks

    parts.append("此外，请标注任何让你意外的观察。")
    return "\n".join(parts)


def build_bot_prompt(
    plan: AnalysisPlan,
    data_context: str,
    profile_info: str = "",
) -> str:
    """Build complete per-bot analysis prompt.

    Args:
        plan: The analysis plan with dimension config
        data_context: Pre-formatted conversation data (from V1 data prep functions)
        profile_info: Overview + temporal + replay context (from V1 format functions)
    """
    instructions = build_analysis_instructions(plan)

    return f"""{profile_info}

{data_context}

{instructions}"""


# ============================
# Synthesis Prompt Builder
# ============================

def build_synthesis_prompt(
    plan: AnalysisPlan,
    bot_analyses: dict[str, str],
    overview_text: str,
) -> str:
    """Build cross-bot synthesis prompt focused on task dimensions."""
    analyses_text = ""
    for bot_name, analysis in bot_analyses.items():
        summary = analysis[:1500]
        if len(analysis) > 1500:
            summary += "\n[... 截断 ...]"
        analyses_text += f"\n### {bot_name}\n{summary}\n"

    active_dims = [
        dim.description for dim in plan.dimensions.values()
        if dim.depth != DepthLevel.SKIP
    ]
    focus_text = "\n".join(f"- {d}" for d in active_dims)

    return f"""你已经分析了该用户与多个 AI 角色的关系。现在请做跨角色综合分析。

{overview_text}

## 各角色分析摘要
{analyses_text}

请针对本次任务「{plan.task_description}」做综合分析，重点关注：
{focus_text}

输出要求：
1. 用户画像（针对本次任务视角）
2. 跨角色的共性模式
3. 对本次任务最有价值的发现（按重要性排序）
4. 每个发现标注信号强度（强/中/弱）"""


# ============================
# Cross-User Deliverable Prompt Builder
# ============================

def build_deliverable_prompt(
    plan: AnalysisPlan,
    per_user_summaries: dict[str, str],
    comparison_groups: list[dict] | None = None,
) -> str:
    """Build the cross-user deliverable generation prompt."""
    user_text = ""
    for uid, summary in per_user_summaries.items():
        compact = summary[:1000]
        if len(summary) > 1000:
            compact += "\n[... 截断 ...]"
        user_text += f"\n### {uid}\n{compact}\n"

    # Group comparison if available
    group_text = ""
    if comparison_groups:
        for g in comparison_groups:
            group_text += f"\n**{g['name']}** ({g.get('description', '')}): "
            group_text += ", ".join(g.get("user_ids", [])[:10])
            if len(g.get("user_ids", [])) > 10:
                group_text += f" +{len(g['user_ids'])-10}人"
            group_text += "\n"

    # Deliverable format instructions
    deliverable = plan.deliverable
    sections_text = "\n".join(f"- {s}" for s in deliverable.sections)

    format_instructions = {
        "persona_cards": "为每种用户类型创建一张画像卡片，包括：类型名称、核心特征、代表用户、关键数据、行为模式、产品建议。",
        "strategy_doc": "输出一份策略文档，包括：现状分析、关键发现、策略建议（按优先级）、执行计划、预期效果。",
        "comparison_report": "对比分析各组用户的差异，包括：组间差异摘要、每个维度的对比、关键发现、建议。",
        "insight_list": "输出一份按重要性排序的洞察列表，每条包括：洞察内容、信号强度、支持证据、建议行动。",
        "custom": "按照以下章节结构输出分析报告。",
    }
    format_inst = format_instructions.get(deliverable.format, format_instructions["custom"])

    traceability_inst = ""
    if deliverable.traceability:
        traceability_inst = "\n⚠️ 每个结论必须可追溯到具体用户案例（引用 user_id）。不要泛泛而谈。"

    signal_inst = ""
    if deliverable.signal_strength:
        signal_inst = "\n⚠️ 明确区分强信号（>60%用户支持）、中等信号（30-60%）、弱信号（<30%但值得关注）。"

    return f"""你是 Emochi 平台的首席用户研究员。基于 {len(per_user_summaries)} 个用户的深度分析，
现在为业务任务「{plan.task_description}」生成最终交付物。

任务背景：{plan.task_context}

{f"## 对比组设计{group_text}" if group_text else ""}

## 各用户分析摘要
{user_text}

## 交付物要求

标题：{deliverable.title}
格式：{format_inst}

要求的章节：
{sections_text}
{traceability_inst}
{signal_inst}

请确保每个建议具体可执行——读完之后团队知道下一步具体做什么。"""


# ============================
# Tag Extraction Prompt
# ============================

def build_tag_extraction_prompt(
    user_id: str,
    synthesis: str,
    existing_tags: list[UserTag] | None = None,
) -> str:
    """Build prompt to extract user tags from analysis results."""
    existing_text = ""
    if existing_tags:
        existing_text = "\n已有标签：" + "; ".join(f"{t.tag}({t.category})" for t in existing_tags)
        existing_text += "\n请验证/修正已有标签，并补充新发现。"

    return f"""基于以下用户分析结果，提取该用户的行为标签。
{existing_text}

## 用户 {user_id} 的分析结果
{synthesis[:3000]}

请输出 JSON 格式的标签列表，每个标签包含：
- tag: 标签名（英文，snake_case）
- category: 分类（behavior_pattern / emotional_need / engagement_type / content_preference）
- value: 可选值（如 content_preference 的具体偏好）
- confidence: 置信度 0.0-1.0
- evidence: 支持证据（1-2句话）

只输出 JSON 数组，不要其他内容。示例格式：
[
  {{"tag": "deep_investor", "category": "engagement_type", "value": "", "confidence": 0.85, "evidence": "平均会话时长314分钟，7个深度关系角色"}},
  {{"tag": "military_preference", "category": "content_preference", "value": "military", "confidence": 0.7, "evidence": "5个军事类角色，均为深度关系"}}
]"""
