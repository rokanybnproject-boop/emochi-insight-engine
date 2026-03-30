"""V2 Task Parser: Natural language business task → AnalysisPlan.

Scans available data, generates sampling strategy + analysis dimensions
+ deliverable spec using LLM, and supports interactive plan modification.
"""

import csv
import json
import os
import re
from collections import defaultdict
from datetime import datetime

import anthropic

from config import (
    ANALYSIS_MODEL,
    ANTHROPIC_API_KEY,
    ASSETS_DIR,
    DATA_DIR,
    MAX_USERS_PER_TASK,
    PLAN_GENERATION_MODEL,
)
from models_v2 import (
    AnalysisDimension,
    AnalysisPlan,
    ComparisonGroup,
    DeliverableSpec,
    DepthLevel,
    DIMENSION_CATALOG,
    SamplingStrategy,
    UserTag,
    UserTagStore,
    get_default_dimensions,
)


# ============================
# Data Scanning
# ============================

def scan_available_data(data_dir: str = DATA_DIR) -> list[dict]:
    """Scan data directory for CSV files, return metadata per user.

    Supports:
    - Standard format: bot_id, bot_name, total_records_in_bot, msg_index, role, timestamp, content
    - Alt format: bot_name, prompt_id, role, content, timestamp, message_id (auto-detected)

    Returns list of {path, user_id, group, file_size, format, row_count, bot_count}
    """
    if not os.path.exists(data_dir):
        print(f"[task_parser] Data directory not found: {data_dir}")
        return []

    users = []
    for root, dirs, files in os.walk(data_dir):
        for fname in files:
            if not fname.endswith(".csv"):
                continue
            path = os.path.join(root, fname)
            user_id = os.path.splitext(fname)[0]
            group = os.path.relpath(root, data_dir)
            if group == ".":
                group = "default"

            # Quick scan: detect format and count rows/bots
            info = _quick_scan_csv(path)
            info["path"] = path
            info["user_id"] = user_id
            info["group"] = group
            info["file_size"] = os.path.getsize(path)
            users.append(info)

    # Load user metadata if available
    metadata = _load_user_metadata(data_dir)
    if metadata:
        for u in users:
            uid = u["user_id"]
            if uid in metadata:
                u["metadata"] = metadata[uid]
            else:
                # Try matching without prefix (e.g., "g2u1" in "group2_male/g2u1")
                u["metadata"] = {}

    users.sort(key=lambda u: -u.get("row_count", 0))
    return users


def _load_user_metadata(data_dir: str) -> dict:
    """Load user_metadata.json from data directory (or parent).

    Returns {user_id: {key: value, ...}} or empty dict.
    """
    # Search in data_dir, then parent
    for search_dir in [data_dir, os.path.dirname(data_dir)]:
        path = os.path.join(search_dir, "user_metadata.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Remove _schema key
                return {k: v for k, v in data.items() if not k.startswith("_")}
            except Exception:
                pass
    return {}


def _quick_scan_csv(path: str) -> dict:
    """Quick scan a CSV to detect format, count rows and bots."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []

            is_standard = "bot_id" in cols
            is_alt = "prompt_id" in cols
            fmt = "standard" if is_standard else "alt" if is_alt else "unknown"

            bots = set()
            row_count = 0
            bot_name_col = "bot_name"
            for row in reader:
                row_count += 1
                if bot_name_col in row:
                    bots.add(row[bot_name_col])

            return {
                "format": fmt,
                "row_count": row_count,
                "bot_count": len(bots),
                "columns": cols,
            }
    except Exception as e:
        return {"format": "error", "row_count": 0, "bot_count": 0, "error": str(e)}


def convert_alt_to_standard(src_path: str, dst_path: str) -> str:
    """Convert alt-format CSV to standard format."""
    with open(src_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    bot_groups = defaultdict(list)
    for r in rows:
        bot_groups[r["bot_name"]].append(r)

    output = []
    for bot_name, msgs in bot_groups.items():
        msgs.sort(key=lambda x: x["timestamp"])
        total = len(msgs)
        bot_id = msgs[0].get("prompt_id", bot_name)
        for idx, m in enumerate(msgs, 1):
            output.append({
                "bot_id": bot_id,
                "bot_name": bot_name,
                "total_records_in_bot": total,
                "msg_index": idx,
                "role": m["role"],
                "timestamp": m["timestamp"],
                "content": m["content"],
            })

    with open(dst_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "bot_id", "bot_name", "total_records_in_bot", "msg_index", "role", "timestamp", "content"
        ])
        writer.writeheader()
        writer.writerows(output)

    return dst_path


def load_user_summaries(output_dir: str) -> dict[str, dict]:
    """Load existing overview.json for users that have been preprocessed.

    Returns {user_id: overview_data} for users with existing preprocessing.
    """
    summaries = {}
    if not os.path.exists(output_dir):
        return summaries

    for dname in os.listdir(output_dir):
        overview_path = os.path.join(output_dir, dname, "overview.json")
        if os.path.exists(overview_path):
            with open(overview_path, "r", encoding="utf-8") as f:
                summaries[dname] = json.load(f)
    return summaries


# ============================
# Plan Generation (LLM-powered)
# ============================

PLAN_GENERATION_PROMPT = """你是 Emochi（AI叙事角色扮演平台）的分析规划专家。

用户给你一个业务任务，你需要生成一份分析计划。

## Emochi 平台背景
- AI 叙事 roleplay 平台，用户与 AI 角色进行沉浸式故事互动
- 日均使用时长 3+ 小时
- 用户投入真实情感，存在情感依赖现象
- 已知用户行为模式：重玩/重置、多角色并行、情感需求分层

## 可分析的维度
{dimensions_text}

## 可用数据
{data_summary}

## 已有用户标签
{tags_summary}

## 业务任务
{task_description}

## 任务背景
{task_context}

## 要求
请输出 JSON 格式的分析计划，包含：

```json
{{
  "sampling": {{
    "total_users": <int, max 60>,
    "groups": [
      {{
        "name": "<组名>",
        "description": "<为什么需要这组>",
        "criteria": "<选择标准>",
        "count": <int>,
        "user_ids": ["<user_id>", ...]
      }}
    ],
    "rationale": "<为什么这样抽样>"
  }},
  "dimensions": {{
    "<dimension_name>": "<depth: deep/medium/light/skip>",
    ...
  }},
  "deliverable": {{
    "format": "<persona_cards/strategy_doc/comparison_report/insight_list/custom>",
    "title": "<交付物标题>",
    "sections": ["<章节1>", "<章节2>", ...]
  }}
}}
```

注意：
- 抽样必须包含对比组设计（不只是目标人群，还要有参照组）
- 如果可用用户不足60人，全部使用
- 维度深度要直接服务于最终 deliverable，不需要的维度设为 skip
- 优先从已有overview数据中选择用户（这些已经有预处理数据，节省时间）
- 只输出 JSON，不要其他内容"""


def generate_plan(
    task_description: str,
    task_context: str = "",
    available_users: list[dict] = None,
    existing_tags: dict[str, UserTagStore] = None,
) -> AnalysisPlan:
    """Use LLM to generate an analysis plan from the business task."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # Format dimensions catalog
    dims_text = "\n".join(
        f"- {name}: {dim.description} (默认深度: {dim.depth.value})"
        for name, dim in DIMENSION_CATALOG.items()
    )

    # Format available data
    if available_users:
        data_lines = []
        for u in available_users[:100]:  # cap at 100 for prompt size
            meta = u.get("metadata", {})
            meta_str = ""
            if meta:
                meta_parts = [f"{k}={v}" for k, v in meta.items() if k != "group"]
                meta_str = ", " + ", ".join(meta_parts) if meta_parts else ""
            data_lines.append(
                f"  {u['user_id']} (folder={u['group']}, {u['row_count']}行, {u['bot_count']}个角色{meta_str})"
            )
        data_summary = f"共 {len(available_users)} 个用户可用：\n" + "\n".join(data_lines)

        # Summarize metadata dimensions
        all_meta_keys = set()
        meta_values = defaultdict(lambda: defaultdict(int))
        for u in available_users:
            for k, v in u.get("metadata", {}).items():
                all_meta_keys.add(k)
                meta_values[k][v] += 1
        if meta_values:
            data_summary += "\n\n用户属性分布："
            for key in sorted(all_meta_keys):
                vals = meta_values[key]
                dist = ", ".join(f"{v}:{c}人" for v, c in sorted(vals.items(), key=lambda x: -x[1]))
                data_summary += f"\n  {key}: {dist}"
    else:
        data_summary = "暂无可用数据"

    # Format existing tags
    if existing_tags:
        tag_lines = []
        for uid, store in list(existing_tags.items())[:30]:
            tags_str = ", ".join(t.tag for t in store.tags[:5])
            tag_lines.append(f"  {uid}: {tags_str}")
        tags_summary = f"已分析 {len(existing_tags)} 个用户：\n" + "\n".join(tag_lines)
    else:
        tags_summary = "暂无历史标签"

    prompt = PLAN_GENERATION_PROMPT.format(
        dimensions_text=dims_text,
        data_summary=data_summary,
        tags_summary=tags_summary,
        task_description=task_description,
        task_context=task_context,
    )

    response = client.messages.create(
        model=PLAN_GENERATION_MODEL,
        max_tokens=4096,
        system="你是分析规划专家。只输出 JSON，不要其他文字。",
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text
    plan_data = _parse_plan_json(raw)

    # Build AnalysisPlan
    task_id = _generate_task_id(task_description)

    # Parse sampling
    sampling_data = plan_data.get("sampling", {})
    groups = []
    for g in sampling_data.get("groups", []):
        groups.append(ComparisonGroup(
            name=g.get("name", ""),
            description=g.get("description", ""),
            criteria=g.get("criteria", ""),
            count=g.get("count", 10),
            user_ids=g.get("user_ids", []),
        ))

    sampling = SamplingStrategy(
        total_users=min(sampling_data.get("total_users", 30), MAX_USERS_PER_TASK),
        groups=groups,
        rationale=sampling_data.get("rationale", ""),
    )

    # Parse dimensions
    dims_data = plan_data.get("dimensions", {})
    dimensions = get_default_dimensions()
    for name, depth_str in dims_data.items():
        if name in dimensions:
            try:
                dimensions[name].depth = DepthLevel(depth_str)
            except ValueError:
                pass  # keep default

    # Parse deliverable
    del_data = plan_data.get("deliverable", {})
    deliverable = DeliverableSpec(
        format=del_data.get("format", "insight_list"),
        title=del_data.get("title", task_description),
        sections=del_data.get("sections", ["概述", "关键发现", "建议"]),
    )

    return AnalysisPlan(
        task_id=task_id,
        task_description=task_description,
        task_context=task_context,
        sampling=sampling,
        dimensions=dimensions,
        deliverable=deliverable,
        created_at=datetime.now().isoformat(),
        status="draft",
    )


def _parse_plan_json(raw: str) -> dict:
    """Extract JSON from LLM response (may have markdown code blocks)."""
    # Try to find JSON in code blocks
    match = re.search(r"```(?:json)?\s*\n(.*?)\n```", raw, re.DOTALL)
    if match:
        raw = match.group(1)
    # Try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try to find JSON object in text
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    print(f"[task_parser] WARNING: Could not parse plan JSON. Using defaults.")
    return {}


def _generate_task_id(description: str) -> str:
    """Generate a slug task ID from description."""
    # Take first few meaningful words
    words = re.findall(r"[\w\u4e00-\u9fff]+", description)[:5]
    slug = "-".join(words).lower()[:50]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M")
    return f"{slug}-{timestamp}"


# ============================
# Plan Formatting & Review
# ============================

def format_plan_for_review(plan: AnalysisPlan) -> str:
    """Format plan as human-readable text for interactive review."""
    lines = []
    lines.append("=" * 60)
    lines.append(f"分析计划: {plan.task_id}")
    lines.append("=" * 60)
    lines.append(f"\n任务: {plan.task_description}")
    if plan.task_context:
        lines.append(f"背景: {plan.task_context}")

    # Sampling
    lines.append(f"\n--- 抽样策略 ({plan.sampling.total_users} 人) ---")
    lines.append(f"理由: {plan.sampling.rationale}")
    for g in plan.sampling.groups:
        user_str = ", ".join(g.user_ids[:5])
        if len(g.user_ids) > 5:
            user_str += f" +{len(g.user_ids)-5}人"
        lines.append(f"  {g.name} ({g.count}人): {g.description}")
        if g.user_ids:
            lines.append(f"    用户: {user_str}")

    # Dimensions
    lines.append("\n--- 分析维度 ---")
    for name, dim in plan.dimensions.items():
        icon = {"deep": "🔍", "medium": "📊", "light": "📎", "skip": "⏭️"}
        lines.append(f"  {icon.get(dim.depth.value, '?')} {name}: {dim.depth.value} — {dim.description}")

    # Deliverable
    lines.append(f"\n--- 交付物 ---")
    lines.append(f"  格式: {plan.deliverable.format}")
    lines.append(f"  标题: {plan.deliverable.title}")
    lines.append(f"  章节: {', '.join(plan.deliverable.sections)}")

    # Estimates
    if plan.estimated_api_calls:
        lines.append(f"\n预估: ~{plan.estimated_api_calls} API 调用, ~${plan.estimated_cost_usd:.1f}")

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


def apply_plan_modifications(plan: AnalysisPlan, modifications: str) -> AnalysisPlan:
    """Apply natural language modifications to plan using LLM.

    The user types things like:
    - "把 replay_behavior 调到 deep"
    - "去掉 ai_quality 维度"
    - "A组改成只看活跃天数>30天的用户"
    - "deliverable 加一个章节：竞品对比"
    """
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    from asset_library import AssetLibrary
    current_plan_json = json.dumps(AssetLibrary()._plan_to_dict(plan), ensure_ascii=False, indent=2)

    prompt = f"""当前分析计划：
{current_plan_json}

用户要求修改：
{modifications}

请输出修改后的完整计划 JSON（格式同输入）。只输出 JSON。"""

    response = client.messages.create(
        model=PLAN_GENERATION_MODEL,
        max_tokens=4096,
        system="你是分析计划编辑器。根据用户要求修改计划，输出完整的修改后 JSON。只输出 JSON。",
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text
    modified_data = _parse_plan_json(raw)

    if not modified_data:
        print("[task_parser] Could not parse modifications. Plan unchanged.")
        return plan

    # Reconstruct plan from modified data
    # Sampling
    s = modified_data.get("sampling", {})
    groups = [
        ComparisonGroup(
            name=g.get("name", ""), description=g.get("description", ""),
            criteria=g.get("criteria", ""), count=g.get("count", 10),
            user_ids=g.get("user_ids", []),
        )
        for g in s.get("groups", [])
    ]
    plan.sampling = SamplingStrategy(
        total_users=min(s.get("total_users", plan.sampling.total_users), MAX_USERS_PER_TASK),
        groups=groups,
        rationale=s.get("rationale", plan.sampling.rationale),
    )

    # Dimensions
    for name, depth_str in modified_data.get("dimensions", {}).items():
        if name in plan.dimensions:
            try:
                plan.dimensions[name].depth = DepthLevel(depth_str)
            except ValueError:
                pass

    # Deliverable
    d = modified_data.get("deliverable", {})
    if d:
        plan.deliverable.format = d.get("format", plan.deliverable.format)
        plan.deliverable.title = d.get("title", plan.deliverable.title)
        plan.deliverable.sections = d.get("sections", plan.deliverable.sections)

    return plan


def estimate_cost(plan: AnalysisPlan) -> tuple[int, float]:
    """Estimate API calls and cost for the plan.

    Returns (api_calls, cost_usd).
    """
    total_users = plan.sampling.total_users

    # Rough estimate: per user, count active dimensions
    active_dims = sum(1 for d in plan.dimensions.values() if d.depth != DepthLevel.SKIP)
    deep_dims = sum(1 for d in plan.dimensions.values() if d.depth == DepthLevel.DEEP)

    # Per user: ~5-15 bot analyses + 1 synthesis
    avg_bots_per_user = 10
    calls_per_user = avg_bots_per_user + 1  # bots + synthesis

    # Cross-user: 1 deliverable + 1 tag extraction per user
    cross_user_calls = 1 + total_users

    total_calls = total_users * calls_per_user + cross_user_calls

    # Cost: rough at $3 per 1M input tokens, ~50K tokens avg per call
    cost = total_calls * 50_000 / 1_000_000 * 3

    plan.estimated_api_calls = total_calls
    plan.estimated_cost_usd = round(cost, 1)
    return total_calls, cost
