"""V2 Deliverable Generator: Cross-user synthesis → task-specific deliverables.

Takes per-user analysis results + task plan → generates formatted deliverable
+ extracts persistent user tags.
"""

import asyncio
import json
import re
from datetime import datetime

import anthropic

from config import (
    ANALYSIS_MODEL,
    ANTHROPIC_API_KEY,
    DELIVERABLE_MAX_TOKENS,
    MAX_CONCURRENT_API_CALLS,
    TAG_EXTRACTION_MODEL,
)
from models_v2 import (
    AnalysisPlan,
    DepthLevel,
    TaskInsight,
    TaskResult,
    UserTag,
)
from prompt_generator import build_deliverable_prompt, build_tag_extraction_prompt


def _get_async_client() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)


# ============================
# Tag Extraction
# ============================

async def extract_user_tags_async(
    client: anthropic.AsyncAnthropic,
    sem: asyncio.Semaphore,
    user_id: str,
    synthesis: str,
    existing_tags: list[UserTag] | None = None,
    task_id: str = "",
) -> list[UserTag]:
    """Extract tags for a single user from their analysis results."""
    prompt = build_tag_extraction_prompt(user_id, synthesis, existing_tags)

    async with sem:
        response = await client.messages.create(
            model=TAG_EXTRACTION_MODEL,
            max_tokens=2000,
            system="你是用户行为标签提取器。只输出 JSON 数组，不要其他文字。",
            messages=[{"role": "user", "content": prompt}],
        )

    raw = response.content[0].text
    tags = _parse_tags_json(raw, user_id, task_id)
    return tags


def _parse_tags_json(raw: str, user_id: str, task_id: str) -> list[UserTag]:
    """Parse LLM output into UserTag list."""
    # Try to extract JSON array
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return []

    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return []

    tags = []
    now = datetime.now().isoformat()
    for item in data:
        if not isinstance(item, dict):
            continue
        tags.append(UserTag(
            tag=item.get("tag", "unknown"),
            category=item.get("category", "behavior_pattern"),
            value=item.get("value", ""),
            confidence=min(1.0, max(0.0, float(item.get("confidence", 0.7)))),
            source_task_id=task_id,
            source_evidence=[item.get("evidence", "")],
            timestamp=now,
            depth="medium",
        ))
    return tags


# ============================
# Deliverable Generation
# ============================

async def generate_deliverable_async(
    plan: AnalysisPlan,
    per_user_summaries: dict[str, str],
) -> tuple[str, list[TaskInsight]]:
    """Generate the task-specific deliverable.

    Returns (deliverable_markdown, insights_list).
    """
    client = _get_async_client()

    # Build comparison groups info
    comparison_groups = None
    if plan.sampling.groups:
        comparison_groups = [
            {"name": g.name, "description": g.description, "user_ids": g.user_ids}
            for g in plan.sampling.groups
        ]

    prompt = build_deliverable_prompt(plan, per_user_summaries, comparison_groups)

    response = await client.messages.create(
        model=ANALYSIS_MODEL,
        max_tokens=DELIVERABLE_MAX_TOKENS,
        system=f"你是 Emochi AI角色扮演平台的首席用户研究员。为业务任务「{plan.task_description}」生成最终交付物。用中文输出。",
        messages=[{"role": "user", "content": prompt}],
    )
    deliverable_text = response.content[0].text

    # Extract insights from the deliverable
    insights = _extract_insights(deliverable_text, per_user_summaries)

    return deliverable_text, insights


def _extract_insights(deliverable_text: str, per_user_summaries: dict) -> list[TaskInsight]:
    """Extract structured insights from deliverable text.

    Simple heuristic: look for numbered findings, bullet points with strong language.
    """
    insights = []
    total_users = len(per_user_summaries)

    # Split by common insight patterns
    lines = deliverable_text.split("\n")
    current_insight = ""
    for line in lines:
        stripped = line.strip()
        # Detect insight-like patterns
        if re.match(r"^[\d]+\.", stripped) or re.match(r"^[-*•]", stripped):
            if current_insight and len(current_insight) > 30:
                insights.append(_make_insight(current_insight, total_users))
            current_insight = stripped
        elif current_insight and stripped:
            current_insight += " " + stripped
        elif not stripped and current_insight:
            if len(current_insight) > 30:
                insights.append(_make_insight(current_insight, total_users))
            current_insight = ""

    if current_insight and len(current_insight) > 30:
        insights.append(_make_insight(current_insight, total_users))

    # Deduplicate and limit
    seen = set()
    unique = []
    for i in insights:
        key = i.insight[:50]
        if key not in seen:
            seen.add(key)
            unique.append(i)
    return unique[:20]


def _make_insight(text: str, total_users: int) -> TaskInsight:
    """Create a TaskInsight from extracted text."""
    # Detect signal strength from language
    strong_words = ["所有", "全部", "100%", "绝大多数", ">80%", ">70%", "一致"]
    weak_words = ["个别", "少数", "仅", "唯一", "可能", "推测"]

    strength = "moderate"
    if any(w in text for w in strong_words):
        strength = "strong"
    elif any(w in text for w in weak_words):
        strength = "weak"

    return TaskInsight(
        insight=text[:500],
        signal_strength=strength,
        actionable="建议" in text or "应该" in text or "可以" in text,
    )


# ============================
# Full Pipeline
# ============================

async def run_deliverable_pipeline(
    plan: AnalysisPlan,
    per_user_results: dict[str, dict],  # user_id -> {"bot_analyses": ..., "synthesis": ...}
    existing_tags: dict[str, list[UserTag]] | None = None,
) -> TaskResult:
    """Run the complete deliverable pipeline:
    1. Extract per-user summaries
    2. Generate deliverable
    3. Extract user tags (in parallel)
    4. Assemble TaskResult
    """
    client = _get_async_client()
    sem = asyncio.Semaphore(MAX_CONCURRENT_API_CALLS)

    # 1. Build per-user summaries from synthesis results
    per_user_summaries = {}
    for uid, result in per_user_results.items():
        per_user_summaries[uid] = result.get("synthesis", "")[:2000]

    print(f"[deliverable] Generating deliverable for {len(per_user_summaries)} users...")

    # 2. Generate deliverable
    deliverable_text, insights = await generate_deliverable_async(plan, per_user_summaries)
    print(f"[deliverable] Deliverable: {len(deliverable_text)} chars, {len(insights)} insights extracted")

    # 3. Extract user tags in parallel
    print(f"[deliverable] Extracting tags for {len(per_user_summaries)} users...")
    user_tags_generated = {}

    async def _extract_tags(uid, synthesis):
        existing = existing_tags.get(uid, []) if existing_tags else []
        tags = await extract_user_tags_async(
            client, sem, uid, synthesis, existing, plan.task_id
        )
        return uid, tags

    tag_tasks = [
        _extract_tags(uid, summary)
        for uid, summary in per_user_summaries.items()
    ]
    tag_results = await asyncio.gather(*tag_tasks, return_exceptions=True)

    for r in tag_results:
        if isinstance(r, Exception):
            print(f"  Tag extraction error: {r}")
        else:
            uid, tags = r
            user_tags_generated[uid] = tags
            print(f"  ✓ {uid}: {len(tags)} tags")

    # 4. Assemble result
    result = TaskResult(
        task_id=plan.task_id,
        plan=plan,
        insights=insights,
        deliverable_path="",  # set by caller after saving
        user_tags_generated=user_tags_generated,
        per_user_summaries=per_user_summaries,
        execution_stats={
            "users_analyzed": len(per_user_summaries),
            "tags_extracted": sum(len(t) for t in user_tags_generated.values()),
            "insights_count": len(insights),
        },
        created_at=datetime.now().isoformat(),
    )

    return result, deliverable_text


def run_deliverable(
    plan: AnalysisPlan,
    per_user_results: dict[str, dict],
    existing_tags: dict[str, list[UserTag]] | None = None,
) -> tuple:
    """Sync wrapper."""
    return asyncio.run(run_deliverable_pipeline(plan, per_user_results, existing_tags))
