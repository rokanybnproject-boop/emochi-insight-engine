"""Emochi V2: Task-Driven Analysis Engine.

Usage:
    # Start a new analysis task
    python run_task.py --task "分析高付费女性用户的角色偏好" --data ./data/female_users/

    # Start with context
    python run_task.py --task "评估军事类角色品类" --context "运营团队想增加军事题材供给" --data ./data/

    # Resume with pre-approved plan
    python run_task.py --plan assets/tasks/my-task-20260319/plan.json

    # List previous tasks
    python run_task.py --list-tasks

    # Search asset library
    python run_task.py --search "replay military"
"""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from functools import partial

from config import ANTHROPIC_API_KEY, ASSETS_DIR, DATA_DIR, OUTPUT_DIR
from asset_library import AssetLibrary
from models_v2 import AnalysisPlan, DepthLevel, UserTag
from task_parser import (
    convert_alt_to_standard,
    estimate_cost,
    format_plan_for_review,
    generate_plan,
    scan_available_data,
    load_user_summaries,
)
from prompt_generator import (
    build_analysis_instructions,
    build_bot_prompt,
    build_synthesis_prompt,
    build_system_prompt,
)


def main():
    parser = argparse.ArgumentParser(description="Emochi V2: Task-Driven Analysis Engine")
    parser.add_argument("--task", type=str, help="Business task description (natural language)")
    parser.add_argument("--context", type=str, default="", help="Additional task context")
    parser.add_argument("--data", type=str, default=DATA_DIR, help="Data directory with CSVs")
    parser.add_argument("--plan", type=str, help="Path to pre-approved plan JSON")
    parser.add_argument("--list-tasks", action="store_true", help="List previous tasks")
    parser.add_argument("--search", type=str, help="Search asset library by keywords")
    parser.add_argument("--auto-approve", action="store_true", help="Skip interactive plan review")
    args = parser.parse_args()

    lib = AssetLibrary(ASSETS_DIR)

    # --- List tasks ---
    if args.list_tasks:
        tasks = lib.list_tasks()
        if not tasks:
            print("No previous tasks found.")
            return
        print(f"\n{'Task ID':<40} {'Status':<12} {'Users':<8} {'Insights':<10} {'Created'}")
        print("-" * 90)
        for t in tasks:
            print(f"{t['task_id']:<40} {t.get('status','?'):<12} "
                  f"{t.get('users_analyzed','?'):<8} {t.get('insights_count','?'):<10} "
                  f"{t.get('created_at','?')[:16]}")
        return

    # --- Search ---
    if args.search:
        keywords = args.search.split()
        results = lib.search(keywords=keywords)
        print(f"\nSearch results for: {args.search}")
        if results["tasks"]:
            print(f"\nTasks ({len(results['tasks'])}):")
            for t in results["tasks"]:
                print(f"  {t['task_id']}: {t.get('description', '')[:60]}")
        if results["users"]:
            print(f"\nUsers ({len(results['users'])}):")
            for u in results["users"]:
                print(f"  {u['user_id']}: tags={u.get('tags', [])}")
        if not results["tasks"] and not results["users"]:
            print("  No results found.")
        return

    # --- Load or generate plan ---
    plan = None

    if args.plan:
        # Load existing plan
        with open(args.plan, "r", encoding="utf-8") as f:
            plan_data = json.load(f)
        plan = _reconstruct_plan(plan_data)
        print(f"Loaded plan: {plan.task_id}")

    elif args.task:
        # Generate new plan
        print(f"\n[v2] Task: {args.task}")
        print(f"[v2] Scanning data directory: {args.data}")

        available = scan_available_data(args.data)
        print(f"[v2] Found {len(available)} users")

        # Load existing preprocessing and tags
        existing_tags = lib.get_all_user_tags()
        print(f"[v2] Existing tags for {len(existing_tags)} users")

        print(f"[v2] Generating analysis plan...")
        plan = generate_plan(
            task_description=args.task,
            task_context=args.context,
            available_users=available,
            existing_tags=existing_tags,
        )
        estimate_cost(plan)

        # Interactive review
        print(format_plan_for_review(plan))

        if not args.auto_approve:
            while True:
                user_input = input("\n输入修改指令，或 'approve' 确认执行，或 'quit' 退出: ").strip()
                if user_input.lower() in ("approve", "ok", "确认", "y", "yes"):
                    break
                elif user_input.lower() in ("quit", "q", "退出"):
                    print("已取消。")
                    return
                else:
                    print("[v2] 正在修改计划...")
                    from task_parser import apply_plan_modifications
                    plan = apply_plan_modifications(plan, user_input)
                    estimate_cost(plan)
                    print(format_plan_for_review(plan))

        plan.status = "approved"
        lib.save_task_plan(plan)
        print(f"\n[v2] Plan approved and saved: {plan.task_id}")

    else:
        parser.print_help()
        return

    # --- Execute plan ---
    print("\n" + "=" * 60)
    print("EXECUTING ANALYSIS PLAN")
    print("=" * 60)

    start_time = time.time()
    per_user_results = {}

    # Resolve CSV paths for each user in the sampling groups
    all_user_ids = []
    for g in plan.sampling.groups:
        all_user_ids.extend(g.user_ids)
    all_user_ids = list(dict.fromkeys(all_user_ids))  # deduplicate, preserve order

    # Find CSV files
    available = scan_available_data(args.data if args.data != DATA_DIR else DATA_DIR)
    csv_map = {u["user_id"]: u for u in available}

    # Build dynamic prompt builders from plan
    system_prompt = build_system_prompt(plan)
    instructions = build_analysis_instructions(plan)

    def custom_prompt_builder(profile, msgs, overview, segments, timeline, tier):
        """Dynamic prompt builder that uses plan dimensions."""
        from llm_analysis import (
            format_messages_for_llm,
            format_overview_compact,
            format_temporal_context,
            format_replay_context,
            _trim_ai_messages,
            TIER_B_HEAD_PAIRS,
            TIER_B_TAIL_PAIRS,
        )

        overview_text = format_overview_compact(overview)
        temporal_text = format_temporal_context(timeline)
        replay_text = format_replay_context(profile)

        # Data preparation depends on tier (reuse V1 logic)
        if profile.replay and profile.replay.is_replay and profile.replay.run_count >= 2:
            # Use replay prompt builder from V1 but with custom instructions
            from llm_analysis import _build_replay_prompt
            base = _build_replay_prompt(profile, msgs, overview, segments, timeline)
            if base:
                return base  # replay prompts are already comprehensive

        if tier == "A":
            conversation_text = format_messages_for_llm(msgs)
            seg_note = ""
            if segments:
                seg_note = "\n\n启发式信号标记：\n" + "\n".join(
                    f"- [{s.signal_type}] msg {s.start_idx}-{s.end_idx}: {s.description}"
                    for s in segments
                )
            data_context = f"---对话记录---\n{conversation_text}\n---对话记录结束---"
            profile_info = f"用户 {overview.user_id} 与角色「{profile.bot_name}」的完整对话（{profile.msg_count}条）\n{overview_text}{seg_note}\n{temporal_text}\n{replay_text}"
        elif tier == "B":
            head_count = min(TIER_B_HEAD_PAIRS * 2, len(msgs) // 3)
            tail_count = min(TIER_B_TAIL_PAIRS * 2, len(msgs) // 3)
            head_text = format_messages_for_llm(msgs[:head_count])
            tail_text = format_messages_for_llm(msgs[-tail_count:])
            data_context = f"---开头 {head_count} 条---\n{head_text}\n---结尾 {tail_count} 条---\n{tail_text}"
            profile_info = f"用户 {overview.user_id} 与角色「{profile.bot_name}」（{profile.msg_count}条，采样）\n{overview_text}\n{temporal_text}\n{replay_text}"
        else:
            # Tier C — use head+tail (chunk scanning handled by V1 internally)
            head_text = format_messages_for_llm(_trim_ai_messages(msgs[:60], 1000))
            tail_text = format_messages_for_llm(_trim_ai_messages(msgs[-60:], 1000))
            data_context = f"---开头---\n{head_text}\n[... 中间省略 ...]\n---结尾---\n{tail_text}"
            profile_info = f"用户 {overview.user_id} 与角色「{profile.bot_name}」（{profile.msg_count}条，大对话采样）\n{overview_text}\n{temporal_text}\n{replay_text}"

        return build_bot_prompt(plan, data_context, profile_info)

    # Process each user
    from preprocess import run_preprocess
    from llm_analysis import run_task_analysis

    for idx, user_id in enumerate(all_user_ids):
        print(f"\n[v2] ({idx+1}/{len(all_user_ids)}) Processing {user_id}...")

        user_info = csv_map.get(user_id)
        if not user_info:
            print(f"  ⚠️ CSV not found for {user_id}, skipping")
            continue

        csv_path = user_info["path"]

        # Auto-convert alt format
        if user_info.get("format") == "alt":
            converted_path = csv_path.replace(".csv", "_std.csv")
            if not os.path.exists(converted_path):
                print(f"  Converting alt format...")
                convert_alt_to_standard(csv_path, converted_path)
            csv_path = converted_path

        # Preprocess (reuse existing if available)
        user_output_dir = os.path.join(OUTPUT_DIR, user_id)
        overview_path = os.path.join(user_output_dir, "overview.json")

        if os.path.exists(overview_path):
            print(f"  Reusing existing preprocessing")
        else:
            print(f"  Running preprocessing...")
            run_preprocess(csv_path)

        # Reconstruct overview for LLM analysis
        from run_pipeline import _reconstruct_overview
        overview = _reconstruct_overview(user_output_dir)
        if not overview:
            print(f"  ⚠️ Could not load overview for {user_id}, skipping")
            continue

        # Get existing tags for incremental analysis
        existing_tag_store = lib.get_user_tags(user_id)
        user_tags = existing_tag_store.tags if existing_tag_store else []

        # Build user-specific system prompt with tags
        user_system = build_system_prompt(plan, user_tags)

        # Build synthesis prompt
        synthesis_prompt_template = None  # will use default V1 synthesis

        # Run analysis
        print(f"  Running LLM analysis...")
        result = run_task_analysis(
            csv_path=csv_path,
            overview=overview,
            output_dir=user_output_dir,
            custom_system_prompt=user_system,
            custom_prompt_builder=custom_prompt_builder,
        )
        per_user_results[user_id] = result
        print(f"  ✓ {user_id}: {len(result.get('bot_analyses', {}))} bots analyzed")

    # --- Generate deliverable ---
    print(f"\n{'='*60}")
    print("GENERATING DELIVERABLE")
    print("=" * 60)

    from deliverable_generator import run_deliverable

    existing_tags_for_delivery = {}
    for uid in all_user_ids:
        store = lib.get_user_tags(uid)
        if store:
            existing_tags_for_delivery[uid] = store.tags

    task_result, deliverable_text = run_deliverable(
        plan, per_user_results, existing_tags_for_delivery
    )

    # Save deliverable
    deliverable_path = lib.save_deliverable(plan.task_id, deliverable_text)
    task_result.deliverable_path = deliverable_path
    print(f"\n[v2] Deliverable saved: {deliverable_path}")

    # Save task result
    plan.status = "completed"
    lib.save_task_plan(plan)
    lib.save_task_result(task_result)
    print(f"[v2] Task result saved")

    # Save user tags to library
    for uid, tags in task_result.user_tags_generated.items():
        if tags:
            lib.save_user_tags(uid, tags)
    print(f"[v2] User tags persisted for {len(task_result.user_tags_generated)} users")

    # Summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"TASK COMPLETE: {plan.task_id}")
    print(f"{'='*60}")
    print(f"Users analyzed: {len(per_user_results)}")
    print(f"Insights extracted: {len(task_result.insights)}")
    print(f"Tags generated: {task_result.execution_stats.get('tags_extracted', 0)}")
    print(f"Deliverable: {deliverable_path}")
    print(f"Time: {elapsed:.0f}s")
    print(f"{'='*60}")


def _reconstruct_plan(data: dict) -> AnalysisPlan:
    """Reconstruct AnalysisPlan from JSON dict."""
    from models_v2 import (
        ComparisonGroup, DeliverableSpec, SamplingStrategy,
        AnalysisDimension, DepthLevel, get_default_dimensions,
    )

    s = data.get("sampling", {})
    groups = [
        ComparisonGroup(
            name=g["name"], description=g.get("description", ""),
            criteria=g.get("criteria", ""), count=g.get("count", 10),
            user_ids=g.get("user_ids", []),
        )
        for g in s.get("groups", [])
    ]

    dimensions = get_default_dimensions()
    for name, dim_data in data.get("dimensions", {}).items():
        if name in dimensions:
            depth_str = dim_data if isinstance(dim_data, str) else dim_data.get("depth", "medium")
            try:
                dimensions[name].depth = DepthLevel(depth_str)
            except ValueError:
                pass

    d = data.get("deliverable", {})
    deliverable = DeliverableSpec(
        format=d.get("format", "insight_list"),
        title=d.get("title", ""),
        sections=d.get("sections", []),
    )

    return AnalysisPlan(
        task_id=data.get("task_id", "unknown"),
        task_description=data.get("task_description", ""),
        task_context=data.get("task_context", ""),
        sampling=SamplingStrategy(
            total_users=s.get("total_users", 30),
            groups=groups,
            rationale=s.get("rationale", ""),
        ),
        dimensions=dimensions,
        deliverable=deliverable,
        estimated_api_calls=data.get("estimated_api_calls", 0),
        estimated_cost_usd=data.get("estimated_cost_usd", 0),
        created_at=data.get("created_at", ""),
        status=data.get("status", "draft"),
    )


if __name__ == "__main__":
    main()
