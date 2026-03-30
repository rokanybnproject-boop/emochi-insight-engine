"""Emochi UX Deep Analysis Pipeline - CLI Entry Point.

Usage:
    python run_pipeline.py user_1.csv                    # Run both steps
    python run_pipeline.py user_1.csv --preprocess-only  # Step 1 only
    python run_pipeline.py user_1.csv --analyze-only     # Step 2 only
    python run_pipeline.py user_1.csv --bots "Military guys?,Andy"  # Specific bots
"""

import argparse
import json
import os
import sys

from config import OUTPUT_DIR


def _reconstruct_overview(output_dir: str):
    """Reconstruct UserOverview from saved JSON files in output_dir.

    Returns UserOverview or None if files not found.
    """
    overview_path = os.path.join(output_dir, "overview.json")
    if not os.path.exists(overview_path):
        return None

    from models import BotProfile, Segment, UsagePatterns, UserOverview, ReplayAnalysis, ReplayRun

    with open(overview_path, "r") as f:
        data = json.load(f)

    # Load segments
    segments = []
    seg_dir = os.path.join(output_dir, "segments")
    if os.path.exists(seg_dir):
        for fname in os.listdir(seg_dir):
            if fname.endswith(".json"):
                with open(os.path.join(seg_dir, fname), "r") as f:
                    seg_data = json.load(f)
                for sd in seg_data:
                    segments.append(Segment(
                        bot_id=sd["bot_id"], bot_name=sd["bot_name"],
                        start_idx=sd["start_idx"], end_idx=sd["end_idx"],
                        signal_type=sd["signal_type"], strength=sd["strength"],
                        description=sd["description"], messages=sd["messages"],
                    ))

    # Reconstruct bot profiles
    bot_profiles = []
    for bp in data["bot_profiles"]:
        replay = None
        rp_data = bp.get("replay")
        if rp_data and rp_data.get("is_replay"):
            runs = [
                ReplayRun(
                    run_idx=rd["run_idx"], start_msg_pos=0, end_msg_pos=0,
                    msg_count=rd["msg_count"], user_msg_count=rd["user_msg_count"],
                    start_ts=rd["start_ts"], end_ts=rd["end_ts"],
                    duration_mins=rd["duration_mins"],
                    first_user_msg=rd.get("first_user_msg", ""),
                )
                for rd in rp_data.get("runs", [])
            ]
            replay = ReplayAnalysis(
                is_replay=True, run_count=rp_data["run_count"], runs=runs,
                avg_run_length=rp_data.get("avg_run_length", 0),
                shortest_run=rp_data.get("shortest_run", 0),
                longest_run=rp_data.get("longest_run", 0),
                runs_getting_longer=rp_data.get("runs_getting_longer", False),
                runs_getting_shorter=rp_data.get("runs_getting_shorter", False),
                immediate_reset_count=rp_data.get("immediate_reset_count", 0),
                switch_count=rp_data.get("switch_count", 0),
                pause_count=rp_data.get("pause_count", 0),
                churn_count=rp_data.get("churn_count", 0),
            )

        bot_profiles.append(BotProfile(
            bot_id=bp["bot_id"], bot_name=bp["bot_name"],
            msg_count=bp["msg_count"], total_records=bp["total_records"],
            user_msg_count=bp["user_msg_count"],
            asst_msg_count=bp["msg_count"] - bp["user_msg_count"],
            first_ts=bp["first_ts"], last_ts=bp["last_ts"],
            total_user_chars=0, total_asst_chars=0,
            depth_tier=bp["depth_tier"], is_truncated=bp["is_truncated"],
            estimated_tokens=bp["estimated_tokens"],
            heuristic_flags=bp.get("heuristic_flags", []),
            replay=replay,
        ))

    usage = UsagePatterns(
        daily_stats=[], silence_gaps=[],
        total_sessions=data["usage_patterns"]["total_sessions"],
        avg_session_length_mins=data["usage_patterns"]["avg_session_length_mins"],
        avg_msgs_per_session=data["usage_patterns"]["avg_msgs_per_session"],
    )

    return UserOverview(
        user_id=data["user_id"],
        total_msgs=data["basic_stats"]["total_msgs"],
        user_msgs=data["basic_stats"]["user_msgs"],
        asst_msgs=data["basic_stats"]["asst_msgs"],
        active_days=data["basic_stats"]["active_days"],
        first_active=data["basic_stats"]["first_active"],
        last_active=data["basic_stats"]["last_active"],
        total_bots=data["basic_stats"]["total_bots"],
        trial_count=data["depth_distribution"]["trial"],
        short_count=data["depth_distribution"]["short"],
        medium_count=data["depth_distribution"]["medium"],
        deep_count=data["depth_distribution"]["deep"],
        bot_profiles=bot_profiles,
        usage_patterns=usage,
        segments=segments,
    )


def main():
    parser = argparse.ArgumentParser(description="Emochi UX Deep Analysis Pipeline")
    parser.add_argument("csv_path", help="Path to user CSV file (e.g., user_1.csv)")
    parser.add_argument("--preprocess-only", action="store_true", help="Only run Step 1 (preprocessing)")
    parser.add_argument("--analyze-only", action="store_true", help="Only run Step 2 (LLM analysis)")
    parser.add_argument("--bots", type=str, help="Comma-separated bot names to analyze (Step 2)")
    parser.add_argument("--deep-only", action="store_true", help="Only analyze deep (>100 msgs) bots")
    args = parser.parse_args()

    csv_path = args.csv_path
    if not os.path.exists(csv_path):
        print(f"Error: File not found: {csv_path}")
        sys.exit(1)

    user_id = os.path.splitext(os.path.basename(csv_path))[0]
    output_dir = os.path.join(OUTPUT_DIR, user_id)

    bot_filter = None
    if args.bots:
        bot_filter = [b.strip() for b in args.bots.split(",")]

    # Step 1: Preprocessing
    if not args.analyze_only:
        print("=" * 60)
        print("STEP 1: Preprocessing")
        print("=" * 60)
        from preprocess import run_preprocess
        overview, output_dir = run_preprocess(csv_path)
        print(f"\nStep 1 complete. Output: {output_dir}/")
        print(f"  overview.json - structured stats")
        print(f"  overview.md   - human-readable summary")
        print(f"  segments/     - heuristic signal segments")

    if args.preprocess_only:
        print("\n--preprocess-only: Stopping after Step 1.")
        return

    # Step 2: LLM Analysis
    print("\n" + "=" * 60)
    print("STEP 2: LLM Deep Analysis")
    print("=" * 60)

    # Load overview from Step 1
    overview_path = os.path.join(output_dir, "overview.json")
    if not os.path.exists(overview_path):
        print(f"Error: overview.json not found at {overview_path}")
        print("Run Step 1 first (without --analyze-only)")
        sys.exit(1)

    # Reconstruct overview from JSON for Step 2
    from models import BotProfile, DailyStats, Segment, SilenceGap, UsagePatterns, UserOverview
    with open(overview_path, "r") as f:
        data = json.load(f)

    # Load segments
    segments = []
    seg_dir = os.path.join(output_dir, "segments")
    if os.path.exists(seg_dir):
        for fname in os.listdir(seg_dir):
            if fname.endswith(".json"):
                with open(os.path.join(seg_dir, fname), "r") as f:
                    seg_data = json.load(f)
                for sd in seg_data:
                    segments.append(Segment(
                        bot_id=sd["bot_id"],
                        bot_name=sd["bot_name"],
                        start_idx=sd["start_idx"],
                        end_idx=sd["end_idx"],
                        signal_type=sd["signal_type"],
                        strength=sd["strength"],
                        description=sd["description"],
                        messages=sd["messages"],
                    ))

    # Reconstruct bot profiles
    from models import ReplayAnalysis, ReplayRun
    bot_profiles = []
    for bp in data["bot_profiles"]:
        # Reconstruct replay data if present
        replay = None
        rp_data = bp.get("replay")
        if rp_data and rp_data.get("is_replay"):
            runs = [
                ReplayRun(
                    run_idx=rd["run_idx"],
                    start_msg_pos=0,  # not stored in JSON, re-detected at runtime
                    end_msg_pos=0,
                    msg_count=rd["msg_count"],
                    user_msg_count=rd["user_msg_count"],
                    start_ts=rd["start_ts"],
                    end_ts=rd["end_ts"],
                    duration_mins=rd["duration_mins"],
                    first_user_msg=rd.get("first_user_msg", ""),
                )
                for rd in rp_data.get("runs", [])
            ]
            replay = ReplayAnalysis(
                is_replay=True,
                run_count=rp_data["run_count"],
                runs=runs,
                avg_run_length=rp_data.get("avg_run_length", 0),
                shortest_run=rp_data.get("shortest_run", 0),
                longest_run=rp_data.get("longest_run", 0),
                runs_getting_longer=rp_data.get("runs_getting_longer", False),
                runs_getting_shorter=rp_data.get("runs_getting_shorter", False),
                immediate_reset_count=rp_data.get("immediate_reset_count", 0),
                switch_count=rp_data.get("switch_count", 0),
                pause_count=rp_data.get("pause_count", 0),
                churn_count=rp_data.get("churn_count", 0),
            )

        bot_profiles.append(BotProfile(
            bot_id=bp["bot_id"],
            bot_name=bp["bot_name"],
            msg_count=bp["msg_count"],
            total_records=bp["total_records"],
            user_msg_count=bp["user_msg_count"],
            asst_msg_count=bp["msg_count"] - bp["user_msg_count"],
            first_ts=bp["first_ts"],
            last_ts=bp["last_ts"],
            total_user_chars=0,
            total_asst_chars=0,
            depth_tier=bp["depth_tier"],
            is_truncated=bp["is_truncated"],
            estimated_tokens=bp["estimated_tokens"],
            heuristic_flags=bp.get("heuristic_flags", []),
            replay=replay,
        ))

    # Reconstruct usage patterns (minimal for overview text)
    usage = UsagePatterns(
        daily_stats=[],
        silence_gaps=[],
        total_sessions=data["usage_patterns"]["total_sessions"],
        avg_session_length_mins=data["usage_patterns"]["avg_session_length_mins"],
        avg_msgs_per_session=data["usage_patterns"]["avg_msgs_per_session"],
    )

    overview = UserOverview(
        user_id=data["user_id"],
        total_msgs=data["basic_stats"]["total_msgs"],
        user_msgs=data["basic_stats"]["user_msgs"],
        asst_msgs=data["basic_stats"]["asst_msgs"],
        active_days=data["basic_stats"]["active_days"],
        first_active=data["basic_stats"]["first_active"],
        last_active=data["basic_stats"]["last_active"],
        total_bots=data["basic_stats"]["total_bots"],
        trial_count=data["depth_distribution"]["trial"],
        short_count=data["depth_distribution"]["short"],
        medium_count=data["depth_distribution"]["medium"],
        deep_count=data["depth_distribution"]["deep"],
        bot_profiles=bot_profiles,
        usage_patterns=usage,
        segments=segments,
    )

    from llm_analysis import run_analysis
    deep_only = args.deep_only
    report_path = run_analysis(csv_path, overview, output_dir, bot_filter, deep_only)
    print(f"\nStep 2 complete. Report: {report_path}")


if __name__ == "__main__":
    main()
