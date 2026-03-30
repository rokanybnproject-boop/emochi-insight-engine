"""Step 1: Automated preprocessing of user chat data.

Reads a user CSV, computes stats, detects heuristic signals, and outputs
an overview (JSON + Markdown) plus flagged conversation segments.
"""

import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta

from config import (
    CHARS_PER_TOKEN,
    HEURISTIC_CONTEXT_WINDOW,
    LENGTH_SPIKE_MULTIPLIER,
    OUTPUT_DIR,
    PACE_CHANGE_MULTIPLIER,
    SESSION_GAP_MINUTES,
    SILENCE_GAP_HOURS,
    TIER_MEDIUM,
    TIER_SHORT,
    TIER_TRIAL,
)

# Temporal analysis thresholds
BOT_PAUSE_HOURS = 48  # gap within a bot considered a "pause"
BOT_ENDED_DAYS = 14  # no interaction for 14 days = "ended"
RESTART_MIN_GAP_HOURS = 72  # gap > 3 days before return = a "restart"
from models import (
    BotEnding,
    BotProfile,
    BotSession,
    BotTimeline,
    CrossBotWindow,
    DailyStats,
    PauseEvent,
    ReplayAnalysis,
    ReplayRun,
    RestartEvent,
    Segment,
    SilenceGap,
    TemporalAnalysis,
    UsagePatterns,
    UserOverview,
)


def parse_ts(ts_str: str) -> datetime:
    """Parse ISO 8601 timestamp."""
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


def load_csv(path: str) -> list[dict]:
    """Load user CSV into list of dicts."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["msg_index"] = int(row["msg_index"])
            row["total_records_in_bot"] = int(row["total_records_in_bot"])
            rows.append(row)
    return rows


def group_by_bot(rows: list[dict]) -> dict[str, list[dict]]:
    """Group messages by bot_id, preserving order."""
    bots = defaultdict(list)
    for row in rows:
        bots[row["bot_id"]].append(row)
    return dict(bots)


def depth_tier(count: int) -> str:
    if count <= TIER_TRIAL:
        return "trial"
    elif count <= TIER_SHORT:
        return "short"
    elif count <= TIER_MEDIUM:
        return "medium"
    else:
        return "deep"


def detect_replays(msgs: list[dict], min_opening_len: int = 60) -> ReplayAnalysis:
    """Detect if a conversation contains replays (user resetting the scenario).

    Detection method: find the first assistant message and check if its opening
    text (first N chars) repeats later in the conversation. Each repeat marks
    the start of a new "run" / playthrough.
    """
    asst_msgs = [(i, m) for i, m in enumerate(msgs) if m["role"] == "assistant"]
    if len(asst_msgs) < 2:
        return ReplayAnalysis(is_replay=False, run_count=1, runs=[])

    # Get the opening signature (first assistant message's opening text)
    opening_text = asst_msgs[0][1]["content"][:min_opening_len]
    if len(opening_text) < 20:
        return ReplayAnalysis(is_replay=False, run_count=1, runs=[])

    # Find all positions where this opening repeats
    replay_starts = []
    for pos, m in enumerate(msgs):
        if m["role"] == "assistant" and m["content"][:min_opening_len] == opening_text:
            replay_starts.append(pos)

    if len(replay_starts) <= 1:
        return ReplayAnalysis(is_replay=False, run_count=1, runs=[])

    # Build runs
    runs = []
    for j, start in enumerate(replay_starts):
        end = replay_starts[j + 1] if j + 1 < len(replay_starts) else len(msgs)
        run_msgs = msgs[start:end]
        user_msgs_in_run = [m for m in run_msgs if m["role"] == "user"]

        # First user message in this run
        first_user = ""
        for m in run_msgs:
            if m["role"] == "user":
                first_user = m["content"][:200]
                break

        # Duration
        try:
            ts_start = parse_ts(run_msgs[0]["timestamp"])
            ts_end = parse_ts(run_msgs[-1]["timestamp"])
            duration = (ts_end - ts_start).total_seconds() / 60
        except (ValueError, KeyError):
            duration = 0

        runs.append(ReplayRun(
            run_idx=j,
            start_msg_pos=start,
            end_msg_pos=end - 1,
            msg_count=len(run_msgs),
            user_msg_count=len(user_msgs_in_run),
            start_ts=run_msgs[0]["timestamp"],
            end_ts=run_msgs[-1]["timestamp"],
            duration_mins=round(duration, 1),
            first_user_msg=first_user,
            last_messages=[_msg_summary(m) for m in run_msgs[-5:]],
            first_messages=[_msg_summary(m) for m in run_msgs[:5]],
        ))

    # Behavioral analysis
    run_lengths = [r.msg_count for r in runs if r.msg_count > 1]
    avg_len = sum(run_lengths) / len(run_lengths) if run_lengths else 0

    # Trend: are runs getting longer or shorter?
    getting_longer = False
    getting_shorter = False
    if len(run_lengths) >= 3:
        first_half = sum(run_lengths[:len(run_lengths)//2]) / (len(run_lengths)//2)
        second_half = sum(run_lengths[len(run_lengths)//2:]) / (len(run_lengths) - len(run_lengths)//2)
        if second_half > first_half * 1.3:
            getting_longer = True
        elif second_half < first_half * 0.7:
            getting_shorter = True

    return ReplayAnalysis(
        is_replay=True,
        run_count=len(runs),
        runs=runs,
        avg_run_length=round(avg_len, 1),
        shortest_run=min(run_lengths) if run_lengths else 0,
        longest_run=max(run_lengths) if run_lengths else 0,
        runs_getting_longer=getting_longer,
        runs_getting_shorter=getting_shorter,
    )


def enrich_replays_with_cross_bot(
    profiles: list["BotProfile"],
    all_rows_by_ts: list[tuple],  # (datetime, row) sorted globally
):
    """Second pass: enrich replay runs with inter-run behavior using cross-bot data.

    Classifies each run exit as:
    - immediate_reset: next run starts <30min after this run ends, no other bot activity
    - switch_to_other: user interacted with other bots before next run
    - pause: >24h gap before next run
    - churn: >72h gap before next run, or this is the last run
    - last_run: final run (no next run)
    """
    for profile in profiles:
        if not profile.replay or not profile.replay.is_replay:
            continue

        replay = profile.replay
        immediate = 0
        switch = 0
        pause = 0
        churn = 0

        for i, run in enumerate(replay.runs):
            if i == len(replay.runs) - 1:
                # Last run
                run.exit_type = "last_run"
                continue

            next_run = replay.runs[i + 1]

            # Time gap to next run
            try:
                ts_end = parse_ts(run.end_ts)
                ts_next = parse_ts(next_run.start_ts)
                gap_mins = (ts_next - ts_end).total_seconds() / 60
            except (ValueError, KeyError):
                gap_mins = 0

            run.gap_to_next_run_mins = round(gap_mins, 1)

            # Find other-bot activity during gap
            bots_between = set()
            msgs_between = 0
            for ts, row in all_rows_by_ts:
                if ts_end < ts < ts_next and row["bot_id"] != profile.bot_id:
                    bots_between.add(row["bot_name"])
                    if row["role"] == "user":
                        msgs_between += 1

            run.bots_between_runs = list(bots_between)
            run.msgs_between_runs = msgs_between

            # Classify exit type
            gap_hours = gap_mins / 60
            if gap_hours > 72:
                run.exit_type = "churn"
                churn += 1
            elif gap_hours > 24:
                run.exit_type = "pause"
                pause += 1
            elif msgs_between > 0:
                run.exit_type = "switch_to_other"
                switch += 1
            else:
                run.exit_type = "immediate_reset"
                immediate += 1

        replay.immediate_reset_count = immediate
        replay.switch_count = switch
        replay.pause_count = pause
        replay.churn_count = churn


def compute_bot_profiles(bot_groups: dict[str, list[dict]]) -> list[BotProfile]:
    """Compute profile for each bot interaction."""
    profiles = []
    for bot_id, msgs in bot_groups.items():
        first = msgs[0]
        user_msgs = [m for m in msgs if m["role"] == "user"]
        asst_msgs = [m for m in msgs if m["role"] == "assistant"]
        total_user_chars = sum(len(m["content"]) for m in user_msgs)
        total_asst_chars = sum(len(m["content"]) for m in asst_msgs)
        msg_count = len(msgs)
        total_records = first["total_records_in_bot"]

        timestamps = [m["timestamp"] for m in msgs]
        estimated_tokens = (total_user_chars + total_asst_chars) // CHARS_PER_TOKEN

        # Detect replays
        replay = detect_replays(msgs)

        profiles.append(BotProfile(
            bot_id=bot_id,
            bot_name=first["bot_name"],
            msg_count=msg_count,
            total_records=total_records,
            user_msg_count=len(user_msgs),
            asst_msg_count=len(asst_msgs),
            first_ts=timestamps[0],
            last_ts=timestamps[-1],
            total_user_chars=total_user_chars,
            total_asst_chars=total_asst_chars,
            depth_tier=depth_tier(msg_count),
            is_truncated=total_records > msg_count,
            estimated_tokens=estimated_tokens,
            replay=replay if replay.is_replay else None,
        ))

    profiles.sort(key=lambda p: p.msg_count, reverse=True)
    return profiles


def compute_usage_patterns(rows: list[dict]) -> UsagePatterns:
    """Compute daily stats, silence gaps, and session info."""
    # Parse all timestamps
    ts_list = [(parse_ts(r["timestamp"]), r) for r in rows]
    ts_list.sort(key=lambda x: x[0])

    # Daily stats
    daily = defaultdict(lambda: {"msgs": 0, "user_msgs": 0, "bots": set(), "user_chars": []})
    for ts, row in ts_list:
        day = ts.strftime("%Y-%m-%d")
        daily[day]["msgs"] += 1
        daily[day]["bots"].add(row["bot_id"])
        if row["role"] == "user":
            daily[day]["user_msgs"] += 1
            daily[day]["user_chars"].append(len(row["content"]))

    daily_stats = []
    for day in sorted(daily.keys()):
        d = daily[day]
        avg_len = sum(d["user_chars"]) / len(d["user_chars"]) if d["user_chars"] else 0
        daily_stats.append(DailyStats(
            date=day,
            msg_count=d["msgs"],
            user_msg_count=d["user_msgs"],
            bot_count=len(d["bots"]),
            avg_user_msg_len=round(avg_len, 1),
        ))

    # Silence gaps (> 24h between any user messages)
    user_ts = sorted([ts for ts, r in ts_list if r["role"] == "user"])
    silence_gaps = []
    for i in range(1, len(user_ts)):
        gap = (user_ts[i] - user_ts[i - 1]).total_seconds() / 3600
        if gap >= SILENCE_GAP_HOURS:
            silence_gaps.append(SilenceGap(
                start_date=user_ts[i - 1].strftime("%Y-%m-%d %H:%M"),
                end_date=user_ts[i].strftime("%Y-%m-%d %H:%M"),
                hours=round(gap, 1),
            ))

    # Sessions (< 30 min gap)
    sessions = []
    current_session = [ts_list[0]]
    for i in range(1, len(ts_list)):
        gap_mins = (ts_list[i][0] - ts_list[i - 1][0]).total_seconds() / 60
        if gap_mins > SESSION_GAP_MINUTES:
            sessions.append(current_session)
            current_session = [ts_list[i]]
        else:
            current_session.append(ts_list[i])
    if current_session:
        sessions.append(current_session)

    session_lengths = []
    session_msg_counts = []
    for s in sessions:
        if len(s) > 1:
            length_mins = (s[-1][0] - s[0][0]).total_seconds() / 60
            session_lengths.append(length_mins)
        else:
            session_lengths.append(0)
        session_msg_counts.append(len(s))

    return UsagePatterns(
        daily_stats=daily_stats,
        silence_gaps=silence_gaps,
        total_sessions=len(sessions),
        avg_session_length_mins=round(sum(session_lengths) / len(session_lengths), 1) if session_lengths else 0,
        avg_msgs_per_session=round(sum(session_msg_counts) / len(session_msg_counts), 1) if session_msg_counts else 0,
    )


def detect_heuristic_signals(bot_id: str, bot_name: str, msgs: list[dict]) -> list[Segment]:
    """Detect interesting segments using behavioral heuristics."""
    if len(msgs) < 6:
        return []

    segments = []
    user_msgs_with_idx = [(i, m) for i, m in enumerate(msgs) if m["role"] == "user"]

    if len(user_msgs_with_idx) < 3:
        return segments

    # --- 1. User message length spikes ---
    running_lens = []
    for pos, (idx, m) in enumerate(user_msgs_with_idx):
        msg_len = len(m["content"])
        if running_lens:
            avg = sum(running_lens) / len(running_lens)
            if avg > 0 and msg_len > avg * LENGTH_SPIKE_MULTIPLIER and msg_len > 200:
                start = max(0, idx - HEURISTIC_CONTEXT_WINDOW)
                end = min(len(msgs) - 1, idx + HEURISTIC_CONTEXT_WINDOW)
                strength = min(1.0, (msg_len / avg - 1) / 3)
                segments.append(Segment(
                    bot_id=bot_id, bot_name=bot_name,
                    start_idx=msgs[start]["msg_index"], end_idx=msgs[end]["msg_index"],
                    signal_type="length_spike",
                    strength=round(strength, 2),
                    description=f"User msg length {msg_len} chars vs running avg {avg:.0f}",
                    messages=[_msg_summary(msgs[j]) for j in range(start, end + 1)],
                ))
        running_lens.append(msg_len)

    # --- 2. Time gaps within conversation ---
    for i in range(1, len(msgs)):
        try:
            ts_prev = parse_ts(msgs[i - 1]["timestamp"])
            ts_curr = parse_ts(msgs[i]["timestamp"])
            gap_hours = (ts_curr - ts_prev).total_seconds() / 3600
        except (ValueError, KeyError):
            continue

        if gap_hours >= SILENCE_GAP_HOURS:
            # Capture messages around the return
            start = max(0, i - HEURISTIC_CONTEXT_WINDOW)
            end = min(len(msgs) - 1, i + HEURISTIC_CONTEXT_WINDOW)
            strength = min(1.0, gap_hours / (SILENCE_GAP_HOURS * 7))
            segments.append(Segment(
                bot_id=bot_id, bot_name=bot_name,
                start_idx=msgs[start]["msg_index"], end_idx=msgs[end]["msg_index"],
                signal_type="silence_return",
                strength=round(strength, 2),
                description=f"{gap_hours:.1f}h gap then returned",
                messages=[_msg_summary(msgs[j]) for j in range(start, end + 1)],
            ))

    # --- 3. Response pace changes ---
    user_response_times = []
    for i in range(1, len(msgs)):
        if msgs[i]["role"] == "user" and msgs[i - 1]["role"] == "assistant":
            try:
                ts_asst = parse_ts(msgs[i - 1]["timestamp"])
                ts_user = parse_ts(msgs[i]["timestamp"])
                gap_secs = (ts_user - ts_asst).total_seconds()
                if 0 < gap_secs < 3600:  # ignore gaps > 1h (likely AFK)
                    user_response_times.append((i, gap_secs))
            except (ValueError, KeyError):
                continue

    if len(user_response_times) > 5:
        avg_rt = sum(rt for _, rt in user_response_times) / len(user_response_times)
        for idx, rt in user_response_times:
            if avg_rt > 0 and rt > avg_rt * PACE_CHANGE_MULTIPLIER and rt > 120:
                start = max(0, idx - HEURISTIC_CONTEXT_WINDOW)
                end = min(len(msgs) - 1, idx + HEURISTIC_CONTEXT_WINDOW)
                strength = min(1.0, (rt / avg_rt - 1) / 10)
                segments.append(Segment(
                    bot_id=bot_id, bot_name=bot_name,
                    start_idx=msgs[start]["msg_index"], end_idx=msgs[end]["msg_index"],
                    signal_type="pace_change",
                    strength=round(strength, 2),
                    description=f"User took {rt:.0f}s to respond vs avg {avg_rt:.0f}s",
                    messages=[_msg_summary(msgs[j]) for j in range(start, end + 1)],
                ))

    # --- 4. Punctuation/caps intensity ---
    for i, m in enumerate(msgs):
        if m["role"] != "user":
            continue
        content = m["content"]
        if len(content) < 10:
            continue

        caps_ratio = sum(1 for c in content if c.isupper()) / len(content) if content else 0
        excl_count = content.count("!") + content.count("?")
        excl_density = excl_count / len(content)

        if caps_ratio > 0.5 and len(content) > 20:
            start = max(0, i - HEURISTIC_CONTEXT_WINDOW)
            end = min(len(msgs) - 1, i + HEURISTIC_CONTEXT_WINDOW)
            segments.append(Segment(
                bot_id=bot_id, bot_name=bot_name,
                start_idx=msgs[start]["msg_index"], end_idx=msgs[end]["msg_index"],
                signal_type="caps_intensity",
                strength=round(min(1.0, caps_ratio), 2),
                description=f"ALL CAPS message ({caps_ratio:.0%} uppercase)",
                messages=[_msg_summary(msgs[j]) for j in range(start, end + 1)],
            ))
        elif excl_density > 0.05 and excl_count >= 3:
            start = max(0, i - HEURISTIC_CONTEXT_WINDOW)
            end = min(len(msgs) - 1, i + HEURISTIC_CONTEXT_WINDOW)
            segments.append(Segment(
                bot_id=bot_id, bot_name=bot_name,
                start_idx=msgs[start]["msg_index"], end_idx=msgs[end]["msg_index"],
                signal_type="punctuation_burst",
                strength=round(min(1.0, excl_density * 10), 2),
                description=f"{excl_count} exclamation/question marks in {len(content)} chars",
                messages=[_msg_summary(msgs[j]) for j in range(start, end + 1)],
            ))

    # Deduplicate overlapping segments (keep highest strength)
    segments = _deduplicate_segments(segments)
    segments.sort(key=lambda s: s.strength, reverse=True)
    return segments


def _msg_summary(msg: dict) -> dict:
    """Create a compact message summary for segment storage."""
    return {
        "msg_index": msg["msg_index"],
        "role": msg["role"],
        "timestamp": msg["timestamp"],
        "content": msg["content"],
    }


def _deduplicate_segments(segments: list[Segment]) -> list[Segment]:
    """Remove overlapping segments, keeping the strongest."""
    if not segments:
        return segments

    segments.sort(key=lambda s: (s.start_idx, -s.strength))
    result = []
    for seg in segments:
        overlaps = False
        for existing in result:
            if seg.start_idx <= existing.end_idx and seg.end_idx >= existing.start_idx:
                if seg.signal_type == existing.signal_type:
                    overlaps = True
                    break
        if not overlaps:
            result.append(seg)
    return result


## ========================
## Temporal Analysis (NEW)
## ========================

def compute_bot_timeline(
    bot_id: str,
    bot_name: str,
    msgs: list[dict],
    all_rows_by_ts: list[tuple],  # (datetime, row) sorted
    last_active_global: datetime,
) -> BotTimeline:
    """Build a complete temporal profile for one bot."""
    if not msgs:
        return BotTimeline(bot_id=bot_id, bot_name=bot_name, sessions=[], pauses=[], ending=BotEnding(bot_id=bot_id, bot_name=bot_name, ending_status="ended"), restarts=[])

    # 1. Split into sessions (gaps > BOT_PAUSE_HOURS)
    sessions = []
    pauses = []
    current_session_msgs = [msgs[0]]
    current_session_start = parse_ts(msgs[0]["timestamp"])

    for i in range(1, len(msgs)):
        ts_prev = parse_ts(msgs[i - 1]["timestamp"])
        ts_curr = parse_ts(msgs[i]["timestamp"])
        gap_hours = (ts_curr - ts_prev).total_seconds() / 3600

        if gap_hours >= BOT_PAUSE_HOURS:
            # Close current session
            session_end = parse_ts(current_session_msgs[-1]["timestamp"])
            user_msgs_in_session = sum(1 for m in current_session_msgs if m["role"] == "user")
            sessions.append(BotSession(
                session_idx=len(sessions),
                start_ts=current_session_msgs[0]["timestamp"],
                end_ts=current_session_msgs[-1]["timestamp"],
                msg_count=len(current_session_msgs),
                user_msg_count=user_msgs_in_session,
                duration_mins=round((session_end - current_session_start).total_seconds() / 60, 1),
            ))

            # Record pause event
            pre_pause = [_msg_summary(m) for m in current_session_msgs[-5:]]
            post_return = [_msg_summary(m) for m in msgs[i : i + 5]]

            # Find what bots were active during this pause
            pause_start = ts_prev
            pause_end = ts_curr
            bots_during = set()
            for ts, row in all_rows_by_ts:
                if pause_start < ts < pause_end and row["bot_id"] != bot_id:
                    bots_during.add(row["bot_name"])

            pauses.append(PauseEvent(
                bot_id=bot_id,
                bot_name=bot_name,
                pause_ts=msgs[i - 1]["timestamp"],
                return_ts=msgs[i]["timestamp"],
                gap_hours=round(gap_hours, 1),
                returned=True,
                pre_pause_messages=pre_pause,
                post_return_messages=post_return,
                bots_active_during_pause=list(bots_during),
            ))

            # Start new session
            current_session_msgs = [msgs[i]]
            current_session_start = ts_curr
        else:
            current_session_msgs.append(msgs[i])

    # Close last session
    if current_session_msgs:
        session_end = parse_ts(current_session_msgs[-1]["timestamp"])
        user_msgs_in_session = sum(1 for m in current_session_msgs if m["role"] == "user")
        sessions.append(BotSession(
            session_idx=len(sessions),
            start_ts=current_session_msgs[0]["timestamp"],
            end_ts=current_session_msgs[-1]["timestamp"],
            msg_count=len(current_session_msgs),
            user_msg_count=user_msgs_in_session,
            duration_mins=round((session_end - current_session_start).total_seconds() / 60, 1),
        ))

    # 2. Compute ending
    last_msg_ts = parse_ts(msgs[-1]["timestamp"])
    days_since = (last_active_global - last_msg_ts).days

    if days_since <= 2:
        ending_status = "active"
    elif days_since <= BOT_ENDED_DAYS:
        ending_status = "paused"
    else:
        ending_status = "ended"

    # Pace at end: compare last session msg rate to previous sessions
    pace_at_end = "stable"
    if len(sessions) >= 2:
        last_sess = sessions[-1]
        prev_sess = sessions[-2]
        if last_sess.duration_mins > 0 and prev_sess.duration_mins > 0:
            last_rate = last_sess.msg_count / max(last_sess.duration_mins, 1)
            prev_rate = prev_sess.msg_count / max(prev_sess.duration_mins, 1)
            if last_rate > prev_rate * 1.3:
                pace_at_end = "accelerating"
            elif last_rate < prev_rate * 0.7:
                pace_at_end = "decelerating"

    last_user_msg = next((m for m in reversed(msgs) if m["role"] == "user"), None)
    ending = BotEnding(
        bot_id=bot_id,
        bot_name=bot_name,
        ending_status=ending_status,
        last_messages=[_msg_summary(m) for m in msgs[-10:]],
        days_since_last_interaction=days_since,
        total_sessions=len(sessions),
        last_session_msg_count=sessions[-1].msg_count if sessions else 0,
        last_user_msg_length=len(last_user_msg["content"]) if last_user_msg else 0,
        pace_at_end=pace_at_end,
        restart_count=len(pauses),  # each pause+return = a restart
    )

    # 3. Restarts (pauses with gap > RESTART_MIN_GAP_HOURS)
    restarts = []
    for pause in pauses:
        if pause.gap_hours >= RESTART_MIN_GAP_HOURS and pause.returned:
            # Count messages to OTHER bots during gap
            pause_start = parse_ts(pause.pause_ts)
            pause_end = parse_ts(pause.return_ts)
            gap_bots = set()
            gap_msgs = 0
            for ts, row in all_rows_by_ts:
                if pause_start < ts < pause_end and row["bot_id"] != bot_id:
                    gap_bots.add(row["bot_name"])
                    if row["role"] == "user":
                        gap_msgs += 1

            restarts.append(RestartEvent(
                bot_id=bot_id,
                bot_name=bot_name,
                gap_hours=pause.gap_hours,
                return_ts=pause.return_ts,
                bots_used_during_gap=list(gap_bots),
                msgs_sent_during_gap=gap_msgs,
                pre_gap_messages=pause.pre_pause_messages,
                post_gap_messages=pause.post_return_messages,
            ))

    return BotTimeline(
        bot_id=bot_id,
        bot_name=bot_name,
        sessions=sessions,
        pauses=pauses,
        ending=ending,
        restarts=restarts,
    )


def compute_cross_bot_windows(
    rows: list[dict],
    bot_profiles: list[BotProfile],
) -> list[CrossBotWindow]:
    """Compute weekly windows of cross-bot activity."""
    # Group by ISO week
    weekly = defaultdict(lambda: defaultdict(int))  # week -> bot_name -> msg_count
    for row in rows:
        ts = parse_ts(row["timestamp"])
        # Get Monday of this week
        monday = ts - timedelta(days=ts.weekday())
        week_key = monday.strftime("%Y-%m-%d")
        weekly[week_key][row["bot_name"]] += 1

    windows = []
    sorted_weeks = sorted(weekly.keys())
    prev_bots = set()

    for week_start in sorted_weeks:
        bots_this_week = weekly[week_start]
        active = list(bots_this_week.keys())
        total = sum(bots_this_week.values())
        dominant = max(bots_this_week, key=bots_this_week.get) if bots_this_week else ""
        dominant_msgs = bots_this_week.get(dominant, 0)

        current_set = set(active)
        new_bots = list(current_set - prev_bots)
        dropped = list(prev_bots - current_set)
        prev_bots = current_set

        week_end_dt = datetime.strptime(week_start, "%Y-%m-%d") + timedelta(days=6)
        windows.append(CrossBotWindow(
            week_start=week_start,
            week_end=week_end_dt.strftime("%Y-%m-%d"),
            active_bots=active,
            total_msgs=total,
            dominant_bot=dominant,
            dominant_msgs=dominant_msgs,
            new_bots_this_week=new_bots,
            dropped_bots_this_week=dropped,
        ))

    return windows


def compute_temporal_analysis(
    bot_groups: dict[str, list[dict]],
    rows: list[dict],
    profiles: list[BotProfile],
) -> TemporalAnalysis:
    """Compute all temporal analysis data."""
    # Pre-sort all rows by timestamp for cross-bot lookups
    all_rows_by_ts = [(parse_ts(r["timestamp"]), r) for r in rows]
    all_rows_by_ts.sort(key=lambda x: x[0])

    last_active = all_rows_by_ts[-1][0] if all_rows_by_ts else datetime.now()

    # Build timeline for each bot
    timelines = []
    for bot_id, msgs in bot_groups.items():
        bot_name = msgs[0]["bot_name"]
        tl = compute_bot_timeline(bot_id, bot_name, msgs, all_rows_by_ts, last_active)
        timelines.append(tl)

    # Cross-bot windows
    windows = compute_cross_bot_windows(rows, profiles)

    # Summary stats
    active_count = sum(1 for tl in timelines if tl.ending.ending_status == "active")
    paused_count = sum(1 for tl in timelines if tl.ending.ending_status == "paused")
    ended_count = sum(1 for tl in timelines if tl.ending.ending_status == "ended")
    all_restarts = [r for tl in timelines for r in tl.restarts]
    avg_restart_gap = (
        sum(r.gap_hours for r in all_restarts) / len(all_restarts)
        if all_restarts else 0
    )

    return TemporalAnalysis(
        bot_timelines=timelines,
        cross_bot_windows=windows,
        total_endings=ended_count + paused_count,
        active_bots=active_count,
        paused_bots=paused_count,
        ended_bots=ended_count,
        total_restarts=len(all_restarts),
        avg_gap_before_restart_hours=round(avg_restart_gap, 1),
    )


def build_overview(csv_path: str) -> UserOverview:
    """Build complete user overview from CSV."""
    user_id = os.path.splitext(os.path.basename(csv_path))[0]
    print(f"[preprocess] Loading {csv_path}...")
    rows = load_csv(csv_path)
    print(f"[preprocess] Loaded {len(rows)} messages")

    bot_groups = group_by_bot(rows)
    print(f"[preprocess] Found {len(bot_groups)} unique bots")

    # Bot profiles
    profiles = compute_bot_profiles(bot_groups)

    # Usage patterns
    print("[preprocess] Computing usage patterns...")
    patterns = compute_usage_patterns(rows)

    # Heuristic signals for medium + deep bots
    print("[preprocess] Detecting heuristic signals...")
    all_segments = []
    for bot_id, msgs in bot_groups.items():
        if len(msgs) >= 6:
            segs = detect_heuristic_signals(bot_id, msgs[0]["bot_name"], msgs)
            all_segments.extend(segs)
            # Add flags to profile
            for p in profiles:
                if p.bot_id == bot_id:
                    p.heuristic_flags = list({s.signal_type for s in segs})
                    break

    print(f"[preprocess] Detected {len(all_segments)} heuristic signals across all bots")

    # Temporal analysis
    print("[preprocess] Computing temporal analysis (timelines, endings, restarts, cross-bot)...")
    temporal = compute_temporal_analysis(bot_groups, rows, profiles)
    print(f"[preprocess] Temporal: {temporal.active_bots} active, {temporal.paused_bots} paused, "
          f"{temporal.ended_bots} ended, {temporal.total_restarts} restarts")

    # Enrich replays with cross-bot inter-run data
    replay_profiles = [p for p in profiles if p.replay and p.replay.is_replay]
    if replay_profiles:
        print(f"[preprocess] Enriching {len(replay_profiles)} replay bots with inter-run behavior...")
        all_rows_by_ts = [(parse_ts(r["timestamp"]), r) for r in rows]
        all_rows_by_ts.sort(key=lambda x: x[0])
        enrich_replays_with_cross_bot(profiles, all_rows_by_ts)
        for p in replay_profiles:
            r = p.replay
            print(f"  {p.bot_name}: {r.run_count} runs — "
                  f"immediate_reset={r.immediate_reset_count}, switch={r.switch_count}, "
                  f"pause={r.pause_count}, churn={r.churn_count}")

    # Basic counts
    user_msgs = sum(1 for r in rows if r["role"] == "user")
    asst_msgs = len(rows) - user_msgs
    active_days = len(set(r["timestamp"][:10] for r in rows))
    all_ts = sorted(r["timestamp"] for r in rows)

    tier_counts = {"trial": 0, "short": 0, "medium": 0, "deep": 0}
    for p in profiles:
        tier_counts[p.depth_tier] += 1

    return UserOverview(
        user_id=user_id,
        total_msgs=len(rows),
        user_msgs=user_msgs,
        asst_msgs=asst_msgs,
        active_days=active_days,
        first_active=all_ts[0],
        last_active=all_ts[-1],
        total_bots=len(bot_groups),
        trial_count=tier_counts["trial"],
        short_count=tier_counts["short"],
        medium_count=tier_counts["medium"],
        deep_count=tier_counts["deep"],
        bot_profiles=profiles,
        usage_patterns=patterns,
        segments=all_segments,
        temporal=temporal,
    )


def write_overview_json(overview: UserOverview, output_dir: str) -> str:
    """Write overview to JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "overview.json")

    data = {
        "user_id": overview.user_id,
        "basic_stats": {
            "total_msgs": overview.total_msgs,
            "user_msgs": overview.user_msgs,
            "asst_msgs": overview.asst_msgs,
            "active_days": overview.active_days,
            "first_active": overview.first_active,
            "last_active": overview.last_active,
            "total_bots": overview.total_bots,
        },
        "depth_distribution": {
            "trial": overview.trial_count,
            "short": overview.short_count,
            "medium": overview.medium_count,
            "deep": overview.deep_count,
        },
        "bot_profiles": [
            {
                "bot_id": p.bot_id,
                "bot_name": p.bot_name,
                "msg_count": p.msg_count,
                "total_records": p.total_records,
                "user_msg_count": p.user_msg_count,
                "first_ts": p.first_ts,
                "last_ts": p.last_ts,
                "depth_tier": p.depth_tier,
                "is_truncated": p.is_truncated,
                "estimated_tokens": p.estimated_tokens,
                "heuristic_flags": p.heuristic_flags,
                "replay": {
                    "is_replay": p.replay.is_replay,
                    "run_count": p.replay.run_count,
                    "avg_run_length": p.replay.avg_run_length,
                    "shortest_run": p.replay.shortest_run,
                    "longest_run": p.replay.longest_run,
                    "runs_getting_longer": p.replay.runs_getting_longer,
                    "runs_getting_shorter": p.replay.runs_getting_shorter,
                    "immediate_reset_count": p.replay.immediate_reset_count,
                    "switch_count": p.replay.switch_count,
                    "pause_count": p.replay.pause_count,
                    "churn_count": p.replay.churn_count,
                    "runs": [
                        {
                            "run_idx": r.run_idx,
                            "msg_count": r.msg_count,
                            "user_msg_count": r.user_msg_count,
                            "start_ts": r.start_ts[:16],
                            "end_ts": r.end_ts[:16],
                            "duration_mins": r.duration_mins,
                            "first_user_msg": r.first_user_msg[:100],
                            "exit_type": r.exit_type,
                            "gap_to_next_mins": r.gap_to_next_run_mins,
                            "bots_between": r.bots_between_runs[:3],
                            "msgs_between": r.msgs_between_runs,
                        }
                        for r in p.replay.runs
                    ],
                } if p.replay else None,
            }
            for p in overview.bot_profiles
        ],
        "usage_patterns": {
            "total_sessions": overview.usage_patterns.total_sessions,
            "avg_session_length_mins": overview.usage_patterns.avg_session_length_mins,
            "avg_msgs_per_session": overview.usage_patterns.avg_msgs_per_session,
            "silence_gaps": [
                {"start": g.start_date, "end": g.end_date, "hours": g.hours}
                for g in overview.usage_patterns.silence_gaps
            ],
        },
        "heuristic_segments_count": len(overview.segments),
        "heuristic_segments_by_type": _count_by_type(overview.segments),
    }

    # Temporal analysis
    if overview.temporal:
        t = overview.temporal
        data["temporal"] = {
            "summary": {
                "active_bots": t.active_bots,
                "paused_bots": t.paused_bots,
                "ended_bots": t.ended_bots,
                "total_restarts": t.total_restarts,
                "avg_gap_before_restart_hours": t.avg_gap_before_restart_hours,
            },
            "bot_endings": [
                {
                    "bot_name": tl.ending.bot_name,
                    "ending_status": tl.ending.ending_status,
                    "days_since_last": tl.ending.days_since_last_interaction,
                    "total_sessions": tl.ending.total_sessions,
                    "last_session_msgs": tl.ending.last_session_msg_count,
                    "pace_at_end": tl.ending.pace_at_end,
                    "restart_count": tl.ending.restart_count,
                }
                for tl in t.bot_timelines
                if tl.ending.ending_status != "active" or tl.ending.total_sessions > 1
            ],
            "restarts": [
                {
                    "bot_name": r.bot_name,
                    "gap_hours": r.gap_hours,
                    "return_ts": r.return_ts,
                    "bots_during_gap": r.bots_used_during_gap[:5],
                    "msgs_during_gap": r.msgs_sent_during_gap,
                }
                for tl in t.bot_timelines
                for r in tl.restarts
            ],
            "cross_bot_windows": [
                {
                    "week": w.week_start,
                    "active_bots": len(w.active_bots),
                    "total_msgs": w.total_msgs,
                    "dominant": w.dominant_bot,
                    "new": w.new_bots_this_week[:3],
                    "dropped": w.dropped_bots_this_week[:3],
                }
                for w in t.cross_bot_windows
            ],
        }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def _count_by_type(segments: list[Segment]) -> dict[str, int]:
    counts = {}
    for s in segments:
        counts[s.signal_type] = counts.get(s.signal_type, 0) + 1
    return counts


def write_overview_md(overview: UserOverview, output_dir: str) -> str:
    """Write human-readable overview markdown."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "overview.md")

    lines = []
    lines.append(f"# User Overview: {overview.user_id}\n")

    # Basic stats
    lines.append("## Basic Statistics\n")
    lines.append(f"- Total messages: {overview.total_msgs:,}")
    lines.append(f"- User messages: {overview.user_msgs:,}")
    lines.append(f"- Assistant messages: {overview.asst_msgs:,}")
    lines.append(f"- Active days: {overview.active_days}")
    lines.append(f"- Time span: {overview.first_active[:10]} to {overview.last_active[:10]}")
    lines.append(f"- Total bots interacted: {overview.total_bots}")
    lines.append(f"- Sessions: {overview.usage_patterns.total_sessions}")
    lines.append(f"- Avg session length: {overview.usage_patterns.avg_session_length_mins:.0f} min")
    lines.append(f"- Avg msgs per session: {overview.usage_patterns.avg_msgs_per_session:.0f}")
    lines.append("")

    # Depth distribution
    lines.append("## Bot Depth Distribution\n")
    lines.append(f"- Trial (<=5 msgs): {overview.trial_count} bots")
    lines.append(f"- Short (6-20 msgs): {overview.short_count} bots")
    lines.append(f"- Medium (21-100 msgs): {overview.medium_count} bots")
    lines.append(f"- Deep (>100 msgs): {overview.deep_count} bots")
    lines.append("")

    # Deep relationships
    deep_bots = [p for p in overview.bot_profiles if p.depth_tier == "deep"]
    if deep_bots:
        lines.append("## Deep Relationships (>100 messages)\n")
        lines.append("| Bot Name | Messages | Replays | Avg Run | Tokens (est.) | First | Last | Truncated | Signals |")
        lines.append("|----------|----------|---------|---------|---------------|-------|------|-----------|---------|")
        for p in deep_bots:
            flags = ", ".join(p.heuristic_flags) if p.heuristic_flags else "-"
            trunc = "YES" if p.is_truncated else "-"
            replays = f"{p.replay.run_count}x" if p.replay else "1x"
            avg_run = f"{p.replay.avg_run_length:.0f}" if p.replay else str(p.msg_count)
            lines.append(
                f"| {p.bot_name} | {p.msg_count} | {replays} | {avg_run} | {p.estimated_tokens:,} | "
                f"{p.first_ts[:10]} | {p.last_ts[:10]} | {trunc} | {flags} |"
            )
        lines.append("")

    # Replay analysis detail
    replay_bots = [p for p in overview.bot_profiles if p.replay and p.replay.run_count > 1]
    if replay_bots:
        lines.append("## Replay Analysis (Repeated Playthroughs)\n")
        total_replay_bots = len(replay_bots)
        total_runs = sum(p.replay.run_count for p in replay_bots)
        lines.append(f"- Bots with replays: {total_replay_bots}")
        lines.append(f"- Total replay runs: {total_runs}")
        lines.append("")
        for p in sorted(replay_bots, key=lambda x: -x.replay.run_count):
            r = p.replay
            trend = ""
            if r.runs_getting_longer:
                trend = " 📈 runs getting longer"
            elif r.runs_getting_shorter:
                trend = " 📉 runs getting shorter"
            lines.append(f"### {p.bot_name} — {r.run_count} runs{trend}\n")
            lines.append(f"- Avg run: {r.avg_run_length:.0f} msgs, shortest: {r.shortest_run}, longest: {r.longest_run}")
            lines.append("")
            lines.append("| Run | Messages | User Msgs | Start | End | Duration | First User Msg |")
            lines.append("|-----|----------|-----------|-------|-----|----------|----------------|")
            for run in r.runs:
                first_msg = run.first_user_msg[:60].replace("|", "/").replace("\n", " ")
                lines.append(
                    f"| {run.run_idx+1} | {run.msg_count} | {run.user_msg_count} | "
                    f"{run.start_ts[:16]} | {run.end_ts[:16]} | {run.duration_mins:.0f}m | {first_msg} |"
                )
            lines.append("")

    # Timeline (all bots sorted by first interaction)
    lines.append("## Bot Interaction Timeline\n")
    sorted_profiles = sorted(overview.bot_profiles, key=lambda p: p.first_ts)
    lines.append("| First Active | Last Active | Msgs | Tier | Bot Name |")
    lines.append("|-------------|-------------|------|------|----------|")
    for p in sorted_profiles:
        lines.append(
            f"| {p.first_ts[:10]} | {p.last_ts[:10]} | {p.msg_count} | "
            f"{p.depth_tier} | {p.bot_name} |"
        )
    lines.append("")

    # Silence gaps
    if overview.usage_patterns.silence_gaps:
        lines.append("## Silence Gaps (>24h)\n")
        for g in overview.usage_patterns.silence_gaps:
            lines.append(f"- {g.start_date} → {g.end_date} ({g.hours:.0f}h)")
        lines.append("")

    # Daily activity
    lines.append("## Daily Activity\n")
    lines.append("| Date | Total Msgs | User Msgs | Bots | Avg User Msg Len |")
    lines.append("|------|-----------|-----------|------|-----------------|")
    for d in overview.usage_patterns.daily_stats:
        lines.append(
            f"| {d.date} | {d.msg_count} | {d.user_msg_count} | "
            f"{d.bot_count} | {d.avg_user_msg_len:.0f} |"
        )
    lines.append("")

    # === TEMPORAL ANALYSIS ===
    if overview.temporal:
        t = overview.temporal

        lines.append("## Temporal Analysis\n")
        lines.append(f"- Active bots (last 2 days): {t.active_bots}")
        lines.append(f"- Paused bots (2-14 days since last interaction): {t.paused_bots}")
        lines.append(f"- Ended bots (>14 days): {t.ended_bots}")
        lines.append(f"- Total restarts (>72h gap then returned): {t.total_restarts}")
        if t.avg_gap_before_restart_hours > 0:
            lines.append(f"- Avg gap before restart: {t.avg_gap_before_restart_hours:.0f}h")
        lines.append("")

        # Bot Endings
        endings = [tl for tl in t.bot_timelines if tl.ending.ending_status in ("ended", "paused") and len(tl.sessions) > 0]
        if endings:
            # Only show deep/medium bots
            deep_medium_ids = {p.bot_id for p in overview.bot_profiles if p.depth_tier in ("deep", "medium")}
            notable_endings = [tl for tl in endings if tl.bot_id in deep_medium_ids]
            if notable_endings:
                lines.append("### Bot Endings (Deep/Medium only)\n")
                lines.append("| Bot | Status | Sessions | Last Session Msgs | Pace at End | Days Since | Restarts |")
                lines.append("|-----|--------|----------|-------------------|-------------|------------|----------|")
                for tl in sorted(notable_endings, key=lambda x: -x.ending.days_since_last_interaction):
                    e = tl.ending
                    lines.append(
                        f"| {e.bot_name} | {e.ending_status} | {e.total_sessions} | "
                        f"{e.last_session_msg_count} | {e.pace_at_end} | {e.days_since_last_interaction}d | {e.restart_count} |"
                    )
                lines.append("")

        # Restarts
        all_restarts = [(r, tl.bot_name) for tl in t.bot_timelines for r in tl.restarts]
        if all_restarts:
            lines.append("### Restart Events (returned after >72h gap)\n")
            lines.append("| Bot | Gap | Return Date | Bots During Gap | Msgs During Gap |")
            lines.append("|-----|-----|-------------|-----------------|-----------------|")
            for r, _ in sorted(all_restarts, key=lambda x: -x[0].gap_hours)[:20]:
                bots_str = ", ".join(r.bots_used_during_gap[:3])
                if len(r.bots_used_during_gap) > 3:
                    bots_str += f" +{len(r.bots_used_during_gap)-3}"
                lines.append(
                    f"| {r.bot_name} | {r.gap_hours:.0f}h | {r.return_ts[:10]} | "
                    f"{bots_str} | {r.msgs_sent_during_gap} |"
                )
            lines.append("")

        # Cross-bot weekly windows
        if t.cross_bot_windows:
            lines.append("### Weekly Cross-Bot Activity\n")
            lines.append("| Week | Active Bots | Total Msgs | Dominant Bot | New | Dropped |")
            lines.append("|------|-------------|------------|--------------|-----|---------|")
            for w in t.cross_bot_windows:
                new_str = ", ".join(w.new_bots_this_week[:2]) if w.new_bots_this_week else "-"
                drop_str = ", ".join(w.dropped_bots_this_week[:2]) if w.dropped_bots_this_week else "-"
                if len(w.new_bots_this_week) > 2:
                    new_str += f" +{len(w.new_bots_this_week)-2}"
                if len(w.dropped_bots_this_week) > 2:
                    drop_str += f" +{len(w.dropped_bots_this_week)-2}"
                lines.append(
                    f"| {w.week_start} | {len(w.active_bots)} | {w.total_msgs} | "
                    f"{w.dominant_bot} ({w.dominant_msgs}) | {new_str} | {drop_str} |"
                )
            lines.append("")

    # Heuristic signals summary
    if overview.segments:
        lines.append("## Heuristic Signals Detected\n")
        type_counts = _count_by_type(overview.segments)
        for sig_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            lines.append(f"- {sig_type}: {count}")
        lines.append("")

        # Top 20 strongest signals
        top = sorted(overview.segments, key=lambda s: s.strength, reverse=True)[:20]
        lines.append("### Top 20 Strongest Signals\n")
        lines.append("| Strength | Type | Bot | Description |")
        lines.append("|----------|------|-----|-------------|")
        for s in top:
            lines.append(f"| {s.strength:.2f} | {s.signal_type} | {s.bot_name} | {s.description} |")
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def write_segments(overview: UserOverview, output_dir: str) -> str:
    """Write heuristic segments to JSON for LLM consumption."""
    seg_dir = os.path.join(output_dir, "segments")
    os.makedirs(seg_dir, exist_ok=True)

    # Group segments by bot
    by_bot = defaultdict(list)
    for seg in overview.segments:
        by_bot[seg.bot_id].append(seg)

    for bot_id, segs in by_bot.items():
        bot_name = segs[0].bot_name
        safe_name = "".join(c if c.isalnum() or c in " _-" else "_" for c in bot_name).strip()
        path = os.path.join(seg_dir, f"{safe_name}.json")
        data = [
            {
                "bot_id": s.bot_id,
                "bot_name": s.bot_name,
                "start_idx": s.start_idx,
                "end_idx": s.end_idx,
                "signal_type": s.signal_type,
                "strength": s.strength,
                "description": s.description,
                "messages": s.messages,
            }
            for s in segs
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    return seg_dir


def write_temporal_data(overview: UserOverview, output_dir: str) -> str:
    """Write temporal analysis data for LLM consumption."""
    if not overview.temporal:
        return ""
    temporal_dir = os.path.join(output_dir, "temporal")
    os.makedirs(temporal_dir, exist_ok=True)

    # Write per-bot pause/restart context (only for deep/medium bots with interesting events)
    deep_medium_ids = {p.bot_id for p in overview.bot_profiles if p.depth_tier in ("deep", "medium")}
    for tl in overview.temporal.bot_timelines:
        if tl.bot_id not in deep_medium_ids:
            continue
        if not tl.pauses and not tl.restarts:
            continue

        safe_name = "".join(c if c.isalnum() or c in " _-" else "_" for c in tl.bot_name).strip()
        data = {
            "bot_name": tl.bot_name,
            "ending": {
                "status": tl.ending.ending_status,
                "days_since": tl.ending.days_since_last_interaction,
                "pace_at_end": tl.ending.pace_at_end,
                "last_messages": tl.ending.last_messages,
            },
            "pauses": [
                {
                    "pause_ts": p.pause_ts,
                    "return_ts": p.return_ts,
                    "gap_hours": p.gap_hours,
                    "pre_pause_messages": p.pre_pause_messages,
                    "post_return_messages": p.post_return_messages,
                    "bots_active_during": p.bots_active_during_pause[:5],
                }
                for p in tl.pauses
            ],
            "restarts": [
                {
                    "gap_hours": r.gap_hours,
                    "return_ts": r.return_ts,
                    "bots_during_gap": r.bots_used_during_gap[:5],
                    "msgs_during_gap": r.msgs_sent_during_gap,
                    "pre_gap_messages": r.pre_gap_messages,
                    "post_gap_messages": r.post_gap_messages,
                }
                for r in tl.restarts
            ],
        }
        path = os.path.join(temporal_dir, f"{safe_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    return temporal_dir


def run_preprocess(csv_path: str) -> tuple[UserOverview, str]:
    """Run full preprocessing pipeline. Returns (overview, output_dir)."""
    overview = build_overview(csv_path)

    user_id = overview.user_id
    output_dir = os.path.join(OUTPUT_DIR, user_id)

    json_path = write_overview_json(overview, output_dir)
    print(f"[preprocess] Written overview JSON: {json_path}")

    md_path = write_overview_md(overview, output_dir)
    print(f"[preprocess] Written overview MD: {md_path}")

    seg_dir = write_segments(overview, output_dir)
    print(f"[preprocess] Written segments: {seg_dir}")

    temporal_dir = write_temporal_data(overview, output_dir)
    if temporal_dir:
        print(f"[preprocess] Written temporal data: {temporal_dir}")

    return overview, output_dir


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <user_csv_path>")
        sys.exit(1)
    run_preprocess(sys.argv[1])
