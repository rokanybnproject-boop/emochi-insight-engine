"""Data models for the Emochi UX analysis pipeline."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BotProfile:
    bot_id: str
    bot_name: str
    msg_count: int  # messages in CSV
    total_records: int  # total_records_in_bot (actual)
    user_msg_count: int
    asst_msg_count: int
    first_ts: str
    last_ts: str
    total_user_chars: int
    total_asst_chars: int
    depth_tier: str  # trial / short / medium / deep
    is_truncated: bool
    estimated_tokens: int = 0
    heuristic_flags: list[str] = field(default_factory=list)
    replay: Optional['ReplayAnalysis'] = None


@dataclass
class Segment:
    """A flagged segment of conversation for LLM analysis."""
    bot_id: str
    bot_name: str
    start_idx: int  # msg_index start
    end_idx: int  # msg_index end
    signal_type: str  # length_spike, silence_return, pace_change, etc.
    strength: float  # 0-1
    description: str  # human-readable note
    messages: list[dict] = field(default_factory=list)  # the actual messages


@dataclass
class SilenceGap:
    start_date: str
    end_date: str
    hours: float


@dataclass
class DailyStats:
    date: str
    msg_count: int
    user_msg_count: int
    bot_count: int
    avg_user_msg_len: float


@dataclass
class UsagePatterns:
    daily_stats: list[DailyStats]
    silence_gaps: list[SilenceGap]  # gaps > 24h in overall usage
    total_sessions: int
    avg_session_length_mins: float
    avg_msgs_per_session: float


@dataclass
class ReplayRun:
    """A single playthrough of a bot scenario (between opening message resets)."""
    run_idx: int
    start_msg_pos: int  # position in the bot's message list (0-indexed)
    end_msg_pos: int
    msg_count: int
    user_msg_count: int
    start_ts: str
    end_ts: str
    duration_mins: float
    # Context for LLM analysis
    first_user_msg: str = ""  # first thing user says in this run
    last_messages: list[dict] = field(default_factory=list)  # last 5 messages
    first_messages: list[dict] = field(default_factory=list)  # first 5 messages (including AI opening)
    # Inter-run behavior: what happened AFTER this run ended?
    gap_to_next_run_mins: float = 0  # time until next run starts (0 if last run)
    exit_type: str = ""  # "immediate_reset" / "switch_to_other" / "pause" / "churn" / "last_run"
    bots_between_runs: list[str] = field(default_factory=list)  # bots used between this run and next
    msgs_between_runs: int = 0  # user msgs sent to other bots between runs


@dataclass
class ReplayAnalysis:
    """Replay detection results for a bot."""
    is_replay: bool
    run_count: int
    runs: list[ReplayRun]
    avg_run_length: float = 0
    shortest_run: int = 0
    longest_run: int = 0
    # Behavioral signals
    runs_getting_longer: bool = False  # user investing more each time?
    runs_getting_shorter: bool = False  # user giving up faster?
    # Exit type distribution
    immediate_reset_count: int = 0  # reset within 30 min, same bot
    switch_count: int = 0  # went to other bots before coming back
    pause_count: int = 0  # >24h gap then came back
    churn_count: int = 0  # >72h gap or last run


@dataclass
class BotSession:
    """A continuous session within a single bot conversation."""
    session_idx: int
    start_ts: str
    end_ts: str
    msg_count: int
    user_msg_count: int
    duration_mins: float


@dataclass
class PauseEvent:
    """User stopped interacting with a bot (gap > threshold)."""
    bot_id: str
    bot_name: str
    pause_ts: str  # last message timestamp before pause
    return_ts: str  # first message timestamp after return (empty if never returned)
    gap_hours: float
    returned: bool
    # Context: last 5 messages before pause (to understand WHY they stopped)
    pre_pause_messages: list[dict] = field(default_factory=list)
    # Context: first 5 messages after return (to understand what brought them back)
    post_return_messages: list[dict] = field(default_factory=list)
    # What bots were active DURING this pause?
    bots_active_during_pause: list[str] = field(default_factory=list)


@dataclass
class BotEnding:
    """How a bot relationship ended (or its current state)."""
    bot_id: str
    bot_name: str
    ending_status: str  # "active", "paused", "ended"
    # Raw data for LLM to classify as HE/BE/Open
    last_messages: list[dict] = field(default_factory=list)  # last 10 messages
    days_since_last_interaction: int = 0
    total_sessions: int = 0
    # Behavioral signals around ending
    last_session_msg_count: int = 0
    last_user_msg_length: int = 0
    pace_at_end: str = ""  # "accelerating", "decelerating", "stable"
    # Was this bot ever restarted?
    restart_count: int = 0


@dataclass
class RestartEvent:
    """User returns to a bot after a significant gap."""
    bot_id: str
    bot_name: str
    gap_hours: float
    return_ts: str
    # What was the user doing during the gap?
    bots_used_during_gap: list[str] = field(default_factory=list)
    msgs_sent_during_gap: int = 0
    # Context around restart
    pre_gap_messages: list[dict] = field(default_factory=list)
    post_gap_messages: list[dict] = field(default_factory=list)


@dataclass
class CrossBotWindow:
    """A weekly window showing which bots were concurrently active."""
    week_start: str  # Monday date
    week_end: str
    active_bots: list[str]  # bot names
    total_msgs: int
    dominant_bot: str  # most messages this week
    dominant_msgs: int
    new_bots_this_week: list[str] = field(default_factory=list)
    dropped_bots_this_week: list[str] = field(default_factory=list)


@dataclass
class BotTimeline:
    """Complete temporal profile for a single bot."""
    bot_id: str
    bot_name: str
    sessions: list[BotSession]
    pauses: list[PauseEvent]
    ending: BotEnding
    restarts: list[RestartEvent]


@dataclass
class TemporalAnalysis:
    """All temporal analysis data."""
    bot_timelines: list[BotTimeline]
    cross_bot_windows: list[CrossBotWindow]
    # Summary stats
    total_endings: int = 0
    active_bots: int = 0
    paused_bots: int = 0
    ended_bots: int = 0
    total_restarts: int = 0
    avg_gap_before_restart_hours: float = 0


@dataclass
class UserOverview:
    user_id: str
    total_msgs: int
    user_msgs: int
    asst_msgs: int
    active_days: int
    first_active: str
    last_active: str
    total_bots: int
    trial_count: int  # <=5 msgs
    short_count: int  # 6-20
    medium_count: int  # 21-100
    deep_count: int  # >100
    bot_profiles: list[BotProfile]
    usage_patterns: UsagePatterns
    segments: list[Segment] = field(default_factory=list)
    temporal: Optional[TemporalAnalysis] = None
