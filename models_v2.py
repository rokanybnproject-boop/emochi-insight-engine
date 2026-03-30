"""V2 Data Models for the Task-Driven Insight Engine.

Adds: AnalysisPlan, AnalysisDimension, UserTag, TaskInsight, etc.
Preserves: all models.py dataclasses unchanged.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ============================
# Analysis Dimensions
# ============================

class DepthLevel(str, Enum):
    DEEP = "deep"      # Full V1-quality analysis block
    MEDIUM = "medium"   # Condensed 1-2 sentence instruction
    LIGHT = "light"    # Tag-only (one-line output)
    SKIP = "skip"      # Omitted entirely


@dataclass
class AnalysisDimension:
    """A single analysis dimension with configurable depth."""
    name: str                    # e.g., "emotional_arc"
    depth: DepthLevel
    description: str             # human-readable
    prompt_focus: str            # key instruction text for prompt injection
    excluded_sub_areas: list[str] = field(default_factory=list)


# Predefined dimension catalog — the "menu" of what we can analyze
DIMENSION_CATALOG: dict[str, AnalysisDimension] = {
    "emotional_arc": AnalysisDimension(
        name="emotional_arc", depth=DepthLevel.DEEP,
        description="关系弧线、情感转折点、用户满意度变化",
        prompt_focus="关系弧线、情感转折点、用户满意度变化",
    ),
    "ending_patterns": AnalysisDimension(
        name="ending_patterns", depth=DepthLevel.DEEP,
        description="结局类型(HE/BE/OE)、结局后行为、结局对留存的影响",
        prompt_focus="结局分类(HE/BE/OE/Interrupted)、结局后行为、结局与留存关系",
    ),
    "replay_behavior": AnalysisDimension(
        name="replay_behavior", depth=DepthLevel.MEDIUM,
        description="重玩/重置行为模式、退出类型、跨轮策略演化",
        prompt_focus="重玩行为模式、退出类型分布(立即重置/转角色/暂停/流失)、跨轮策略演化",
    ),
    "temporal_dynamics": AnalysisDimension(
        name="temporal_dynamics", depth=DepthLevel.MEDIUM,
        description="停聊/复访时间线、跨角色切换、会话模式",
        prompt_focus="停聊原因、复访动机、跨角色时间交叉、会话节奏变化",
    ),
    "user_needs": AnalysisDimension(
        name="user_needs", depth=DepthLevel.DEEP,
        description="用户核心情感需求、不同角色满足的不同需求",
        prompt_focus="用户核心情感需求图谱、不同角色满足的不同需求层次",
    ),
    "bot_selection": AnalysisDimension(
        name="bot_selection", depth=DepthLevel.LIGHT,
        description="角色选择策略、试探/放弃模式、入坑路径",
        prompt_focus="角色选择偏好、试探后留下vs放弃的决定因素、入坑路径",
    ),
    "ai_quality": AnalysisDimension(
        name="ai_quality", depth=DepthLevel.MEDIUM,
        description="AI回应质量对用户行为的影响、失当模式",
        prompt_focus="AI回应质量、AI失当模式分类、失当导致的用户行为变化",
    ),
    "engagement_depth": AnalysisDimension(
        name="engagement_depth", depth=DepthLevel.LIGHT,
        description="消息长度模式、会话时长、投入度信号",
        prompt_focus="消息长度变化趋势、会话时长模式、用户投入度信号",
    ),
    "cross_bot_dynamics": AnalysisDimension(
        name="cross_bot_dynamics", depth=DepthLevel.MEDIUM,
        description="多角色并行使用、角色替代、需求分工",
        prompt_focus="多角色并行使用模式、角色替代现象、情感需求在角色间的分工与转移",
    ),
}


def get_default_dimensions() -> dict[str, AnalysisDimension]:
    """Return a copy of the default dimension catalog."""
    import copy
    return copy.deepcopy(DIMENSION_CATALOG)


# ============================
# Sampling Strategy
# ============================

@dataclass
class ComparisonGroup:
    """A group of users selected for comparison."""
    name: str                    # e.g., "heavy_replayers"
    description: str             # why this group
    criteria: str                # selection criteria
    count: int                   # target user count
    user_ids: list[str] = field(default_factory=list)  # resolved user IDs


@dataclass
class SamplingStrategy:
    """How to select users for this analysis task."""
    total_users: int                          # max 60
    groups: list[ComparisonGroup]
    rationale: str                            # why this sampling approach


# ============================
# Deliverable Spec
# ============================

@dataclass
class DeliverableSpec:
    """What the final output should look like."""
    format: str                               # persona_cards, strategy_doc, comparison_report, insight_list, custom
    title: str
    sections: list[str]                       # expected sections
    traceability: bool = True                 # every conclusion traced to user cases
    signal_strength: bool = True              # distinguish strong vs weak signals
    language: str = "zh"


# ============================
# Analysis Plan
# ============================

@dataclass
class AnalysisPlan:
    """The complete plan generated from a business task."""
    task_id: str
    task_description: str
    task_context: str
    sampling: SamplingStrategy
    dimensions: dict[str, AnalysisDimension]
    deliverable: DeliverableSpec
    estimated_api_calls: int = 0
    estimated_cost_usd: float = 0.0
    created_at: str = ""
    status: str = "draft"  # draft → approved → running → completed


# ============================
# User Tags (persistent)
# ============================

@dataclass
class UserTag:
    """A single tag assigned to a user from analysis."""
    tag: str                                  # e.g., "replay_seeker"
    category: str                             # behavior_pattern, emotional_need, engagement_type, content_preference
    value: str = ""                           # optional value (e.g., "military" for content_preference)
    confidence: float = 0.8                   # 0.0-1.0
    source_task_id: str = ""
    source_evidence: list[str] = field(default_factory=list)
    timestamp: str = ""
    depth: str = "medium"                     # analysis depth when generated


@dataclass
class UserTagStore:
    """All tags for a single user."""
    user_id: str
    tags: list[UserTag] = field(default_factory=list)
    last_analyzed: str = ""
    analysis_count: int = 0


# ============================
# Task Insights
# ============================

@dataclass
class TaskInsight:
    """A single insight from a task analysis."""
    insight: str
    signal_strength: str = "moderate"         # strong / moderate / weak
    supporting_users: list[str] = field(default_factory=list)
    contradicting_users: list[str] = field(default_factory=list)
    related_dimensions: list[str] = field(default_factory=list)
    actionable: bool = False
    action_suggestion: str = ""


@dataclass
class TaskResult:
    """Complete result of a task execution."""
    task_id: str
    plan: Optional[AnalysisPlan] = None
    insights: list[TaskInsight] = field(default_factory=list)
    deliverable_path: str = ""
    user_tags_generated: dict[str, list] = field(default_factory=dict)  # user_id -> tags
    per_user_summaries: dict[str, str] = field(default_factory=dict)    # user_id -> synthesis text
    execution_stats: dict = field(default_factory=dict)
    created_at: str = ""
