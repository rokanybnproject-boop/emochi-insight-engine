# Emochi Insight Engine

LLM-powered deep analysis pipeline for AI roleplay platform (Emochi) user conversations.

Combines heuristic signal detection with multi-tier LLM analysis to extract emotional patterns, relationship arcs, replay behavior, and temporal dynamics from user-AI chat logs.

## Architecture

```
User Chat CSV
    │
    ▼
STEP 1: Preprocess (preprocess.py)          ← no LLM, pure code
    │  • Group messages by (user, bot)
    │  • Heuristic signal detection (5 types)
    │  • Replay/reset detection & run segmentation
    │  • Temporal analysis (sessions, pauses, restarts)
    │  • Bot depth profiling (trial/short/medium/deep)
    ▼
STEP 2: LLM Deep Analysis (llm_analysis.py) ← Claude API
    │  • Tier A (≤30K tokens): full read, batch small bots
    │  • Tier B (30K–100K): structured sampling (head + tail + signals)
    │  • Tier C (>100K): two-pass (parallel chunk scan → deep analysis)
    │  • Replay bots: per-run breakdown (not head+tail)
    │  • Async parallel calls (max 5 concurrent)
    ▼
STEP 3: Synthesis
    │  • Abandoned bot pattern analysis
    │  • Ending & temporal cross-analysis
    │  • Cross-bot user portrait
    ▼
OUTPUT: analysis.md + overview.json + user tags
```

## Analysis Dimensions

| Dimension | What it captures |
|-----------|-----------------|
| Emotional Arc | Relationship evolution, turning points, satisfaction trajectory |
| Ending Patterns | HE (Happy Ending) / BE (Bad Ending) / OE (Open Ending) / Interrupted |
| Replay Behavior | Reset detection, exit types (immediate_reset / switch / pause / churn) |
| Temporal Dynamics | Session splits, pause events, restart motivations, cross-bot windows |
| User Needs | Core emotional needs (protection, understanding, challenge, escape, exploration) |
| Bot Selection | Role preferences, trial/retention patterns, discovery path |
| AI Quality Impact | How AI response quality affects user behavior & retention |
| Engagement Depth | Message length trends, session duration, investment signals |
| Cross-Bot Dynamics | Multi-character usage, role substitution, need compartmentalization |

## Heuristic Signals

Detected automatically during preprocessing (no LLM cost):

| Signal | Detection | Purpose |
|--------|-----------|---------|
| `length_spike` | User message >2x running avg + >200 chars | Emotional intensity peak |
| `silence_return` | ≥24h gap within conversation | Absence & return behavior |
| `pace_change` | Response time >5x running avg + >120s | Hesitation, deliberation |
| `caps_intensity` | >50% uppercase characters | Emotional intensity |
| `punctuation_burst` | ≥3 exclamation/question marks | Excitement/confusion |

These signals are passed to the LLM as "bookmarks" so it knows where to focus.

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"
```

### Input Format

CSV file with columns: `user_id`, `bot_id`, `bot_name`, `role` (user/assistant), `content`, `timestamp`, `msg_index`, `total_records_in_bot`

### Usage

```bash
# Full pipeline: preprocess + LLM analysis
python run_pipeline.py data/user_1.csv

# Step 1 only (free, no API calls)
python run_pipeline.py data/user_1.csv --preprocess-only

# Step 2 only (requires Step 1 output)
python run_pipeline.py data/user_1.csv --analyze-only

# Analyze specific bots only
python run_pipeline.py data/user_1.csv --bots "Bot Name A,Bot Name B"

# Only deep relationships (>100 messages)
python run_pipeline.py data/user_1.csv --deep-only
```

### V2: Task-Driven Analysis

For product-question-driven analysis with composable dimensions:

```bash
# Analyze with a business question
python run_task.py --task "分析高付费女性用户的角色偏好" --data ./data/

# With context
python run_task.py --task "评估军事类角色品类" --context "运营团队想增加军事题材供给"

# Resume from saved plan
python run_task.py --plan assets/tasks/my-task/plan.json
```

## Output Structure

```
output/{user_id}/
├── overview.json          # Quantitative profile
├── overview.md            # Human-readable summary
├── analysis.md            # Full LLM deep analysis report
├── bot_analyses_progress.json  # Per-bot analysis (resumable)
├── segments/              # Heuristic signal details
└── temporal/              # Timeline events
```

## Key Design Decisions

**Why per-user-per-bot?** Each (user, bot) pair is an independent relationship with its own arc. Mixing them confuses the LLM and destroys analysis quality.

**Why preprocess before LLM?** Code is better at counting, computing time deltas, and detecting patterns. LLM is better at qualitative interpretation. Preprocessing extracts structural signals so the LLM can focus on "why" instead of searching through thousands of messages.

**Why tier the conversations?** Token budget control + cost optimization. Tier B sampling and Tier C two-pass maintain analysis quality while drastically reducing token consumption.

**Why special-case replay bots?** Head+tail sampling mixes messages from different playthroughs, making the analysis nonsensical. Per-run breakdown preserves the independent story structure.

**Why progress files?** A heavy user analysis may require 15-20 API calls. Progress files enable resume-on-failure without re-running completed analyses.

## Project Structure

```
config.py                 # Tuning parameters (token budgets, thresholds, concurrency)
models.py                 # V1 data models (BotProfile, Segment, ReplayAnalysis, etc.)
models_v2.py              # V2 models (AnalysisPlan, UserTag, TaskResult)
preprocess.py             # Step 1: CSV parsing, signal detection, replay detection
llm_analysis.py           # Step 2: LLM orchestration, prompt building, async analysis
prompt_generator.py       # V2 composable prompt blocks per dimension × depth
task_parser.py            # V2 business task → analysis plan generation
deliverable_generator.py  # V2 cross-user synthesis → formatted deliverables
asset_library.py          # Persistent asset/tag storage across tasks
run_pipeline.py           # CLI entry point (V1)
run_task.py               # CLI entry point (V2 task-driven)
```

## License

MIT
