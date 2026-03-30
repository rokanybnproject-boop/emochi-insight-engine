"""Configuration constants for the Emochi UX analysis pipeline."""

import os

# API
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANALYSIS_MODEL = "claude-sonnet-4-20250514"

# Token budgets (approximate)
MAX_TOKENS_PER_CALL = 150_000  # input content budget per API call
CHARS_PER_TOKEN = 4  # rough estimate
MAX_CONTENT_CHARS = MAX_TOKENS_PER_CALL * CHARS_PER_TOKEN

# Bot depth tiers
TIER_TRIAL = 5
TIER_SHORT = 20
TIER_MEDIUM = 100

# LLM analysis tiers (by estimated tokens)
LLM_TIER_A_MAX = 30_000   # full read
LLM_TIER_B_MAX = 100_000  # structured sampling
# above TIER_B_MAX -> Tier C (multi-pass)

# Heuristic signal detection
LENGTH_SPIKE_MULTIPLIER = 2.0  # user msg length > 2x running avg
SILENCE_GAP_HOURS = 24  # gap within a bot conversation
PACE_CHANGE_MULTIPLIER = 5.0  # response time > 5x running avg
SESSION_GAP_MINUTES = 30  # gap to split sessions
HEURISTIC_CONTEXT_WINDOW = 3  # messages before/after a signal

# Sampling parameters for LLM tiers
TIER_B_HEAD_PAIRS = 40  # message pairs from start
TIER_B_TAIL_PAIRS = 30  # message pairs from end
TIER_C_CHUNK_SIZE = 50  # messages per scan chunk
TIER_C_DEEP_HEAD = 30  # message pairs for deep pass
TIER_C_DEEP_TAIL = 30

# Parallelism
MAX_CONCURRENT_API_CALLS = 5  # max parallel API calls
BATCH_TIER_A_MAX_BOTS = 4  # max bots per batch Tier A call
BATCH_TIER_A_TOKEN_BUDGET = 80_000  # max combined tokens for a batch

# Output
OUTPUT_DIR = "output"

# ============================
# V2: Task-Driven Analysis
# ============================
DATA_DIR = "data"                    # default CSV input directory
ASSETS_DIR = "assets"                # asset library root
MAX_USERS_PER_TASK = 60             # hard limit for sampling
PLAN_GENERATION_MODEL = ANALYSIS_MODEL
TAG_EXTRACTION_MODEL = ANALYSIS_MODEL
DELIVERABLE_MAX_TOKENS = 8000       # for final deliverable generation
