"""The single LIBERO handoff case. Importing the CLI must not load a simulator."""

from ...runtime import EFFORT as EFFORT
from ...runtime import LUNA as LUNA

KEY = "handoff"
QUESTION = "你拿到了吗？"
USER_FILES = ("zh/juice.wav", "zh/milk.wav")
PLANNER_LIMIT = 14  # Includes prefill, prefetch, observations and repair.
REVIEW_LIMIT = 9  # Includes continuous sampling. Reserve three for result checks.
PATROL_LIMIT = 4  # Leave room for focused grip and approach reviews.
REPAIR_LIMIT = 2  # Per incident, including provisional plans.
REPLY_LIMIT = 6
