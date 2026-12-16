"""Interruptible simulator tasks with model-independent streaming control."""

# A complete pick, carry and release can exceed 256 tokens with literal poses.
# The line interpreter independently bounds command count and total characters.
MAX_COMPLETION_TOKENS = 512
