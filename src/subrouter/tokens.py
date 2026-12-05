"""Offline token estimation.

The router and budget checks need a token count *before* a call is made. We use a
cheap character-based estimate instead of the token-counting API so routing stays
free, deterministic and offline. Real counts always come from the provider's usage
field after the call, and those are what the trace and cost totals use.
"""

from __future__ import annotations

import math

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token), never below 1."""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))
