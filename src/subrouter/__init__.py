"""subrouter: a sub-prompt routing harness.

Flow: user prompt -> planner -> dependency graph of subtasks -> router ->
executor (subagents) -> verifier -> synthesizer -> final answer + trace.
"""

__version__ = "0.1.0"
