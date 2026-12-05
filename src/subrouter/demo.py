"""An offline, scripted demo scenario (fake backend, no API calls, no cost).

The prompt asks for four things about two invoices. The scripted "models" are set
up so that one run shows: decomposition into a dependency graph, parallel layers,
a finetuned stand-in chosen for extraction, a subagent (t2) that splits its own
task into two sub-prompts which are routed and run on their own, a verifier
rejection fixed by a retry with feedback (t2.2), a truncated reply retried with
more tokens and then escalated to a bigger model (t3), and synthesis.

The replies are written by hand, so this shows the harness's behaviour, not model
quality. ``subrouter run`` does the same flow against the real API.
"""

from __future__ import annotations

import json

from subrouter.backend import GenerationRequest, StopReason
from subrouter.fake_backend import FakeBackend, FakeReply
from subrouter.synthesizer import SYNTHESIS_SYSTEM_PROMPT

DEMO_PROMPT = """\
I have two invoices from Northwind Supplies.

Invoice NW-1042 (dated 2026-11-03): 12 ergonomic chairs at $189.50 each; 4 standing \
desks at $612.00 each. Payment terms: net 30, 2% discount if paid within 10 days.

Invoice NW-1077 (dated 2026-11-19): 30 monitor arms at $54.25 each; shipping $85.00. \
Payment terms: net 45.

Please (1) extract every line item exactly, (2) compute each invoice total and the \
combined total, (3) summarize the payment terms and which deadline comes first, and \
(4) draft a short email to our finance team with the totals and the deadlines."""

DEMO_PLAN = {
    "decompose": True,
    "reason": "Four separate asks; totals need the extracted items, the email needs totals and terms.",
    "subtasks": [
        {
            "id": "t1",
            "title": "Extract line items",
            "instruction": "Extract every line item from both invoices exactly: invoice id, item, quantity, unit price.",
            "task_type": "extraction",
            "difficulty": "medium",
            "exact_output": True,
            "needs_user_prompt": True,
            "depends_on": [],
        },
        {
            "id": "t2",
            "title": "Compute totals",
            "instruction": "Compute each invoice total and the combined total from the line items. Show the arithmetic.",
            "task_type": "math",
            "difficulty": "medium",
            "exact_output": True,
            "needs_user_prompt": False,
            "depends_on": ["t1"],
        },
        {
            "id": "t3",
            "title": "Summarize payment terms",
            "instruction": "Summarize both invoices' payment terms, give each due date, and say which deadline comes first.",
            "task_type": "summarization",
            "difficulty": "low",
            "exact_output": False,
            "needs_user_prompt": True,
            "depends_on": [],
        },
        {
            "id": "t4",
            "title": "Draft finance email",
            "instruction": "Draft a short email to the finance team with the invoice totals and the payment deadlines.",
            "task_type": "writing",
            "difficulty": "medium",
            "exact_output": False,
            "needs_user_prompt": False,
            "depends_on": ["t2", "t3"],
        },
    ],
}

_T1 = (
    "NW-1042: ergonomic chair x12 @ $189.50; standing desk x4 @ $612.00\n"
    "NW-1077: monitor arm x30 @ $54.25; shipping x1 @ $85.00"
)
_T2 = (
    "NW-1042: 12 x 189.50 = 2,274.00; 4 x 612.00 = 2,448.00; total $4,722.00\n"
    "NW-1077: 30 x 54.25 = 1,627.50; + 85.00 shipping; total $1,712.50\n"
    "Combined: $6,434.50"
)
_T3 = (
    "NW-1042: net 30, due 2026-12-03; 2% discount if paid by 2026-11-13.\n"
    "NW-1077: net 45, due 2027-01-03.\n"
    "First deadline: the NW-1042 early-payment discount on 2026-11-13."
)
_T4 = (
    "Subject: Northwind invoices NW-1042 and NW-1077\n\n"
    "Hi team, NW-1042 totals $4,722.00 (due 2026-12-03; 2% off if paid by 2026-11-13) and "
    "NW-1077 totals $1,712.50 (due 2027-01-03). Combined: $6,434.50."
)
_FINAL = (
    "Line items\n" + _T1 + "\n\nTotals\n" + _T2 + "\n\nPayment terms\n" + _T3 + "\n\nEmail draft\n" + _T4
)


_T2_SPLIT = [
    {
        "title": "Total for NW-1042",
        "instruction": "Compute the total of invoice NW-1042 from its line items: 12 chairs at $189.50 and 4 desks at $612.00.",
        "task_type": "math",
        "difficulty": "low",
        "exact_output": True,
        "needs_parent_context": False,
    },
    {
        "title": "Total for NW-1077",
        "instruction": "Compute the total of invoice NW-1077: 30 monitor arms at $54.25 plus $85.00 shipping.",
        "task_type": "math",
        "difficulty": "low",
        "exact_output": True,
        "needs_parent_context": False,
    },
]


def _answer(text: str, delay_s: float) -> FakeReply:
    return FakeReply(text=json.dumps({"answer": text}), delay_s=delay_s)


def _delegate(subprompts: list[dict[str, object]], delay_s: float) -> FakeReply:
    return FakeReply(text=json.dumps({"answer": "", "subprompts": subprompts}), delay_s=delay_s)


def _is_planner(request: GenerationRequest) -> bool:
    return "subtasks" in (request.output_schema or {}).get("properties", {})


def demo_backend() -> FakeBackend:
    truncated = FakeReply(text='{"answer": "NW-1042: net 30, due', stop_reason=StopReason.MAX_TOKENS, delay_s=0.15)
    return (
        FakeBackend()
        .on(matcher=_is_planner, replies=FakeReply(text=json.dumps(DEMO_PLAN), delay_s=0.2))
        .on(contains="Subtask t1:", replies=_answer(_T1, 0.3))
        # t2 splits its task into one sub-prompt per invoice, then writes the answer
        # from their results (the second t2 call).
        .on(contains="Subtask t2:", replies=[_delegate(_T2_SPLIT, 0.2), _answer(_T2, 0.3)])
        .on(contains="Subtask t2.1:", replies=_answer("12 x 189.50 = 2,274.00; 4 x 612.00 = 2,448.00; total $4,722.00", 0.25))
        # Verifier: an exact math answer without a number is rejected; the retry fixes it.
        .on(
            contains="Subtask t2.2:",
            replies=[_answer("See the invoice lines.", 0.15), _answer("30 x 54.25 = 1,627.50; + 85.00; total $1,712.50", 0.25)],
        )
        # Truncated twice on haiku (second try had double max_tokens) -> escalate to sonnet.
        .on(contains="Subtask t3:", model="haiku", replies=[truncated, truncated])
        .on(contains="Subtask t3:", model="sonnet", replies=_answer(_T3, 0.3))
        .on(contains="Subtask t4:", replies=_answer(_T4, 0.3))
        .on(matcher=lambda r: r.system == SYNTHESIS_SYSTEM_PROMPT, replies=FakeReply(text=_FINAL, delay_s=0.3))
    )


# -- an offline chat for `subrouter chat --fake` --------------------------------------


def fake_chat_backend() -> FakeBackend:
    """Scripted labeller and replies for a chat; measures nothing about real models."""

    def label_for(text: str) -> dict[str, object]:
        lowered = text.lower()
        if "prove" in lowered or "derive" in lowered:
            return {"task_type": "reasoning", "difficulty": "high", "exact_output": True}
        if "python" in lowered:
            return {"task_type": "code", "difficulty": "medium", "exact_output": True}
        if "translate" in lowered:
            return {"task_type": "writing", "difficulty": "low", "exact_output": False}
        return {"task_type": "general", "difficulty": "low", "exact_output": False}

    def respond(request: GenerationRequest) -> FakeReply:
        schema = request.output_schema or {}
        if "difficulty" in schema.get("properties", {}) and "subtasks" not in schema.get("properties", {}):
            return FakeReply(text=json.dumps(label_for(request.instruction)))
        latest = request.instruction.rsplit("\n\n", 1)[-1]
        return FakeReply(text=f"(fake reply from {request.model.name}) {latest[:60]}", delay_s=0.05)

    return FakeBackend(default=respond)
