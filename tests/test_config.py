"""Config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from subrouter.config import DEFAULT_CONFIG_PATH, ConfigError, Settings, load_settings
from subrouter.registry import ModelRegistry

BASE_CONFIG = """
task_types = ["general", "extraction", "code"]

[planner]
model = "small"
max_tokens = 1000
max_subtasks = 5
max_attempts = 2
timeout_s = 10

[executor]
max_concurrency = 2
call_timeout_s = 10
max_retries_per_model = 1
max_output_tokens = 100
max_output_tokens_cap = 200
budget_usd = 1.0
synthesis_reserve_usd = 0.1
max_total_calls = 10

[routing]
exact_output_min_tier = 1

[routing.min_tier_by_difficulty]
low = 1
medium = 1
high = 1

[[models]]
name = "small"
api_model = "claude-haiku-5-5"
tier = 1
latency_rank = 1
context_limit = 1000
pricing = { input_per_mtok = 1.0, output_per_mtok = 2.0 }
"""


def model_block(**fields: str | int) -> str:
    """A [[models]] entry with sensible defaults; fields override them."""
    values: dict[str, str | int] = {
        "name": '"extra"',
        "api_model": '"x"',
        "tier": 1,
        "latency_rank": 1,
        "context_limit": 5,
        "pricing": "{ input_per_mtok = 1.0, output_per_mtok = 1.0 }",
    }
    values.update(fields)
    body = "\n".join(f"{key} = {value}" for key, value in values.items())
    return f"\n[[models]]\n{body}\n"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_default_config_loads(settings: Settings, registry: ModelRegistry) -> None:
    assert DEFAULT_CONFIG_PATH.exists()
    assert "general" in settings.task_types
    assert {"haiku", "sonnet", "opus", "extract-ft"} <= {m.name for m in registry.all()}
    # Tiers must order small < medium < large.
    assert registry.get("haiku").tier < registry.get("sonnet").tier < registry.get("opus").tier


def test_default_standin_is_clearly_labelled(registry: ModelRegistry) -> None:
    standin = registry.get("extract-ft")
    assert standin.is_standin and standin.is_specialist
    assert standin.note and "Not a finetuned model" in standin.note
    assert standin.display_name.endswith("[STAND-IN]")
    assert registry.specialists_for("extraction") == (standin,)


def test_finetuned_model_is_addable_through_config_only(tmp_path: Path) -> None:
    """Requirement: a finetuned model must be addable without touching code."""
    config = BASE_CONFIG + model_block(
        name='"code-ft"',
        kind='"finetuned"',
        api_model='"my-org/code-model-v3"',
        provider='"my-provider"',
        context_limit=16000,
        specialties='["code"]',
    )
    registry = load_settings(write(tmp_path, config)).registry()
    code_ft = registry.get("code-ft")
    assert code_ft.kind == "finetuned"
    assert code_ft.provider == "my-provider"
    assert registry.specialists_for("code") == (code_ft,)
    assert registry.specialists_for("extraction") == ()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (model_block(name='"small"'), "duplicate model name"),
        (model_block(specialties='["poetry"]'), "unknown specialties"),
        (
            model_block(kind='"finetuned_standin"', specialties='["code"]'),
            "must have a 'note'",
        ),
        (model_block(kind='"finetuned"'), "needs specialties"),
        (model_block(tier=0), "tier"),
        (
            model_block(
                pricing="{ input_per_mtok = 1.0, output_per_mtok = 1.0, long_context_threshold = 10 }"
            ),
            "must be set together",
        ),
    ],
    ids=[
        "duplicate-name",
        "unknown-specialty",
        "unlabelled-standin",
        "finetuned-without-specialty",
        "bad-tier",
        "half-long-pricing",
    ],
)
def test_invalid_models_are_rejected(tmp_path: Path, extra: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings(write(tmp_path, BASE_CONFIG + extra))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"general", ', "", "general"),
        ('model = "small"', 'model = "nope"', "planner.model 'nope'"),
        ("high = 1", "high = 2", "strongest model has tier 1"),
        ("high = 1\n", "", "missing \\['high'\\]"),
        ("exact_output_min_tier = 1", 'objective = "vibes"', "objective"),
        (
            "[routing]\n",
            "[routing]\nmin_tier_by_task_type = { poetry = 1 }\n",
            "unknown task types \\['poetry'\\]",
        ),
        ("max_output_tokens_cap = 200", "max_output_tokens_cap = 50", "cap must be >="),
        ("synthesis_reserve_usd = 0.1", "synthesis_reserve_usd = 5.0", "smaller than budget_usd"),
    ],
    ids=[
        "no-general-type",
        "unknown-planner-model",
        "unreachable-tier",
        "missing-difficulty",
        "bad-objective",
        "unknown-task-type-floor",
        "cap-below-initial",
        "reserve-above-budget",
    ],
)
def test_invalid_settings_are_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert old in BASE_CONFIG
    with pytest.raises(ConfigError, match=message):
        load_settings(write(tmp_path, BASE_CONFIG.replace(old, new, 1)))


def test_unknown_field_is_rejected(tmp_path: Path) -> None:
    """A typo in a config key must fail loudly, not be silently ignored."""
    config = BASE_CONFIG.replace("context_limit = 1000", "context_limt = 1000")
    with pytest.raises(ConfigError, match="context_limt"):
        load_settings(write(tmp_path, config))


def test_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_settings(tmp_path / "nope.toml")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_settings(write(tmp_path, "task_types = [unclosed"))
