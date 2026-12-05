"""Load and validate the harness configuration from a TOML file.

All policy-like knobs (models, task types, and in later stages routing rules and
limits) live in configuration, never inside the executor. Loading fails loudly with
a readable message instead of letting a bad config produce strange routing.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from subrouter.plan import DIFFICULTIES, Difficulty
from subrouter.registry import ModelRegistry, ModelSpec

# src/subrouter/config.py -> project root is two levels above the package dir.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.toml"


class ConfigError(ValueError):
    """The configuration file is missing, unreadable or invalid."""


class PlannerConfig(BaseModel):
    """How plans are produced and how big they may be."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, description="Registry name of the model that writes plans.")
    max_tokens: int = Field(gt=0)
    max_subtasks: int = Field(ge=1, description="Plans with more subtasks are rejected.")
    max_attempts: int = Field(ge=1, description="Total planner calls before falling back.")
    timeout_s: float = Field(gt=0)


class RoutingPolicy(BaseModel):
    """The router's rules. See the [routing] section of config/default.toml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    objective: Literal["cost", "latency"] = "cost"
    min_tier_by_difficulty: dict[Difficulty, int]
    min_tier_by_task_type: dict[str, int] = Field(default_factory=dict)
    exact_output_min_tier: int = Field(default=1, ge=1)
    prefer_specialists: bool = True
    specialist_tier_credit: int = Field(default=1, ge=0)
    context_headroom: float = Field(default=0.9, gt=0, le=1)
    expected_output_tokens: int = Field(default=1000, gt=0)

    @model_validator(mode="after")
    def _all_difficulties(self) -> RoutingPolicy:
        missing = [d for d in DIFFICULTIES if d not in self.min_tier_by_difficulty]
        if missing:
            raise ValueError(f"min_tier_by_difficulty is missing {missing}")
        return self

    def tier_floors(self) -> dict[str, int]:
        """Every tier value the policy can demand, by name (for config checks)."""
        floors = {f"min_tier_by_difficulty.{k}": v for k, v in self.min_tier_by_difficulty.items()}
        floors.update({f"min_tier_by_task_type.{k}": v for k, v in self.min_tier_by_task_type.items()})
        floors["exact_output_min_tier"] = self.exact_output_min_tier
        return floors


class ExecutorConfig(BaseModel):
    """Limits for running subtasks. See the [executor] section of config/default.toml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_concurrency: int = Field(ge=1, description="Model calls in flight at once.")
    call_timeout_s: float = Field(gt=0)
    max_retries_per_model: int = Field(ge=0, description="Same-model retries before escalating.")
    max_output_tokens: int = Field(gt=0, description="max_tokens of a subagent's first call.")
    max_output_tokens_cap: int = Field(gt=0, description="Ceiling when a truncated reply is retried.")
    budget_usd: float = Field(gt=0, description="Spending limit for one run.")
    synthesis_reserve_usd: float = Field(ge=0, description="Kept back for the final synthesis call.")
    max_total_calls: int = Field(ge=1, description="Every model call in a run counts.")
    max_depth: int = Field(
        default=2,
        ge=1,
        description="1 = planner subtasks only; 2 = their subagents may create one level of sub-prompts.",
    )
    max_subprompts: int = Field(default=4, ge=2, description="Sub-prompts one subagent may create.")
    delegation: Literal["when_useful", "prefer"] = Field(
        default="when_useful",
        description="How strongly subagents are asked to split work into sub-prompts.",
    )

    @model_validator(mode="after")
    def _consistent(self) -> ExecutorConfig:
        if self.max_output_tokens_cap < self.max_output_tokens:
            raise ValueError("max_output_tokens_cap must be >= max_output_tokens")
        if self.synthesis_reserve_usd >= self.budget_usd:
            raise ValueError("synthesis_reserve_usd must be smaller than budget_usd")
        return self


class SessionConfig(BaseModel):
    """Inter-prompt routing (multi-turn chat). See the [session] section of the config."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    labeller_model: str | None = Field(
        default=None, description="Registry model that labels each turn (default: planner.model)."
    )
    horizon_turns: int = Field(
        default=3, ge=1, description="Turns (this one included) over which a switch must pay off."
    )


class Settings(BaseModel):
    """The validated contents of a config file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_types: tuple[str, ...] = Field(min_length=1)
    models: tuple[ModelSpec, ...] = Field(min_length=1)
    planner: PlannerConfig
    routing: RoutingPolicy
    executor: ExecutorConfig
    session: SessionConfig = Field(default_factory=SessionConfig)

    @model_validator(mode="after")
    def _cross_checks(self) -> Settings:
        if len(set(self.task_types)) != len(self.task_types):
            raise ValueError("task_types contains duplicates")
        if "general" not in self.task_types:
            raise ValueError("task_types must include 'general' (the fallback type)")

        seen: set[str] = set()
        for model in self.models:
            if model.name in seen:
                raise ValueError(f"duplicate model name: {model.name!r}")
            seen.add(model.name)
            unknown = set(model.specialties) - set(self.task_types)
            if unknown:
                raise ValueError(
                    f"model {model.name!r} lists unknown specialties {sorted(unknown)}; "
                    f"add them to task_types first"
                )
        if self.planner.model not in seen:
            raise ValueError(f"planner.model {self.planner.model!r} is not in the model registry")
        if self.session.labeller_model is not None and self.session.labeller_model not in seen:
            raise ValueError(
                f"session.labeller_model {self.session.labeller_model!r} is not in the model registry"
            )

        unknown_types = set(self.routing.min_tier_by_task_type) - set(self.task_types)
        if unknown_types:
            raise ValueError(f"routing.min_tier_by_task_type has unknown task types {sorted(unknown_types)}")
        top_tier = max(m.tier for m in self.models)
        for name, tier in self.routing.tier_floors().items():
            if tier > top_tier:
                raise ValueError(
                    f"routing.{name} = {tier} but the strongest model has tier {top_tier}; "
                    "no model could ever satisfy it"
                )
        return self

    def registry(self) -> ModelRegistry:
        return ModelRegistry(self.models)


def load_settings(path: Path | None = None) -> Settings:
    """Read and validate a config file (the project default when ``path`` is None)."""
    config_path = path or DEFAULT_CONFIG_PATH
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config file {config_path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"config file {config_path} is not valid TOML: {exc}") from exc
    try:
        return Settings.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid config file {config_path}:\n{exc}") from exc
