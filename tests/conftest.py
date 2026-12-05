"""Shared test fixtures."""

from __future__ import annotations

import pytest

from subrouter.config import Settings, load_settings
from subrouter.registry import ModelRegistry


@pytest.fixture(scope="session")
def settings() -> Settings:
    return load_settings()


@pytest.fixture(scope="session")
def registry(settings: Settings) -> ModelRegistry:
    return settings.registry()
