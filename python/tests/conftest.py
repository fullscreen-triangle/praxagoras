"""Pytest configuration and fixtures."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Provide a seeded random generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def small_oscillator_count() -> int:
    """Small oscillator count for fast tests."""
    return 10


@pytest.fixture
def medium_oscillator_count() -> int:
    """Medium oscillator count for integration tests."""
    return 100

