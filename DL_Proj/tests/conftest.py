"""Shared pytest configuration: seed determinism for the suite."""

from __future__ import annotations

import pytest

from project4 import seeding


@pytest.fixture(autouse=True)
def _seed_test(seed: int = 0) -> None:
    seeding.seed_everything(seed)
