"""Instantaneous Finite-Blocklength Oracle controller wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.controllers.base import BaseController
from src.oracle import FiniteBlocklengthOracle


class OracleController(BaseController):
    """Selects the exact Finite-Blocklength Oracle optimal arm at each round."""

    name = "Oracle"

    def __init__(self, oracle: FiniteBlocklengthOracle) -> None:
        self.oracle = oracle
        self._t = 0
        self._round_set_externally = False

    def on_round_start(self, t: int) -> None:
        self._t = int(t)
        self._round_set_externally = True

    def select(self, x: np.ndarray) -> int:
        return self.oracle.best_arm_at(self._t)

    def update(self, arm_idx: int, x: np.ndarray, reward: float) -> None:
        if not self._round_set_externally:
            self._t += 1
        self._round_set_externally = False

    def get_diagnostics(self) -> dict[str, Any]:
        return {}
