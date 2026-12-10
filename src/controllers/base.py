"""Abstract base interface and shared action-selection logic for RLNC controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from src.config import VALID_OBJECTIVE_MODES


def select_from_ucb(
    ucb_scores: np.ndarray,
    mode: str = "scalarized",
    code_rates: np.ndarray | None = None,
    tau_rel: float = 0.90,
) -> int:
    """Select an arm index from per-arm UCB scores according to objective mode.

    Assumes actions are sorted in ascending order of redundancy so lower indices
    correspond to strictly higher code rates R_a = K / (K + a).
    """
    if mode not in VALID_OBJECTIVE_MODES:
        raise ValueError(f"Unsupported objective mode: '{mode}'.")

    ucb = np.asarray(ucb_scores, dtype=np.float64)
    if mode in ("scalarized", "direct_goodput"):
        return int(np.argmax(ucb))
    if mode == "qos_constrained":
        feasible = np.flatnonzero(ucb >= float(tau_rel))
        if feasible.size > 0:
            return int(feasible[0])
        return int(np.argmax(ucb))
    # decoupled_goodput
    if code_rates is None:
        raise ValueError("code_rates must be provided when mode='decoupled_goodput'.")
    rates = np.asarray(code_rates, dtype=np.float64)
    scores = np.clip(ucb, 0.0, 1.0) * rates
    return int(np.argmax(scores))


class BaseController(ABC):
    """Common interface for all online, offline, and oracle controllers."""

    name: str = "BaseController"

    def on_round_start(self, t: int) -> None:
        """Optional hook called at the start of 0-indexed round t."""

    @abstractmethod
    def select(self, x: np.ndarray) -> int:
        """Select an arm index in {0, ..., n_arms - 1} given context x_t."""

    @abstractmethod
    def update(self, arm_idx: int, x: np.ndarray, reward: float) -> None:
        """Update controller state after observing reward for arm_idx."""

    def on_missing_feedback(self) -> None:
        """Optional hook called when per-generation feedback is erased on the reverse link."""

    def get_diagnostics(self) -> dict[str, Any]:
        """Return optional controller-specific diagnostics."""
        return {}
