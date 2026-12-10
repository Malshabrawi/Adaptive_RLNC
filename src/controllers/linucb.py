"""Stationary disjoint LinUCB controller (Li et al., 2010) with optional prior warm-start."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.controllers.base import BaseController, select_from_ucb


def _prepare_prior(
    theta_prior: list[np.ndarray] | None,
    n_arms: int,
    dim: int,
) -> np.ndarray:
    if theta_prior is None:
        return np.zeros((n_arms, dim), dtype=np.float64)
    if len(theta_prior) != n_arms:
        raise ValueError(f"Expected {n_arms} prior vectors, got {len(theta_prior)}.")
    arr = np.vstack([np.asarray(v, dtype=np.float64).reshape(dim) for v in theta_prior])
    return arr.copy()


class LinUCB(BaseController):
    """Disjoint linear upper confidence bound contextual bandit."""

    name = "LinUCB"

    def __init__(
        self,
        n_arms: int,
        dim: int,
        lam: float,
        alpha: float,
        theta_prior: list[np.ndarray] | None = None,
        objective_mode: str = "scalarized",
        code_rates: np.ndarray | None = None,
        tau_rel: float = 0.90,
    ) -> None:
        self.n_arms = int(n_arms)
        self.dim = int(dim)
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.objective_mode = str(objective_mode)
        self.code_rates = None if code_rates is None else np.asarray(code_rates, dtype=np.float64).copy()
        self.tau_rel = float(tau_rel)

        self.theta_prior = _prepare_prior(theta_prior, self.n_arms, self.dim)
        self.V = np.repeat(
            self.lam * np.eye(self.dim, dtype=np.float64)[None, :, :],
            self.n_arms,
            axis=0,
        )
        self.b = self.lam * self.theta_prior.copy()

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Compute UCB score for every arm given context x."""
        x_vec = np.asarray(x, dtype=np.float64)
        ucb = np.empty(self.n_arms, dtype=np.float64)
        for a in range(self.n_arms):
            theta_a = np.linalg.solve(self.V[a], self.b[a])
            v_a = np.linalg.solve(self.V[a], x_vec)
            var = max(0.0, float(np.dot(x_vec, v_a)))
            ucb[a] = float(np.dot(x_vec, theta_a)) + self.alpha * math.sqrt(var)
        return ucb

    def select(self, x: np.ndarray) -> int:
        return select_from_ucb(
            self.scores(x),
            mode=self.objective_mode,
            code_rates=self.code_rates,
            tau_rel=self.tau_rel,
        )

    def update(self, arm_idx: int, x: np.ndarray, reward: float) -> None:
        x_vec = np.asarray(x, dtype=np.float64)
        self.V[arm_idx] += np.outer(x_vec, x_vec)
        self.b[arm_idx] += float(reward) * x_vec

    def get_diagnostics(self) -> dict[str, Any]:
        return {}
