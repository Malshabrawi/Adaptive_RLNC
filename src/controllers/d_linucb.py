"""Discounted LinUCB (D-LinUCB) controller (Russac et al., 2019) with prior-centered forgetting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.controllers.base import BaseController, select_from_ucb
from src.controllers.linucb import _prepare_prior


class DLinUCB(BaseController):
    """Exponentially discounted disjoint LinUCB for non-stationary environments."""

    name = "D-LinUCB"

    def __init__(
        self,
        n_arms: int,
        dim: int,
        lam: float,
        alpha: float,
        gamma: float,
        theta_prior: list[np.ndarray] | None = None,
        objective_mode: str = "scalarized",
        code_rates: np.ndarray | None = None,
        tau_rel: float = 0.90,
    ) -> None:
        self.n_arms = int(n_arms)
        self.dim = int(dim)
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.objective_mode = str(objective_mode)
        self.code_rates = None if code_rates is None else np.asarray(code_rates, dtype=np.float64).copy()
        self.tau_rel = float(tau_rel)

        self.theta_prior = _prepare_prior(theta_prior, self.n_arms, self.dim)
        self._eye = np.eye(self.dim, dtype=np.float64)
        self.V = np.repeat(self.lam * self._eye[None, :, :], self.n_arms, axis=0)
        self.V_tilde = np.repeat(self.lam * self._eye[None, :, :], self.n_arms, axis=0)
        self.b = self.lam * self.theta_prior.copy()

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Compute discounted UCB score for every arm given context x."""
        x_vec = np.asarray(x, dtype=np.float64)
        ucb = np.empty(self.n_arms, dtype=np.float64)
        for a in range(self.n_arms):
            theta_a = np.linalg.solve(self.V[a], self.b[a])
            v_a = np.linalg.solve(self.V[a], x_vec)
            s_sq = max(0.0, float(np.dot(v_a, self.V_tilde[a] @ v_a)))
            ucb[a] = float(np.dot(x_vec, theta_a)) + self.alpha * math.sqrt(s_sq)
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
        g = self.gamma
        g2 = g * g

        # Discount ALL arms toward their prior every round
        self.V = g * self.V + (1.0 - g) * self.lam * self._eye[None, :, :]
        self.V_tilde = g2 * self.V_tilde + (1.0 - g2) * self.lam * self._eye[None, :, :]
        self.b = g * self.b + (1.0 - g) * self.lam * self.theta_prior

        # Add new observation ONLY to the selected arm
        xx = np.outer(x_vec, x_vec)
        self.V[arm_idx] += xx
        self.V_tilde[arm_idx] += xx
        self.b[arm_idx] += float(reward) * x_vec

    def on_missing_feedback(self) -> None:
        """Apply wall-clock exponential discounting toward prior even when feedback is erased."""
        g = self.gamma
        g2 = g * g
        self.V = g * self.V + (1.0 - g) * self.lam * self._eye[None, :, :]
        self.V_tilde = g2 * self.V_tilde + (1.0 - g2) * self.lam * self._eye[None, :, :]
        self.b = g * self.b + (1.0 - g) * self.lam * self.theta_prior

    def get_diagnostics(self) -> dict[str, Any]:
        return {"gamma": self.gamma}
