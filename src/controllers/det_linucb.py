"""Detection-based LinUCB (dLinUCB) controller (Wu et al., 2018) with optional prior warm-start."""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from src.controllers.base import BaseController, select_from_ucb
from src.controllers.linucb import _prepare_prior


class DetLinUCB(BaseController):
    """Error-monitoring change-point resetting disjoint LinUCB."""

    name = "dLinUCB"

    def __init__(
        self,
        n_arms: int,
        dim: int,
        lam: float,
        alpha: float,
        tau: int,
        alpha_det: float,
        eps0: float,
        delta_b: float,
        theta_prior: list[np.ndarray] | None = None,
        reset_to_prior: bool = False,
        objective_mode: str = "scalarized",
        code_rates: np.ndarray | None = None,
        tau_rel: float = 0.90,
    ) -> None:
        self.n_arms = int(n_arms)
        self.dim = int(dim)
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.tau = int(tau)
        self.alpha_det = float(alpha_det)
        self.eps0 = float(eps0)
        self.delta_b = float(delta_b)
        self.reset_to_prior = bool(reset_to_prior)
        self.objective_mode = str(objective_mode)
        self.code_rates = None if code_rates is None else np.asarray(code_rates, dtype=np.float64).copy()
        self.tau_rel = float(tau_rel)

        self.theta_prior = _prepare_prior(theta_prior, self.n_arms, self.dim)
        self._eye = np.eye(self.dim, dtype=np.float64)
        self.V = np.repeat(self.lam * self._eye[None, :, :], self.n_arms, axis=0)
        self.b = self.lam * self.theta_prior.copy()
        self.W: list[deque[int]] = [deque(maxlen=self.tau) for _ in range(self.n_arms)]
        self.reset_events: list[tuple[int, int]] = []
        self._t = 0
        self._round_set_externally = False

    def on_round_start(self, t: int) -> None:
        self._t = int(t)
        self._round_set_externally = True

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Compute UCB score for every arm (identical to stationary LinUCB)."""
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
        r = float(reward)

        # 1. Pre-update prediction residual
        theta_a = np.linalg.solve(self.V[arm_idx], self.b[arm_idx])
        v_a = np.linalg.solve(self.V[arm_idx], x_vec)
        var = max(0.0, float(np.dot(x_vec, v_a)))
        threshold = self.alpha_det * math.sqrt(var) + self.eps0
        xi = 1 if abs(r - float(np.dot(x_vec, theta_a))) > threshold else 0

        # 2. Append indicator to sliding window
        win = self.W[arm_idx]
        win.append(xi)

        # 3. Reset arm if badness rate exceeds delta_b
        if len(win) == self.tau and (sum(win) / float(self.tau)) > self.delta_b:
            self.V[arm_idx] = self.lam * self._eye.copy()
            if self.reset_to_prior:
                self.b[arm_idx] = self.lam * self.theta_prior[arm_idx].copy()
            else:
                self.b[arm_idx] = np.zeros(self.dim, dtype=np.float64)
            win.clear()
            self.reset_events.append((self._t, int(arm_idx)))

        # 4. Incorporate current observation into arm model
        self.V[arm_idx] += np.outer(x_vec, x_vec)
        self.b[arm_idx] += r * x_vec

        if not self._round_set_externally:
            self._t += 1
        self._round_set_externally = False

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "reset_events": list(self.reset_events),
            "n_resets": len(self.reset_events),
        }
