"""Offline-trained, deployment-frozen tabular UCB1 reference controller."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.config import OfflineUCB1Config, VALID_OBJECTIVE_MODES
from src.controllers.base import BaseController, select_from_ucb
from src.rlnc import RLNCModel


def train_offline_ucb1_policy(
    rlnc: RLNCModel,
    cfg: OfflineUCB1Config,
    objective_mode: str = "scalarized",
    tau_rel: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Train tabular UCB1 over uniform erasure-rate bins on an i.i.d. RLNC channel."""
    if objective_mode not in VALID_OBJECTIVE_MODES:
        raise ValueError(f"Unsupported objective_mode: '{objective_mode}'.")

    p_lo, p_hi = cfg.p_range
    edges = np.linspace(p_lo, p_hi, cfg.n_bins + 1, dtype=np.float64)
    n_arms = rlnc.n_actions
    code_rates = rlnc.K / (rlnc.K + rlnc.actions.astype(np.float64))

    frozen_policy = np.empty(cfg.n_bins, dtype=np.int64)
    rng = np.random.default_rng(cfg.train_seed)

    for b in range(cfg.n_bins):
        low = float(edges[b])
        high = float(edges[b + 1])
        counts = np.zeros(n_arms, dtype=np.int64)
        reward_sums = np.zeros(n_arms, dtype=np.float64)

        for step in range(1, cfg.episodes_per_bin + 1):
            if step <= n_arms:
                arm = step - 1
            else:
                means = reward_sums / counts
                ucb = means + cfg.ucb_c * np.sqrt(math.log(float(step)) / counts)
                arm = select_from_ucb(
                    ucb,
                    mode=objective_mode,
                    code_rates=code_rates,
                    tau_rel=tau_rel,
                )

            p_sample = float(rng.uniform(low, high))
            action = rlnc.action_value(arm)
            N = rlnc.K + action
            surviving = int(rng.binomial(N, 1.0 - p_sample))
            success = rlnc.sample_decode(surviving, rng)
            if objective_mode == "scalarized":
                r = rlnc.reward(success, action)
            elif objective_mode == "direct_goodput":
                r = rlnc.goodput(success, action)
            else:
                r = float(success)

            counts[arm] += 1
            reward_sums[arm] += r

        mean_vals = reward_sums / np.maximum(counts, 1)
        if objective_mode in ("scalarized", "direct_goodput"):
            frozen_policy[b] = int(np.argmax(mean_vals))
        elif objective_mode == "qos_constrained":
            feasible = np.flatnonzero(mean_vals >= tau_rel)
            if feasible.size > 0:
                frozen_policy[b] = int(feasible[0])
            else:
                frozen_policy[b] = int(np.argmax(mean_vals))
        else:  # decoupled_goodput
            frozen_policy[b] = int(np.argmax(mean_vals * code_rates))

    edges.setflags(write=False)
    frozen_policy.setflags(write=False)
    return edges, frozen_policy


class OfflineFrozenUCB1(BaseController):
    """Frozen tabular policy trained offline via UCB1 on i.i.d. erasure bins."""

    name = "Offline-UCB1"

    def __init__(
        self,
        rlnc: RLNCModel,
        cfg: OfflineUCB1Config,
        pretrained: tuple[np.ndarray, np.ndarray] | None = None,
        objective_mode: str = "scalarized",
        tau_rel: float = 0.90,
    ) -> None:
        self.n_bins = cfg.n_bins
        self.objective_mode = str(objective_mode)
        self.tau_rel = float(tau_rel)
        if pretrained is not None:
            edges, policy = pretrained
            self.edges = edges.copy()
            self.frozen_policy = policy.copy()
            self.edges.setflags(write=False)
            self.frozen_policy.setflags(write=False)
        else:
            self.edges, self.frozen_policy = train_offline_ucb1_policy(
                rlnc,
                cfg,
                objective_mode=objective_mode,
                tau_rel=tau_rel,
            )

    def select(self, x: np.ndarray) -> int:
        p_hat = float(x[1])
        idx = int(
            np.clip(
                np.searchsorted(self.edges[1:], p_hat, side="right"),
                0,
                self.n_bins - 1,
            )
        )
        return int(self.frozen_policy[idx])

    def update(self, arm_idx: int, x: np.ndarray, reward: float) -> None:
        # Strict no-op: policy is frozen at deployment.
        return None

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "frozen_policy": self.frozen_policy.tolist(),
            "edges": self.edges.tolist(),
            "objective_mode": self.objective_mode,
        }
