"""Exact Finite-Blocklength Oracle via Binomial PMF and 2-state Markov DP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from src.channels import MultiPhaseSchedule
from src.config import PhaseConfig, VALID_OBJECTIVE_MODES
from src.rlnc import RLNCModel


@dataclass(frozen=True)
class PhaseOracleStats:
    """Exact per-phase channel and Oracle statistics for all discrete actions."""

    p_succ: np.ndarray
    code_rates: np.ndarray
    exp_goodput: np.ndarray
    scalarized_rewards: np.ndarray
    opt_arm_idx: int
    opt_rate: float
    opt_goodput: float


def iid_surviving_pmf(N: int, p: float) -> np.ndarray:
    """Exact Binomial PMF P(M = m | N) for m in {0, ..., N}."""
    return np.asarray(binom.pmf(np.arange(N + 1), N, 1.0 - p), dtype=np.float64)


def ge_surviving_pmf(
    N: int,
    p_G: float,
    p_B: float,
    p_GB: float,
    p_BG: float,
) -> np.ndarray:
    """Exact surviving-packet PMF P(M = m | N) for stationary Gilbert-Elliott via DP."""
    pi_B = p_GB / (p_GB + p_BG)
    dp = np.zeros((2, N + 1), dtype=np.float64)
    dp[0, 0] = 1.0 - pi_B
    dp[1, 0] = pi_B

    T = np.array(
        [[1.0 - p_GB, p_GB], [p_BG, 1.0 - p_BG]],
        dtype=np.float64,
    )
    p_recv = np.array([1.0 - p_G, 1.0 - p_B], dtype=np.float64)

    for step in range(N):
        after = np.zeros((2, N + 1), dtype=np.float64)
        for s in (0, 1):
            after[s, : step + 1] += dp[s, : step + 1] * (1.0 - p_recv[s])
            after[s, 1 : step + 2] += dp[s, : step + 1] * p_recv[s]
        if step < N - 1:
            dp = T.T @ after
        else:
            dp = after

    return dp.sum(axis=0)


def phase_surviving_pmf(phase: PhaseConfig, N: int) -> np.ndarray:
    """Compute exact surviving-packet PMF for a PhaseConfig."""
    if phase.channel_type == "iid":
        assert phase.p is not None
        return iid_surviving_pmf(N, phase.p)
    if phase.channel_type == "gilbert_elliott":
        assert (
            phase.p_G is not None
            and phase.p_B is not None
            and phase.p_GB is not None
            and phase.p_BG is not None
        )
        return ge_surviving_pmf(N, phase.p_G, phase.p_B, phase.p_GB, phase.p_BG)
    raise ValueError(f"Unsupported channel_type: {phase.channel_type}")


def _argmax_tie_lower_redundancy(values: np.ndarray, rlnc: RLNCModel) -> int:
    best_val = float(np.max(values))
    tie_candidates = np.where(np.isclose(values, best_val, rtol=0.0, atol=1e-12))[0]
    return int(min(tie_candidates, key=lambda i: rlnc.action_value(int(i))))


def compute_phase_oracle_stats(
    phase: PhaseConfig,
    rlnc: RLNCModel,
    mode: str = "scalarized",
    tau_rel: float = 0.90,
) -> PhaseOracleStats:
    """Compute exact per-arm decoding success, expected goodput, and mode-specific Oracle arm."""
    if mode not in VALID_OBJECTIVE_MODES:
        raise ValueError(f"Unsupported objective mode: '{mode}'.")

    n_actions = rlnc.n_actions
    p_succ = np.empty(n_actions, dtype=np.float64)
    code_rates = rlnc.K / (rlnc.K + rlnc.actions.astype(np.float64))
    scalarized = np.empty(n_actions, dtype=np.float64)

    for idx in range(n_actions):
        a = rlnc.action_value(idx)
        N = rlnc.K + a
        pmf = phase_surviving_pmf(phase, N)
        rank_probs = rlnc.rank_prob_table[rlnc.K : N + 1]
        ps = float(np.dot(pmf[rlnc.K : N + 1], rank_probs))
        p_succ[idx] = ps
        scalarized[idx] = ps - rlnc.eta * (float(a) / float(rlnc.K))

    exp_goodput = p_succ * code_rates

    if mode == "scalarized":
        opt_arm_idx = _argmax_tie_lower_redundancy(scalarized, rlnc)
    elif mode == "qos_constrained":
        feasible = np.flatnonzero(p_succ >= tau_rel)
        if feasible.size > 0:
            opt_arm_idx = int(min(feasible, key=lambda i: rlnc.action_value(int(i))))
        else:
            opt_arm_idx = _argmax_tie_lower_redundancy(p_succ, rlnc)
    else:  # "decoupled_goodput" or "direct_goodput"
        opt_arm_idx = _argmax_tie_lower_redundancy(exp_goodput, rlnc)

    return PhaseOracleStats(
        p_succ=p_succ,
        code_rates=code_rates,
        exp_goodput=exp_goodput,
        scalarized_rewards=scalarized,
        opt_arm_idx=opt_arm_idx,
        opt_rate=float(code_rates[opt_arm_idx]),
        opt_goodput=float(exp_goodput[opt_arm_idx]),
    )


def compute_phase_expected_rewards(
    phase: PhaseConfig,
    rlnc: RLNCModel,
    mode: str = "scalarized",
    tau_rel: float = 0.90,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact expected rewards, expected success probs, and optimal arm index.

    Preserves backward compatibility with scalarized callers while supporting all objective modes.
    """
    stats = compute_phase_oracle_stats(phase, rlnc, mode=mode, tau_rel=tau_rel)
    if mode in ("decoupled_goodput", "direct_goodput"):
        return stats.exp_goodput, stats.p_succ, stats.opt_arm_idx
    return stats.scalarized_rewards, stats.p_succ, stats.opt_arm_idx


class FiniteBlocklengthOracle:
    """Exact per-phase cached Finite-Blocklength Oracle for a MultiPhaseSchedule."""

    def __init__(
        self,
        rlnc: RLNCModel,
        schedule: MultiPhaseSchedule,
        mode: str = "scalarized",
        tau_rel: float = 0.90,
    ) -> None:
        if mode not in VALID_OBJECTIVE_MODES:
            raise ValueError(f"Unsupported objective mode: '{mode}'.")
        self.rlnc = rlnc
        self.schedule = schedule
        self.mode = mode
        self.tau_rel = float(tau_rel)
        self.code_rates = rlnc.K / (rlnc.K + rlnc.actions.astype(np.float64))
        self._phase_stats: list[PhaseOracleStats] = [
            compute_phase_oracle_stats(phase, rlnc, mode=mode, tau_rel=tau_rel)
            for phase in schedule.phases
        ]

    def phase_stats(self, phase_idx: int) -> PhaseOracleStats:
        return self._phase_stats[phase_idx]

    def phase_stats_at(self, t: int) -> PhaseOracleStats:
        return self._phase_stats[self.schedule.phase_index_at(t)]

    def expected_rewards_for_phase(self, phase_idx: int) -> np.ndarray:
        stats = self._phase_stats[phase_idx]
        if self.mode in ("decoupled_goodput", "direct_goodput"):
            return stats.exp_goodput
        return stats.scalarized_rewards

    def expected_success_for_phase(self, phase_idx: int) -> np.ndarray:
        return self._phase_stats[phase_idx].p_succ

    def best_arm_for_phase(self, phase_idx: int) -> int:
        return self._phase_stats[phase_idx].opt_arm_idx

    def expected_rewards_at(self, t: int) -> np.ndarray:
        return self.expected_rewards_for_phase(self.schedule.phase_index_at(t))

    def best_arm_at(self, t: int) -> int:
        return self._phase_stats[self.schedule.phase_index_at(t)].opt_arm_idx

    def best_action_at(self, t: int) -> int:
        return self.rlnc.action_value(self.best_arm_at(t))

    def best_reward_at(self, t: int) -> float:
        stats = self.phase_stats_at(t)
        if self.mode in ("decoupled_goodput", "direct_goodput"):
            return stats.opt_goodput
        if self.mode == "qos_constrained":
            return stats.opt_rate
        return float(stats.scalarized_rewards[stats.opt_arm_idx])

    def p_succ_at(self, t: int, arm_idx: int) -> float:
        return float(self.phase_stats_at(t).p_succ[arm_idx])

    def exp_goodput_at(self, t: int, arm_idx: int) -> float:
        return float(self.phase_stats_at(t).exp_goodput[arm_idx])

    def opt_goodput_at(self, t: int) -> float:
        return self.phase_stats_at(t).opt_goodput

    def opt_rate_at(self, t: int) -> float:
        return self.phase_stats_at(t).opt_rate

    def regret_at(self, t: int, arm_idx: int) -> float:
        stats = self.phase_stats_at(t)
        if self.mode == "scalarized":
            return float(stats.scalarized_rewards[stats.opt_arm_idx] - stats.scalarized_rewards[arm_idx])
        if self.mode in ("decoupled_goodput", "direct_goodput"):
            return float(stats.opt_goodput - stats.exp_goodput[arm_idx])
        # qos_constrained: signed rate regret R_t^* - R_t
        return float(stats.opt_rate - stats.code_rates[arm_idx])

    def optimal_arm_trace(self) -> np.ndarray:
        return np.array(
            [self.best_arm_at(t) for t in range(self.schedule.horizon)],
            dtype=np.int64,
        )

    def optimal_action_trace(self) -> np.ndarray:
        return np.array(
            [self.best_action_at(t) for t in range(self.schedule.horizon)],
            dtype=np.int64,
        )

    def optimal_rate_trace(self) -> np.ndarray:
        return np.array(
            [self.opt_rate_at(t) for t in range(self.schedule.horizon)],
            dtype=np.float64,
        )

    def optimal_reward_trace(self) -> np.ndarray:
        return np.array(
            [self.best_reward_at(t) for t in range(self.schedule.horizon)],
            dtype=np.float64,
        )

    def optimal_goodput_trace(self) -> np.ndarray:
        return np.array(
            [self.opt_goodput_at(t) for t in range(self.schedule.horizon)],
            dtype=np.float64,
        )
