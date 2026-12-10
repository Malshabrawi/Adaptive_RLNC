"""Exact GF(q) Random Linear Network Coding (RLNC) mechanics."""

from __future__ import annotations

import numpy as np

from src.config import RLNCConfig


def rank_probability(M: int, K: int, q: int) -> float:
    """Exact full-rank probability P(rank(C) = K | M) for non-systematic RLNC over GF(q)."""
    if M < K:
        return 0.0
    exponents = np.arange(K, dtype=np.float64) - float(M)
    terms = 1.0 - np.power(float(q), exponents)
    return float(np.prod(terms))


def precompute_rank_probabilities(max_M: int, K: int, q: int) -> np.ndarray:
    """Precompute lookup table of P_rank(M, K, q) for M in {0, ..., max_M}."""
    table = np.zeros(max_M + 1, dtype=np.float64)
    for m in range(K, max_M + 1):
        table[m] = rank_probability(m, K, q)
    return table


class RLNCModel:
    """RLNC generation encoder/decoder abstraction parameterized by RLNCConfig."""

    def __init__(self, cfg: RLNCConfig) -> None:
        self.K = cfg.K
        self.q = cfg.q
        self.actions = np.asarray(cfg.actions, dtype=np.int64)
        self.eta = cfg.eta
        self.max_N = self.K + int(np.max(self.actions))
        self.rank_prob_table = precompute_rank_probabilities(self.max_N, self.K, self.q)

    @property
    def n_actions(self) -> int:
        return int(self.actions.size)

    def transmitted_count(self, arm_idx: int) -> int:
        return self.K + int(self.actions[arm_idx])

    def action_value(self, arm_idx: int) -> int:
        return int(self.actions[arm_idx])

    def full_rank_prob(self, surviving: int) -> float:
        if surviving < self.K:
            return 0.0
        if surviving <= self.max_N:
            return float(self.rank_prob_table[surviving])
        return rank_probability(surviving, self.K, self.q)

    def sample_decode(self, surviving: int, rng: np.random.Generator) -> int:
        """Sample decoding outcome S_t in {0, 1} given M_t surviving packets."""
        if surviving < self.K:
            return 0
        prob = self.full_rank_prob(surviving)
        return 1 if rng.random() < prob else 0

    def reward(self, success: int, action: int) -> float:
        """Compute scalar reward r_t = S_t - eta * (a_t / K)."""
        return float(success) - self.eta * (float(action) / float(self.K))

    def code_rate(self, action: int) -> float:
        """Effective code rate R_t = K / (K + a_t)."""
        return float(self.K) / float(self.K + action)

    def goodput(self, success: int, action: int) -> float:
        """Realized goodput G_t = S_t * R_t."""
        return float(success) * self.code_rate(action)
