"""Offline i.i.d. linear prior fitting for warm-starting contextual bandits."""

from __future__ import annotations

import numpy as np

from src.channels import IIDChannel
from src.config import Config
from src.context import make_context
from src.rlnc import RLNCModel


def sample_iid(
    rng: np.random.Generator,
    N: int,
    p: float,
    rlnc: RLNCModel,
) -> tuple[int, int]:
    """Sample surviving packet count M and decoding outcome S from an i.i.d. RLNC channel."""
    M = IIDChannel(p).sample_surviving(N, rng)
    S = rlnc.sample_decode(M, rng)
    return M, S


def fit_iid_linear_prior(cfg: Config) -> list[np.ndarray]:
    """Fit one ridge-regression prior vector theta_a^prior per arm on an i.i.d. RLNC simulator.

    In "scalarized" mode, regresses against S - eta * (a / K).
    In "direct_goodput" mode, regresses against realized goodput G = S * K / (K + a).
    In "qos_constrained" and "decoupled_goodput" modes, regresses against pure binary decoding S.
    """
    ws = cfg.controllers.warm_start
    mode = cfg.objective.mode
    rlnc = RLNCModel(cfg.rlnc)
    dim = cfg.context.dim
    p_low, p_high = ws.p_range
    rng = np.random.default_rng(ws.train_seed)

    priors: list[np.ndarray] = []
    for idx in range(rlnc.n_actions):
        a = rlnc.action_value(idx)
        N = rlnc.K + a
        A = ws.prior_lam * np.eye(dim, dtype=np.float64)
        b = np.zeros(dim, dtype=np.float64)

        for _ in range(ws.episodes_per_arm):
            p = float(rng.uniform(p_low, p_high))
            x = make_context(p, feature_mode=cfg.context.feature_mode, p_max=cfg.context.p_max)
            _, S = sample_iid(rng, N, p, rlnc)
            if mode == "scalarized":
                r = rlnc.reward(S, a)
            elif mode == "direct_goodput":
                r = rlnc.goodput(S, a)
            else:
                r = float(S)
            A += np.outer(x, x)
            b += r * x

        theta_prior = np.linalg.solve(A, b)
        priors.append(np.asarray(theta_prior, dtype=np.float64))

    return priors
