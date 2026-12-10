"""Controller factory and registry."""

from __future__ import annotations

import numpy as np

from src.config import Config
from src.controllers.base import BaseController, select_from_ucb
from src.controllers.d_linucb import DLinUCB
from src.controllers.det_linucb import DetLinUCB
from src.controllers.linucb import LinUCB
from src.controllers.offline_prior import fit_iid_linear_prior
from src.controllers.offline_ucb1 import OfflineFrozenUCB1, train_offline_ucb1_policy
from src.controllers.oracle_ctrl import OracleController
from src.oracle import FiniteBlocklengthOracle
from src.rlnc import RLNCModel

DEFAULT_CONTROLLER_ORDER = [
    "Oracle",
    "Offline-UCB1",
    "LinUCB",
    "D-LinUCB",
    "dLinUCB",
]


def create_controller(
    name: str,
    cfg: Config,
    rlnc: RLNCModel,
    oracle: FiniteBlocklengthOracle | None = None,
    pretrained_offline: tuple[np.ndarray, np.ndarray] | None = None,
    theta_prior: list[np.ndarray] | None = None,
) -> BaseController:
    """Instantiate a controller by display name from configuration."""
    n_arms = rlnc.n_actions
    dim = cfg.context.dim
    mode = cfg.objective.mode
    tau_rel = cfg.objective.tau_rel
    code_rates = rlnc.K / (rlnc.K + rlnc.actions.astype(np.float64))

    if name == "Oracle":
        if oracle is None:
            raise ValueError("OracleController requires a FiniteBlocklengthOracle instance.")
        return OracleController(oracle=oracle)
    if name == "Offline-UCB1":
        return OfflineFrozenUCB1(
            rlnc=rlnc,
            cfg=cfg.controllers.offline_ucb1,
            pretrained=pretrained_offline,
            objective_mode=mode,
            tau_rel=tau_rel,
        )

    prior_copy: list[np.ndarray] | None = None
    if theta_prior is not None:
        prior_copy = [v.copy() for v in theta_prior]
    elif cfg.controllers.warm_start.enabled and name in ("LinUCB", "D-LinUCB", "dLinUCB"):
        prior_copy = fit_iid_linear_prior(cfg)

    if name == "LinUCB":
        c = cfg.controllers.linucb
        return LinUCB(
            n_arms=n_arms,
            dim=dim,
            lam=c.lam,
            alpha=c.alpha,
            theta_prior=prior_copy,
            objective_mode=mode,
            code_rates=code_rates,
            tau_rel=tau_rel,
        )
    if name == "D-LinUCB":
        c = cfg.controllers.d_linucb
        return DLinUCB(
            n_arms=n_arms,
            dim=dim,
            lam=c.lam,
            alpha=c.alpha,
            gamma=c.gamma,
            theta_prior=prior_copy,
            objective_mode=mode,
            code_rates=code_rates,
            tau_rel=tau_rel,
        )
    if name == "dLinUCB":
        c = cfg.controllers.det_linucb
        return DetLinUCB(
            n_arms=n_arms,
            dim=dim,
            lam=c.lam,
            alpha=c.alpha,
            tau=c.tau,
            alpha_det=c.alpha_det,
            eps0=c.eps0,
            delta_b=c.delta_b,
            theta_prior=prior_copy,
            reset_to_prior=cfg.controllers.warm_start.det_reset_to_prior,
            objective_mode=mode,
            code_rates=code_rates,
            tau_rel=tau_rel,
        )
    raise ValueError(f"Unknown controller name: '{name}'.")


__all__ = [
    "BaseController",
    "DEFAULT_CONTROLLER_ORDER",
    "DLinUCB",
    "DetLinUCB",
    "LinUCB",
    "OfflineFrozenUCB1",
    "OracleController",
    "create_controller",
    "fit_iid_linear_prior",
    "select_from_ucb",
    "train_offline_ucb1_policy",
]
