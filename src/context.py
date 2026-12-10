"""EWMA erasure tracker and information-theoretic context feature maps."""

from __future__ import annotations

import math

import numpy as np

from src.config import ContextConfig


def make_context(p_hat: float, feature_mode: str, p_max: float) -> np.ndarray:
    """Build exogenous context vector x_t from current erasure estimate p_hat.

    Applies upper cap p_tilde = min(p_hat, p_max) with no lower clip.
    """
    p_tilde = min(float(p_hat), float(p_max))
    if feature_mode == "4d":
        ratio = p_tilde / (1.0 - p_tilde)
        disp = math.sqrt(max(0.0, p_tilde * (1.0 - p_tilde)))
        return np.array([1.0, p_tilde, ratio, disp], dtype=np.float64)
    if feature_mode == "poly4":
        return np.array([1.0, p_tilde, p_tilde * p_tilde, p_tilde * p_tilde * p_tilde], dtype=np.float64)
    if feature_mode == "2d":
        return np.array([1.0, p_tilde], dtype=np.float64)
    raise ValueError(f"Unsupported feature_mode: '{feature_mode}'. Expected '4d', 'poly4', or '2d'.")


class ContextTracker:
    """Tracks EWMA erasure estimate p_hat_t and generates context vectors x_t."""

    def __init__(self, cfg: ContextConfig) -> None:
        self.feature_mode = cfg.feature_mode
        self.p_init = cfg.p_init
        self.alpha_p = cfg.alpha_p
        self.p_max = cfg.p_max
        self.p_hat = float(cfg.p_init)

    @property
    def dim(self) -> int:
        return 4 if self.feature_mode in ("4d", "poly4") else 2

    def reset(self) -> None:
        self.p_hat = float(self.p_init)

    def get_context(self) -> np.ndarray:
        return make_context(self.p_hat, self.feature_mode, self.p_max)

    def update(self, surviving: int, transmitted: int) -> float:
        """Update EWMA erasure estimate from empirical erasure fraction e_t = 1 - M_t / N_t."""
        e_t = 1.0 - float(surviving) / float(transmitted)
        self.p_hat = (1.0 - self.alpha_p) * self.p_hat + self.alpha_p * e_t
        return self.p_hat
