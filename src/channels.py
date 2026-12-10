"""Packet erasure channel models and multi-phase non-stationary schedules."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.config import PhaseConfig, RegimeConfig


class BaseChannel(ABC):
    """Abstract discrete-time packet erasure channel."""

    @property
    @abstractmethod
    def marginal_erasure_rate(self) -> float:
        """Stationary marginal packet erasure probability p_bar."""

    def reset(self) -> None:
        """Reset any internal channel state."""

    @abstractmethod
    def sample_surviving(self, N: int, rng: np.random.Generator) -> int:
        """Simulate transmission of N packets and return surviving count M_t."""


class IIDChannel(BaseChannel):
    """Memoryless i.i.d. Packet Erasure Channel."""

    def __init__(self, p: float) -> None:
        self.p = float(p)

    @property
    def marginal_erasure_rate(self) -> float:
        return self.p

    def sample_surviving(self, N: int, rng: np.random.Generator) -> int:
        return int(rng.binomial(N, 1.0 - self.p))


class GilbertElliottChannel(BaseChannel):
    """Two-state Markov (Gilbert-Elliott) bursty packet erasure channel."""

    def __init__(
        self,
        p_G: float,
        p_B: float,
        p_GB: float,
        p_BG: float,
        reset_state_per_gen: bool = True,
    ) -> None:
        self.p_G = float(p_G)
        self.p_B = float(p_B)
        self.p_GB = float(p_GB)
        self.p_BG = float(p_BG)
        self.reset_state_per_gen = bool(reset_state_per_gen)
        self.pi_B = self.p_GB / (self.p_GB + self.p_BG)
        self.expected_burst_length = 1.0 / self.p_BG if self.p_BG > 0.0 else float("inf")
        self._marginal_p = (1.0 - self.pi_B) * self.p_G + self.pi_B * self.p_B
        self._state: int | None = None

    @property
    def marginal_erasure_rate(self) -> float:
        return self._marginal_p

    def reset(self) -> None:
        self._state = None

    def sample_surviving(self, N: int, rng: np.random.Generator) -> int:
        if self.reset_state_per_gen or self._state is None:
            state = 1 if rng.random() < self.pi_B else 0
        else:
            state = self._state

        u_erase = rng.random(N)
        u_trans = rng.random(N)
        surviving = 0
        p_G = self.p_G
        p_B = self.p_B
        p_GB = self.p_GB
        p_BG = self.p_BG

        for j in range(N):
            if state == 0:
                if u_erase[j] >= p_G:
                    surviving += 1
                if u_trans[j] < p_GB:
                    state = 1
            else:
                if u_erase[j] >= p_B:
                    surviving += 1
                if u_trans[j] < p_BG:
                    state = 0

        self._state = state
        return surviving


def build_channel(phase: PhaseConfig) -> BaseChannel:
    """Instantiate a channel from a PhaseConfig."""
    if phase.channel_type == "iid":
        assert phase.p is not None
        return IIDChannel(p=phase.p)
    if phase.channel_type == "gilbert_elliott":
        assert (
            phase.p_G is not None
            and phase.p_B is not None
            and phase.p_GB is not None
            and phase.p_BG is not None
        )
        return GilbertElliottChannel(
            p_G=phase.p_G,
            p_B=phase.p_B,
            p_GB=phase.p_GB,
            p_BG=phase.p_BG,
            reset_state_per_gen=phase.reset_state_per_gen,
        )
    raise ValueError(f"Unknown channel_type: {phase.channel_type}")


class MultiPhaseSchedule:
    """Piecewise-stationary channel schedule across multiple phases."""

    def __init__(self, regime_cfg: RegimeConfig) -> None:
        self.regime_cfg = regime_cfg
        self.phases = regime_cfg.phases
        self.channels = [build_channel(p) for p in self.phases]
        self.horizon = regime_cfg.horizon

        self.phase_bounds: list[tuple[int, int]] = []
        self.shift_points: list[int] = []
        self._phase_indices = np.empty(self.horizon, dtype=np.int64)
        self._marginal_erasure = np.empty(self.horizon, dtype=np.float64)

        cursor = 0
        for idx, (phase, ch) in enumerate(zip(self.phases, self.channels)):
            start = cursor
            end = cursor + phase.length
            self.phase_bounds.append((start, end))
            if idx > 0:
                self.shift_points.append(start)
            self._phase_indices[start:end] = idx
            self._marginal_erasure[start:end] = ch.marginal_erasure_rate
            cursor = end

    def reset(self) -> None:
        for ch in self.channels:
            ch.reset()

    def phase_index_at(self, t: int) -> int:
        return int(self._phase_indices[t])

    def phase_at(self, t: int) -> PhaseConfig:
        return self.phases[int(self._phase_indices[t])]

    def channel_at(self, t: int) -> BaseChannel:
        return self.channels[int(self._phase_indices[t])]

    @property
    def marginal_erasure_rates(self) -> np.ndarray:
        return self._marginal_erasure.copy()

    @property
    def shannon_capacity(self) -> np.ndarray:
        return 1.0 - self._marginal_erasure
