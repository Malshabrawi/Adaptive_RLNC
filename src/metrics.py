"""Performance metrics computation across Monte Carlo simulation runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from src.config import MetricsConfig


@dataclass
class ShiftDelayStats:
    shift_round: int
    delays: np.ndarray              # shape (n_runs,), np.nan for non-recovered runs
    recovery_rate: float            # fraction in [0, 1]
    mean_delay: float               # np.nan if no runs recovered
    std_delay: float                # np.nan if < 1 run recovered
    median_delay: float             # np.nan if no runs recovered

    def to_dict(self) -> dict[str, Any]:
        return {
            "shift_round": self.shift_round,
            "recovery_rate_pct": 100.0 * self.recovery_rate,
            "mean_delay": None if np.isnan(self.mean_delay) else float(self.mean_delay),
            "std_delay": None if np.isnan(self.std_delay) else float(self.std_delay),
            "median_delay": None if np.isnan(self.median_delay) else float(self.median_delay),
        }


@dataclass
class ControllerMetrics:
    controller: str
    cum_regret_mean: float
    cum_regret_std: float
    phase_regret_means: list[float]
    phase_regret_stds: list[float]
    success_rate_mean: float        # percentage [0, 100]
    success_rate_std: float         # percentage
    overhead_mean: float            # mean(a_t / K)
    overhead_std: float
    code_rate_mean: float
    code_rate_std: float
    goodput_mean: float
    goodput_std: float
    shift_delays: list[ShiftDelayStats]
    mean_resets: float | None = None
    std_resets: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller": self.controller,
            "cum_regret_mean": self.cum_regret_mean,
            "cum_regret_std": self.cum_regret_std,
            "phase_regret_means": self.phase_regret_means,
            "phase_regret_stds": self.phase_regret_stds,
            "success_rate_mean_pct": self.success_rate_mean,
            "success_rate_std_pct": self.success_rate_std,
            "overhead_mean": self.overhead_mean,
            "overhead_std": self.overhead_std,
            "code_rate_mean": self.code_rate_mean,
            "code_rate_std": self.code_rate_std,
            "goodput_mean": self.goodput_mean,
            "goodput_std": self.goodput_std,
            "shift_delays": [s.to_dict() for s in self.shift_delays],
            "mean_resets": self.mean_resets,
            "std_resets": self.std_resets,
        }


@dataclass
class QoSControllerMetrics:
    controller: str
    signed_rate_regret_mean: float
    signed_rate_regret_std: float
    phase_signed_rate_regret_means: list[float]
    phase_signed_rate_regret_stds: list[float]
    overprov_rate_loss_mean: float
    overprov_rate_loss_std: float
    cum_violation_mean: float
    cum_violation_std: float
    phase_violation_means: list[float]
    phase_violation_stds: list[float]
    violation_rate_pct_mean: float
    violation_rate_pct_std: float
    success_rate_mean: float
    success_rate_std: float
    overhead_mean: float
    overhead_std: float
    code_rate_mean: float
    code_rate_std: float
    goodput_mean: float
    goodput_std: float
    shift_delays: list[ShiftDelayStats]
    mean_resets: float | None = None
    std_resets: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller": self.controller,
            "signed_rate_regret_mean": self.signed_rate_regret_mean,
            "signed_rate_regret_std": self.signed_rate_regret_std,
            "phase_signed_rate_regret_means": self.phase_signed_rate_regret_means,
            "phase_signed_rate_regret_stds": self.phase_signed_rate_regret_stds,
            "overprov_rate_loss_mean": self.overprov_rate_loss_mean,
            "overprov_rate_loss_std": self.overprov_rate_loss_std,
            "cum_violation_mean": self.cum_violation_mean,
            "cum_violation_std": self.cum_violation_std,
            "phase_violation_means": self.phase_violation_means,
            "phase_violation_stds": self.phase_violation_stds,
            "violation_rate_pct_mean": self.violation_rate_pct_mean,
            "violation_rate_pct_std": self.violation_rate_pct_std,
            "success_rate_mean_pct": self.success_rate_mean,
            "success_rate_std_pct": self.success_rate_std,
            "overhead_mean": self.overhead_mean,
            "overhead_std": self.overhead_std,
            "code_rate_mean": self.code_rate_mean,
            "code_rate_std": self.code_rate_std,
            "goodput_mean": self.goodput_mean,
            "goodput_std": self.goodput_std,
            "shift_delays": [s.to_dict() for s in self.shift_delays],
            "mean_resets": self.mean_resets,
            "std_resets": self.std_resets,
        }


def rolling_mean_1d(arr: np.ndarray, window: int) -> np.ndarray:
    """Trailing causal rolling mean over 1D array using min(t+1, window) samples."""
    x = np.asarray(arr, dtype=np.float64)
    n = x.shape[0]
    csum = np.concatenate(([0.0], np.cumsum(x)))
    idx = np.arange(n)
    starts = np.maximum(0, idx - window + 1)
    counts = (idx - starts + 1).astype(np.float64)
    return (csum[idx + 1] - csum[starts]) / counts


def rolling_mean_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """Trailing causal rolling mean along axis=1 for array of shape (n_runs, T)."""
    x = np.asarray(arr, dtype=np.float64)
    n_runs, horizon = x.shape
    csum = np.concatenate((np.zeros((n_runs, 1), dtype=np.float64), np.cumsum(x, axis=1)), axis=1)
    idx = np.arange(horizon)
    starts = np.maximum(0, idx - window + 1)
    counts = (idx - starts + 1).astype(np.float64)
    return (csum[:, idx + 1] - csum[:, starts]) / counts[None, :]


def mean_and_ci(arr: np.ndarray, ci_level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and half-width of Student-t confidence interval along axis=0."""
    x = np.asarray(arr, dtype=np.float64)
    mean = np.mean(x, axis=0)
    n = x.shape[0]
    if n <= 1:
        return mean, np.zeros_like(mean)
    std = np.std(x, axis=0, ddof=1)
    t_crit = float(student_t.ppf(0.5 + 0.5 * ci_level, df=n - 1))
    half_width = t_crit * std / np.sqrt(float(n))
    return mean, half_width


def compute_adaptation_delay_single_run(
    phase_regret: np.ndarray,
    adapt_window: int,
    adapt_tol: float,
    adapt_sustain: int,
) -> float:
    """Compute post-shift adaptation delay for a single run within one post-shift phase."""
    L = phase_regret.shape[0]
    if L == 0:
        return float("nan")
    if float(np.max(np.abs(phase_regret))) <= 1e-12:
        return 0.0

    W = adapt_window
    if L < W:
        return float("nan")

    csum = np.concatenate(([0.0], np.cumsum(phase_regret, dtype=np.float64)))
    rolling = np.empty(L, dtype=np.float64)
    for tau in range(L):
        start = max(0, tau - W + 1)
        rolling[tau] = (csum[tau + 1] - csum[start]) / float(W)

    within = rolling <= adapt_tol
    for tau in range(W - 1, L):
        end_check = min(L, tau + adapt_sustain)
        if np.all(within[tau:end_check]):
            return float(tau)

    return float("nan")


def compute_arm_accuracy_delay_single_run(
    chosen_arms: np.ndarray,
    opt_arms: np.ndarray,
    adapt_window: int,
    adapt_arm_acc: float,
    adapt_sustain: int,
) -> float:
    """Scale-free adaptation delay: earliest tau >= W-1 where rolling arm accuracy >= adapt_arm_acc."""
    L = chosen_arms.shape[0]
    if L == 0:
        return float("nan")
    matches = (chosen_arms == opt_arms).astype(np.float64)
    if float(np.min(matches)) == 1.0:
        return 0.0

    W = adapt_window
    if L < W:
        return float("nan")

    csum = np.concatenate(([0.0], np.cumsum(matches, dtype=np.float64)))
    rolling_acc = np.empty(L, dtype=np.float64)
    for tau in range(L):
        start = max(0, tau - W + 1)
        rolling_acc[tau] = (csum[tau + 1] - csum[start]) / float(W)

    ok = rolling_acc >= (adapt_arm_acc - 1e-12)
    for tau in range(W - 1, L):
        end_check = min(L, tau + adapt_sustain)
        if np.all(ok[tau:end_check]):
            return float(tau)

    return float("nan")


def _aggregate_delay_array(shift_round: int, delays: np.ndarray) -> ShiftDelayStats:
    n_runs = delays.shape[0]
    recovered = delays[~np.isnan(delays)]
    rec_rate = float(recovered.size) / float(n_runs) if n_runs > 0 else 0.0
    if recovered.size > 0:
        mean_d = float(np.mean(recovered))
        std_d = float(np.std(recovered, ddof=1)) if recovered.size > 1 else 0.0
        med_d = float(np.median(recovered))
    else:
        mean_d = float("nan")
        std_d = float("nan")
        med_d = float("nan")
    return ShiftDelayStats(
        shift_round=shift_round,
        delays=delays,
        recovery_rate=rec_rate,
        mean_delay=mean_d,
        std_delay=std_d,
        median_delay=med_d,
    )


def compute_shift_delays(
    regret: np.ndarray,
    phase_bounds: list[tuple[int, int]],
    metrics_cfg: MetricsConfig,
) -> list[ShiftDelayStats]:
    """Compute regret-threshold adaptation delay stats for every shift boundary."""
    n_runs = regret.shape[0]
    results: list[ShiftDelayStats] = []
    for phase_idx in range(1, len(phase_bounds)):
        start, end = phase_bounds[phase_idx]
        delays = np.empty(n_runs, dtype=np.float64)
        for r in range(n_runs):
            delays[r] = compute_adaptation_delay_single_run(
                regret[r, start:end],
                adapt_window=metrics_cfg.adapt_window,
                adapt_tol=metrics_cfg.adapt_tol,
                adapt_sustain=metrics_cfg.adapt_sustain,
            )
        results.append(_aggregate_delay_array(start, delays))
    return results


def compute_arm_accuracy_shift_delays(
    arm_idx: np.ndarray,
    opt_arm_idx: np.ndarray,
    phase_bounds: list[tuple[int, int]],
    metrics_cfg: MetricsConfig,
) -> list[ShiftDelayStats]:
    """Compute scale-free Oracle-arm accuracy adaptation delay stats for every shift boundary."""
    n_runs = arm_idx.shape[0]
    results: list[ShiftDelayStats] = []
    for phase_idx in range(1, len(phase_bounds)):
        start, end = phase_bounds[phase_idx]
        delays = np.empty(n_runs, dtype=np.float64)
        opt_slice = opt_arm_idx[start:end]
        for r in range(n_runs):
            delays[r] = compute_arm_accuracy_delay_single_run(
                arm_idx[r, start:end],
                opt_slice,
                adapt_window=metrics_cfg.adapt_window,
                adapt_arm_acc=metrics_cfg.adapt_arm_acc,
                adapt_sustain=metrics_cfg.adapt_sustain,
            )
        results.append(_aggregate_delay_array(start, delays))
    return results


def _mean_std(vals: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return mean, std


def _reset_stats(reset_events: np.ndarray | None, n_runs: int) -> tuple[float | None, float | None]:
    if reset_events is None:
        return None, None
    counts = np.zeros(n_runs, dtype=np.float64)
    if reset_events.size > 0:
        run_ids = reset_events[:, 0].astype(np.int64)
        np.add.at(counts, run_ids, 1.0)
    return _mean_std(counts)


def summarize_controller(
    controller: str,
    regret: np.ndarray,
    action: np.ndarray,
    success: np.ndarray,
    rate: np.ndarray,
    goodput: np.ndarray,
    K: int,
    phase_bounds: list[tuple[int, int]],
    metrics_cfg: MetricsConfig,
    reset_events: np.ndarray | None = None,
    arm_idx: np.ndarray | None = None,
    opt_arm_idx: np.ndarray | None = None,
    use_arm_accuracy_delay: bool = False,
) -> ControllerMetrics:
    """Aggregate performance metrics for scalarized or decoupled_goodput mode."""
    n_runs = regret.shape[0]
    cum_mean, cum_std = _mean_std(np.sum(regret, axis=1))

    phase_means: list[float] = []
    phase_stds: list[float] = []
    for start, end in phase_bounds:
        pm, ps = _mean_std(np.sum(regret[:, start:end], axis=1))
        phase_means.append(pm)
        phase_stds.append(ps)

    succ_mean, succ_std = _mean_std(100.0 * np.mean(success, axis=1))
    ovh_mean, ovh_std = _mean_std(np.mean(action.astype(np.float64) / float(K), axis=1))
    rate_mean, rate_std = _mean_std(np.mean(rate, axis=1))
    gp_mean, gp_std = _mean_std(np.mean(goodput, axis=1))

    if use_arm_accuracy_delay and arm_idx is not None and opt_arm_idx is not None:
        shift_delays = compute_arm_accuracy_shift_delays(arm_idx, opt_arm_idx, phase_bounds, metrics_cfg)
    else:
        shift_delays = compute_shift_delays(regret, phase_bounds, metrics_cfg)

    mean_resets, std_resets = _reset_stats(reset_events, n_runs)
    return ControllerMetrics(
        controller=controller,
        cum_regret_mean=cum_mean,
        cum_regret_std=cum_std,
        phase_regret_means=phase_means,
        phase_regret_stds=phase_stds,
        success_rate_mean=succ_mean,
        success_rate_std=succ_std,
        overhead_mean=ovh_mean,
        overhead_std=ovh_std,
        code_rate_mean=rate_mean,
        code_rate_std=rate_std,
        goodput_mean=gp_mean,
        goodput_std=gp_std,
        shift_delays=shift_delays,
        mean_resets=mean_resets,
        std_resets=std_resets,
    )


def summarize_regime_results(
    data: dict[str, np.ndarray],
    metrics_cfg: MetricsConfig,
) -> list[ControllerMetrics]:
    """Compute ControllerMetrics for scalarized or decoupled_goodput regime results."""
    controllers = [str(c) for c in data["controllers"].tolist()]
    K = int(data["K"])
    phase_bounds = [(int(a), int(b)) for a, b in data["phase_bounds"].tolist()]
    reset_events = data.get("dlinucb_reset_events", None)
    mode = str(data["objective_mode"]) if "objective_mode" in data else "scalarized"
    use_arm_acc = mode in ("decoupled_goodput", "direct_goodput")
    opt_arm_idx = data.get("opt_arm_idx", None)
    arm_idx_all = data.get("arm_idx", None)

    summaries: list[ControllerMetrics] = []
    for c_idx, name in enumerate(controllers):
        if mode in ("decoupled_goodput", "direct_goodput") and "exp_goodput_opt" in data and "exp_goodput_chosen" in data:
            reg = data["exp_goodput_opt"][None, :] - data["exp_goodput_chosen"][c_idx]
        else:
            reg = data["regret"][c_idx]
        c_resets = reset_events if name == "dLinUCB" else None
        summaries.append(
            summarize_controller(
                controller=name,
                regret=reg,
                action=data["action"][c_idx],
                success=data["success"][c_idx],
                rate=data["rate"][c_idx],
                goodput=data["goodput"][c_idx],
                K=K,
                phase_bounds=phase_bounds,
                metrics_cfg=metrics_cfg,
                reset_events=c_resets,
                arm_idx=None if arm_idx_all is None else arm_idx_all[c_idx],
                opt_arm_idx=opt_arm_idx,
                use_arm_accuracy_delay=use_arm_acc,
            )
        )
    return summaries


def summarize_qos_regime_results(
    data: dict[str, np.ndarray],
    metrics_cfg: MetricsConfig,
) -> list[QoSControllerMetrics]:
    """Compute QoS-constrained mode metrics for every controller in a regime result dict."""
    controllers = [str(c) for c in data["controllers"].tolist()]
    K = int(data["K"])
    tau_rel = float(data["tau_rel"])
    phase_bounds = [(int(a), int(b)) for a, b in data["phase_bounds"].tolist()]
    reset_events = data.get("dlinucb_reset_events", None)
    oracle_rate = data["oracle_rate"]
    opt_arm_idx = data["opt_arm_idx"]

    summaries: list[QoSControllerMetrics] = []
    for c_idx, name in enumerate(controllers):
        rate_c = data["rate"][c_idx]
        n_runs = rate_c.shape[0]
        signed_diff = oracle_rate[None, :] - rate_c
        overprov_diff = np.maximum(0.0, signed_diff)

        p_succ_c = data["p_succ_chosen"][c_idx]
        viol_inst = np.maximum(0.0, tau_rel - p_succ_c)
        viol_ind = (p_succ_c < (tau_rel - 1e-12)).astype(np.float64)

        sr_mean, sr_std = _mean_std(np.sum(signed_diff, axis=1))
        ovp_mean, ovp_std = _mean_std(np.sum(overprov_diff, axis=1))
        v_mean, v_std = _mean_std(np.sum(viol_inst, axis=1))
        vr_mean, vr_std = _mean_std(100.0 * np.mean(viol_ind, axis=1))

        phase_sr_means: list[float] = []
        phase_sr_stds: list[float] = []
        phase_v_means: list[float] = []
        phase_v_stds: list[float] = []
        for start, end in phase_bounds:
            pm, ps = _mean_std(np.sum(signed_diff[:, start:end], axis=1))
            phase_sr_means.append(pm)
            phase_sr_stds.append(ps)
            vm, vs = _mean_std(np.sum(viol_inst[:, start:end], axis=1))
            phase_v_means.append(vm)
            phase_v_stds.append(vs)

        succ_mean, succ_std = _mean_std(100.0 * np.mean(data["success"][c_idx], axis=1))
        ovh_mean, ovh_std = _mean_std(np.mean(data["action"][c_idx].astype(np.float64) / float(K), axis=1))
        rate_mean, rate_std = _mean_std(np.mean(rate_c, axis=1))
        gp_mean, gp_std = _mean_std(np.mean(data["goodput"][c_idx], axis=1))

        shift_delays = compute_arm_accuracy_shift_delays(
            data["arm_idx"][c_idx],
            opt_arm_idx,
            phase_bounds,
            metrics_cfg,
        )
        c_resets = reset_events if name == "dLinUCB" else None
        mean_resets, std_resets = _reset_stats(c_resets, n_runs)

        summaries.append(
            QoSControllerMetrics(
                controller=name,
                signed_rate_regret_mean=sr_mean,
                signed_rate_regret_std=sr_std,
                phase_signed_rate_regret_means=phase_sr_means,
                phase_signed_rate_regret_stds=phase_sr_stds,
                overprov_rate_loss_mean=ovp_mean,
                overprov_rate_loss_std=ovp_std,
                cum_violation_mean=v_mean,
                cum_violation_std=v_std,
                phase_violation_means=phase_v_means,
                phase_violation_stds=phase_v_stds,
                violation_rate_pct_mean=vr_mean,
                violation_rate_pct_std=vr_std,
                success_rate_mean=succ_mean,
                success_rate_std=succ_std,
                overhead_mean=ovh_mean,
                overhead_std=ovh_std,
                code_rate_mean=rate_mean,
                code_rate_std=rate_std,
                goodput_mean=gp_mean,
                goodput_std=gp_std,
                shift_delays=shift_delays,
                mean_resets=mean_resets,
                std_resets=std_resets,
            )
        )
    return summaries
