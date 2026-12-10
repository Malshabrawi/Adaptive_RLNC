"""Deterministic Monte Carlo simulation runner with optional multiprocessing."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from src.channels import MultiPhaseSchedule
from src.config import Config
from src.context import ContextTracker
from src.controllers import (
    DEFAULT_CONTROLLER_ORDER,
    create_controller,
    fit_iid_linear_prior,
    train_offline_ucb1_policy,
)
from src.oracle import FiniteBlocklengthOracle
from src.rlnc import RLNCModel


def _spawn_regime_seed_matrix(
    base_seed: int,
    regime_names: list[str],
    target_regime: str,
    n_runs: int,
    controller_names: list[str],
) -> list[list[np.random.SeedSequence]]:
    """Deterministically spawn independent SeedSequences per (regime, run, controller).

    Controller slots are anchored to DEFAULT_CONTROLLER_ORDER so running a subset of
    controllers (e.g., in ablations) produces bit-identical realizations to the full run.
    """
    ordered_regimes = sorted(regime_names)
    if target_regime not in ordered_regimes:
        ordered_regimes.append(target_regime)
        ordered_regimes.sort()

    canonical_ctrls = list(DEFAULT_CONTROLLER_ORDER)
    for name in controller_names:
        if name not in canonical_ctrls:
            canonical_ctrls.append(name)

    root_ss = np.random.SeedSequence(base_seed)
    regime_children = root_ss.spawn(len(ordered_regimes))
    regime_ss = regime_children[ordered_regimes.index(target_regime)]

    run_children = regime_ss.spawn(n_runs)
    n_canonical = len(canonical_ctrls)
    ctrl_indices = [canonical_ctrls.index(name) for name in controller_names]
    matrix: list[list[np.random.SeedSequence]] = []
    for run_ss in run_children:
        all_ctrl_ss = run_ss.spawn(n_canonical)
        matrix.append([all_ctrl_ss[idx] for idx in ctrl_indices])
    return matrix


def _run_single_episode(
    cfg: Config,
    regime_name: str,
    controller_name: str,
    run_idx: int,
    seed_seq: np.random.SeedSequence,
    pretrained_offline: tuple[np.ndarray, np.ndarray] | None,
    theta_prior: list[np.ndarray] | None = None,
    feedback_erasure_mode: str = "none",
    feedback_erasure_prob: float = 0.0,
) -> tuple[int, str, dict[str, Any]]:
    """Execute one full horizon T simulation for (regime, run_idx, controller_name)."""
    rng = np.random.default_rng(seed_seq)
    feedback_active = feedback_erasure_mode != "none" and (
        feedback_erasure_mode == "symmetric" or feedback_erasure_prob > 0.0
    )
    fb_rng = np.random.default_rng(seed_seq.spawn(1)[0]) if feedback_active else None
    rlnc = RLNCModel(cfg.rlnc)
    regime_cfg = cfg.regimes[regime_name]
    schedule = MultiPhaseSchedule(regime_cfg)
    mode = cfg.objective.mode
    tau_rel = cfg.objective.tau_rel
    oracle = FiniteBlocklengthOracle(rlnc, schedule, mode=mode, tau_rel=tau_rel)
    tracker = ContextTracker(cfg.context)
    ctrl = create_controller(
        name=controller_name,
        cfg=cfg,
        rlnc=rlnc,
        oracle=oracle,
        pretrained_offline=pretrained_offline,
        theta_prior=theta_prior,
    )

    T = schedule.horizon
    regret = np.empty(T, dtype=np.float64)
    arm_idx_trace = np.empty(T, dtype=np.int64)
    action = np.empty(T, dtype=np.int64)
    success = np.empty(T, dtype=np.int8)
    rate = np.empty(T, dtype=np.float64)
    goodput = np.empty(T, dtype=np.float64)
    p_hat = np.empty(T, dtype=np.float64)
    p_succ_chosen = np.empty(T, dtype=np.float64)
    exp_goodput_chosen = np.empty(T, dtype=np.float64)
    feedback_received = np.ones(T, dtype=np.int8)

    K = rlnc.K

    for t in range(T):
        p_hat[t] = tracker.p_hat
        x_t = tracker.get_context()

        ctrl.on_round_start(t)
        arm_idx = ctrl.select(x_t)
        a_t = rlnc.action_value(arm_idx)
        N_t = K + a_t

        ch = schedule.channel_at(t)
        M_t = ch.sample_surviving(N_t, rng)
        S_t = rlnc.sample_decode(M_t, rng)

        if mode == "scalarized":
            r_t = rlnc.reward(S_t, a_t)
        elif mode == "direct_goodput":
            r_t = rlnc.goodput(S_t, a_t)
        else:
            r_t = float(S_t)
        delta_t = oracle.regret_at(t, arm_idx)
        R_t = rlnc.code_rate(a_t)
        G_t = rlnc.goodput(S_t, a_t)

        fb_ok = True
        if feedback_active and fb_rng is not None:
            p_fb = ch.marginal_erasure_rate if feedback_erasure_mode == "symmetric" else float(feedback_erasure_prob)
            fb_ok = bool(fb_rng.random() >= p_fb)

        if fb_ok:
            ctrl.update(arm_idx, x_t, r_t)
            tracker.update(M_t, N_t)
        else:
            feedback_received[t] = 0
            ctrl.on_missing_feedback()

        regret[t] = delta_t
        arm_idx_trace[t] = arm_idx
        action[t] = a_t
        success[t] = S_t
        rate[t] = R_t
        goodput[t] = G_t
        p_succ_chosen[t] = oracle.p_succ_at(t, arm_idx)
        exp_goodput_chosen[t] = oracle.exp_goodput_at(t, arm_idx)

    diag = ctrl.get_diagnostics()
    payload = {
        "regret": regret,
        "arm_idx": arm_idx_trace,
        "action": action,
        "success": success,
        "rate": rate,
        "goodput": goodput,
        "p_hat": p_hat,
        "p_succ_chosen": p_succ_chosen,
        "exp_goodput_chosen": exp_goodput_chosen,
        "feedback_received": feedback_received,
        "reset_events": diag.get("reset_events", []),
    }
    return run_idx, controller_name, payload


def _worker_star(args: tuple[Any, ...]) -> tuple[int, str, dict[str, Any]]:
    return _run_single_episode(*args)


def run_regime(
    cfg: Config,
    regime_name: str,
    controller_names: list[str] | None = None,
    show_progress: bool = True,
    feedback_erasure_mode: str = "none",
    feedback_erasure_prob: float = 0.0,
) -> dict[str, np.ndarray]:
    """Run all controllers across n_runs Monte Carlo seeds for a single regime."""
    if regime_name not in cfg.regimes:
        raise KeyError(f"Regime '{regime_name}' not found in config.")

    controllers = list(controller_names) if controller_names is not None else list(DEFAULT_CONTROLLER_ORDER)
    n_ctrls = len(controllers)
    n_runs = cfg.experiment.n_runs
    regime_cfg = cfg.regimes[regime_name]
    T = regime_cfg.horizon
    mode = cfg.objective.mode
    tau_rel = cfg.objective.tau_rel

    rlnc = RLNCModel(cfg.rlnc)
    schedule = MultiPhaseSchedule(regime_cfg)
    oracle = FiniteBlocklengthOracle(rlnc, schedule, mode=mode, tau_rel=tau_rel)

    pretrained_offline: tuple[np.ndarray, np.ndarray] | None = None
    if "Offline-UCB1" in controllers:
        pretrained_offline = train_offline_ucb1_policy(
            rlnc,
            cfg.controllers.offline_ucb1,
            objective_mode=mode,
            tau_rel=tau_rel,
        )

    linear_controllers = {"LinUCB", "D-LinUCB", "dLinUCB"}
    fitted_prior: list[np.ndarray] | None = None
    if cfg.controllers.warm_start.enabled and any(c in linear_controllers for c in controllers):
        fitted_prior = fit_iid_linear_prior(cfg)

    seed_matrix = _spawn_regime_seed_matrix(
        base_seed=cfg.experiment.base_seed,
        regime_names=list(cfg.regimes.keys()),
        target_regime=regime_name,
        n_runs=n_runs,
        controller_names=controllers,
    )

    tasks: list[tuple[Any, ...]] = []
    for run_idx in range(n_runs):
        for c_idx, c_name in enumerate(controllers):
            prior_arg = (
                [v.copy() for v in fitted_prior]
                if (fitted_prior is not None and c_name in linear_controllers)
                else None
            )
            tasks.append(
                (
                    cfg,
                    regime_name,
                    c_name,
                    run_idx,
                    seed_matrix[run_idx][c_idx],
                    pretrained_offline if c_name == "Offline-UCB1" else None,
                    prior_arg,
                    feedback_erasure_mode,
                    feedback_erasure_prob,
                )
            )

    regret_arr = np.empty((n_ctrls, n_runs, T), dtype=np.float64)
    arm_idx_arr = np.empty((n_ctrls, n_runs, T), dtype=np.int64)
    action_arr = np.empty((n_ctrls, n_runs, T), dtype=np.int64)
    success_arr = np.empty((n_ctrls, n_runs, T), dtype=np.int8)
    rate_arr = np.empty((n_ctrls, n_runs, T), dtype=np.float64)
    goodput_arr = np.empty((n_ctrls, n_runs, T), dtype=np.float64)
    p_hat_arr = np.empty((n_ctrls, n_runs, T), dtype=np.float64)
    p_succ_chosen_arr = np.empty((n_ctrls, n_runs, T), dtype=np.float64)
    exp_goodput_chosen_arr = np.empty((n_ctrls, n_runs, T), dtype=np.float64)
    fb_recv_arr = np.empty((n_ctrls, n_runs, T), dtype=np.int8)

    ctrl_to_idx = {name: i for i, name in enumerate(controllers)}
    reset_records: list[tuple[int, int, int]] = []

    def _store_result(run_idx: int, c_name: str, payload: dict[str, Any]) -> None:
        c_idx = ctrl_to_idx[c_name]
        regret_arr[c_idx, run_idx] = payload["regret"]
        arm_idx_arr[c_idx, run_idx] = payload["arm_idx"]
        action_arr[c_idx, run_idx] = payload["action"]
        success_arr[c_idx, run_idx] = payload["success"]
        rate_arr[c_idx, run_idx] = payload["rate"]
        goodput_arr[c_idx, run_idx] = payload["goodput"]
        p_hat_arr[c_idx, run_idx] = payload["p_hat"]
        p_succ_chosen_arr[c_idx, run_idx] = payload["p_succ_chosen"]
        exp_goodput_chosen_arr[c_idx, run_idx] = payload["exp_goodput_chosen"]
        fb_recv_arr[c_idx, run_idx] = payload["feedback_received"]
        if c_name == "dLinUCB":
            for round_t, a_i in payload["reset_events"]:
                reset_records.append((run_idx, int(round_t), int(a_i)))

    n_jobs = min(cfg.experiment.n_jobs, len(tasks))
    desc = f"{mode}:{regime_name}"
    if n_jobs <= 1:
        for task in tqdm(tasks, desc=desc, disable=not show_progress):
            _store_result(*_run_single_episode(*task))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            results_iter = pool.map(_worker_star, tasks)
            if show_progress:
                results_iter = tqdm(results_iter, total=len(tasks), desc=desc)
            for res in results_iter:
                _store_result(*res)

    reset_records.sort()
    reset_arr = np.asarray(reset_records, dtype=np.int64) if reset_records else np.zeros((0, 3), dtype=np.int64)

    return {
        "regime_name": np.asarray(regime_name),
        "regime_label": np.asarray(regime_cfg.label),
        "objective_mode": np.asarray(mode),
        "tau_rel": np.asarray(tau_rel, dtype=np.float64),
        "controllers": np.asarray(controllers),
        "regret": regret_arr,
        "arm_idx": arm_idx_arr,
        "action": action_arr,
        "success": success_arr,
        "rate": rate_arr,
        "goodput": goodput_arr,
        "p_hat": p_hat_arr,
        "p_succ_chosen": p_succ_chosen_arr,
        "exp_goodput_chosen": exp_goodput_chosen_arr,
        "feedback_received": fb_recv_arr,
        "feedback_erasure_mode": np.asarray(feedback_erasure_mode),
        "feedback_erasure_prob": np.asarray(feedback_erasure_prob, dtype=np.float64),
        "exp_goodput_opt": oracle.optimal_goodput_trace(),
        "opt_arm_idx": oracle.optimal_arm_trace(),
        "dlinucb_reset_events": reset_arr,
        "oracle_action": oracle.optimal_action_trace(),
        "oracle_rate": oracle.optimal_rate_trace(),
        "oracle_reward": oracle.optimal_reward_trace(),
        "shannon_capacity": schedule.shannon_capacity,
        "marginal_erasure": schedule.marginal_erasure_rates,
        "phase_bounds": np.asarray(schedule.phase_bounds, dtype=np.int64),
        "phase_names": np.asarray([p.name for p in schedule.phases]),
        "shift_points": np.asarray(schedule.shift_points, dtype=np.int64),
        "K": np.asarray(cfg.rlnc.K, dtype=np.int64),
        "eta": np.asarray(cfg.rlnc.eta, dtype=np.float64),
        "feature_mode": np.asarray(cfg.context.feature_mode),
    }


def save_regime_results(data: dict[str, np.ndarray], path: str | Path) -> Path:
    """Save regime simulation arrays to compressed .npz file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **data)
    return out_path


def load_regime_results(path: str | Path) -> dict[str, np.ndarray]:
    """Load regime simulation arrays from a .npz file."""
    with np.load(Path(path), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}
