#!/usr/bin/env python3
"""Run 2D vs. 4D feature ablation and hyperparameter (gamma, delta_b, alpha) sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.metrics import summarize_regime_results
from src.runner import run_regime
from src.tables import (
    export_feature_ablation,
    export_sensitivity_ablation,
    export_warmstart_ablation,
)


ONLINE_CONTROLLERS = ["LinUCB", "D-LinUCB", "dLinUCB"]


def _extract_record(
    regime_name: str,
    controller_name: str,
    summary_list: list[Any],
    extra: dict[str, Any],
) -> dict[str, Any]:
    match = next(s for s in summary_list if s.controller == controller_name)
    rec: dict[str, Any] = {
        "regime": regime_name,
        "controller": controller_name,
        "regret_mean": match.cum_regret_mean,
        "regret_std": match.cum_regret_std,
        "success_pct_mean": match.success_rate_mean,
        "overhead_mean": match.overhead_mean,
        "goodput_mean": match.goodput_mean,
        "goodput_std": match.goodput_std,
    }
    rec.update(extra)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RLNC contextual bandit ablation studies.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    out_root = Path(base_cfg.experiment.output_dir)
    raw_dir = out_root / "raw"
    tables_dir = out_root / "tables"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    regime_names = list(base_cfg.regimes.keys())

    # 1. Feature map ablation: 2D vs. 4D
    feature_records: list[dict[str, Any]] = []
    print("\n--- Running Feature Map Ablation (2D vs. 4D) ---")
    for mode in base_cfg.ablations.feature_modes:
        cfg_m = base_cfg.copy()
        cfg_m.context.feature_mode = mode
        for regime_name in regime_names:
            data = run_regime(
                cfg_m,
                regime_name,
                controller_names=ONLINE_CONTROLLERS,
                show_progress=True,
            )
            summaries = summarize_regime_results(data, cfg_m.metrics)
            for ctrl in ONLINE_CONTROLLERS:
                feature_records.append(
                    _extract_record(regime_name, ctrl, summaries, {"feature_mode": mode})
                )

    # 1b. Cold-Start vs. Warm-Start ablation
    warmstart_records: list[dict[str, Any]] = []
    print("\n--- Running Cold-Start vs. Warm-Start Ablation ---")
    for ws_enabled in base_cfg.ablations.warm_start_modes:
        cfg_ws = base_cfg.copy()
        cfg_ws.controllers.warm_start.enabled = bool(ws_enabled)
        for regime_name in regime_names:
            data = run_regime(
                cfg_ws,
                regime_name,
                controller_names=ONLINE_CONTROLLERS,
                show_progress=True,
            )
            summaries = summarize_regime_results(data, cfg_ws.metrics)
            for ctrl in ONLINE_CONTROLLERS:
                warmstart_records.append(
                    _extract_record(
                        regime_name,
                        ctrl,
                        summaries,
                        {"warm_start": bool(ws_enabled)},
                    )
                )

    # 2. D-LinUCB gamma sweep
    gamma_records: list[dict[str, Any]] = []
    print("\n--- Running D-LinUCB Gamma Sensitivity Sweep ---")
    for gamma in base_cfg.ablations.d_linucb_gammas:
        cfg_g = base_cfg.copy()
        cfg_g.controllers.d_linucb.gamma = float(gamma)
        for regime_name in regime_names:
            data = run_regime(
                cfg_g,
                regime_name,
                controller_names=["D-LinUCB"],
                show_progress=True,
            )
            summaries = summarize_regime_results(data, cfg_g.metrics)
            gamma_records.append(
                _extract_record(
                    regime_name,
                    "D-LinUCB",
                    summaries,
                    {"param_name": "gamma", "param_value": float(gamma)},
                )
            )

    # 3. dLinUCB delta_b sweep
    delta_b_records: list[dict[str, Any]] = []
    print("\n--- Running dLinUCB Reset Threshold (delta_b) Sensitivity Sweep ---")
    for delta_b in base_cfg.ablations.det_linucb_delta_bs:
        cfg_d = base_cfg.copy()
        cfg_d.controllers.det_linucb.delta_b = float(delta_b)
        for regime_name in regime_names:
            data = run_regime(
                cfg_d,
                regime_name,
                controller_names=["dLinUCB"],
                show_progress=True,
            )
            summaries = summarize_regime_results(data, cfg_d.metrics)
            rec = _extract_record(
                regime_name,
                "dLinUCB",
                summaries,
                {"param_name": "delta_b", "param_value": float(delta_b)},
            )
            rec["mean_resets"] = summaries[0].mean_resets
            delta_b_records.append(rec)

    # 4. Exploration width alpha sweep across online linear controllers
    alpha_records: list[dict[str, Any]] = []
    print("\n--- Running Exploration Width (alpha) Sensitivity Sweep ---")
    for alpha in base_cfg.ablations.alpha_grid:
        cfg_a = base_cfg.copy()
        cfg_a.controllers.linucb.alpha = float(alpha)
        cfg_a.controllers.d_linucb.alpha = float(alpha)
        cfg_a.controllers.det_linucb.alpha = float(alpha)
        for regime_name in regime_names:
            data = run_regime(
                cfg_a,
                regime_name,
                controller_names=ONLINE_CONTROLLERS,
                show_progress=True,
            )
            summaries = summarize_regime_results(data, cfg_a.metrics)
            for ctrl in ONLINE_CONTROLLERS:
                alpha_records.append(
                    _extract_record(
                        regime_name,
                        ctrl,
                        summaries,
                        {"param_name": "alpha", "param_value": float(alpha)},
                    )
                )

    payload = {
        "feature_ablation": feature_records,
        "warm_start_ablation": warmstart_records,
        "d_linucb_gamma": gamma_records,
        "det_linucb_delta_b": delta_b_records,
        "alpha_grid": alpha_records,
    }
    npz_path = raw_dir / "ablations.npz"
    np.savez_compressed(npz_path, payload_json=np.asarray(json.dumps(payload)))
    print(f"\nSaved ablation raw payload: {npz_path}")

    feat_paths = export_feature_ablation(feature_records, tables_dir)
    ws_paths = export_warmstart_ablation(warmstart_records, tables_dir)
    sens_paths = export_sensitivity_ablation(gamma_records, delta_b_records, alpha_records, tables_dir)

    print("\n=== Feature Map Ablation (2D vs. 4D) ===")
    for r in feature_records:
        print(
            f"{r['regime']:<10} {r['feature_mode']:<4} {r['controller']:<10} "
            f"Regret={r['regret_mean']:7.2f} +/- {r['regret_std']:5.2f}  G={r['goodput_mean']:.3f}"
        )

    print("\n=== D-LinUCB Gamma Sweep ===")
    for r in gamma_records:
        print(
            f"{r['regime']:<10} gamma={r['param_value']:<6g} "
            f"Regret={r['regret_mean']:7.2f} +/- {r['regret_std']:5.2f}  G={r['goodput_mean']:.3f}"
        )

    print("\n=== dLinUCB delta_b Sweep ===")
    for r in delta_b_records:
        print(
            f"{r['regime']:<10} delta_b={r['param_value']:<5g} "
            f"Regret={r['regret_mean']:7.2f} +/- {r['regret_std']:5.2f}  "
            f"G={r['goodput_mean']:.3f}  resets={r.get('mean_resets', 0.0):.1f}"
        )

    print("\n=== Cold-Start vs. Warm-Start Ablation ===")
    for r in warmstart_records:
        mode_lbl = "warm" if r["warm_start"] else "cold"
        print(
            f"{r['regime']:<10} {mode_lbl:<5} {r['controller']:<10} "
            f"Regret={r['regret_mean']:7.2f} +/- {r['regret_std']:5.2f}  G={r['goodput_mean']:.3f}"
        )

    print(f"\nExported feature tables: {feat_paths['csv']}, {feat_paths['tex']}")
    print(f"Exported warm-start tables: {ws_paths['csv']}, {ws_paths['tex']}")
    print(f"Exported sensitivity tables: {sens_paths['csv']}, {sens_paths['tex']}")


if __name__ == "__main__":
    main()
