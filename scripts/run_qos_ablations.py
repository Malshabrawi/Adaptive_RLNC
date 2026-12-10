#!/usr/bin/env python3
"""Run complete QoS-constrained ablations: Cold-vs-Warm, Features (2D/Poly4/4D), and (gamma, delta_b) sweeps.

Saves all outputs strictly under outputs/qos_ablations/ without overwriting existing runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.metrics import QoSControllerMetrics, summarize_qos_regime_results
from src.plotting import _configure_matplotlib, _save_figure
from src.runner import run_regime


ONLINE_CONTROLLERS = ["LinUCB", "D-LinUCB", "dLinUCB"]
GAMMA_GRID = [0.95, 0.97, 0.985, 0.995]
DELTA_B_GRID = [0.15, 0.25, 0.35, 0.45]


def _row_from_qos(
    regime: str,
    m: QoSControllerMetrics,
    extra: dict[str, Any],
) -> dict[str, Any]:
    d1, d2 = m.shift_delays[0], m.shift_delays[1]
    rec: dict[str, Any] = {
        "regime": regime,
        "controller": m.controller,
        "signed_rate_regret_mean": m.signed_rate_regret_mean,
        "signed_rate_regret_std": m.signed_rate_regret_std,
        "overprov_mean": m.overprov_rate_loss_mean,
        "overprov_std": m.overprov_rate_loss_std,
        "cum_violation_mean": m.cum_violation_mean,
        "cum_violation_std": m.cum_violation_std,
        "violation_pct": m.violation_rate_pct_mean,
        "success_pct": m.success_rate_mean,
        "code_rate": m.code_rate_mean,
        "goodput_mean": m.goodput_mean,
        "goodput_std": m.goodput_std,
        "dt1_mean": None if np.isnan(d1.mean_delay) else float(d1.mean_delay),
        "dt1_rec_pct": 100.0 * d1.recovery_rate,
        "dt2_mean": None if np.isnan(d2.mean_delay) else float(d2.mean_delay),
        "dt2_rec_pct": 100.0 * d2.recovery_rate,
        "mean_resets": m.mean_resets,
    }
    rec.update(extra)
    return rec


def _plot_qos_ablations(
    ws_rows: list[dict[str, Any]],
    gamma_rows: list[dict[str, Any]],
    db_rows: list[dict[str, Any]],
    cfg: Any,
    out_dir: Path,
) -> list[Path]:
    """3-panel IEEE ablation figure for QoS-constrained Regime 2:
    (a) Cold vs. Warm OverProv & V(T), (b) D-LinUCB gamma sweep, (c) dLinUCB delta_b sweep.
    """
    _configure_matplotlib(cfg)
    fig, axes = plt.subplots(1, 3, figsize=(cfg.plotting.double_col_width_in, 2.75))

    # Panel (a): Cold vs Warm in Regime 2 (V(T) vs OverProv for each controller)
    ax_a = axes[0]
    ws_map = {(r["regime"], bool(r["warm_start"]), r["controller"]): r for r in ws_rows}
    ctrls = ONLINE_CONTROLLERS
    x = np.arange(len(ctrls))
    bar_w = 0.19
    specs = [
        (False, "cum_violation_mean", "Cold $V(T)$", "#A6CEE3", "//"),
        (True, "cum_violation_mean", "Warm $V(T)$", "#1F78B4", ""),
        (False, "overprov_mean", "Cold OverProv", "#FDBF6F", "//"),
        (True, "overprov_mean", "Warm OverProv", "#FF7F00", ""),
    ]
    for idx, (flag, col, lbl, color, hatch) in enumerate(specs):
        vals = [ws_map[("regime_2", flag, c)][col] for c in ctrls]
        offset = (idx - 1.5) * bar_w
        ax_a.bar(
            x + offset,
            vals,
            width=bar_w,
            color=color,
            hatch=hatch,
            edgecolor="#333333",
            linewidth=0.5,
            label=lbl,
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(ctrls, fontsize=7.6)
    ax_a.set_ylim(0, 670)
    ax_a.set_ylabel("Regime 2 Cumulative Loss")
    ax_a.set_title("(a) Cold vs. Warm Start (R2)")
    ax_a.legend(fontsize=6.0, ncol=2, frameon=False, loc="upper center")

    # Panel (b): D-LinUCB gamma sweep in Regime 2 (V(T) & OverProv)
    ax_b = axes[1]
    g_r2 = sorted([r for r in gamma_rows if r["regime"] == "regime_2"], key=lambda r: r["param_value"])
    xs = [r["param_value"] for r in g_r2]
    ax_b.errorbar(
        xs,
        [r["cum_violation_mean"] for r in g_r2],
        yerr=[r["cum_violation_std"] for r in g_r2],
        marker="o",
        markersize=4.5,
        linewidth=1.5,
        capsize=2.5,
        color="#1F78B4",
        label="$V(T)$ (SLA Viol.)",
    )
    ax_b.errorbar(
        xs,
        [r["overprov_mean"] for r in g_r2],
        yerr=[r["overprov_std"] for r in g_r2],
        marker="s",
        markersize=4.5,
        linewidth=1.5,
        capsize=2.5,
        color="#009E73",
        label="OverProv Loss",
    )
    ax_b.set_xlabel("Discount Factor $\\gamma$")
    ax_b.set_ylabel("Regime 2 Cumulative Loss")
    ax_b.set_title("(b) D-LinUCB Sensitivity ($\\gamma$)")
    ax_b.legend(fontsize=6.8, frameon=False, loc="upper left")

    # Panel (c): dLinUCB delta_b sweep in Regime 2 (V(T) & OverProv)
    ax_c = axes[2]
    d_r2 = sorted([r for r in db_rows if r["regime"] == "regime_2"], key=lambda r: r["param_value"])
    xs_d = [r["param_value"] for r in d_r2]
    ax_c.errorbar(
        xs_d,
        [r["cum_violation_mean"] for r in d_r2],
        yerr=[r["cum_violation_std"] for r in d_r2],
        marker="o",
        markersize=4.5,
        linewidth=1.5,
        capsize=2.5,
        color="#1F78B4",
        label="$V(T)$ (SLA Viol.)",
    )
    ax_c.errorbar(
        xs_d,
        [r["overprov_mean"] for r in d_r2],
        yerr=[r["overprov_std"] for r in d_r2],
        marker="s",
        markersize=4.5,
        linewidth=1.5,
        capsize=2.5,
        color="#D55E00",
        label="OverProv Loss",
    )
    ax_c.set_xlabel("Reset Threshold $\\delta_b$")
    ax_c.set_ylabel("Regime 2 Cumulative Loss")
    ax_c.set_title("(c) dLinUCB Sensitivity ($\\delta_b$)")
    ax_c.legend(fontsize=6.8, frameon=False, loc="upper right")

    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig_qos_ablations", cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QoS-constrained ablation suite.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    base_cfg.objective.mode = "qos_constrained"
    out_root = Path(base_cfg.experiment.output_dir) / "qos_ablations"
    out_root.mkdir(parents=True, exist_ok=True)
    regimes = ["regime_1", "regime_2"]

    # 1. Cold-Start vs. Prior-Centered Warm-Start
    ws_rows: list[dict[str, Any]] = []
    print("\n--- [1/3] Cold-Start vs. Prior-Centered Warm-Start (QoS) ---")
    for ws_enabled in [False, True]:
        cfg_ws = base_cfg.copy()
        cfg_ws.controllers.warm_start.enabled = ws_enabled
        for reg in regimes:
            data = run_regime(cfg_ws, reg, controller_names=ONLINE_CONTROLLERS, show_progress=True)
            for m in summarize_qos_regime_results(data, cfg_ws.metrics):
                ws_rows.append(_row_from_qos(reg, m, {"warm_start": ws_enabled}))

    # 2. D-LinUCB gamma sweep
    gamma_rows: list[dict[str, Any]] = []
    print("\n--- [2/3] D-LinUCB Gamma Sensitivity Sweep (QoS) ---")
    for gamma in GAMMA_GRID:
        cfg_g = base_cfg.copy()
        cfg_g.controllers.d_linucb.gamma = float(gamma)
        for reg in regimes:
            data = run_regime(cfg_g, reg, controller_names=["D-LinUCB"], show_progress=True)
            for m in summarize_qos_regime_results(data, cfg_g.metrics):
                gamma_rows.append(_row_from_qos(reg, m, {"param_name": "gamma", "param_value": float(gamma)}))

    # 3. dLinUCB delta_b sweep
    db_rows: list[dict[str, Any]] = []
    print("\n--- [3/3] dLinUCB delta_b Sensitivity Sweep (QoS) ---")
    for db in DELTA_B_GRID:
        cfg_d = base_cfg.copy()
        cfg_d.controllers.det_linucb.delta_b = float(db)
        for reg in regimes:
            data = run_regime(cfg_d, reg, controller_names=["dLinUCB"], show_progress=True)
            for m in summarize_qos_regime_results(data, cfg_d.metrics):
                db_rows.append(_row_from_qos(reg, m, {"param_name": "delta_b", "param_value": float(db)}))

    # Save CSV & JSON
    pd.DataFrame(ws_rows).to_csv(out_root / "ablation_warmstart_qos.csv", index=False)
    pd.DataFrame(gamma_rows).to_csv(out_root / "ablation_gamma_qos.csv", index=False)
    pd.DataFrame(db_rows).to_csv(out_root / "ablation_deltab_qos.csv", index=False)
    (out_root / "qos_ablations.json").write_text(
        json.dumps({"warm_start": ws_rows, "gamma": gamma_rows, "delta_b": db_rows}, indent=2),
        encoding="utf-8",
    )

    figs = _plot_qos_ablations(ws_rows, gamma_rows, db_rows, base_cfg, out_root)

    print("\n=== Cold vs. Warm Start (QoS, tau_rel=0.90) ===")
    for r in ws_rows:
        tag = "Warm" if r["warm_start"] else "Cold"
        d1 = "NR" if (r["dt1_rec_pct"] < 50 or r["dt1_mean"] is None) else f"{r['dt1_mean']:.1f}"
        d2 = "NR" if (r["dt2_rec_pct"] < 50 or r["dt2_mean"] is None) else f"{r['dt2_mean']:.1f}"
        print(
            f"{r['regime']:<9} {tag:<5} {r['controller']:<9} "
            f"V={r['cum_violation_mean']:6.2f}+/-{r['cum_violation_std']:5.2f} "
            f"Viol={r['violation_pct']:4.1f}% OverProv={r['overprov_mean']:6.2f} "
            f"G={r['goodput_mean']:.3f} dt={d1}/{d2}"
        )

    print("\n=== D-LinUCB Gamma Sweep (QoS) ===")
    for r in gamma_rows:
        d1 = "NR" if (r["dt1_rec_pct"] < 50 or r["dt1_mean"] is None) else f"{r['dt1_mean']:.1f}"
        d2 = "NR" if (r["dt2_rec_pct"] < 50 or r["dt2_mean"] is None) else f"{r['dt2_mean']:.1f}"
        print(
            f"{r['regime']:<9} gamma={r['param_value']:<5g} "
            f"V={r['cum_violation_mean']:6.2f}+/-{r['cum_violation_std']:4.2f} "
            f"Viol={r['violation_pct']:4.1f}% OverProv={r['overprov_mean']:6.2f} "
            f"G={r['goodput_mean']:.3f} dt={d1}/{d2}"
        )

    print("\n=== dLinUCB delta_b Sweep (QoS) ===")
    for r in db_rows:
        d1 = "NR" if (r["dt1_rec_pct"] < 50 or r["dt1_mean"] is None) else f"{r['dt1_mean']:.1f}"
        d2 = "NR" if (r["dt2_rec_pct"] < 50 or r["dt2_mean"] is None) else f"{r['dt2_mean']:.1f}"
        res = r["mean_resets"] if r["mean_resets"] is not None else 0.0
        print(
            f"{r['regime']:<9} delta_b={r['param_value']:<4g} "
            f"V={r['cum_violation_mean']:6.2f}+/-{r['cum_violation_std']:5.2f} "
            f"Viol={r['violation_pct']:4.1f}% OverProv={r['overprov_mean']:6.2f} "
            f"G={r['goodput_mean']:.3f} dt={d1}/{d2} resets={res:.1f}"
        )

    print(f"\nSaved figure: {figs}")


if __name__ == "__main__":
    main()
