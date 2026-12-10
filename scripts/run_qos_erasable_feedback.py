#!/usr/bin/env python3
"""Evaluate QoS-constrained RLNC bandits under erasable reverse-channel feedback.

Saves all outputs under outputs/qos_erasable_feedback/ without modifying any existing runs,
and compares directly against the perfect-feedback baseline in outputs/qos_constrained/.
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
from src.metrics import summarize_qos_regime_results
from src.plotting import _configure_matplotlib, _save_figure, plot_qos_violation_and_trajectories
from src.runner import load_regime_results, run_regime, save_regime_results
from src.tables import export_qos_summary, format_qos_stdout


SCENARIOS: list[tuple[str, str, str, float]] = [
    ("symmetric", "Symmetric ($p_{\\mathrm{fb}} = \\bar{p}_t$)", "symmetric", 0.0),
    ("fixed_30", "Fixed $p_{\\mathrm{fb}} = 0.30$", "fixed", 0.30),
    ("fixed_50", "Fixed $p_{\\mathrm{fb}} = 0.50$", "fixed", 0.50),
]


def _plot_feedback_comparison(
    comparison_df: pd.DataFrame,
    cfg: Any,
    out_dir: Path,
) -> list[Path]:
    """2x2 comparison of Perfect vs. Erasable Feedback on Regime 2 QoS metrics."""
    _configure_matplotlib(cfg)
    r2 = comparison_df[comparison_df["regime"] == "regime_2"].copy()
    fb_order = ["perfect", "symmetric", "fixed_30", "fixed_50"]
    fb_labels = ["Perfect\n($p_{\\mathrm{fb}}=0$)", "Symmetric\n($p_{\\mathrm{fb}}=\\bar{p}_t$)", "Fixed\n($p_{\\mathrm{fb}}=0.30$)", "Fixed\n($p_{\\mathrm{fb}}=0.50$)"]
    ctrls = ["Offline-UCB1", "LinUCB", "D-LinUCB", "dLinUCB"]
    markers = {"Offline-UCB1": "^", "LinUCB": "s", "D-LinUCB": "o", "dLinUCB": "D"}

    fig, axes = plt.subplots(1, 3, figsize=(cfg.plotting.double_col_width_in, 2.75))
    metrics_spec = [
        ("cum_violation_mean", "cum_violation_std", "(a) Regime 2: Cum. Violation $V(T)$", "$V(T)$"),
        ("overprov_rate_loss_mean", "overprov_rate_loss_std", "(b) Regime 2: Over-Provisioning", "OverProv Rate Loss"),
        ("goodput_mean", "goodput_std", "(c) Regime 2: Realized Goodput $\\bar{G}$", "Goodput $\\bar{G}$"),
    ]

    x = np.arange(len(fb_order))
    handles = []
    labels = []
    for ax_idx, (col_m, col_s, title, ylabel) in enumerate(metrics_spec):
        ax = axes[ax_idx]
        for ctrl in ctrls:
            sub = r2[r2["controller"] == ctrl].set_index("feedback_scenario")
            ys = [float(sub.loc[k, col_m]) for k in fb_order]
            es = [float(sub.loc[k, col_s]) for k in fb_order]
            color = cfg.plotting.palette.get(ctrl, None)
            cont = ax.errorbar(
                x,
                ys,
                yerr=es,
                marker=markers[ctrl],
                markersize=4.5,
                linewidth=1.5,
                capsize=2.5,
                color=color,
                label=ctrl,
            )
            if ax_idx == 0:
                handles.append(cont[0])
                labels.append(ctrl)
        ax.set_xticks(x)
        ax.set_xticklabels(fb_labels, fontsize=7.0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig_qos_feedback_comparison", cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QoS-constrained experiments with erasable feedback.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    cfg = base_cfg.copy()
    cfg.objective.mode = "qos_constrained"

    out_root = Path(cfg.experiment.output_dir) / "qos_erasable_feedback"
    out_root.mkdir(parents=True, exist_ok=True)
    regimes = ["regime_1", "regime_2"]

    comparison_rows: list[dict[str, Any]] = []

    # Load untouched perfect-feedback QoS baseline if present
    perfect_raw_dir = Path(cfg.experiment.output_dir) / "qos_constrained" / "raw"
    for regime_name in regimes:
        p_path = perfect_raw_dir / f"{regime_name}.npz"
        if p_path.exists():
            p_data = load_regime_results(p_path)
            p_sums = summarize_qos_regime_results(p_data, cfg.metrics)
            for m in p_sums:
                comparison_rows.append(
                    {
                        "feedback_scenario": "perfect",
                        "regime": regime_name,
                        "controller": m.controller,
                        "fb_received_pct": 100.0,
                        "signed_rate_regret_mean": m.signed_rate_regret_mean,
                        "overprov_rate_loss_mean": m.overprov_rate_loss_mean,
                        "overprov_rate_loss_std": m.overprov_rate_loss_std,
                        "cum_violation_mean": m.cum_violation_mean,
                        "cum_violation_std": m.cum_violation_std,
                        "violation_rate_pct_mean": m.violation_rate_pct_mean,
                        "success_pct_mean": m.success_rate_mean,
                        "code_rate_mean": m.code_rate_mean,
                        "goodput_mean": m.goodput_mean,
                        "goodput_std": m.goodput_std,
                        "dt1_mean": m.shift_delays[0].mean_delay,
                        "dt1_rec_pct": 100.0 * m.shift_delays[0].recovery_rate,
                        "dt2_mean": m.shift_delays[1].mean_delay,
                        "dt2_rec_pct": 100.0 * m.shift_delays[1].recovery_rate,
                    }
                )

    for scen_key, scen_label, fb_mode, fb_prob in SCENARIOS:
        scen_dir = out_root / scen_key
        raw_dir = scen_dir / "raw"
        tables_dir = scen_dir / "tables"
        fig_dir = scen_dir / "figures"

        print(f"\n================ Scenario: {scen_key} ({fb_mode}, p_fb={fb_prob}) ================")
        for regime_name in regimes:
            data = run_regime(
                cfg,
                regime_name,
                show_progress=True,
                feedback_erasure_mode=fb_mode,
                feedback_erasure_prob=fb_prob,
            )
            if cfg.experiment.save_raw_traces:
                save_regime_results(data, raw_dir / f"{regime_name}.npz")

            summaries = summarize_qos_regime_results(data, cfg.metrics)
            fb_pct = 100.0 * float(np.mean(data["feedback_received"]))
            print(f"[Feedback received: {fb_pct:.1f}%]")
            print(format_qos_stdout(f"{cfg.regimes[regime_name].label} [{scen_key}]", summaries))

            slug = regime_name.replace("_", "")
            export_qos_summary(
                summaries=summaries,
                regime_key=slug,
                caption=f"QoS-Constrained ({scen_label}): {cfg.regimes[regime_name].label}",
                label=f"tab:qos_fb_{scen_key}_{slug}",
                tables_dir=tables_dir,
            )
            plot_qos_violation_and_trajectories(data, slug, cfg, fig_dir)

            for m in summaries:
                comparison_rows.append(
                    {
                        "feedback_scenario": scen_key,
                        "regime": regime_name,
                        "controller": m.controller,
                        "fb_received_pct": fb_pct,
                        "signed_rate_regret_mean": m.signed_rate_regret_mean,
                        "overprov_rate_loss_mean": m.overprov_rate_loss_mean,
                        "overprov_rate_loss_std": m.overprov_rate_loss_std,
                        "cum_violation_mean": m.cum_violation_mean,
                        "cum_violation_std": m.cum_violation_std,
                        "violation_rate_pct_mean": m.violation_rate_pct_mean,
                        "success_pct_mean": m.success_rate_mean,
                        "code_rate_mean": m.code_rate_mean,
                        "goodput_mean": m.goodput_mean,
                        "goodput_std": m.goodput_std,
                        "dt1_mean": m.shift_delays[0].mean_delay,
                        "dt1_rec_pct": 100.0 * m.shift_delays[0].recovery_rate,
                        "dt2_mean": m.shift_delays[1].mean_delay,
                        "dt2_rec_pct": 100.0 * m.shift_delays[1].recovery_rate,
                    }
                )

    comp_df = pd.DataFrame(comparison_rows)
    comp_csv = out_root / "comparison_summary.csv"
    comp_json = out_root / "comparison_summary.json"
    comp_df.to_csv(comp_csv, index=False)
    comp_json.write_text(json.dumps(comparison_rows, indent=2), encoding="utf-8")

    if "perfect" in set(comp_df["feedback_scenario"]):
        figs = _plot_feedback_comparison(comp_df, cfg, out_root)
        print(f"\nSaved comparison plots: {figs}")
    print(f"Saved comparison summary: {comp_csv}")


if __name__ == "__main__":
    main()
