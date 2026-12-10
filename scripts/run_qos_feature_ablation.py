#!/usr/bin/env python3
"""Run QoS-constrained feature map ablation: 2D vs. Polynomial (1, p, p^2, p^3) vs. 4D Info-Theory.

Saves all outputs strictly under outputs/qos_feature_ablation/ without modifying any existing runs.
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
from src.plotting import _configure_matplotlib, _save_figure
from src.runner import run_regime, save_regime_results
from src.tables import export_qos_summary, format_qos_stdout


FEATURE_MODES = [
    ("2d", "2D Linear [1, p]"),
    ("poly4", "4D Poly [1, p, p^2, p^3]"),
    ("4d", "4D Info-Theory"),
]
ONLINE_CONTROLLERS = ["LinUCB", "D-LinUCB", "dLinUCB"]
CONTROLLER_LABELS = {
    "D-LinUCB": "Discounted LinUCB",
    "dLinUCB": "Dynamic LinUCB",
}


def _plot_feature_comparison(df: pd.DataFrame, cfg: Any, out_dir: Path) -> list[Path]:
    _configure_matplotlib(cfg)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.0))
    modes = ["2d", "poly4", "4d"]
    mode_labels = {"2d": "2D Linear", "poly4": "4D Poly ($p^2, p^3$)", "4d": "4D Info-Theory"}
    mode_colors = {"2d": "#A6CEE3", "poly4": "#FDBF6F", "4d": "#1F78B4"}
    ctrls = ONLINE_CONTROLLERS
    x = np.arange(len(ctrls))
    bar_w = 0.24

    panels = [
        (0, 0, "regime_1", "cum_violation_mean", "cum_violation_std", "(a) Regime 1: Cum. Violation $V(T)$", "$V(T)$"),
        (0, 1, "regime_1", "overprov_rate_loss_mean", "overprov_rate_loss_std", "(b) Regime 1: Over-Provisioning", "OverProv"),
        (1, 0, "regime_2", "cum_violation_mean", "cum_violation_std", "(c) Regime 2: Cum. Violation $V(T)$", "$V(T)$"),
        (1, 1, "regime_2", "overprov_rate_loss_mean", "overprov_rate_loss_std", "(d) Regime 2: Over-Provisioning", "OverProv"),
    ]

    handles = []
    labels = []
    for r_i, c_i, reg, m_col, s_col, title, ylabel in panels:
        ax = axes[r_i, c_i]
        sub = df[df["regime"] == reg]
        for m_idx, mode in enumerate(modes):
            m_sub = sub[sub["feature_mode"] == mode].set_index("controller")
            ys = [float(m_sub.loc[c, m_col]) for c in ctrls]
            es = [float(m_sub.loc[c, s_col]) for c in ctrls]
            offset = (m_idx - 1) * bar_w
            bars = ax.bar(
                x + offset,
                ys,
                width=bar_w,
                yerr=es,
                capsize=2.0,
                color=mode_colors[mode],
                edgecolor="#333333",
                linewidth=0.5,
                label=mode_labels[mode],
                error_kw={"elinewidth": 0.7},
            )
            if r_i == 0 and c_i == 0:
                handles.append(bars)
                labels.append(mode_labels[mode])
        ax.set_xticks(x)
        ax.set_xticklabels([CONTROLLER_LABELS.get(c, c) for c in ctrls], fontsize=7.0, rotation=12, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig_qos_feature_ablation", cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QoS-constrained 2D vs poly4 vs 4D feature ablation.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    out_root = Path(base_cfg.experiment.output_dir) / "qos_feature_ablation"
    out_root.mkdir(parents=True, exist_ok=True)
    regimes = ["regime_1", "regime_2"]

    rows: list[dict[str, Any]] = []

    for mode_key, mode_label in FEATURE_MODES:
        cfg = base_cfg.copy()
        cfg.objective.mode = "qos_constrained"
        cfg.context.feature_mode = mode_key
        mode_dir = out_root / mode_key
        raw_dir = mode_dir / "raw"
        tables_dir = mode_dir / "tables"

        print(f"\n================ Feature Mode: {mode_key} ({mode_label}) ================")
        for regime_name in regimes:
            data = run_regime(
                cfg,
                regime_name,
                controller_names=ONLINE_CONTROLLERS,
                show_progress=True,
            )
            if cfg.experiment.save_raw_traces:
                save_regime_results(data, raw_dir / f"{regime_name}.npz")

            summaries = summarize_qos_regime_results(data, cfg.metrics)
            print(format_qos_stdout(f"{cfg.regimes[regime_name].label} [{mode_key}]", summaries))

            slug = regime_name.replace("_", "")
            export_qos_summary(
                summaries=summaries,
                regime_key=slug,
                caption=f"QoS Feature Ablation ({mode_label}): {cfg.regimes[regime_name].label}",
                label=f"tab:qos_feat_{mode_key}_{slug}",
                tables_dir=tables_dir,
            )

            for m in summaries:
                rows.append(
                    {
                        "feature_mode": mode_key,
                        "regime": regime_name,
                        "controller": m.controller,
                        "signed_rate_regret_mean": m.signed_rate_regret_mean,
                        "signed_rate_regret_std": m.signed_rate_regret_std,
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

    df = pd.DataFrame(rows)
    csv_path = out_root / "feature_comparison.csv"
    json_path = out_root / "feature_comparison.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    figs = _plot_feature_comparison(df, base_cfg, out_root)
    print(f"\nSaved comparison CSV: {csv_path}")
    print(f"Saved comparison figure: {figs}")


if __name__ == "__main__":
    main()
