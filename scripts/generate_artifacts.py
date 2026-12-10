#!/usr/bin/env python3
"""Regenerate all IEEE figures and LaTeX/CSV/JSON tables from saved .npz outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.metrics import summarize_regime_results
from src.plotting import (
    plot_ablations,
    plot_rate_goodput_regime,
    plot_redundancy_trajectories,
    plot_regret_regimes,
)
from src.runner import load_regime_results
from src.tables import (
    export_feature_ablation,
    export_regime_summary,
    export_sensitivity_ablation,
    export_warmstart_ablation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all plots and tables from saved .npz outputs.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_root = Path(cfg.experiment.output_dir)
    raw_dir = out_root / "raw"
    tables_dir = out_root / "tables"
    fig_dir = out_root / "figures"

    r1_path = raw_dir / "regime_1.npz"
    r2_path = raw_dir / "regime_2.npz"
    if not r1_path.exists() or not r2_path.exists():
        raise FileNotFoundError(
            f"Missing saved regime outputs in {raw_dir}. Run scripts/run_main.py first."
        )

    r1_data = load_regime_results(r1_path)
    r2_data = load_regime_results(r2_path)

    # Regenerate main tables
    r1_summaries = summarize_regime_results(r1_data, cfg.metrics)
    r2_summaries = summarize_regime_results(r2_data, cfg.metrics)

    export_regime_summary(
        summaries=r1_summaries,
        regime_key="regime1",
        caption=r"Regime 1 Performance ($p_t: 0.05 \to 0.35 \to 0.05$, Mean $\pm$ Std)",
        label="tab:regime1",
        tables_dir=tables_dir,
    )
    export_regime_summary(
        summaries=r2_summaries,
        regime_key="regime2",
        caption=r"Regime 2 Performance (i.i.d.\ $\to$ GE $\to$ i.i.d.\ at $\bar{p} = 0.18$, Mean $\pm$ Std)",
        label="tab:regime2",
        tables_dir=tables_dir,
    )

    # Regenerate main figures
    generated_figs: list[Path] = []
    generated_figs.extend(plot_regret_regimes(r1_data, r2_data, cfg, fig_dir))
    generated_figs.extend(plot_rate_goodput_regime(r1_data, "regime1", cfg, fig_dir))
    generated_figs.extend(plot_rate_goodput_regime(r2_data, "regime2", cfg, fig_dir))
    generated_figs.extend(plot_redundancy_trajectories(r1_data, r2_data, cfg, fig_dir))

    # Regenerate ablation tables and figure if ablations.npz exists
    abl_path = raw_dir / "ablations.npz"
    if abl_path.exists():
        with np.load(abl_path, allow_pickle=False) as npz:
            payload = json.loads(str(npz["payload_json"]))
        export_feature_ablation(payload["feature_ablation"], tables_dir)
        if "warm_start_ablation" in payload:
            export_warmstart_ablation(payload["warm_start_ablation"], tables_dir)
        export_sensitivity_ablation(
            payload["d_linucb_gamma"],
            payload["det_linucb_delta_b"],
            payload["alpha_grid"],
            tables_dir,
        )
        generated_figs.extend(plot_ablations(payload, cfg, fig_dir))
    else:
        print(f"Note: {abl_path} not found; skipping ablation artifacts.")

    print("Generated figures:")
    for p in generated_figs:
        print(f"  - {p}")
    print(f"Tables exported to: {tables_dir}")


if __name__ == "__main__":
    main()
