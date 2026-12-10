#!/usr/bin/env python3
"""Run QoS-constrained (Option 1) and Decoupled Goodput (Option 3) objective evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, load_config
from src.metrics import summarize_qos_regime_results, summarize_regime_results
from src.plotting import (
    plot_goodput_regret_multi,
    plot_qos_violation_and_trajectories,
    plot_rate_goodput_regime,
    plot_redundancy_multi,
    plot_regret_regimes,
)
from src.runner import run_regime, save_regime_results
from src.tables import (
    export_goodput_summary,
    export_qos_summary,
    export_regime_summary,
    format_goodput_stdout,
    format_qos_stdout,
    format_regime_stdout,
)


def _run_qos_mode(base_cfg: Config) -> None:
    cfg = base_cfg.copy()
    cfg.objective.mode = "qos_constrained"
    mode_dir = Path(cfg.experiment.output_dir) / "qos_constrained"
    raw_dir = mode_dir / "raw"
    tables_dir = mode_dir / "tables"
    fig_dir = mode_dir / "figures"

    regimes = [r for r in ("regime_1", "regime_2") if r in cfg.regimes]
    results: dict[str, dict] = {}

    for regime_name in regimes:
        data = run_regime(cfg, regime_name, show_progress=True)
        results[regime_name] = data
        if cfg.experiment.save_raw_traces:
            save_regime_results(data, raw_dir / f"{regime_name}.npz")

        summaries = summarize_qos_regime_results(data, cfg.metrics)
        print(format_qos_stdout(cfg.regimes[regime_name].label, summaries))

        slug = regime_name.replace("_", "")
        export_qos_summary(
            summaries=summaries,
            regime_key=slug,
            caption=f"QoS-Constrained ($\\tau_{{\\mathrm{{rel}}}} = {cfg.objective.tau_rel:.2f}$): {cfg.regimes[regime_name].label}",
            label=f"tab:qos_{slug}",
            tables_dir=tables_dir,
        )
        plot_qos_violation_and_trajectories(data, slug, cfg, fig_dir)

    if len(regimes) >= 2:
        plot_redundancy_multi(
            [
                ("(a) Regime 1: Abrupt i.i.d. Shocks", results["regime_1"]),
                ("(b) Regime 2: Structural Shift (i.i.d. $\\leftrightarrow$ GE)", results["regime_2"]),
            ],
            cfg,
            fig_dir,
            stem="fig_qos_redundancy_regimes",
        )
    print(f"Saved QoS-constrained outputs under: {mode_dir}")


def _run_goodput_mode(base_cfg: Config) -> None:
    cfg = base_cfg.copy()
    cfg.objective.mode = "decoupled_goodput"
    mode_dir = Path(cfg.experiment.output_dir) / "decoupled_goodput"
    raw_dir = mode_dir / "raw"
    tables_dir = mode_dir / "tables"
    fig_dir = mode_dir / "figures"

    regimes = [r for r in ("regime_1", "regime_2", "regime_2_goodput") if r in cfg.regimes]
    results: dict[str, dict] = {}

    for regime_name in regimes:
        data = run_regime(cfg, regime_name, show_progress=True)
        results[regime_name] = data
        if cfg.experiment.save_raw_traces:
            save_regime_results(data, raw_dir / f"{regime_name}.npz")

        summaries = summarize_regime_results(data, cfg.metrics)
        print(format_goodput_stdout(cfg.regimes[regime_name].label, summaries))

        slug = regime_name.replace("_", "")
        export_goodput_summary(
            summaries=summaries,
            regime_key=slug,
            caption=f"Decoupled Goodput: {cfg.regimes[regime_name].label}",
            label=f"tab:goodput_{slug}",
            tables_dir=tables_dir,
        )
        plot_rate_goodput_regime(data, slug, cfg, fig_dir)

    short_titles = {
        "regime_1": "(a) Regime 1 (i.i.d. Shocks)",
        "regime_2": "(b) Regime 2 ($\\bar{p}=0.18$)",
        "regime_2_goodput": "(c) Regime 2b ($\\bar{p}=0.21$)",
    }
    panel_data = [(short_titles.get(r, r), results[r]) for r in regimes]
    plot_goodput_regret_multi(panel_data, cfg, fig_dir)
    plot_redundancy_multi(panel_data, cfg, fig_dir, stem="fig_goodput_redundancy")
    print(f"Saved decoupled-goodput outputs under: {mode_dir}")


def _run_direct_goodput_mode(base_cfg: Config) -> None:
    cfg = base_cfg.copy()
    cfg.objective.mode = "direct_goodput"
    mode_dir = Path(cfg.experiment.output_dir) / "direct_goodput"
    raw_dir = mode_dir / "raw"
    tables_dir = mode_dir / "tables"
    fig_dir = mode_dir / "figures"

    regimes = [r for r in ("regime_1", "regime_2", "regime_2_goodput") if r in cfg.regimes]
    results: dict[str, dict] = {}

    for regime_name in regimes:
        data = run_regime(cfg, regime_name, show_progress=True)
        results[regime_name] = data
        if cfg.experiment.save_raw_traces:
            save_regime_results(data, raw_dir / f"{regime_name}.npz")

        summaries = summarize_regime_results(data, cfg.metrics)
        print(format_goodput_stdout(cfg.regimes[regime_name].label, summaries, mode_tag="Direct Goodput Reward"))

        slug = regime_name.replace("_", "")
        export_goodput_summary(
            summaries=summaries,
            regime_key=slug,
            caption=f"Direct Goodput Reward ($r_t = G_t$): {cfg.regimes[regime_name].label}",
            label=f"tab:direct_goodput_{slug}",
            tables_dir=tables_dir,
        )
        plot_rate_goodput_regime(data, slug, cfg, fig_dir)

    short_titles = {
        "regime_1": "(a) Regime 1 (i.i.d. Shocks)",
        "regime_2": "(b) Regime 2 ($\\bar{p}=0.18$)",
        "regime_2_goodput": "(c) Regime 2b ($\\bar{p}=0.21$)",
    }
    panel_data = [(short_titles.get(r, r), results[r]) for r in regimes]
    plot_goodput_regret_multi(panel_data, cfg, fig_dir)
    plot_redundancy_multi(panel_data, cfg, fig_dir, stem="fig_direct_goodput_redundancy")
    print(f"Saved direct-goodput outputs under: {mode_dir}")


def _run_scalarized_mode(base_cfg: Config) -> None:
    cfg = base_cfg.copy()
    cfg.objective.mode = "scalarized"
    mode_dir = Path(cfg.experiment.output_dir) / "scalarized"
    raw_dir = mode_dir / "raw"
    tables_dir = mode_dir / "tables"
    fig_dir = mode_dir / "figures"

    regimes = [r for r in ("regime_1", "regime_2") if r in cfg.regimes]
    results: dict[str, dict] = {}
    for regime_name in regimes:
        data = run_regime(cfg, regime_name, show_progress=True)
        results[regime_name] = data
        if cfg.experiment.save_raw_traces:
            save_regime_results(data, raw_dir / f"{regime_name}.npz")
        summaries = summarize_regime_results(data, cfg.metrics)
        print(format_regime_stdout(cfg.regimes[regime_name].label, summaries))
        slug = regime_name.replace("_", "")
        export_regime_summary(
            summaries=summaries,
            regime_key=slug,
            caption=f"Scalarized: {cfg.regimes[regime_name].label}",
            label=f"tab:scalarized_{slug}",
            tables_dir=tables_dir,
        )
    if "regime_1" in results and "regime_2" in results:
        plot_regret_regimes(results["regime_1"], results["regime_2"], cfg, fig_dir)
    print(f"Saved scalarized outputs under: {mode_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run configured RLNC objective modes (qos_constrained, decoupled_goodput, direct_goodput, etc.)."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help="Optional override list of objective modes to run (e.g., --modes direct_goodput)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    modes_to_run = args.modes if args.modes is not None else cfg.objective.run_modes
    for mode in modes_to_run:
        if mode == "qos_constrained":
            _run_qos_mode(cfg)
        elif mode == "decoupled_goodput":
            _run_goodput_mode(cfg)
        elif mode == "direct_goodput":
            _run_direct_goodput_mode(cfg)
        elif mode == "scalarized":
            _run_scalarized_mode(cfg)
        else:
            raise ValueError(f"Unsupported objective mode: '{mode}'.")


if __name__ == "__main__":
    main()
