#!/usr/bin/env python3
"""Run main Regime 1 and Regime 2 Monte Carlo experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.metrics import summarize_regime_results
from src.runner import run_regime, save_regime_results
from src.tables import export_regime_summary, format_regime_stdout


def _regime_table_meta(regime_name: str, regime_label: str) -> tuple[str, str, str]:
    slug = regime_name.replace("_", "")
    if regime_name == "regime_1":
        caption = r"Regime 1 Performance ($p_t: 0.05 \to 0.35 \to 0.05$, Mean $\pm$ Std)"
        label = "tab:regime1"
    elif regime_name == "regime_2":
        caption = r"Regime 2 Performance (i.i.d.\ $\to$ GE $\to$ i.i.d.\ at $\bar{p} = 0.18$, Mean $\pm$ Std)"
        label = "tab:regime2"
    else:
        caption = f"{regime_label} (Mean $\\pm$ Std)"
        label = f"tab:{slug}"
    return slug, caption, label


def main() -> None:
    parser = argparse.ArgumentParser(description="Run main RLNC contextual bandit experiments.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_root = Path(cfg.experiment.output_dir)
    raw_dir = out_root / "raw"
    tables_dir = out_root / "tables"

    for regime_name, regime_cfg in cfg.regimes.items():
        data = run_regime(cfg, regime_name, show_progress=True)
        if cfg.experiment.save_raw_traces:
            npz_path = save_regime_results(data, raw_dir / f"{regime_name}.npz")
            print(f"Saved raw traces: {npz_path}")

        summaries = summarize_regime_results(data, cfg.metrics)
        print(format_regime_stdout(regime_cfg.label, summaries))

        slug, caption, label = _regime_table_meta(regime_name, regime_cfg.label)
        exported = export_regime_summary(
            summaries=summaries,
            regime_key=slug,
            caption=caption,
            label=label,
            tables_dir=tables_dir,
        )
        print(
            f"Exported tables for {regime_name}: "
            f"{exported['csv']}, {exported['json']}, {exported['tex']}"
        )


if __name__ == "__main__":
    main()
