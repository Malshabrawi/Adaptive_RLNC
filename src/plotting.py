"""Publication-ready IEEE figure generation from saved simulation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import Config
from src.metrics import mean_and_ci, rolling_mean_2d


LINE_STYLES = {
    "Oracle": "--",
    "Offline-UCB1": ":",
    "LinUCB": "-.",
    "D-LinUCB": "-",
    "dLinUCB": "-",
}

LINE_WIDTHS = {
    "Oracle": 1.3,
    "Offline-UCB1": 1.5,
    "LinUCB": 1.4,
    "D-LinUCB": 1.7,
    "dLinUCB": 1.5,
}

DISPLAY_NAMES = {
    "D-LinUCB": "Discounted LinUCB",
    "dLinUCB": "Dynamic LinUCB",
}


def _configure_matplotlib(cfg: Config) -> None:
    plt.rcParams.update(
        {
            "font.family": cfg.plotting.font_family,
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_figure(fig: plt.Figure, fig_dir: Path, stem: str, cfg: Config) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fmt in cfg.plotting.formats:
        out_path = fig_dir / f"{stem}.{fmt}"
        fig.savefig(out_path, dpi=cfg.plotting.dpi, bbox_inches="tight")
        paths.append(out_path)
    plt.close(fig)
    return paths


def _phase_transition_labels(data: dict[str, np.ndarray], compact: bool = False) -> list[tuple[int, str]]:
    shift_points = [int(s) for s in data["shift_points"].tolist()]
    phase_names = [str(p) for p in data["phase_names"].tolist()]
    pretty = {
        "low_loss_1": "p=0.05",
        "high_loss": "p=0.35",
        "low_loss_2": "p=0.05",
        "iid_pre": "i.i.d.",
        "ge_bursty": "GE" if compact else "GE Burst",
        "iid_post": "i.i.d.",
    }
    labels: list[tuple[int, str]] = []
    for idx, s in enumerate(shift_points):
        prev_lbl = pretty.get(phase_names[idx], phase_names[idx])
        next_lbl = pretty.get(phase_names[idx + 1], phase_names[idx + 1])
        if compact:
            labels.append((s, f"$\\to${next_lbl}"))
        else:
            labels.append((s, f"{prev_lbl} $\\to$ {next_lbl}"))
    return labels


def _annotate_shifts(
    ax: plt.Axes,
    data: dict[str, np.ndarray],
    y_frac: float = 0.96,
    compact: bool = False,
) -> None:
    T = int(data["rate"].shape[2]) if "rate" in data else 1500
    dx = max(12, int(0.015 * T))
    for shift_t, lbl in _phase_transition_labels(data, compact=compact):
        ax.axvline(shift_t, color="#444444", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.text(
            shift_t + dx,
            y_frac,
            lbl,
            transform=ax.get_xaxis_transform(),
            fontsize=6.6 if compact else 7.0,
            color="#333333",
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
        )


def plot_regret_regimes(
    regime1_data: dict[str, np.ndarray],
    regime2_data: dict[str, np.ndarray],
    cfg: Config,
    fig_dir: str | Path,
) -> list[Path]:
    """Double-column 2-panel cumulative dynamic regret plot with 95% CI ribbons."""
    _configure_matplotlib(cfg)
    width = cfg.plotting.double_col_width_in
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.85), sharey=False)

    datasets = [
        (regime1_data, "(a) Regime 1: Abrupt i.i.d. Shocks"),
        (regime2_data, "(b) Regime 2: Structural Shift (i.i.d. $\\leftrightarrow$ GE)"),
    ]

    handles = []
    labels = []
    for ax_idx, (data, title) in enumerate(datasets):
        ax = axes[ax_idx]
        controllers = [str(c) for c in data["controllers"].tolist()]
        T = data["regret"].shape[2]
        t_axis = np.arange(1, T + 1)

        for c_idx, name in enumerate(controllers):
            cum_regret = np.cumsum(data["regret"][c_idx], axis=1)
            mean_cr, ci_cr = mean_and_ci(cum_regret, cfg.metrics.ci_level)
            color = cfg.plotting.palette.get(name, None)
            line, = ax.plot(
                t_axis,
                mean_cr,
                label=name,
                color=color,
                linestyle=LINE_STYLES.get(name, "-"),
                linewidth=LINE_WIDTHS.get(name, 1.4),
            )
            ax.fill_between(
                t_axis,
                np.maximum(0.0, mean_cr - ci_cr),
                mean_cr + ci_cr,
                color=color,
                alpha=0.18,
                linewidth=0.0,
            )
            if ax_idx == 0:
                handles.append(line)
                labels.append(name)

        _annotate_shifts(ax, data, y_frac=0.97, compact=(n_panels >= 3))
        ax.set_title(title)
        ax.set_xlabel("Generation $t$")
        ax.set_xlim(1, T)
        ax.set_ylim(bottom=0.0)
        if ax_idx == 0:
            ax.set_ylabel("Cumulative Dynamic Regret")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, Path(fig_dir), "fig_regret_regimes", cfg)


def plot_rate_goodput_regime(
    data: dict[str, np.ndarray],
    regime_slug: str,
    cfg: Config,
    fig_dir: str | Path,
) -> list[Path]:
    """2-panel plot of rolling effective code rate R_t and realized goodput G_t."""
    _configure_matplotlib(cfg)
    width = cfg.plotting.double_col_width_in
    W = cfg.plotting.rolling_window
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.85), sharex=True)

    controllers = [str(c) for c in data["controllers"].tolist()]
    T = data["rate"].shape[2]
    t_axis = np.arange(1, T + 1)
    shannon_cap = data["shannon_capacity"]
    oracle_rate = data["oracle_rate"]

    # Panel (a): Effective Code Rate R_t
    ax_rate = axes[0]
    cap_line, = ax_rate.plot(
        t_axis,
        shannon_cap,
        color="#666666",
        linestyle="-",
        linewidth=1.2,
        alpha=0.85,
        label="Shannon Capacity $C_t$",
    )
    handles = [cap_line]
    labels = ["Shannon $C_t$"]

    for c_idx, name in enumerate(controllers):
        if name == "Oracle":
            line, = ax_rate.plot(
                t_axis,
                oracle_rate,
                color=cfg.plotting.palette.get(name, "#000000"),
                linestyle="--",
                linewidth=1.35,
                label="Oracle $R_t^*$",
            )
            handles.append(line)
            labels.append("Oracle")
            continue
        roll_r = rolling_mean_2d(data["rate"][c_idx], W)
        mean_r, ci_r = mean_and_ci(roll_r, cfg.metrics.ci_level)
        color = cfg.plotting.palette.get(name, None)
        line, = ax_rate.plot(
            t_axis,
            mean_r,
            color=color,
            linestyle=LINE_STYLES.get(name, "-"),
            linewidth=LINE_WIDTHS.get(name, 1.4),
            label=name,
        )
        ax_rate.fill_between(t_axis, mean_r - ci_r, mean_r + ci_r, color=color, alpha=0.14, linewidth=0.0)
        handles.append(line)
        labels.append(name)

    _annotate_shifts(ax_rate, data, y_frac=0.97)
    ax_rate.set_title("(a) Rolling Effective Code Rate $R_t$")
    ax_rate.set_xlabel("Generation $t$")
    ax_rate.set_ylabel("Effective Code Rate $R_t = K / (K + a_t)$")
    ax_rate.set_xlim(1, T)
    ax_rate.set_ylim(0.45, 1.08)

    # Panel (b): Realized Goodput G_t
    ax_gp = axes[1]
    ax_gp.plot(
        t_axis,
        shannon_cap,
        color="#666666",
        linestyle="-",
        linewidth=1.2,
        alpha=0.85,
    )
    for c_idx, name in enumerate(controllers):
        roll_g = rolling_mean_2d(data["goodput"][c_idx], W)
        mean_g, ci_g = mean_and_ci(roll_g, cfg.metrics.ci_level)
        color = cfg.plotting.palette.get(name, None)
        ax_gp.plot(
            t_axis,
            mean_g,
            color=color,
            linestyle=LINE_STYLES.get(name, "-"),
            linewidth=LINE_WIDTHS.get(name, 1.4),
        )
        ax_gp.fill_between(
            t_axis,
            np.maximum(0.0, mean_g - ci_g),
            mean_g + ci_g,
            color=color,
            alpha=0.14,
            linewidth=0.0,
        )

    _annotate_shifts(ax_gp, data, y_frac=0.97)
    ax_gp.set_title("(b) Rolling Realized Goodput $G_t = S_t R_t$")
    ax_gp.set_xlabel("Generation $t$")
    ax_gp.set_ylabel("Realized Goodput $G_t$")
    ax_gp.set_xlim(1, T)
    ax_gp.set_ylim(0.0, 1.12)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, Path(fig_dir), f"fig_rate_goodput_{regime_slug}", cfg)


def plot_redundancy_trajectories(
    regime1_data: dict[str, np.ndarray],
    regime2_data: dict[str, np.ndarray],
    cfg: Config,
    fig_dir: str | Path,
) -> list[Path]:
    """2-panel rolling selected redundancy a_t vs. Oracle a_t* with dLinUCB reset density."""
    _configure_matplotlib(cfg)
    width = cfg.plotting.double_col_width_in
    W = cfg.plotting.rolling_window
    fig, axes = plt.subplots(1, 2, figsize=(width, 3.0), sharey=True)

    datasets = [
        (regime1_data, "(a) Regime 1: Abrupt i.i.d. Shocks"),
        (regime2_data, "(b) Regime 2: Structural Shift (i.i.d. $\\leftrightarrow$ GE)"),
    ]

    handles = []
    labels = []
    reset_handle = None

    for ax_idx, (data, title) in enumerate(datasets):
        ax = axes[ax_idx]
        controllers = [str(c) for c in data["controllers"].tolist()]
        T = data["action"].shape[2]
        n_runs = data["action"].shape[1]
        t_axis = np.arange(1, T + 1)

        # Oracle step trajectory
        oracle_a = data["oracle_action"]
        line_o, = ax.step(
            t_axis,
            oracle_a,
            where="post",
            color=cfg.plotting.palette.get("Oracle", "#000000"),
            linestyle="--",
            linewidth=1.4,
            label="Oracle $a_t^*$",
            zorder=5,
        )
        if ax_idx == 0:
            handles.append(line_o)
            labels.append("Oracle $a_t^*$")

        for c_idx, name in enumerate(controllers):
            if name == "Oracle":
                continue
            roll_a = rolling_mean_2d(data["action"][c_idx].astype(np.float64), W)
            mean_a, ci_a = mean_and_ci(roll_a, cfg.metrics.ci_level)
            color = cfg.plotting.palette.get(name, None)
            line, = ax.plot(
                t_axis,
                mean_a,
                color=color,
                linestyle=LINE_STYLES.get(name, "-"),
                linewidth=LINE_WIDTHS.get(name, 1.4),
                label=name,
                zorder=4,
            )
            ax.fill_between(t_axis, mean_a - ci_a, mean_a + ci_a, color=color, alpha=0.14, linewidth=0.0)
            if ax_idx == 0:
                handles.append(line)
                labels.append(name)

        # Annotate dLinUCB reset density on a subtle twin y-axis
        reset_events = data.get("dlinucb_reset_events", np.zeros((0, 3), dtype=np.int64))
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        bin_width = 25
        bins = np.arange(0, T + bin_width, bin_width)
        if reset_events.size > 0:
            counts, edges = np.histogram(reset_events[:, 1], bins=bins)
            density = counts.astype(np.float64) / float(max(n_runs, 1))
        else:
            edges = bins
            density = np.zeros(len(bins) - 1, dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bars = ax2.bar(
            centers,
            density,
            width=bin_width * 0.85,
            color=cfg.plotting.palette.get("dLinUCB", "#D55E00"),
            alpha=0.22,
            zorder=1,
            label="dLinUCB Resets/Run",
        )
        if ax_idx == 0:
            reset_handle = bars
        max_d = float(np.max(density)) if density.size > 0 else 0.0
        ax2.set_ylim(0.0, max(1.0, max_d * 2.6))
        if ax_idx == 1:
            ax2.set_ylabel("dLinUCB Resets / Run (25-gen bin)", color="#9A3B00")
        else:
            ax2.set_yticklabels([])
        ax2.tick_params(axis="y", colors="#9A3B00", labelsize=7.5)

        _annotate_shifts(ax, data, y_frac=0.97, compact=(n_panels >= 3))
        ax.set_title(title)
        ax.set_xlabel("Generation $t$")
        ax.set_xlim(1, T)
        ax.set_ylim(0, max(cfg.rlnc.actions) + 3.5)
        ax.set_yticks(cfg.rlnc.actions)
        if ax_idx == 0:
            ax.set_ylabel("Selected Redundancy $a_t$")

    if reset_handle is not None:
        handles.append(reset_handle)
        labels.append("dLinUCB Resets")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, Path(fig_dir), "fig_redundancy_trajectories", cfg)


def plot_ablations(
    ablation_payload: dict[str, Any],
    cfg: Config,
    fig_dir: str | Path,
) -> list[Path]:
    """3-panel ablation figure: (a) 2D vs 4D features, (b) D-LinUCB gamma, (c) dLinUCB delta_b."""
    _configure_matplotlib(cfg)
    width = cfg.plotting.double_col_width_in
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.75))

    # Panel (a): 2D vs 4D cumulative regret for online linear controllers
    ax_a = axes[0]
    feat_recs = ablation_payload["feature_ablation"]
    lookup = {(r["regime"], r["feature_mode"], r["controller"]): r for r in feat_recs}
    online_ctrls = ["LinUCB", "D-LinUCB", "dLinUCB"]
    x_pos = np.arange(len(online_ctrls))
    bar_w = 0.19

    combos = [
        ("regime_1", "2d", "R1 2D", "#A6CEE3", "//"),
        ("regime_1", "4d", "R1 4D", "#1F78B4", ""),
        ("regime_2", "2d", "R2 2D", "#B2DF8A", "//"),
        ("regime_2", "4d", "R2 4D", "#33A02C", ""),
    ]
    for i, (reg, mode, lbl, col, hatch) in enumerate(combos):
        means = [lookup[(reg, mode, c)]["regret_mean"] for c in online_ctrls]
        stds = [lookup[(reg, mode, c)]["regret_std"] for c in online_ctrls]
        offset = (i - 1.5) * bar_w
        ax_a.bar(
            x_pos + offset,
            means,
            width=bar_w,
            yerr=stds,
            capsize=2.0,
            color=col,
            hatch=hatch,
            edgecolor="#333333",
            linewidth=0.5,
            label=lbl,
            error_kw={"elinewidth": 0.7},
        )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(online_ctrls, fontsize=7.8)
    ax_a.set_ylabel("Cumulative Regret$(T)$")
    ax_a.set_title("(a) 2D vs. 4D Features")
    ax_a.legend(fontsize=6.5, ncol=2, frameon=False, loc="upper left")

    # Panel (b): D-LinUCB sensitivity to gamma
    ax_b = axes[1]
    gamma_recs = ablation_payload["d_linucb_gamma"]
    for reg, lbl, col, marker in [
        ("regime_1", "Regime 1", cfg.plotting.palette.get("D-LinUCB", "#009E73"), "o"),
        ("regime_2", "Regime 2", cfg.plotting.palette.get("LinUCB", "#56B4E9"), "s"),
    ]:
        sub = sorted([r for r in gamma_recs if r["regime"] == reg], key=lambda r: r["param_value"])
        xs = [r["param_value"] for r in sub]
        ys = [r["regret_mean"] for r in sub]
        es = [r["regret_std"] for r in sub]
        ax_b.errorbar(xs, ys, yerr=es, marker=marker, markersize=4.5, capsize=2.5, linewidth=1.4, color=col, label=lbl)
    ax_b.set_xlabel("Discount Factor $\\gamma$")
    ax_b.set_ylabel("Cumulative Regret$(T)$")
    ax_b.set_title("(b) D-LinUCB Sensitivity ($\\gamma$)")
    ax_b.legend(fontsize=7.0, frameon=False)

    # Panel (c): dLinUCB sensitivity to delta_b
    ax_c = axes[2]
    db_recs = ablation_payload["det_linucb_delta_b"]
    for reg, lbl, col, marker in [
        ("regime_1", "Regime 1", cfg.plotting.palette.get("dLinUCB", "#D55E00"), "o"),
        ("regime_2", "Regime 2", cfg.plotting.palette.get("Offline-UCB1", "#E69F00"), "s"),
    ]:
        sub = sorted([r for r in db_recs if r["regime"] == reg], key=lambda r: r["param_value"])
        xs = [r["param_value"] for r in sub]
        ys = [r["regret_mean"] for r in sub]
        es = [r["regret_std"] for r in sub]
        ax_c.errorbar(xs, ys, yerr=es, marker=marker, markersize=4.5, capsize=2.5, linewidth=1.4, color=col, label=lbl)
    ax_c.set_xlabel("Reset Threshold $\\delta_b$")
    ax_c.set_ylabel("Cumulative Regret$(T)$")
    ax_c.set_title("(c) dLinUCB Sensitivity ($\\delta_b$)")
    ax_c.legend(fontsize=7.0, frameon=False)

    fig.tight_layout()
    return _save_figure(fig, Path(fig_dir), "fig_ablations", cfg)


def plot_qos_violation_and_trajectories(
    data: dict[str, np.ndarray],
    regime_slug: str,
    cfg: Config,
    fig_dir: str | Path,
) -> list[Path]:
    """3-panel QoS figure: (a) Cumulative Reliability Violation V(t), (b) Rolling Rate R_t, (c) Redundancy a_t."""
    _configure_matplotlib(cfg)
    width = cfg.plotting.double_col_width_in
    W = cfg.plotting.rolling_window
    tau_rel = float(data["tau_rel"])
    controllers = [str(c) for c in data["controllers"].tolist()]
    T = data["rate"].shape[2]
    n_runs = data["rate"].shape[1]
    t_axis = np.arange(1, T + 1)

    fig, axes = plt.subplots(1, 3, figsize=(width, 2.75), sharex=True)
    ax_v, ax_r, ax_a = axes

    handles = []
    labels = []

    # Panel (a): Cumulative Reliability Violation V(t)
    for c_idx, name in enumerate(controllers):
        display_name = DISPLAY_NAMES.get(name, name)
        viol = np.maximum(0.0, tau_rel - data["p_succ_chosen"][c_idx])
        cum_v = np.cumsum(viol, axis=1)
        mean_v, ci_v = mean_and_ci(cum_v, cfg.metrics.ci_level)
        color = cfg.plotting.palette.get(name, None)
        line, = ax_v.plot(
            t_axis,
            mean_v,
            color=color,
            linestyle=LINE_STYLES.get(name, "-"),
            linewidth=LINE_WIDTHS.get(name, 1.4),
            label=display_name,
        )
        ax_v.fill_between(t_axis, np.maximum(0.0, mean_v - ci_v), mean_v + ci_v, color=color, alpha=0.16, linewidth=0.0)
        handles.append(line)
        labels.append(display_name)
    _annotate_shifts(ax_v, data, y_frac=0.97, compact=True)
    ax_v.set_title("(a) Cum. Reliability Violation $V(t)$")
    ax_v.set_xlabel("Generation $t$")
    ax_v.set_ylabel(f"Cum. Violation ($\\tau_{{\\mathrm{{rel}}}}={tau_rel:.2f}$)")
    ax_v.set_xlim(1, T)
    ax_v.set_ylim(bottom=0.0)

    # Panel (b): Rolling Effective Code Rate R_t
    for c_idx, name in enumerate(controllers):
        color = cfg.plotting.palette.get(name, None)
        if name == "Oracle":
            ax_r.step(t_axis, data["oracle_rate"], where="post", color=color, linestyle="--", linewidth=1.35)
            continue
        roll_r = rolling_mean_2d(data["rate"][c_idx], W)
        mean_r, ci_r = mean_and_ci(roll_r, cfg.metrics.ci_level)
        ax_r.plot(t_axis, mean_r, color=color, linestyle=LINE_STYLES.get(name, "-"), linewidth=LINE_WIDTHS.get(name, 1.4))
        ax_r.fill_between(t_axis, mean_r - ci_r, mean_r + ci_r, color=color, alpha=0.14, linewidth=0.0)
    _annotate_shifts(ax_r, data, y_frac=0.97, compact=True)
    ax_r.set_title("(b) Rolling Code Rate $R_t$")
    ax_r.set_xlabel("Generation $t$")
    ax_r.set_ylabel("Code Rate $R_t$")
    ax_r.set_ylim(0.45, 1.08)

    # Panel (c): Rolling Redundancy a_t + Dynamic LinUCB reset density
    ax_a.step(
        t_axis,
        data["oracle_action"],
        where="post",
        color=cfg.plotting.palette.get("Oracle", "#000000"),
        linestyle="--",
        linewidth=1.35,
        zorder=5,
    )
    for c_idx, name in enumerate(controllers):
        if name == "Oracle":
            continue
        roll_a = rolling_mean_2d(data["action"][c_idx].astype(np.float64), W)
        mean_a, ci_a = mean_and_ci(roll_a, cfg.metrics.ci_level)
        color = cfg.plotting.palette.get(name, None)
        ax_a.plot(t_axis, mean_a, color=color, linestyle=LINE_STYLES.get(name, "-"), linewidth=LINE_WIDTHS.get(name, 1.4), zorder=4)
        ax_a.fill_between(t_axis, mean_a - ci_a, mean_a + ci_a, color=color, alpha=0.14, linewidth=0.0)

    reset_events = data.get("dlinucb_reset_events", np.zeros((0, 3), dtype=np.int64))
    ax2 = ax_a.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    bin_width = max(25, T // 60)
    bins = np.arange(0, T + bin_width, bin_width)
    if reset_events.size > 0:
        counts, edges = np.histogram(reset_events[:, 1], bins=bins)
        density = counts.astype(np.float64) / float(max(n_runs, 1))
    else:
        edges = bins
        density = np.zeros(len(bins) - 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax2.bar(
        centers,
        density,
        width=bin_width * 0.85,
        color=cfg.plotting.palette.get("dLinUCB", "#D55E00"),
        alpha=0.22,
        zorder=1,
    )
    max_d = float(np.max(density)) if density.size > 0 else 0.0
    ax2.set_ylim(0.0, max(1.0, max_d * 2.6))
    ax2.set_ylabel("Dynamic LinUCB Resets/Run", color="#9A3B00", fontsize=7.5)
    ax2.tick_params(axis="y", colors="#9A3B00", labelsize=7.0)

    _annotate_shifts(ax_a, data, y_frac=0.97, compact=True)
    ax_a.set_title("(c) Selected Redundancy $a_t$")
    ax_a.set_xlabel("Generation $t$")
    ax_a.set_ylabel("Redundancy $a_t$")
    ax_a.set_ylim(0, max(cfg.rlnc.actions) + 3.5)
    ax_a.set_yticks(cfg.rlnc.actions)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, Path(fig_dir), f"fig_qos_{regime_slug}", cfg)


def plot_goodput_regret_multi(
    datasets: list[tuple[str, dict[str, np.ndarray]]],
    cfg: Config,
    fig_dir: str | Path,
) -> list[Path]:
    """Multi-panel cumulative expected goodput regret plot across regimes."""
    _configure_matplotlib(cfg)
    n_panels = len(datasets)
    width = cfg.plotting.double_col_width_in
    fig, axes = plt.subplots(1, n_panels, figsize=(width, 2.75), sharey=False)
    if n_panels == 1:
        axes = [axes]

    handles = []
    labels = []
    for ax_idx, (title, data) in enumerate(datasets):
        ax = axes[ax_idx]
        controllers = [str(c) for c in data["controllers"].tolist()]
        T = data["exp_goodput_chosen"].shape[2]
        t_axis = np.arange(1, T + 1)
        opt_gp = data["exp_goodput_opt"]

        for c_idx, name in enumerate(controllers):
            inst_reg = opt_gp[None, :] - data["exp_goodput_chosen"][c_idx]
            cum_reg = np.cumsum(inst_reg, axis=1)
            mean_cr, ci_cr = mean_and_ci(cum_reg, cfg.metrics.ci_level)
            color = cfg.plotting.palette.get(name, None)
            line, = ax.plot(
                t_axis,
                mean_cr,
                color=color,
                linestyle=LINE_STYLES.get(name, "-"),
                linewidth=LINE_WIDTHS.get(name, 1.4),
                label=name,
            )
            ax.fill_between(
                t_axis,
                np.maximum(0.0, mean_cr - ci_cr),
                mean_cr + ci_cr,
                color=color,
                alpha=0.16,
                linewidth=0.0,
            )
            if ax_idx == 0:
                handles.append(line)
                labels.append(name)

        _annotate_shifts(ax, data, y_frac=0.97, compact=(n_panels >= 3))
        ax.set_title(title)
        ax.set_xlabel("Generation $t$")
        ax.set_xlim(1, T)
        ax.set_ylim(bottom=0.0)
        if ax_idx == 0:
            ax.set_ylabel("Cum. Expected Goodput Regret")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, Path(fig_dir), "fig_goodput_regret", cfg)


def plot_redundancy_multi(
    datasets: list[tuple[str, dict[str, np.ndarray]]],
    cfg: Config,
    fig_dir: str | Path,
    stem: str = "fig_redundancy_multi",
) -> list[Path]:
    """Multi-panel rolling redundancy a_t vs. Oracle a_t* with dLinUCB reset density."""
    _configure_matplotlib(cfg)
    n_panels = len(datasets)
    width = cfg.plotting.double_col_width_in
    W = cfg.plotting.rolling_window
    fig, axes = plt.subplots(1, n_panels, figsize=(width, 2.85), sharey=True)
    if n_panels == 1:
        axes = [axes]

    handles = []
    labels = []
    for ax_idx, (title, data) in enumerate(datasets):
        ax = axes[ax_idx]
        controllers = [str(c) for c in data["controllers"].tolist()]
        T = data["action"].shape[2]
        n_runs = data["action"].shape[1]
        t_axis = np.arange(1, T + 1)

        line_o, = ax.step(
            t_axis,
            data["oracle_action"],
            where="post",
            color=cfg.plotting.palette.get("Oracle", "#000000"),
            linestyle="--",
            linewidth=1.35,
            zorder=5,
        )
        if ax_idx == 0:
            handles.append(line_o)
            labels.append("Oracle $a_t^*$")

        for c_idx, name in enumerate(controllers):
            if name == "Oracle":
                continue
            roll_a = rolling_mean_2d(data["action"][c_idx].astype(np.float64), W)
            mean_a, ci_a = mean_and_ci(roll_a, cfg.metrics.ci_level)
            color = cfg.plotting.palette.get(name, None)
            line, = ax.plot(
                t_axis,
                mean_a,
                color=color,
                linestyle=LINE_STYLES.get(name, "-"),
                linewidth=LINE_WIDTHS.get(name, 1.4),
                zorder=4,
            )
            ax.fill_between(t_axis, mean_a - ci_a, mean_a + ci_a, color=color, alpha=0.14, linewidth=0.0)
            if ax_idx == 0:
                handles.append(line)
                labels.append(name)

        reset_events = data.get("dlinucb_reset_events", np.zeros((0, 3), dtype=np.int64))
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        bin_width = max(25, T // 60)
        bins = np.arange(0, T + bin_width, bin_width)
        if reset_events.size > 0:
            counts, edges = np.histogram(reset_events[:, 1], bins=bins)
            density = counts.astype(np.float64) / float(max(n_runs, 1))
        else:
            edges = bins
            density = np.zeros(len(bins) - 1, dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax2.bar(
            centers,
            density,
            width=bin_width * 0.85,
            color=cfg.plotting.palette.get("dLinUCB", "#D55E00"),
            alpha=0.22,
            zorder=1,
        )
        max_d = float(np.max(density)) if density.size > 0 else 0.0
        ax2.set_ylim(0.0, max(1.0, max_d * 2.6))
        if ax_idx == n_panels - 1:
            ax2.set_ylabel("dLinUCB Resets/Run", color="#9A3B00", fontsize=7.5)
        else:
            ax2.set_yticklabels([])
        ax2.tick_params(axis="y", colors="#9A3B00", labelsize=7.0)

        _annotate_shifts(ax, data, y_frac=0.97, compact=(n_panels >= 3))
        ax.set_title(title)
        ax.set_xlabel("Generation $t$")
        ax.set_xlim(1, T)
        ax.set_ylim(0, max(cfg.rlnc.actions) + 3.5)
        ax.set_yticks(cfg.rlnc.actions)
        if ax_idx == 0:
            ax.set_ylabel("Selected Redundancy $a_t$")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout()
    return _save_figure(fig, Path(fig_dir), stem, cfg)
