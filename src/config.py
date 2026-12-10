"""Configuration dataclasses, YAML loader, and validator."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    name: str
    output_dir: str
    n_runs: int
    base_seed: int
    n_jobs: int
    save_raw_traces: bool


VALID_OBJECTIVE_MODES = {"scalarized", "qos_constrained", "decoupled_goodput", "direct_goodput"}


@dataclass
class ObjectiveConfig:
    mode: str
    tau_rel: float
    run_modes: list[str]


@dataclass
class RLNCConfig:
    K: int
    q: int
    actions: list[int]
    eta: float


@dataclass
class ContextConfig:
    feature_mode: str
    p_init: float
    alpha_p: float
    p_max: float

    @property
    def dim(self) -> int:
        if self.feature_mode in ("4d", "poly4"):
            return 4
        if self.feature_mode == "2d":
            return 2
        raise ValueError(f"Unsupported feature_mode: '{self.feature_mode}'.")


@dataclass
class MetricsConfig:
    adapt_window: int
    adapt_tol: float
    adapt_sustain: int
    ci_level: float
    adapt_arm_acc: float = 0.80


@dataclass
class LinUCBConfig:
    lam: float
    alpha: float


@dataclass
class DLinUCBConfig:
    lam: float
    alpha: float
    gamma: float


@dataclass
class DetLinUCBConfig:
    lam: float
    alpha: float
    tau: int
    alpha_det: float
    eps0: float
    delta_b: float


@dataclass
class WarmStartConfig:
    enabled: bool
    p_range: tuple[float, float]
    episodes_per_arm: int
    prior_lam: float
    train_seed: int
    det_reset_to_prior: bool


@dataclass
class OfflineUCB1Config:
    n_bins: int
    p_range: tuple[float, float]
    episodes_per_bin: int
    train_seed: int
    ucb_c: float


@dataclass
class ControllersConfig:
    warm_start: WarmStartConfig
    linucb: LinUCBConfig
    d_linucb: DLinUCBConfig
    det_linucb: DetLinUCBConfig
    offline_ucb1: OfflineUCB1Config


@dataclass
class PhaseConfig:
    name: str
    channel_type: str
    length: int
    p: float | None = None
    p_G: float | None = None
    p_B: float | None = None
    p_GB: float | None = None
    p_BG: float | None = None
    reset_state_per_gen: bool = True


@dataclass
class RegimeConfig:
    name: str
    label: str
    phases: list[PhaseConfig]

    @property
    def horizon(self) -> int:
        return sum(phase.length for phase in self.phases)


@dataclass
class AblationsConfig:
    feature_modes: list[str]
    warm_start_modes: list[bool]
    d_linucb_gammas: list[float]
    det_linucb_delta_bs: list[float]
    alpha_grid: list[float]


@dataclass
class PlottingConfig:
    dpi: int
    formats: list[str]
    font_family: str
    single_col_width_in: float
    double_col_width_in: float
    rolling_window: int
    palette: dict[str, str]


@dataclass
class Config:
    experiment: ExperimentConfig
    rlnc: RLNCConfig
    objective: ObjectiveConfig
    context: ContextConfig
    metrics: MetricsConfig
    controllers: ControllersConfig
    regimes: dict[str, RegimeConfig]
    ablations: AblationsConfig
    plotting: PlottingConfig

    def copy(self) -> Config:
        return copy.deepcopy(self)


def _require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{key}' in config section '{section}'.")
    return mapping[key]


def _validate_prob(val: float, name: str, allow_one: bool = True) -> None:
    upper_ok = val <= 1.0 if allow_one else val < 1.0
    if not (0.0 <= val and upper_ok):
        bound = "[0, 1]" if allow_one else "[0, 1)"
        raise ValueError(f"Config parameter '{name}' must be in {bound}, got {val}.")


def validate_config(cfg: Config) -> None:
    if cfg.experiment.n_runs <= 0:
        raise ValueError("experiment.n_runs must be positive.")
    if cfg.experiment.n_jobs <= 0:
        raise ValueError("experiment.n_jobs must be positive.")

    if cfg.rlnc.K <= 0:
        raise ValueError("rlnc.K must be positive.")
    if cfg.rlnc.q < 2:
        raise ValueError("rlnc.q must be >= 2.")
    if not cfg.rlnc.actions or any(a < 0 for a in cfg.rlnc.actions):
        raise ValueError("rlnc.actions must be a non-empty list of non-negative integers.")
    if cfg.rlnc.eta < 0.0:
        raise ValueError("rlnc.eta must be non-negative.")

    if cfg.objective.mode not in VALID_OBJECTIVE_MODES:
        raise ValueError(
            f"objective.mode must be one of {sorted(VALID_OBJECTIVE_MODES)}, "
            f"got '{cfg.objective.mode}'."
        )
    if not (0.0 < cfg.objective.tau_rel <= 1.0):
        raise ValueError(f"objective.tau_rel must be in (0, 1], got {cfg.objective.tau_rel}.")
    for rm in cfg.objective.run_modes:
        if rm not in VALID_OBJECTIVE_MODES:
            raise ValueError(
                f"objective.run_modes contains unsupported mode '{rm}'."
            )

    if cfg.context.feature_mode not in ("2d", "4d", "poly4"):
        raise ValueError(
            f"context.feature_mode must be '2d', '4d', or 'poly4', got '{cfg.context.feature_mode}'."
        )
    _validate_prob(cfg.context.p_init, "context.p_init", allow_one=False)
    if not (0.0 < cfg.context.alpha_p <= 1.0):
        raise ValueError("context.alpha_p must be in (0, 1].")
    if not (0.0 < cfg.context.p_max < 1.0):
        raise ValueError("context.p_max must be in (0, 1).")

    if cfg.metrics.adapt_window <= 0:
        raise ValueError("metrics.adapt_window must be positive.")
    if cfg.metrics.adapt_tol < 0.0:
        raise ValueError("metrics.adapt_tol must be non-negative.")
    if cfg.metrics.adapt_sustain <= 0:
        raise ValueError("metrics.adapt_sustain must be positive.")
    if not (0.0 < cfg.metrics.adapt_arm_acc <= 1.0):
        raise ValueError("metrics.adapt_arm_acc must be in (0, 1].")
    if not (0.0 < cfg.metrics.ci_level < 1.0):
        raise ValueError("metrics.ci_level must be in (0, 1).")

    ws_lo, ws_hi = cfg.controllers.warm_start.p_range
    if (
        cfg.controllers.warm_start.episodes_per_arm <= 0
        or cfg.controllers.warm_start.prior_lam <= 0.0
        or not (0.0 <= ws_lo < ws_hi < 1.0)
    ):
        raise ValueError("Invalid controllers.warm_start parameters.")
    if cfg.controllers.linucb.lam <= 0.0 or cfg.controllers.linucb.alpha < 0.0:
        raise ValueError("Invalid controllers.linucb parameters.")
    if (
        cfg.controllers.d_linucb.lam <= 0.0
        or cfg.controllers.d_linucb.alpha < 0.0
        or not (0.0 < cfg.controllers.d_linucb.gamma <= 1.0)
    ):
        raise ValueError("Invalid controllers.d_linucb parameters.")
    if (
        cfg.controllers.det_linucb.lam <= 0.0
        or cfg.controllers.det_linucb.alpha < 0.0
        or cfg.controllers.det_linucb.tau <= 0
        or cfg.controllers.det_linucb.alpha_det < 0.0
        or cfg.controllers.det_linucb.eps0 < 0.0
        or not (0.0 < cfg.controllers.det_linucb.delta_b <= 1.0)
    ):
        raise ValueError("Invalid controllers.det_linucb parameters.")
    p_lo, p_hi = cfg.controllers.offline_ucb1.p_range
    if (
        cfg.controllers.offline_ucb1.n_bins <= 0
        or cfg.controllers.offline_ucb1.episodes_per_bin <= 0
        or not (0.0 <= p_lo < p_hi < 1.0)
        or cfg.controllers.offline_ucb1.ucb_c < 0.0
    ):
        raise ValueError("Invalid controllers.offline_ucb1 parameters.")

    if not cfg.regimes:
        raise ValueError("At least one regime must be defined in config.regimes.")
    for r_name, regime in cfg.regimes.items():
        if not regime.phases:
            raise ValueError(f"Regime '{r_name}' must contain at least one phase.")
        for phase in regime.phases:
            if phase.length <= 0:
                raise ValueError(f"Phase '{phase.name}' in '{r_name}' must have positive length.")
            if phase.channel_type == "iid":
                if phase.p is None:
                    raise ValueError(f"i.i.d. phase '{phase.name}' requires parameter 'p'.")
                _validate_prob(phase.p, f"{r_name}.{phase.name}.p", allow_one=False)
            elif phase.channel_type == "gilbert_elliott":
                for fld in ("p_G", "p_B", "p_GB", "p_BG"):
                    val = getattr(phase, fld)
                    if val is None:
                        raise ValueError(
                            f"Gilbert-Elliott phase '{phase.name}' requires parameter '{fld}'."
                        )
                    _validate_prob(val, f"{r_name}.{phase.name}.{fld}", allow_one=True)
                assert phase.p_GB is not None and phase.p_BG is not None
                if phase.p_GB + phase.p_BG <= 0.0:
                    raise ValueError(
                        f"Gilbert-Elliott phase '{phase.name}' requires p_GB + p_BG > 0."
                    )
            else:
                raise ValueError(
                    f"Unsupported channel_type '{phase.channel_type}' in phase '{phase.name}'."
                )


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file '{cfg_path}' must parse to a YAML mapping.")

    exp_raw = _require(raw, "experiment", "root")
    experiment = ExperimentConfig(
        name=str(_require(exp_raw, "name", "experiment")),
        output_dir=str(_require(exp_raw, "output_dir", "experiment")),
        n_runs=int(_require(exp_raw, "n_runs", "experiment")),
        base_seed=int(_require(exp_raw, "base_seed", "experiment")),
        n_jobs=int(_require(exp_raw, "n_jobs", "experiment")),
        save_raw_traces=bool(_require(exp_raw, "save_raw_traces", "experiment")),
    )

    rlnc_raw = _require(raw, "rlnc", "root")
    rlnc = RLNCConfig(
        K=int(_require(rlnc_raw, "K", "rlnc")),
        q=int(_require(rlnc_raw, "q", "rlnc")),
        actions=[int(a) for a in _require(rlnc_raw, "actions", "rlnc")],
        eta=float(_require(rlnc_raw, "eta", "rlnc")),
    )

    obj_raw = raw.get("objective", {})
    objective = ObjectiveConfig(
        mode=str(obj_raw.get("mode", "scalarized")),
        tau_rel=float(obj_raw.get("tau_rel", 0.90)),
        run_modes=[str(m) for m in obj_raw.get("run_modes", ["qos_constrained", "decoupled_goodput"])],
    )

    ctx_raw = _require(raw, "context", "root")
    context = ContextConfig(
        feature_mode=str(_require(ctx_raw, "feature_mode", "context")),
        p_init=float(_require(ctx_raw, "p_init", "context")),
        alpha_p=float(_require(ctx_raw, "alpha_p", "context")),
        p_max=float(_require(ctx_raw, "p_max", "context")),
    )

    met_raw = _require(raw, "metrics", "root")
    metrics = MetricsConfig(
        adapt_window=int(_require(met_raw, "adapt_window", "metrics")),
        adapt_tol=float(_require(met_raw, "adapt_tol", "metrics")),
        adapt_sustain=int(_require(met_raw, "adapt_sustain", "metrics")),
        ci_level=float(_require(met_raw, "ci_level", "metrics")),
        adapt_arm_acc=float(met_raw.get("adapt_arm_acc", 0.80)),
    )

    ctrl_raw = _require(raw, "controllers", "root")
    ws_raw = _require(ctrl_raw, "warm_start", "controllers")
    ws_p_range_raw = _require(ws_raw, "p_range", "controllers.warm_start")
    if len(ws_p_range_raw) != 2:
        raise ValueError("controllers.warm_start.p_range must have length 2.")
    lin_raw = _require(ctrl_raw, "linucb", "controllers")
    dlin_raw = _require(ctrl_raw, "d_linucb", "controllers")
    det_raw = _require(ctrl_raw, "det_linucb", "controllers")
    off_raw = _require(ctrl_raw, "offline_ucb1", "controllers")
    p_range_raw = _require(off_raw, "p_range", "controllers.offline_ucb1")
    if len(p_range_raw) != 2:
        raise ValueError("controllers.offline_ucb1.p_range must have length 2.")
    controllers = ControllersConfig(
        warm_start=WarmStartConfig(
            enabled=bool(_require(ws_raw, "enabled", "controllers.warm_start")),
            p_range=(float(ws_p_range_raw[0]), float(ws_p_range_raw[1])),
            episodes_per_arm=int(_require(ws_raw, "episodes_per_arm", "controllers.warm_start")),
            prior_lam=float(_require(ws_raw, "prior_lam", "controllers.warm_start")),
            train_seed=int(_require(ws_raw, "train_seed", "controllers.warm_start")),
            det_reset_to_prior=bool(
                _require(ws_raw, "det_reset_to_prior", "controllers.warm_start")
            ),
        ),
        linucb=LinUCBConfig(
            lam=float(_require(lin_raw, "lam", "controllers.linucb")),
            alpha=float(_require(lin_raw, "alpha", "controllers.linucb")),
        ),
        d_linucb=DLinUCBConfig(
            lam=float(_require(dlin_raw, "lam", "controllers.d_linucb")),
            alpha=float(_require(dlin_raw, "alpha", "controllers.d_linucb")),
            gamma=float(_require(dlin_raw, "gamma", "controllers.d_linucb")),
        ),
        det_linucb=DetLinUCBConfig(
            lam=float(_require(det_raw, "lam", "controllers.det_linucb")),
            alpha=float(_require(det_raw, "alpha", "controllers.det_linucb")),
            tau=int(_require(det_raw, "tau", "controllers.det_linucb")),
            alpha_det=float(_require(det_raw, "alpha_det", "controllers.det_linucb")),
            eps0=float(_require(det_raw, "eps0", "controllers.det_linucb")),
            delta_b=float(_require(det_raw, "delta_b", "controllers.det_linucb")),
        ),
        offline_ucb1=OfflineUCB1Config(
            n_bins=int(_require(off_raw, "n_bins", "controllers.offline_ucb1")),
            p_range=(float(p_range_raw[0]), float(p_range_raw[1])),
            episodes_per_bin=int(_require(off_raw, "episodes_per_bin", "controllers.offline_ucb1")),
            train_seed=int(_require(off_raw, "train_seed", "controllers.offline_ucb1")),
            ucb_c=float(_require(off_raw, "ucb_c", "controllers.offline_ucb1")),
        ),
    )

    regimes_raw = _require(raw, "regimes", "root")
    regimes: dict[str, RegimeConfig] = {}
    for r_name, r_data in regimes_raw.items():
        phases: list[PhaseConfig] = []
        for p_data in _require(r_data, "phases", f"regimes.{r_name}"):
            phases.append(
                PhaseConfig(
                    name=str(_require(p_data, "name", f"regimes.{r_name}.phases")),
                    channel_type=str(_require(p_data, "channel_type", f"regimes.{r_name}.phases")),
                    length=int(_require(p_data, "length", f"regimes.{r_name}.phases")),
                    p=float(p_data["p"]) if "p" in p_data else None,
                    p_G=float(p_data["p_G"]) if "p_G" in p_data else None,
                    p_B=float(p_data["p_B"]) if "p_B" in p_data else None,
                    p_GB=float(p_data["p_GB"]) if "p_GB" in p_data else None,
                    p_BG=float(p_data["p_BG"]) if "p_BG" in p_data else None,
                    reset_state_per_gen=bool(p_data.get("reset_state_per_gen", True)),
                )
            )
        regimes[str(r_name)] = RegimeConfig(
            name=str(r_name),
            label=str(_require(r_data, "label", f"regimes.{r_name}")),
            phases=phases,
        )

    abl_raw = _require(raw, "ablations", "root")
    ablations = AblationsConfig(
        feature_modes=[str(m) for m in _require(abl_raw, "feature_modes", "ablations")],
        warm_start_modes=[bool(m) for m in abl_raw.get("warm_start_modes", [False, True])],
        d_linucb_gammas=[float(g) for g in _require(abl_raw, "d_linucb_gammas", "ablations")],
        det_linucb_delta_bs=[
            float(d) for d in _require(abl_raw, "det_linucb_delta_bs", "ablations")
        ],
        alpha_grid=[float(a) for a in _require(abl_raw, "alpha_grid", "ablations")],
    )

    plt_raw = _require(raw, "plotting", "root")
    plotting = PlottingConfig(
        dpi=int(_require(plt_raw, "dpi", "plotting")),
        formats=[str(f) for f in _require(plt_raw, "formats", "plotting")],
        font_family=str(_require(plt_raw, "font_family", "plotting")),
        single_col_width_in=float(_require(plt_raw, "single_col_width_in", "plotting")),
        double_col_width_in=float(_require(plt_raw, "double_col_width_in", "plotting")),
        rolling_window=int(_require(plt_raw, "rolling_window", "plotting")),
        palette={str(k): str(v) for k, v in _require(plt_raw, "palette", "plotting").items()},
    )

    cfg = Config(
        experiment=experiment,
        rlnc=rlnc,
        objective=objective,
        context=context,
        metrics=metrics,
        controllers=controllers,
        regimes=regimes,
        ablations=ablations,
        plotting=plotting,
    )
    validate_config(cfg)
    return cfg
