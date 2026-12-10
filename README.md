# QoS-Constrained Online Learning for Adaptive RLNC Redundancy Control

A Python simulation suite for adaptive redundancy control in finite-blocklength Random Linear Network Coding (RLNC) using non-stationary linear contextual bandits.

## Overview

In open-loop batched RLNC over wireless packet erasure channels, the sender encodes $K = 32$ native packets over $\mathrm{GF}(2^8)$ into $N_t = K + a_t$ coded packets before transmission. Choosing too little redundancy risks decoding failure, while too much wastes code rate.

This repository formulates redundancy selection as **QoS-constrained code-rate maximization** (alongside decoupled goodput, direct goodput, and scalarized modes):
- Bandits learn decoding reliability $P_{\mathrm{succ},t}(a \mid \mathbf{x}_t)$ from binary decoding feedback $S_t \in \{0, 1\}$.
- Code-rate efficiency $R_a = K / (K + a)$ is enforced in action selection by picking the lowest redundancy whose upper confidence bound meets the target reliability SLA ($\tau_{\mathrm{rel}} = 0.90$).
- All experiment parameters, channel schedules, controller hyperparameters, and plotting settings live in a single [`config.yaml`](config.yaml) file.

## Controllers & Channel Regimes

**Controllers:**
- **Finite-Blocklength Oracle:** Exact Binomial PMF (i.i.d.) and 2-state Markov DP (Gilbert–Elliott).
- **Offline-UCB1:** Offline-trained, deployment-frozen tabular UCB1 over discrete erasure-rate bins.
- **LinUCB:** Stationary disjoint linear contextual bandit.
- **D-LinUCB:** Discounted LinUCB with prior-centered exponential forgetting.
- **dLinUCB:** Detection-based LinUCB with sliding-window residual monitoring and change-point resets.

**Non-Stationary Regimes ($T = 3000$, 3 phases of 1000 generations, 30 seeds):**
- **Regime 1 (Abrupt i.i.d. Shocks):** $p_t: 0.05 \to 0.35 \to 0.05$.
- **Regime 2 (Hidden Structural Shift):** i.i.d. $\to$ correlated Gilbert–Elliott bursts $\to$ i.i.d. at constant marginal loss $\bar{p} = 0.18$.
- **Regime 2b (Goodput Shift):** i.i.d. $\leftrightarrow$ Gilbert–Elliott at $\bar{p} = 0.21$.

## Project Structure

```text
├── config.yaml                          # Single source of truth for all experiments
├── requirements.txt                     # Python dependencies
├── pyproject.toml                       # Pytest configuration
├── src/
│   ├── config.py                        # YAML schema loader and validator
│   ├── rlnc.py                          # Exact GF(2^8) full-rank probability, rate, goodput
│   ├── channels.py                      # i.i.d. PEC, Gilbert-Elliott Markov chain, schedules
│   ├── oracle.py                        # Exact Finite-Blocklength Oracle (Binomial + Markov DP)
│   ├── context.py                       # EWMA loss tracker & 2D / Poly4 / 4D feature maps
│   ├── controllers/                     # Oracle, Offline-UCB1, LinUCB, D-LinUCB, dLinUCB, offline prior
│   ├── metrics.py                       # SLA violations, rate regret, over-provisioning, adaptation delay
│   ├── runner.py                        # Seeded Monte Carlo engine with multiprocessing
│   ├── tables.py                        # CSV, JSON, and IEEEtran LaTeX table exporters
│   └── plotting.py                      # Publication-ready PDF/PNG figures
├── scripts/
│   ├── run_objectives.py                # Run QoS-constrained, decoupled goodput, or direct goodput
│   ├── run_main.py                      # Run main Regime 1 & Regime 2 experiments
│   ├── run_qos_ablations.py             # Cold-vs-warm and (gamma, delta_b) QoS ablations
│   ├── run_qos_feature_ablation.py      # 2D vs. 4D polynomial vs. 4D info-theory feature ablation
│   ├── run_qos_erasable_feedback.py     # Reverse-channel erasable feedback evaluation
│   ├── run_ablations.py                 # General feature and hyperparameter sweeps
│   └── generate_artifacts.py            # Regenerate plots & tables from saved .npz outputs
└── tests/
    └── test_simulation.py               # Mathematical and reproducibility unit tests
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run QoS-constrained and decoupled-goodput experiments:
```bash
python scripts/run_objectives.py --config config.yaml
```

Run direct goodput reward (`r_t = G_t`) only:
```bash
python scripts/run_objectives.py --config config.yaml --modes direct_goodput
```

Run QoS ablations (warm-start, features, $\gamma/\delta_b$ sensitivity) and erasable-feedback tests:
```bash
python scripts/run_qos_ablations.py --config config.yaml
python scripts/run_qos_feature_ablation.py --config config.yaml
python scripts/run_qos_erasable_feedback.py --config config.yaml
```

Run verification tests (if `tests/` is included):
```bash
pytest -v
```

## Key Findings

- **Abrupt i.i.d. shocks (Regime 1):** Warm-started online linear controllers (`LinUCB`, `D-LinUCB`, `dLinUCB`) track both transitions within ~26–37 generations (~1–4% SLA violations), avoiding the bin-boundary instability of tabular `Offline-UCB1` (33% violations).
- **Hidden burst shifts (Regime 2):** `Offline-UCB1` and stationary `LinUCB` incur heavy SLA violations (23.1% and 19.4%). `dLinUCB` reacts quickly to burst degradation but gets trapped at high redundancy after recovery (**asymmetric decoding cliff**, 0% Phase 3 recovery). Prior-centered **`D-LinUCB`** achieves the best overall balance: lowest SLA violation rate (4.8%), 4$\times$ lower over-provisioning than `dLinUCB`, near-Oracle goodput (`0.646` vs. `0.655`), and 100% recovery on both shifts (~106 generations).
- **Robustness:** Prior-centered warm-starting, 4D capacity/dispersion features, and `D-LinUCB`'s bidirectional recovery hold even under up to 50% reverse-channel feedback erasures.
