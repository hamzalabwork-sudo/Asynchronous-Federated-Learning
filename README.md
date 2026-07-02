# SDA-FL: Summary-Driven Asynchronous Federated Learning

A from-scratch simulation of **SDA-FL**, the two-phase asynchronous federated
learning protocol proposed in *"Summary-Driven Asynchronous Federated
Learning: A Lightweight Approach for Secure IoT Inference"* (Ahn, Kim, Lee).

SDA-FL decouples Byzantine-robustness from staleness management:

- **Phase 1 (Byzantine filtering):** clients send a cheap statistical summary
  of their local data (~68 bytes) before any model update. An Isolation
  Forest scores these summaries against a repository of recently-trusted
  summaries and blocks obvious outliers before they can consume upload
  bandwidth.
- **Phase 2 (relevance-weighted aggregation):** clients that pass filtering
  train locally and send a full model update. Its aggregation weight is
  `w_i = beta * s(Delta_i) + (1 - beta) * r(sigma_i, G)` — a composite of a
  staleness term (`Delta_i` = rounds since the client last synced) and a
  relevance term (cosine similarity between the client's summary and the
  tracked global summary distribution `G`). This lets a slow-but-honest
  straggler keep contributing meaningfully, instead of being punished purely
  for being late.

This repo implements every equation/algorithm in the paper's Sec. III
(system model, threat model, summary generation, filtering, weighting,
aggregation, Algorithms 1-2) and reproduces the shape of its three
experiments (Sec. IV).

## Important: what this reproduction is and isn't

The paper evaluates on three third-party datasets (Kaggle's Stafford
Environmental Sensor Telemetry, HKSecurity's HCRL IoT-Environment, Kaggle's
IoT-Based Environmental/Mental-Health data). **This environment has no
internet/Kaggle access**, so those CSVs are not bundled here. Instead,
`sdafl/datasets/*.py` synthesizes data with the same *structure* the paper
describes for each dataset (client/device count, feature count, class count,
non-IID partitioning, straggler multipliers) and each loader will
transparently switch to a real CSV if you drop one in `data/raw/` (see each
module's docstring for the expected schema).

**Consequences:**
- The qualitative story reproduces well: async beats sync-with-stragglers,
  Byzantine-undefended FedAsync degrades under attack while Krum/Trimmed
  Mean/SDA-FL stay robust, SDA-FL's accuracy is largely insensitive to
  `beta`/`lambda`, and filtering clients before full upload saves bandwidth.
- The exact numbers in the paper's Tables III/IV will **not** match ours —
  different (synthetic) data, smaller sample sizes for speed, and some
  underspecified details (e.g. FedAsync's mixing rate `alpha`, the precise
  summary construction that yields exactly 68 bytes) were filled in with
  reasonable, documented defaults rather than reverse-engineered exactly.
- Two known artifacts from using small client counts (3 for Stafford, 5 for
  Mental Health) are documented inline: (1) with only 3 Stafford devices, a
  single outlier device can dominate the population-mean reference `G`
  enough that the relevance ranking doesn't always match the paper's "slow
  device is downweighted least" narrative; (2) the beta/lambda ablation on
  Mental Health shows *zero* measurable accuracy variation in our run (the
  paper reports a small but nonzero variation) — expected, since our
  synchronous no-straggler Mental-Health setup makes `lambda` mathematically
  inert (`Delta=0` for everyone) and the 5 clients' relevance scores are
  naturally close together.

## Project layout

```
sdafl/                      Core library (paper's Sec. III, one module per protocol)
  model.py                    Numpy multinomial logistic regression (mini-batch SGD, momentum, L2, grad clipping)
  summaries.py                 pi_gen: Statistical Moment Summary (Sec. III-E)
  filtering.py                 pi_filter: Isolation Forest Byzantine detector (Sec. III-F)
  weighting.py                 Staleness / relevance / composite weight (Sec. III-G)
  aggregation.py                pi_agg: relevance-weighted aggregation (Sec. III-H)
  attacks.py                   Label-flip / feature-noise / gradient-reversal Byzantine attacks (Sec. IV-D)
  baselines.py                  FedAvg, FedAsync, Krum, Trimmed Mean
  client.py / server.py         Algorithm 1 (client) / Algorithm 2 (server) + summary repository
  simulation.py                 Async event-driven engine (staleness) + sync round engine (Byzantine/ablation)
  datasets/                     Stafford / HCRL / Mental-Health loaders (synthetic, with real-CSV hooks)
experiments/                  One script per paper experiment, producing plots + CSV tables into results/
  run_stafford.py               Sec. IV-C: heterogeneity & staleness (Fig. 2, Table III Stafford columns)
  run_hcrl.py                   Sec. IV-D: Byzantine robustness (Fig. 3, Table III HCRL columns)
  run_mental_health.py          Sec. IV-E: beta/lambda ablation + communication cost (Fig. 4, Table IV)
  run_all.py                    Runs all three
results/                      Generated PNGs + CSVs (already populated from a sample run)
```

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ (uses `list[str]`-style type hints), numpy, scikit-learn
(Isolation Forest, `make_classification`), matplotlib, pandas, scipy.

## Running

```bash
python -m experiments.run_stafford        # Fig. 2 + Table III (Stafford columns)
python -m experiments.run_hcrl            # Fig. 3 + Table III (HCRL columns)
python -m experiments.run_mental_health   # Fig. 4 + Table IV
python -m experiments.run_all             # all three
```

Each script prints a summary table to stdout and writes PNGs/CSVs to `results/`.

## Using real data instead of synthetic

Drop a CSV at the path noted in each dataset module's docstring:

| Dataset | Path | Required columns |
|---|---|---|
| Stafford | `data/raw/stafford.csv` | `device, temp, humidity, co, lpg, smoke, light, motion` |
| HCRL | `data/raw/hcrl.csv` | `device_id, label` (0-3), plus numeric feature columns |
| Mental Health | `data/raw/mental_health.csv` | `location_id, label` (0-2), plus numeric feature columns |

The loaders auto-detect the file and use it instead of the synthetic generator.

## Design decisions worth knowing about

- **Global vs. per-client standardization:** client features are standardized
  using statistics pooled across *all* clients, not each client's own
  mean/std. Per-client standardization would force every client's local data
  to look like mean-0/variance-1, silently erasing the exact heterogeneity
  signal the Phase-1 summaries are supposed to detect — this was caught and
  fixed during development (see `sdafl/datasets/base.py:fit_global_scaler`).
- **Async simulation (Stafford):** modeled as a discrete-event simulation
  where each client needs `delay` rounds to finish one local job (Device 2 =
  6x). FedAvg is genuinely synchronous — it only aggregates once every
  `max(delay)` rounds and holds its accuracy flat in between, which is what
  produces its staircase convergence curve in `stafford_convergence.png`.
- **FedAsync baseline in the Byzantine experiment:** HCRL has no stragglers,
  so every update has `Delta=0` and FedAsync's staleness weight is `1` for
  everyone — it degenerates to an equally-weighted average with zero
  Byzantine defense, which is exactly its Table VI classification.
- **Detection rate can be low even when accuracy stays high:** this matches
  the paper's own reported numbers (0%/5.6%/3.8% detection at 10/20/30%
  Byzantine). Phase 2's relevance downweighting, not perfect Phase-1
  detection, does most of the defensive work — an undetected but
  low-relevance malicious update just doesn't move the aggregate much.
