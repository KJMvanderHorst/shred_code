# 05 — Data assumptions

Audit 2026-12-08, branch `audit/2026-11` (base `ea75c10`). Read-only: no training, no run outputs changed.
Inputs: `data/cylinder_nektar_wake.mat`, `outputs/*/nektar_uv/seed*/seed_info.npz`, `docs/audit/runs.parquet`.
Figure: [`fig/05_pod_a1_a2.png`](fig/05_pod_a1_a2.png).

## Summary

| # | Assumption | Finding |
|---|---|---|
| 1 | dt | 0.1 time units, uniform; 200 snapshots, t = 0 … 19.9 |
| 2 | Post-transient | Yes. Per-cycle peak of a1 changes −0.014 % over the record; mean field changes 0.07 % |
| 3 | Shedding period | 59.0 snapshots (5.90 time units); the record holds 3.39 periods |
| 4 | Probes | Each probe reads u and v at one grid point (no vorticity). 8 probes, QR-placed per seed, all on the wake centreline row y = ±0.041 |
| 5 | Split | Interleaved (seeded random permutation of lag windows) in every config; no block split anywhere |
| 6 | Training time | Median wall time per seed: SHRED 34 s (MPS) / 43 s (CPU), SDN 15 s, v1 85 s, v2 52 s, POD-SHRED 13 s (CPU), gappy POD 0.6 s |

## 1. dt between snapshots

- `t` in the `.mat` has 200 entries, `np.diff(t)` is 0.1 everywhere (single unique value), t from 0.0 to 19.9.
- The Nektar pipeline never reads `t`: `load_nektar_data` loads only `X_star`, `U_star`, `p_star`
  (`src/get_shredded/data.py:63-79`). Models see snapshot index only, so dt enters nowhere in training on Nektar.
- For reference, the wave data has dt = 0.004008 (500 steps); only `trunk_shred` reads it
  (`src/get_shredded/runner.py:432-434`).

## 2. Is the data post-transient?

POD of the full `uv` state exactly as `run.py` loads it (`load_nektar_data(..., "uv")`, 200 × 10 000), mean
removed, all 200 snapshots (runs fit POD on training rows only, `runner.py:331`; this check uses all rows on purpose).

![POD a1 vs a2, a1 amplitude over time, energy spectrum](fig/05_pod_a1_a2.png)

- Modes 1–2 hold 50.0 % and 44.5 % of the fluctuation energy, modes 3–4 2.0 % and 1.8 %: a clean shedding pair.
- a1 vs a2 is a single closed orbit traced 3.4 times; the loops lie on top of each other (left panel), no spiral.
- Drift over the full record:

| Measure | Drift |
|---|---|
| Peak \|a1\| per shedding cycle (3 full cycles: 22.960, 22.958, 22.957) | **−0.014 %** first to last cycle |
| Linear fit of sqrt(a1² + a2²) vs snapshot, change over 199 snapshots / mean | +0.44 % |
| Mean of sqrt(a1² + a2²), second half vs first half | +0.40 % |
| Mean field, last period vs first period, ‖Δ‖ / ‖mean‖ | 0.07 % |

- The +0.4 % of the linear fit is not drift: sqrt(a1² + a2²) oscillates by ±9.5 % within each cycle (the orbit is
  not a perfect circle) and the record ends 0.39 of a cycle into the 4th period, which biases a straight-line fit.
  The cycle-to-cycle peak (−0.014 %) is the clean measure. **The record is post-transient, periodic limit cycle.**

## 3. Shedding period in snapshots

- Upward zero crossings of a1: period **59.02 snapshots**, std 6e-5 between the three full cycles.
- FFT peak of a1 (parabolic refinement): 59.2 snapshots.
- = 5.90 time units at dt = 0.1 (Strouhal ≈ 0.17 if D = U = 1).
- Consequences: one lag window (10 snapshots) covers 17 % of a period; the record has 3.39 periods, so every
  shedding phase appears 3–4 times in the data, and every test phase also occurs in training.

## 4. What each probe measures, and where

- Every Nektar config uses `data: nektar_uv` (`configs/config.yaml:6`, `configs/data/nektar_uv.yaml:4`,
  `field: uv`); `cfg.data.field` is `uv` for every Nektar row in `runs.parquet`. The state is `[u; v]`
  (`data.py:96-98`). Vorticity and pressure are supported by the loader (`data.py:46,90-104`) but no config uses them.
- A probe at grid point p reads both channels: `state_indices = locations + c * n_points` for c in {u, v}
  (`runner.py:341`), windows built from those columns (`runner.py:344`, `data.py:151-160`). 8 probes → 16 input
  channels. No experiment overrides `sensors.*` or sets `placement` (`cfg.placement` = `QR-probe-block` and
  `cfg.sensors.num` = 8 for all 416 rows).
- Placement: block QR on the rank-16 POD basis of the **training rows** (`runner.py:329-331`,
  `data.py:178-210`), so it depends on the seed through the split. Grid: x ∈ [1, 8] (100 points), y ∈ [−2, 2]
  (50 points). Locations read from `seed_info.npz`; identical in every experiment for the same seed (checked for all
  36 Nektar seed folders):

| Seed | Grid points | (x, y) |
|---|---|---|
| 0 | 1675, 1825, 1275, 1475, 2025, 2225, 2474, 2724 | (3.33, .041) (3.55, .041) (2.77, .041) (3.05, .041) (3.83, .041) (4.11, .041) (4.47, −.041) (4.82, −.041) |
| 1 | 1625, 1475, 1825, 2025, 1275, 2225, 2424, 2674 | (3.26, .041) (3.05, .041) (3.55, .041) (3.83, .041) (2.77, .041) (4.11, .041) (4.39, −.041) (4.75, −.041) |
| 2 | 1574, 1724, 1374, 1924, 2124, 1174, 2374, 2625 | (3.19, −.041) (3.40, −.041) (2.91, −.041) (3.69, −.041) (3.97, −.041) (2.63, −.041) (4.32, −.041) (4.68, .041) |

  Experiments: dropout_baseline, physical_relation, pod_shred_nektar, random_readings, residual_flags_train,
  residual_v1, trunk_shred_nektar, trunk_shred_nektar_5k (seeds 0–2), and the smoke/long folders (seed 0).
  residual_flags has no `seed_info.npz`; it reuses random_readings' checkpoints and splits
  (`configs/experiment/residual_flags.yaml:17`).
- **Flag:** all 8 probes sit on the two grid rows next to the centreline, in a streamwise line x ≈ 2.6–4.8. No probe
  off-axis. That is what block QR picks here, but it means a "probe fault" always removes part of one line array.

## 5. Train/test split

- One code path: `split_window_indices` (`data.py:12-43`), called once per seed (`runner.py:322-327`). It
  permutes the 190 lag-window indices with `default_rng(seed)` and cuts 80/10/10 → 152 / 19 / 19 windows
  (counts confirmed in every `seed_info.npz`). **Interleaved, not block.**
- `cfg.data.split` = `[80, 10, 10]` for every row of `runs.parquet` (all experiments, both datasets). No config
  overrides `data.split`; the protocol forbids changing it in overnight mode too (`docs/protocol.md`).
- Proximity: every test window's start index is 1–2 snapshots from a training window (median 1, max 2, all 3
  seeds). With 10-lag windows the test inputs overlap training inputs in 8–9 of 10 snapshots, and the target
  snapshot `eval_idx + lags − 1` (`runner.py:387`) is ≤ 2 snapshots (≤ 3.4 % of a period) from a training target.
  Combined with §3 (each phase recurs 3–4 times), test error measures interpolation between neighbouring training
  snapshots. This is the caveat already in `docs/protocol.md` (Split row); the numbers above quantify it.

## 6. Median training time per seed

Source: `wall_time_s` in `runs.parquet` (`runner.py:746`: train + evaluate + save one (run, seed), so it includes
the 10-draw evaluation). Rows: Nektar, 1000 epochs, early stopping on, real probe inputs, no smoke/long folders.
Excluded: residual_flags (reuses checkpoints, no wall time) and the `__nostop` / 5000-epoch rows. `checks` = validation
checks (`runner.py:684`, every 20 epochs), so epochs ≈ 20 × (checks − 1). MPS runs used `jobs: 3`, CPU runs
`jobs: 6`, so these are per-worker times under contention, not isolated timings.

| Method | Device | n | Median s | Range s | Median checks | Experiments |
|---|---|---|---|---|---|---|
| shred | mps | 21 | 34.4 | 17.8–54.5 | 23 | dropout_baseline, physical_relation, random_readings, trunk_shred_nektar |
| shred | cpu | 3 | 42.5 | 36.1–49.2 | 40 | pod_shred_nektar |
| shred_mask | mps | 6 | 38.7 | 33.0–47.8 | 29 | dropout_baseline, random_readings |
| sdn | mps | 15 | 14.8 | 8.7–20.7 | 35 | dropout_baseline, physical_relation, random_readings |
| robust_shred_v1 | mps | 12 | 84.8 | 39.3–189.7 | 25.5 | dropout_baseline, random_readings, residual_flags_train |
| robust_shred_v1_residual | mps | 3 | 151.8 | 137.3–180.8 | 24 | residual_v1 |
| robust_shred_v2 | mps | 12 | 51.7 | 42.4–379.6 | 23 | dropout_baseline, physical_relation, random_readings |
| pod_shred (field loss, r = 16) | cpu | 3 | 13.4 | 10.1–13.4 | 24 | pod_shred_nektar |
| pod_shred_coef_r16 | cpu | 3 | 6.3 | 5.9–10.8 | 18 | pod_shred_nektar |
| pod_trunk_shred | cpu | 3 | 149.0 | 123.1–150.8 | 21 | pod_shred_nektar |
| flow_trunk_shred_w256_cos_lr3 | mps | 3 | 73.9 | 70.5–75.5 | 51 | trunk_shred_nektar |
| gappy_pod (not trained) | mps | 6 | 0.6 | 0.3–0.7 | — | dropout_baseline, random_readings |

- By training corruption (median s): v1 85.6 missing/known vs 39.6 garbage/silent; v2 51.7 vs 45.6; SHRED 34.2 vs 28.5.
- Other variants (pod_shred r32/r64 and coef r32/r64: 7–15 s CPU; pod_trunk_shred_coef/div/train/train_div:
  145–228 s CPU, ≈ 85 s of it the trunk fit; flow_trunk_shred variants: 56–208 s MPS) are in `runs.csv`.
- SenseiverSDN: no runs stored, no timing.
- Not comparable across devices: SHRED is the only method with both, and the CPU rows (`pod_shred_nektar`) ran
  longer (40 vs 23 checks), so 42.5 vs 34.4 s is not a device speed ratio.

## runs.csv

`docs/audit/runs.csv`: `runs.parquet` written with `DataFrame.to_csv(index=False)`, 416 rows, same 765 columns in the
same order.
