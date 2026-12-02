# 00 — Metrics and data splits

Audit 2026-12-02, commit 510b67d (main). Facts only; every definition cites the code. Line numbers are at 510b67d.

## Data splits

| Item | Definition | Ref |
|---|---|---|
| Windows | Window `i` = scaled snapshots `i .. i+lags-1` at the probe columns; `n - lags` windows from `n` snapshots (the last possible window, `i = n - lags`, is not built) | `src/get_shredded/data.py:151-161` |
| Target of window `i` | Snapshot `i + lags - 1` (the window's last frame) | `src/get_shredded/runner.py:387`, `:641` |
| Split | Window indices permuted with `np.random.default_rng(seed)`, cut by `data.split` = `[80, 10, 10]` % into train / valid / test; each part sorted. Interleaved in time, not blocks | `src/get_shredded/data.py:12-45`, `configs/data/nektar_uv.yaml:5`, `configs/data/wave.yaml:6` |
| Split sizes | Nektar u,v: 152 / 19 / 19 windows (2 channels × 5000 grid points). Wave: 392 / 49 / 49 windows (1 channel × 256 points) | `outputs/dropout_baseline/nektar_uv/seed0/seed_info.npz`, `outputs/physical_relation/wave/seed0/seed_info.npz` (array shapes) |
| Split seed | The run seed (`eval.seeds`, default `[0, 1, 2]`), so split, placement, init, noise and faults all change together per seed | `src/get_shredded/runner.py:322-328`, `configs/config.yaml:76` |
| Scaler | `MinMaxScaler` fit on `load_X[train_idx]`, i.e. the snapshots at training-window **start** indices | `src/get_shredded/runner.py:342` |
| Probe placement + POD basis | Block QR on the rank-`sensors.rank` (16) POD basis of `load_X[train_idx]`; `random` / `explicit` placement keep the same basis | `src/get_shredded/runner.py:329-340` |
| Noise σ | `noise_frac` (0.05) × std of the unscaled training probe readings, per column | `src/get_shredded/corruption.py:121-123`, `src/get_shredded/runner.py:350` |
| Validation set | Valid windows + one fixed noise realisation (stream `[seed, 1]`) + the run's **training** corruption (mask drawn from the same stream) | `src/get_shredded/runner.py:372-373`, `:644-647` |
| Evaluation split | `eval.split: test` (default) → test windows, draws from stream `[seed, 2]`; `valid` → valid windows, stream `[seed, 6]` (overnight mode only) | `src/get_shredded/runner.py:376-380`, `configs/config.yaml:77` |
| Test draws | `eval.draws` (10) noise + fault-mask realisations per evaluated window; one mask set per severity, shared by every fault/flags condition and every method | `src/get_shredded/runner.py:380-386` |
| Garbage values | Fresh `default_rng([seed, 3])` per condition, same for every method | `src/get_shredded/runner.py:568` |
| Severity `ps` | Each probe faulty with probability p; rows with every probe faulty are resampled | `src/get_shredded/corruption.py:75-88` |
| Severity `ks` | Exactly k probes faulty, uniformly random subset per row; `ks: all` = 0 .. N-1 | `src/get_shredded/corruption.py:91-95`, `src/get_shredded/runner.py:159-161` |
| Training corruption | Fresh noise + Bernoulli(p) mask per batch from the global torch RNG | `src/get_shredded/corruption.py:142-179` |

## Condition keys

Each evaluation condition is stored under `f"{fault}_{flags}_{severity}"`, severity `p<p>` or `k<k>`
(`src/get_shredded/runner.py:164-166`). Facts about the naming:

- The key uses the corruption's `fault` field, not its config name. Corruptions `clean` and `noise` both have
  `fault: none` (`configs/corruption/clean.yaml:2`, `configs/corruption/noise.yaml:2`), so both produce
  `none_oracle_p0`; `clean` has `noise: false`, `noise` has `noise: true`. The key alone does not say whether the
  condition was noisy. `physical_relation` evaluates `noise`; `pod_shred_nektar`, `trunk_shred_*` and
  `speed_benchmark` evaluate `clean` (`configs/experiment/*.yaml`).
- `flag_frac` is not in the key: a `garbage_mixed` condition would share the key `garbage_oracle_*` with
  `garbage` (`configs/corruption/garbage_mixed.yaml`). No experiment config evaluates `garbage_mixed`.
- Fault values that exist: `none`, `missing`, `garbage` (`src/get_shredded/corruption.py:41`). `stuck` and
  `drift` are listed as "Planned, not built" (`docs/protocol.md:80-87`); no code or result uses them.

## Metrics in `result.json` (`scripts/run.py` → `run_all`)

| Key | Definition | Ref |
|---|---|---|
| `metrics.clean.err` | Relative L2 `‖pred − truth‖_F / ‖truth‖_F` over all evaluated snapshots, unscaled units, **noise-free and fault-free** input | `src/get_shredded/runner.py:225-226`, `:561-562` |
| `metrics.<cond>.err` | Same aggregate relative L2, over `draws × windows` rows (truth tiled per draw) | `src/get_shredded/runner.py:556`, `:572` |
| `metrics.<cond>.err_u`, `err_v` | Aggregate relative L2 on the first / second channel block (`u` = first `n_points` columns). `err_v` is `None` for 1 channel | `src/get_shredded/runner.py:573-574` |
| `metrics.<cond>.err_by_k` | `{k: [mean of per-snapshot relative L2 over rows with exactly k faulty probes, row count]}`. A **mean of per-row ratios**, not the aggregate ratio used by `err` | `src/get_shredded/runner.py:219-222`, `:569-575` |
| `metrics.<cond>.d_recon_mean` | Mean over rows of `‖recon_corrupted − recon_clean‖ / ‖recon_clean‖` (per row), clean = noise-free, fault-free | `src/get_shredded/runner.py:537-539`, `:582-587` |
| `metrics.<cond>.d_latent_mean` | Same for the latent vector; only for kinds in `LATENT_KINDS` | `src/get_shredded/runner.py:66`, `:584-586` |
| `metrics.train.err` | Aggregate relative L2 on the clean (noise-free) training windows, unscaled; trained models only; absent before `physical_relation` | `src/get_shredded/runner.py:679-682`, `docs/protocol.md:64` |
| `metrics.epochs_used` | Number of validation checks (`len(history)`), **not** epochs; checks run at epoch 1 and every 20 epochs | `src/get_shredded/runner.py:684`, `src/get_shredded/model.py:528` |
| `metrics.parameters` | Count of `requires_grad` parameters | `src/get_shredded/runner.py:229-230`, `:685` |
| `metrics.latent_dim` | Width of the stored clean latent | `src/get_shredded/runner.py:686-687` |
| `metrics.pass1__<cond>.*` | `residual_v1` only: the same metrics with the residual channels set to 0 | `src/get_shredded/runner.py:671-678` |
| `metrics.trunk_fit` | `pod_trunk_shred` only: per-mode error `‖Vt_fit − Vt‖`, relative mean/std error, max \|Gram − I\|, final fit loss of the initial trunk fit | `src/get_shredded/model.py:387-392`, `src/get_shredded/runner.py:688-689` |
| `metrics.trunk_parameters` | `pod_trunk_shred` only: trunk parameter count | `src/get_shredded/runner.py:690` |
| `metrics.div_rel` | `pod_trunk_shred` only: `rms(u_x + v_y) / rms|∇u|` of clean test predictions, at 1024 held-out points (stream `[seed, 8]`) and at the grid | `src/get_shredded/model.py:427-439`, `src/get_shredded/runner.py:691-693` |
| `wall_time_s` | Wall time of train + evaluate for the run, seconds; parallel workers share the CPU | `src/get_shredded/runner.py:732`, `:746` |

Gappy POD (`kind: pod`) produces the same condition metrics from a least-squares fit; no `train`, `epochs_used` or
`parameters` keys (`src/get_shredded/runner.py:603-623`, `src/get_shredded/data.py:213-242`).

## Training-time metric (not stored per epoch in `result.json`)

| Item | Definition | Ref |
|---|---|---|
| Validation error | `‖model(valid_X) − valid_Y‖ / ‖valid_Y‖` in **scaled** space (or scaled POD-coefficient space with `loss_space: coef`), at epoch 1 and every 20 epochs | `src/get_shredded/model.py:528-532`, `src/get_shredded/runner.py:637-641` |
| Early stopping | Patience 5 validation checks; best-validation weights restored. `early_stopping: false` keeps the final weights | `src/get_shredded/model.py:540-554`, `configs/config.yaml:73` |
| Stored history | `arrays.npz["val_history"]` | `src/get_shredded/runner.py:683` |

## Aggregates

| File | Aggregate | Ref |
|---|---|---|
| `outputs/<name>/<data>/summary.json` | Per run and condition: `[mean, std]` over the completed seeds, **population std (`np.std`, ddof 0)**; `n_seeds`; `missing` lists absent run/seed pairs | `src/get_shredded/runner.py:843-864` |
| `get_shredded.plots.metric_over_seeds` | Mean, population std, n | `src/get_shredded/plots.py:62-65` |
| Overnight objective | Mean and population std over seeds of one metric key | `scripts/autoresearch.py:626-629` |

## `residual_flags` experiment (separate entry point)

`scripts/run.py:18` calls `run_residual_flags` instead of `run_all` when `residual_flags` is set. Its `result.json`
has no `config`, `config_id`, `git_commit` or `started_at` (`src/get_shredded/residual_flags.py:220-224`).

| Key | Definition | Ref |
|---|---|---|
| `metrics.<cond>.err*`, `d_*` | As above, on the source experiment's `garbage` / `silent` conditions only, renamed `garbage_silent_k*` → `garbage_k*` | `src/get_shredded/residual_flags.py:172-176` |
| `metrics.<cond>.detection` | Per (window, probe) against the true fault mask: precision, recall, F1, `false_alarm` = FP / negatives; `None` where undefined | `src/get_shredded/residual_flags.py:66-75` |
| Residual score | `d_j = sqrt(Σ_c (r_cj / s_cj)²)`, r = last-lag reading − prediction at the probe (physical units), s = residual std on clean noisy validation windows | `src/get_shredded/residual_flags.py:39-58`, `:206-210` |
| Threshold τ | Quantile q of `d_j` on the same validation windows | `src/get_shredded/residual_flags.py:54-58` |
| `self_influence__<run>.json` | `(Δ pred at probe j / std_j) / (Δ reading i / std_i)`, mean over clean test windows, offset at the last lag only | `src/get_shredded/residual_flags.py:90-110` |
| `summary.json` | `[mean, population std]` over seeds | `src/get_shredded/residual_flags.py:231-264` |
