# 02 — Run harvest

Audit 2026-12-02. Facts only.

```
uv run --with pyarrow --with tabulate python scripts/harvest_runs.py
```

`pyarrow` and `tabulate` are not project dependencies; `--with` adds them for that call only. Outputs:

- `docs/audit/runs.parquet`: one row per run directory (run × seed), 416 rows × 765 columns. Key columns:
  `run_id` (`<experiment>/<data>/seed<s>/<run>`), `status`, `seed`, `commit`, `date` (`started_at`),
  `file_mtime`, `device`, `config_id`, `method_key`, `method_kind`, `method_name`, `train_corruption`,
  `train_scenario`, `eval_scenarios`, `worktree_branch_now`, `branches_containing_commit`, `cfg.*` (the
  flattened `config` of `result.json`), `m.*` (flattened metrics), `rf_*` (residual_flags only).
- `docs/audit/run_counts.md`: counts per method × training scenario, method × evaluation scenario,
  residual_flags variant, experiment × status.

## Harvest result

- Checkouts scanned: 1 (the main checkout; `../get-shredded.worktrees` is empty, see `01_repo_map.md`).
- 416 run directories, all `finished` (`status: completed`); 0 crashed, 0 without `result.json`.
- 328 from `run_all`, 88 from `run_residual_flags`.
- Run dates (`started_at`): 2026-11-07T17:28:58 to 2026-11-23T16:39:24; the 88 residual_flags rows have none.
- Devices (`run_all` rows): 273 `mps`, 55 `cpu` (`pod_shred_nektar*`, `pod_trunk*_smoke`).
- Seeds per output folder: `[0, 1, 2]` for dropout_baseline, physical_relation (nektar_uv), pod_shred_nektar,
  random_readings, residual_flags, residual_flags_train, residual_v1, trunk_shred_nektar, trunk_shred_nektar_5k,
  trunk_shred_wave. `[0]` only for physical_relation (wave) and every `*_smoke*`, `*_long`, `*smokecfg*` folder.

## Results stored outside run directories

### Present locally

| Location | What | Harvested? |
|---|---|---|
| `outputs/<exp>/<data>/summary.json` (27) | Mean / population std over seeds per run and condition | No (recomputable from `runs.parquet`) |
| `outputs/<exp>/<data>/seed<s>/seed_info.npz` (43) | Split indices, probe locations, test noise and masks | No |
| `outputs/residual_flags*/nektar_uv/seed<s>/self_influence__<run>.json` (16) | Self-influence matrices | No (files, not run directories) |
| `outputs/<exp>/.../arrays.npz` (388) | Per-snapshot errors, panels, latents, `val_history` | Presence only (`has_arrays`) |
| `outputs/<exp>/.../model.pt` (322) | Checkpoints | Presence only (`has_model`) |
| `outputs/logs/{dropout_baseline,physical_relation,random_readings}.jsonl` | `run.py` one-line-per-run stdout, 2026-11-07/08 | No |
| `outputs/{dropout_baseline,random_readings}/nektar_uv/figures/*.png`, `outputs/trunk_shred_wave/wave/figures/*.png` (18) | Figures | No |
| `notebooks/*.ipynb` (8) | Executed notebooks with stored cell outputs (2–12 cells each) | No |
| `notebooks/scratch/results.csv` (150 rows; `model,r,seed,k,rel_mse,best_val_mse,epochs`) + `notebooks/scratch/redundancy_toy.ipynb` | Git-ignored toy experiment, not produced by the runner | No |
| `experiments/*/README.md`, `experiments/LOG.md` | Result numbers copied by hand | No |

No wandb, MLflow, TensorBoard, `.hydra/` or `multirun/` directories exist in the repo (`find` over the checkout,
`.venv` excluded). No `models/` folder exists.

### Referenced but absent locally

| Path | Referenced at |
|---|---|
| `outputs/_legacy/meeting_2026-10-14/` | `experiments/LOG.md:121`, `experiments/random_readings/README.md:41` |
| `outputs/_legacy/meeting_random_readings/` | `experiments/LOG.md:121` |
| `outputs/speed_benchmark/timings.csv`, `bench.log`, per-setup run folders | `experiments/speed_benchmark/bench.sh:3`, `experiments/speed_benchmark/README.md:22` |
| `outputs/dropout_baseline/wave/summary.json` | `README.md:30` |

### In git history only

| Path | Refs that contain it |
|---|---|
| `outputs/cylinder/robustness/{sweep_results.npz, sensors_{3,5,8}_{QR,random}/results.npz}` | tag `pre-restructure` and 9 old remote/local branches (e.g. `origin/fix_notebook`, `origin/implement-senseiver`) |
| `outputs/cylinder/result.json`, `outputs/cylinder/recurrent_cell/{gru,lstm}/result.json`, `benchmark_summary.json` | tag `pre-restructure`, `origin/fix_notebook`, `origin/agents/idea-review-and-implementation-plan` (lstm: 4 refs) |
| `notebooks/results.csv` | tag `pre-restructure`, `origin/fix_notebook` |
| `outputs/cylinder_quick/**`, `outputs/cylinder_robust_1000/**` (PNG, GIF) | local `agents/pasted-text-processing-2218f934` (fe9508a, not pushed) |

These predate the restructure (PR #8) and use another output layout.

## What the script misses or cannot tell

- **Anything outside `outputs*/**/seed*/<dir>/`**: everything in the tables above.
- **Killed runs**: the runner creates the run directory only after training finishes (`src/get_shredded/runner.py:741-742`)
  and writes `result.json` on success or caught exception (`:752`). A run killed mid-training leaves no directory, so it
  is invisible. `crashed` = a caught exception (`status: failed`); none exist.
- **Overwritten runs**: a rerun of the same run name replaces `result.json`; earlier versions are gone.
- **Full resolved config**: `result.json`'s `config` is the fingerprint subset (`runner.py:505-532`). `device` is stored
  separately; `jobs`, `threads`, `verbose`, `outputs_root`, `eval.seeds`, `eval.panel_windows` and the Hydra
  command-line overrides are not stored anywhere.
- **Branch**: never recorded. `worktree_branch_now` is the branch checked out now; `branches_containing_commit` lists
  refs that contain the commit. The branch at run time is unknown.
- **Dirty trees**: `git_commit` is `git rev-parse --short HEAD` with no dirty flag (`runner.py:178-184`). Code that was
  uncommitted when a run started is not identifiable.
- **residual_flags rows**: no `config`, `config_id`, `git_commit` or `started_at`
  (`src/get_shredded/residual_flags.py:220-224`). The script takes method and training corruption from the source run's
  `result.json` (`rf_source_found` = true for all 88); `date` is null, `file_mtime` is the file's modification time.
- **Noisy vs noise-free `none_oracle_p0`**: same key for both (see `00_metrics.md`); the script does not separate them.
  `cfg.eval.conditions.none_oracle_p0.noise` holds the answer for `run_all` rows.
- **Smoke vs full runs**: not marked; only the folder name tells.
- **Per-epoch curves and per-sample errors** (`arrays.npz`) are not read.

## Unclassified (do not fit the audit's method or scenario keys)

From `docs/audit/run_counts.md`, run directories (run × seed):

| Item | Rows | Where |
|---|---|---|
| method `flow_trunk_shred` | 71 | trunk_shred_nektar*, all `clean` |
| method `trunk_shred` | 30 | trunk_shred_wave, `clean` |
| method `pod_trunk_shred` | 20 | pod_shred_nektar, pod_trunk*_smoke, `clean` |
| method `residual_v1` | 5 | residual_v1 (3), residual_v1_smoke (2: 1 nektar_uv, 1 wave); trained on `garbage/silent` |
| train `clean` (no noise, no fault) | 180 (59 of them with a classified method) | pod_shred_nektar*, pod_trunk*_smoke, trunk_shred_*, and gappy POD in dropout_baseline / random_readings (`gappy_pod__clean`; gappy POD ignores its train corruption) |
| train `noise` (noise, no fault) | 96 | physical_relation (SHRED, SDN, v2; 72 with decoupled `input`), dropout_baseline and random_readings (SHRED, SDN) |
| train `garbage_mixed` (`flag_frac` 0.5) | 5 trained (v1) + 28 residual_flags re-evaluations | residual_flags_train(_smoke), residual_flags |
| residual_flags variants `residual`, `soft`, `topk` | 40 / 12 / 8 | residual_flags, residual_flags_smoke |
| T-SHRED | — | no matching code |
| stuck, drift | 0 | not implemented |
