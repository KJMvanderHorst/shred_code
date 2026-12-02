# 01 — Repo map

Audit 2026-12-02. Facts only. Commit 510b67d (= `main` = `origin/main`).

## Where the brief and the repo differ

| Brief | Repo state, 2026-12-02 | Evidence |
|---|---|---|
| Include `../get-shredded.worktrees` | The folder exists and holds only `.DS_Store`. `git worktree list` shows one checkout (the main one); `.git/worktrees/` does not exist | `ls -la ../get-shredded.worktrees`, `git worktree list --porcelain` |
| `exp/pod-shred-nektar` has uncommitted work that exists only in a worktree | No worktree or local branch `exp/pod-shred-nektar` exists. `origin/exp/pod-shred-nektar` (9550a81) is an ancestor of `main` (merged as PR #20, 8aebb02). Whether uncommitted work existed elsewhere: unknown | `git merge-base --is-ancestor origin/exp/pod-shred-nektar main` → true |
| Work on `audit/2026-11` | `audit/2026-11` did not exist; created at 510b67d for this audit. `audit/2026-12` (also 510b67d, pushed to origin) was checked out at the start | `git branch -vv` |
| Methods: SHRED, T-SHRED, v1, v2, POD-SHRED, SDN, gappy POD, shred_mask | No method, class or config is named T-SHRED. See "Method keys" below | `grep -rniE "t-shred\|t_shred" src configs scripts tests` → no hits |
| Faults: missing, garbage, stuck, drift | `stuck` and `drift` are not implemented: `FAULTS = ("none", "missing", "garbage")` | `src/get_shredded/corruption.py:41`, `docs/protocol.md:80-87` |
| Hydra output dirs | Hydra writes no run dirs: `hydra.run.dir: .`, `output_subdir: null`. Runs are written by the runner to `outputs/<name>/<data>/seed<s>/<run>/` | `configs/config.yaml:48-51`, `src/get_shredded/runner.py:92-93`, `:722` |

## 1. Git inventory

### Worktrees, uncommitted changes, stashes

| Checkout | Branch | Uncommitted (tracked) | Untracked, not ignored | Stashes |
|---|---|---|---|---|
| `/Users/kaspervanderhorst/projects/shred/get-shredded` | `audit/2026-12` at start, `audit/2026-11` now | none | none (before this audit) | none (`git stash list` empty) |

Ignored but present in the main checkout: `data/`, `outputs/`, `notebooks/scratch/`, `.venv/`, caches (`git status --ignored`).

### Tags

| Tag | Commit | Note |
|---|---|---|
| `pre-restructure` | f37bfe2 (PR #7 merge, 2026-10-28) | Contains committed results under `outputs/cylinder/` and `notebooks/results.csv` (see `02_runs.md`) |

### Local branches

All local branches except one are ancestors of `main` (`git rev-list --count main..<b>` = 0).

| Branch | Tip | Date | Upstream | Commits not in main |
|---|---|---|---|---|
| `agents/pasted-text-processing-2218f934` | fe9508a | 2026-09-22 | ahead 1 of origin | 1 (adds 8 PNG/GIF files under `outputs/cylinder_quick/`, `outputs/cylinder_robust_1000/`) |
| `audit/2026-11` | 510b67d | 2026-11-23 | none | 0 |
| `audit/2026-12` | 510b67d | 2026-11-23 | in sync | 0 |
| `exp/physical-relation` | a266e7c | 2026-11-08 | in sync | 0 |
| `exp/rerun-baselines` | 29ff071 | 2026-11-08 | in sync | 0 |
| `exp/residual-flags` | a47fab9 | 2026-11-23 | in sync | 0 |
| `exp/residual-v1` | a20c717 | 2026-11-23 | in sync | 0 |
| `exp/speed-benchmark` | 3941f97 | 2026-11-21 | in sync | 0 |
| `exp/trunk-nektar` | 951e57f | 2026-11-21 | none (local only) | 0 |
| `exp/trunk-nektar-results` | 93f654a | 2026-11-22 | in sync | 0 |
| `exp/trunk-probes` | ac90759 | 2026-11-18 | in sync | 0 |
| `feat/trunk-shred` | 1c3254e | 2026-11-18 | in sync | 0 |
| `fix/log-pr-numbers` | 589ead1 | 2026-11-22 | in sync | 0 |
| `main` | 510b67d | 2026-11-23 | in sync | 0 |

### Remote-only branches (`origin/*`, no local branch)

| Branch | Tip | Date | Commits not in main |
|---|---|---|---|
| `agents/agent-driven-experiment-optimization` | c483c98 | 2026-09-23 | 0 |
| `agents/dynamic-split-training-validation-configs` | 71ae151 | 2026-09-20 | 0 |
| `agents/idea-review-and-implementation-plan` | a3a166b | 2026-09-30 | 0 |
| `exp/pod-shred-nektar` | 9550a81 | 2026-11-23 | 0 |
| `feat/autoresearch-core` | 360f8d6 | 2026-11-22 | 0 |
| `feat/autoresearch-driver` | cca1370 | 2026-11-22 | 0 |
| `feat/exact-k` | 2cb6412 | 2026-10-28 | 0 |
| `feat/experiment-log` | ffe4d6c | 2026-10-28 | 0 |
| `fix_notebook` | 626eac7 | 2026-10-28 | 0 |
| `implement-senseiver` | bc2687b | 2026-09-20 | 1 |
| `implement-senseiver-correct` | b44020f | 2026-09-21 | 0 |
| `placeholder-v2` | b44020f | 2026-09-21 | 0 |
| `restructure` | dda2721 | 2026-10-28 | 0 |

(`origin/agents/pasted-text-processing-2218f934`, d2aa573, is also 0.)

### Commit graph (first-parent `main`, from the restructure on)

```
510b67d 2026-11-23 Merge PR #23 exp/residual-v1        (a20c717)
b029c5f 2026-11-23 Merge PR #22 exp/residual-flags     (a47fab9)
c0bf9a9 2026-11-23 Merge PR #21 fix/log-pr-20          (1edcad7)
8aebb02 2026-11-23 Merge PR #20 exp/pod-shred-nektar   (3437540, 9550a81)
c3e1246 2026-11-22 Merge PR #19 exp/trunk-nektar-results (93f654a)
99d414b 2026-11-22 Merge PR #18 fix/log-pr-numbers     (589ead1)
8d03ec0 2026-11-22 Merge PR #17 feat/autoresearch-driver (8318847, cca1370)
ec81cce 2026-11-22 Merge PR #16 feat/autoresearch-core (360f8d6)
f53200b 2026-11-21 speed_benchmark: fill in PR #15     (direct commit on main)
7b441f3 2026-11-21 Merge PR #15 exp/speed-benchmark    (951e57f WIP trunk-nektar, e30a596, 3941f97)
ad911c5 2026-11-18 Merge PR #14 exp/trunk-probes       (ac90759)
3c588d8 2026-11-18 Merge PR #13 feat/trunk-shred       (1c3254e)
4c0335a 2026-11-10 physical_relation: revise conclusions (direct commit on main)
3910f8b 2026-11-08 Merge PR #12 exp/physical-relation  (bc09deb, a266e7c)
a9097fb 2026-11-08 random_readings: fault-information conclusion (direct commit on main)
32cd75b 2026-11-08 Merge PR #11 exp/rerun-baselines    (d7e16ef, 3df8696, 29ff071)
8ba417c 2026-10-28 Merge PR #10 feat/experiment-log    (ffe4d6c)
6d4b0c6 2026-10-28 Merge PR #9  feat/exact-k           (2cb6412)
a679894 2026-10-28 Merge PR #8  restructure            (dda2721)
f37bfe2 2026-10-28 Merge PR #7  fix_notebook           tag pre-restructure
```

Full graph: `git log --graph --oneline --all`.

## 2. Modules → purpose → configs

Entry points: `scripts/run.py` (all experiments; dispatches to `run_residual_flags` when `residual_flags` is set,
`scripts/run.py:18`) and `scripts/autoresearch.py` (overnight driver; writes to `outputs_auto/` inside `auto/*`
worktrees, none exist now). `experiments/speed_benchmark/bench.sh` drives `run.py` for the timing benchmark.

| Module | Contents | Used by |
|---|---|---|
| `src/get_shredded/runner.py` | Seed preparation (split, placement, scaler, fixed draws) `:306-395`, input corruption/formatting `:398-414`, model factory by `kind` `:417-502`, run fingerprint `:505-532`, evaluation/metrics `:553-594`, train+evaluate `:597-694`, resumable sweep `:773-818`, `summary.json` `:843-864` | Every experiment config via `scripts/run.py` |
| `src/get_shredded/residual_flags.py` | Test-time residual fault flags on existing checkpoints; detection metrics; self-influence | `configs/experiment/residual_flags.yaml` |
| `src/get_shredded/corruption.py` | `CorruptionSpec` (faults `none`/`missing`/`garbage`, flags `oracle`/`silent`, `flag_frac`), mask samplers, training augmenter | `configs/corruption/*.yaml`, every experiment |
| `src/get_shredded/data.py` | Window split `:12-45`, Nektar loader `:49`, coordinates `:107`, block-QR probe placement `:178`, windows `:151`, gappy POD `:213` | Every experiment; `configs/data/*.yaml` |
| `src/get_shredded/wave_data.py` | Synthetic 1D wave generator/loader, coordinates | `configs/data/wave.yaml`; `wave_input` decoupling runs (`configs/config.yaml:65-67`) |
| `src/get_shredded/model.py` | `SHRED` `:44`, `TrunkSHRED` `:116`, `FlowTrunkSHRED` `:227`, `PODSHRED` `:294`, `PODTrunkSHRED` `:341`, `SDN` `:442`, `fit` `:466`, `forecast` `:557` (not called by the runner) | See method table |
| `src/get_shredded/robust_shred.py` | `RobustSHREDv1` `:25`, `RobustSHREDv2` `:110`, `ResidualSHREDv1` `:175` | See method table |
| `src/get_shredded/senseiver.py` | `Senseiver` `:176`, `SenseiverSDN` `:291` | `configs/method/senseiver_sdn.yaml` (no experiment config lists it) |
| `src/get_shredded/plots.py` | Notebook plotting helpers | `notebooks/*.ipynb` |

### Method configs → class → experiments that train them

Experiment configs are `configs/experiment/<name>.yaml`.

| Method config(s) | `kind` → class | Experiments (`runs`) |
|---|---|---|
| `shred` | `shred` → `SHRED` | dropout_baseline, physical_relation, random_readings, pod_shred_nektar, trunk_shred_nektar, trunk_shred_nektar_5k, trunk_shred_wave, speed_benchmark |
| `shred_mask` | `shred` + `mask_input: true` → `SHRED` | dropout_baseline, random_readings |
| `sdn` | `sdn` → `SDN` | dropout_baseline, physical_relation, random_readings |
| `robust_shred_v1` | `robust_v1` → `RobustSHREDv1` | dropout_baseline, random_readings, residual_flags_train, residual_v1; re-evaluated by residual_flags |
| `robust_shred_v1_residual` | `residual_v1` → `ResidualSHREDv1` | residual_v1 |
| `robust_shred_v2` | `robust_v2` → `RobustSHREDv2` | dropout_baseline, physical_relation, random_readings |
| `senseiver_sdn` | `senseiver_sdn` → `SenseiverSDN` | none |
| `gappy_pod` | `pod` → `gappy_pod_reconstruct` (untrained) | dropout_baseline, random_readings |
| `pod_shred` (+ `pod_shred_r32/_r64/_coef_r16/_coef_r32/_coef_r64`, defined in the experiment) | `pod_shred` → `PODSHRED` | pod_shred_nektar |
| `pod_trunk_shred` (+ `_coef/_div/_train/_train_div`, defined in the experiment) | `pod_trunk_shred` → `PODTrunkSHRED` | pod_shred_nektar |
| `trunk_shred`, `trunk_shred_{noff,ff8,pinn,pinn_strong,pinn_weak,probes,pinn_probes,pinn_weak_probes,pinn_strong_probes}` | `trunk_shred` → `TrunkSHRED` (wave only, `runner.py:428-429`) | trunk_shred_wave |
| `flow_trunk_shred_w256`, `_w256_cos_lr3`, `_div`, `_div_weak`, `_div_strong` | `flow_trunk_shred` → `FlowTrunkSHRED` (Nektar u,v only, `runner.py:442-443`) | trunk_shred_nektar, trunk_shred_nektar_5k, speed_benchmark |
| `flow_trunk_shred`, `_w128`, `_ff32`, `_w256_ff32`, `_cos`, `_w256_cos` | same | No experiment's `runs`; the seed-0 search ran them via a command-line `runs=` override (`configs/experiment/trunk_shred_nektar.yaml:16-19`) |

Corruption configs: `clean`, `noise`, `missing`, `garbage`, `garbage_mixed` (`configs/corruption/`). `garbage_mixed`
is trained only in residual_flags_train.

### Method keys (audit) → code

| Audit key | Code | Fits? |
|---|---|---|
| SHRED | `kind: shred`, `mask_input: false` | yes |
| shred_mask | `kind: shred`, `mask_input: true` | yes |
| SDN | `kind: sdn` | yes |
| v1 | `kind: robust_v1` | yes |
| v2 | `kind: robust_v2` | yes |
| POD-SHRED | `kind: pod_shred` | yes |
| gappy POD | `kind: pod` | yes |
| T-SHRED | nothing is named T-SHRED; which code it means is unknown | — |
| *(no key)* | `kind: trunk_shred` (DeepONet-style trunk, wave) | does not fit |
| *(no key)* | `kind: flow_trunk_shred` (DeepONet-style trunk, Nektar) | does not fit |
| *(no key)* | `kind: pod_trunk_shred` (POD basis as a continuous trunk) | does not fit |
| *(no key)* | `kind: residual_v1` (`ResidualSHREDv1`, v1 with its own residual as input) | does not fit |
| *(no key)* | `kind: senseiver_sdn` (no runs) | does not fit |

### Scenario keys (audit) → code

| Audit key | Code |
|---|---|
| missing / known | `fault: missing`, `flags: oracle` |
| missing / silent | `fault: missing`, `flags: silent`: possible, no config or result uses it |
| garbage / known | `fault: garbage`, `flags: oracle` |
| garbage / silent | `fault: garbage`, `flags: silent` |
| stuck, drift | not implemented |
| does not fit | `clean` (no noise, no fault), `noise` (noise, no fault), `garbage_mixed` (`flag_frac: 0.5`: half the faults flagged), residual_flags variants `residual`, `soft`, `topk` |

## Experiments: config, record, outputs

| Config | `experiments/<name>/README.md` | `outputs/<name>/` | Notebook |
|---|---|---|---|
| dropout_baseline | yes | nektar_uv | `notebooks/dropout_baseline.ipynb` |
| physical_relation | yes | nektar_uv, wave | none |
| random_readings | yes | nektar_uv | `notebooks/random_readings.ipynb` |
| pod_shred_nektar | yes | nektar_uv | `notebooks/pod_shred_nektar.ipynb` (reads `pod_shred_nektar_smoke` and the main folder) |
| residual_flags, residual_flags_train | `experiments/residual_flags/` | nektar_uv each | `notebooks/residual_flags.ipynb` |
| residual_v1 | yes | nektar_uv | `notebooks/residual_v1.ipynb` |
| trunk_shred_nektar, trunk_shred_nektar_5k | `experiments/trunk_shred_nektar/` | nektar_uv each | `notebooks/trunk_shred_nektar.ipynb` |
| trunk_shred_wave | yes | wave | `notebooks/trunk_shred_wave.ipynb` |
| speed_benchmark | yes | **absent** (`outputs/speed_benchmark/` does not exist) | `notebooks/speed_benchmark.ipynb` |
| _template | `experiments/_template/` | — | — |

Output folders with no config of their own (written with a `name=` override): `pod_shred_nektar_smoke`,
`pod_trunk_smoke`, `pod_trunk_train_smoke`, `residual_flags_smoke`, `residual_flags_train_smoke`,
`residual_v1_smoke`, `trunk_shred_nektar_long`, `trunk_shred_nektar_smoke`, `trunk_shred_nektar_smoke200`,
`trunk_shred_nektar_smoke1000`, `trunk_shred_nektar_smokecfg`, `trunk_shred_nektar_5k_smokecfg`,
`trunk_shred_nektar_5k_smokecfg2`. Which overrides produced them is unknown beyond what `result.json`'s
`config` records.

## Data files (`data/`, git-ignored)

| File | Size | Used by |
|---|---|---|
| `cylinder_nektar_wake.mat` | 24 MB | `configs/data/nektar_uv.yaml:3` |
| `wave_1d.npz` | 512 MB | `configs/data/wave.yaml:4`, `configs/config.yaml:66` |
| `Cyl_re100_p4_s200.npz` | 822 MB | no config references it |

## Tests

`tests/`: test_autoresearch, test_core_options, test_corruption, test_fit, test_gappy_pod, test_masked_attention,
test_nektar_data, test_plots, test_pod_shred, test_pod_trunk_shred, test_residual_flags, test_residual_v1,
test_robust_shred, test_runner, test_senseiver_sdn, test_split, test_trunk_shred, test_wave_data. Not run in this
audit.
