# 03 — Experiment ledger (LOG.md vs runs)

Audit 2026-12-02, branch `audit/2026-11`. Facts only. Every entry of `experiments/LOG.md` (18 entries, newest
first) is checked against `docs/audit/runs.parquet` (416 run directories, see `02_runs.md`).

Conventions:

- **Run id** = `<experiment>/<data>/seed<s>/<run>`; `seed{0,1,2}` means the three seed directories.
- **Numbers** = mean ± **population** std over seeds (`np.std`, ddof 0, as `summary.json`,
  `src/get_shredded/runner.py:843-864`), recomputed from `runs.parquet`. `n` is the number of seeds.
- **Metric** unless stated: `metrics.<cond>.err`, aggregate relative L2 in unscaled units
  (`00_metrics.md`, `src/get_shredded/runner.py:225-226`). `clean` = noise-free, fault-free input;
  `<fault>_<flags>_p0.3` = per-probe fault probability 0.3; `_k<k>` = exactly k of 8 probes faulty.
- **Split** unless stated: test windows (19 per seed, Nektar; `eval.split: test`), 10 noise/fault draws per window.
  No run in the parquet has `eval_split = valid`.
- **Match method**: `config` = run names and `cfg.*` keys match the entry's text; `commit/date` = `git_commit` and
  `started_at` fall between the entry's branch point and its PR merge; `numbers` = the LOG's numbers are reproduced
  from the runs. **Sure** = all three; **likely** = two.
- **Branch at run time is never recorded** (`02_runs.md`). The branch column below is the PR branch from
  `git log` (`01_repo_map.md`), not a recorded fact about the run.

## Mismatches

Results or conclusions that the runs do not support as written:

1. **random_readings (rerun), LOG.md:95 — "flags as an input (SHRED+mask) are not [fault-agnostic]".** Scope is
   wider than the test. `shred_mask` is plain SHRED (`kind: shred`, `mask_input: true`,
   `configs/method/shred_mask.yaml:4`) whose input is the corrupted values with the flags concatenated
   (`src/get_shredded/runner.py:404-411`). `apply_fault` writes the garbage value into the flagged probe
   (`src/get_shredded/corruption.py:134-139`); nothing zeroes it. So under `garbage_oracle` the model sees
   *raw garbage + flag*, while in training (`missing`) it saw *0 + flag*. What the runs show is "flags as input
   **without zeroing** are fault-specific": `shred_mask__missing` garbage/oracle p0.3 0.128 ± 0.010 vs
   garbage/silent 0.108 ± 0.006 vs missing/oracle 0.011 ± 0.002 (n=3, `random_readings/nektar_uv/seed{0,1,2}/shred_mask__missing`).
   A flags-as-input model that zeroes flagged values would see exactly its missing input; no run tests it. Same wording
   in `experiments/random_readings/README.md:94`, `:136`. (By contrast v1/v2 split the flag off as an attention
   `key_padding_mask`, `src/get_shredded/corruption.py:180-186`, `src/get_shredded/runner.py:235-256`,
   `src/get_shredded/robust_shred.py:101`, so their values never enter.)
2. **random_readings (rerun), LOG.md:94 — "every meeting number reproduces bit for bit except RobustSHREDv1/v2".**
   Contradicted by the LOG's own meeting numbers for garbage-trained SHRED, seed 0: LOG.md:119 gives silent garbage
   0.045; the rerun gives 0.0564 (`random_readings/nektar_uv/seed0/shred__garbage`, `garbage_silent_p0.3`). The
   meeting outputs (`outputs/_legacy/...`) are absent, so the cause is unknown. The dropout- and noise-trained models'
   meeting numbers (LOG.md:118) do reproduce to 3 digits (table under entry 13).
3. **dropout_baseline (rerun), LOG.md:101 — "Dropout training makes every model robust (≤ 0.03 up to k = 5 of 8)".**
   SDN is not: `sdn__missing` missing/oracle k5 0.047 ± 0.002 (n=3). The other dropout-trained models are
   0.019–0.028. (The same entry's Result line, LOG.md:100, says 0.01–0.05, which is correct.)
4. **residual_flags, LOG.md:28 — "q changes the error by ≤ 23 %".** Basis not stated. For v1-garbage at k = 0 the
   spread over q is 0.0631 ± 0.031 (q 0.95) vs 0.0478 ± 0.018 (q 0.999), a ratio of 1.32 (24 % if divided by the
   larger). At k ≥ 1 the ratio is ≤ 1.14 for every model. Verdict: unknown which definition was used; true at k ≥ 1.
5. **physical_relation, LOG.md:88 — "shuffled targets at the floor".** True with early stopping
   (0.330–0.333, n=3 each). Without early stopping the test error is above the floor: SHRED 0.406 ± 0.025, SDN
   0.398 ± 0.028, v2 0.393 ± 0.022 (n=3; floor 0.328 ± 0.004 from `experiments/physical_relation/README.md:51`, not
   from a run).

6. **residual_flags, LOG.md:29 — "Best without an oracle: v1-mixed with no flags (0.022 / 0.030 / 0.068 at k = 1 / 2 / 4)".**
   True only among the models re-evaluated in residual_flags (v1 variants, shred_mask). On the same seeds and test
   draws (draws are shared by every method, `00_metrics.md`), garbage-trained v2 without flags is lower at every k in
   every seed: 0.0192 ± 0.0005 / 0.0225 ± 0.0004 / 0.0390 ± 0.0009 (n=3,
   `random_readings/nektar_uv/seed{0,1,2}/robust_shred_v2__garbage`, `garbage_silent_k{1,2,4}`), vs v1-mixed
   0.0220 ± 0.0025 / 0.0301 ± 0.0023 / 0.0678 ± 0.0078 (n=3). Garbage-trained SHRED ties v1-mixed at k = 1, 2
   (0.0238 / 0.0304) and beats it at k = 4 (0.0562 ± 0.0039). At p 0.3, v1-mixed silent is 0.0516 ± 0.0049 vs v2-garbage
   0.0329 ± 0.0031.

Other discrepancies (metadata, not results):

- residual_v1 entry header reads `PR #<n>` (LOG.md:20); it was merged as PR #23 (510b67d).
- residual_v1 "513 epochs" (LOG.md:22) is 20 × mean validation checks (25.67). Checks run at epoch 1 and every 20
  epochs (`00_metrics.md`), so the last check is at ≈ 20 × (n − 1) = 493. pod_shred_nektar's "≈ 410–510 vs ≈ 710"
  (LOG.md:40) uses 20 × (n − 1). Two conventions in one log.
- **Runs whose recorded `git_commit` does not contain the code they ran** (dirty tree; `git_commit` has no dirty flag,
  `src/get_shredded/runner.py:178-184`). `git grep` of the class or option at the recorded commit finds nothing:

  | Runs | Recorded commit | Missing at that commit | Code committed in |
  |---|---|---|---|
  | residual_v1 (6) | b029c5f | `ResidualSHREDv1` | a20c717 (PR #23) |
  | residual_flags_train (3) | c0bf9a9 | `flag_frac` | a47fab9 (PR #22) |
  | pod_shred_nektar `pod_trunk_*` (15) | 3437540 | `PODTrunkSHRED` | 9550a81 (PR #20) |
  | pod_shred_nektar `pod_shred*`, `shred__clean` (21) | c3e1246 | `PODSHRED` | 3437540 (PR #20) |
  | trunk_shred_nektar (22), trunk_shred_nektar_5k with early stopping (18) | ad911c5 | `FlowTrunkSHRED` | 951e57f (PR #15) |
  | physical_relation, part (a9097fb rows) | a9097fb | `early_stopping` option | bc09deb (PR #12) |
  | trunk_shred_wave, part 2 (`*_probes`, 12) | 3c588d8 | `probe_weight` | ac90759 (PR #14) |
  | trunk_shred_wave, part 1 (21) | 4c0335a | `TrunkSHRED` | 1c3254e (PR #13) |

  Whether the committed code equals what ran: unknown. 99d414b (trunk_shred_nektar_5k `__nostop`) and 8ba417c
  (dropout_baseline, random_readings) do contain the code.
- residual_flags rows (88) carry no commit or start time (`src/get_shredded/residual_flags.py:220-224`); only file
  modification times (2026-11-23 14:59–15:33).

## Ledger

"Runs without LOG" are listed after the entries.

| # | LOG entry (line) | Status |
|---|---|---|
| 1 | residual_v1 · exp · 2026-11-23 (L20) | verified |
| 2 | residual_flags · exp · PR #22 (L26) | **mismatch** (6; also 4, unknown basis) |
| 3 | pod_trunk_shred prototype · exp · PR #20 (L32) | verified |
| 4 | pod_shred_nektar · exp · PR #20 (L38) | verified |
| 5 | trunk_shred_nektar · exp · PR #19 (L44) | verified |
| 6 | autoresearch driver · feat · PR #17 (L50) | no runs |
| 7 | autoresearch core options · feat · PR #16 (L56) | no runs |
| 8 | parallel CPU default · feat · PR #15 (L62) | no runs |
| 9 | speed_benchmark · exp · PR #15 (L68) | no runs |
| 10 | trunk_shred_wave (probe supervision) · exp · PR #14 (L74) | verified |
| 11 | trunk_shred_wave · feat · PR #13 (L80) | verified |
| 12 | physical_relation · exp · PR #12 (L86) | verified (mismatch 5 is minor wording) |
| 13 | random_readings (rerun) · exp · PR #11 (L92) | **mismatch** (1, 2) |
| 14 | dropout_baseline (rerun) · exp · PR #11 (L98) | **mismatch** (3) |
| 15 | exact-k evaluation · feat · PR #9 (L104) | no runs |
| 16 | restructure · feat · PR #8 (L110) | no runs (its check run is not stored) |
| 17 | random_readings · exp · PR #7 (L116) | superseded by 13 |
| 18 | dropout_baseline · exp · PR #7 (L123) | superseded by 14 |

Status count: verified 7 (1, 3, 4, 5, 10, 11, 12), mismatch 3 (2, 13, 14), no runs 6 (6, 7, 8, 9, 15, 16),
superseded 2 (17, 18).

---

### 1. residual_v1 (LOG.md:20-24)

| Field | Value |
|---|---|
| Question | Can v1 learn to use its own residual? (`ResidualSHREDv1`, two passes, residual as 2 extra channels) |
| Prediction | None recorded (LOG, `experiments/residual_v1/README.md`) |
| Config / branch | `configs/experiment/residual_v1.yaml`; branch `exp/residual-v1` (a20c717), PR #23 |
| Runs | `residual_v1/nektar_uv/seed{0,1,2}/robust_shred_v1_residual__garbage`, `.../robust_shred_v1__garbage__nostop`; comparators from `random_readings` (v1-garbage, v1-missing) and `residual_flags_train` (v1-mixed) |
| Match | config + date (2026-11-23 16:30–16:39, after PR #22 merge 16:24) + numbers. Sure. Device mps for all compared runs |
| Metric / split | `garbage_silent_k{1,2,4}.err`, `clean.err`, `pass1__*` (residual channels = 0); test |
| Status | verified (metadata: PR placeholder, epoch convention) |

| Run | k = 1 | k = 2 | k = 4 | clean | n |
|---|---:|---:|---:|---:|---:|
| residual v1 (pass 2) | 0.0325 ± 0.0032 | 0.0413 ± 0.0029 | 0.0810 ± 0.012 | 0.0246 ± 0.0045 | 3 |
| residual v1 pass 1 (r = 0) | 0.0337 ± 0.0031 | 0.0424 ± 0.0033 | 0.0793 ± 0.010 | 0.0259 ± 0.0046 | 3 |
| v1-garbage (`random_readings/.../robust_shred_v1__garbage`) | 0.0405 ± 0.0038 | 0.0551 ± 0.0072 | 0.111 ± 0.013 | 0.0318 ± 0.0026 | 3 |
| v1-garbage, no early stopping (`residual_v1/.../robust_shred_v1__garbage__nostop`) | 0.0293 ± 0.0046 | 0.0342 ± 0.0048 | 0.0667 ± 0.013 | 0.0269 ± 0.0045 | 3 |
| v1-mixed, silent (`residual_flags_train/.../robust_shred_v1__garbage_mixed`) | 0.0220 ± 0.0025 | 0.0301 ± 0.0023 | 0.0678 ± 0.0078 | 0.0169 ± 0.0049 | 3 |
| v1-missing, oracle (`random_readings/.../robust_shred_v1__missing`, missing/oracle) | 0.0115 ± 0.0009 | 0.0125 ± 0.0011 | 0.0187 ± 0.0025 | 0.0101 ± 0.0008 | 3 |

Wall time 157 ± 18 s vs v1-garbage 50 s (n=3 each, mps), ratio 3.1. Validation checks: residual v1 25.7 (n=3);
v1-garbage 21 / 16 / 16; nostop 51 (= 1000 epochs). LOG numbers reproduce (k = 1: 0.0325 printed as 0.033).
LOG conclusion: no measurable gain from the residual; early stopping held back v1-garbage. The runs support both
(residual vs pass 1 differ by ≤ 0.002 at every k; nostop beats residual v1 at k = 1, 2, 4).

### 2. residual_flags (LOG.md:26-30)

| Field | Value |
|---|---|
| Question | Can physics-free test-time residual flags replace oracle flags? |
| Prediction | Step 0 (self-influence) was the go/no-go check (`experiments/residual_flags/README.md:43`); no numeric prediction |
| Config / branch | `configs/experiment/residual_flags.yaml`, `residual_flags_train.yaml`; branch `exp/residual-flags` (a47fab9), PR #22 |
| Runs | `residual_flags/nektar_uv/seed{0,1,2}/<source>__<variant>` (66), `residual_flags_train/nektar_uv/seed{0,1,2}/robust_shred_v1__garbage_mixed` (3) |
| Match | config (run names = source × variant) + file mtimes 2026-11-23 15:20–15:33 + numbers. Sure |
| Metric / split | `garbage_k<k>.err` (= source run's `garbage_silent_k<k>` draws), `garbage_k<k>.detection.{recall,false_alarm}` per (window, probe); test |
| Status | **mismatch** (6: "best without an oracle" scope); 4 (q spread basis unknown) |

Error at k = 2 (n=3 each):

| Source model | oracle | none (silent) | residual q 0.99 | soft | top-k |
|---|---:|---:|---:|---:|---:|
| v1-missing | 0.0125 ± 0.0011 | 0.123 ± 0.027 | 0.223 ± 0.035 | 0.190 ± 0.036 | 0.0948 ± 0.023 |
| v1-garbage | 0.0642 ± 0.017 | 0.0551 ± 0.0072 | 0.150 ± 0.028 | 0.163 ± 0.022 | — |
| v1-mixed | 0.0194 ± 0.0050 | 0.0301 ± 0.0023 | 0.0690 ± 0.011 | 0.0716 ± 0.013 | 0.0203 ± 0.0051 |
| shred_mask (missing) | 0.0804 ± 0.0013 | 0.0763 ± 0.0049 ¹ | 0.145 ± 0.019 | — | — |

¹ from `random_readings/.../shred_mask__missing`, `garbage_silent_k2` (no silent variant in residual_flags).

False-alarm rate (q 0.99) at k = 0 / 1 / 2: v1-missing 0.093 / 0.432 / 0.656; shred_mask 0.079 / 0.549 / 0.780;
v1-garbage 0.075 / 0.148 / 0.278; v1-mixed 0.087 / 0.157 / 0.264 (n=3). Recall 0.97–1.00 for every model, k and q.
Top-k, v1-mixed, k = 1 / 2 / 4: 0.0180 / 0.0203 / 0.0490 vs oracle 0.0178 / 0.0194 / 0.0304 (n=3).
Oracle and silent variants equal their source runs to 4 digits (e.g. v1-garbage oracle k1 0.0452 =
`random_readings` `garbage_oracle_k1` 0.0452).
Not checked (not in the harvest): self-influence (`self_influence__*.json`), rank accuracy, score medians.
LOG conclusion: fixed-threshold residual flags are worse than no flags for every model; correct flags help only a
mask-trained model; v1-mixed without flags is the best non-oracle option. The runs support the first two at k ≥ 1.
The third holds only among v1 variants (mismatch 6: v2-garbage is lower at every k) and was further weakened by
entry 1 (v1-garbage without early stopping: 0.0342 vs 0.0301 at k = 2).

### 3. pod_trunk_shred prototype (LOG.md:32-36)

| Field | Value |
|---|---|
| Question | Can a continuous POD trunk T(x, y) carry a continuity loss? |
| Prediction | None recorded |
| Config / branch | `configs/experiment/pod_shred_nektar.yaml` (methods `pod_trunk_shred*` defined in it); `exp/pod-shred-nektar` (9550a81), PR #20 |
| Runs | `pod_shred_nektar/nektar_uv/seed{0,1,2}/pod_trunk_shred{,_coef,_div,_train,_train_div}__clean` |
| Match | config + commit 3437540 / date 2026-11-23 10:0x–10:48 + numbers. Sure. Device cpu |
| Metric / split | `clean.err`; `div_rel.held_out`; test |
| Status | verified |

| Run | clean.err | div_rel (held-out) | n |
|---|---:|---:|---:|
| frozen, field loss | 0.00769 ± 0.00025 | 0.126 ± 0.004 | 3 |
| frozen, coef loss | 0.00982 ± 0.0012 | 0.126 ± 0.004 | 3 |
| frozen + continuity 1e-3 | 0.00738 ± 0.00004 | 0.126 ± 0.004 | 3 |
| trained trunk | 0.00670 ± 0.00075 | 0.102 ± 0.005 | 3 |
| trained + continuity | 0.00676 ± 0.0013 | 0.095 ± 0.012 | 3 |
| POD SHRED r 16 (reference) | 0.00252 ± 0.00031 | — | 3 |

Not checked (notebook only): exact-coefficient errors 0.0071 / 2.9e-4, data FD divergence 0.003, 0.7 % cancellation.
`trunk_fit.mean_error` 0.0043 (n=3) agrees with "trunk values ≈ 0.5 % off".

### 4. pod_shred_nektar (LOG.md:38-42)

| Field | Value |
|---|---|
| Question | SHRED predicting POD coefficients instead of the full field; field vs coefficient loss |
| Prediction | None recorded |
| Config / branch | `configs/experiment/pod_shred_nektar.yaml`; `exp/pod-shred-nektar`, PR #20 |
| Runs | `pod_shred_nektar/nektar_uv/seed{0,1,2}/{shred,pod_shred,pod_shred_r32,pod_shred_r64,pod_shred_coef_r16,_r32,_r64}__clean` |
| Match | config + commit c3e1246 / 2026-11-23 09:35–10:48 + numbers. Sure. Device cpu |
| Metric / split | `clean.err` (= `none_oracle_p0.err`, the `clean` corruption has no noise); test |
| Status | verified |

| Run | clean.err | params | wall s | val. checks | n |
|---|---:|---:|---:|---:|---:|
| SHRED | 0.00214 ± 0.00027 | 4.21 M | 43 | 36.7 | 3 |
| POD field r 16 / 32 / 64 | 0.00252 ± 0.00031 / 0.00269 ± 0.00026 / 0.00282 ± 0.00077 | 217k / 230k / 255k | 12–14 | 23.7–26.7 | 3 |
| POD coef r 16 / 32 / 64 | 0.00281 ± 0.00016 / 0.0106 ± 0.0021 / 0.0197 ± 0.0036 | same | 7–8 | 21.3–24.3 | 3 |

LOG conclusion: field-loss POD ≈ 3× cheaper, ≈ 20 % less accurate (≈ one seed std); coefficient loss degrades with
rank. Supported (ratio 1.17, std 0.0003). Projection floors (2.9e-4 / 2.4e-6 / 1.6e-6) are not in the runs.
Note: the same SHRED config on mps (`trunk_shred_nektar/.../shred__clean`, only `cfg.experiment` differs) gives
0.00265 ± 0.00015 (n=3): the device moves SHRED by as much as the POD output does.

### 5. trunk_shred_nektar (LOG.md:44-48)

| Field | Value |
|---|---|
| Question | Does a DeepONet-style trunk SHRED (+ continuity loss) work on Nektar (u, v)? |
| Prediction | "The trunk underfits because it trains slowly" (the user's hypothesis, LOG.md:47) |
| Config / branch | `configs/experiment/trunk_shred_nektar.yaml`, `trunk_shred_nektar_5k.yaml`; `exp/trunk-nektar` (951e57f, code via PR #15), `exp/trunk-nektar-results` (93f654a), PR #19 |
| Runs | A: `trunk_shred_nektar/nektar_uv/seed{0,1,2}/{shred,flow_trunk_shred_w256_cos_lr3,flow_trunk_shred_div,_div_weak,_div_strong}__clean`; seed-0 search: 7 runs `seed0/flow_trunk_shred*`; B: `trunk_shred_nektar_5k/nektar_uv/seed{0,1,2}/*__nostop` (99d414b); first B attempt with early stopping: same folder, no suffix (ad911c5) |
| Match | config + commits/dates 2026-11-21/22 + numbers. Sure. Device mps |
| Metric / split | `clean.err`; test. The seed-0 search ranks on this (test) metric |
| Status | verified |

| Run (λ = continuity weight) | A: 1000 epochs, ES | B: 5000 epochs, no ES | B per seed 0 / 1 / 2 |
|---|---:|---:|---|
| SHRED | 0.00265 ± 0.00015 | 0.00126 ± 0.00049 | 0.0019 / 0.0008 / 0.0011 |
| trunk w256, fixed lr 1e-3 | 0.0437 (seed 0 only, n=1) | 0.0108 ± 0.0006 | 0.0109 / 0.0114 / 0.0101 |
| trunk w256, cosine from 3e-3 | 0.0400 ± 0.0021 | 0.0227 ± 0.023 | 0.0550 / 0.0066 / 0.0065 |
| + λ 1e-4 | 0.0401 ± 0.0022 | 0.0225 ± 0.023 | 0.0544 / 0.0066 / 0.0064 |
| + λ 1e-3 | 0.0398 ± 0.0021 | 0.0392 ± 0.028 | 0.0755 / 0.0358 / 0.0064 |
| + λ 1e-2 | 0.0392 ± 0.0018 | 0.0217 ± 0.022 | 0.0526 / 0.0062 / 0.0062 |

All A runs used 51 checks (= 1000 epochs, no early stop). First B attempt (ES on): 23–45 checks (≈ 440–880 epochs),
means 0.040–0.053 per run (n=3). Seed-0 search (n=1 each): base 0.0528, w128 0.0483, w256 0.0437, ff32 0.0659, w256_ff32 0.0444,
cos 0.0786, w256_cos 0.0446, w256_cos_lr3 0.0371. Data divergence "0.3 %" is not in the runs.
LOG conclusion supported: trunk 15× SHRED at 1000 epochs, 5–9× at 5000; one seed diverges in every cosine run;
the λ 1e-2 gain (0.0062 vs 0.0066 / 0.0065) rests on 2 seeds.

### 6. autoresearch driver (LOG.md:50-54)

Feature. Claims a dry run (wave, 20 epochs, 3 steps) and permission probes. No `outputs_auto/` and no `auto/*`
worktree exist (`01_repo_map.md`). Prediction: none. Branch `feat/autoresearch-driver`, PR #17. **No runs.**

### 7. autoresearch core options (LOG.md:56-60)

Feature. Claims "all 168 cached runs ... still match their fingerprints" and identical smoke metrics before/after.
The smoke runs are not stored under a distinguishable name; the 168-run check is not reproducible from stored files.
Branch `feat/autoresearch-core`, PR #16. **No runs.**

### 8. parallel CPU default (LOG.md:62-66)

Feature. Timing claims (29.6 s vs 47.1 s) have no stored output. Branch `exp/speed-benchmark`, PR #15. **No runs.**

### 9. speed_benchmark (LOG.md:68-72)

| Field | Value |
|---|---|
| Question | Which device / parallelism trains fastest on the M1 Pro? |
| Prediction | None recorded |
| Config / branch | `experiments/speed_benchmark/bench.sh`; `exp/speed-benchmark` (3941f97), PR #15 |
| Runs | `outputs/speed_benchmark/` does not exist (`01_repo_map.md`); `timings.csv`, `bench.log` absent (`02_runs.md`) |
| Status | **no runs** |

The device effect on accuracy it reports (SHRED 0.0104 CPU vs 0.0086 MPS at 100 epochs) cannot be checked; an
independent 1000-epoch pair exists (entry 4 note: 0.00214 cpu vs 0.00265 mps, n=3 each).

### 10. trunk_shred_wave, probe supervision (LOG.md:74-78)

| Field | Value |
|---|---|
| Question | Does fitting the trunk to the probe readings at every lag supervise u_t? |
| Prediction | None recorded |
| Config / branch | `configs/experiment/trunk_shred_wave.yaml`; `exp/trunk-probes` (ac90759), PR #14 |
| Runs | `trunk_shred_wave/wave/seed{0,1,2}/trunk_shred{,_pinn,_pinn_weak,_pinn_strong}_probes__clean` |
| Match | config + commit 3c588d8 / 2026-11-18 07:24–07:40 + numbers. Sure. Device mps |
| Metric / split | `clean.err` = τ = 0 error; test (wave: 49 windows) |
| Status | verified |

| Run | no probes | with probes | n |
|---|---:|---:|---:|
| λ = 0 | 0.0285 ± 0.0019 | 0.0432 ± 0.010 | 3 |
| λ = 1e-4 | 0.0354 ± 0.0083 | 0.0435 ± 0.019 | 3 |
| λ = 1e-3 | 0.0255 ± 0.0040 | 0.0354 ± 0.0083 | 3 |
| λ = 1e-2 | 0.129 ± 0.005 | 0.113 ± 0.025 | 3 |

û_t, window-error and copy-back numbers are notebook-only (not checked). LOG reports only λ = 0 and 1e-3 of the
four probe runs; the other two do not change the conclusion.

### 11. trunk_shred_wave (LOG.md:80-84)

| Field | Value |
|---|---|
| Question | Can a DeepONet-style trunk SHRED satisfy the wave PDE, and does it help? |
| Prediction | None recorded |
| Config / branch | `configs/experiment/trunk_shred_wave.yaml`; `feat/trunk-shred` (1c3254e), PR #13 |
| Runs | `trunk_shred_wave/wave/seed{0,1,2}/{shred,trunk_shred,trunk_shred_noff,trunk_shred_ff8,trunk_shred_pinn,_pinn_weak,_pinn_strong}__clean` |
| Match | config + commit 4c0335a / 2026-11-10 14:50–15:23 + numbers. Sure |
| Metric / split | `clean.err`; test. "Settings picked on seed-0 test error" (LOG.md:82) |
| Status | verified |

SHRED 0.0285 ± 0.0065; trunk λ 0 0.0285 ± 0.0019; trunk λ 1e-3 0.0255 ± 0.0040; no Fourier features 0.444 ± 0.023;
ff8 0.0352 ± 0.0055; λ 1e-2 0.129 ± 0.005; λ 1e-4 0.0354 ± 0.0083 (n=3 each). Residual, dispersion and û_t numbers
are notebook-only. LOG conclusion ("physics adds nothing the model uses") is about û_t, not checked here; the τ = 0
difference 0.0255 vs 0.0285 is within one seed std.

### 12. physical_relation (LOG.md:86-90)

| Field | Value |
|---|---|
| Question | Does reconstruction need a physical relation between probe readings and the field? |
| Prediction | "Hypothesis: no" (`experiments/physical_relation/README.md:9`) |
| Config / branch | `configs/experiment/physical_relation.yaml`; `exp/physical-relation` (a266e7c), PR #12 |
| Runs | `physical_relation/nektar_uv/seed{0,1,2}/{shred,sdn,robust_shred_v2}__noise[__{wave_input,random_input,shuffled_targets}][__nostop]` (63) |
| Match | config + commits a9097fb/bc09deb, 2026-11-08 16:22–17:21 + numbers. Sure. Device mps |
| Metric / split | `clean.err` (noise-free test input) and `train.err`; test. The noisy `none_oracle_p0` is 0–0.006 higher |
| Status | verified (mismatch 5, wording) |

| Input | SHRED | SDN | v2 | n |
|---|---:|---:|---:|---:|
| probes | 0.0040 ± 0.0006 | 0.0040 ± 0.0004 | 0.0069 ± 0.0014 | 3 |
| wave input | 0.0105 ± 0.0008 | 0.0156 ± 0.0037 | 0.0134 ± 0.0007 | 3 |
| wave input, no ES | 0.0137 ± 0.0045 | 0.0112 ± 0.0003 | 0.0281 ± 0.012 | 3 |
| random input | 0.0777 ± 0.019 | 0.340 ± 0.015 | 0.329 ± 0.005 | 3 |
| random input, no ES (train) | 0.0696 ± 0.021 (0.0139) | 0.397 ± 0.027 (0.0183) | 0.243 ± 0.12 (0.219; seed 1 0.0088) | 3 |
| shuffled targets | 0.330 ± 0.003 | 0.333 ± 0.0003 | 0.329 ± 0.005 | 3 |
| shuffled, no ES (train) | 0.406 ± 0.025 (0.254) | 0.398 ± 0.028 (0.263) | 0.393 ± 0.022 (0.274) | 3 |

LOG conclusion (revised 2026-11-10): wave input nearly matches probes, so the question is not yet tested. Supported:
wave input is 1.9–3.9× the probe error (v2 / SHRED / SDN), against ≈ 50–80× for the floor.

### 13. random_readings, rerun (LOG.md:92-96)

| Field | Value |
|---|---|
| Question | Rerun of the 2026-10-15 garbage experiment on `runner.py`, 3 seeds, plus exact k |
| Prediction | None recorded |
| Config / branch | `configs/experiment/random_readings.yaml`; `exp/rerun-baselines` (29ff071), PR #11 |
| Runs | `random_readings/nektar_uv/seed{0,1,2}/*` (33: 11 runs × 3) |
| Match | config + commit 8ba417c / 2026-11-07 17:43–18:02 + numbers. Sure. Device mps |
| Metric / split | `garbage_{silent,oracle}_p0.3.err`, `missing_oracle_p0.3.err`, `*_k<k>.err`, `clean.err`; test |
| Status | **mismatch** (1: "flags as input" scope; 2: "every meeting number reproduces") |

| Run | garbage silent p0.3 | garbage oracle p0.3 | missing oracle p0.3 | clean | n |
|---|---:|---:|---:|---:|---:|
| SHRED-noise | 0.119 ± 0.008 | = silent | 0.159 ± 0.006 | 0.0040 ± 0.0006 | 3 |
| SDN-noise | 0.168 ± 0.010 | = silent | 0.180 ± 0.006 | 0.0040 ± 0.0004 | 3 |
| SHRED-missing | 0.151 ± 0.011 | = silent | 0.0145 ± 0.0035 | 0.0102 ± 0.0027 | 3 |
| SHRED+mask-missing | 0.108 ± 0.006 | 0.128 ± 0.010 | 0.0113 ± 0.0018 | 0.0099 ± 0.0013 | 3 |
| SDN-missing | 0.190 ± 0.021 | = silent | 0.0243 ± 0.0017 | 0.0101 ± 0.0012 | 3 |
| v1-missing | 0.149 ± 0.013 | 0.0146 ± 0.0012 | 0.0146 ± 0.0012 | 0.0101 ± 0.0008 | 3 |
| v2-missing | 0.138 ± 0.018 | 0.0143 ± 0.0016 | 0.0143 ± 0.0016 | 0.0098 ± 0.0007 | 3 |
| gappy POD | 0.235 ± 0.009 | 0.0916 ± 0.009 | 0.0916 ± 0.009 | 0.00072 ± 0.00005 | 3 |
| SHRED-garbage | 0.0490 ± 0.0072 | = silent | 0.0881 ± 0.016 | 0.0197 ± 0.0025 | 3 |
| v1-garbage | 0.0736 ± 0.0055 | 0.0878 ± 0.010 | 0.0878 ± 0.010 | 0.0318 ± 0.0026 | 3 |
| v2-garbage | 0.0329 ± 0.0031 | 0.0423 ± 0.0022 | 0.0423 ± 0.0022 | 0.0162 ± 0.0001 | 3 |

Silent, per seed 0 / 1 / 2: v2-garbage 0.032 / 0.029 / 0.037, SHRED-garbage 0.056 / 0.039 / 0.051, v1-garbage
0.076 / 0.079 / 0.066: order v2 < SHRED < v1 in 3/3 seeds, as the LOG says. Silent k = 1 for dropout-trained models:
0.044 (mask) to 0.108 (SDN); garbage-trained v2 at k = 4: 0.039 ± 0.001.
"= silent": models without a flag input ignore flags, so the two conditions are the same computation.
Every Result number in LOG.md:94 reproduces. Conclusion items: mismatch 1 (scope of "flags as input"); the rest
(fault-specific learned robustness, exclusion invariance, detection bottleneck, flag-regime mismatch,
v2 0.033 → 0.042 with flags) match the runs.

### 14. dropout_baseline, rerun (LOG.md:98-102)

| Field | Value |
|---|---|
| Question | Rerun of the meeting dropout experiment on `runner.py` + exact k |
| Prediction | None recorded |
| Config / branch | `configs/experiment/dropout_baseline.yaml`; `exp/rerun-baselines`, PR #11 |
| Runs | `dropout_baseline/nektar_uv/seed{0,1,2}/*` (24: 8 runs × 3) |
| Match | config + commit 8ba417c / 2026-11-07 17:28–17:43 + numbers. Sure. Device mps |
| Metric / split | `missing_oracle_p0.3.err`, `missing_oracle_k<k>.err`, `clean.err`; test |
| Status | **mismatch** (3: SDN not ≤ 0.03 at k = 5) |

| Run | p 0.3 | k = 1 | k = 5 | k = 7 | clean | n |
|---|---:|---:|---:|---:|---:|---:|
| SHRED-noise | 0.159 ± 0.006 | 0.0806 ± 0.0038 | 0.272 ± 0.025 | 0.346 ± 0.027 | 0.0040 | 3 |
| SDN-noise | 0.180 ± 0.006 | 0.0917 ± 0.0040 | 0.293 ± 0.012 | 0.371 ± 0.008 | 0.0040 | 3 |
| SHRED-missing | 0.0145 ± 0.0035 | 0.0111 ± 0.0023 | 0.0284 ± 0.0085 | 0.153 ± 0.024 | 0.0102 | 3 |
| SHRED+mask | 0.0113 ± 0.0018 | 0.0092 ± 0.0013 | 0.0190 ± 0.0024 | 0.151 ± 0.028 | 0.0099 | 3 |
| SDN-missing | 0.0243 ± 0.0017 | 0.0141 ± 0.0012 | **0.0471 ± 0.0015** | 0.207 ± 0.005 | 0.0101 | 3 |
| v1-missing | 0.0146 ± 0.0012 | 0.0115 ± 0.0009 | 0.0275 ± 0.0050 | 0.126 ± 0.015 | 0.0101 | 3 |
| v2-missing | 0.0143 ± 0.0016 | 0.0110 ± 0.0011 | 0.0266 ± 0.0077 | 0.146 ± 0.015 | 0.0098 | 3 |
| gappy POD | 0.0916 ± 0.009 | 0.0705 ± 0.041 | 0.155 ± 0.010 | 0.354 ± 0.017 | 0.0007 | 3 |

Per seed at p 0.3: seed 0 SHRED 0.0097 < v1 0.0162 < v2 0.0166; seed 1 v2 0.0133 < v1 0.0135 < SHRED 0.0159;
seed 2 v2 0.0131 < v1 0.0140 < SHRED 0.0180: the order swaps, as the LOG says. The 8 dropout_baseline runs give the
same numbers as the same-named random_readings runs (different `config_id`, same device): reruns on mps are
deterministic.

### 15. exact-k evaluation (LOG.md:104-108)

Feature, PR #9 (`feat/exact-k`). Its check ("reproduces the meeting run bit for bit") ran before any stored run
(earliest stored run 2026-11-07). **No runs.** Conclusion: not written.

### 16. restructure (LOG.md:110-114)

Feature, PR #8 (`restructure`). The 20-epoch seed-0 reproduction check is not stored. Old results exist only in tag
`pre-restructure` (`02_runs.md`). **No runs.**

### 17. random_readings, meeting (LOG.md:116-121)

Status **superseded** by entry 13. Outputs `outputs/_legacy/meeting_*` absent. Comparison with the rerun (n=3, rerun
numbers): SHRED+mask 0.108 = 0.108, SHRED-noise 0.119 = 0.119, v1 0.149 = 0.149, SHRED-dropout 0.151 = 0.151,
SDN-noise 0.168 = 0.168, SDN-dropout 0.190 = 0.190, gappy POD 0.235 = 0.235; v2 0.141 vs 0.138. Garbage-trained,
seed 0 only (LOG) vs rerun seed 0: SHRED 0.045 vs 0.0564, v1 0.058 vs 0.0760, v2 0.031 vs 0.0324 (see mismatch 2).
SenseiverSDN (0.170) has no rerun.

### 18. dropout_baseline, meeting (LOG.md:123-127)

Status **superseded** by entry 14. "Noise-only 0.16–0.18 at p 0.3" = rerun 0.159 / 0.180; "dropout-trained or
masked 0.011–0.028" vs rerun 0.011–0.024 (the 0.028 was SenseiverSDN, not rerun); gappy POD 0.092 = 0.0916.

## Runs without a LOG entry

| Runs | n | What | Note |
|---|---|---|---|
| `physical_relation/wave/seed0/*` (21) | 1 | 20-epoch smoke of physical_relation on the wave (`cfg.train.epochs` 20) | Stored in the main output folder, not a `*_smoke` folder. Errors 0.54–1.02 (n=1). Not referred to in LOG or README results |
| `trunk_shred_nektar_long/nektar_uv/seed0/flow_trunk_shred__clean__nostop` | 1 | width-64 trunk, 5000 epochs | 0.0158 (n=1). The two other `_long` runs equal `trunk_shred_nektar_5k` seed 0 exactly |
| `trunk_shred_nektar_smoke{,200,1000,cfg}`, `trunk_shred_nektar_5k_smokecfg{,2}` | 1 | smoke runs (20 / 200 / 1000 epochs) | Workflow step 4 |
| `pod_shred_nektar_smoke`, `pod_trunk_smoke`, `pod_trunk_train_smoke` | 1 | smoke runs (20 epochs) | Workflow step 4 |
| `residual_flags_smoke`, `residual_flags_train_smoke`, `residual_v1_smoke` | 1 | smoke runs | `residual_flags_smoke` is 1000-epoch source models |
