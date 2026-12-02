# 04 — Synthesis: candidate paper claims and open threads

Audit 2026-12-02, branch `audit/2026-11`. Claims are derived from the runs in `docs/audit/runs.parquet`, not from
LOG.md's conclusions. Numbers: mean ± population std over seeds, n given; metric `metrics.<cond>.err` (aggregate
relative L2, unscaled), test split, unless stated (`00_metrics.md`). Per-entry detail and run ids: `03_ledger.md`.

Run-id shorthand: `RR/<run>` = `random_readings/nektar_uv/seed{0,1,2}/<run>`; `DB/` = `dropout_baseline/...`;
`RF/` = `residual_flags/...`; `RFT/` = `residual_flags_train/...`; `RV1/` = `residual_v1/...`;
`PR/` = `physical_relation/nektar_uv/...`; `POD/` = `pod_shred_nektar/...`; `TN/`, `TN5k/` = `trunk_shred_nektar{,_5k}/...`.

Evidence strength:

- **Strong**: n = 3, the effect holds in every seed, and it is ≥ 3× or structural (follows from the code).
- **Moderate**: n = 3 and consistent across seeds, but < 3×, one model, or one known confounder.
- **Weak**: n = 1, within the seed spread, or confounded with something not controlled.

## Scope that applies to every claim

These hold for every claim below and are the main limits on any paper claim from this repo:

| Limit | Fact | Ref |
|---|---|---|
| One flow, one dataset | Nektar cylinder wake (u, v), 200 snapshots; the wave is a check case only | `configs/data/nektar_uv.yaml`, CLAUDE.md |
| Few windows, interleaved split | 152 / 19 / 19 windows; split by random permutation, so test windows sit between training windows in time | `00_metrics.md`, `src/get_shredded/data.py:12-45` |
| Time-only input nearly suffices | A physically unrelated wave input gives 0.0105 ± 0.0008 (SHRED), probes 0.0040 ± 0.0006 (n=3, `PR/shred__noise__wave_input`, `PR/shred__noise`) | ledger entry 12 |
| One sensor setup | 8 QR-placed probes × 2 channels; no sensor-count or placement sweep in any stored run | `cfg.sensors` in runs.parquet |
| n = 3 seeds, coupled | One seed changes split, placement, init, noise and faults together; std is population (ddof 0) | `00_metrics.md` |
| Two devices | Runs before 2026-11-21 on mps, pod_shred_nektar on cpu. Same SHRED config: 0.00214 ± 0.00027 cpu vs 0.00265 ± 0.00015 mps (n=3 each, `POD/shred__clean`, `TN/shred__clean`) | ledger entry 4 |
| Faults | Only `missing` and `garbage` (i.i.d. N(0.5, 0.5) per lag, whole window). `stuck`, `drift` not implemented; `missing`/silent never run | `src/get_shredded/corruption.py:41`, `01_repo_map.md` |
| Untuned methods, early stopping | One set of hyperparameters for all; patience 5 on a corrupted validation set stops garbage-trained models early (claim 7) | `configs/config.yaml:73` |
| Code provenance | 8 run groups ran on code not in their recorded commit | ledger "Other discrepancies" |
| Methods named in the brief without runs | SenseiverSDN: no stored run. "T-SHRED": no code by that name; which method it means is unknown | `01_repo_map.md` |

## Candidate claims

### C1. A model trained without faults fails on one missing probe — Strong

Noise-trained SHRED: clean 0.0040 ± 0.0006 → missing/oracle k = 1 0.0806 ± 0.0038 (20×); SDN 0.0040 ± 0.0004 →
0.0917 ± 0.0040 (n=3 each, `DB/shred__noise`, `DB/sdn__noise`). At p 0.3: 0.159 ± 0.006, 0.180 ± 0.006.
Gaps: one flow, 8 probes. Gappy POD (16 measurements for 16 modes) also fails at k = 1: 0.0705 ± 0.041 (n=3).

### C2. Training with the fault (dropout) restores robustness to it, at a clean-accuracy cost — Strong

Dropout-trained SHRED / SHRED+mask / v1 / v2 at missing p 0.3: 0.0113–0.0146 (n=3 each, `DB/*__missing`), against
0.159 for noise-trained SHRED; ≤ 0.028 up to k = 5 of 8, except SDN 0.0471 ± 0.0015. Clean cost: 0.0040 → 0.0098–0.0102
(≈ 2.5×). At k = 7 every model is 0.13–0.21.
Gaps: no architecture ranking under dropout (the order of SHRED, v1, v2 changes between seeds; ledger entry 14).

### C3. Learned robustness does not transfer between fault types — Strong

- Missing-trained under silent garbage p 0.3: 0.108–0.190 (n=3 each, `RR/*__missing`); SHRED-missing 0.151 ± 0.011
  is worse than noise-trained SHRED 0.119 ± 0.008 in each seed (0.160 / 0.158 / 0.134 vs 0.110 / 0.128 / 0.119).
- Garbage-trained under missing/oracle p 0.3: SHRED 0.0881 ± 0.016, v1 0.0878 ± 0.010, v2 0.0423 ± 0.0022, vs 0.011–0.015
  for missing-trained models (n=3 each).
Gaps: only two fault types, and both are easy to tell apart (constant 0 vs i.i.d. values often outside [0, 1]).
Whether this holds for stuck or drift faults is untested.

### C4. Excluding flagged probes (attention mask or gappy POD) makes a model exactly fault-agnostic — Strong (structural)

v1-missing garbage/oracle = missing/oracle = 0.0146 ± 0.0012; v2 0.0143 ± 0.0016; gappy POD 0.0916 ± 0.009 (n=3 each,
`RR/robust_shred_v{1,2}__missing`, `RR/gappy_pod__clean`), identical to 4 digits in every seed. This follows from the
code: the flag becomes a `key_padding_mask` and the value is never attended to (`src/get_shredded/runner.py:235-256`,
`src/get_shredded/corruption.py:180-186`, `src/get_shredded/robust_shred.py:101`).
Gaps: needs correct flags (an oracle); C6 shows they are hard to get.

### C5. Flags given as an extra input, with the faulty value left in place, are fault-specific — Moderate

`shred_mask` (SHRED + flag channels; raw value kept, `src/get_shredded/runner.py:404-411`), trained on missing:
garbage with true flags 0.128 ± 0.010 is worse than without flags 0.108 ± 0.006, in each seed (0.127 / 0.140 / 0.117 vs
0.113 / 0.112 / 0.100), against 0.0113 ± 0.0018 for missing/oracle (n=3, `RR/shred_mask__missing`).
Gaps: one model. The obvious variant, zeroing flagged values before the input, would by construction present exactly
the missing-fault input (0.0113); it was never run, so "flags as input" in general is not tested (ledger mismatch 1).

### C6. Undetected (silent) garbage is the hard case; training on it closes most of the gap, but not all — Strong for the gap

- Dropout-trained models under silent garbage p 0.3: 0.108–0.190; with oracle exclusion 0.014–0.015 (≈ 10×, C4).
- Garbage-trained, silent p 0.3: v2 0.0329 ± 0.0031, SHRED 0.0490 ± 0.0072, v1 0.0736 ± 0.0055 (n=3,
  `RR/*__garbage`): 1.5–3.3× better than the best dropout-trained model (0.108), still 2–5× worse than oracle exclusion.
- Exactly k silent faults, garbage-trained v2: 0.0192 / 0.0225 / 0.0390 at k = 1 / 2 / 4, std ≤ 0.001 (n=3).
- Cost: clean 0.016–0.032 vs 0.010 for dropout-trained.
Gaps: architecture ordering (v2 < SHRED < v1, 3/3 seeds) is confounded by early stopping (C7); the garbage is i.i.d.
per lag, the easiest silent fault to detect from a time series.

### C7. Early stopping on a fault-corrupted validation set under-trains garbage-trained models — Moderate

v1-garbage, silent k = 2: 0.0551 ± 0.0072 with early stopping (16–21 validation checks) vs 0.0342 ± 0.0048 with
1000 epochs, lower in each seed (0.045 / 0.057 / 0.063 vs 0.037 / 0.038 / 0.027) (n=3, `RR/robust_shred_v1__garbage`,
`RV1/robust_shred_v1__garbage__nostop`). Garbage-trained SHRED and v2 also stopped early (23.3 and 22.3 checks, n=3)
but have no no-stop run.
Gaps: one model. Every garbage-trained comparison in random_readings and residual_flags carries this confound; the
v2 < SHRED < v1 ordering is unresolved until SHRED and v2 are rerun without early stopping.

### C8. Partly flagged training (flag_frac 0.5) helps v1 but is not the best non-oracle option — Moderate

v1-mixed (`RFT/robust_shred_v1__garbage_mixed`), silent k = 1 / 2 / 4: 0.0220 / 0.0301 / 0.0678 (n=3) vs v1-garbage
with early stopping 0.0405 / 0.0551 / 0.111 and without 0.0293 / 0.0342 / 0.0667. With oracle flags it reaches
0.0178 / 0.0194 / 0.0304 (n=3, `RF/robust_shred_v1__garbage_mixed__oracle`).
Garbage-trained v2 with no flags is lower at every k in every seed (0.0192 / 0.0225 / 0.0390, n=3), so "best without
an oracle" (LOG.md:29) does not hold across the repo (ledger mismatch 6).
Gaps: v1-mixed has no no-stop run; no v2-mixed run.

### C9. Test-time residual flags with a clean-calibrated threshold do worse than no flags — Strong

At k = 2, residual flags (q 0.99) vs no flags: v1-missing 0.223 ± 0.035 vs 0.123 ± 0.027; v1-garbage 0.150 ± 0.028 vs
0.0551 ± 0.0072; v1-mixed 0.0690 ± 0.011 vs 0.0301 ± 0.0023; shred_mask 0.145 ± 0.019 vs 0.0763 ± 0.0049 (n=3 each,
`RF/*`). Recall is 0.97–1.00, but the false-alarm rate on healthy probes is 0.15–0.78 at k = 1–2 (0.075–0.093 at k = 0,
where q 0.99 targets 0.01). Holds for q 0.95, 0.99, 0.999 and for soft weights.
Partial positive: top-k flags with the true k given, v1-mixed: 0.0180 / 0.0203 / 0.0490 at k = 1 / 2 / 4 vs oracle
0.0178 / 0.0194 / 0.0304 (n=3) — the score ranks faulty probes, the threshold is what fails. Requires knowing k.
Gaps: one fault type (i.i.d. garbage); rank-accuracy numbers are notebook-only (not in the harvest).

### C10. A two-pass residual input gives v1 nothing measurable — Moderate

Residual v1 vs its own pass 1 (residual = 0), silent k = 1 / 2 / 4: 0.0325 / 0.0413 / 0.0810 vs 0.0337 / 0.0424 / 0.0793
(n=3, `RV1/robust_shred_v1_residual__garbage`); differences ≤ 0.002, well within seed std. v1-garbage trained 1000
epochs is lower at k = 1, 2, 4 (C7).
Gaps: one architecture, one training length (early stopped at 25.7 checks).

### C11. Clean accuracy: POD-coefficient output with a field loss is cheaper at ≈ the same error; coefficient loss degrades with rank — Moderate / Strong

Field loss r = 16 / 32 / 64: 0.00252 ± 0.00031 / 0.00269 ± 0.00026 / 0.00282 ± 0.00077 vs SHRED 0.00214 ± 0.00027, at
217k–255k vs 4.21 M parameters and 12–14 s vs 43 s (n=3, cpu, `POD/*`). Coefficient loss: 0.00281 / 0.0106 / 0.0197
(n=3): degrades 7× from r 16 to 64 (Strong).
Gaps: the 17 % SHRED-vs-POD gap is the size of the cpu-vs-mps difference for the same SHRED (24 %, scope table); clean
data only, no faults.

### C12. Physics losses (continuity, wave PDE) show no measurable accuracy benefit here — Weak (negative)

- Nektar flow trunk, 1000 epochs: λ 1e-4 / 1e-3 / 1e-2 0.0401 / 0.0398 / 0.0392 vs λ 0 0.0400 (n=3, std ≈ 0.002;
  `TN/*`). 5000 epochs, no early stopping: λ 1e-2 0.0062 / 0.0062 vs 0.0066 / 0.0065 on seeds 1, 2; seed 0 diverges in
  every cosine run (`TN5k/*__nostop`).
- POD trunk: continuity λ 1e-3 changes div_rel 0.102 → 0.095 ± 0.012 and error 0.00670 → 0.00676 (n=3).
- Wave trunk: λ 1e-3 0.0255 ± 0.0040 vs λ 0 0.0285 ± 0.0019 (n=3), within seed std; settings chosen on seed-0 test error.
- Trunk models are 15× (1000 epochs) and 5–9× (5000 epochs) worse than SHRED on Nektar.
Gaps: clean data and the interleaved split only; the trunk is under-trained; no fault experiment uses a trunk model,
so these results do not touch the robustness question.

### C13. The models can fit arbitrary input–target pairs — Moderate (validity evidence, not a contribution)

SDN on a fixed random input without early stopping: train 0.0183 ± 0.0038, test 0.397 ± 0.027 (n=3,
`PR/sdn__noise__random_input__nostop`). SHRED on random input: test 0.0777 ± 0.019 (n=3). Supports reading the
Nektar errors as interpolation in time (scope table), not as recovery of physics.

## Claims the LOG makes that the runs do not support as written

See `03_ledger.md`, mismatches 1–6. The two that matter for a paper:

- "Flags as input are not fault-agnostic" → only "flags as input without zeroing" was tested (C5).
- "Best without an oracle: v1-mixed with no flags" → garbage-trained v2 is lower at every k (C8).

## Open threads

Ordered by how much they would change the claims above. None of these are run; listing them is not a request to run.

1. **Early stopping confound (C6, C7, C8).** Garbage-trained SHRED and v2, and v1-mixed, have no run without early
   stopping. Until then the architecture ordering under silent garbage is unresolved.
2. **Flags as input with zeroing (C5).** Not run. It would show whether the failure is the input design or the
   flag-as-input idea itself.
3. **Realistic faults.** `stuck` and `drift` are planned, not built (`docs/protocol.md:80-87`); `missing`/silent is
   possible but never run. C3, C6 and C9 rest on i.i.d. garbage only.
4. **Physical relation / split.** Time-only input nearly matches the probes under the interleaved split (C13, scope).
   The planned next step (block split with a periodic phase clock, `experiments/physical_relation/README.md:117`)
   would decide whether any result here generalises beyond interpolation in time.
5. **Sensor count and placement.** Every stored run uses 8 QR probes. Robustness vs probe redundancy (gappy POD has
   none at 8 × 2 = 16 measurements for 16 modes) is untested.
6. **Detection.** The residual score ranks well but a fixed clean-data threshold fails (C9). LOG leads: within-window
   relative rule, score as a trained input, tuned flag fraction.
7. **Device.** cpu vs mps changes SHRED's clean error by ≈ 24 % (n=3 each). Comparisons across experiments run on
   different devices (e.g. pod_shred_nektar vs trunk_shred_nektar) are not like for like.
8. **Meeting reproduction.** Garbage-trained SHRED seed 0 was 0.045 at the meeting (LOG.md:119) vs 0.0564 in the rerun;
   cause unknown, legacy outputs absent (ledger mismatch 2).
9. **SenseiverSDN** (final experiments only, per CLAUDE.md) and **T-SHRED** (no code under that name) have no runs.
10. **Provenance.** Runs record a commit but no dirty flag; 8 run groups ran uncommitted code. The brief's note that
    `exp/pod-shred-nektar` has uncommitted work in a worktree could not be checked: `../get-shredded.worktrees`
    holds only `.DS_Store` and `git worktree list` shows one checkout (`01_repo_map.md`).
11. **Trunk training** (C12): lower cosine start or warm-up, gradient clipping, best-checkpoint restore without early
    stopping (LOG.md:47). Only relevant if a physics-informed model enters the fault study.
