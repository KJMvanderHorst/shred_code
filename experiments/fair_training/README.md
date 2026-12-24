# fair_training

**Status:** tentative
**Code:** branch `exp/fair-training`, PR #<n> (merge commit `<sha>` once merged)

## Question

On the test split, does RobustSHRED v2 trained on garbage still beat SHRED trained on garbage when both
train long enough? This checks the 12 December autoresearch result (branch `auto/2026-12-12`, `auto/report.md`),
which was measured on the validation split: mean silent-garbage error over k = 1–4 was v2 0.0181, v1 0.0323 and SHRED 0.0332.

## Decision rule (written before any result was looked at)

- **Primary score:** the mean of `garbage_silent_k{1,2,3,4}_err`.
- **Primary comparison:** v2 at patience 25 (`fair_training_p25`, `robust_shred_v2__garbage`) against SHRED's
  validation-selected setting (`fair_training_default`, `shred__garbage__nostop`: 1000 epochs, no early stopping).
- **Secondary comparison:** v2 at patience 25 against SHRED at patience 25 (both `fair_training_p25`).
- **"Confirmed"** = v2 lower on 3/3 seeds **and** the mean gap larger than the larger of the two seed stds
  (population std over seeds), in **both** comparisons.

## Protocol deviations

- `fair_training_p25`: `train.epochs: 3000`, `train.patience: 25` for every run (default 1000 / 5). The 12 December
  run picked this rule for v1 and v2 on the validation split.
- `fair_training_default`: SHRED is also run with `early_stopping: false`, here as a comparison arm, not as a
  decoupling test. The 12 December run picked this setting for SHRED on the validation split.

Seeds, split (test), placement, architectures, metrics and corruption settings are the defaults.

## Run set

Both files have identical `eval.conditions`: clean (`{corruption: clean, flags: oracle, ps: [0.0]}`) and silent
garbage with exactly k = 0–7 faulty probes (`{corruption: garbage, flags: silent, ks: all}`). Seeds 0, 1, 2.
All runs are trained on garbage.

| file | training rule | runs |
|---|---|---|
| `fair_training_default` | 1000 epochs, patience 5 | `shred`, `shred` (`early_stopping: false`), `robust_shred_v1`, `robust_shred_v2`, `sdn`, `senseiver_sdn` |
| `fair_training_p25` | 3000 epochs, patience 25 | `shred`, `robust_shred_v1`, `robust_shred_v2`, `sdn`, `senseiver_sdn` |

6 × 3 + 5 × 3 = 33 runs.

```
uv run python scripts/run.py +experiment=fair_training_default
uv run python scripts/run.py +experiment=fair_training_p25
```

Device: `cpu`, 6 workers (the default). Do not compare with the MPS results in `outputs/random_readings`.

**Check:** the test masks and noise must be identical between the two experiments: for each seed, the `test_mask_*`
and `test_noise` arrays of both `seed_info.npz` files are compared.

## Results

Copied from `outputs/fair_training_{default,p25}/nektar_uv/` (per-seed `result.json`; the means equal `summary.json`).
Mean ± population std over seeds 0, 1, 2, CPU. Silent garbage, exactly k faulty probes. "checks" = validation checks
used per seed (every 20 epochs). Notebook: `notebooks/fair_training.ipynb`.

| rule | run | clean | k = 1 | k = 2 | k = 4 | k = 7 | **mean k = 1–4** | checks |
|---|---|---|---|---|---|---|---|---|
| 1000 / p5 | SHRED | 0.0182 ± 0.0034 | 0.0222 ± 0.0018 | 0.0279 ± 0.0009 | 0.0542 ± 0.0025 | 0.2848 ± 0.0199 | 0.0354 ± 0.0009 | 21 / 16 / 20 |
| 1000, no stop | SHRED | 0.0190 ± 0.0036 | 0.0216 ± 0.0015 | 0.0262 ± 0.0012 | 0.0475 ± 0.0006 | 0.2750 ± 0.0072 | 0.0323 ± 0.0010 | 51 / 51 / 51 |
| 1000 / p5 | v1 | 0.0242 ± 0.0047 | 0.0346 ± 0.0043 | 0.0440 ± 0.0057 | 0.0874 ± 0.0091 | 0.2868 ± 0.0129 | 0.0572 ± 0.0070 | 34 / 22 / 21 |
| 1000 / p5 | v2 | 0.0145 ± 0.0018 | 0.0168 ± 0.0018 | 0.0206 ± 0.0023 | 0.0348 ± 0.0026 | 0.2099 ± 0.0085 | 0.0243 ± 0.0023 | 28 / 30 / 24 |
| 1000 / p5 | SDN | 0.0297 ± 0.0101 | 0.0490 ± 0.0098 | 0.0689 ± 0.0106 | 0.1768 ± 0.0111 | 0.3395 ± 0.0033 | 0.1028 ± 0.0110 | 32 / 22 / 15 |
| 1000 / p5 | SenseiverSDN | 0.0350 ± 0.0086 | 0.0407 ± 0.0057 | 0.0513 ± 0.0034 | 0.1154 ± 0.0108 | 0.3350 ± 0.0087 | 0.0692 ± 0.0022 | 25 / 26 / 23 |
| 3000 / p25 | SHRED | 0.0167 ± 0.0018 | 0.0208 ± 0.0012 | 0.0263 ± 0.0005 | 0.0528 ± 0.0037 | 0.2870 ± 0.0186 | 0.0339 ± 0.0017 | 66 / 36 / 60 |
| 3000 / p25 | v1 | 0.0165 ± 0.0038 | 0.0211 ± 0.0048 | 0.0261 ± 0.0035 | 0.0495 ± 0.0065 | 0.2703 ± 0.0187 | 0.0328 ± 0.0051 | 132 / 83 / 67 |
| 3000 / p25 | **v2** | 0.0116 ± 0.0009 | 0.0132 ± 0.0010 | 0.0148 ± 0.0012 | 0.0255 ± 0.0013 | 0.1992 ± 0.0034 | **0.0182 ± 0.0012** | 66 / 107 / 72 |
| 3000 / p25 | SDN | 0.0175 ± 0.0028 | 0.0331 ± 0.0060 | 0.0511 ± 0.0106 | 0.1466 ± 0.0281 | 0.3262 ± 0.0132 | 0.0796 ± 0.0158 | 151 / 42 / 82 |
| 3000 / p25 | SenseiverSDN | 0.0232 ± 0.0027 | 0.0273 ± 0.0028 | 0.0332 ± 0.0028 | 0.0778 ± 0.0111 | 0.3400 ± 0.0126 | 0.0461 ± 0.0043 | 113 / 151 / 61 |

**Decision rule** (primary score per seed, 0 / 1 / 2):

| comparison | v2 (3000 / p25) | SHRED | v2 lower | gap | larger std | |
|---|---|---|---|---|---|---|
| primary: vs SHRED 1000, no stop | 0.0175 / 0.0174 / 0.0199 | 0.0315 / 0.0337 / 0.0316 | 3/3 | 0.0140 | 0.0012 | pass |
| secondary: vs SHRED 3000 / p25 | 0.0175 / 0.0174 / 0.0199 | 0.0317 / 0.0358 / 0.0341 | 3/3 | 0.0156 | 0.0017 | pass |

**Verdict: confirmed.** v2 beats SHRED in both comparisons, on every seed, by more than 8× the larger seed std.

**Check:** for every seed, the `test_noise` and all `test_mask_*` arrays (p0, k0–k7) are identical in the two
experiments' `seed_info.npz`.

The test-split scores match the 12 December validation scores closely: v2 0.0182 (valid 0.0181), v1 0.0328 (0.0323),
SHRED without early stopping 0.0323 (0.0332), SenseiverSDN at 1000 / p5 0.0692 (0.0674), SDN 0.1028 (0.1013). Training
does not depend on `eval.split`, and the 1000 / p5 runs used exactly the same number of checks as that night's incumbents.

## Conclusion

On the test split, v2 trained on silent garbage beats SHRED trained on silent garbage when both train long enough:
0.0182 ± 0.0012 against 0.0323 ± 0.0010 (SHRED's best setting) at k = 1–4, lower on every seed and at every k
reported. Longer training helps v1 (−43 %), SenseiverSDN (−33 %), v2 (−25 %) and SDN (−23 %) a lot, but SHRED
only a little (−4 % with patience 25, −9 % without early stopping), so v1 now ties SHRED (0.0328 vs 0.0323 / 0.0339)
instead of losing to it. Under the common rule, attention over the probes helps in both pairs: v2 vs SHRED as above,
and SenseiverSDN 0.0461 vs SDN 0.0796 (per seed 0.0437 / 0.0425 / 0.0521 vs 0.0600 / 0.0988 / 0.0801). The clean error
falls too (v2 0.0116 vs SHRED 0.0167–0.0190). Limits: one flow, an interleaved split where each test window lies
1–2 snapshots from a training window (`docs/audit`), 3 seeds, and per-method hyperparameters that were never tuned.
