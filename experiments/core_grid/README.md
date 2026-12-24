# core_grid

**Status:** tentative
**Code:** branch `exp/fair-training` (Stages 2–5 on one branch at the user's request), PR #<n>

## Question

Under silent faults, does v2 beat SHRED trained on the same faults, and does either beat a lookup, on each split
(interleaved, block, phase)?

## Decisions before this stage

The user was away; the defaults of `shred-next-steps-prompts.md` were taken: (1) v2's latent block kept as it is
(shared LayerNorm, no MLP), (2) full-field output for every model, (3) all three splits run.

## Decision rule (written before any result was looked at)

- **Primary score per fault:** mean error over k = 1–4 (`<fault>_silent_k{1,2,3,4}_err`), each model trained on that
  same fault (garbage → `*__garbage`, stuck → `*__stuck`, missing → `*__missing`).
- v2 was chosen over v1 on the validation split on 12 December; v1 is reported as a contrast only.
- **"v2 beats X"** = v2 lower on 5/5 seeds **and** the mean gap larger than the larger of the two seed stds (population
  std). X = SHRED trained on the same fault; and, separately, the best of `nn_plain`, `nn_capped` and `nn_best1` (the
  one with the lowest mean score on that fault and split).
- On `block` the seeds share one split, so their spread leaves out data variation; this is said next to every block
  number.
- **Clean cost:** v2 (each training fault) against SHRED trained on noise, clean error.
- `missing` with oracle flags is recorded and reported, but is not part of a verdict.

## Protocol deviations

`train: {epochs: 3000, patience: 25}` for every trained run (the Stage 1 rule, see `docs/protocol.md`, Early
stopping row). Splits: `core_grid_block` uses `split_mode: block`, `split: [70, 15, 15]`; `core_grid_phase` uses
`split_mode: phase`, `period: 59` (rows "Split mode", "Stuck").

## Run set

Three configs that differ only in `name` and `data`: `core_grid` (interleaved), `core_grid_block`, `core_grid_phase`.
Each: SHRED trained on noise, missing, garbage, stuck; v1 and v2 trained on missing, garbage, stuck; gappy POD,
`nn_plain`, `nn_capped`, `nn_best1` (untrained) × seeds 0–4 × conditions silent garbage, silent stuck, silent missing,
oracle missing, each with exactly k = 0–7 faulty probes; clean error always recorded. 10 trained runs × 5 seeds = 50
trainings per split, 150 in total, plus 20 untrained runs per split.

```
uv run python scripts/run.py +experiment=core_grid
uv run python scripts/run.py +experiment=core_grid_block
uv run python scripts/run.py +experiment=core_grid_phase
```

Device: `cpu`, 6 workers. Run one after the other, each launched once.

## Results

From `outputs/core_grid*/nektar_uv/` (per-seed `result.json`; `summary.json` lists nothing missing in all three).
Mean ± population std over seeds 0–4. Score = mean error over k = 1–4 under the named silent fault (last column: missing
with oracle flags). Notebook with the error-against-k figure: `notebooks/core_grid.ipynb`. 210 runs, all completed.

**Caveat found after the runs (not fixed, the protocol is unchanged):** the `missing` training corruption uses
*oracle* flags (`configs/corruption/missing.yaml`), while `garbage` and `stuck` are silent. So v1 and v2 trained on
`missing` learned to read flags and are scored here without them: the silent-missing column measures a flag mismatch
for the masked models, not robustness to an undetected missing probe. SHRED takes no flags, so its silent and oracle
columns are identical. The last column (oracle flags) is the condition v1/v2-missing were trained for.

### Interleaved (`core_grid`)

| model | train | clean | garbage | stuck | missing (silent) | missing (oracle) |
|---|---|---|---|---|---|---|
| SHRED | noise | 0.0033 ± 0.0006 | 0.1094 ± 0.0058 | 0.0768 ± 0.0013 | 0.1407 ± 0.0081 | 0.1407 ± 0.0081 |
| SHRED | garbage | 0.0175 ± 0.0020 | 0.0334 ± 0.0018 | 0.0560 ± 0.0025 | 0.0794 ± 0.0121 | 0.0794 ± 0.0121 |
| SHRED | stuck | 0.0055 ± 0.0014 | 0.1049 ± 0.0046 | **0.0065 ± 0.0008** | 0.1167 ± 0.0185 | 0.1167 ± 0.0185 |
| SHRED | missing | 0.0061 ± 0.0016 | 0.1187 ± 0.0065 | 0.0616 ± 0.0037 | **0.0074 ± 0.0013** | 0.0074 ± 0.0013 |
| v1 | garbage | 0.0153 ± 0.0044 | 0.0327 ± 0.0063 | 0.0542 ± 0.0088 | 0.0773 ± 0.0347 | 0.0579 ± 0.0188 |
| v1 | stuck | 0.0052 ± 0.0007 | 0.1708 ± 0.0281 | 0.0080 ± 0.0010 | 0.1795 ± 0.0724 | 0.0875 ± 0.0048 |
| v1 | missing | 0.0045 ± 0.0009 | 0.1563 ± 0.0249 | 0.0747 ± 0.0038 | 0.1715 ± 0.0527 | 0.0066 ± 0.0011 |
| v2 | garbage | 0.0113 ± 0.0009 | **0.0187 ± 0.0016** | 0.0511 ± 0.0042 | 0.0327 ± 0.0032 | 0.0240 ± 0.0031 |
| v2 | stuck | 0.0055 ± 0.0009 | 0.1199 ± 0.0144 | 0.0068 ± 0.0007 | 0.1482 ± 0.0408 | 0.0571 ± 0.0053 |
| v2 | missing | 0.0053 ± 0.0005 | 0.0801 ± 0.0293 | 0.0595 ± 0.0053 | 0.1036 ± 0.0628 | 0.0068 ± 0.0008 |
| gappy POD | — | 0.0008 ± 0.0001 | 0.2351 ± 0.0057 | 0.1566 ± 0.0039 | 0.2496 ± 0.0159 | 0.0899 ± 0.0158 |
| nn_plain | — | 0.0053 ± 0.0056 | 0.0328 ± 0.0015 | 0.0516 ± 0.0007 | 0.0984 ± 0.0322 | 0.0984 ± 0.0322 |
| nn_capped | — | 0.0053 ± 0.0056 | 0.0054 ± 0.0057 | 0.0061 ± 0.0065 | 0.0054 ± 0.0057 | 0.0054 ± 0.0057 |
| nn_best1 | — | 0.0053 ± 0.0057 | 0.0054 ± 0.0056 | 0.0071 ± 0.0077 | 0.0054 ± 0.0056 | 0.0054 ± 0.0056 |

### Block (`core_grid_block`; the seeds share one split, so every spread here leaves out data variation)

| model | train | clean | garbage | stuck | missing (silent) | missing (oracle) |
|---|---|---|---|---|---|---|
| SHRED | noise | 0.0028 ± 0.0004 | 0.1190 ± 0.0062 | 0.0802 ± 0.0015 | 0.1067 ± 0.0038 | 0.1067 ± 0.0038 |
| SHRED | garbage | 0.0205 ± 0.0033 | 0.0350 ± 0.0030 | 0.0549 ± 0.0068 | 0.0596 ± 0.0059 | 0.0596 ± 0.0059 |
| SHRED | stuck | 0.0048 ± 0.0008 | 0.1169 ± 0.0048 | **0.0064 ± 0.0008** | 0.0909 ± 0.0033 | 0.0909 ± 0.0033 |
| SHRED | missing | 0.0082 ± 0.0020 | 0.1574 ± 0.0082 | 0.0722 ± 0.0025 | **0.0092 ± 0.0015** | 0.0092 ± 0.0015 |
| v1 | garbage | 0.0174 ± 0.0067 | 0.0387 ± 0.0145 | 0.0568 ± 0.0071 | 0.0823 ± 0.0184 | 0.0467 ± 0.0152 |
| v1 | stuck | 0.0064 ± 0.0015 | 0.1803 ± 0.0800 | 0.0080 ± 0.0013 | 0.0968 ± 0.0128 | 0.0677 ± 0.0217 |
| v1 | missing | 0.0075 ± 0.0026 | 0.1936 ± 0.0631 | 0.0579 ± 0.0078 | 0.1076 ± 0.0096 | 0.0093 ± 0.0023 |
| v2 | garbage | 0.0110 ± 0.0054 | **0.0178 ± 0.0043** | 0.0520 ± 0.0042 | 0.0370 ± 0.0054 | 0.0236 ± 0.0034 |
| v2 | stuck | 0.0068 ± 0.0021 | 0.1089 ± 0.0132 | 0.0075 ± 0.0016 | 0.0932 ± 0.0101 | 0.0719 ± 0.0099 |
| v2 | missing | 0.0060 ± 0.0014 | 0.0776 ± 0.0176 | 0.0546 ± 0.0037 | 0.0708 ± 0.0159 | 0.0080 ± 0.0011 |
| gappy POD | — | 0.0007 ± 0.0000 | 0.2335 ± 0.0039 | 0.1615 ± 0.0020 | 0.2114 ± 0.0026 | 0.1005 ± 0.0035 |
| nn_plain | — | 0.0009 ± 0.0000 | 0.0313 ± 0.0010 | 0.0514 ± 0.0010 | 0.0601 ± 0.0019 | 0.0601 ± 0.0019 |
| nn_capped | — | 0.0009 ± 0.0000 | 0.0011 ± 0.0000 | 0.0010 ± 0.0000 | 0.0011 ± 0.0000 | 0.0011 ± 0.0000 |
| nn_best1 | — | 0.0009 ± 0.0000 | 0.0012 ± 0.0000 | 0.0012 ± 0.0000 | 0.0012 ± 0.0000 | 0.0012 ± 0.0000 |

### Phase (`core_grid_phase`)

| model | train | clean | garbage | stuck | missing (silent) | missing (oracle) |
|---|---|---|---|---|---|---|
| SHRED | noise | 0.0266 ± 0.0039 | 0.1183 ± 0.0044 | 0.0897 ± 0.0085 | 0.1232 ± 0.0319 | 0.1232 ± 0.0319 |
| SHRED | garbage | 0.0596 ± 0.0095 | **0.0803 ± 0.0056** | 0.0938 ± 0.0199 | 0.1019 ± 0.0133 | 0.1019 ± 0.0133 |
| SHRED | stuck | 0.0486 ± 0.0193 | 0.1266 ± 0.0084 | **0.0402 ± 0.0127** | 0.1206 ± 0.0284 | 0.1206 ± 0.0284 |
| SHRED | missing | 0.0370 ± 0.0077 | 0.1523 ± 0.0416 | 0.0808 ± 0.0169 | **0.0428 ± 0.0053** | 0.0428 ± 0.0053 |
| v1 | garbage | 0.0843 ± 0.0157 | 0.1099 ± 0.0145 | 0.1232 ± 0.0325 | 0.1522 ± 0.0761 | 0.1042 ± 0.0175 |
| v1 | stuck | 0.0763 ± 0.0190 | 0.2540 ± 0.0962 | 0.0802 ± 0.0222 | 0.1906 ± 0.0742 | 0.1317 ± 0.0274 |
| v1 | missing | 0.0436 ± 0.0097 | 0.2152 ± 0.0500 | 0.1260 ± 0.0186 | 0.1376 ± 0.0163 | 0.0488 ± 0.0093 |
| v2 | garbage | 0.0719 ± 0.0210 | 0.0909 ± 0.0188 | 0.1026 ± 0.0256 | 0.1170 ± 0.0251 | 0.0862 ± 0.0200 |
| v2 | stuck | 0.0926 ± 0.0163 | 0.2031 ± 0.0577 | 0.0886 ± 0.0212 | 0.1919 ± 0.0802 | 0.1316 ± 0.0158 |
| v2 | missing | 0.0957 ± 0.0418 | 0.1510 ± 0.0368 | 0.1529 ± 0.0343 | 0.1592 ± 0.0510 | 0.1015 ± 0.0376 |
| gappy POD | — | **0.0160 ± 0.0004** | 0.2324 ± 0.0060 | 0.1553 ± 0.0057 | 0.2385 ± 0.0891 | 0.1299 ± 0.0149 |
| nn_plain | — | 0.1170 ± 0.0030 | 0.1225 ± 0.0027 | 0.1301 ± 0.0015 | 0.1406 ± 0.0115 | 0.1406 ± 0.0115 |
| nn_capped | — | 0.2643 ± 0.0683 | 0.2784 ± 0.0708 | 0.2423 ± 0.0463 | 0.2784 ± 0.0708 | 0.2784 ± 0.0708 |
| nn_best1 | — | 0.1169 ± 0.0026 | 0.1182 ± 0.0020 | 0.1593 ± 0.0026 | 0.1360 ± 0.0015 | 0.1360 ± 0.0015 |

### Verdicts (v2 trained on the fault vs X; wins out of 5, gap = X − v2, larger seed std)

| split | fault | v2 vs SHRED (same fault) | v2 vs best lookup |
|---|---|---|---|
| interleaved | garbage | **beats**: 5/5, gap +0.0147, std 0.0018 | no: 0/5 vs nn_capped, gap −0.0133 |
| interleaved | stuck | no: 1/5, gap −0.0003, std 0.0008 (tie) | no: 2/5 vs nn_capped, gap −0.0007, std 0.0065 |
| interleaved | missing (silent)* | no: 0/5, gap −0.0962 | no: 0/5 vs nn_capped |
| block† | garbage | **beats**: 5/5, gap +0.0171, std 0.0043 | no: 0/5 vs nn_capped, gap −0.0168 |
| block† | stuck | no: 1/5, gap −0.0011, std 0.0016 | no: 0/5 vs nn_capped, gap −0.0065 |
| block† | missing (silent)* | no: 0/5, gap −0.0616 | no: 0/5 vs nn_capped |
| phase | garbage | no: 2/5, gap −0.0106, std 0.0188 | no: 4/5 vs nn_best1, gap +0.0273, std 0.0188 |
| phase | stuck | no: 0/5, gap −0.0484, std 0.0212 (SHRED lower on 5/5) | **beats**: 5/5 vs nn_plain, gap +0.0415, std 0.0212 |
| phase | missing (silent)* | no: 0/5, gap −0.1163 | no: 2/5 vs nn_best1 |

\* flag mismatch for v2 (trained with oracle flags, see the caveat). † block seeds share one split.

Per-seed values, garbage (the headline): interleaved v2 0.0175 / 0.0174 / 0.0199 / 0.0174 / 0.0213, SHRED 0.0317 /
0.0358 / 0.0341 / 0.0308 / 0.0346 (seeds 0–2 identical to Stage 1, as they should be); block v2 0.0262 / 0.0149 / 0.0176
/ 0.0156 / 0.0147, SHRED 0.0330 / 0.0327 / 0.0408 / 0.0344 / 0.0338; phase v2 0.1007 / 0.1196 / 0.0656 / 0.0764 /
0.0921, SHRED 0.0758 / 0.0836 / 0.0747 / 0.0897 / 0.0779.

**Contrast, missing with oracle flags (not a verdict):** v2-missing vs SHRED-missing interleaved 0.0068 vs 0.0074
(3/5, gap 0.0005 < std 0.0013), block 0.0080 vs 0.0092 (4/5, gap 0.0012 < 0.0015), phase 0.1015 vs 0.0428 (0/5).

**Clean cost** (clean error, v2 per training fault against SHRED trained on noise): interleaved SHRED 0.0033, v2
0.0113 (garbage) / 0.0055 (stuck) / 0.0053 (missing); block 0.0028 vs 0.0110 / 0.0068 / 0.0060; phase 0.0266 vs
0.0719 / 0.0926 / 0.0957.

Validation checks used (mean): interleaved SHRED-garbage 59, v1-garbage 98, v2-garbage 80, v2-stuck 97; block 79 /
108 / 111 / 101; phase 58 / 83 / 74 / 72. No run hit the 3000-epoch limit (150 checks) on average.

## Conclusion

- **Garbage, interleaved and block:** v2 beats SHRED trained on garbage by the rule on both (0.0187 vs 0.0334; block
  0.0178 vs 0.0350), but loses to the capped lookup on both by a wide margin (0.0054 interleaved, 0.0011 block). This
  is Stage 1's result again, now on 5 seeds and on a block split that does not stop memorisation.
- **Stuck:** no advantage for v2 on any split. Training on stuck makes every model nearly immune on interleaved and
  block (SHRED 0.0065, v2 0.0068, both near their clean error); on phase SHRED is better on 5/5 seeds (0.040 vs 0.089).
- **Missing (silent):** not a fair test for the masked models here, because their `missing` training used oracle
  flags. With the flags they were trained for, v2 and SHRED tie on interleaved and block (within one std).
- **Phase split (the generalisation test):** v2 beats SHRED on no fault. v2's clean error is 0.072–0.096, against
  0.027 for SHRED trained on noise and 0.037–0.060 for SHRED trained on a fault. Every trained model is worse than on
  the interleaved split (2.4× for SHRED-garbage under garbage, up to 17× for v2-stuck on clean input), and gappy POD has
  the best clean error (0.016). v2 beats a lookup only under stuck faults (0.089 vs 0.130), and under garbage on 4/5
  seeds (0.091 vs 0.118, gap within the std).

On this data, "v2 is best under silent faults" holds only for garbage faults, only against SHRED, and only on splits
where a lookup of the training set does far better than either. When phases are held out, v2's advantage disappears and
it generalises worse than SHRED.
