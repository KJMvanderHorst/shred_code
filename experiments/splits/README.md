# splits (stuck faults and harder splits, code only)

**Status:** tentative
**Code:** branch `exp/fair-training` (Stages 2–5 on one branch at the user's request), PR #<n>

## Question

Code for Stage 5: a `stuck` fault, and two harder splits (`data.split_mode: block | phase`). Does the phase split do
its job, i.e. stop a lookup of the training set from solving the task? Smoke runs and untrained baselines only.

## Protocol deviations

New rows in `docs/protocol.md`: "Stuck" (moved from Planned to Corruption), "Split mode", RNG stream 9, and the
"Scaler and POD fit" row now reads `fit_idx`. Defaults unchanged: without `split_mode` the split, fits and every
fingerprint are as before (tests: interleaved split hashes for seeds 0–4, garbage and missing augmenter hashes for a
fixed torch seed, the `_template` and `random_readings` fingerprints; all 33 `random_readings` runs still report
`skipped`).

## Run set

Smoke runs (20 epochs, seed 0, wave and Nektar): `stuck_smoke` (SHRED, v2 and SDN trained on stuck, gappy POD;
SDN fails with the intended "needs windowed input" error), `nn_block_smoke`, `nn_phase_smoke`.

Check without training: `configs/experiment/nearest_neighbour_block.yaml` and `nearest_neighbour_phase.yaml`:
`nn_plain`, `nn_capped`, `nn_best1`, `gappy_pod` × seeds 0–4 × (clean; silent garbage k = 0–7). 40 runs, seconds.

```
uv run python scripts/run.py +experiment=nearest_neighbour_block
uv run python scripts/run.py +experiment=nearest_neighbour_phase
```

## Results

Split sizes (train / valid / test windows): interleaved 152 / 19 / 19 for every seed; block 120 / 26 / 26 for every
seed (the same windows); phase seed 0 129 / 27 / 34, seed 1 130 / 27 / 33, seeds 2–4 136 / 27 / 27.

Mean ± population std over seeds (interleaved: Stage 2, seeds 0–2; block and phase: seeds 0–4). Block seeds share one
split, so their spread leaves out data variation.

| split | run | clean | k = 0 | k = 1 | k = 2 | k = 4 | k = 7 | mean k = 1–4 |
|---|---|---|---|---|---|---|---|---|
| interleaved | nn_plain | 0.0044 ± 0.0053 | 0.0044 | 0.0174 | 0.0263 | 0.0492 | 0.3359 | 0.0323 ± 0.0012 |
| interleaved | nn_capped | 0.0044 ± 0.0053 | 0.0044 | 0.0044 | 0.0044 | 0.0045 | 0.0327 | 0.0045 ± 0.0053 |
| interleaved | nn_best1 | 0.0044 ± 0.0053 | 0.0045 | 0.0046 | 0.0046 | 0.0046 | 0.0045 | 0.0046 ± 0.0053 |
| interleaved | gappy POD | 0.0007 ± 0.0000 | 0.0139 | 0.1532 | 0.2155 | 0.3031 | 0.4027 | 0.2348 ± 0.0025 |
| block | nn_plain | 0.0009 ± 0.0000 | 0.0010 | 0.0159 | 0.0256 | 0.0486 | 0.2842 | 0.0313 ± 0.0010 |
| block | nn_capped | 0.0009 ± 0.0000 | 0.0010 | 0.0010 | 0.0010 | 0.0011 | 0.0012 | 0.0011 ± 0.0000 |
| block | nn_best1 | 0.0009 ± 0.0000 | 0.0012 | 0.0012 | 0.0012 | 0.0012 | 0.0012 | 0.0012 ± 0.0000 |
| block | gappy POD | 0.0007 ± 0.0000 | 0.0145 | 0.1539 | 0.2141 | 0.3034 | 0.4044 | 0.2335 ± 0.0039 |
| phase | nn_plain | 0.1170 ± 0.0030 | 0.1170 | 0.1174 | 0.1197 | 0.1293 | 0.3227 | 0.1225 ± 0.0027 |
| phase | nn_capped | 0.2643 ± 0.0683 | 0.2667 | 0.2717 | 0.2744 | 0.2864 | 0.3143 | 0.2784 ± 0.0708 |
| phase | nn_best1 | 0.1169 ± 0.0026 | 0.1171 | 0.1174 | 0.1178 | 0.1194 | 0.1350 | 0.1182 ± 0.0020 |
| phase | gappy POD | 0.0160 ± 0.0004 | 0.0209 | 0.1539 | 0.2120 | 0.3032 | 0.4012 | 0.2324 ± 0.0060 |

## Conclusion

As expected: on `block` the lookup stays as accurate as on the interleaved split (clean 0.0009; interleaved 0.0006 on
seeds 0 and 1, the 0.0044 mean comes from seed 2's outlier, see `experiments/nearest_neighbour`; the block training
set holds 2.2 shedding periods), so a block split alone does not test generalisation on this
periodic flow. On `phase` every lookup fails even on clean input (0.117, a 130× rise over block), because no training
target has the test phase; the split does its job. Gappy POD barely notices the split (0.0160 clean, from a basis fitted
on the training targets only) and is unchanged under faults. The capped lookup is worse than the plain one on `phase`
(0.26 vs 0.12): with no close match, capping hides how far off the healthy probes are. The cap was not retuned.
