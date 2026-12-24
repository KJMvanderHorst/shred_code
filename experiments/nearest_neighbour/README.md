# nearest_neighbour

**Status:** tentative
**Code:** branch `exp/fair-training` (Stages 2–5 run on one branch at the user's request), PR #<n>

## Question

Does the wake have the mirror symmetry the theory assumes? How much of the task can be solved by looking up the most
similar clean training window, with no training at all?

## Protocol deviations

None. New: method kind `nearest` (`nn_plain`, `nn_capped`, `nn_best1`, `nn_capped_003`, `nn_capped_03`) and
`scripts/data_checks.py`; see the "Nearest neighbour" and "Symmetry check" rows of `docs/protocol.md`.

## Method

For each corrupted test window the input is exactly what a network without a mask input receives (`_format_inputs`,
scaled, shape (B, lags, C·N)). It is compared only with the clean training windows `windows[train_idx]`. Per training
window and probe j, d_j = sum over lags and channels of the squared difference; the probes combine by `rule`:
`plain` = Σ d_j, `capped` = Σ min(d_j, cap), `best1` = min_j d_j. The output is the unscaled target
`load_X[train_idx + lags − 1]` of the best training window. No flags. The cap (0.1) was picked once by hand, not tuned;
0.03 and 0.3 are a sensitivity check.

## Run set

`configs/experiment/nearest_neighbour.yaml`: `nn_plain`, `nn_capped`, `nn_best1`, `nn_capped_003`, `nn_capped_03`,
`gappy_pod`, all `train: clean` (ignored: untrained) × seeds 0, 1, 2 × the Stage 1 conditions (clean; silent garbage,
exactly k = 0–7 faulty probes). 18 runs, a few seconds each.

```
uv run python scripts/run.py +experiment=nearest_neighbour
uv run python scripts/data_checks.py
```

## Results

### Symmetry

`scripts/data_checks.py`: y grid symmetric. Relative error of u(x, y, t) against u(x, −y, t + s) and of v against
−v(x, −y, t + s):

| shift s (snapshots) | 0 | 28 | 29 | **29.5** | 30 | 31 | 59 |
|---|---|---|---|---|---|---|---|
| u | 0.322 | 0.0300 | 0.0102 | **0.0016** | 0.0101 | 0.0299 | 0.322 |
| v | 1.921 | 0.175 | 0.0593 | **0.0094** | 0.0588 | 0.175 | 1.921 |

Plain periodicity, u(t) against u(t + 59) without reflection: u 0.0017, v 0.0100.

**Verdict:** the wake has the shift-reflect symmetry to 0.16 % (u) and 0.9 % (v) at half the shedding period
(29.5 snapshots), as close as it repeats itself after one full period. Reproduces the preliminary numbers.

### Lookup under silent garbage

Mean ± population std over 3 seeds (`outputs/nearest_neighbour/nektar_uv/`), CPU irrelevant (no training).

| run | clean | k = 0 | k = 1 | k = 2 | k = 4 | k = 7 | **mean k = 1–4** |
|---|---|---|---|---|---|---|---|
| nn_plain | 0.0044 ± 0.0053 | 0.0044 | 0.0174 | 0.0263 | 0.0492 | 0.3359 | 0.0323 ± 0.0012 |
| nn_capped (cap 0.1) | 0.0044 ± 0.0053 | 0.0044 | 0.0044 | 0.0044 | 0.0045 | 0.0327 | **0.0045 ± 0.0053** |
| nn_capped_003 (cap 0.03) | 0.0046 ± 0.0056 | 0.0045 | 0.0193 | 0.0234 | 0.0376 | 0.0544 | 0.0283 ± 0.0389 |
| nn_capped_03 (cap 0.3) | 0.0044 ± 0.0053 | 0.0044 | 0.0045 | 0.0044 | 0.0045 | 0.0045 | 0.0045 ± 0.0053 |
| nn_best1 | 0.0044 ± 0.0053 | 0.0045 | 0.0046 | 0.0046 | 0.0046 | 0.0045 | 0.0046 ± 0.0053 |
| gappy POD | 0.0007 ± 0.0000 | 0.0139 | 0.1532 | 0.2155 | 0.3031 | 0.4027 | 0.2348 ± 0.0025 |
| *Stage 1:* v2, garbage, 3000 / p25 | 0.0116 ± 0.0009 | — | 0.0132 | 0.0148 | 0.0255 | 0.1992 | 0.0182 ± 0.0012 |
| *Stage 1:* SHRED, garbage, 1000, no stop | 0.0190 ± 0.0036 | — | 0.0216 | 0.0262 | 0.0475 | 0.2750 | 0.0323 ± 0.0010 |

The large std of the lookups comes from one seed: clean error per seed 0.0006 / 0.0006 / 0.0118. In seed 2, test
windows 100 and 159 (one period apart) both get training window 40, one snapshot off their phase (error 0.036 each),
apparently because their exact phase partner is not a training window in that split.

**Reproduction.** With this experiment's own draws the numbers differ from the preliminary table in the third decimal
at most (largest: nn_plain k = 7 0.3359 vs 0.3393). The cause is the draws: masks are drawn in condition order, and
`random_readings` drew its `ps` masks first. Run on `random_readings`' stored test noise and masks (garbage from
`[seed, 3]`, as in `_evaluate`), the lookup reproduces the preliminary table to all 4 decimals (nn_plain 0.0044 /
0.0177 / 0.0269 / 0.0487 / 0.3393 / 0.0322; nn_capped … 0.0300 / 0.0045; nn_best1 0.0046 throughout).

The cap sensitivity: 0.1 and 0.3 give the same result up to k = 4; 0.3 also holds at k = 7. 0.03 is too tight: from k = 1 on it is worse, mostly on one seed (std 0.039); the cause was not examined.

### Audit

**Does the lookup use anything a trained network does not get?** No. Both see the clean training windows and their
targets, scaled by the same scaler fitted on the training split. The lookup sees less: no validation windows (the
networks use them for early stopping), no flags, and no corrupted training examples. Its only "knowledge" is the
training set itself.

**Frame overlap and time gap** between each test window and its selected training window, over all seeds, the clean
condition and k = 0, 1, 2, 4, 7:

| rule | shares no frame | shares 9 of 10 | median target gap | gap ≤ 2 | from another cycle (gap ≥ 29.5) |
|---|---|---|---|---|---|
| nn_plain | 91.4 % | 5.2 % | 59 | 6.5 % | 89.6 % |
| nn_capped | 100 % | 0 % | 59 | 0 % | 100 % |
| nn_best1 | 100 % | 0 % | 59 | 0 % | 100 % |

The lookup does not exploit neighbouring windows: it finds the same phase one or more shedding periods earlier or later
(typical gap exactly 59 snapshots). nn_plain matches a neighbour only when garbage makes every phase-matched window
look far.

**Rerun with every frame-sharing training window excluded** (|i − j| < 10): every number is unchanged to within
0.0002 (nn_plain mean k = 1–4 0.0323 → 0.0323, nn_capped 0.0045 → 0.0045, nn_best1 0.0046 → 0.0046; clean
0.0044 → 0.0044). The result holds through other cycles alone.

## Conclusion

The wake is shift-reflect symmetric and periodic to within 1 % over the 200 snapshots (3.4 periods), so every test
window's phase occurs in another cycle of the training set. A lookup that tolerates a few bad probes (`capped` with
cap 0.1 or 0.3, or `best1`) then solves the task almost exactly: 0.0045 at k = 1–4 and 0.0044 on clean input, four
times better than the best trained model (v2, 0.0182 under silent garbage, 0.0116 clean). It is not leakage: it uses
only training windows, never a neighbouring frame, and does not change when frame-sharing windows are removed.

For the claim "v2 is best under silent faults": on this split, v2 is the best *trained* model (Stage 1), but it is not
the best method. A robust nearest-neighbour lookup beats it by 4× at k = 1–4 and stays flat up to k = 7, where v2 is at
0.20. Even the plain lookup (no robustness at all) equals SHRED-garbage (0.0323 vs 0.0323). With an interleaved split
on a periodic flow the task is phase recognition plus memory, and the claim can only be made about generalisation
on a split that holds phases out (Stage 4, `split_mode: phase`).
