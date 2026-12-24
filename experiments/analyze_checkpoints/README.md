# analyze_checkpoints

**Status:** tentative
**Code:** branch `exp/fair-training` (Stages 2–5 on one branch at the user's request), PR #<n>

## Question

Why does v2 work under silent garbage? Does it ignore a faulty probe (attention), does one faulty probe move it less
(influence), and does its latent stay on the clean shedding loop? Inference only, no training.

## Protocol deviations

None. New: `src/get_shredded/analysis.py`, `scripts/analyze_checkpoints.py` ("Checkpoint analysis" row of
`docs/protocol.md`).

## Run set

Checkpoints of `fair_training_p25` (Stage 1): `shred__garbage`, `robust_shred_v1__garbage`,
`robust_shred_v2__garbage`, seeds 0–2, loaded with the fingerprint check of `residual_flags._load`. Condition: silent
garbage, k = 0–7, draws exactly as `_evaluate` (test noise and masks from `prepare_seed`, garbage from a fresh
`default_rng([seed, 3])` per k). One pass per batch: latent, then decoder. Attention comes from hooks on
`nn.MultiheadAttention` (pre-hook sets `need_weights=True, average_attn_weights=False`; v2: only
`encoder_cross_attention.mha`; v1: one call per lag), removed afterwards.

```
uv run python scripts/analyze_checkpoints.py experiment=fair_training_p25
```

Writes `outputs/analysis/fair_training_p25/seed<s>/<run>.npz`: per k the row errors (`err`, `err_u`, `err_v`), fault
mask, target snapshot and draw index, final latents, probe attention (rows, lags, 9 = 8 probes + null; mean over heads,
and for v2 over the 8 latent queries), the nearest clean training latent and the error after decoding it; clean test
and training latents; single-probe influence (clean test windows, one probe replaced by garbage).

**Checks (all pass):** recomputed `err` equals `garbage_silent_k*_err` in the stored `arrays.npz` (max deviation
2.8e-7); attention rows sum to 1 (1.8e-7); outputs with and without hooks agree (8.3e-7).

## Results

`notebooks/analyze_checkpoints.ipynb` (figures there). Means over 3 seeds; rows within a seed are not independent.

**1. Attention.** AUROC of low attention against the fault mask (0.5 = chance), pooled over lags:

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| v1 | 0.552 | 0.561 | 0.558 | 0.552 | 0.545 | 0.537 | 0.522 |
| v2 | 0.505 | 0.508 | 0.533 | 0.547 | 0.559 | 0.573 | 0.582 |

Per seed at k = 1: v1 0.499 / 0.602 / 0.555, v2 0.531 / 0.507 / 0.478. v1, per lag at k = 2: AUROC rises from 0.484
(oldest lag) to 0.607 (last lag); mean attention on faulty probes falls from 0.122 to 0.098 while healthy probes rise
from 0.111 to 0.116. So v1's prediction holds in direction (it learns over the window to look away from a bad probe),
but the effect is small. v2 is flat over the lags (0.496–0.523). Null-token attention: v1 0.114 clean, 0.099 at k = 7;
v2 0.046 → 0.041; neither model shifts weight to the null token under faults.

**2. Influence** (relative latent change when one probe of a clean test window becomes garbage):

| | SHRED | v1 | v2 |
|---|---|---|---|
| median per seed | 0.098 / 0.110 / 0.105 | 0.127 / 0.111 / 0.110 | **0.067 / 0.066 / 0.069** |
| worst probe (mean over windows) per seed | 0.121 / 0.132 / 0.125 | 0.207 / 0.184 / 0.150 | 0.080 / 0.075 / 0.083 |

v2's latent moves about 35 % less than SHRED's on every seed, and its worst probe less than SHRED's typical probe.
Within v2, the clean attention a probe gets and its influence do not agree (Spearman over the 8 probes per seed −0.57 /
0.36 / −0.05); in v1 they agree weakly (0.24 / 0.57 / 0.69).

**3. Phase** (ridge from clean training latents to (cos φ, sin φ), φ = 2π t / 59; median absolute phase error in
degrees):

| | clean | k = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|---|
| SHRED | 0.08 | 0.15 | 2.14 | 3.94 | 5.45 | 7.53 | 13.0 | 20.4 | 43.5 |
| v1 | 0.09 | 0.22 | 2.03 | 3.21 | 4.25 | 6.13 | 10.6 | 16.5 | 40.6 |
| v2 | 0.10 | 0.16 | **0.91** | **1.41** | **2.19** | **3.24** | 4.55 | 8.50 | 20.7 |

**4. Loop** (median distance to the nearest clean training latent ÷ RMS radius of the clean loop):

| | clean | k = 0 | 1 | 2 | 3 | 4 | 7 |
|---|---|---|---|---|---|---|---|
| SHRED | 0.002 | 0.006 | 0.105 | 0.182 | 0.276 | 0.386 | 0.796 |
| v1 | 0.002 | 0.012 | 0.132 | 0.213 | 0.303 | 0.389 | 0.768 |
| v2 | 0.003 | 0.007 | 0.073 | 0.113 | 0.152 | 0.196 | 0.638 |

**5. Decoder readout** (mean row error decoding the faulty latent → decoding its nearest clean training latent):
replacing the latent never lowers the error, for any model or k (v2 k = 2: 0.0134 → 0.0147; SHRED k = 2: 0.0234 →
0.0279; k = 7: v2 0.158 → 0.180). The nearest training latent sits on the loop but at the wrong phase.

## Conclusion

The three explanations, against the evidence:

- **Down-weighting faulty probes (attention): not supported for v2.** Its attention barely separates faulty from
  healthy probes (AUROC ≤ 0.58), and not at all at k = 1–2 where its advantage is already large. v1 does down-weight
  faulty probes slightly at later lags, but v1 is the weakest of the three on influence.
- **Bounded influence: supported.** One garbage probe moves v2's latent about 35 % less than SHRED's, on all 3 seeds,
  and v2's attention does not predict which probe matters, so the robustness sits in the value path (the Senseiver
  latent block and the GRU over 8 latents), not in the attention weights.
- **Staying on the loop: partly.** v2's faulty latents stay closer to the clean loop (0.11 vs 0.18 of the radius at
  k = 2) and keep a phase error half of SHRED's. But the readout shows that the remaining error is a phase error, not a
  departure from the loop: snapping to the loop does not help any model.

Taken together: v2 is better because a faulty probe shifts its phase estimate less, not because it identifies and
ignores the faulty probe. The evidence is mixed on how: influence is a clean-window, one-probe measure and n = 3 seeds.
