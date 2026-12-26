# mechanism

**Status:** tentative
**Code:** branch `exp/mechanism`, PR #26; follow-up `exp/mechanism-response`, PR #<n>

## Question

Why does v2 beat SHRED under silent garbage? Is it because each probe's influence is limited (LayerNorm on the probe
tokens), because of attention, or because the model averages out noise that changes at every lag?

Main hypothesis: the normalisation limits what one probe can contribute. Reason to doubt it: garbage is N(0.5, 0.5)
in scaled units, so most values are not extreme and the limit may rarely come into play.

## Decision rule (written before any result was looked at)

Score = mean error over k = 1–4 under silent garbage (`garbage_silent_k{1,2,3,4}` aggregate error, as in core_grid).
"A is better than B" = A lower on 5/5 seeds **and** the mean gap larger than the larger of the two seed stds
(population std). The interleaved split decides; the phase split is reported next to it.

- **Limited influence through normalisation: supported** if v2 is better than `v2_nonorm` AND `v1_norm` is better
  than v1. If only one holds: partial, and which one. Share of the lead it explains: (v2_nonorm − v2) / (SHRED − v2).
- **Attention not needed:** if v2 is not better than `v2_uniform` and their mean gap is under 25 % of the SHRED − v2
  gap. Five seeds cannot prove two models equal; this is worded as "no evidence that attention is needed".
- **Averaging of noise that changes per lag matters:** if the SHRED − v2 gap under constant garbage (6a.3) is less
  than half the gap under normal garbage.
- **Phase split:** does any variant do better than v2 there, and better than SHRED (same "better" rule)?
- **Failed training:** if `v2_nonorm` (or any variant) has a clean error far above its parent's, its comparison says
  nothing about robustness. This is judged on the training and clean errors before the fault scores are read.

SHRED, v1 and v2 are not retrained: they are the `*__garbage` runs of `core_grid` and `core_grid_phase`. The
comparison is valid only if `test_noise`, every `test_mask_*` and the probe locations are identical per seed
(checked from `seed_info.npz`).

## Variants (off by default; existing methods keep their fingerprints, weights and outputs)

| method config | change | everything else |
|---|---|---|
| `robust_shred_v2_nonorm` | `cross_norm_kv: false`: no LayerNorm on the key/value tokens in `encoder_cross_attention` (kept on the query and in the self-attention block) | as v2 |
| `robust_shred_v1_norm` | `embed_norm: true`: LayerNorm on `embedded`, before the key and value projections | as v1 |
| `robust_shred_v2_uniform` | `cross_attention: uniform`: equal weights over the unmasked tokens (null token included): `mha`'s value projection, mean, `mha`'s output projection; token LayerNorm kept | as v2 |

LayerNorm initialises without random numbers and the uniform path uses no new parameters, so each variant starts from
its parent's weights for a given seed (`tests/test_mechanism.py`). The uniform path equals softmax attention with the
query projection set to zero (exactly uniform weights), tested.

## 6a. Inference on existing checkpoints

`scripts/analyze_mechanism.py` → `outputs/analysis/mechanism/{core_grid,core_grid_phase}.json`. Models:
`shred__garbage`, `robust_shred_v1__garbage`, `robust_shred_v2__garbage`, seeds 0–4. The recomputed normal-garbage
score matches the stored one exactly (max deviation 0.0 over all 30 checkpoints).

1. **Response to an extreme reading.** Clean (noise-free) test windows; probe j set to 0.5 + a z at every lag and in
   both channels, z ~ N(0, 1) of shape (windows, probes, lags, channels) drawn once per seed from
   `default_rng([seed, 11])`, reused for every a and model. a ∈ {0, 0.25, 0.5, 1, 2, 4, 8, 16} (training: 0.5).
   Relative change of the final latent and per-window relative field error, averaged over probes and windows.
   Headline: response at a = 16 / response at a = 0.5 (latent change; field-error rise over clean).
2. **Equal attention weights** in v2's `encoder_cross_attention` (the code of `robust_shred_v2_uniform`), score with and
   without.
3. **Constant garbage:** each faulty probe and channel holds one N(0.5, 0.5) value per window over all lags, from
   `default_rng([seed, 10])`, with the usual test masks and noise.
4. **Fault-free share:** per seed, score − clean error.

## Protocol deviations

`train: {epochs: 3000, patience: 25}` (the Stage 1 rule, as core_grid). New RNG streams `[seed, 10]` (constant
garbage) and `[seed, 11]` (response z), analysis only (RNG row of `docs/protocol.md`).

## Run set

`configs/experiment/mechanism.yaml` (interleaved) and `mechanism_phase.yaml` (`split_mode: phase`, `period: 59`); they
differ from `core_grid` / `core_grid_phase` only in `name` and `runs`. Each: the three variants × `train: garbage` ×
seeds 0–4 × the `eval.conditions` of core_grid in the same order (silent garbage, silent stuck, silent missing, oracle
missing; k = 0–7). 15 trainings each, 30 in total.

```
uv run python scripts/run.py +experiment=mechanism
uv run python scripts/run.py +experiment=mechanism_phase
uv run python scripts/analyze_mechanism.py
```

Device: `cpu`, 6 workers.

## Results

From `outputs/mechanism*/nektar_uv/` (variants; `summary.json` lists nothing missing in either) and
`outputs/core_grid*/nektar_uv/` (SHRED, v1, v2, garbage-trained, not retrained). `test_noise`, every `test_mask_*`,
`test_idx`, `train_idx` and the probe locations are identical to the parent experiment for every seed on both splits.
Mean ± population std over seeds 0–4. Score = mean error at k = 1–4 under silent garbage. Notebook:
`notebooks/mechanism.ipynb`.

### Table

| model | interleaved clean | interleaved score | interleaved score − clean | phase clean | phase score | phase score − clean |
|---|---|---|---|---|---|---|
| SHRED | 0.0175 ± 0.0020 | 0.0334 ± 0.0018 | 0.0159 ± 0.0022 | 0.0596 ± 0.0095 | 0.0803 ± 0.0056 | 0.0207 ± 0.0060 |
| v1 | 0.0153 ± 0.0044 | 0.0327 ± 0.0063 | 0.0174 ± 0.0033 | 0.0843 ± 0.0157 | 0.1099 ± 0.0145 | 0.0256 ± 0.0080 |
| v2 | 0.0113 ± 0.0009 | 0.0187 ± 0.0016 | 0.0074 ± 0.0013 | 0.0719 ± 0.0210 | 0.0909 ± 0.0188 | 0.0189 ± 0.0027 |
| v2_nonorm | 0.0139 ± 0.0018 | 0.0264 ± 0.0007 | 0.0124 ± 0.0023 | 0.1448 ± 0.1140* | 0.1686 ± 0.1015* | 0.0238 ± 0.0147* |
| v1_norm | 0.0101 ± 0.0021 | 0.0186 ± 0.0010 | 0.0085 ± 0.0018 | 0.0840 ± 0.0181 | 0.1005 ± 0.0164 | 0.0165 ± 0.0065 |
| v2_uniform | 0.0232 ± 0.0021 | 0.0457 ± 0.0031 | 0.0224 ± 0.0016 | 0.1889 ± 0.1014* | 0.2104 ± 0.0968* | 0.0215 ± 0.0160* |

\* includes a failed training (phase seed 0, see below).

Per-seed scores, interleaved: SHRED 0.0317 / 0.0358 / 0.0341 / 0.0308 / 0.0346; v1 0.0279 / 0.0306 / 0.0399 /
0.0404 / 0.0250; v2 0.0175 / 0.0174 / 0.0199 / 0.0174 / 0.0213; v2_nonorm 0.0260 / 0.0254 / 0.0264 / 0.0275 / 0.0267;
v1_norm 0.0177 / 0.0190 / 0.0185 / 0.0203 / 0.0175; v2_uniform 0.0446 / 0.0496 / 0.0405 / 0.0478 / 0.0459.
Phase: SHRED 0.0758 / 0.0836 / 0.0747 / 0.0897 / 0.0779; v1 0.0947 / 0.1136 / 0.0963 / 0.1349 / 0.1101; v2 0.1007 /
0.1196 / 0.0656 / 0.0764 / 0.0921; v2_nonorm 0.3707 / 0.1008 / 0.1171 / 0.1224 / 0.1322; v1_norm 0.0992 / 0.1170 /
0.0923 / 0.1191 / 0.0748; v2_uniform 0.3711 / 0.2722 / 0.1575 / 0.1301 / 0.1209.

**Training check (before the fault scores).** No training error is stored; clean error is the check. Interleaved:
v2_nonorm clean 0.0139 vs v2 0.0113 (1.2×), trained normally; v1_norm 0.0101 vs v1 0.0153 (better); v2_uniform 0.0232
vs 0.0113 (2.1×): it trained, but clearly worse, so its comparison mixes accuracy and robustness. Phase, seed 0:
v2_nonorm and v2_uniform both stopped at the earliest checkpoint (`epochs_used` 29, against 57–122 for the other v2
runs) with clean error = fault score = 0.371, i.e. they never learned the field. Those two runs say nothing about
robustness; the phase means of these two variants include them (rule unchanged). Without seed 0 (descriptive only)
v2_nonorm scores 0.118 and v2_uniform 0.170 on phase, still worse than v2 (0.088 on the same seeds).

### 6a. Inference on the existing checkpoints

| | interleaved SHRED | interleaved v1 | interleaved v2 | phase SHRED | phase v1 | phase v2 |
|---|---|---|---|---|---|---|
| score (recomputed = stored, max dev 0.0) | 0.0334 ± 0.0018 | 0.0327 ± 0.0063 | 0.0187 ± 0.0016 | 0.0803 ± 0.0056 | 0.1099 ± 0.0145 | 0.0909 ± 0.0188 |
| 6a.2 equal attention weights | | | 0.2342 ± 0.0417 | | | 0.2523 ± 0.0644 |
| 6a.3 constant garbage | 0.0845 ± 0.0059 | 0.1198 ± 0.0281 | 0.0379 ± 0.0047 | 0.1255 ± 0.0040 | 0.1564 ± 0.0377 | 0.1125 ± 0.0172 |
| 6a.1 latent change, a = 16 / a = 0.5 | 10.94 ± 1.01 | 15.71 ± 4.13 | 0.83 ± 0.04 | 8.88 ± 0.88 | 14.53 ± 5.58 | 0.87 ± 0.08 |

**6a.1 response to one extreme probe** (mean over seeds of the latent change ‖z_a − z_0‖ / ‖z_0‖; a = 0, 0.25, 0.5,
1, 2, 4, 8, 16):

| | interleaved | phase |
|---|---|---|
| SHRED | 0.089, 0.094, 0.109, 0.156, 0.280, 0.549, 0.907, 1.186 | 0.118, 0.122, 0.136, 0.183, 0.310, 0.564, 0.905, 1.198 |
| v1 | 0.102, 0.106, 0.133, 0.266, 0.640, 1.252, 1.764, 2.057 | 0.111, 0.117, 0.137, 0.223, 0.481, 0.956, 1.453, 1.837 |
| v2 | 0.096, 0.081, 0.072, 0.065, 0.061, 0.060, 0.060, 0.060 | 0.156, 0.140, 0.130, 0.120, 0.115, 0.112, 0.111, 0.111 |

Field error rise over clean, interleaved, a = 0 / 0.25 / 0.5 / 16: SHRED −0.0011 / −0.0004 / 0.0019 / 0.3071; v1
0.0022 / 0.0022 / 0.0036 / 0.3314; v2 0.0046 / 0.0018 / 0.0013 / 0.0027. The error-rise ratio a = 16 / a = 0.5
(SHRED 77 ± 160, v1 103 ± 41, v2 2.1 ± 0.6) is unstable because SHRED's rise at a = 0.5 is near zero; the latent ratio
is the headline. **In the range that matters (a ≤ 0.5) the three models respond alike:** at a = 0.5 v2's latent moves
34 % less than SHRED's (the Stage 3 finding), at a = 0 v2's moves more, and v2's field error rises more than SHRED's
at a ≤ 0.25. The bound separates the models only for values far outside the training garbage.

**6a.4 fault-free share** (score − clean, per seed). Interleaved: SHRED 0.0168 / 0.0197 / 0.0150 / 0.0137 / 0.0140;
v1 0.0167 / 0.0124 / 0.0199 / 0.0220 / 0.0161; v2 0.0059 / 0.0068 / 0.0072 / 0.0071 / 0.0099. Of the 0.0147 lead of
v2 over SHRED, 0.0062 (42 %) is clean error and 0.0085 the fault-induced part. Phase: SHRED 0.0171 / 0.0294 / 0.0231 /
0.0116 / 0.0222; v1 0.0159 / 0.0236 / 0.0256 / 0.0228 / 0.0401; v2 0.0172 / 0.0174 / 0.0229 / 0.0214 / 0.0159.

### Verdicts

- **Limited influence through normalisation — supported on the interleaved split.** v2 is better than v2_nonorm (5/5,
  gap 0.0077 > 0.0016) and v1_norm is better than v1 (5/5, gap 0.0141 > 0.0063). Share of the lead explained:
  (v2_nonorm − v2) / (SHRED − v2) = 0.52. Part of it is clean accuracy: v2_nonorm's clean error is also higher, and
  on the fault-induced part alone (score − clean) the norm accounts for 0.0050 of the 0.0085 gap. v1_norm is better
  than SHRED (5/5) and ties v2 (0.0186 vs 0.0187, 2/5). Phase split: neither holds (v2 vs v2_nonorm 4/5 with the
  failed seed inflating the std; v1_norm vs v1 3/5).
- **Attention is not needed — fails.** v2 is better than v2_uniform (5/5, gap 0.0270 > 0.0031; the gap is 1.8× the
  SHRED − v2 gap, far above the 25 % limit). v2_uniform is worse than SHRED, and worse on the fault-induced part too
  (0.0224 vs 0.0159). Caveat: with equal weights all 8 latent queries get the same context vector, so this removes
  the distinct read-outs per latent as well as any selection of probes; together with Stage 3 (attention does not
  single out faulty probes, AUROC ≈ 0.51) this says v2 needs its attention, not that it uses it to ignore faults.
  Switching it off in the trained v2 (6a.2) gives 0.234, expected for an untrained change.
- **Averaging of noise that changes per lag matters — not supported.** SHRED − v2 gap under constant garbage
  0.0466 ± 0.0094 vs 0.0147 ± 0.0019 under normal garbage (3.2×, the rule needs < 0.5×). v2's lead grows when the
  garbage is held over the lags. Phase: gap −0.0106 (normal) vs 0.0130 (constant).
- **Phase split.** No variant is better than v2 (v1_norm 3/5 lower but gap 0.0096 < 0.0188; v2_nonorm and v2_uniform
  1/5 and 0/5) and none is better than SHRED (v1_norm 1/5, the others 0/5). v2 itself is not better than SHRED there
  (2/5), as in core_grid.
- **Failed training.** None on the interleaved split (v2_uniform trained but at twice v2's clean error, see above).
  Phase seed 0: v2_nonorm and v2_uniform failed (clean 0.371, stopped at the first checkpoints).

## Conclusion

Tentative, five seeds, one flow. The explanation that survives is the LayerNorm on the probe tokens: removing it from
v2 costs about half of v2's lead over SHRED, and adding it to v1 brings v1 level with v2, on the interleaved split.
Averaging out lag-to-lag noise is ruled out (the lead triples under constant garbage). Attention cannot be replaced by
equal weights, but that ablation also removes the per-latent read-outs, so it does not show that attention picks out
faulty probes, and Stage 3 says it does not. Still open: (1) how the norm helps. The response curves show its bound
engages only far outside the training garbage (a ≫ 0.5); at a ≤ 0.5 v2 responds like SHRED. The norm improves clean
error too (v1_norm 0.0101 vs v1 0.0153), so it may work through training and conditioning rather than by capping
extreme probes. (2) None of this carries over to the phase split, where no model beats SHRED and two variant
trainings failed.

Not run (would need authorisation): the response curve and constant-garbage test for the three trained variants (the
direct test of whether v1_norm and v2_nonorm differ in bound or in training); an equal-weight variant that keeps
distinct latent queries; a rerun of the two failed phase trainings.

## Follow-up (2026-12-26): response curve of the trained variants

Asked by the user after the stage: does the norm limit a probe's pull at the garbage the models actually see, or does
it mainly make training work better? The 6a.1 test, with the same z (stream `[seed, 11]`), on `v1_norm` and
`v2_nonorm` of both experiments (`scripts/analyze_mechanism.py variants` →
`outputs/analysis/mechanism/{mechanism,mechanism_phase}_variants.json`). Inference only; no new trainings.

| | a = 16 / a = 0.5 | latent change at a = 0.5 | field-error rise at a = 0.5 |
|---|---|---|---|
| interleaved v1 | 15.71 ± 4.13 | 0.133 ± 0.009 | 0.0036 ± 0.0013 |
| interleaved v1_norm | 1.01 ± 0.10 | 0.085 ± 0.006 | 0.0015 ± 0.0006 |
| interleaved v2_nonorm | 9.29 ± 0.88 | 0.110 ± 0.012 | 0.0019 ± 0.0003 |
| interleaved v2 | 0.83 ± 0.04 | 0.072 ± 0.004 | 0.0013 ± 0.0002 |
| phase v1 | 14.53 ± 5.58 | 0.137 ± 0.029 | 0.0050 ± 0.0028 |
| phase v1_norm | 1.49 ± 0.44 | 0.119 ± 0.027 | 0.0033 ± 0.0021 |
| phase v2_nonorm | 11.93 ± 11.72* | 0.113 ± 0.064* | 0.0043 ± 0.0023* |
| phase v2 | 0.87 ± 0.08 | 0.130 ± 0.038 | 0.0025 ± 0.0015 |

\* includes the failed seed 0.

- **The plateau comes from the norm, in both directions.** Adding it flattens v1's curve (15.7 → 1.0); removing it
  makes v2's grow like SHRED's (0.83 → 9.3).
- **The norm also limits the pull at the training amplitude.** a = 0.5 with z ~ N(0, 1) is exactly the training
  garbage. There the norm reduces the latent change by about a third in both pairs, on 5/5 seeds on the interleaved
  split (v1 → v1_norm −0.040 to −0.059; v2_nonorm → v2 −0.022 to −0.056), and the field-error rise drops too
  (0.0036 → 0.0015; 0.0019 → 0.0013). Phase: v1_norm lower on 5/5 seeds but by less; v2 vs v2_nonorm mixed (3/5,
  seed 0 failed).
- **Correction to the stage conclusion.** "The bound engages only far outside the training garbage" came from
  comparing v2 with SHRED, two different architectures. Within matched pairs the norm already acts at a = 0.5. The
  limiting explanation therefore holds at realistic garbage too; better clean accuracy (v1_norm 0.0101 vs v1 0.0153)
  comes on top of it. This test cannot say how much of the score gap each part explains.
- Normalised models move slightly more at a = 0, a reading stuck at exactly 0.5 (v1_norm 0.111 vs v1 0.102, v2 0.096
  vs v2_nonorm 0.079).
