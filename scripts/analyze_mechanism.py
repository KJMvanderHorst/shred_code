"""experiments/mechanism 6a: inference on the garbage-trained SHRED, v1 and v2 of core_grid and core_grid_phase.

    uv run python scripts/analyze_mechanism.py            # 6a on SHRED, v1, v2
    uv run python scripts/analyze_mechanism.py variants   # follow-up: response curve of the trained variants
Per (experiment, seed, run): clean error and score (stored), the recomputed score (must match: bit-identical check),
the score under constant garbage, v2's score with equal attention weights, and the extreme-reading response curve.
Writes outputs/analysis/mechanism/<experiment>.json; prints one JSON line of checks per (experiment, seed, run).
"""
import json

import numpy as np

from get_shredded.analysis import (RESPONSE_AMPLITUDES, extreme_response, fault_errors,
                                   set_uniform_cross_attention)
from get_shredded.residual_flags import _load
from get_shredded.runner import PROJECT_ROOT, load_config, load_results, output_root, prepare_seed

RUNS = ("shred__garbage", "robust_shred_v1__garbage", "robust_shred_v2__garbage")
KS = (1, 2, 3, 4)


def main() -> None:
    for experiment in ("core_grid", "core_grid_phase"):
        cfg = load_config([f"+experiment={experiment}", "device=cpu"])
        stored = load_results(output_root(cfg))
        result = {"amplitudes": list(RESPONSE_AMPLITUDES), "ks": list(KS), "seeds": {}}
        for seed in cfg.eval.seeds:
            sd = prepare_seed(cfg, seed)
            # extreme-reading response: one z per seed, shared by every model and amplitude
            z = np.random.default_rng([seed, 11]).standard_normal(
                (len(sd.eval_idx), sd.num_sensors, sd.lags, sd.channels)).astype(np.float32)
            per_run = {}
            for run in RUNS:
                model, method = _load(cfg, sd, run, seed, "cpu")
                metrics = stored[(run, seed)]["metrics"]
                stored_k = {k: metrics[f"garbage_silent_k{k}"]["err"] for k in KS}
                normal = fault_errors(model, method, cfg, sd, ks=KS)
                entry = {
                    "clean": metrics["clean"]["err"],
                    "score": float(np.mean(list(stored_k.values()))),
                    "score_recomputed": float(np.mean(list(normal.values()))),
                    "score_constant": float(np.mean(list(fault_errors(model, method, cfg, sd, ks=KS, constant=True).values()))),
                    "response": extreme_response(model, method, sd, z),
                }
                if run.startswith("robust_shred_v2"):
                    set_uniform_cross_attention(model, True)
                    entry["score_uniform"] = float(np.mean(list(fault_errors(model, method, cfg, sd, ks=KS).values())))
                    set_uniform_cross_attention(model, False)
                per_run[run] = entry
                dev = max(abs(normal[k] - stored_k[k]) for k in KS)
                print(json.dumps({"experiment": experiment, "seed": seed, "run": run, "err_vs_stored_max": float(f"{dev:.2e}")}))
            result["seeds"][str(seed)] = per_run
        path = PROJECT_ROOT / "outputs" / "analysis" / "mechanism" / f"{experiment}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))


VARIANTS = ("robust_shred_v1_norm__garbage", "robust_shred_v2_nonorm__garbage")


def variants() -> None:
    """Follow-up: the 6a.1 response curve (same z, stream [seed, 11]) of v1_norm and v2_nonorm."""
    for experiment in ("mechanism", "mechanism_phase"):
        cfg = load_config([f"+experiment={experiment}", "device=cpu"])
        result = {"amplitudes": list(RESPONSE_AMPLITUDES), "seeds": {}}
        for seed in cfg.eval.seeds:
            sd = prepare_seed(cfg, seed)
            z = np.random.default_rng([seed, 11]).standard_normal(
                (len(sd.eval_idx), sd.num_sensors, sd.lags, sd.channels)).astype(np.float32)
            result["seeds"][str(seed)] = {run: {"response": extreme_response(*_load(cfg, sd, run, seed, "cpu"), sd, z)}
                                          for run in VARIANTS}
        path = PROJECT_ROOT / "outputs" / "analysis" / "mechanism" / f"{experiment}_variants.json"
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps({"experiment": experiment, "written": str(path.relative_to(PROJECT_ROOT))}))


if __name__ == "__main__":
    import sys
    variants() if sys.argv[1:] == ["variants"] else main()
