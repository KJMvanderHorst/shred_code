"""Save per-row errors, latents, probe attention and single-probe influence of trained checkpoints (inference only).

    uv run python scripts/analyze_checkpoints.py [experiment=fair_training_p25]
Writes outputs/analysis/<experiment>/seed<s>/<run>.npz and prints one JSON line of checks per (seed, run).
"""
import json
import sys

import numpy as np

from get_shredded.analysis import analyze_run
from get_shredded.runner import PROJECT_ROOT, load_arrays, load_config, output_root, prepare_seed

RUNS = ("shred__garbage", "robust_shred_v1__garbage", "robust_shred_v2__garbage")


def main(experiment: str) -> None:
    cfg = load_config([f"+experiment={experiment}", "device=cpu"])
    root = output_root(cfg)
    for seed in (0, 1, 2):
        sd = prepare_seed(cfg, seed)
        for run in RUNS:
            out, checks = analyze_run(cfg, sd, run, seed)
            stored = load_arrays(root, run, seed)
            checks["err_vs_stored_max"] = max(float(np.abs(out[f"k{k}_err"] - stored[f"garbage_silent_k{k}_err"]).max())
                                              for k in range(8))
            path = PROJECT_ROOT / "outputs" / "analysis" / experiment / f"seed{seed}" / f"{run}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **out)
            print(json.dumps({"seed": seed, "run": run, **{k: float(f"{v:.2e}") for k, v in checks.items()}}))


if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    main(args.get("experiment", "fair_training_p25"))
