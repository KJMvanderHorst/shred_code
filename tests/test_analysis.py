"""Checkpoint analysis: errors match the stored run, attention rows sum to 1, hooks leave outputs unchanged."""
from pathlib import Path

import numpy as np

from get_shredded.analysis import analyze_run
from get_shredded.runner import load_arrays, load_config, output_root, prepare_seed, run_all
from get_shredded.wave_data import WaveGeneratorConfig, generate_wave_dataset


def test_analyze_run_matches_stored_errors(tmp_path: Path) -> None:
    wave = tmp_path / "wave.npz"
    generate_wave_dataset(WaveGeneratorConfig(num_trajectories=1, nx=32, nt=60, num_modes=4), output_path=wave)
    cfg = load_config([
        "data=wave", f"data.file={wave}", f"outputs_root={tmp_path / 'out'}", "data.lags=3", "train.epochs=2",
        "sensors.num=3", "sensors.rank=6", "eval.seeds=[0]", "eval.draws=2", "eval.panel_windows=2", "verbose=true",
        "jobs=1", "device=cpu",
        "eval.conditions=[{corruption:clean,flags:oracle,ps:[0.0]},{corruption:garbage,flags:silent,ks:all}]",
        "runs=[{method:shred,train:garbage},{method:robust_shred_v1,train:garbage},{method:robust_shred_v2,train:garbage}]",
    ])
    run_all(cfg)
    sd = prepare_seed(cfg, 0)
    for run in ("shred__garbage", "robust_shred_v1__garbage", "robust_shred_v2__garbage"):
        out, checks = analyze_run(cfg, sd, run, 0, ks=range(3))
        stored = load_arrays(output_root(cfg), run, 0)
        for k in range(3):
            np.testing.assert_allclose(out[f"k{k}_err"], stored[f"garbage_silent_k{k}_err"], atol=1e-5)
        np.testing.assert_allclose(out["latent_clean"], stored["latent_clean"], atol=1e-5)
        assert checks["hooks_vs_plain_max"] < 1e-5
        if run != "shred__garbage":
            assert out["k1_attention"].shape == (out["k1_err"].shape[0], 3, 4)  # rows, lags, probes + null
            assert checks["attention_sum_dev_max"] < 1e-5
        assert out["influence"].shape == (len(sd.eval_idx), 3)
