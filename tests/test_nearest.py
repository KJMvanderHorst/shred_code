"""Nearest-neighbour baseline (kind nearest) and the wake symmetry check."""
from pathlib import Path

import numpy as np
import pytest

from get_shredded.data import mirror_symmetry_errors, nearest_window
from get_shredded.runner import (
    _stable_config_fingerprint, _train_and_evaluate, load_config, prepare_seed, run_config,
)
from get_shredded.wave_data import WaveGeneratorConfig, generate_wave_dataset


def _windows(rng, m=30, lags=4, channels=2, n=8):
    return rng.random((m, lags, channels * n)).astype(np.float32)


@pytest.mark.parametrize("rule,cap", [("plain", None), ("capped", 0.1), ("best1", None)])
def test_clean_training_window_returns_itself(rule, cap) -> None:
    w = _windows(np.random.default_rng(0))
    assert np.array_equal(nearest_window(w, w, 2, rule, cap), np.arange(len(w)))


def test_best1_ignores_seven_garbage_probes() -> None:
    rng = np.random.default_rng(1)
    w = _windows(rng)
    x = w.copy().reshape(len(w), 4, 2, 8)
    x[..., 1:] = rng.random(x[..., 1:].shape)  # probes 1-7 garbage in both channels, probe 0 intact
    assert np.array_equal(nearest_window(x.reshape(w.shape), w, 2, "best1"), np.arange(len(w)))


def test_capped_needs_cap_and_exclude_works() -> None:
    w = _windows(np.random.default_rng(2))
    with pytest.raises(ValueError):
        nearest_window(w, w, 2, "capped")
    exclude = np.eye(len(w), dtype=bool)
    assert not np.any(nearest_window(w, w, 2, "plain", exclude=exclude) == np.arange(len(w)))


def test_lookup_returns_training_windows_only(tmp_path: Path) -> None:
    wave = tmp_path / "wave.npz"
    generate_wave_dataset(WaveGeneratorConfig(num_trajectories=1, nx=32, nt=60, num_modes=4), output_path=wave)
    cfg = load_config(["data=wave", f"data.file={wave}", "data.lags=3", "sensors.num=3", "sensors.rank=6",
                       "eval.draws=2", "eval.panel_windows=2",
                       "eval.conditions=[{corruption:clean,flags:oracle,ps:[0.0]},{corruption:garbage,flags:silent,ks:all}]",
                       "runs=[{method:nn_capped,train:clean}]"])
    sd = prepare_seed(cfg, 0)
    metrics, arrays, model = _train_and_evaluate(cfg, sd, cfg.runs[0], "cpu")
    assert model is None and "train" not in run_config(cfg, cfg.runs[0], 0)
    picked = np.concatenate([v for k, v in arrays.items() if k.endswith("_nn_idx")])
    assert picked.size and np.isin(picked, sd.train_idx).all()
    assert not np.isin(picked, np.concatenate([sd.valid_idx, sd.test_idx])).any()


def test_existing_fingerprints_unchanged() -> None:
    # Recorded on main (d44a5f9) before kind nearest existed.
    cfg = load_config(["+experiment=random_readings"])
    got = {f"{r.method}__{r.train}": _stable_config_fingerprint(run_config(cfg, r, 0)) for r in cfg.runs}
    assert got["gappy_pod__clean"] == "d5589907e22781a5"
    assert got["robust_shred_v2__garbage"] == "7a3484e2dcd70768"
    assert got["robust_shred_v2__missing"] == "ad30cf4fc0037e53"


def _wake(t, x, y, period=20.0, symmetric=True):
    T, X, Y = np.meshgrid(t, x, y, indexing="ij")
    phase = 2 * np.pi * T / period - X
    g = np.exp(-Y**2)
    # fundamental: odd in y for u, even for v (flips over half a period); 2nd harmonic: the opposite parity (does not)
    u = 1 + 0.3 * Y * g * np.cos(phase) + 0.1 * g * np.cos(2 * phase)
    v = 0.3 * g * np.cos(phase) + 0.1 * Y * g * np.cos(2 * phase)
    if not symmetric:
        u = u + 0.2 * Y  # not invariant under y -> -y
    return u, v


def test_mirror_symmetry_on_synthetic_wakes() -> None:
    t, x, y = np.arange(80.0), np.linspace(0, 3, 7), np.linspace(-1, 1, 9)
    u, v = _wake(t, x, y)
    errs = mirror_symmetry_errors(u, v, 10)
    assert errs["u"] < 1e-12 and errs["v"] < 1e-12
    assert mirror_symmetry_errors(u, v, 10.5)["v"] > 1e-3  # interpolated half-step off the symmetry
    assert max(mirror_symmetry_errors(u, v, 20, mirror=False).values()) < 1e-12  # periodicity
    u2, v2 = _wake(t, x, y, symmetric=False)
    assert mirror_symmetry_errors(u2, v2, 10)["u"] > 0.05
