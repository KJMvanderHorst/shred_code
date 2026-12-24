"""Stuck faults and the block / phase splits (data.split_mode)."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from get_shredded.corruption import CorruptionSpec, apply_fault, make_augmenter
from get_shredded.data import block_split_indices, phase_split_indices, split_window_indices
from get_shredded.runner import _stable_config_fingerprint, load_config, prepare_seed, run_config
from get_shredded.wave_data import WaveGeneratorConfig, generate_wave_dataset

STUCK = CorruptionSpec(fault="stuck", flags="silent", p=0.3)


def _h(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def test_stuck_holds_noisy_first_reading() -> None:
    rng = np.random.default_rng(0)
    x = rng.random((6, 10, 16)).astype(np.float32)  # already noisy: the fault holds the noisy first reading
    mask = np.zeros((6, 8), dtype=bool)
    mask[:, [1, 5]] = True
    out = apply_fault(x, mask, 2, STUCK)
    for col in (1, 5, 9, 13):  # probes 1 and 5, both channels
        assert np.array_equal(out[:, :, col], np.repeat(x[:, :1, col], 10, axis=1))
    healthy = [c for c in range(16) if c not in (1, 5, 9, 13)]
    assert np.array_equal(out[:, :, healthy], x[:, :, healthy])


def test_stuck_numpy_and_torch_agree() -> None:
    torch.manual_seed(0)
    x = torch.rand(32, 10, 16)
    out = make_augmenter(CorruptionSpec(noise=False, fault="stuck", p=0.3), np.zeros(16, np.float32), 8,
                         channels=2)(x)
    changed = (out != x).any(dim=1)[:, :8].numpy()  # random inputs: a stuck probe differs at some lag
    assert changed.any() and not changed.all()
    assert np.array_equal(apply_fault(x.numpy(), changed, 2, STUCK), out.numpy())


def test_stuck_needs_windows() -> None:
    with pytest.raises(ValueError):
        apply_fault(np.zeros((4, 16), np.float32), np.ones((4, 8), bool), 2, STUCK)
    with pytest.raises(ValueError):
        make_augmenter(STUCK, np.zeros(16, np.float32), 8, channels=2)(torch.zeros(4, 16))


@pytest.mark.parametrize("fault,mask_input,expected", [
    ("garbage", False, "7eba1ffe6bf6c9e9"), ("garbage", True, "532fdb3f130b6cde"),
    ("missing", False, "3fc3ec4e6d914533"), ("missing", True, "844f56b606bac5d3"),
])
def test_garbage_and_missing_augmenters_unchanged(fault, mask_input, expected) -> None:
    # Hashes recorded with the code before `stuck` existed (d44a5f9 + Stages 1-3), fixed torch seed.
    torch.manual_seed(0)
    x = torch.rand(16, 10, 16)
    aug = make_augmenter(CorruptionSpec(fault=fault, p=0.3), np.full(16, 0.01, np.float32), 8, channels=2,
                         mask_input=mask_input)
    torch.manual_seed(1)
    assert _h(aug(x).numpy()) == expected


def test_interleaved_split_unchanged() -> None:
    expected = ["5cf55118ba415cbe", "1370f11cc41d8f1a", "6ff4a399f23a4474", "b0dfc3d575950b64", "48089acb08095d6b"]
    for seed, h in enumerate(expected):
        parts = split_window_indices(190, train_percentage=80, val_percentage=10, test_percentage=10, seed=seed)
        assert _h(np.concatenate(parts)) == h


def test_block_split() -> None:
    train, valid, test = block_split_indices(190, [70, 15, 15], gap=9)
    assert (len(train), len(valid), len(test)) == (120, 26, 26)
    assert train.max() < valid.min() and valid.max() < test.min()
    frames = [set((idx[:, None] + np.arange(10)).ravel()) for idx in (train, valid, test)]
    assert not (frames[0] & frames[1]) and not (frames[1] & frames[2]) and not (frames[0] & frames[2])


def test_phase_split() -> None:
    for seed in range(5):
        train, valid, test = phase_split_indices(190, 10, 59, seed)
        assert min(len(train), len(valid), len(test)) > 0
        phase = lambda idx: set(((idx + 9) % 59).tolist())  # noqa: E731
        assert not (phase(train) & phase(test)) and not (phase(train) & phase(valid))
        assert len(phase(test)) == 9 and len(phase(valid)) == 9
        assert set(np.concatenate([train, valid, test]).tolist()) == set(range(190))


def test_phase_mode_fits_on_training_targets(tmp_path: Path) -> None:
    wave = tmp_path / "wave.npz"
    generate_wave_dataset(WaveGeneratorConfig(num_trajectories=1, nx=32, nt=80, num_modes=4), output_path=wave)
    base = ["data=wave", f"data.file={wave}", "data.lags=3", "sensors.num=3", "sensors.rank=6", "eval.draws=2",
            "eval.conditions=[{corruption:clean,flags:oracle,ps:[0.0]}]", "runs=[{method:shred,train:clean}]"]
    for seed in range(5):
        sd = prepare_seed(load_config([*base, "+data.split_mode=phase", "+data.period=20"]), seed)
        held = set((((np.concatenate([sd.valid_idx, sd.test_idx])) + 2) % 20).tolist())
        assert not held & set((sd.fit_idx % 20).tolist())
        assert not held & set(((sd.train_idx + 2) % 20).tolist())
    sd = prepare_seed(load_config(base), 0)
    assert np.array_equal(sd.fit_idx, sd.train_idx)
    with pytest.raises(ValueError):
        prepare_seed(load_config([*base, "+data.split_mode=phase"]), 0)  # needs data.period


def test_fingerprint_unchanged_without_split_mode() -> None:
    cfg = load_config(["+experiment=_template", "data=wave"])
    assert _stable_config_fingerprint(run_config(cfg, cfg.runs[0], 0)) == "e595afba7e399321"
