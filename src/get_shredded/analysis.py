"""Inference-only analysis of trained checkpoints: per-row errors, latents, probe attention, single-probe influence.

Used by scripts/analyze_checkpoints.py; notebooks read the saved .npz files only. Draws are exactly those of
``_evaluate``: test noise and masks from ``prepare_seed``, garbage from a fresh ``default_rng([seed, 3])`` per
condition, applied to all (draws x test windows) rows at once.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import torch

from .corruption import CorruptionSpec
from .model import SHRED
from .residual_flags import _load
from .runner import _aggregate_rel_error, _format_inputs, _per_snapshot_rel_error, corruption_spec

ATTENTION_KINDS = ("robust_v1", "robust_v2")


def attention_module(model: torch.nn.Module, kind: str) -> torch.nn.MultiheadAttention:
    """The probe cross-attention: v1's per-lag attention; v2's encoder cross-attention (not the self-attention)."""
    inner = model.model
    return inner.attention if kind == "robust_v1" else inner.encoder.encoder_cross_attention.mha


@contextmanager
def capture_attention(module: torch.nn.MultiheadAttention):
    """Collect per-head attention weights of every call of ``module`` without editing the model code."""
    store: list[torch.Tensor] = []

    def pre(mod, args, kwargs):
        kwargs["need_weights"], kwargs["average_attn_weights"] = True, False
        return args, kwargs

    def post(mod, args, kwargs, out):
        store.append(out[1].detach())

    handles = [module.register_forward_pre_hook(pre, with_kwargs=True),
               module.register_forward_hook(post, with_kwargs=True)]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def stack_attention(store: list[torch.Tensor], kind: str, batch: int, lags: int) -> np.ndarray:
    """(batch, lags, keys) probe attention, averaged over heads (and v2's latent queries)."""
    if kind == "robust_v1":  # one call per lag: (B, heads, 1, keys)
        return torch.stack([w.mean(dim=(1, 2)) for w in store], dim=1).cpu().numpy()
    (w,) = store  # one call over all (B * lags) snapshots: (B * lags, heads, latents, keys)
    return w.mean(dim=(1, 2)).reshape(batch, lags, -1).cpu().numpy()


def decode(model: torch.nn.Module, latent: torch.Tensor) -> torch.Tensor:
    if isinstance(model, SHRED):
        out = torch.relu(model.dropout(model.linear1(latent)))
        return model.linear3(torch.relu(model.dropout(model.linear2(out))))
    return model.model.decoder(latent)


def one_pass(model, kind: str, x: np.ndarray, device: str, batch: int = 512):
    """Latent, scaled output and (v1/v2) attention in one pass: latent, then decoder."""
    lat, out, att = [], [], []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch):
            xb = torch.tensor(x[start:start + batch], device=device)
            if kind in ATTENTION_KINDS:
                with capture_attention(attention_module(model, kind)) as store:
                    z = model.latent(xb)
                att.append(stack_attention(store, kind, xb.shape[0], xb.shape[1]))
            else:
                z = model.latent(xb)
            lat.append(z.cpu().numpy())
            out.append(decode(model, z).cpu().numpy())
    return np.concatenate(lat), np.concatenate(out), (np.concatenate(att) if att else None)


def plain_forward(model, x: np.ndarray, device: str, batch: int = 512) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([model(torch.tensor(x[s:s + batch], device=device)).cpu().numpy()
                               for s in range(0, x.shape[0], batch)])


def analyze_run(cfg, sd, run_name: str, seed: int, device: str = "cpu", ks=range(8)) -> tuple[dict, dict]:
    """Arrays to save for one checkpoint, and the checks (max deviations)."""
    model, method = _load(cfg, sd, run_name, seed, device)
    kind = str(method.kind)
    lags, n, D, T = sd.lags, sd.num_sensors, sd.test_noise.shape[0], len(sd.eval_idx)
    m_block = sd.n_points
    test_windows = np.tile(sd.windows[sd.eval_idx], (D, 1, 1))
    noise = sd.test_noise.reshape(D * T, *sd.test_noise.shape[2:])
    truth = np.tile(sd.truth, (D, 1))
    spec = corruption_spec(cfg, "garbage", flags="silent")
    clean_spec = CorruptionSpec(noise=False)
    out: dict[str, np.ndarray] = {
        "target_index": np.tile(sd.eval_idx + lags - 1, D), "draw_index": np.repeat(np.arange(D), T),
        "test_target_index": sd.eval_idx + lags - 1, "train_target_index": sd.train_idx + lags - 1,
    }
    checks = {"hooks_vs_plain_max": 0.0, "attention_sum_dev_max": 0.0}

    def run_pass(x):
        z, y, a = one_pass(model, kind, x, device)
        checks["hooks_vs_plain_max"] = max(checks["hooks_vs_plain_max"],
                                           float(np.abs(y - plain_forward(model, x, device)).max()))
        if a is not None:
            checks["attention_sum_dev_max"] = max(checks["attention_sum_dev_max"], float(np.abs(a.sum(-1) - 1).max()))
        return z, sd.scaler.inverse_transform(y), a

    train_x = _format_inputs(sd, sd.windows[sd.train_idx], None, None, clean_spec, method)
    z_train, _, _ = run_pass(train_x)
    out["latent_train"] = z_train
    z_clean, _, a_clean = run_pass(_format_inputs(sd, sd.windows[sd.eval_idx], None, None, clean_spec, method))
    out["latent_clean"] = z_clean
    if a_clean is not None:
        out["attention_clean"] = a_clean.astype(np.float32)
    z_train_t = torch.tensor(z_train, device=device)
    for k in ks:
        mask = sd.test_mask[f"k{k}"].reshape(D * T, n)
        x = _format_inputs(sd, test_windows, noise, mask, spec, method, np.random.default_rng([seed, 3]))
        z, recon, a = run_pass(x)
        out[f"k{k}_err"] = _per_snapshot_rel_error(recon, truth)
        out[f"k{k}_err_u"] = _per_snapshot_rel_error(recon[:, :m_block], truth[:, :m_block])
        out[f"k{k}_err_v"] = _per_snapshot_rel_error(recon[:, m_block:], truth[:, m_block:])
        out[f"k{k}_mask"] = mask.astype(bool)
        out[f"k{k}_latent"] = z
        if a is not None:
            out[f"k{k}_attention"] = a.astype(np.float32)
        # decoder readout: decode the nearest clean training latent instead of the faulty one
        nearest = torch.cdist(torch.tensor(z, device=device), z_train_t).argmin(dim=1)
        with torch.no_grad():
            y_near = sd.scaler.inverse_transform(decode(model, z_train_t[nearest]).cpu().numpy())
        out[f"k{k}_nearest_train"] = nearest.cpu().numpy()
        out[f"k{k}_err_nearest_latent"] = _per_snapshot_rel_error(y_near, truth)
    # influence: one probe of each clean test window replaced by garbage; relative latent change per probe
    clean_x = sd.windows[sd.eval_idx]
    influence = np.empty((T, n), dtype=np.float32)
    for j in range(n):
        mask = np.zeros((T, n), dtype=bool)
        mask[:, j] = True
        x = _format_inputs(sd, clean_x, None, mask, spec, method, np.random.default_rng([seed, 3]))
        z, _, _ = run_pass(x)
        influence[:, j] = np.linalg.norm(z - z_clean, axis=1) / np.linalg.norm(z_clean, axis=1)
    out["influence"] = influence
    return out, checks


# ---------------------------------------------------------------- experiments/mechanism (6a)
RESPONSE_AMPLITUDES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def latent_and_recon(model, x: np.ndarray, sd, device: str, batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Final latent and unscaled reconstruction, no hooks (works with v2's uniform cross-attention)."""
    lat, out = [], []
    with torch.no_grad():
        for s in range(0, x.shape[0], batch):
            z = model.latent(torch.tensor(x[s:s + batch], device=device))
            lat.append(z.cpu().numpy())
            out.append(decode(model, z).cpu().numpy())
    return np.concatenate(lat), sd.scaler.inverse_transform(np.concatenate(out))


def set_uniform_cross_attention(model, on: bool) -> None:
    """v2 only: switch encoder_cross_attention to equal weights (the code of robust_shred_v2_uniform)."""
    model.model.encoder.encoder_cross_attention.uniform = on


def garbage_inputs(cfg, sd, method, k: int, constant: bool = False) -> np.ndarray:
    """Test inputs with exactly k silent garbage probes, with exactly ``_evaluate``'s test noise and masks.

    constant=False: the runner's garbage (fresh ``default_rng([seed, 3])``, a new value at every lag).
    constant=True: each faulty probe and channel holds one N(garbage_mean, garbage_std) value over all lags, from a
    fresh ``default_rng([seed, 10])``, one value per (row, column) drawn for all rows at once.
    """
    D, T, n, C = sd.test_noise.shape[0], len(sd.eval_idx), sd.num_sensors, sd.channels
    windows = np.tile(sd.windows[sd.eval_idx], (D, 1, 1))
    noise = sd.test_noise.reshape(D * T, *sd.test_noise.shape[2:])
    spec = corruption_spec(cfg, "garbage", flags="silent")
    mask = sd.test_mask[f"k{k}"].reshape(D * T, n)
    if not constant:
        return _format_inputs(sd, windows, noise, mask, spec, method, np.random.default_rng([sd.seed, 3]))
    x = _format_inputs(sd, windows, noise, mask, replace(spec, fault="none", p=0.0), method)
    held = spec.garbage_mean + spec.garbage_std * np.random.default_rng([sd.seed, 10]).standard_normal((D * T, C * n))
    full = np.tile(mask, (1, C))[:, None, :]
    x[:, :, :C * n] = np.where(full, held[:, None, :].astype(np.float32), x[:, :, :C * n])
    return x


def fault_errors(model, method, cfg, sd, device: str = "cpu", ks=(1, 2, 3, 4), constant: bool = False) -> dict[int, float]:
    """Aggregate error per k (the runner's metric) under silent garbage; see ``garbage_inputs``."""
    truth = np.tile(sd.truth, (sd.test_noise.shape[0], 1))
    return {k: float(_aggregate_rel_error(latent_and_recon(model, garbage_inputs(cfg, sd, method, k, constant), sd,
                                                           device)[1], truth)) for k in ks}


def extreme_response(model, method, sd, z: np.ndarray, device: str = "cpu", amplitudes=RESPONSE_AMPLITUDES) -> dict:
    """One probe j of each clean (noise-free) test window set to 0.5 + a z at every lag and in every channel.

    z: (T, N, lags, C) standard normal, drawn once per seed and shared by every model and a.
    Returns per a the relative latent change ||z_a - z_0|| / ||z_0|| and the per-window relative field error,
    each averaged over probes and windows, plus the clean field error.
    """
    T, n, C, lags = len(sd.eval_idx), sd.num_sensors, sd.channels, sd.lags
    x0 = _format_inputs(sd, sd.windows[sd.eval_idx], None, None, CorruptionSpec(noise=False), method)
    lat0, rec0 = latent_and_recon(model, x0, sd, device)
    out = {"clean_err": float(_per_snapshot_rel_error(rec0, sd.truth).mean()), "latent_change": [], "err": []}
    xs = np.repeat(x0[:, None], n, axis=1)  # (T, N, lags, cols): copy j has probe j replaced
    for a in amplitudes:
        x = xs.copy()
        for j in range(n):
            x[:, j][:, :, [c * n + j for c in range(C)]] = 0.5 + a * z[:, j]
        lat, rec = latent_and_recon(model, x.reshape(T * n, lags, -1), sd, device)
        dl = np.linalg.norm(lat - np.repeat(lat0, n, axis=0), axis=1) / np.linalg.norm(np.repeat(lat0, n, axis=0), axis=1)
        out["latent_change"].append(float(dl.mean()))
        out["err"].append(float(_per_snapshot_rel_error(rec, np.repeat(sd.truth, n, axis=0)).mean()))
    return out
