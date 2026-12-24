"""Inference-only analysis of trained checkpoints: per-row errors, latents, probe attention, single-probe influence.

Used by scripts/analyze_checkpoints.py; notebooks read the saved .npz files only. Draws are exactly those of
``_evaluate``: test noise and masks from ``prepare_seed``, garbage from a fresh ``default_rng([seed, 3])`` per
condition, applied to all (draws x test windows) rows at once.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .corruption import CorruptionSpec
from .model import SHRED
from .residual_flags import _load
from .runner import _format_inputs, _per_snapshot_rel_error, corruption_spec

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
