from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn


__all__ = [
    "Senseiver",
    "SenseiverEncoder",
    "SenseiverSDN",
    "spatial_positional_encoding",
    "sine_cosine_spatial_encoding",
]


def spatial_positional_encoding(coords: Tensor, num_frequencies: int) -> Tensor:
    """Compute the sine/cosine spatial encoding used by Senseiver.

    The input coordinates have shape (..., spatial_dim). The output has shape
    (..., 2 * spatial_dim * num_frequencies) and remains differentiable with
    respect to the coordinates.
    """
    if num_frequencies <= 0:
        raise ValueError(f"num_frequencies must be positive, got {num_frequencies}.")
    if coords.dim() == 0:
        raise ValueError("coords must have at least one spatial dimension.")

    coords = torch.as_tensor(coords)
    freqs = torch.arange(1, num_frequencies + 1, device=coords.device, dtype=coords.dtype)
    scale_shape = [1] * (coords.dim() - 1) + [-1]
    scaled = coords.unsqueeze(-1) * freqs.reshape(*scale_shape)
    sin_part = torch.sin(math.pi * scaled)
    cos_part = torch.cos(math.pi * scaled)
    encoded = torch.cat([sin_part, cos_part], dim=-1)
    return encoded.reshape(*coords.shape[:-1], coords.shape[-1] * 2 * num_frequencies)


sine_cosine_spatial_encoding = spatial_positional_encoding


class _LatentAttentionBlock(nn.Module):
    """Multi-head attention block with a residual connection.

    ``norm_kv=False`` feeds the key/value tokens unnormalised (the query is still normalised); ``uniform=True``
    replaces the softmax weights by equal weights over the unmasked tokens (value and output projections of
    ``mha`` kept). Both only for experiments/mechanism; the defaults are the original block.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, norm_kv: bool = True,
                 uniform: bool = False) -> None:
        super().__init__()
        self.norm_kv = norm_kv
        self.uniform = uniform
        self.norm = nn.LayerNorm(embed_dim)
        self.mha = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self, query: Tensor, key_value: Tensor | None = None, key_padding_mask: Tensor | None = None
    ) -> Tensor:
        if key_value is None:
            key_value = query
        q = self.norm(query)
        k = self.norm(key_value) if self.norm_kv else key_value
        v = self.norm(key_value) if self.norm_kv else key_value
        if self.uniform:
            out = self.uniform_attention(v, key_padding_mask).expand(-1, q.shape[1], -1)
        else:
            out, _ = self.mha(q, k, v, key_padding_mask=key_padding_mask, need_weights=False)
        return self.out_proj(out) + query

    def uniform_attention(self, v: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        """(batch, 1, embed_dim): ``mha`` with every weight 1 / (unmasked tokens), the same for each head and query."""
        e = self.mha.embed_dim
        values = nn.functional.linear(v, self.mha.in_proj_weight[2 * e:], self.mha.in_proj_bias[2 * e:])
        keep = torch.ones_like(values[..., :1]) if key_padding_mask is None else \
            (~key_padding_mask).unsqueeze(-1).to(values.dtype)
        mean = (values * keep).sum(dim=1, keepdim=True) / keep.sum(dim=1, keepdim=True)
        return self.mha.out_proj(mean)


class SenseiverEncoder(nn.Module):
    """Coordinate-aware Senseiver encoder with a fixed-size latent output."""

    def __init__(
        self,
        input_channels: int = 1,
        spatial_dim: int = 2,
        num_latents: int = 8,
        latent_dim: int = 32,
        num_frequencies: int = 8,
        num_heads: int = 4,
        encoder_hidden_dim: int | None = None,
        dropout: float = 0.0,
        null_token: bool = False,
        cross_norm_kv: bool = True,
        cross_uniform: bool = False,
    ) -> None:
        super().__init__()
        if encoder_hidden_dim is None:
            encoder_hidden_dim = latent_dim

        self.input_channels = int(input_channels)
        self.spatial_dim = int(spatial_dim)
        self.num_latents = int(num_latents)
        self.latent_dim = int(latent_dim)
        self.num_frequencies = int(num_frequencies)
        self.num_heads = int(num_heads)
        self.positional_dim = 2 * self.spatial_dim * self.num_frequencies

        self.latent_query = nn.Parameter(torch.empty(self.num_latents, self.latent_dim))
        nn.init.xavier_uniform_(self.latent_query)

        self.sensor_projection = nn.Linear(
            self.input_channels + self.positional_dim,
            encoder_hidden_dim,
        )
        self.sensor_to_latent = nn.Linear(encoder_hidden_dim, self.latent_dim)

        self.encoder_cross_attention = _LatentAttentionBlock(self.latent_dim, num_heads, dropout,
                                                             norm_kv=cross_norm_kv, uniform=cross_uniform)
        self.encoder_recurrent_block = _LatentAttentionBlock(self.latent_dim, num_heads, dropout)

        # Optional learned key/value token that is never masked, so cross-attention
        # stays well defined when sensors are removed via ``mask``.
        self.null_token = None
        if null_token:
            self.null_token = nn.Parameter(torch.empty(1, 1, self.latent_dim))
            nn.init.xavier_uniform_(self.null_token)

    def _prepare_sensor_values(self, sensor_values: Tensor) -> Tensor:
        if sensor_values.dim() == 2:
            return sensor_values.unsqueeze(0)
        if sensor_values.dim() != 3:
            raise ValueError(
                "sensor_values must have shape (batch, Ns, input_channels) or (Ns, input_channels)."
            )
        return sensor_values

    def _prepare_coordinates(self, coordinates: Tensor, expected_dim: int, name: str) -> Tensor:
        if coordinates.dim() == 1:
            coordinates = coordinates.reshape(1, 1, expected_dim)
        elif coordinates.dim() == 2:
            coordinates = coordinates.unsqueeze(0)
        if coordinates.dim() != 3:
            raise ValueError(f"{name} must have shape (..., spatial_dim).")
        if coordinates.shape[-1] != self.spatial_dim:
            raise ValueError(f"{name} last dimension must be {self.spatial_dim}, got {coordinates.shape[-1]}.")
        return coordinates

    def encode(self, sensor_values: Tensor, sensor_coordinates: Tensor, mask: Tensor | None = None) -> Tensor:
        """mask: optional bool (batch, Ns), True = sensor missing (excluded from attention)."""
        sensor_values = self._prepare_sensor_values(sensor_values)
        sensor_coordinates = self._prepare_coordinates(sensor_coordinates, self.spatial_dim, "sensor_coordinates")

        batch_size = sensor_values.shape[0]
        if sensor_values.shape[-1] != self.input_channels:
            raise ValueError(
                f"sensor_values last dimension must be {self.input_channels}, got {sensor_values.shape[-1]}."
            )
        if sensor_coordinates.shape[0] == 1 and batch_size > 1:
            sensor_coordinates = sensor_coordinates.expand(batch_size, -1, -1)
        if sensor_coordinates.shape[0] != batch_size:
            raise ValueError(
                f"sensor_coordinates batch mismatch: expected {batch_size}, got {sensor_coordinates.shape[0]}."
            )
        if sensor_coordinates.shape[1] not in (1, sensor_values.shape[1]):
            raise ValueError(
                "sensor_coordinates must match the number of sensors or be shared across the batch."
            )
        if sensor_coordinates.shape[1] == 1 and sensor_values.shape[1] > 1:
            sensor_coordinates = sensor_coordinates.expand(batch_size, sensor_values.shape[1], self.spatial_dim)

        sensor_pos = spatial_positional_encoding(sensor_coordinates, self.num_frequencies)
        sensor_input = torch.cat([sensor_values, sensor_pos], dim=-1)
        sensor_features = self.sensor_to_latent(self.sensor_projection(sensor_input))
        if self.null_token is not None:
            sensor_features = torch.cat([sensor_features, self.null_token.expand(batch_size, -1, -1)], dim=1)
            if mask is not None:
                mask = torch.cat([mask, mask.new_zeros(batch_size, 1)], dim=1)
        latent = self.latent_query.unsqueeze(0).expand(batch_size, -1, -1)
        latent = self.encoder_cross_attention(latent, sensor_features, key_padding_mask=mask)
        latent = self.encoder_recurrent_block(latent)
        latent = self.encoder_recurrent_block(latent)
        return latent

    def forward(self, sensor_values: Tensor, sensor_coordinates: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.encode(sensor_values, sensor_coordinates, mask)


class Senseiver(nn.Module):
    """Senseiver-style sparse reconstruction model for a single frame."""

    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 1,
        spatial_dim: int = 2,
        num_latents: int = 8,
        latent_dim: int = 32,
        num_frequencies: int = 8,
        num_heads: int = 4,
        encoder_hidden_dim: int | None = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if "n_latents" in kwargs:
            num_latents = int(kwargs["n_latents"])
        if "n_heads" in kwargs:
            num_heads = int(kwargs["n_heads"])
        if "hidden_dim" in kwargs:
            latent_dim = int(kwargs["hidden_dim"])

        self.output_channels = int(output_channels)
        self.encoder = SenseiverEncoder(
            input_channels=input_channels,
            spatial_dim=spatial_dim,
            num_latents=num_latents,
            latent_dim=latent_dim,
            num_frequencies=num_frequencies,
            num_heads=num_heads,
            encoder_hidden_dim=encoder_hidden_dim,
            dropout=dropout,
        )
        self.spatial_dim = self.encoder.spatial_dim
        self.input_channels = self.encoder.input_channels
        self.num_frequencies = self.encoder.num_frequencies
        self.latent_dim = self.encoder.latent_dim
        self.decoder_query = nn.Parameter(torch.empty(1, 1, self.latent_dim))
        nn.init.xavier_uniform_(self.decoder_query)
        self.decoder_input_projection = nn.Linear(
            self.encoder.positional_dim + self.latent_dim,
            self.latent_dim,
        )
        self.decoder_cross_attention = _LatentAttentionBlock(self.latent_dim, num_heads, dropout)
        self.output_projection = nn.Linear(self.latent_dim, self.output_channels)

    def encode(self, sensor_values: Tensor, sensor_coordinates: Tensor) -> Tensor:
        return self.encoder.encode(sensor_values, sensor_coordinates)

    def decode(self, latent: Tensor, query_coordinates: Tensor) -> Tensor:
        query_coordinates = self.encoder._prepare_coordinates(
            query_coordinates, self.spatial_dim, "query_coordinates"
        )
        batch_size = latent.shape[0]
        if query_coordinates.shape[0] == 1 and batch_size > 1:
            query_coordinates = query_coordinates.expand(batch_size, -1, -1)
        if query_coordinates.shape[0] != batch_size:
            raise ValueError(
                f"query_coordinates batch mismatch: expected {batch_size}, got {query_coordinates.shape[0]}."
            )

        query_pos = spatial_positional_encoding(query_coordinates, self.num_frequencies)
        decoder_query = self.decoder_query.expand(batch_size, query_coordinates.shape[1], -1)
        decoder_input = torch.cat([query_pos, decoder_query], dim=-1)
        decoder_tokens = self.decoder_input_projection(decoder_input)
        decoded = self.decoder_cross_attention(decoder_tokens, latent)
        return self.output_projection(decoded)

    def forward(self, sensor_values: Tensor, sensor_coordinates: Tensor, query_coordinates: Tensor) -> Tensor:
        single_example = (
            sensor_values.dim() == 2 and sensor_coordinates.dim() == 2 and query_coordinates.dim() == 2
        )

        sensor_values = self.encoder._prepare_sensor_values(sensor_values)
        sensor_coordinates = self.encoder._prepare_coordinates(
            sensor_coordinates, self.spatial_dim, "sensor_coordinates"
        )
        query_coordinates = self.encoder._prepare_coordinates(
            query_coordinates, self.spatial_dim, "query_coordinates"
        )

        batch_size = sensor_values.shape[0]
        if sensor_values.shape[-1] != self.input_channels:
            raise ValueError(
                f"sensor_values last dimension must be {self.input_channels}, got {sensor_values.shape[-1]}."
            )
        if sensor_coordinates.shape[0] == 1 and batch_size > 1:
            sensor_coordinates = sensor_coordinates.expand(batch_size, -1, -1)
        if sensor_coordinates.shape[0] != batch_size:
            raise ValueError(
                f"sensor_coordinates batch mismatch: expected {batch_size}, got {sensor_coordinates.shape[0]}."
            )
        if sensor_coordinates.shape[1] not in (1, sensor_values.shape[1]):
            raise ValueError(
                "sensor_coordinates must match the number of sensors or be shared across the batch."
            )
        if sensor_coordinates.shape[1] == 1 and sensor_values.shape[1] > 1:
            sensor_coordinates = sensor_coordinates.expand(batch_size, sensor_values.shape[1], self.spatial_dim)

        if query_coordinates.shape[0] == 1 and batch_size > 1:
            query_coordinates = query_coordinates.expand(batch_size, -1, -1)
        if query_coordinates.shape[0] != batch_size:
            raise ValueError(
                f"query_coordinates batch mismatch: expected {batch_size}, got {query_coordinates.shape[0]}."
            )

        latent = self.encoder.encode(sensor_values, sensor_coordinates)
        output = self.decode(latent, query_coordinates)
        if single_example:
            return output[0]
        return output


class SenseiverSDN(nn.Module):
    """Project-specific ablation: Senseiver encoder followed by an SDN MLP.

    Unlike :class:`Senseiver`, this model has no query-coordinate decoder. It
    flattens the fixed-size latent representation and maps it directly to the
    full reconstruction state.
    """

    def __init__(
        self,
        output_size: int,
        input_channels: int = 1,
        spatial_dim: int = 2,
        num_latents: int = 8,
        latent_dim: int = 32,
        num_frequencies: int = 8,
        num_heads: int = 4,
        encoder_hidden_dim: int | None = None,
        l1: int = 350,
        l2: int = 400,
        dropout: float = 0.0,
        null_token: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if "n_latents" in kwargs:
            num_latents = int(kwargs["n_latents"])
        if "n_heads" in kwargs:
            num_heads = int(kwargs["n_heads"])
        if "hidden_dim" in kwargs:
            latent_dim = int(kwargs["hidden_dim"])
        self.encoder = SenseiverEncoder(
            input_channels=input_channels,
            spatial_dim=spatial_dim,
            num_latents=num_latents,
            latent_dim=latent_dim,
            num_frequencies=num_frequencies,
            num_heads=num_heads,
            encoder_hidden_dim=encoder_hidden_dim,
            dropout=dropout,
            null_token=null_token,
        )
        self.decoder = nn.Sequential(
            nn.Linear(num_latents * latent_dim, l1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(l1, l2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(l2, output_size),
        )

    def encode(self, sensor_values: Tensor, sensor_coordinates: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.encoder.encode(sensor_values, sensor_coordinates, mask)

    def latent(self, sensor_values: Tensor, sensor_coordinates: Tensor, mask: Tensor | None = None) -> Tensor:
        """Flattened encoder latent (batch, num_latents * latent_dim) fed to the decoder."""
        return self.encode(sensor_values, sensor_coordinates, mask).flatten(start_dim=1)

    def forward(self, sensor_values: Tensor, sensor_coordinates: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.decoder(self.latent(sensor_values, sensor_coordinates, mask))
