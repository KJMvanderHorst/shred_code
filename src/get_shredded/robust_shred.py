from __future__ import annotations

import torch
from torch import Tensor, nn

from .senseiver import SenseiverEncoder, spatial_positional_encoding

__all__ = ["RobustSHREDv1", "RobustSHREDv2", "ResidualSHREDv1"]


class _SHREDDecoder(nn.Module):
    def __init__(self, hidden_size: int, output_size: int, l1: int, l2: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, l1)
        self.linear2 = nn.Linear(l1, l2)
        self.linear3 = nn.Linear(l2, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: Tensor) -> Tensor:
        out = torch.relu(self.dropout(self.linear1(hidden)))
        out = torch.relu(self.dropout(self.linear2(out)))
        return self.linear3(out)


class RobustSHREDv1(nn.Module):
    """SHRED decoder with hidden-state-conditioned sensor cross-attention."""

    def __init__(
        self,
        num_sensors: int,
        output_size: int,
        sensor_coordinates: Tensor,
        hidden_size: int = 64,
        num_heads: int = 4,
        embed_dim: int = 32,
        num_frequencies: int = 8,
        l1: int = 350,
        l2: int = 400,
        dropout: float = 0.0,
        input_channels: int = 1,
        null_token: bool = False,
        embed_norm: bool = False,
    ) -> None:
        super().__init__()
        coordinates = torch.as_tensor(sensor_coordinates, dtype=torch.float32)
        if coordinates.ndim != 2 or coordinates.shape[0] != num_sensors:
            raise ValueError("sensor_coordinates must have shape (num_sensors, spatial_dim).")
        self.num_sensors = num_sensors
        self.input_channels = input_channels
        self.hidden_size = hidden_size
        self.num_frequencies = num_frequencies
        self.spatial_dim = coordinates.shape[-1]
        positional_dim = 2 * self.spatial_dim * num_frequencies
        self.register_buffer("sensor_coordinates", coordinates)
        self.sensor_embed = nn.Linear(input_channels + positional_dim, embed_dim)
        self.key_projection = nn.Linear(embed_dim, hidden_size)
        self.value_projection = nn.Linear(embed_dim, hidden_size)
        self.query_projection = nn.Linear(hidden_size, hidden_size)
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.gru_cell = nn.GRUCell(hidden_size, hidden_size)
        self.decoder = _SHREDDecoder(hidden_size, output_size, l1, l2, dropout)
        # Optional learned key/value that is never masked (see ``mask`` in forward).
        self.null_key = self.null_value = None
        if null_token:
            self.null_key = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
            self.null_value = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
        # experiments/mechanism: LayerNorm on the probe tokens; created last and RNG-free, so other weights are unchanged
        self.embed_norm = nn.LayerNorm(embed_dim) if embed_norm else None

    def latent(self, x: Tensor, mask: Tensor | None = None, bias: Tensor | None = None) -> Tensor:
        """Final recurrent hidden state (batch, hidden_size).

        x: (batch, lags, input_channels * num_sensors), channel blocks concatenated.
        mask: optional bool (batch, num_sensors), True = sensor missing; masked
        sensors are excluded from attention at every timestep.
        bias: optional float (batch, num_sensors) added to the probe attention logits at
        every timestep (soft down-weighting, test time only); the null token is unbiased.
        """
        if x.ndim != 3 or x.shape[-1] != self.input_channels * self.num_sensors:
            raise ValueError("x must have shape (batch, lags, input_channels * num_sensors).")
        batch_size = x.shape[0]
        device = x.device
        coords = self.sensor_coordinates.to(device)
        positions = spatial_positional_encoding(coords, self.num_frequencies)
        positions = positions.unsqueeze(0).expand(batch_size, -1, -1)
        hidden = torch.zeros(batch_size, self.hidden_size, device=device, dtype=x.dtype)
        if self.null_key is not None and mask is not None:
            mask = torch.cat([mask, mask.new_zeros(batch_size, 1)], dim=1)
        attn_bias = None
        if bias is not None:
            if self.null_key is not None:
                bias = torch.cat([bias, bias.new_zeros(batch_size, 1)], dim=1)
            # (batch * heads, 1 query, keys), as nn.MultiheadAttention expects a per-sample float mask
            attn_bias = bias.to(x.dtype).repeat_interleave(self.attention.num_heads, dim=0).unsqueeze(1)
        for timestep in range(x.shape[1]):
            values = x[:, timestep, :].reshape(batch_size, self.input_channels, self.num_sensors).transpose(1, 2)
            embedded = self.sensor_embed(torch.cat([values, positions], dim=-1))
            if self.embed_norm is not None:
                embedded = self.embed_norm(embedded)
            keys = self.key_projection(embedded)
            sensor_values = self.value_projection(embedded)
            if self.null_key is not None:
                keys = torch.cat([keys, self.null_key.expand(batch_size, -1, -1)], dim=1)
                sensor_values = torch.cat([sensor_values, self.null_value.expand(batch_size, -1, -1)], dim=1)
            query = self.query_projection(hidden).unsqueeze(1)
            context, _ = self.attention(query, keys, sensor_values, key_padding_mask=mask, attn_mask=attn_bias,
                                        need_weights=False)
            hidden = self.gru_cell(context.squeeze(1), hidden)
        return hidden

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.decoder(self.latent(x, mask))


class RobustSHREDv2(nn.Module):
    """SHRED decoder consuming a recurrent sequence of Senseiver latents."""

    def __init__(
        self,
        num_sensors: int,
        output_size: int,
        sensor_coordinates: Tensor,
        num_latents: int = 8,
        latent_dim: int = 32,
        num_frequencies: int = 8,
        num_heads: int = 4,
        hidden_size: int = 64,
        hidden_layers: int = 2,
        l1: int = 350,
        l2: int = 400,
        dropout: float = 0.0,
        input_channels: int = 1,
        null_token: bool = False,
        cross_norm_kv: bool = True,
        cross_uniform: bool = False,
    ) -> None:
        super().__init__()
        coordinates = torch.as_tensor(sensor_coordinates, dtype=torch.float32)
        if coordinates.ndim != 2 or coordinates.shape[0] != num_sensors:
            raise ValueError("sensor_coordinates must have shape (num_sensors, spatial_dim).")
        self.num_sensors = num_sensors
        self.input_channels = input_channels
        self.register_buffer("sensor_coordinates", coordinates)
        self.encoder = SenseiverEncoder(
            input_channels=input_channels,
            spatial_dim=coordinates.shape[-1],
            num_latents=num_latents,
            latent_dim=latent_dim,
            num_frequencies=num_frequencies,
            num_heads=num_heads,
            dropout=dropout,
            null_token=null_token,
            cross_norm_kv=cross_norm_kv,
            cross_uniform=cross_uniform,
        )
        latent_size = num_latents * latent_dim
        self.rnn = nn.GRU(latent_size, hidden_size, num_layers=hidden_layers, batch_first=True)
        self.decoder = _SHREDDecoder(hidden_size, output_size, l1, l2, dropout)

    def latent(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """Final hidden state of the last GRU layer (batch, hidden_size).

        x: (batch, lags, input_channels * num_sensors), channel blocks concatenated.
        mask: optional bool (batch, num_sensors), True = sensor missing for the
        whole window; masked sensors are excluded from encoder attention.
        """
        if x.ndim != 3 or x.shape[-1] != self.input_channels * self.num_sensors:
            raise ValueError("x must have shape (batch, lags, input_channels * num_sensors).")
        batch_size, lags, _ = x.shape
        values = x.reshape(batch_size * lags, self.input_channels, self.num_sensors).transpose(1, 2)
        coords = self.sensor_coordinates.to(x.device)
        coords = coords.unsqueeze(0).expand(batch_size * lags, -1, -1)
        if mask is not None:
            mask = mask.repeat_interleave(lags, dim=0)
        latents = self.encoder(values, coords, mask).flatten(start_dim=1)
        latent_sequence = latents.reshape(batch_size, lags, -1)
        _, hidden = self.rnn(latent_sequence)
        return hidden[-1]

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.decoder(self.latent(x, mask))


class ResidualSHREDv1(nn.Module):
    """RobustSHREDv1 that feeds back its own residual (experiments/residual_v1).

    One v1 network with 2C input channels per probe: the C readings and C residuals. Pass 1 runs with the residual
    channels at 0; r = last-lag reading - pass-1 prediction at the probe's state index (scaled units, gradient
    stopped); pass 2 runs the same network with r at every lag and is the output. During training, ``target_aux_loss``
    adds ``pass1_weight`` x MSE(pass 1) so pass 1 stays a good predictor and its residual stays meaningful.
    """

    def __init__(self, num_sensors: int, output_size: int, sensor_coordinates: Tensor, probe_index,
                 input_channels: int = 1, pass1_weight: float = 1.0, **v1_kwargs) -> None:
        super().__init__()
        self.net = RobustSHREDv1(num_sensors, output_size, sensor_coordinates, input_channels=2 * input_channels,
                                 **v1_kwargs)
        index = torch.as_tensor(probe_index, dtype=torch.long)
        if index.numel() != input_channels * num_sensors:
            raise ValueError("probe_index must give the output index of every input column (C * N)")
        self.register_buffer("probe_index", index)
        self.pass1_weight = pass1_weight
        self._pass1 = None  # pass-1 output of the last training forward, for target_aux_loss

    def pass1(self, x: Tensor) -> Tensor:
        """The network with the residual channels at 0 (also the built-in ablation)."""
        return self.net(torch.cat([x, torch.zeros_like(x)], dim=-1))

    def _second_input(self, x: Tensor, first: Tensor) -> Tensor:
        residual = (x[:, -1, :] - first[:, self.probe_index]).detach()
        return torch.cat([x, residual.unsqueeze(1).expand(-1, x.shape[1], -1)], dim=-1)

    def latent(self, x: Tensor) -> Tensor:
        return self.net.latent(self._second_input(x, self.pass1(x)))

    def forward(self, x: Tensor) -> Tensor:
        first = self.pass1(x)
        self._pass1 = first if self.training else None
        return self.net(self._second_input(x, first))

    def target_aux_loss(self, y: Tensor) -> Tensor:
        if self._pass1 is None or self.pass1_weight == 0.0:
            return y.new_zeros(())
        return self.pass1_weight * torch.mean((self._pass1 - y) ** 2)
