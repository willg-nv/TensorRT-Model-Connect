# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Acoustic conditioning and one Mamba prefill graph for Nemotron Transcribe."""

import torch
import torch.nn.functional as F


class AcousticConditioning(torch.nn.Module):
    def __init__(self, encoder, projection):
        super().__init__()
        self.encoder = encoder
        self.projection = projection

    def forward(self, features, feature_mask):
        encoded = self.encoder(input_features=features, input_features_mask=feature_mask)
        return self.projection(encoded.last_hidden_state), encoded.speaker_logits


def rms(value, epsilon):
    return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + epsilon)


class MambaPrefill(torch.nn.Module):
    def __init__(self, weights, config, sequence_length):
        super().__init__()
        self.heads = config.mamba_num_heads
        self.groups = config.n_groups
        self.head_dim = config.mamba_head_dim
        self.state_size = config.ssm_state_size
        self.inner = self.heads * self.head_dim
        self.state_channels = self.groups * self.state_size
        self.conv_channels = self.inner + 2 * self.state_channels
        self.time_step_min = config.time_step_min
        self.epsilon = config.layer_norm_epsilon
        self.conv_padding = config.conv_kernel - 1
        if self.heads % self.groups or self.inner % self.groups:
            raise ValueError("Mamba heads and channels must divide into complete groups")
        for name, value in weights.items():
            self.register_buffer(name.replace(".", "_"), value.float())
        self.register_buffer(
            "causal", torch.ones((sequence_length, sequence_length), dtype=torch.bool).tril()
        )

    def forward(self, hidden):
        residual = hidden
        hidden = rms(hidden, self.epsilon) * self.norm_weight
        gate, conv, dt = F.linear(hidden, self.mixer_in_proj_weight).split(
            [self.inner, self.conv_channels, self.heads], dim=-1
        )
        seq = hidden.shape[0]
        convolved = F.conv1d(
            conv.T.unsqueeze(0),
            self.mixer_conv1d_weight,
            self.mixer_conv1d_bias,
            padding=self.conv_padding,
            groups=self.conv_channels,
        )[0, :, :seq].T
        x, b, c = F.silu(convolved).split(
            [self.inner, self.state_channels, self.state_channels], dim=-1
        )
        dt = F.softplus(dt + self.mixer_dt_bias).clamp(min=self.time_step_min).T
        log_weights = (dt * -self.mixer_A_log.exp().unsqueeze(-1)).cumsum(-1)
        decay = (
            (log_weights[:, :, None] - log_weights[:, None, :])
            .masked_fill(~self.causal, float("-inf"))
            .exp()
        )
        x = x.reshape(seq, self.heads, self.head_dim).transpose(0, 1)
        b = (
            b.reshape(seq, self.groups, self.state_size)
            .repeat_interleave(self.heads // self.groups, dim=1)
            .transpose(0, 1)
        )
        c = (
            c.reshape(seq, self.groups, self.state_size)
            .repeat_interleave(self.heads // self.groups, dim=1)
            .transpose(0, 1)
        )
        decay = decay * torch.bmm(c, b.transpose(1, 2)) * dt[:, None, :]
        y = torch.bmm(decay, x) + self.mixer_D[:, None, None] * x
        y = y.transpose(0, 1).reshape(seq, self.inner) * F.silu(gate)
        y = rms(y.reshape(seq, self.groups, self.inner // self.groups), self.epsilon).reshape(
            seq, self.inner
        )
        return residual + F.linear(y * self.mixer_norm_weight, self.mixer_out_proj_weight)
