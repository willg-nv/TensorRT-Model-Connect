# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor graphs for the hybrid decoder, with weights supplied as engine inputs."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def linear(value, weight):
    return F.linear(value.float(), weight.float()).to(value.dtype)


def normalize(value, weight, epsilon):
    value_fp32 = value.float()
    return (value_fp32 * torch.rsqrt(value_fp32.square().mean(-1, keepdim=True) + epsilon) *
            weight.float()).to(value.dtype)


def relu_squared(value):
    return value.relu().float().square().to(value.dtype)


@dataclass(frozen=True)
class MixerGeometry:
    heads: int
    groups: int
    head_dim: int
    state_size: int
    kernel: int
    epsilon: float
    minimum_step: float
    maximum_step: float

    @property
    def inner(self):
        return self.heads * self.head_dim

    @property
    def channels(self):
        return self.inner + 2 * self.groups * self.state_size


class Mamba(nn.Module):
    """Prefill from zero state or advance one token from a previous state."""

    def __init__(self, geometry, *, recurrent):
        super().__init__()
        self.geometry = geometry
        self.recurrent = recurrent

    def forward(
        self,
        hidden,
        input_norm,
        in_weight,
        conv_weight,
        conv_bias,
        dt_bias,
        a_log,
        skip,
        mixer_norm,
        out_weight,
        past_conv=None,
        past_state=None,
    ):
        geometry = self.geometry
        keep = geometry.kernel - 1
        x = normalize(hidden, input_norm, geometry.epsilon)
        gate, conv, dt = linear(x, in_weight).split(
            (geometry.inner, geometry.channels, geometry.heads), dim=-1
        )
        if self.recurrent:
            history = torch.cat((past_conv, conv), dim=0)
        else:
            history = F.pad(conv, (0, 0, keep, 0))

        # Express depthwise convolution with runtime weights as elementwise
        # operations. The retained rows are the input to convolution.
        conv_sum = conv_bias.float()
        for tap in range(geometry.kernel):
            conv_sum = conv_sum + (
                history[tap : tap + hidden.shape[0]].float() * conv_weight[:, tap].float()
            )
        convolved = F.silu(conv_sum.to(hidden.dtype).float()).to(hidden.dtype)
        value, b, c = convolved.split(
            (geometry.inner, geometry.groups * geometry.state_size, geometry.groups * geometry.state_size),
            dim=-1,
        )
        value = value.reshape(-1, geometry.heads, geometry.head_dim).transpose(0, 1)
        b = self._expand_state(b)
        c = self._expand_state(c)

        if self.recurrent:
            # The reference's step path uses the explicit selective state update.
            dt = F.softplus((dt + dt_bias.to(dt.dtype)).float()).to(dt.dtype).T
            delta = dt.unsqueeze(-1)
            decay = torch.exp(delta.float() * -a_log.float().exp().view(-1, 1, 1))
            scaled_b = (delta * b).squeeze(1)
            update = scaled_b.unsqueeze(1) * value.squeeze(1).unsqueeze(-1)
            state = past_state * decay + update
            y = torch.bmm(state.to(c.dtype).float(), c.transpose(-1, -2).float()).to(hidden.dtype)
            y = (y.transpose(-1, -2).float() + skip.float().view(-1, 1, 1) * value.float()).to(
                hidden.dtype
            )
        else:
            # Within the prompt, derive the recurrent state and all row outputs
            # from the same cumulative products. The checkpoint floors dt here.
            dt = F.softplus((dt + dt_bias.to(dt.dtype)).float()).to(dt.dtype).float().T
            dt = dt.clamp(min=geometry.minimum_step, max=geometry.maximum_step)
            log_decay = (dt * -a_log.float().exp().unsqueeze(-1)).cumsum(-1)
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            future = rows.unsqueeze(0) > rows.unsqueeze(1)
            decay = (log_decay.unsqueeze(2) - log_decay.unsqueeze(1)).masked_fill(
                future, float("-inf")
            ).exp()
            weighted = value.float() * dt.unsqueeze(-1)
            y = torch.bmm(decay * torch.bmm(c.float(), b.float().transpose(1, 2)), weighted)
            y = (y + skip.float().view(-1, 1, 1) * value.float()).to(hidden.dtype)
            state = torch.bmm(
                weighted.transpose(1, 2),
                b.float() * (log_decay[:, -1:] - log_decay).exp().unsqueeze(-1),
            )

        y = y.transpose(0, 1).reshape(-1, geometry.inner).float() * F.silu(gate.float())
        y = y.reshape(-1, geometry.groups, geometry.inner // geometry.groups)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + geometry.epsilon)
        y = (y.reshape(-1, geometry.inner).to(hidden.dtype) * mixer_norm)
        next_hidden = hidden + linear(y, out_weight)
        return next_hidden, history[-keep:], state

    def _expand_state(self, value):
        geometry = self.geometry
        value = value.reshape(-1, geometry.groups, 1, geometry.state_size)
        return value.expand(-1, -1, geometry.heads // geometry.groups, -1).reshape(
            -1, geometry.heads, geometry.state_size
        ).transpose(0, 1)


class Attention(nn.Module):
    """Grouped-query causal self-attention with explicit prefix K/V."""

    def __init__(self, heads, kv_heads, head_dim, epsilon, *, recurrent):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.epsilon = epsilon
        self.recurrent = recurrent

    def forward(self, hidden, input_norm, q_weight, k_weight, v_weight, out_weight, past_k=None, past_v=None):
        x = normalize(hidden, input_norm, self.epsilon)
        row_count = hidden.shape[0]
        q = linear(x, q_weight).reshape(row_count, self.heads, self.head_dim)
        new_k = linear(x, k_weight).reshape(row_count, self.kv_heads, self.head_dim)
        new_v = linear(x, v_weight).reshape(row_count, self.kv_heads, self.head_dim)
        k = torch.cat((past_k, new_k), dim=0) if self.recurrent else new_k
        v = torch.cat((past_v, new_v), dim=0) if self.recurrent else new_v
        groups = self.heads // self.kv_heads
        q = q.reshape(row_count, self.kv_heads, groups, self.head_dim).permute(1, 2, 0, 3)
        k_heads = k.transpose(0, 1).unsqueeze(1)
        v_heads = v.transpose(0, 1).unsqueeze(1)
        scores = torch.matmul(q.float(), k_heads.float().transpose(-1, -2)).to(hidden.dtype)
        scores = (scores.float() * self.scale).to(hidden.dtype)
        if not self.recurrent:
            rows = torch.arange(row_count, device=hidden.device)
            scores = scores.masked_fill(rows.unsqueeze(0) > rows.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(hidden.dtype)
        y = torch.matmul(weights.float(), v_heads.float()).to(hidden.dtype)
        y = y.permute(2, 0, 1, 3).reshape(row_count, self.heads * self.head_dim)
        return hidden + linear(y, out_weight), k, v


class Router(nn.Module):
    """Select experts and compute the always-active shared expert."""

    def __init__(self, experts, topk, groups, topk_groups, scaling, epsilon):
        super().__init__()
        self.topk = topk
        self.experts = experts
        self.groups = groups
        self.topk_groups = topk_groups
        self.scaling = scaling
        self.epsilon = epsilon

    def forward(self, hidden, norm, gate, correction, shared_up, shared_down):
        x = normalize(hidden, norm, self.epsilon)
        scores = F.linear(x.float(), gate.float()).sigmoid()
        scores_for_choice = scores + correction.float()
        if self.topk_groups < self.groups:
            group_scores = scores_for_choice.reshape(-1, self.groups, self.experts // self.groups)
            top_groups = group_scores.topk(2).values.sum(-1).topk(self.topk_groups).indices
            group_ids = torch.arange(self.groups, device=hidden.device)
            allowed = (top_groups.unsqueeze(-1) == group_ids).any(dim=1)
            scores_for_choice = group_scores.masked_fill(~allowed.unsqueeze(-1), float("-inf")).flatten(1)
        experts = scores_for_choice.topk(self.topk, sorted=True).indices
        probabilities = scores.gather(1, experts)
        probabilities = probabilities / (probabilities.sum(-1, keepdim=True) + 1e-20) * self.scaling
        shared = linear(relu_squared(linear(x, shared_up)), shared_down)
        return x, experts.to(torch.int32), probabilities, shared


class Expert(nn.Module):
    def forward(self, hidden, up, down):
        # Up and down are in the checkpoint's [input, output] layout.
        y = torch.matmul(hidden.float(), up.float()).to(hidden.dtype)
        y = relu_squared(y)
        return torch.matmul(y.float(), down.float()).to(hidden.dtype)


class LanguageHead(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, hidden, norm, weight):
        return linear(normalize(hidden, norm, self.epsilon), weight).float()


class AcousticGraph(torch.nn.Module):
    def __init__(self, tower, projector):
        super().__init__()
        self.tower = tower
        self.projector = projector

    def forward(self, features, padding_mask):
        output = self.tower(input_features=features, input_features_mask=padding_mask == 0)
        return self.projector(output.last_hidden_state).to(torch.bfloat16)
