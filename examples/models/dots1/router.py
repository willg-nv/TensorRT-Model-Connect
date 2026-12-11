# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT routing for the original Dots1 Base single-group MoE."""

import numpy as np
import tensorrt as trt


class Router:
    """Own the constant buffers until TensorRT serializes the network."""

    def __init__(self, weights, correction_bias, top_k=6, scaling=2.5):
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.bias = np.ascontiguousarray(correction_bias, dtype=np.float32).reshape(1, -1)
        if (
            self.weights.ndim != 2
            or not self.weights.size
            or self.bias.size != self.weights.shape[0]
        ):
            raise ValueError("Dots1 router expects one correction bias per expert row")
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all():
            raise ValueError("Dots1 router parameters must be finite")
        if type(top_k) is not int or not 1 <= top_k <= self.weights.shape[0]:
            raise ValueError("Dots1 top-k must be within the expert count")
        if not np.isfinite(scaling) or scaling <= 0:
            raise ValueError("Dots1 routing scale must be finite and positive")
        self.top_k = top_k
        self.scale = np.array([[scaling]], dtype=np.float32)
        self.epsilon = np.array([[1e-20]], dtype=np.float32)

    def add(self, network, hidden_states):
        """Return selected expert IDs and unbiased normalized weights per token."""
        if len(hidden_states.shape) != 2 or hidden_states.shape[1] != self.weights.shape[1]:
            raise ValueError("Dots1 router input must be [tokens, hidden_size]")

        def constant(array):
            return network.add_constant(array.shape, array).get_output(0)

        def binary(left, right, op):
            return network.add_elementwise(left, right, op).get_output(0)

        states = hidden_states
        if states.dtype != trt.float32:
            states = network.add_cast(states, trt.float32).get_output(0)
        logits = network.add_matrix_multiply(
            states, trt.MatrixOperation.NONE, constant(self.weights), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = network.add_activation(logits, trt.ActivationType.SIGMOID).get_output(0)
        corrected = binary(scores, constant(self.bias), trt.ElementWiseOperation.SUM)
        selection = network.add_topk(corrected, trt.TopKOperation.MAX, self.top_k, 1 << 1)
        indices = selection.get_output(1)
        gather = network.add_gather(scores, indices, 1)
        gather.mode = trt.GatherMode.ELEMENT
        weights = gather.get_output(0)
        total = network.add_reduce(weights, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
        normalized = binary(
            weights,
            binary(total, constant(self.epsilon), trt.ElementWiseOperation.SUM),
            trt.ElementWiseOperation.DIV,
        )
        return indices, binary(normalized, constant(self.scale), trt.ElementWiseOperation.PROD)
