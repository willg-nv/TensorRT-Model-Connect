# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import tensorrt as trt
import torch
from transformers.models.dots1.configuration_dots1 import Dots1Config
from transformers.models.dots1.modeling_dots1 import Dots1MoE

from examples.models.dots1.router import Router


@pytest.mark.gpu
def test_dots1_router_parity():
    rng = np.random.default_rng(545)
    hidden = rng.normal(size=(3, 8)).astype(np.float32)
    weight = rng.normal(scale=0.4, size=(8, 8)).astype(np.float32)
    bias = np.array([0.8, -0.4, 0.3, -0.2, 0.6, -0.1, -0.3, 0.4], dtype=np.float32)
    owner = Dots1MoE(
        Dots1Config(
            hidden_size=8,
            n_routed_experts=8,
            n_shared_experts=2,
            moe_intermediate_size=4,
            num_experts_per_tok=6,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
    )
    with torch.no_grad():
        owner.gate.weight.copy_(torch.from_numpy(weight))
        owner.gate.e_score_correction_bias.copy_(torch.from_numpy(bias))
        logits = owner.gate(torch.from_numpy(hidden))
        ref_ids, ref_weights = owner.route_tokens_to_experts(logits)
    assert not torch.equal(
        ref_ids.sort(dim=-1).values, logits.topk(6).indices.sort(dim=-1).values
    ), "the fixture must distinguish corrected routing from raw top-k"

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    states = network.add_input("hidden_states", trt.float32, hidden.shape)
    router = Router(weight, bias)
    ids, probabilities = router.add(network, states)
    ids.name = "indices"
    probabilities.name = "weights"
    network.mark_output(ids)
    network.mark_output(probabilities)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    device = torch.from_numpy(hidden).cuda()
    output_ids = torch.empty((3, 6), dtype=torch.int32, device=device.device)
    output_weights = torch.empty((3, 6), dtype=torch.float32, device=device.device)
    for name, tensor in (
        ("hidden_states", device),
        ("indices", output_ids),
        ("weights", output_weights),
    ):
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    ref_ids, ref_order = ref_ids.sort(dim=-1)
    ids, order = output_ids.cpu().sort(dim=-1)
    torch.testing.assert_close(ids.to(torch.int64), ref_ids)
    torch.testing.assert_close(
        output_weights.cpu().gather(1, order),
        ref_weights.gather(1, ref_order),
        rtol=1e-6,
        atol=1e-6,
    )
