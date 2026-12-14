# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build reusable decoder plans and stream exact checkpoint weights into a bundle."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .decoder_graphs import Attention, Expert, LanguageHead, Mamba, MixerGeometry, Router

BF16 = torch.bfloat16
FP32 = torch.float32
MAMBA_WEIGHTS = {
    "input_norm": "norm.weight",
    "in_weight": "mixer.in_proj.weight",
    "conv_weight": "mixer.conv1d.weight",
    "conv_bias": "mixer.conv1d.bias",
    "dt_bias": "mixer._fp32_params.dt_bias",
    "a_log": "mixer._fp32_params.A_log",
    "skip": "mixer._fp32_params.D",
    "mixer_norm": "mixer.norm.weight",
    "out_weight": "mixer.out_proj.weight",
}
ATTENTION_WEIGHTS = {
    "input_norm": "norm.weight",
    "q_weight": "mixer.q_proj.weight",
    "k_weight": "mixer.k_proj.weight",
    "v_weight": "mixer.v_proj.weight",
    "out_weight": "mixer.o_proj.weight",
}
ROUTER_WEIGHTS = {
    "norm": "norm.weight",
    "gate": "mixer.gate.weight",
    "correction": "mixer.gate.e_score_correction_bias",
    "shared_up": "mixer.shared_experts.up_proj.weight",
    "shared_down": "mixer.shared_experts.down_proj.weight",
}
EXPERT_WEIGHTS = {
    "up": "mixer.experts.gate_and_up_projs",
    "down": "mixer.experts.down_projs",
}
FINAL_WEIGHTS = {
    "norm": "llm.model.norm.weight",
    "weight": "llm.lm_head.weight",
    "embedding": "llm.model.embed_tokens.weight",
}
LAYER_TYPES = {"linear_attention": "mamba", "full_attention": "attention", "moe": "router"}


@dataclass(frozen=True)
class Input:
    shape: tuple[int, ...]
    dtype: torch.dtype = BF16
    max_rows: int = 0

    def example(self):
        return torch.zeros(self.shape, dtype=self.dtype)


@dataclass(frozen=True)
class Plan:
    graph: torch.nn.Module
    inputs: dict[str, Input]
    outputs: tuple[str, ...]


def geometry(config):
    return MixerGeometry(
        config.mamba_num_heads,
        config.n_groups,
        config.mamba_head_dim,
        config.ssm_state_size,
        config.conv_kernel,
        config.layer_norm_epsilon,
        config.time_step_min,
        config.time_step_limit[1],
    )


def plans(config, max_rows):
    geom = geometry(config)
    dim = config.hidden_size
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    head = config.head_dim
    width = config.moe_intermediate_size
    shared = config.moe_shared_expert_intermediate_size
    eps = config.layer_norm_epsilon
    experts = config.n_routed_experts
    if (
        geom.heads % geom.groups
        or heads % kv_heads
        or geom.kernel < 2
        or config.moe_latent_size is not None
        or config.n_shared_experts != 1
        or config.mlp_hidden_act != "relu2"
        or not config.norm_topk_prob
    ):
        raise ValueError("unsupported Nemotron Transcribe mixer geometry")
    prefill = Input((min(8, max_rows), dim), max_rows=max_rows)
    step = Input((1, dim))
    mixers = {}
    for recurrent in (False, True):
        suffix = "step" if recurrent else "prefill"
        mamba = {
            "hidden": step if recurrent else prefill,
            "input_norm": Input((dim,)),
            "in_weight": Input((geom.inner + geom.channels + geom.heads, dim)),
            "conv_weight": Input((geom.channels, geom.kernel)),
            "conv_bias": Input((geom.channels,)),
            "dt_bias": Input((geom.heads,), FP32),
            "a_log": Input((geom.heads,), FP32),
            "skip": Input((geom.heads,), FP32),
            "mixer_norm": Input((geom.inner,)),
            "out_weight": Input((dim, geom.inner)),
        }
        attention = {
            "hidden": step if recurrent else prefill,
            "input_norm": Input((dim,)),
            "q_weight": Input((heads * head, dim)),
            "k_weight": Input((kv_heads * head, dim)),
            "v_weight": Input((kv_heads * head, dim)),
            "out_weight": Input((dim, heads * head)),
        }
        if recurrent:
            mamba["past_conv"] = Input((geom.kernel - 1, geom.channels))
            mamba["past_state"] = Input((geom.heads, geom.head_dim, geom.state_size), FP32)
            attention["past_k"] = Input((min(8, max_rows - 1), kv_heads, head), max_rows=max_rows - 1)
            attention["past_v"] = attention["past_k"]
        mixers[f"mamba_{suffix}"] = Plan(
            Mamba(geom, recurrent=recurrent), mamba, ("next_hidden", "next_conv", "next_state")
        )
        mixers[f"attention_{suffix}"] = Plan(
            Attention(heads, kv_heads, head, eps, recurrent=recurrent),
            attention,
            ("next_hidden", "next_k", "next_v"),
        )
    return {
        **mixers,
        "router": Plan(
            Router(experts, config.num_experts_per_tok, config.n_group, config.topk_group,
                   config.routed_scaling_factor, eps),
            {
                "hidden": prefill, "norm": Input((dim,)), "gate": Input((experts, dim)),
                "correction": Input((experts,), FP32), "shared_up": Input((shared, dim)),
                "shared_down": Input((dim, shared)),
            },
            ("normalized", "expert_ids", "probabilities", "shared_output"),
        ),
        "expert": Plan(
            Expert(), {"hidden": prefill, "up": Input((dim, width)), "down": Input((width, dim))},
            ("expert_output",),
        ),
        "head": Plan(
            LanguageHead(eps),
            {"hidden": step, "norm": Input((dim,)), "weight": Input((config.vocab_size, dim))},
            ("logits",),
        ),
    }


def compile_plan(plan, section, folder, *, verbose=False):
    import tensorrt as trt

    class Writer(trt.IStreamWriter):
        def __init__(self, output):
            super().__init__()
            self.output = output

        def write(self, data):
            return self.output.write(data)

    file = Path(folder) / "graph.onnx"
    axes = {
        name: {0: "past_rows" if name.startswith("past_") else "rows"}
        for name, spec in plan.inputs.items() if spec.max_rows
    }
    with torch.inference_mode():
        torch.onnx.export(
            plan.graph.eval(),
            tuple(spec.example() for spec in plan.inputs.values()),
            str(file),
            input_names=list(plan.inputs),
            output_names=list(plan.outputs),
            dynamic_axes=axes,
            opset_version=18,
            dynamo=False,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(file)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT decoder graph parse failed:\n{errors}")
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    if axes:
        profile = builder.create_optimization_profile()
        for name in axes:
            spec = plan.inputs[name]
            tail = spec.shape[1:]
            profile.set_shape(name, (1, *tail), spec.shape, (spec.max_rows, *tail))
        settings.add_optimization_profile(profile)
    if not builder.build_serialized_network_to_stream(network, settings, Writer(section)):
        raise RuntimeError("TensorRT decoder plan build failed")


def build_plans(config, max_rows, writer, *, verbose=False):
    for name, plan in plans(config, max_rows).items():
        with TemporaryDirectory(prefix=f"trtmc-{name}-") as directory, writer.open_section(
            f"{name}.plan"
        ) as section:
            compile_plan(plan, section, directory, verbose=verbose)


def write_weights(checkpoint, config, writer):
    from safetensors import safe_open

    definitions = plans(config, 8)
    layers = []
    with safe_open(checkpoint, framework="pt") as reader:
        def add_weight(section, source, spec):
            value = reader.get_slice(source)
            shape = tuple(value.get_shape())
            if source.endswith("mixer.conv1d.weight"):
                if shape != (spec.shape[0], 1, spec.shape[1]):
                    raise ValueError(f"unexpected convolution filter shape for {source}: {shape}")
            elif shape != spec.shape:
                raise ValueError(f"unexpected checkpoint shape for {source}: {shape}")
            want_dtype = {BF16: "BF16", FP32: "F32"}[spec.dtype]
            if value.get_dtype() != want_dtype:
                raise ValueError(f"unexpected checkpoint dtype for {source}: {value.get_dtype()}")
            with writer.open_section(section) as target:
                # Keep memory bounded for the packed expert matrices and the vocabulary.
                for first in range(0, shape[0], 16):
                    chunk = value[first : first + 16].contiguous().view(torch.uint8).numpy()
                    target.write(memoryview(chunk).cast("B"))

        for layer, kind in enumerate(config.layers_block_type):
            family = LAYER_TYPES[kind]
            prefix = f"llm.model.layers.{layer}."
            plans_by_kind = {
                "mamba": (MAMBA_WEIGHTS, "mamba_prefill"),
                "attention": (ATTENTION_WEIGHTS, "attention_prefill"),
                "router": (ROUTER_WEIGHTS, "router"),
            }
            weights, engine = plans_by_kind[family]
            sections = {}
            for name, key in weights.items():
                sections[name] = f"layer.{layer}.{name}"
                add_weight(sections[name], prefix + key, definitions[engine].inputs[name])
            if family == "router":
                for name, key in EXPERT_WEIGHTS.items():
                    section = f"layer.{layer}.{name}"
                    expert = definitions["expert"].inputs[name]
                    add_weight(
                        section, prefix + key,
                        Input((config.n_routed_experts, *expert.shape)),
                    )
                    sections[name] = section
            layers.append({"kind": family, "weights": sections})
        head = {}
        for name, key in FINAL_WEIGHTS.items():
            head[name] = f"decoder.{name}"
            spec = definitions["head"].inputs["weight" if name == "embedding" else name]
            add_weight(head[name], key, spec)
    return {"layers": layers, "head": head}
