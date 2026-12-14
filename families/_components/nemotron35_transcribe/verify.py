# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and compare checkpoint-backed Nemotron Transcribe component plans."""

import argparse
import json
from pathlib import Path
import wave

import numpy as np
import torch

from .graphs import AcousticConditioning, MambaPrefill


PIN = "c889ab03f31f12d73b74227bc56f3d3b22ac1fa6"


def read_wave(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (16000, 2, 1):
            raise ValueError("expected a 16 kHz mono PCM16 WAV file")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    if not pcm.size:
        raise ValueError("audio fixture is empty")
    return pcm.astype(np.float32) / 32768


def compile_plan(model, inputs, name, input_names, outputs, folder):
    import tensorrt as trt

    class PlanWriter(trt.IStreamWriter):
        def __init__(self, output):
            super().__init__()
            self.output = output

        def write(self, data):
            return self.output.write(data)

    onnx_path = folder / f"{name}.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            inputs,
            str(onnx_path),
            input_names=input_names,
            output_names=outputs,
            opset_version=18,
            dynamo=False,
            external_data=True,
        )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {name}:\n{errors}")
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 1
    path = folder / f"{name}.plan"
    with path.open("wb") as plan:
        if not builder.build_serialized_network_to_stream(network, config, PlanWriter(plan)):
            raise RuntimeError(f"TensorRT could not serialize {name}")
    return path


def run_plan(path, inputs, outputs):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise RuntimeError(f"TensorRT could not deserialize {path.name}")
    context = engine.create_execution_context()
    buffers = {name: value.contiguous().cuda() for name, value in inputs.items()}
    buffers.update(
        {
            name: torch.empty(value.shape, dtype=value.dtype, device="cuda")
            for name, value in outputs.items()
        }
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, value in buffers.items():
            if not context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(f"TensorRT could not bind {name}")
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError(f"TensorRT could not execute {path.name}")
        stream.synchronize()
    return {name: buffers[name].cpu() for name in outputs}


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.001)
    delta = (actual - expected).numpy()
    return {
        "shape": list(actual.shape),
        "max_abs": float(np.abs(delta).max()),
        "rmse": float(np.sqrt(np.mean(delta**2))),
    }


def reference_acoustics(checkpoint, pcm):
    from transformers import AutoProcessor, Nemotron3_5TranscribeForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    inputs = processor.apply_transcription_request(pcm)
    model, loading = Nemotron3_5TranscribeForConditionalGeneration.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(loading.values()):
        raise RuntimeError(f"checkpoint load failed: {loading}")
    graph = AcousticConditioning(
        model.model.audio_tower.float(), model.model.multi_modal_projector.float()
    ).eval()
    return graph, inputs, model.config


def first_layer(checkpoint, inputs, projected, config):
    from safetensors import safe_open
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHBlock

    audio_slots = inputs["input_ids"] == config.audio_token_id
    acoustic_rows = int(audio_slots.sum())
    if not 0 < acoustic_rows <= projected.shape[1]:
        raise ValueError("audio placeholder count disagrees with acoustic output")
    layer = NemotronHBlock(config.text_config, layer_idx=0).eval()
    prefix = "llm.model.layers.0."
    fp32 = {"mixer.A_log", "mixer.D", "mixer.dt_bias"}
    with safe_open(checkpoint / "model.safetensors", framework="pt") as reader:
        vocabulary = reader.get_slice("llm.model.embed_tokens.weight")
        tokens = inputs["input_ids"].masked_fill(audio_slots, 0)[0].tolist()
        embeddings = {token: vocabulary[token : token + 1][0].float() for token in set(tokens)}
        prompt = torch.stack([embeddings[token] for token in tokens])[None]
        prompt[audio_slots] = projected[0, :acoustic_rows]
        weights = {}
        for name in layer.state_dict():
            source = name.replace("mixer.", "mixer._fp32_params.", 1) if name in fp32 else name
            weights[name] = reader.get_tensor(prefix + source).float()
    layer.load_state_dict(weights, strict=True)
    with torch.inference_mode():
        expected = layer(prompt)[0]
    graph = MambaPrefill(weights, config.text_config, prompt.shape[1]).eval()
    return graph, prompt[0], expected, acoustic_rows


def verify(checkpoint, audio_path, output):
    if checkpoint.name != PIN:
        raise ValueError(f"expected checkpoint directory named {PIN}")
    torch.set_num_threads(8)
    samples = read_wave(audio_path)
    acoustic, processed, config = reference_acoustics(checkpoint, samples)
    acoustic_inputs = {
        "features": processed["input_features"].float(),
        "feature_mask": processed["input_features_mask"],
    }
    with torch.inference_mode():
        projected, speakers = acoustic(*acoustic_inputs.values())
    acoustic_outputs = {"audio_embeddings": projected, "speaker_logits": speakers}
    acoustic_plan = compile_plan(
        acoustic,
        tuple(acoustic_inputs.values()),
        "acoustic",
        list(acoustic_inputs),
        list(acoustic_outputs),
        output,
    )
    del acoustic
    native = run_plan(acoustic_plan, acoustic_inputs, acoustic_outputs)
    comparisons = {name: compare(value, acoustic_outputs[name]) for name, value in native.items()}

    prefill, prompt, expected, rows = first_layer(
        checkpoint, processed, native["audio_embeddings"], config
    )
    prefill_plan = compile_plan(prefill, (prompt,), "prefill", ["hidden"], ["output"], output)
    prefill_result = run_plan(prefill_plan, {"hidden": prompt}, {"output": expected})["output"]
    comparisons["first_decoder_layer"] = compare(prefill_result, expected)
    evidence = {
        "checkpoint": PIN,
        "audio_duration_seconds": len(samples) / 16000,
        "prompt_rows": int(prompt.shape[0]),
        "audio_rows": rows,
        "time_step_min": config.text_config.time_step_min,
        "comparison": comparisons,
    }
    (output / "result.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    verify(args.checkpoint, args.wav, args.output)
