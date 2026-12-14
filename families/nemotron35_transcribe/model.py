# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the checkpoint-owned speech-transcription bundle."""

import json
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .decoder import FP32, Input, Plan, build_plans, compile_plan, write_weights

TASK = "speech_transcription"
MAX_AUDIO_SECONDS = 30
DEFAULT_SEQUENCE_ROWS = 768
DEFAULT_GENERATION_TOKENS = 200


class AcousticGraph(torch.nn.Module):
    def __init__(self, tower, projector):
        super().__init__()
        self.tower = tower
        self.projector = projector

    def forward(self, features, padding_mask):
        output = self.tower(input_features=features, input_features_mask=padding_mask == 0)
        return self.projector(output.last_hidden_state).to(torch.bfloat16)


def processor_contract(checkpoint, processor, config):
    tokenizer = processor.tokenizer
    sample_rate = processor.feature_extractor.sampling_rate
    dummy = processor.apply_transcription_request(np.zeros(sample_rate, dtype=np.float32))
    ids = dummy["input_ids"][0].tolist()
    audio_positions = [i for i, token in enumerate(ids) if token == config.audio_token_id]
    if not audio_positions:
        raise ValueError("the checkpoint prompt must contain an audio span")
    first, last = audio_positions[0], audio_positions[-1] + 1
    if audio_positions != list(range(first, last)):
        raise ValueError("the checkpoint prompt must contain one contiguous audio span")
    eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else eos

    frontend = processor.feature_extractor
    filter_dtype = getattr(torch, frontend.mel_filters_dtype)
    filters = frontend.mel_filters.to(filter_dtype).float().T.contiguous()
    window = torch.hann_window(frontend.win_length, periodic=False).to(filter_dtype).float()
    window = torch.nn.functional.pad(
        window, ((frontend.n_fft - frontend.win_length) // 2, (frontend.n_fft - frontend.win_length + 1) // 2)
    )
    geometry = {
        "sample_rate": sample_rate,
        "n_fft": frontend.n_fft,
        "hop_length": frontend.hop_length,
        "preemphasis": frontend.preemphasis,
        "mel_bins": frontend.feature_size,
        "subsampling_factor": config.audio_config.subsampling_factor,
    }
    max_samples = MAX_AUDIO_SECONDS * sample_rate
    multiple = geometry["subsampling_factor"]
    geometry["max_samples"] = max_samples
    geometry["audio_frames"] = math.ceil((max_samples // frontend.hop_length) / multiple) * multiple
    model_vocab = config.text_config.vocab_size
    for token in ids[:first] + ids[last:] + eos:
        if not 0 <= token < model_vocab:
            raise ValueError("prompt or EOS token exceeds the checkpoint vocabulary")
    return (
        {"prefix": ids[:first], "suffix": ids[last:], "eos": eos, **geometry},
        filters.numpy().astype("<f4", copy=False).tobytes(),
        window.numpy().astype("<f4", copy=False).tobytes(),
        build_decode_table(checkpoint, tokenizer, model_vocab),
    )


def build_decode_table(checkpoint, tokenizer, vocab_size):
    tokenizer_json = json.loads((checkpoint / "tokenizer.json").read_text())
    if tokenizer_json["decoder"]["type"] != "ByteLevel":
        raise ValueError("unsupported Nemotron tokenizer decoder")
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    present = set(visible)
    hidden = [value for value in range(256) if value not in present]
    byte_map = {chr(byte): byte for byte in visible}
    byte_map.update({chr(256 + i): byte for i, byte in enumerate(hidden)})
    special = set(tokenizer.all_special_ids)
    added = {record["id"]: record for record in tokenizer_json["added_tokens"]}
    table = bytearray()
    for index in range(vocab_size):
        if index in special:
            content = b""
        elif index in added:
            content = added[index]["content"].encode("utf-8")
        else:
            token = tokenizer.convert_ids_to_tokens(index)
            if token is None or any(char not in byte_map for char in token):
                raise ValueError(f"invalid byte-level tokenizer entry {index}")
            content = bytes(byte_map[char] for char in token)
        table.extend(struct.pack("<I", len(content)))
        table.extend(content)
    return memoryview(table)


def write_acoustic_plan(checkpoint, contract, writer, *, verbose=False):
    from transformers import Nemotron3_5TranscribeForConditionalGeneration

    reference, loading = Nemotron3_5TranscribeForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation="eager", output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(f"checkpoint weights did not match the transcribe architecture: {loading}")
    tower = reference.model.audio_tower.float()
    projection = reference.model.multi_modal_projector.float()
    del reference
    plan = Plan(
        AcousticGraph(tower, projection),
        {
            "features": Input((1, contract["audio_frames"], contract["mel_bins"]), FP32),
            "attention_mask": Input((1, contract["audio_frames"]), torch.int32),
        },
        ("audio_embedding",),
    )
    with TemporaryDirectory(prefix="trtmc-transcribe-acoustic-") as directory, writer.open_section(
        "audio.plan"
    ) as section:
        compile_plan(plan, section, directory, verbose=verbose)


def build(request, writer):
    from transformers import AutoConfig, AutoProcessor

    if request.task != TASK or request.backend != "trt" or request.precision != "bf16":
        raise ValueError("Nemotron 3.5 Transcribe requires speech_transcription, trt and bf16")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("Nemotron 3.5 Transcribe supports batch one on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers or request.dynamic_kv_cache:
        raise ValueError("unsupported Nemotron 3.5 Transcribe build options")
    if any(value is not None for value in (
        request.image_height, request.image_width, request.video_num_frames, request.mtp_seq_len
    )):
        raise ValueError("unsupported Nemotron 3.5 Transcribe input or draft options")

    checkpoint = Path(request.model_dir)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if config.model_type != "nemo_speechlm" or config.architectures != [
        "Nemotron3_5TranscribeForConditionalGeneration"
    ]:
        raise ValueError("checkpoint is not Nemotron 3.5 Transcribe")
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    contract, mel, window, decode = processor_contract(checkpoint, processor, config)
    text = config.text_config
    rows = request.max_sequence_length or DEFAULT_SEQUENCE_ROWS
    audio_rows = contract["audio_frames"] // contract["subsampling_factor"]
    if not audio_rows + len(contract["prefix"]) + len(contract["suffix"]) < rows <= 2048:
        raise ValueError("sequence capacity must hold a 30-second prompt and a generated token, at most 2048 rows")
    writer.set_header(family="nemotron35_transcribe", task=TASK, backend=request.backend)
    write_acoustic_plan(checkpoint, contract, writer, verbose=request.verbose)
    build_plans(text, rows, writer, verbose=request.verbose)
    weights = write_weights(checkpoint / "model.safetensors", text, writer)
    writer.add_bytes("mel.bin", mel)
    writer.add_bytes("window.bin", window)
    writer.add_bytes("decode.bin", decode)
    writer.add_json("runtime.json", {
        **contract, **weights,
        "rows": rows,
        "tokens": DEFAULT_GENERATION_TOKENS,
        "hidden_size": text.hidden_size,
        "experts": text.n_routed_experts,
        "topk": text.num_experts_per_tok,
        "expert_width": text.moe_intermediate_size,
        "vocab_size": text.vocab_size,
    })
