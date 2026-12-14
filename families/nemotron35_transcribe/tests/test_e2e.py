# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an exact official-checkpoint transcript through the native SDK path."""

import json
import os
import re
import subprocess
import wave
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/nemotron35-transcribe.json").read_text())
FAMILY = MANIFEST["family"]


def selections(config, option):
    return {item.strip() for raw in config.getoption(option) for item in raw.split(",") if item.strip()}


def selected(config, case):
    cases = selections(config, "--e2e-testcase")
    families = selections(config, "--e2e-model")
    path = config.getoption("--e2e-models-file")
    if path:
        families.update(line.strip() for line in Path(path).read_text().splitlines() if line.strip())
    return case in cases or (not cases and bool({FAMILY, MANIFEST["name"]} & families))


def words(text):
    return re.findall(r"\b[\w']+\b", text.casefold())


@pytest.mark.e2e
@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, case_name, tmp_path):
    if not selected(pytestconfig, case_name):
        pytest.skip("select the Nemotron transcription E2E explicitly")
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from tensorrt_model_connect.build import BuildRequest, build
    from transformers import AutoProcessor, Nemotron3_5TranscribeForConditionalGeneration

    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    checkpoint_dir = os.environ.get("TRTMC_NEMOTRON35_TRANSCRIBE_MODEL_DIR")
    checkpoint = Path(checkpoint_dir or snapshot_download(
        MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
    ))
    assert checkpoint.name == MANIFEST["hf_revision"]
    audio = ROOT / case["test_input_audio"]
    transcript = (ROOT / case["transcript"]).read_text().strip()
    limit = case["max_new_tokens"]
    bundle = tmp_path / MANIFEST["bundle"]
    record_evidence("inputs", {
        "checkpoint": MANIFEST["hf_id"], "revision": checkpoint.name, "audio": audio,
        "max_new_tokens": limit, "dataset_transcript": transcript,
    })
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=checkpoint, output_path=bundle, family=FAMILY, task=MANIFEST["task"],
            precision=MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
        ))
    with evidence_stage("native"):
        command = [
            os.environ["TRTMC_BINARY"], "transcribe", str(bundle), "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"], "--input", str(audio),
            "--set", f"max_new_tokens={limit}",
        ]
        record_evidence("commands", {"argv": command})
        completed = subprocess.run(command, capture_output=True, check=True, text=True, timeout=3600)
        native = json.loads(next(line for line in completed.stdout.splitlines() if line.startswith("{")))
        record_evidence("native", {"transcript": native["text"], "token_ids": native["token_ids"]})
        assert 0 < len(native["token_ids"]) < limit

    with evidence_stage("reference"):
        with wave.open(str(audio), "rb") as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        torch.set_num_threads(8)
        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        inputs = processor.apply_transcription_request(samples)
        model, loading = Nemotron3_5TranscribeForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
            attn_implementation="eager", output_loading_info=True,
        )
        assert not any(loading.values()), loading
        model.eval()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=limit)
        ids = output[0, inputs["input_ids"].shape[-1]:].tolist()
        assert ids and ids[-1] in model.generation_config.eos_token_id
        raw = processor.tokenizer.decode(ids, skip_special_tokens=False)
        expected = " ".join(turn["Content"] for turn in processor.extract_speaker_dict(raw))
        record_evidence("reference", {"transcript": expected, "token_ids": ids})

    with evidence_stage("compare"):
        record_evidence("reference_comparison", {
            "oracle": "exact case-folded words against both the pinned reference and LibriSpeech",
            "native_words": len(words(native["text"])), "reference_words": len(words(expected)),
        })
        assert words(expected) == words(transcript)
        assert words(native["text"]) == words(expected)
