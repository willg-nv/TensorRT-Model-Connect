# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.nemotron35_transcribe.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_pinned_checkpoint_exposes_owned_task():
    metadata = ModelMetadata({"model_type": "nemo_speechlm", "architectures": ["Nemotron3_5TranscribeForConditionalGeneration"]}, {})
    family, support = resolve_family(metadata)
    assert family == "nemotron35_transcribe"
    assert support.default_task == "speech_transcription"
    assert support.default_precision == "bf16"
    other = ModelMetadata({"model_type": "bert", "architectures": ["BertModel"]}, {})
    assert describe(other) is None
