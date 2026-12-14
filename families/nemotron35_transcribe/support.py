# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Speech-transcription support for the Nemotron 3.5 Transcribe architecture."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    architectures=("Nemotron3_5TranscribeForConditionalGeneration",),
    tasks=("speech_transcription",),
    default_task="speech_transcription",
    default_precision="bf16",
)
