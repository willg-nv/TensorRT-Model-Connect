# Nemotron 3.5 Transcribe

The family builds NVIDIA Nemotron 3.5 Transcribe 30B-A4B into a TensorRT
speech-transcription bundle for mono or interleaved 16 kHz PCM. The single-GPU
BF16 profile accepts up to 30 seconds of audio per request. Generation uses
greedy decoding.

The acoustic plan computes speaker-conditioned embeddings. The decoder
runs Mamba prefill and recurrent steps, grouped-query attention with per-layer
key and value caches, and shared and routed experts. The runtime reads the
selected expert matrices from the bundle as needed.

The LibriSpeech E2E case compares the native transcript with inference from the
pinned Transformers checkpoint and the dataset transcript.
