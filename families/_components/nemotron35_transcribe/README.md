# Nemotron 3.5 Transcribe acoustic conditioning and Mamba prefill

The acoustic graph computes speaker-conditioned audio embeddings and
diarization logits. The first decoder-layer graph applies causal depthwise
convolution, a selective scan with the checkpoint's time-step floor, and a
gated normalization before projecting back to the language model width.

Use the pinned checkpoint with Transformers 5.22.2, librosa 0.11, and a
local TensorRT environment. Supply a mono 16 kHz PCM16 WAV recording.

```bash
python -m families._components.nemotron35_transcribe.verify \
  --checkpoint /path/to/c889ab03f31f12d73b74227bc56f3d3b22ac1fa6 \
  --wav /path/to/16khz-speech.wav --output /path/to/local-results
```

The command builds both plans, compares the acoustic tensors with the upstream
audio tower, and checks the Mamba layer using the resulting native audio
embeddings. The plans use the supplied recording's feature and prompt lengths.
Full native transcription also requires the remaining decoder layers and
autoregressive generation.
