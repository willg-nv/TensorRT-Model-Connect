# Dots1 Base checkpoint and router bring-up

The initial checkpoint is `rednote-hilab/dots.llm1.base` at
`da55f63a92cbe602f2d8afc04d24b6383b928d9e`. The checkpoint index references
67 named Safetensors weight shards. Verify the full index inventory before
attempting to build the decoder.

```bash
python examples/models/dots1/checkpoint.py /path/to/checkpoint
python -m pytest -q examples/models/dots1/test_router.py
```

The TensorRT router implements the checkpoint's single-group sigmoid
routing. The learned correction bias selects the experts. The gathered
original probabilities are normalized and scaled by 2.5 before the expert
outputs are combined. The focused GPU test compares expert IDs and routing
weights against the upstream Transformers router using small deterministic
inputs.

Full-checkpoint generation depends on a complete snapshot and integration
of the attention, expert projections, KV cache and native text Task.
