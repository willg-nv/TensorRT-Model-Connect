# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the archived Dots1 shard layout before attempting a decoder build."""

import argparse
import json
from pathlib import Path


def resolve_weight_map(directory: Path) -> dict[str, Path]:
    config = json.loads((directory / "config.json").read_text())
    expected = {
        "model_type": "dots1",
        "architectures": ["Dots1ForCausalLM"],
        "hidden_size": 4096,
        "num_hidden_layers": 62,
        "n_routed_experts": 128,
        "num_experts_per_tok": 6,
        "n_shared_experts": 2,
        "first_k_dense_replace": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"unsupported Dots1 Base checkpoint field {field}")
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Dots1 requires a nonempty Safetensors weight map")
    shards = set()
    for name in weights.values():
        if (
            not isinstance(name, str)
            or not name.endswith(".safetensors")
            or name != Path(name).name
            or "\\" in name
        ):
            raise ValueError("Dots1 weight entries must name local Safetensors shards")
        shards.add(name)
    missing = sorted(name for name in shards if not (directory / name).is_file())
    if missing:
        raise FileNotFoundError(
            f"Dots1 checkpoint is missing {len(missing)} of {len(shards)} indexed shards. "
            f"First missing shard: {missing[0]}"
        )
    return {tensor: directory / name for tensor, name in weights.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    args = parser.parse_args()
    try:
        weights = resolve_weight_map(args.checkpoint_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Located {len(set(weights.values()))} indexed shards for {len(weights)} tensors.")


if __name__ == "__main__":
    main()
