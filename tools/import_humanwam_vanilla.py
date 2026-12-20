#!/usr/bin/env python3
"""Build a WSA-Large initialization checkpoint from HumanWAM-Vanilla weights."""

import argparse
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file


VIDEO_PREFIX = "model.mot.mixtures.video."
ACTION_PREFIX = "model.mot.mixtures.action."
FUTURE_3D_PREFIX = "model.mot.mixtures.future_3d."
PROPRIO_PREFIX = "model.proprio_encoder."
EEF_DIM = 16


def humanwam_weights(payload):
    weights = {
        f"model.mot.{key}": tensor
        for key, tensor in payload["mot"].items()
        if key.startswith(("mixtures.video.", "mixtures.action."))
    }
    weights.update({PROPRIO_PREFIX + key: tensor for key, tensor in payload["proprio_encoder"].items()})
    return weights


def validate_transfer(weights, base_shapes):
    expected = {
        key: tuple(shape)
        for key, shape in base_shapes.items()
        if key.startswith((VIDEO_PREFIX, ACTION_PREFIX, PROPRIO_PREFIX))
    }
    for prefix in (VIDEO_PREFIX, ACTION_PREFIX, PROPRIO_PREFIX, FUTURE_3D_PREFIX):
        if not any(key.startswith(prefix) for key in base_shapes):
            raise ValueError(f"WSA-Large base checkpoint has no keys under {prefix}")

    # Only the dimensions tied to the EEF interface differ from the WSA-Large base.
    eef_axes = {
        ACTION_PREFIX + "action_encoder.weight": 1,
        ACTION_PREFIX + "head.weight": 0,
        ACTION_PREFIX + "head.bias": 0,
        PROPRIO_PREFIX + "weight": 1,
    }
    for key, axis in eef_axes.items():
        if key not in expected:
            raise ValueError(f"WSA-Large base checkpoint is missing {key}")
        shape = list(expected[key])
        shape[axis] = EEF_DIM
        expected[key] = tuple(shape)

    missing = sorted(expected.keys() - weights.keys())
    unexpected = sorted(weights.keys() - expected.keys())
    mismatched = [
        f"{key}: expected {expected[key]}, got {tuple(weights[key].shape)}"
        for key in sorted(expected.keys() & weights.keys())
        if tuple(weights[key].shape) != expected[key]
    ]
    if missing or unexpected or mismatched:
        raise ValueError(
            "HumanWAM-Vanilla and WSA-Large parameter layouts differ. "
            f"Missing ({len(missing)}): {missing[:8]}; unexpected ({len(unexpected)}): {unexpected[:8]}; "
            f"shape mismatches ({len(mismatched)}): {mismatched[:8]}"
        )


def make_config(config):
    if config.get("type") not in {
        "WSA_Large", "wsa_large", "TBot_SA1_Wan", "tbot_sa1_wan", "MagicBot_R0", "magicbot_r0", "magicbot-r0"
    }:
        raise ValueError("The base config.json must be a WSA-Large policy config.")
    config.update(
        type="WSA_Large",
        action_dim=EEF_DIM,
        proprio_dim=EEF_DIM,
        action_horizon=32,
        rgb_history_frames=0,
        future_3d_view_attention_layout="full",
        skip_dit_load_from_pretrain=True,
        native_checkpoint_path=None,
        pretrained_path=None,
        action_stats_path=None,
    )
    if config.get("n_action_steps", 1) > config["action_horizon"]:
        config["n_action_steps"] = config["action_horizon"]
    for key in ("action_dit_config", "video_dit_config"):
        if config.get(key) is not None:
            config[key]["action_dim"] = EEF_DIM
    for group, key in (("input_features", "observation.state"), ("output_features", "action")):
        feature = (config.get(group) or {}).get(key)
        if feature is not None:
            feature["shape"] = [EEF_DIM]
    return config


def convert(source, base, output):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    config = make_config(json.loads((base / "config.json").read_text(encoding="utf-8")))
    payload = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    weights = humanwam_weights(payload)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as handle:
        base_shapes = {key: handle.get_slice(key).get_shape() for key in handle.keys()}
        validate_transfer(weights, base_shapes)
        weights.update({
            key: handle.get_tensor(key) for key in base_shapes if key.startswith(FUTURE_3D_PREFIX)
        })
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "pretrained_model"
            staging.mkdir()
            save_file(
                {key: tensor.contiguous() for key, tensor in weights.items()},
                staging / "model.safetensors",
                metadata={"format": "pt"},
            )
            (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            staging.rename(output)

    for label, prefix in (
        ("HumanWAM Wan", VIDEO_PREFIX),
        ("HumanWAM action", ACTION_PREFIX),
        ("HumanWAM proprio", PROPRIO_PREFIX),
        ("WSA-Large future-3D", FUTURE_3D_PREFIX),
    ):
        shapes = [tensor.shape for key, tensor in weights.items() if key.startswith(prefix)]
        print(f"{label}: {len(shapes)} tensors, {sum(prod(shape) for shape in shapes):,} parameters")
    print(f"WSA-Large initialization checkpoint: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="HumanWAM-Vanilla step_010000.pt")
    parser.add_argument("--wsa-base", required=True, type=Path, help="WSA-Large pretrained model directory")
    parser.add_argument("--output", required=True, type=Path, help="New output model directory")
    args = parser.parse_args()
    convert(args.source, args.wsa_base, args.output.absolute())


if __name__ == "__main__":
    main()
