"""Bind the HTTP contract to WSA's existing synchronous inference runtime."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Settings:
    checkpoint: str
    cameras: list[str]
    action_mode: str
    stats_key: str | None = None
    stats_path: str | None = None
    chunk_size: int | None = None
    state_fields: list[str] | None = None
    action_fields: list[str] | None = None
    qwen3_vl_path: str | None = None
    processor_path: str | None = None
    cosmos_path: str | None = None


def stat_dimension(stats, key):
    try:
        values = {name: np.asarray(stats[key][name], dtype=np.float32) for name in ("min", "max", "mean", "std")}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Stats must contain {key} with min, max, mean, and std arrays.") from exc
    mean = values["mean"]
    if mean.ndim != 1 or not mean.size or any(
        value.shape != mean.shape or not np.isfinite(value).all() for value in values.values()
    ):
        raise ValueError(f"Stats for {key} must contain finite one-dimensional arrays of the same length.")
    if (values["std"] < 0).any() or (values["min"] > values["max"]).any():
        raise ValueError(f"Invalid min/max or standard deviation in stats for {key}.")
    return mean.size


def check_axis_names(fields, dimension, key):
    if fields is None:
        return
    if (
        not isinstance(fields, list)
        or len(fields) != dimension
        or any(not isinstance(field, str) or not field.strip() for field in fields)
        or len(set(fields)) != dimension
    ):
        raise ValueError(f"{key} must contain {dimension} unique names in training order.")


def load_backend(settings_path):
    import torch
    from evaluation.Real_Lift2_Example.model_server import (
        CAMERA_ALIASES,
        ServeArgs,
        WSABaseRemotePolicy,
        resolve_ckpt_dir,
        resolve_stats,
    )
    from evaluation.worldarena.wsa_base_adapter import _train_hints
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.names import is_wsa_base
    from lerobot.transforms.constants import get_mask_mapping

    settings = Settings(**json.loads(Path(settings_path).expanduser().read_text(encoding="utf-8")))
    known_cameras = {aliases[0] for aliases in CAMERA_ALIASES.values()}
    if (
        not isinstance(settings.cameras, list)
        or not settings.cameras
        or any(not isinstance(camera, str) or camera not in known_cameras for camera in settings.cameras)
        or len(set(settings.cameras)) != len(settings.cameras)
    ):
        raise ValueError(f"cameras must be a non-empty subset of {sorted(known_cameras)}.")
    if settings.action_mode not in ("abs", "delta"):
        raise ValueError("action_mode must match the checkpoint training mode: abs or delta.")

    checkpoint_dir = resolve_ckpt_dir(settings.checkpoint)
    if not (checkpoint_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {checkpoint_dir}.")
    config = PreTrainedConfig.from_pretrained(checkpoint_dir)
    if not is_wsa_base(config.type):
        raise ValueError(f"Expected a WSA-Base checkpoint, got {config.type!r}.")
    config.validate_features()
    hints = _train_hints(checkpoint_dir)
    training_mode = hints.get("action_mode")
    if training_mode is not None and training_mode.lower() != settings.action_mode:
        raise ValueError(f"action_mode={settings.action_mode!r} differs from training action_mode={training_mode!r}.")
    if hints.get("normalization_mode") not in (None, "mean_std"):
        raise ValueError("This inference runtime requires mean_std training statistics.")

    previous, current, _ = config.image_delta_indices
    if previous > 0 or current != 0:
        raise ValueError("WSA-Base serving requires image conditioning offsets [previous <= 0, 0, future].")
    height, width = hints.get("image_resolution") or config.image_resolution
    if height != width or height <= 0:
        raise ValueError("This inference runtime requires a square training image resolution.")
    chunk_size = config.n_action_steps if settings.chunk_size is None else settings.chunk_size
    if type(chunk_size) is not int or not 1 <= chunk_size <= config.chunk_size:
        raise ValueError(f"chunk_size must be between 1 and {config.chunk_size}.")

    stats_path = Path(settings.stats_path).expanduser() if settings.stats_path else checkpoint_dir / "stats.json"
    stats_key, stats = resolve_stats(stats_path, settings.stats_key)
    state_dim = stat_dimension(stats, "observation.state")
    action_dim = stat_dimension(stats, "action")
    if state_dim > config.max_state_dim or action_dim > min(config.max_action_dim, config.output_features["action"].shape[0]):
        raise ValueError("Stats state or action dimensions exceed the checkpoint dimensions.")
    if settings.action_mode == "delta":
        try:
            mask = get_mask_mapping(stats_key)
        except KeyError as exc:
            raise ValueError(f"Delta actions require a stats_key with a WSA delta mask, got {stats_key!r}.") from exc
        if state_dim != action_dim or mask.numel() != action_dim:
            raise ValueError("Delta actions require matching state, action, and WSA delta-mask dimensions.")
    check_axis_names(settings.state_fields, state_dim, "state_fields")
    check_axis_names(settings.action_fields, action_dim, "action_fields")

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("WSA-Base serving requires a CUDA GPU with BF16 support.")
    policy = WSABaseRemotePolicy(ServeArgs(
        ckpt_path=str(checkpoint_dir),
        stats_path=str(stats_path),
        stats_key=settings.stats_key,
        action_mode=settings.action_mode,
        infer_horizon=chunk_size,
        resize_size=height,
        request_image_height=height,
        request_image_width=width,
        device="cuda",
        load_device="cpu",
        dtype="bfloat16",
        qwen3_vl_pretrained_path=settings.qwen3_vl_path,
        qwen3_vl_processor_path=settings.processor_path or settings.qwen3_vl_path or hints.get("processor_path"),
        cosmos_tokenizer_path_or_name=settings.cosmos_path,
    ))
    policy.processor_fn._ensure_processor()

    def predict(observation):
        return policy.infer(observation)["actions"]

    return predict, {
        "cameras": settings.cameras,
        "frame_offsets": [previous, current] if previous < 0 else [current],
        "state_dim": state_dim,
        "action_dim": action_dim,
        "state_fields": settings.state_fields,
        "action_fields": settings.action_fields,
        "chunk_size": chunk_size,
    }
