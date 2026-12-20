"""Native RoboTwin EEF16 layout used by the WSA1.5 RoboTwin dataset."""

import torch


EEF_STATE = "observation.state.endpose"
EEF_ACTION = "observation.action.endpose"
EEF_DIM = 16
EEF_GRIPPERS = (7, 15)
EEF_DELTA_MASK = (True, True, True, False, False, False, False, False) * 2


def eef_shape_meta():
    return {
        group: [{"key": "endpose", "lerobot_key": key, "raw_shape": EEF_DIM, "shape": EEF_DIM}]
        for group, key in (("state", EEF_STATE), ("action", EEF_ACTION))
    }


def read_eef_state(observation):
    endpose = observation["endpose"]
    parts = []
    for side in ("left", "right"):
        pose = torch.as_tensor(endpose[f"{side}_endpose"], dtype=torch.float32)
        if pose.shape != (7,):
            raise ValueError(f"RoboTwin {side} endpose must be xyz+wxyz, got {tuple(pose.shape)}")
        gripper = torch.as_tensor(endpose[f"{side}_gripper"], dtype=torch.float32).reshape(1)
        parts.extend((pose, gripper))
    state = torch.cat(parts)
    if not torch.isfinite(state).all():
        raise ValueError("RoboTwin EEF state must be finite.")
    return state


def decode_eef_chunk(action, state, mode):
    """Convert denormalized model actions to absolute native RoboTwin targets."""
    if mode not in {"abs", "delta"}:
        raise ValueError(f"Unsupported RoboTwin EEF action mode: {mode}")
    if action.ndim != 2 or action.shape[-1] != EEF_DIM or state.shape != (EEF_DIM,):
        raise ValueError("RoboTwin EEF requires action [T,16] and current state [16].")
    result = action.float().clone()
    if mode == "delta":
        anchor = state.to(result)
        for xyz in (slice(0, 3), slice(8, 11)):
            result[:, xyz] += anchor[xyz]
    if not torch.isfinite(result).all():
        raise ValueError("RoboTwin EEF actions must be finite.")
    for slot in (slice(3, 7), slice(11, 15)):
        quaternion = result[:, slot]
        norm = quaternion.norm(dim=-1, keepdim=True)
        if not torch.isfinite(norm).all() or (norm <= 1e-6).any():
            raise ValueError("RoboTwin EEF action contains a degenerate quaternion.")
        result[:, slot] = quaternion / norm
    result[:, EEF_GRIPPERS] = result[:, EEF_GRIPPERS].clamp(0, 1)
    return result
