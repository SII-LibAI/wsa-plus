import pytest
import torch

from lerobot.utils.robotwin_eef import EEF_DELTA_MASK, decode_eef_chunk, read_eef_state


def test_robotwin_eef_delta_round_trip():
    state = read_eef_state({"endpose": {
        "left_endpose": [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
        "right_endpose": [0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0],
        "left_gripper": 0.2,
        "right_gripper": 0.8,
    }})
    target = torch.tensor([[0.2, 0.1, 0.4, 0.0, 1.0, 0.0, 0.0, 0.7,
                            0.3, 0.6, 0.8, 0.0, 0.0, 1.0, 0.0, 0.3]])
    delta = target - torch.where(torch.tensor(EEF_DELTA_MASK), state, 0)

    torch.testing.assert_close(decode_eef_chunk(delta, state, "delta"), target)
    torch.testing.assert_close(decode_eef_chunk(target, state, "abs"), target)


def test_robotwin_eef_normalizes_pose_and_clamps_grippers():
    action = torch.zeros(1, 16)
    action[0, 3], action[0, 12] = 2.0, 3.0
    action[0, 7], action[0, 15] = -0.3, 1.3
    result = decode_eef_chunk(action, torch.zeros(16), "abs")
    assert result[0, [3, 12, 7, 15]].tolist() == [1.0, 1.0, 0.0, 1.0]

    action[0, 3] = 0
    with pytest.raises(ValueError, match="degenerate quaternion"):
        decode_eef_chunk(action, torch.zeros(16), "abs")
