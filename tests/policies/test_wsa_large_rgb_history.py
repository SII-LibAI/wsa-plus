"""CPU regression checks; load production definitions without GPU/DA3 import side effects."""
from __future__ import annotations

import ast
import builtins
import importlib.util
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
POLICY = Path("src/lerobot/policies/WSA_Large")


def load_definitions(path, names, **extra):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert len(nodes) == len(names)
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            node.decorator_list = []
    namespace = dict(torch=torch, nn=torch.nn, F=F, np=np, deque=deque, Path=Path,
                     rearrange=rearrange, SAMPLE_ACTION_LOSS_MASK="sample_action_loss_mask", **extra)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


core = load_definitions(POLICY / "core/models/wan22/wsa_large.py", {"WSALarge"}, Image=Image)
dit_defs = load_definitions(POLICY / "core/models/wan22/wan_video_dit.py", {"WanVideoDiT", "sinusoidal_embedding_1d"})
data = load_definitions(POLICY / "dataset_wsa_large.py",
                        {"WSALargeBaseLerobotDatasetV3", "WSALargeRobotVideoDatasetV3",
                         "resolve_wsa_large_video_size", "resolve_wsa_large_concat_layout"},
                        Dataset=torch.utils.data.Dataset, DEFAULT_PROMPT="Task: {task}",
                        STANDARD_VIDEO_SIZE_BY_NUM_CAMERAS={3: (384, 320)},
                        STANDARD_CONCAT_LAYOUT_BY_NUM_CAMERAS={3: "robotwin"})
runtime = load_definitions(Path("evaluation/RoboTwin/inference.py"), {"WSALargeRuntimeAdapter"},
                           build_wsa_large_prompt=lambda t: t)
policy_defs = load_definitions(POLICY / "modeling_wsa_large.py", {"WSALargePolicy"},
                               PreTrainedPolicy=torch.nn.Module, WSALargeConfig=object, WSA_LARGE="WSA_Large")


@pytest.mark.parametrize("name", ["rgb_history_frames", "rgb_history_stride"])
def test_history_configuration_mismatch_fails_before_loading_dataset(name):
    class DatasetConfig(SimpleNamespace):
        pass

    factory = load_definitions(Path("src/lerobot/datasets/factory.py"), {"make_dataset"},
                               WSALargeDatasetConfig=DatasetConfig, FastWAMDatasetConfig=type("FastConfig", (), {}))
    settings = dict(rgb_history_frames=4, rgb_history_stride=4)
    cfg = SimpleNamespace(dataset=DatasetConfig(**settings), policy=SimpleNamespace(**settings))
    setattr(cfg.policy, name, 0 if name == "rgb_history_frames" else 1)
    with pytest.raises(ValueError, match=name):
        factory.make_dataset(cfg)


def test_matching_history_configuration_passes_before_dataset_import(monkeypatch):
    class DatasetConfig(SimpleNamespace):
        pass

    class ReachedDatasetImport(Exception):
        pass

    factory = load_definitions(Path("src/lerobot/datasets/factory.py"), {"make_dataset"},
                               WSALargeDatasetConfig=DatasetConfig, FastWAMDatasetConfig=type("FastConfig", (), {}))
    settings = dict(rgb_history_frames=4, rgb_history_stride=4)
    cfg = SimpleNamespace(dataset=DatasetConfig(**settings), policy=SimpleNamespace(**settings))
    original_import = builtins.__import__

    def intercept_import(name, *args, **kwargs):
        if name == "lerobot.policies.WSA_Large.dataset_wsa_large":
            raise ReachedDatasetImport
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", intercept_import)
    with pytest.raises(ReachedDatasetImport):
        factory.make_dataset(cfg)


def test_cached_training_input_does_not_extract_a_device_scalar():
    policy = SimpleNamespace(config=SimpleNamespace(rgb_history_frames=4))
    # A meta tensor has no host-readable value; reading it would require materialization.
    batch = dict(rgb_history_frames=torch.empty(2, device="meta", dtype=torch.long),
                 context=torch.zeros(2, 1, 4), context_mask=torch.ones(2, 1))
    sample = policy_defs.WSALargePolicy._prepare_training_sample(policy, batch)
    assert sample["context"] is batch["context"]


def model(history=4):
    m = core.WSALarge.__new__(core.WSALarge)
    torch.nn.Module.__init__(m)
    m.rgb_history_frames = history
    m.num_observed_latent_frames = 1 + history // 4
    m.device = "cpu"
    m.torch_dtype = torch.float32
    m.proprio_encoder = None
    m.future_3d_view_attention_layout = "full"
    m.future_3d_expert = None
    m.video_expert = SimpleNamespace(fuse_vae_embedding_in_latents=True,
                                    build_video_to_video_mask=lambda **kw: torch.ones(kw["video_seq_len"], kw["video_seq_len"], dtype=torch.bool))
    m.vae = SimpleNamespace(temporal_downsample_factor=4)
    # A causal 4x temporal, 16x spatial encoder with the same tensor contract as Wan.
    m._encode_video_latents = lambda x, **kw: x[:, :, ::4, ::16, ::16]
    return m


def training_sample(history=4):
    t = history + 9
    return dict(video=torch.arange(t).float().view(1, 1, t, 1, 1).expand(1, 3, t, 32, 32),
                action=torch.zeros(1, 32, 14), context=torch.zeros(1, 2, 4),
                context_mask=torch.ones(1, 2, dtype=torch.bool),
                image_is_pad=torch.zeros(1, t, dtype=torch.bool))


@pytest.mark.parametrize("history", [0, 4, 8])
def test_training_and_inference_encode_identical_observed_prefix(history):
    m = model(history)
    sample = training_sample(history)
    inputs = m.build_inputs(sample)
    prefix = m._encode_input_image_latents_tensor(sample["video"][:, :, :history + 1])
    torch.testing.assert_close(prefix, inputs["first_frame_latents"])
    assert inputs["input_latents"].shape[2] - prefix.shape[2] == 2
    assert inputs["action"].shape == (1, 32, 14)


def test_history_checkpoint_rejects_single_image_and_legacy_accepts_it():
    with pytest.raises(ValueError, match="1,3,5"):
        model()._encode_input_image_latents_tensor(torch.zeros(1, 3, 32, 32))
    assert model(0)._encode_input_image_latents_tensor(torch.zeros(1, 3, 32, 32)).shape[2] == 1


def test_observed_and_action_attention_cannot_read_future_rgb():
    m = model()
    m.future_3d_expert = SimpleNamespace(da3_num_views=3)
    mask = m._build_mot_attention_mask(8, 32, 2, torch.device("cpu"), future_3d_seq_len=3)
    assert mask[:4, :4].all()
    assert not mask[:4, 4:].any()  # Both observed latent frames stay independent of targets.
    assert not mask[11:, 4:8].any()
    assert mask[11:, :4].all()
    assert mask[8:11, :4].all()
    assert not mask[8:11, 4:8].any()
    assert mask[4:8, :8].all()


def test_inference_observed_attention_matches_training():
    m = model()
    m.future_3d_expert = SimpleNamespace(da3_num_views=3)
    training = m._build_mot_attention_mask(8, 32, 2, torch.device("cpu"), future_3d_seq_len=3)
    inference = m._build_mot_attention_mask(4, 32, 2, torch.device("cpu"), future_3d_seq_len=3)
    keep = list(range(4)) + list(range(8, 43))
    torch.testing.assert_close(training[keep][:, keep], inference)


@pytest.mark.parametrize("history", [0, 4])
def test_video_padding_mask_excludes_observations_and_masks_episode_end(history):
    m = model(history)
    pads = torch.zeros(1, history + 9, dtype=torch.bool)
    pads[:, :history] = True  # Missing history must not remove supervision of valid future frames.
    pads[:, -4:] = True
    pred = torch.tensor([2., 100.]).view(1, 1, 2, 1, 1)
    loss = m._compute_video_loss_per_sample(pred, torch.zeros_like(pred), pads, False)
    torch.testing.assert_close(loss, torch.tensor([4.]))


def test_rgb_only_history_timestamps_leave_action_and_state_unchanged():
    cls = data.WSALargeBaseLerobotDatasetV3
    adapter = dict(canonical_to_source={"head": "rgb"}, state_keys=["state"],
                   action_keys=["action"], has_action=True)
    times = cls._build_multi_embodiment_delta_timestamps(adapter, 20, 1, 33, 32, 4, 4)
    assert times["rgb"][:5] == [-.8, -.6, -.4, -.2, 0.]
    assert times["state"] == [i / 20 for i in range(33)]
    assert times["action"] == [i / 20 for i in range(32)]


def test_shared_schema_lerobot_v3_requests_history_for_images_only(monkeypatch):
    captured = {}

    def multi_dataset(**kwargs):
        captured.update(kwargs)
        meta = SimpleNamespace(episodes={"dataset_from_index": [0], "dataset_to_index": [100]})
        return SimpleNamespace(_datasets=[SimpleNamespace(meta=meta)])

    ns = data.WSALargeBaseLerobotDatasetV3.__init__.__globals__
    monkeypatch.setitem(ns, "LeRobotDatasetMetadata", lambda **kw: SimpleNamespace(
        root=kw["root"], fps=20, total_episodes=1))
    monkeypatch.setitem(ns, "WSALargeMultiLeRobotDatasetV3", multi_dataset)
    monkeypatch.setattr(data.WSALargeBaseLerobotDatasetV3, "_infer_feature_raw_shapes_from_metadata", lambda *args: None)
    data.WSALargeBaseLerobotDatasetV3(
        ["dataset"], dict(images=[dict(key="cam_high")], state=[dict(key="default")], action=[dict(key="default")]),
        obs_size=33, action_size=32, rgb_history_frames=4, rgb_history_stride=4, val_set_proportion=0)
    timestamps = captured["delta_timestamps"]
    assert timestamps["observation.images.cam_high"][:5] == [-.8, -.6, -.4, -.2, 0.]
    assert len(timestamps["observation.images.cam_high"]) == 37
    assert timestamps["observation.state"] == [i / 20 for i in range(33)]
    assert timestamps["action"] == [i / 20 for i in range(32)]


@pytest.mark.parametrize("history", [0, 4])
def test_dataset_keeps_eight_future_frames_and_last_3d_target(history):
    d = data.WSALargeRobotVideoDatasetV3.__new__(data.WSALargeRobotVideoDatasetV3)
    steps = [-i * 4 for i in range(history, 0, -1)] + list(range(33))
    pixels = torch.tensor(steps).float().view(1, -1, 1, 1, 1).expand(3, -1, 3, 2, 2)
    d.lerobot_dataset = [dict(pixel_values=pixels, image_is_pad=torch.zeros(len(steps), dtype=torch.bool),
                              action=torch.zeros(32, 14), proprio=torch.zeros(33, 14),
                              proprio_is_pad=torch.zeros(33, dtype=torch.bool),
                              action_is_pad=torch.zeros(32, dtype=torch.bool), instruction="task")]
    d.rgb_history_frames = history
    d.max_padding_retry = 0
    d.skip_padding_as_possible = False
    d.video_sample_indices = list(range(history)) + [history + i for i in range(0, 33, 4)]
    d.return_future_3d_images = True
    d.future_3d_target_index = -1
    d.video_size = (384, 320)
    d.standardize_video_size_by_cameras = True
    d.concat_multi_camera = "robotwin"
    d.normalize_transform = lambda x: x
    d.override_instruction = None
    d.text_embedding_cache_dir = None
    # Avoid allocating full-size mosaics; the production _get/sampling path remains unchanged.
    d._concat_camera_views = lambda video, *args: video[0]
    result = d._get(0)
    assert result["video"][0, :, 0, 0].tolist() == list(range(-4 * history, 33, 4))
    assert result["future_3d_images"].eq(32).all()
    assert result["action"].shape == (32, 14)
    assert result["proprio"].shape == (32, 14)
    assert "rgb_history_frames" not in result


def adapter(history=4):
    a = runtime.WSALargeRuntimeAdapter.__new__(runtime.WSALargeRuntimeAdapter)
    a.rgb_history_frames = history
    a.rgb_history_stride = 4
    a._normalize_proprio = lambda x: x.unsqueeze(0)
    a.reset()
    return a


def plan(a):
    return a.build_inputs(head_image=None, left_wrist_image=None, right_wrist_image=None,
                          state=torch.zeros(14), task="task")["input_image"]


def test_runtime_collects_control_steps_not_replanning_steps_and_resets():
    a = adapter()
    for step in range(25):
        a.rgb_history.append(torch.full((3, 2, 2), float(step)))
        if step == 0:
            assert plan(a)[0, 0, :, 0, 0].tolist() == [0.] * 5
        if step == 3:
            assert plan(a)[0, 0, :, 0, 0].tolist() == [0., 0., 0., 0., 3.]
    assert plan(a).shape == (1, 3, 5, 2, 2)
    assert plan(a)[0, 0, :, 0, 0].tolist() == [8., 12., 16., 20., 24.]
    assert len(a.rgb_history) == 17
    a.reset()
    assert not a.rgb_history
    with pytest.raises(RuntimeError, match="current RGB"):
        plan(a)


def test_all_observed_tokens_receive_zero_noise_level():
    cls = dit_defs.WanVideoDiT
    d = cls.__new__(cls)
    torch.nn.Module.__init__(d)
    d.patch_size = (1, 2, 2)
    d.seperated_timestep = True
    d.action_conditioned = False
    d.freq_dim = d.hidden_dim = 4
    d.time_embedding = torch.nn.Identity()
    d.time_projection = lambda x: x.repeat(1, 1, 6)
    d.text_embedding = torch.nn.Identity()
    d.patchify = lambda x, **kw: x[:, :, :, ::2, ::2]
    d.freqs = [torch.ones(20, 2)] * 3
    pre = d.pre_dit(torch.zeros(1, 4, 4, 4, 4), torch.tensor([100.]),
                    torch.zeros(1, 2, 4), fuse_vae_embedding_in_latents=True,
                    num_observed_latent_frames=2)
    zero = dit_defs.sinusoidal_embedding_1d(4, torch.zeros(1))[0]
    torch.testing.assert_close(pre["t"][0, :8], zero.expand(8, -1))
    assert not torch.equal(pre["t"][0, 8], zero)


def test_training_loss_clamps_entire_history_and_keeps_future_loss_gradient():
    m = model()
    sample = training_sample()
    observed = m.build_inputs(sample)["first_frame_latents"]
    captured = {}
    scale = torch.nn.Parameter(torch.tensor(0.5))

    class Video:
        fuse_vae_embedding_in_latents = True
        build_video_to_video_mask = staticmethod(m.video_expert.build_video_to_video_mask)

        def pre_dit(self, x, **kw):
            captured["video"] = x.detach().clone()
            captured["prefix_length"] = kw["num_observed_latent_frames"]
            return dict(tokens=x.permute(0, 2, 1, 3, 4).flatten(2), original=x,
                        freqs=None, t_mod=None, context=None, context_mask=None,
                        meta=dict(tokens_per_frame=1, grid_size=(4, 1, 1)))

        def post_dit(self, x, pre):
            return pre["original"] * scale

    class Action:
        def pre_dit(self, action_tokens, **kw):
            return dict(tokens=action_tokens, freqs=None, t_mod=None, context=None, context_mask=None)

        def post_dit(self, x, pre):
            return x * scale

    class Scheduler:
        sample_training_t = lambda self, batch_size, **kw: torch.ones(batch_size) * .5
        add_noise = lambda self, x, noise, t: x + 100.
        training_target = lambda self, x, noise, t: torch.zeros_like(x)
        training_weight = lambda self, t: torch.ones_like(t)

    m.video_expert = Video()
    m.action_expert = Action()
    m.future_3d_expert = None
    m.train_video_scheduler = m.train_action_scheduler = Scheduler()
    m.mot = lambda embeds_all, **kw: embeds_all
    m.mask_action_dim_padding_loss = False
    m._compute_future_3d_loss = lambda **kw: (torch.tensor(0.), {})
    m.loss_lambda_video = m.loss_lambda_action = 1.
    m.loss_lambda_3d = 0.
    loss, _ = m.training_loss(sample, collect_loss_dict=False)
    torch.testing.assert_close(captured["video"][:, :, :2], observed)
    assert captured["prefix_length"] == 2
    assert captured["video"][:, :, 2:].min() >= 100
    loss.backward()
    assert torch.isfinite(loss) and scale.grad.abs() > 0


def test_robotwin_view_attention_reads_each_views_entire_observed_history():
    m = model()
    m.future_3d_expert = SimpleNamespace(da3_num_views=3)
    m.future_3d_view_attention_layout = "robotwin"
    mask = m._build_mot_attention_mask(24, 32, 6, torch.device("cpu"), 3, (4, 3, 2))
    assert mask[24, :12].nonzero().flatten().tolist() == [0, 1, 2, 3, 6, 7, 8, 9]
    assert mask[25, :12].nonzero().flatten().tolist() == [4, 10]
    assert mask[26, :12].nonzero().flatten().tolist() == [5, 11]
    assert not mask[24:27, 12:24].any()


def test_action_and_joint_inference_keep_chunk32_and_clamp_all_observations():
    m = model()
    m.vae.upsampling_factor = 16
    m.vae.model = SimpleNamespace(z_dim=3)
    m.vae.decode = lambda x, **kw: torch.zeros(1, 3, (x.shape[2] - 1) * 4 + 1, 32, 32)

    class Scheduler:
        def build_inference_schedule(self, **kw):
            return torch.tensor([1.]), torch.tensor([1.])

        def step(self, pred, delta, x):
            return x + 1.

    m.infer_video_scheduler = m.infer_action_scheduler = Scheduler()
    m.action_expert = SimpleNamespace(action_dim=14)
    seen = {}

    def predict_action_noise(**kw):
        seen["observed"] = kw["first_frame_latents"]
        return torch.zeros_like(kw["latents_action"])

    def predict_joint_noise(**kw):
        seen["video"] = kw["latents_video"]
        return torch.zeros_like(kw["latents_video"]), torch.zeros_like(kw["latents_action"])

    m._predict_action_noise = predict_action_noise
    m._predict_joint_noise = predict_joint_noise
    observed = training_sample()["video"][:, :, :5]
    kwargs = dict(prompt=None, input_image=observed, action_horizon=32, seed=1,
                  context=torch.zeros(1, 2, 4), context_mask=torch.ones(1, 2, dtype=torch.bool),
                  num_inference_steps=1)
    assert m.infer_action(**kwargs)["action"].shape == (32, 14)
    assert seen["observed"].shape[2] == 2
    result = m.infer_joint(**kwargs, num_video_frames=9, test_action_with_infer_action=False)
    assert result["action"].shape == (32, 14)
    assert len(result["video"]) == 13
    torch.testing.assert_close(seen["video"][:, :, :2], seen["observed"])


def test_wan22_vae_causal_prefix_and_thirteen_frame_roundtrip():
    path = ROOT / POLICY / "core/models/wan22/wan_video_vae.py"
    spec = importlib.util.spec_from_file_location("wsa_history_test_vae", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        # Use the real Wan2.2 VAE architecture with narrow, random weights for a CPU check.
        vae = module.VideoVAE38_(dim=4, z_dim=4, dec_dim=4, num_res_blocks=1).eval()
        x = torch.randn(1, 3, 13, 32, 32)
        scale = [torch.zeros(4), torch.ones(4)]
        with torch.no_grad():
            full = vae.encode(x, scale)
            observed = vae.encode(x[:, :, :5], scale)
            decoded = vae.decode(full, scale)
        assert full.shape == (1, 4, 4, 2, 2)
        assert observed.shape == (1, 4, 2, 2, 2)
        torch.testing.assert_close(full[:, :, :2], observed, atol=1e-6, rtol=1e-5)
        assert decoded.shape == x.shape
    finally:
        torch.set_num_threads(threads)
