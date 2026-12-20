# WSA-Large：RoboTwin Clean 历史 RGB 后训练

## 1. 选定的输入与输出

采用 **4 帧历史 + 1 帧当前观测 + 8 帧未来 RGB 目标**。这里“4 帧历史”不包含当前帧；也可称为“5 帧观测窗口”。

默认相对数据时间步为：

```text
历史：       t-16, t-12, t-8, t-4
当前：       t
未来目标：   t+4, t+8, t+12, t+16, t+20, t+24, t+28, t+32
```

总视频长度为 13，满足 Wan VAE 的 `T = 4k + 1` 结构。5 帧观测窗口压缩为 2 个 latent 时间片；再加 8 帧未来目标，完整视频压缩为 4 个 latent 时间片。单独加入 5 帧历史会得到 14 帧，不能直接沿用当前的完整因果视频编码结构，所以选择 4 帧历史。

| 项目 | 本次设置 |
|---|---|
| 模型 variant | `wsa_large` |
| 图像布局 | 上方头部 `256×320`，下方左右腕各 `128×160` |
| 每个时间点的拼接 RGB | `[3,384,320]`，范围 `[-1,1]` |
| 策略推理图像输入 | `[B,3,5,384,320]`，时间从旧到新 |
| 完整训练 RGB 视频 | `[B,3,13,384,320]` |
| 完整 VAE latent | `[B,48,4,24,20]` |
| 干净观测 latent | `[B,48,2,24,20]` |
| 未来 RGB 像素目标 | `[B,3,8,384,320]` |
| 未来 RGB latent / flow 目标 | `[B,48,2,24,20]` |
| RoboTwin 动作维度 / 当前状态维度 | `14 / 14`，沿用原后训练脚本默认值 |
| `action_horizon` / action chunk | **32** |
| 每轮执行前缀 | 训练配置 `n_action_steps=24`；下文评估命令显式设为 24 |

语言输入、当前 proprio、Future3D 分支及其最后未来帧监督、损失权重、相机布局和动作表示均沿用原流程。本次只借鉴 PrismWAM 使用 RGB 历史的思路，没有加入深度输入或改成其单帧 future RGB 监督。

动作和状态的时间起点没有向历史移动：`action` 仍取数据字段在 `t ... t+31` 的连续 32 项，`proprio` 的第一项仍是 `t`。这是原 WSA 数据读取约定；动作字段是否描述下一时刻命令由原数据决定，没有改成论文的动作索引约定。

## 2. 代码改动

| 文件 | 改动 |
|---|---|
| `src/lerobot/policies/WSA_Large/configuration_wsa_large.py` | dataset/policy 新增 `rgb_history_frames`、`rgb_history_stride`，并校验历史帧数为非负 4 的倍数、间隔为正数；字段写入 checkpoint 配置。 |
| `src/lerobot/policies/WSA_Large/dataset_wsa_large.py` | 仅给 RGB 增加负时间偏移；保留状态/动作窗口与归一化；正确采样 13 帧并保留 padding mask；Future3D 默认仍用 `t+32`。 |
| `src/lerobot/policies/WSA_Large/modeling_wsa_large.py` | 将历史配置传入模型；推理接收完整观测窗口。 |
| `src/lerobot/datasets/factory.py` | 创建数据集时检查 dataset/policy 的历史长度和间隔一致，避免每个 batch 校验产生 GPU 标量同步。 |
| `src/lerobot/policies/WSA_Large/core/models/wan22/wsa_large.py` | 固定整个干净观测 latent 前缀；从 RGB 损失中排除全部观测；扩展动作和 Future3D 读取的观测范围，并阻止观测读取未来目标；适配 action-only 和 joint 推理。 |
| `src/lerobot/policies/WSA_Large/core/models/wan22/wan_video_dit.py` | 全部观测 token 使用零噪声时间，而非只将第一个 latent 时间片设为零。 |
| `launch/wsa_large_finetune_robotwin.sh` | 默认启用 `RGB_HISTORY_FRAMES=4`、`RGB_HISTORY_STRIDE=4`，同时传给 dataset 与 policy。 |
| `evaluation/RoboTwin/inference.py` | 从 checkpoint 自动读取历史配置；每个控制步采集 RGB，维护 17 帧有界缓存，取间隔为 4 的 5 帧观测；每个 episode 清空缓存。 |
| `tests/policies/test_wsa_large_rgb_history.py` | 增加 CPU 回归检查，包括真实 Wan VAE 结构的小模型因果性验证。 |

episode 开始时不足的历史重复本 episode 首帧，沿用 LeRobot 的边界截断；不会跨 episode 读取。未来越界仍沿用原 padding 与损失屏蔽。历史不足不触发“尽量避免 padding”的重新采样。

配置类的默认历史帧数仍为 `0`，因此旧 checkpoint、其他训练脚本保持单帧观测行为。只有 RoboTwin 后训练 launcher 默认启用 4 帧历史；设 `RGB_HISTORY_FRAMES=0` 可恢复原流程。新增配置不增加模型参数或改变权重张量尺寸。

本次历史功能限定 `variant=wsa_large`；`wsa_large_joint` 与历史组合会明确报错，避免使用不匹配的推理路径。RoboTwin 历史评估要求训练的 `global_sample_stride=1`，即当前 launcher 默认设置。

## 3. 服务器准备

先将本次修改同步到服务器的同版本 WSA 项目，再进入现有 WSA Python/CUDA 环境。下文所有命令均在项目根目录执行。

```bash
cd /path/to/WSA
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# 可以指向同时包含 Clean / Random 数据的根目录，launcher 仅选择 Clean。
export ROBOTWIN_ROOT=/data/RoboTwin-LeRobot-v30
export POLICY_INIT_PATH=/models/WSA-Large
export NORMALIZATION_STATS_PATH="$PWD/outputs/robotwin_clean_history/aloha/abs/stats.json"
export TEXT_EMBED_CACHE_DIR="$PWD/outputs/WSA_Large/text_embeds/robotwin_clean"
```

`ROBOTWIN_ROOT` 下可以嵌套多个任务数据集；每个数据集沿用标准 LeRobot V3 的 `meta/info.json`、data/videos，需包含：

```text
observation.images.cam_high
observation.images.cam_left_wrist
observation.images.cam_right_wrist
observation.state
action
```

launcher 只扫描 `aloha-agilex_clean_*` 目录下的 `meta/info.json`，自动排除 `aloha-agilex_randomized_*`。`outputs/repo_ids.txt` 是混合数据清单，可按下面命令生成仅含 Clean 的统计/文本缓存清单；训练仍通过 `ROBOTWIN_ROOT` 扫描实际目录。无须把原数据重新打包成 13 帧样本，历史窗口在读取时构造。

`POLICY_INIT_PATH` 应包含完整预训练策略的 `config.json` 和 `model.safetensors`。同时准备原项目需要的 Wan2.2 VAE、Wan 文本编码器/分词器资产以及 DA3 teacher；训练仍启用原 Future3D 损失。完整策略初始化时设 `SKIP_DIT_LOAD_FROM_PRETRAIN=true`，无需另外生成 ActionDiT/Future3D expert 初始化文件。训练 launcher 默认开启 HF 离线模式，所以先准备好模型缓存；需要在线下载时自行设 `HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0` 并按原项目资产下载流程准备。

### 3.1 发现 Clean 数据集并计算统计

```bash
mkdir -p outputs/robotwin_clean_history

grep -E '/aloha-agilex_clean_[0-9]+/?$' outputs/repo_ids.txt \
  > outputs/robotwin_clean_history/repo_ids.txt

python tools/compute_norm_stats_multi.py \
  --repo_id_file outputs/robotwin_clean_history/repo_ids.txt \
  --action_mode abs \
  --chunk_size 32 \
  --num_workers 8 \
  --output_path "$NORMALIZATION_STATS_PATH"
```

历史只改变 RGB，所以已有的 **相同 Clean 数据、abs 模式、chunk32** 统计可以复用。下文统一采用原后训练脚本默认的 abs 模式；若用 delta，统计、训练 `ACTION_TYPE` 和评估 `ACTION_MODE` 三处须一并改成 delta。

### 3.2 预计算语言 embedding

```bash
python tools/precompute_text_embeds.py \
  --repo-id-file outputs/robotwin_clean_history/repo_ids.txt \
  --text-embedding-cache-dir "$TEXT_EMBED_CACHE_DIR" \
  --device cuda
```

同样数据与 prompt 格式的旧文本缓存可以复用。也可以设 `LOAD_TEXT_ENCODER=true` 直接训练，但会额外占显存。

## 4. 后训练启动

先设置本次实验的固定接口参数：

```bash
export WSA_LARGE_VARIANT=wsa_large
export RGB_HISTORY_FRAMES=4
export RGB_HISTORY_STRIDE=4
export ACTION_HORIZON=32
export NUM_FRAMES=33
export ACTION_VIDEO_FREQ_RATIO=4
export ACTION_DIM=14
export PROPRIO_DIM=14
export ACTION_TYPE=abs
export N_ACTION_STEPS=24
export SKIP_DIT_LOAD_FROM_PRETRAIN=true
export LOAD_TEXT_ENCODER=false
```

**不要将 `NUM_FRAMES` 改成 13。** 它仍表示当前到未来的数据窗口 33 项，并决定 32 项动作监督；13 是增加历史并做 RGB 时间抽样后的视频长度。

建议先做两步单卡检查，确认服务器的真实数据、权重和 CUDA 依赖可用：

```bash
PROC_PER_NODE=1 BATCH_SIZE=1 NUM_WORKERS=0 \
TRAIN_MAX_STEPS=2 WARMUP_STEPS=1 SAVE_FREQ=1 LOG_FREQ=1 \
JOB_NAME=wsa-large-robotwin-clean-history-smoke \
bash launch/wsa_large_finetune_robotwin.sh
```

正式训练沿用原脚本的学习率、损失权重和 5 epochs 设置。以下示例为单节点 8 卡、每卡 batch12：

```bash
PROC_PER_NODE=8 NODE_COUNT=1 BATCH_SIZE=12 NUM_EPOCHS=5 \
JOB_NAME=wsa-large-robotwin-clean-history4 \
bash launch/wsa_large_finetune_robotwin.sh
```

按实际卡数修改 `PROC_PER_NODE`。相比单帧观测版本，训练视频 latent 时间长度由 3 增至 4，显存与计算量会增加；如显存不足先减小 `BATCH_SIZE`，可配合原有 `GRAD_ACCUM_STEPS`。本次没有测量具体显存峰值。

从原生 24 维 checkpoint 采用原脚本的 14 维后训练时，原加载器会跳过尺寸不匹配的动作输入/输出投影和 proprio 投影，其他兼容权重继续加载。这是现有动作维度适配行为，不是历史功能新增的参数重建。

模型保存在 `outputs/WSA_Large/<JOB_NAME>/checkpoints/<step>/pretrained_model/`。其中 `config.json` 应包含：

```json
{
  "variant": "wsa_large",
  "rgb_history_frames": 4,
  "rgb_history_stride": 4,
  "action_horizon": 32
}
```

## 5. RoboTwin 评估

沿用原 RoboTwin 安装与资产准备流程，模拟器应位于 `third_party/RoboTwin`。使用本次训练产出的 checkpoint，而非原始单帧预训练权重：

```bash
export PRETRAINED_CKPT=/path/to/WSA/outputs/WSA_Large/wsa-large-robotwin-clean-history4/checkpoints/STEP/pretrained_model

PRETRAINED_CKPT="$PRETRAINED_CKPT" \
ACTION_MODE=abs TASK_CONFIG=demo_clean \
INFER_HORIZON=24 ACTION_HORIZON_SIZE=32 \
GPU_IDS=0,1,2,3 TASK_COUNT=50 TEST_NUM=100 \
RUN_NAME=clean-history4-eval \
bash evaluation/RoboTwin/eval_wsa_large.sh
```

这里 `INFER_HORIZON=24` 只决定每轮执行前缀，模型始终预测 32 步。Clean 训练后的随机场景泛化评估，将 `TASK_CONFIG=demo_randomized` 并换一个 `RUN_NAME`。如果服务器所用 RoboTwin 版本的 clean 配置名称不同，传入其对应配置名。

评估自动从 checkpoint 读取 4 帧历史与间隔 4；不用设置旧的 `IMAGE_HISTORY_INTERVAL`，它只用于其他策略。历史模式下，即便 shell 的 `SKIP_GET_OBS_WITHIN_REPLAN=true`，Python 评估循环也会强制每个控制步获取观测，以保证时间采样一致。episode 起始补首帧，重规划时从 17 帧缓存中取最后 5 个间隔采样点，不会重复加入当前观测。

普通策略接口仍只返回动作。底层 `infer_joint(num_video_frames=9, ...)` 的参数继续表示原来的当前+未来窗口；历史模型联合生成/解码时返回包含历史前缀的 13 帧列表，去除前 5 帧即可查看 8 帧未来 RGB。

## 6. 验证与边界

```bash
python -m pytest tests/policies/test_wsa_large_rgb_history.py -q
```

测试覆盖 RGB 独立的历史时间戳、action/proprio 时间起点、8 帧未来与最后一帧 Future3D 目标、历史/未来注意力隔离、训练/推理观测掩码一致、零噪声观测前缀、视频损失与 padding、反向传播、32 步动作推理、联合视频解码和 episode 缓存重置。另以真实 Wan2.2 VAE 结构的窄随机权重验证 13→4 latent、5→2 latent 和因果前缀一致。

本地没有服务器的 Clean 数据和完整 GPU 权重，未进行完整 6B CUDA 后训练或 RoboTwin 仿真成功率测试；需先执行上面的服务器 smoke 命令。修改针对本次工作区版本，若服务器代码有额外改动，请先检查补丁冲突后再合并。

## 7. 性能复查与修正

历史版本最初在每个 batch 中附带整数 `rgb_history_frames`，并在 policy forward 前用张量比较和 Python `bool` 校验。Accelerate 搬运 batch 后该整数会成为 CUDA 张量，读取布尔结果会强制主机等待设备。现已移除 batch 中这项静态元数据，将历史长度和间隔的一致性检查移至 `make_dataset()`，在创建数据集时完成。

历史输入本身仍有计算开销：视频由 9 帧变为 13 帧，VAE latent 时间片由 3 变为 4，视频 token 由 360 变为 480。默认 Future3D 432 token、动作 32 token 时，MoT 总序列由 824 变为 944，其注意力矩阵元素数增加约 31.2%；这只是规模变化，不是实测耗时预测。视频读取范围也由 `t...t+32` 扩展至 `t-16...t+32`，可能增加视频解码开销。

本次历史改动没有增加模型参数、DDP collective 或每步梯度同步字节数。额外的观测前缀也没有单独再运行一次训练 VAE 编码；训练仍对完整视频编码一次。若 2 卡和 8 卡都启用相同历史配置，仍需服务器 profiling 才能判断其 1.7s/6s 步耗时差异来自计算、通信还是等待较慢 rank。现有 DA3 的 `perf_counter` 计时没有 CUDA 同步，只能参考，不能直接当作准确 GPU 阶段耗时。
