# WSA-Base 远程推理 API

调用方拿到服务的 **HTTPS 基础 URL** 和 **API Token** 后，提交一组同步的相机图像、当前机器人状态和任务指令。服务返回 `Action_Chunk`，即按时间从近到远排列的二维绝对动作数组。

## 调用方使用清单

1. 向部署方领取 `WSA_URL`、`WSA_API_TOKEN`、对应的机器人及任务说明。将 Token 放在环境变量或密钥管理器中。
2. 请求 `GET /v1/metadata`，核对 `cameras`、`frame_offsets`、`state_dim`、`action_dim`、`chunk_size`，以及部署方给出的各维顺序和单位。元数据包含 `state_fields` 和 `action_fields` 时，以其顺序排列数组。
3. 采集 `frame_offsets=0` 的同步观测。按相机名组织图片，按 `frame_offsets` 顺序提供每台相机的帧，按训练顺序组织同一时刻的状态。
4. 调用 `POST /v1/infer`。校验 `Action_Chunk` 的行数和列数，按部署方提供的时序和动作定义消费结果。

### 接口

| 方法与路径 | 鉴权 | 默认响应 |
| --- | --- | --- |
| `GET /healthz` | 公开 | `{"status":"ready"}` |
| `GET /v1/metadata` | Bearer Token | 当前服务的输入输出契约 |
| `POST /v1/infer` | Bearer Token | `{"Action_Chunk":[[...],[...]]}` |

鉴权端点要求 `Authorization: Bearer <token>`。推理请求使用 `Content-Type: application/json`，且包含以下三个字段。

| 字段 | 格式 |
| --- | --- |
| `prompt` | 非空任务指令，最多 2,048 个字符。模型仍按 checkpoint 的 tokenizer token 上限截断。 |
| `state` | 长度为 `state_dim` 的一维有限数值数组，填写训练定义下的原始状态值。 |
| `images` | 各相机名对应一个帧数组，每帧为单张 RGB JPEG 或 PNG 的标准 Base64 字符串，直接填写编码文本。 |

`frame_offsets` 的单位是训练所用的观测步。`[0]` 表示每台相机提交当前一帧，模型端会将该帧放入两个条件槽。`[-15, 0]` 表示先提交 15 个观测步前的历史帧，再提交当前帧。相同时间偏移的各相机帧应来自同一时刻。同一相机在单次请求内的各帧应具有相同宽高。单张图片最多 2 MiB 和 2,097,152 像素，整个 JSON 请求最多 16 MiB。

`Action_Chunk` 的形状为 `[chunk_size, action_dim]`，每行是一个动作时刻，第一行为最早的预测动作。服务端根据 checkpoint 的训练统计执行状态归一化和动作反归一化。对于 delta checkpoint，按训练的 delta mask 加回当前状态，输出绝对动作。夹爪列保留 checkpoint 本身的连续输出，坐标系、单位和夹爪定义由部署方按机器人配置提供。

### Python 命令行示例

客户端只需要 Python 3.10 或以上。可单独分发 `client.py`，以下命令从包含 `wsa_base_api` 的目录执行。

```bash
export WSA_URL='https://wsa.example.com'
read -rsp 'WSA API token: ' WSA_API_TOKEN; echo
export WSA_API_TOKEN

python wsa_base_api/client.py health
python wsa_base_api/client.py metadata
```

将下面的请求文件保存为 `observation.json`。这份示例对应三路相机、14 维 RoboTwin 状态和 `frame_offsets=[0]`。用同一时刻的实际状态和图片替换示例值。如果元数据要求 `[-15, 0]`，每路相机数组改为 `["历史图片路径", "当前图片路径"]`。本地路径以 `observation.json` 所在目录为基准。

```json
{
  "prompt": "Pick up the red block and place it in the tray.",
  "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "images": {
    "cam_high": ["frames/high.jpg"],
    "cam_left_wrist": ["frames/left.jpg"],
    "cam_right_wrist": ["frames/right.jpg"]
  }
}
```

```bash
python wsa_base_api/client.py infer observation.json > result.json
```

程序内调用可以复用同一个客户端。

```python
import os
from wsa_base_api.client import call, prepare_request

payload = prepare_request("observation.json")
result = call(os.environ["WSA_URL"], os.environ["WSA_API_TOKEN"], "/v1/infer", payload)
action_chunk = result["Action_Chunk"]
```

### cURL 示例

`prepare` 将本地图片转换成 API 所需的 Base64 JSON。也可以由其他语言直接生成相同结构的请求。

```bash
curl --fail-with-body -sS "$WSA_URL/v1/metadata" \
  -H "Authorization: Bearer $WSA_API_TOKEN"

python wsa_base_api/client.py prepare observation.json > request.json
curl --fail-with-body -sS --max-time 120 "$WSA_URL/v1/infer" \
  -H "Authorization: Bearer $WSA_API_TOKEN" \
  -H 'Content-Type: application/json' \
  --data-binary @request.json > result.json
```

### 错误处理

API 错误使用 `{"error":{"code":"...","message":"..."}}`。网关自身产生的错误可能采用网关格式。

| HTTP | 处理方式 |
| --- | --- |
| `400` | 根据消息修正 JSON、状态维数、相机键或图像格式。 |
| `401` | 检查 Bearer Token 是否有效且完整。 |
| `404` / `405` | 检查 URL 路径和 HTTP 方法。 |
| `413` | 压缩或缩放图片，然后重新提交。 |
| `415` | 设置 `Content-Type: application/json`。 |
| `429` | GPU 当前忙。参考 `Retry-After`，在下一次推理前采集仍适用于当前状态的观测。 |
| `500` | 推理失败。通知部署方检查服务日志、模型文件和 GPU 状态。 |
| `502` / `504` | 检查 `/healthz`，请部署方检查反向代理连接或超时。 |

## 4090 部署清单

### 1. 准备环境与模型文件

- [ ] 使用 Linux RTX 4090 服务器。确认 `nvidia-smi` 可见目标 GPU，磁盘和内存足够存放并加载 checkpoint、Qwen3-VL 及 Cosmos。
- [ ] 准备 WSA 源码目录 `/srv/wsa/WSA`。本接入基于该仓库包含 `evaluation/Real_Lift2_Example/model_server.py` 和 `evaluation/worldarena/wsa_base_adapter.py` 的版本，按 WSA 提交 `126809d843e7` 的接口实现。将包含 `wsa_base_api` 的 WSA 仓库同步到服务器的该目录。
- [ ] 安装 WSA 参考环境的依赖并应用 Qwen3-VL Transformers 补丁。已有同版本 WSA 环境的服务器可直接安装本服务的 `requirements.txt`，再从设置 `WSA_TRANSFORMERS_DIR` 的命令开始执行。

```bash
cd /srv/wsa/WSA
conda create -y -n wsa python=3.10
conda activate wsa
conda install -y -c conda-forge ffmpeg=7.1.1 svt-av1
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . -r wsa_base_api/requirements.txt \
  'transformers==4.57.1' scipy mediapy loguru omegaconf h5py rich tyro
WSA_TRANSFORMERS_DIR="$(python -c 'import pathlib, transformers; print(pathlib.Path(transformers.__file__).parent)')"
test -d "$WSA_TRANSFORMERS_DIR" && cp -r src/lerobot/policies/WSA_Base/transformers_replace/models "$WSA_TRANSFORMERS_DIR/"
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
```

- [ ] 准备适用于目标任务和机器人本体的 WSA-Base checkpoint。checkpoint 目录需包含 `config.json`、`model.safetensors`，同目录存放 `stats.json` 或在配置中提供 `stats_path`。保留训练导出的 `train_config.json` 供接口核对动作模式和归一化方式。RoboTwin 示例面向在 RoboTwin 上微调过的模型。通用预训练权重的下游任务表现需单独验收。
- [ ] 准备 Qwen3-VL 权重与 processor 文件，以及 Cosmos 目录中的 `encoder.jit`、`decoder.jit`。离线服务器可预先同步完整模型文件，使用绝对路径配置。

### 2. 核对并填写部署配置

将 [robotwin.example.json](robotwin.example.json) 复制为私有部署配置，例如 `/srv/wsa/robotwin.json`，并填写实际路径。

| 配置 | 说明 |
| --- | --- |
| `checkpoint` | 必填。本地 `pretrained_model` 目录或含该子目录的 checkpoint step 目录。 |
| `cameras` | 必填。填写训练所需的相机，从 `cam_high`、`cam_left_wrist`、`cam_right_wrist` 中选择。 |
| `action_mode` | 必填。用训练配方中的 `abs` 或 `delta`。delta 要求状态与动作使用匹配的维度和顺序。 |
| `stats_key` / `stats_path` | 选择训练时使用的 stats 分组和实际文件。示例使用 `aloha`。delta 模式下分组名用于查找 WSA 的 delta mask。 |
| `chunk_size` | 可选。默认取 checkpoint 的 `n_action_steps`，也可设为 `1` 至 checkpoint 的 `chunk_size`。 |
| `state_fields` / `action_fields` | 可选。填写各维在训练时的名称和顺序，长度分别与 stats 的状态和动作维数相同。向调用方提供每一维的单位和动作时序。 |
| `qwen3_vl_path` / `processor_path` / `cosmos_path` | 迁移机器时可用绝对路径覆盖 checkpoint 记录的依赖。processor 与 Qwen3-VL 在同一路径时填写 `qwen3_vl_path` 即可。 |

当前服务使用 WSA 同步推理的 `mean_std` 预处理。训练统计中的 `observation.state` 和 `action` 各需包含一维 `min`、`max`、`mean`、`std` 数组。服务采用单 GPU、单模型进程及 BF16 推理，提供训练图像为方形、条件帧偏移符合 `[历史或当前, 当前, 未来]` 的 WSA-Base checkpoint 接入。机器人和 stats 配置固定在当前服务实例内。

### 3. 生成 Token 并启动本机服务

```bash
cd /srv/wsa/WSA
umask 077
if [[ ! -s /srv/wsa/api-token ]]; then
  python -c 'import secrets; print(secrets.token_urlsafe(32))' > /srv/wsa/api-token
fi
export WSA_API_TOKEN="$(cat /srv/wsa/api-token)"
export WSA_API_SETTINGS=/srv/wsa/robotwin.json
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="/srv/wsa/WSA/src:/srv/wsa/WSA${PYTHONPATH:+:$PYTHONPATH}"

python -m gunicorn 'wsa_base_api.server:create_app()' \
  --bind 127.0.0.1:8000 --workers 1 --worker-class gthread --threads 4 --timeout 300
```

生产环境用进程管理器持久化上述启动命令和环境。每个服务保留一个 worker，由多个 HTTP 线程处理健康检查、元数据和忙碌响应。启动需要加载模型和 processor。探活成功后，用实际样本做一次预热，并检查 GPU 显存和首个请求耗时。

### 4. 配置 HTTPS 并验收

将有证书的 HTTPS 域名反代到本机 Gunicorn。示例使用 Nginx，替换域名与证书文件路径后加载配置。

```nginx
server {
    listen 443 ssl;
    server_name wsa.example.com;
    ssl_certificate /path/to/fullchain.pem;
    ssl_certificate_key /path/to/privkey.pem;
    client_max_body_size 16m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header Authorization $http_authorization;
        proxy_request_buffering on;
        proxy_read_timeout 120s;
    }
}
```

- [ ] 先用 `http://127.0.0.1:8000/healthz` 检查本机，再使用对外 URL 重复检查。
- [ ] 对外请求 `/v1/metadata`，确认缺失或错误 Token 返回 `401`，正确 Token 返回已配置的相机、帧偏移、状态及动作维数。
- [ ] 使用目标任务的一组真实 RGB 图像和原始状态完成远程推理，检查 `Action_Chunk` 的形状、数值有限性、各维单位、夹爪列和绝对动作语义。需要核对本地结果时，对 HTTP 与本地 WSA 推理使用相同样本、模型设置和随机种子。
- [ ] 按真实调用频率测首次响应及稳定延迟，检查单卡峰值显存和并发时的 `429`。根据验收结果配套设置客户端和网关超时。
- [ ] 通过授权渠道共享基础 URL、Token 和目标本体的契约。轮换 Token 时更新私密配置并重启单 GPU 服务。

### 本地接口测试

安装 Flask、NumPy 和 Pillow 后可运行接口测试。测试使用替身预测函数，验证鉴权、图像解码、客户端和响应格式。

```bash
python -m unittest discover -s wsa_base_api/tests -v
```
