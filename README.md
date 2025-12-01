# Wan2.2 T2V & I2V 推理服务

## 运行配置

### 模型挂载

```bash
# 将模型挂载到以下路径：
/data/models
```

### 拉取代码

```bash
# 克隆仓库
git clone git@e.coding.net:kiwi-remote/build-own-llm/text-or-image-to-video-model.git

# 进入目录
cd text-or-image-to-video-model
```

### 配置依赖

【推荐】基于系统的软件镜像，以 `megatron	0.13.0rc4` 镜像为例：

```bash
# 该镜像需要额外安装以下包
pip install -r req_megatron-0.13.0rc4.txt --break-system-packages
```

【不推荐】基于 uv 管理虚拟环境（需要编译一小时，但更轻量）：

```bash
# 安装依赖
uv sync

# 激活环境
source .venv/bin/activate
```

### 启动服务

单卡启动：

```bash
# 可配置的参数
# save_dir - 生成数据的本地持久化路径，填挂载的共享数据卷（每一个镜像服务的持久化路径应当相同）
# api_host - FastAPI 服务启动地址，填 127.0.0.1 表示仅本地调试，填 0.0.0.0 表示支持公网访问（需配置防火墙）
# api_port - FastAPI 服务启动端口，默认 8000
python src/main.py \
  --convert_model_dtype \
  --save_dir /codespace/generate_results \
  --api_host 127.0.0.1 \
  --api_port 8000
```

分布式启动（2 卡、4 卡、8 卡）：

```bash
# 可配置的参数
# nproc_per_node - 当前使用的显卡数量，暂时只支持 4 或 8
# save_dir - 生成数据的本地持久化路径，填挂载的共享数据卷（每一个镜像服务的持久化路径应当相同）
# api_host - FastAPI 服务启动地址，填 127.0.0.1 表示仅本地调试，填 0.0.0.0 表示支持公网访问（需配置防火墙）
# api_port - FastAPI 服务启动端口，默认 8000
OMP_NUM_THREADS=1 torchrun \
  --t5_fsdp \
  --dit_fsdp \
  --use_sp \
  --nproc_per_node 8 src/main.py \
  --save_dir /codespace/generate_results \
  --api_host 127.0.0.1 \
  --api_port 8000
```

## 接口说明

接口调用前，需要配置服务密钥：

```bash
# 生成视频和状态查询需要鉴权，将 API_KEY 加载到环境变量
export API_KEY=wan-api-key  # 具体的值后期可以修改
```

### 接口 1：文生视频

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "service_type": "t2v",
    "prompt": "a cute dog is running",
    "t2v_size": "704*1280"
  }' | jq
```

字段解释：

- `service_type`：服务类型，可选：`t2v`、`i2v`
- `prompt`：文本提示词，最大长度 512 token
- `t2v_size`：文生视频分辨率，可选：`720*1280`、`1280*720`、`480*832`、`832*480`、`704*1280`、`1280*704`

### 接口 2：图生视频

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "service_type": "i2v",
    "prompt": "the people in the image start smiling",
    "image_url": "https://s2.loli.net/2025/11/21/PS47X3gDIjZtBia.jpg"
  }' | jq
```

### 接口 3：状态查询

响应对应任务的状态：

```bash
curl -X GET "http://127.0.0.1:8000/query/<task_id>" \
  -H "Authorization: Bearer $API_KEY" | jq
```

### 接口 4：健康检查

服务探活：

```bash
curl -X GET "http://127.0.0.1:8000/health" | jq
```

## 推理性能

推理配置：

- 帧率：16
- 分辨率：720p
- 不考虑 I/O 开销

推理时间（秒）：

| H200 数量 | T2V  | I2V  |
| :-------: | :--: | :--: |
|     1     |   150   |      |
|     2     |      |      |
|     4     |      |      |
|     8     |      |      |

## TODO

模型侧：

- [ ] 测试并行的性能（2 卡、4 卡）
- [ ] 考虑优化推理（对齐：林）

  ```python
  if pipe.dit is not None:
    pipe.dit = torch.compile(
        pipe.dit,
        mode="max-autotune",  # 最激进优化
        fullgraph=False,
        dynamic=True,  # 支持动态shape
    )
    print(f"✓ DiT compiled")
  ```

代码侧：

- [ ] 内部 host 是否要始终设置为 127.0.0.1
- [ ] 并发问题
- [ ] 规范状态码，见 [Apifox](https://app.apifox.com/project/7458151) 文档
- [ ] 支持查看图片下载耗时
- [ ] 支持两卡或一卡需要分离 T2V 和 I2V 服务
- [ ] 支持配置图生视频的输出规格
