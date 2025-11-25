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

### 配置环境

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

```bash
# 第一个 8 表示一个进程的线程数，至少为 8
# 第二个 4 表示当前使用的显卡数量，填 4 或 8
OMP_NUM_THREADS=8 torchrun --nproc_per_node 8 server.py
```

## 接口说明

生成视频和状态查询需要鉴权，将 `API_KEY` 加载到环境变量：

```bash
export API_KEY=wan-api-key  # 具体的值后期可以修改
```

### 接口 1：生成视频

T2V 请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "service_type": "t2v",
    "prompt": "a cute dog is running"
  }' | jq
```

I2V 请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "service_type": "i2v",
    "prompt": "the people in the image start smiling",
    "image_url": "https://s2.loli.net/2025/11/21/PS47X3gDIjZtBia.jpg"
  }' | jq
```

### 接口 2：状态查询

响应对应任务的状态：

```bash
curl -X GET "http://127.0.0.1:8000/query/<task_id>" \
  -H "Authorization: Bearer $API_KEY" | jq
```

### 接口 3：健康检查

服务探活：

```bash
curl -X GET "http://127.0.0.1:8000/health" | jq
```
