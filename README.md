# Wan2.2 T2V & I2V 推理服务

## 运行配置

### 模型挂载

实例化 POD 时进行配置：

```bash
# 请将模型数据卷 big-models 挂载到以下路径：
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
OMP_NUM_THREADS=8 torchrun --nproc_per_node 4 server.py
```

## 接口规范

### 接口 1：健康检查

请求示例：

```bash
curl -X GET "http://127.0.0.1:8000/health" | jq
```

### 接口 2：生成视频

请求参数：

|      参数      |  类型  | 必填 | 说明                                                         |
| :------------: | :----: | :--: | ------------------------------------------------------------ |
| `service_type` | String |  是  | 服务类型，可选值：`t2v`（文本生成视频）或 `i2v`（图片生成视频） |
|    `prompt`    | String |  是  | 生成提示词，描述期望生成的视频内容                           |
|  `image_url`   | String |  否  | 图片 URL，当 `service_type` 为 `i2v` 时必填                  |

T2V 请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "service_type": "t2v",
    "prompt": "一只可爱的松鼠在阳光下的草地上追逐蝴蝶，画面温馨明亮，画面富有动感，符合运动学规律，切镜流畅。"
  }' | jq
```

I2V 请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "service_type": "i2v",
    "prompt": "图片中的人物开始微笑并挥手",
    "image_url": "https://s2.loli.net/2025/11/21/PS47X3gDIjZtBia.jpg"
  }' | jq
```

### 接口 3：状态查询

请求参数：

|   参数    |  类型  | 必填 | 说明           |
| :-------: | :----: | :--: | -------------- |
| `task_id` | String |  是  | 任务唯一标识符 |

请求示例：

```bash
curl -X GET "http://127.0.0.1:8000/query/<task_id>" | jq
```

## TODO

- [ ] enhancement：支持与 s3 进行数据交互
- [ ] enhancement：支持 openai 库的请求响应格式
- [ ] normalization：统一路由、请求和响应参数
