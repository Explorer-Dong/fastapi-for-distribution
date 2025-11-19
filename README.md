# Wan2.2 T2V & I2V 模型推理服务

服务启动于 67 号节点。

## 运行配置

配置代码：

```bash
# 克隆仓库
git clone git@e.coding.net:kiwi-remote/build-own-llm/wan2.2-t2v-i2v.git

# 进入目录
cd wan2.2-t2v-i2v
```

配置环境：

```bash
# 安装依赖
uv sync

# 激活环境
source .venv/bin/activate
```

配置模型：

```bash
# 设置软链接
ln -s /home/zetyun/Wan2.2-Lightning-Server/Wan2.2-T2V-A14B ./Wan2.2-T2V-A14B 
ln -s /home/zetyun/Wan2.2-Lightning-Server/Wan2.2-I2V-A14B ./Wan2.2-I2V-A14B
ln -s /home/zetyun/Wan2.2-Lightning-Server/Wan2.2-Lightning ./Wan2.2-Lightning
```

## 启动服务

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=8 torchrun --nproc_per_node 4 server.py
```

## 接口说明

所有 API 接口遵循统一的响应格式：

```json
{
  "code": 200,
  "message": "描述信息",
  "data": {
    // 具体数据内容
  }
}
```

### 字段说明

| 字段        | 类型          | 说明                |
|-----------|-------------|-------------------|
| `code`    | Integer     | HTTP 状态码          |
| `message` | String      | 操作结果描述信息          |
| `data`    | Object/Null | 返回的数据内容，失败时为 null |

### 状态码说明

| 状态码 | 说明           |
|-----|--------------|
| 200 | 请求成功         |
| 202 | 请求已接受，任务创建成功 |
| 400 | 请求参数错误       |
| 404 | 资源不存在（任务不存在） |
| 422 | 请求参数验证失败     |
| 500 | 服务器内部错误      |

### 任务状态说明

| 状态      | 说明                 |
| --------- | -------------------- |
| `pending` | 任务已创建，等待处理 |
| `running` | 任务正在执行中       |
| `failed`  | 任务执行失败         |
| `success` | 任务执行成功         |

## 接口 1：健康检查

### 请求示例

```bash
curl -X GET "http://127.0.0.1:8000/health" | jq
```

### 响应示例

TODO

## 接口 2：生成视频

提交视频生成任务，支持文本生成视频（T2V）和图片生成视频（I2V）。

请求参数：

| 参数             | 类型     | 必填 | 说明                                    |
|----------------|--------|----|---------------------------------------|
| `service_type` | String | 是  | 服务类型，可选值：`t2v`（文本生成视频）或 `i2v`（图片生成视频） |
| `prompt`       | String | 是  | 生成提示词，描述期望生成的视频内容                     |
| `image_url`    | String | 否  | 图片 URL，当 `service_type` 为 `i2v` 时必填   |

*注：请求中可以包含额外字段，服务会自动忽略不需要的字段。

### 请求示例

T2V：

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "service_type": "t2v",
    "prompt": "一只可爱的松鼠在阳光下的草地上追逐蝴蝶，画面温馨明亮，画面富有动感，符合运动学规律，切镜流畅。"
  }' | jq
```

I2V：

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "service_type": "i2v",
    "prompt": "图片中的人物开始微笑并挥手",
    "image_url": "https://cdn.dwj601.cn/images/beauty.jpg"
  }' | jq
```

### 响应示例

TODO

## 接口 3：状态查询

根据任务 ID 查询视频生成任务的执行状态和结果。

请求参数：

| 参数        | 类型     | 必填 | 说明      |
|-----------|--------|----|---------|
| `task_id` | String | 是  | 任务唯一标识符 |

### 请求示例

```bash
curl -X GET "http://127.0.0.1:8000/query/<task_id>" | jq
```

### 响应示例

TODO

## TODO

- [ ] bug：多请求及时拒绝
- [ ] enhancement：支持 openai 库的请求响应格式
- [ ] enhancement：支持与 s3 进行数据交互
- [ ] normalization：统一路由和响应规范
