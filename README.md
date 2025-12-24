# Wan2.2-Lightning 推理服务

> 分离 FastAPI 和 torchrun，参考 AMD 的实现方案：[A Simple Design for Serving Video Generation Models with Distributed Inference](https://rocm.blogs.amd.com/artificial-intelligence/serving-videogen-v1/README.html)

## 环境配置

TODO

## 服务启动

### Redis

```bash
# install redis
apt update && apt install redis-server -y

# start redis server
redis-server redis.conf
```

### FastAPI

```bash
fastapi dev src/server.py
```

### torchrun

```bash
OMP_NUM_THREADS=1 torchrun \
  --nproc_per_node 8 src/inference.py \
  --t5_fsdp \
  --dit_fsdp \
  --use_sp
```

## 接口说明

TODO

## 服务性能

视频规格：

- 帧率：16
- 分辨率：720p

Wan2.2-Lightning：

| H200 数量 | T2V（推理+通信，秒） | I2V（推理+通信，秒） |
| :-------: | :------------------: | :------------------: |
|     1     |         120          |         120          |
|     2     |          60          |          60          |
|     4     |          30          |          30          |
|     8     |          20          |          20          |

FastAPI 与 tochrun 混合：

| H200 数量 | T2V（推理+通信+I/O，秒） | I2V（推理+通信+I/O，秒） |
| :--: | :--: | :--: |
|     4     |   40+20+5   |   40+20+5   |
|     8     |   20+20+5   |   20+20+5   |

FastAPI 与 torchrun 分离：

| H200 数量 | T2V（推理+通信，秒） | I2V（推理+通信，秒） |
| :-------: | :------------------: | :------------------: |
|     1     |                      |                      |
|     2     |        65+35         |                      |
|     4     |        40+15         |                      |
|     8     |        20+10         |                      |

## ToDo List

开发（宗旨：HTTP 接口与 GPU 推理分离）：

- [x] 分离 FastAPI 与 torchrun：使用 Redis 做进程通信，传递请求与响应参数。
- [x] 请求量约束：使用 Redis 做进程通信，FastAPI 申请资源，torchrun 释放资源。
- [x] 确定数据模型：基于 Pydantic 进行。
- [x] 完善推理逻辑：完善 torchrun 的推理逻辑（注意添加响应字段）。
- [x] 完善持久化逻辑：本地持久化（注意添加响应字段）。
- [ ] 分离推理与上传逻辑：异步。
- [ ] 开发 query 接口。
- [ ] 接口鉴权。
- [ ] 复用上述逻辑开发 I2V 接口。

模型（宗旨：速度优先，质量差不多就行）

- [ ] Attention 优化
- [ ] KV Cache 优化
- [ ] 量化模型
- [ ] 蒸馏模型
- [ ] 换模型
- [ ] 尝试 SGLang 服务化

文档：

- [ ] 环境配置。
- [x] 服务启动。
- [ ] 接口文档。
- [ ] 服务性能。
