# Wan2.2-Lightning 推理服务

> 分离 FastAPI 和 torchrun，参考 AMD 的实现方案：[A Simple Design for Serving Video Generation Models with Distributed Inference](https://rocm.blogs.amd.com/artificial-intelligence/serving-videogen-v1/README.html)

## 环境配置

TODO

## 服务启动

### FastAPI

```bash
fastapi dev src/server.py
```

### Redis

```bash
# install redis
apt update && apt install redis-server -y

# start redis server
redis-server redis.conf
```

### torchrun

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node 4 src/inference.py
```

## 接口说明

TODO

## 服务性能

TODO

## ToDo List

开发（宗旨：HTTP 接口与 GPU 推理分离）：

- [x] 分离 FastAPI 与 torchrun：使用 Redis 做进程通信，传递请求与响应参数。
- [x] 锁住 generate 接口（快速 503）：使用 Redis 做进程通信，模拟信号量逻辑。
- [ ] 数据模型：规范 HTTP 请求与响应数据模型。
- [ ] 推理逻辑：torchrun 持续监听 Redis。
- [ ] 异步化推理与上传逻辑。
- [ ] 开发 query 接口。
- [ ] 接口鉴权。
- [ ] 复用上述逻辑开发 I2V 接口。

模型（宗旨：换模型、推理加速、后训练）：

- [ ] 尝试其他开源模型。
- [ ] 尝试 SGLang 服务化。

文档：

- [ ] 环境配置。
- [ ] 服务启动。
- [ ] 接口文档。
- [ ] 服务性能。
