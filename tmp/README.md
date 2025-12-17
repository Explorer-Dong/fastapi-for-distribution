# Wan2.2-Lightning 推理服务

> 分离 FastAPI 和 torchrun，参考 AMD 的实现方案：[A Simple Design for Serving Video Generation Models with Distributed Inference](https://rocm.blogs.amd.com/artificial-intelligence/serving-videogen-v1/README.html)

[TOC]

## 启动服务

### FastAPI

```bash
fastapi dev tmp/server.py
```

### Redis

```bash
# install redis
apt update && apt install redis-server -y

# start redis server
redis-server tmp/redis.conf
```

### torchrun

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node 4 tmp/inference.py
```
