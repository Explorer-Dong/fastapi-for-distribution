# Wan2.2 T2V & I2V 模型推理服务

模型存在于 67 号节点。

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
