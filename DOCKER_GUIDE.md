# Docker 指南：RT-DETR 项目容器化

## 📋 前置条件

### 在源机器（有网络）上需要：
1. **Docker Desktop** 已安装（Windows）
   - 下载：https://www.docker.com/products/docker-desktop
   - Windows 需要 WSL 2 后端

2. **NVIDIA Docker Runtime**（如果需要 GPU 支持）
   ```powershell
   # Windows WSL 2 中
   curl https://get.docker.com | sh
   ```

3. **Docker Compose** 已安装
   - 通常随 Docker Desktop 一起安装

### 检查安装：
```powershell
docker --version
docker-compose --version
nvidia-smi  # 验证 GPU 可用
```

---

## 🔨 第一步：准备项目文件

### 目录结构应该是这样：
```
RT-DETR/
├── Dockerfile              ← 我已经创建了
├── docker-compose.yml      ← 我已经创建了
├── .dockerignore          ← 我已经创建了
├── ultralytics/
│   └── ultralytics/       ← 项目代码
├── cfg/                   ← 配置文件
├── data.yaml              ← 数据集配置
└── models/                ← 模型权重（rtdetr-l.pt）
```

如果没有 Dockerfile，确保已复制到项目根目录。

---

## 🏗️ 第二步：构建 Docker 镜像

### 选项 A：使用 docker-compose（推荐）

在项目根目录打开 PowerShell，运行：

```powershell
# 构建镜像
docker-compose build

# 或带进度输出
docker-compose build --progress=plain

# 查看构建日志
docker-compose build 2>&1 | Tee-Object -FilePath build.log
```

### 选项 B：使用 docker build（手动）

```powershell
# 在项目根目录
docker build -t rt-detr:latest .

# 带进度输出
docker build -t rt-detr:latest --progress=plain .

# 查看镜像
docker images | Select-String "rt-detr"
```

### 构建时间：
- 首次构建：5-15 分钟（取决于网络和 GPU）
- 后续构建：更快（使用缓存）

### 构建输出示例：
```
[+] Building 123.4s (25/25) FINISHED
 => [internal] load build definition from Dockerfile
 => [stage-0 1/24] FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
 => [stage-0 2/24] RUN apt-get update && apt-get install -y --no-install-recommends...
 ...
 => => exporting to image
 => => writing image sha256:abc123def456...
 => => naming to docker.io/library/rt-detr:latest
```

---

## 🚀 第三步：运行容器

### 选项 A：使用 docker-compose（推荐）

#### **启动容器进行交互式操作**
```powershell
# 启动并进入容器
docker-compose run --rm rtdetr bash

# 在容器内运行 Python
python train.py
```

#### **后台运行训练**
```powershell
# 启动容器
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止容器
docker-compose down
```

### 选项 B：使用 docker run（手动）

#### **交互式运行**
```powershell
docker run --rm `
  --gpus all `
  -it `
  -v "$(pwd)\ultralytics\ultralytics:/workspace/ultralytics/ultralytics" `
  -v "D:\yolo\datasets\FGSD2021:/workspace/datasets/FGSD2021" `
  -v "$(pwd)\runs:/workspace/runs" `
  rt-detr:latest bash
```

#### **直接运行训练**
```powershell
docker run --rm `
  --gpus all `
  -v "$(pwd)\ultralytics\ultralytics:/workspace/ultralytics/ultralytics" `
  -v "D:\yolo\datasets\FGSD2021:/workspace/datasets/FGSD2021" `
  -v "$(pwd)\runs:/workspace/runs" `
  rt-detr:latest python train.py
```

---

## 📝 第四步：在容器内运行训练

### **连接到容器**
```powershell
# 查看运行中的容器
docker ps

# 进入容器（假设容器 ID 是 abc123）
docker exec -it abc123 bash
```

### **在容器内执行命令**

#### **验证 GPU 可用**
```bash
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

#### **运行完整验证脚本**
```bash
python verify_environment.py
```

#### **运行训练**
```bash
python train.py
```

#### **查看训练日志**
```bash
tail -f logs/training.log
```

---

## 💾 第五步：数据卷管理

### **重要文件挂载**

```yaml
volumes:
  # 项目代码（可读写）
  - ./ultralytics/ultralytics:/workspace/ultralytics/ultralytics
  
  # 数据集（通常只读）
  - ../datasets/FGSD2021:/workspace/datasets/FGSD2021:ro
  
  # 输出目录（可读写）
  - ./runs:/workspace/runs
  - ./logs:/workspace/logs
  
  # 模型缓存
  - ./.cache:/workspace/.cache
```

### **访问生成的文件**

训练完成后，结果会在宿主机上保存：
```
./runs/detect/train/weights/best.pt  ← 最佳模型
./runs/detect/train/results.csv       ← 训练结果
./logs/training.log                   ← 训练日志
```

---

## 🔍 调试和故障排查

### **常见问题 1：CUDA 不可用**

```bash
# 在容器内检查
nvidia-smi
```

如果失败：
1. 确保宿主机有 NVIDIA GPU 和驱动
2. 确保 Docker Desktop 中启用了 GPU 支持
3. 重启 Docker Desktop

### **常见问题 2：显存不足**

在 `docker-compose.yml` 中限制 GPU 显存使用：
```yaml
environment:
  - CUDA_VISIBLE_DEVICES=0
  - TF_FORCE_GPU_ALLOW_GROWTH=true
```

### **常见问题 3：数据集路径错误**

在 `data.yaml` 中更新为容器内路径：
```yaml
path: /workspace/datasets/FGSD2021
train: images/train
val: images/val
```

### **查看容器日志**
```powershell
# 实时日志
docker-compose logs -f

# 查看特定容器
docker logs -f rtdetr-training

# 保存日志
docker logs rtdetr-training > container.log
```

### **进入容器调试**
```powershell
# 交互式 bash
docker-compose exec rtdetr bash

# 或运行特定命令
docker-compose exec rtdetr python -c "import torch; print(torch.__version__)"
```

---

## 📦 第六步：保存和共享镜像

### **保存镜像为文件**

```powershell
# 保存为 tar 文件
docker save rt-detr:latest -o rt-detr-latest.tar

# 压缩
gzip rt-detr-latest.tar  # 生成 rt-detr-latest.tar.gz
```

### **在其他机器上加载镜像**

```powershell
# 加载镜像
docker load -i rt-detr-latest.tar.gz

# 验证
docker images | Select-String "rt-detr"
```

### **推送到 Docker Hub（可选）**

```powershell
# 登录 Docker Hub
docker login

# 标记镜像
docker tag rt-detr:latest your-username/rt-detr:latest

# 推送
docker push your-username/rt-detr:latest
```

---

## ⚙️ 性能优化建议

### **1. 多阶段构建（减小镜像大小）**

如果想减小镜像大小，可以使用多阶段构建。编辑 Dockerfile：

```dockerfile
# 构建阶段
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 AS builder
# ... 安装依赖 ...

# 运行阶段
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
# ... 只复制必要的文件 ...
```

### **2. 使用缓存层**

Dockerfile 中的顺序很重要：
- 频繁改变的代码放最后
- 不变的依赖放前面

### **3. 限制资源使用**

在 `docker-compose.yml` 中：
```yaml
deploy:
  resources:
    limits:
      cpus: '4'
      memory: 16G
    reservations:
      cpus: '2'
      memory: 8G
```

---

## 📊 快速命令参考

```powershell
# 构建镜像
docker-compose build

# 启动容器（交互）
docker-compose run --rm rtdetr bash

# 启动容器（后台）
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止容器
docker-compose down

# 删除镜像
docker rmi rt-detr:latest

# 进入运行中的容器
docker exec -it rtdetr-training bash

# 查看所有容器
docker ps -a

# 查看所有镜像
docker images

# 保存镜像
docker save rt-detr:latest -o rt-detr.tar
```

---

## 🎯 推荐工作流程

### **本地开发和测试**

```powershell
# 1. 构建镜像
docker-compose build

# 2. 进入容器进行交互式开发
docker-compose run --rm rtdetr bash

# 在容器内
> python train.py --epochs 1 --imgsz 320  # 快速测试

# 3. 查看结果
# 在宿主机上：./runs/detect/train/...

# 4. 停止容器
# Ctrl+D 或 exit
```

### **完整训练**

```powershell
# 1. 编辑 train.py 或 data.yaml

# 2. 启动后台容器
docker-compose up -d

# 3. 监看日志
docker-compose logs -f

# 4. 完成后停止
docker-compose down

# 5. 查看结果在 ./runs
```

### **共享到其他机器**

```powershell
# 1. 保存镜像
docker save rt-detr:latest -o rt-detr.tar
gzip rt-detr.tar

# 2. 复制 rt-detr.tar.gz 到目标机器

# 3. 在目标机器上加载
docker load -i rt-detr.tar.gz

# 4. 运行
docker-compose up -d
```

---

## 📌 重要提示

1. **GPU 支持**：Windows WSL 2 需要最新的 NVIDIA 驱动和 Docker Desktop
2. **数据集大小**：如果数据集很大，考虑挂载而不是复制到镜像中
3. **性能**：Docker 在 Linux 上性能最好，Windows 上会有额外开销
4. **版本管理**：使用 `rt-detr:v1.0`, `rt-detr:v2.0` 等标签管理版本

---

**现在开始构建 Docker 镜像吧！** 🚀
