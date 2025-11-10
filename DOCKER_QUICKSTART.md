# Docker 快速开始指南

## 🎯 3 步完成 Docker 部署

### **步骤 1：检查前置条件**

#### A. 安装 Docker Desktop
- 下载：https://www.docker.com/products/docker-desktop
- Windows 需要 WSL 2 后端
- 安装完成后重启计算机

#### B. 验证安装
在 PowerShell 中运行：
```powershell
docker --version
docker-compose --version
nvidia-smi
```

---

### **步骤 2：构建 Docker 镜像**

#### A. 使用自动化脚本（最简单）

Windows PowerShell：
```powershell
# 进入项目根目录
cd E:\yolo\transformer\RT-DETR

# 运行快速启动脚本
.\docker-quickstart.ps1
```

Linux/Mac Bash：
```bash
cd /path/to/RT-DETR
chmod +x docker-quickstart.sh
./docker-quickstart.sh
```

#### B. 手动构建

```powershell
# 进入项目根目录
cd E:\yolo\transformer\RT-DETR

# 构建镜像
docker-compose build --progress=plain
```

**首次构建时间**：5-15 分钟

---

### **步骤 3：运行容器并开始训练**

#### A. 交互式运行（推荐开发）

```powershell
# 启动容器并进入 bash
docker-compose run --rm rtdetr bash

# 在容器内运行 Python
python train.py
```

#### B. 后台运行（推荐长期训练）

```powershell
# 启动后台容器
docker-compose up -d

# 查看训练日志
docker-compose logs -f

# 完成后停止
docker-compose down
```

---

## 🚀 常用 Docker 命令

### **容器管理**

```powershell
# 查看所有容器
docker ps -a

# 启动容器
docker-compose up -d

# 停止容器
docker-compose down

# 删除容器
docker-compose rm

# 删除镜像
docker rmi rt-detr:latest
```

### **进入容器**

```powershell
# 进入运行中的容器
docker exec -it rtdetr-training bash

# 在容器内运行命令
docker exec rtdetr-training python train.py --epochs 10
```

### **查看日志**

```powershell
# 实时日志
docker-compose logs -f

# 最后 100 行
docker-compose logs --tail 100

# 只看错误
docker-compose logs | Select-String ERROR
```

### **保存和加载镜像**

```powershell
# 保存镜像为文件
docker save rt-detr:latest -o rt-detr.tar

# 压缩
gzip rt-detr.tar  # 或使用 7-Zip

# 在其他机器加载
docker load -i rt-detr.tar.gz
```

---

## 📊 完整工作流程示例

### **场景：在 Docker 中训练 RT-DETR 模型**

#### **1. 快速测试（1 epoch）**

```powershell
# 进入项目目录
cd E:\yolo\transformer\RT-DETR

# 启动容器
docker-compose run --rm rtdetr bash

# 在容器内（会看到 /workspace/ultralytics/ultralytics#）
python train.py --epochs 1 --imgsz 320 --batch 1

# 完成后自动退出（Ctrl+D）
```

#### **2. 完整训练（后台）**

```powershell
# 启动后台容器
docker-compose up -d

# 查看日志
docker-compose logs -f

# 训练期间可以在宿主机上访问结果
ls .\runs\detect\train\

# 完成后查看最佳权重
ls .\runs\detect\train\weights\best.pt
```

#### **3. 调试和问题排查**

```powershell
# 进入容器调试
docker exec -it rtdetr-training bash

# 在容器内检查
python verify_environment.py
nvidia-smi
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

# 查看容器中的文件
docker exec rtdetr-training ls -la /workspace/runs/

# 退出容器
exit
```

---

## ⚠️ 常见问题

### **问题 1：CUDA 不可用**

```powershell
# 检查 Docker GPU 配置
docker-compose config | Select-String nvidia

# 检查 NVIDIA Docker runtime 是否安装
docker info | Select-String nvidia
```

**解决**：
1. 更新 NVIDIA 驱动
2. 重启 Docker Desktop
3. 确保 WSL 2 已启用（Windows）

### **问题 2：构建缓慢或失败**

```powershell
# 清理 Docker 缓存
docker builder prune -a

# 不使用缓存重建
docker-compose build --no-cache
```

### **问题 3：容器内找不到文件**

检查 `docker-compose.yml` 中的挂载路径是否正确：
```yaml
volumes:
  - ./ultralytics/ultralytics:/workspace/ultralytics/ultralytics
  - D:\yolo\datasets\FGSD2021:/workspace/datasets/FGSD2021
```

### **问题 4：显存不足**

编辑 `docker-compose.yml`：
```yaml
environment:
  - CUDA_VISIBLE_DEVICES=0
```

或在容器内运行时：
```bash
python train.py --imgsz 320 --batch 1 --amp True
```

---

## 💾 数据持久化

### **挂载的文件会保存到宿主机**

```
RT-DETR/
├── runs/                    ← 训练输出
│   └── detect/train/
│       ├── weights/best.pt
│       ├── results.csv
│       └── ...
├── logs/                    ← 日志
└── .cache/                  ← 模型缓存
```

训练完成后，这些文件都在宿主机上可以访问！

---

## 🔄 版本管理

### **使用标签管理不同版本**

```powershell
# 构建特定版本
docker build -t rt-detr:v1.0 .

# 或在 docker-compose.yml 中修改
# image: rt-detr:v1.0

# 查看所有版本
docker images rt-detr
```

---

## 📦 分享到其他机器

### **1. 保存镜像**
```powershell
docker save rt-detr:latest -o rt-detr.tar
# 或压缩
gzip rt-detr.tar
```

### **2. 复制到目标机器**
- 通过移动硬盘、网络等复制 `rt-detr.tar.gz`

### **3. 在目标机器加载**
```bash
docker load -i rt-detr.tar.gz

# 验证
docker images | grep rt-detr
```

### **4. 运行**
```bash
docker-compose up -d
```

---

## ✅ 推荐最佳实践

1. **开发阶段**：使用 `-it` 交互式模式
2. **训练阶段**：使用后台模式 (`-d`)
3. **调试阶段**：使用 `docker exec` 进入运行中的容器
4. **部署阶段**：保存镜像并在其他机器加载

---

## 🎓 下一步学习

- Docker 官方文档：https://docs.docker.com
- NVIDIA Docker 指南：https://github.com/NVIDIA/nvidia-docker
- Docker Compose 参考：https://docs.docker.com/compose/compose-file

---

**现在开始部署吧！** 🚀
