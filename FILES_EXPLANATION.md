# Docker 文件说明文档

## 📋 总览

我创建的 Docker 相关文件共 7 个，它们构成了一个完整的容器化解决方案。下面逐一说明：

---

## 🔧 核心配置文件（3 个）

### **1. Dockerfile** 📦
**位置**：`E:\yolo\transformer\RT-DETR\Dockerfile`

**作用**：
- 定义 Docker 镜像的**构建步骤**和**运行环境**
- 类似于"安装脚本"，告诉 Docker 如何一步步构建镜像

**核心内容**：
```dockerfile
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04  # 基础镜像（已有 CUDA）
RUN apt-get install ...                            # 安装 Linux 依赖
RUN pip install torch ...                          # 安装 Python 包
COPY ultralytics /workspace/ultralytics            # 复制项目代码
WORKDIR /workspace                                 # 设置工作目录
CMD ["python"]                                     # 默认启动命令
```

**关键特性**：
- ✅ 基于 NVIDIA 官方镜像（已包含 CUDA 和 cuDNN）
- ✅ 包含所有项目依赖（PyTorch、Ultralytics 等）
- ✅ 自动复制项目代码到镜像中
- ✅ 设置了健康检查（每 60 秒检查 CUDA 可用性）

**何时构建**：
- 第一次使用时
- 修改了 Dockerfile
- 更新了依赖包

---

### **2. docker-compose.yml** 🎼
**位置**：`E:\yolo\transformer\RT-DETR\docker-compose.yml`

**作用**：
- 定义容器的**运行配置**和**资源管理**
- 类似于"运行命令"的配置文件，简化复杂的 `docker run` 命令

**核心内容解析**：

```yaml
version: '3.8'                           # Docker Compose 版本

services:
  rtdetr:                                # 服务名称
    image: rt-detr:latest                # 使用哪个镜像
    container_name: rtdetr-training      # 容器名称
    runtime: nvidia                      # 启用 NVIDIA GPU
    
    environment:                         # 环境变量
      - CUDA_VISIBLE_DEVICES=0          # 指定使用第 0 个 GPU
    
    volumes:                             # 挂载本地目录
      - ./ultralytics/ultralytics:/workspace/ultralytics/ultralytics  # 代码
      - ../datasets/FGSD2021:/workspace/datasets/FGSD2021             # 数据集
      - ./runs:/workspace/runs                                         # 输出
      - ./.cache:/workspace/.cache                                     # 缓存
    
    deploy:                              # 资源限制
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1                   # 使用 1 个 GPU
              capabilities: [gpu]        # 启用 GPU
```

**关键特性**：
- ✅ 一条命令启动完整的训练环境
- ✅ 自动挂载数据集、代码、输出目录
- ✅ 配置 GPU 使用
- ✅ 日志自动保存

**何时修改**：
- 更改 GPU 数量或显存限制
- 添加或修改数据集路径
- 调整容器资源限制

---

### **3. .dockerignore** 🚫
**位置**：`E:\yolo\transformer\RT-DETR\.dockerignore`

**作用**：
- 定义构建镜像时**忽略哪些文件**
- 类似于 `.gitignore`，减小镜像大小和构建时间

**包含内容**：
```
.git/                    # Git 历史（不需要）
__pycache__/            # Python 缓存（不需要）
*.pyc *.pyo             # 编译文件（不需要）
runs/                   # 旧的训练输出（不需要）
logs/                   # 旧的日志（不需要）
offline_package/        # 离线打包文件（不需要）
venv/ env/              # 虚拟环境（不需要）
```

**优势**：
- ✅ 减少镜像大小（可省 1-2GB）
- ✅ 加快构建速度（省 1-5 分钟）
- ✅ 避免复制敏感文件

---

## 📚 使用指南文件（2 个）

### **4. DOCKER_GUIDE.md** 📖
**位置**：`E:\yolo\transformer\RT-DETR\DOCKER_GUIDE.md`

**作用**：
- **详细的 Docker 使用文档**
- 面向有一定 Docker 基础的用户

**包含内容**：
1. **前置条件检查**
   - Docker Desktop 安装检查
   - NVIDIA Docker Runtime 检查
   - GPU 驱动检查

2. **构建镜像的多种方法**
   - docker-compose build（推荐）
   - docker build 手动构建

3. **运行容器的多种方式**
   - 交互式运行
   - 后台运行
   - 指定 GPU 等

4. **调试和故障排查**
   - CUDA 不可用解决
   - 显存不足解决
   - 日志查看方法

5. **性能优化建议**
   - 多阶段构建减小镜像
   - 缓存层优化
   - 资源限制

6. **镜像共享方法**
   - 保存为 tar 文件
   - 推送到 Docker Hub
   - 在其他机器加载

**适用场景**：
- ✅ 需要详细了解每个步骤
- ✅ 遇到问题需要排查
- ✅ 想学习 Docker 原理

---

### **5. DOCKER_QUICKSTART.md** ⚡
**位置**：`E:\yolo\transformer\RT-DETR\DOCKER_QUICKSTART.md`

**作用**：
- **快速入门指南**，适合想快速上手的用户
- 简化版本，只包含必要步骤

**包含内容**：
1. **3 步快速开始**（最简化流程）
2. **常用命令速查表**
3. **完整工作流程示例**
4. **常见问题快速解决**
5. **版本管理方法**
6. **分享到其他机器**

**特点**：
- ✅ 篇幅短（易快速阅读）
- ✅ 只有关键步骤（不冗长）
- ✅ 包含实际命令例子
- ✅ 新手可快速上手

**适用场景**：
- ✅ 第一次使用 Docker
- ✅ 只想快速跑起来
- ✅ 不想深入学习 Docker

---

## 🤖 自动化脚本文件（2 个）

### **6. docker-quickstart.ps1** 🔵
**位置**：`E:\yolo\transformer\RT-DETR\docker-quickstart.ps1`

**作用**：
- **Windows PowerShell 自动化脚本**
- 一键完成 Docker 镜像构建和容器启动

**功能流程**：
```
检查 Docker 安装
    ↓
检查 Docker Compose
    ↓
检查 NVIDIA GPU
    ↓
构建镜像
    ↓
提示选择启动方式（交互式/后台）
    ↓
启动容器
```

**特点**：
- ✅ 自动检查所有前置条件
- ✅ 彩色输出提示（易于理解）
- ✅ 清晰的错误提示
- ✅ 用户友好的交互

**使用方法**：
```powershell
cd E:\yolo\transformer\RT-DETR
.\docker-quickstart.ps1
```

**何时使用**：
- ✅ Windows 用户
- ✅ 第一次部署
- ✅ 想要自动化流程

---

### **7. docker-quickstart.sh** 🐧
**位置**：`E:\yolo\transformer\RT-DETR\docker-quickstart.sh`

**作用**：
- **Linux/Mac Bash 自动化脚本**
- 与 PowerShell 脚本功能相同，但用于 Linux/Mac

**功能**：
- 完全相同的检查和启动流程
- 使用 Bash 语法而不是 PowerShell

**使用方法**：
```bash
cd /path/to/RT-DETR
chmod +x docker-quickstart.sh
./docker-quickstart.sh
```

**何时使用**：
- ✅ Linux 或 Mac 用户
- ✅ 想要自动化流程

---

## 📊 文件关系图

```
┌─────────────────────────────────────────────────────────────┐
│                    Docker 解决方案架构                       │
└─────────────────────────────────────────────────────────────┘

┌──────────────────────┐
│  配置文件（构建和运行）  │
├──────────────────────┤
│ 1. Dockerfile        │──→ 定义镜像内容和环境
│ 2. docker-compose    │──→ 定义容器运行配置
│ 3. .dockerignore     │──→ 忽略不必要文件
└──────────────────────┘
         ↓
┌──────────────────────┐
│  自动化脚本（简化操作）  │
├──────────────────────┤
│ 4. quickstart.ps1    │──→ Windows 自动化脚本
│ 5. quickstart.sh     │──→ Linux/Mac 自动化脚本
└──────────────────────┘
         ↓
┌──────────────────────┐
│  使用文档（学习参考）    │
├──────────────────────┤
│ 6. DOCKER_GUIDE.md   │──→ 详细参考文档
│ 7. DOCKER_QUICKSTART │──→ 快速入门指南
└──────────────────────┘
```

---

## 🔄 完整工作流程

### **第一次使用**：
```
1. 阅读 DOCKER_QUICKSTART.md（了解基本概念）
    ↓
2. 运行 docker-quickstart.ps1（自动构建和启动）
    ↓
3. 容器内运行 python train.py（开始训练）
```

### **遇到问题**：
```
1. 查看 DOCKER_QUICKSTART.md 的"常见问题"
    ↓
2. 如果没有解决，查看 DOCKER_GUIDE.md 的详细步骤
    ↓
3. 手动运行特定命令进行调试
```

### **优化和定制**：
```
1. 修改 docker-compose.yml（调整 GPU、内存等）
    ↓
2. 修改 Dockerfile（添加依赖或优化）
    ↓
3. 重新构建镜像（docker-compose build）
```

---

## 📝 文件修改指南

### **什么时候修改 Dockerfile**

需要修改：
- ❌ 添加新的 Python 包
- ❌ 更改基础镜像（CUDA 版本）
- ❌ 安装系统依赖
- ❌ 优化镜像大小

**修改后需要重新构建**：
```powershell
docker-compose build --no-cache
```

### **什么时候修改 docker-compose.yml**

需要修改：
- ✅ GPU 数量或 ID
- ✅ 数据集路径
- ✅ 输出目录位置
- ✅ 环境变量
- ✅ 资源限制

**修改后直接重启容器**：
```powershell
docker-compose down
docker-compose up -d
```

### **什么时候修改 .dockerignore**

需要修改：
- ⚠️ 有新的不需要的文件类型要忽略
- ⚠️ 想进一步减小镜像大小

**修改后重新构建镜像**：
```powershell
docker-compose build --no-cache
```

---

## 🎯 选择使用哪个文件

### **我是新手，第一次使用**
```
1. 运行：docker-quickstart.ps1
2. 查看：DOCKER_QUICKSTART.md（如遇问题）
3. 开始训练！
```

### **我想详细了解 Docker**
```
1. 阅读：DOCKER_GUIDE.md（完整教程）
2. 理解：Dockerfile 和 docker-compose.yml（配置文件）
3. 手动运行：各种 docker 命令（实践）
```

### **我想定制配置**
```
1. 修改：docker-compose.yml（简单调整）
2. 或修改：Dockerfile（复杂定制）
3. 重新构建：docker-compose build
4. 测试：确认配置生效
```

### **我想分享给别人**
```
1. 保存镜像：docker save rt-detr:latest -o rt-detr.tar
2. 压缩：gzip rt-detr.tar
3. 分享：rt-detr.tar.gz 文件
4. 接收方加载：docker load -i rt-detr.tar.gz
```

---

## 📌 核心概念解释

### **镜像 vs 容器**
- **镜像**：模板（由 Dockerfile 定义）
- **容器**：运行中的实例（由 docker-compose.yml 启动）
- **类比**：镜像像蓝图，容器像房子

### **挂载卷 vs 复制**
- **挂载卷**：容器内路径映射到宿主机
- **优点**：修改立即生效，训练输出自动保存
- **在这里使用**：docker-compose.yml 中的 `volumes` 部分

### **GPU 支持**
- **require**：nvidia/cuda 基础镜像
- **setup**：docker-compose.yml 中的 `runtime: nvidia`
- **verify**：容器内运行 `nvidia-smi`

---

## ✅ 文件检查清单

构建镜像前检查这些文件是否存在：

```
E:\yolo\transformer\RT-DETR\
├── ✓ Dockerfile              （必需）
├── ✓ docker-compose.yml      （必需）
├── ✓ .dockerignore          （推荐）
├── ✓ DOCKER_GUIDE.md         （参考）
├── ✓ DOCKER_QUICKSTART.md    （参考）
├── ✓ docker-quickstart.ps1   （自动化）
├── ✓ docker-quickstart.sh    （自动化）
├── ultralytics/              （项目代码）
├── cfg/                      （配置文件）
└── data.yaml                 （数据集配置）
```

---

## 🚀 快速参考

| 任务 | 使用文件 | 命令 |
|------|----------|------|
| 第一次部署 | docker-quickstart.ps1 | `.\docker-quickstart.ps1` |
| 快速了解 | DOCKER_QUICKSTART.md | 阅读 |
| 详细学习 | DOCKER_GUIDE.md | 阅读 |
| 手动构建 | Dockerfile | `docker build -t rt-detr .` |
| 配置运行 | docker-compose.yml | `docker-compose up -d` |
| 忽略文件 | .dockerignore | 修改后重建 |

---

**现在你应该对每个文件的作用有清晰的了解了！** ✅

需要详细解释某个文件吗？
