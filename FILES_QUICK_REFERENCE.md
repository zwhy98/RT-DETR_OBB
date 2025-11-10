# Docker 文件对照表（快速查看）

## 📊 7 个文件的作用速览

| # | 文件名 | 类型 | 主要作用 | 何时使用 | 修改频率 |
|---|--------|------|---------|---------|---------|
| **1** | `Dockerfile` | 配置 | 定义镜像的构建步骤和环境 | 构建镜像时 | 低 |
| **2** | `docker-compose.yml` | 配置 | 定义容器运行配置（GPU、路径、资源等） | 启动容器时 | 中 |
| **3** | `.dockerignore` | 配置 | 指定构建时忽略的文件（减小镜像大小） | 构建镜像时 | 低 |
| **4** | `DOCKER_GUIDE.md` | 文档 | 详细的 Docker 使用参考（面向有基础的用户） | 学习和调试 | 无 |
| **5** | `DOCKER_QUICKSTART.md` | 文档 | 快速入门指南（简化版）| 第一次使用 | 无 |
| **6** | `docker-quickstart.ps1` | 脚本 | 自动化脚本（Windows PowerShell） | Windows 用户 | 无 |
| **7** | `docker-quickstart.sh` | 脚本 | 自动化脚本（Linux/Mac Bash） | Linux/Mac 用户 | 无 |

---

## 🎯 使用场景和文件选择

### **场景 1：我是新手，想快速上手**
```
第一步：运行脚本
  → docker-quickstart.ps1 （Windows）
  或 docker-quickstart.sh （Linux/Mac）

第二步：遇到问题查看
  → DOCKER_QUICKSTART.md
```

### **场景 2：我想理解 Docker 工作原理**
```
第一步：阅读文档
  → DOCKER_QUICKSTART.md （了解基本概念）
  → DOCKER_GUIDE.md （学习详细原理）

第二步：查看配置
  → Dockerfile （镜像如何构建）
  → docker-compose.yml （容器如何运行）
  → .dockerignore （哪些文件被忽略）

第三步：实践操作
  → 手动运行 docker 命令
```

### **场景 3：我需要定制配置（如修改 GPU、数据路径）**
```
修改文件：
  → docker-compose.yml （改 GPU、路径等）

不需要重新构建镜像，直接重启容器：
  docker-compose down
  docker-compose up -d
```

### **场景 4：我需要添加依赖包（如新的 Python 库）**
```
修改文件：
  → Dockerfile （添加 pip install ...）

需要重新构建镜像：
  docker-compose build --no-cache
```

### **场景 5：我想分享给同事**
```
步骤：
1. docker save rt-detr:latest -o rt-detr.tar
2. gzip rt-detr.tar  # 生成 rt-detr.tar.gz
3. 分享文件给同事
4. 同事运行：docker load -i rt-detr.tar.gz
```

---

## 📝 文件内容概览

### **Dockerfile**（约 50 行）
```dockerfile
FROM nvidia/cuda:12.4.1-...         # 基础镜像（包含 CUDA）
RUN apt-get install ...             # 安装 Linux 包
RUN pip install torch ...           # 安装 Python 包
COPY ultralytics /workspace/        # 复制项目代码
WORKDIR /workspace                  # 工作目录
CMD ["python"]                      # 启动命令
```
**目的**：定义"如何构建镜像"

---

### **docker-compose.yml**（约 60 行）
```yaml
services:
  rtdetr:
    image: rt-detr:latest           # 使用哪个镜像
    runtime: nvidia                 # 启用 GPU
    volumes:                        # 挂载目录
      - ./ultralytics:/workspace/...
      - ../datasets:/workspace/...
    environment:
      - CUDA_VISIBLE_DEVICES=0      # 指定 GPU
```
**目的**：定义"如何运行容器"

---

### **.dockerignore**（约 30 行）
```
.git/
__pycache__/
*.pyc
runs/
logs/
venv/
```
**目的**：定义"构建时忽略哪些文件"

---

### **DOCKER_GUIDE.md**（约 500 行）
```
前置条件检查
构建镜像的方法
运行容器的方式
调试和故障排查
性能优化建议
镜像共享方法
```
**目的**：详细参考文档

---

### **DOCKER_QUICKSTART.md**（约 300 行）
```
3 步快速开始
常用命令速查
工作流程示例
常见问题解决
```
**目的**：快速入门指南

---

### **docker-quickstart.ps1 / .sh**（约 100 行）
```bash
检查 Docker 安装
检查 NVIDIA GPU
构建镜像
提示选择启动方式
启动容器
```
**目的**：自动化一切步骤

---

## 🔄 文件的相互关系

```
      Dockerfile
          ↓
   (构建镜像时使用)
          ↓
    rt-detr:latest
    (镜像已创建)
          ↓
   docker-compose.yml
   (配置如何运行镜像)
          ↓
   rtdetr-training
  (容器已启动运行)
```

**关键点**：
- Dockerfile 用一次（构建镜像）
- docker-compose.yml 用多次（每次启动容器）
- 修改代码不需要重新构建镜像（因为挂载了 volumes）

---

## 💡 常见问题

### **Q：我需要修改所有 7 个文件吗？**
**A**：不需要
- 配置文件（3 个）：根据需要修改
- 文档（2 个）：只需阅读
- 脚本（2 个）：根据你的系统选一个

### **Q：Dockerfile 和 docker-compose.yml 有什么区别？**
**A**：
- Dockerfile：定义镜像的**内容和环境**（一次性）
- docker-compose.yml：定义容器的**运行配置**（每次运行）

### **Q：修改代码后需要重新构建镜像吗？**
**A**：不需要！因为 docker-compose.yml 挂载了 volumes，容器内看到的是宿主机的实时代码

### **Q：如何在不同机器上使用同一个镜像？**
**A**：
1. `docker save rt-detr:latest -o rt-detr.tar`
2. 复制 tar 文件到其他机器
3. `docker load -i rt-detr.tar`

---

## ✅ 使用步骤速查

### **第一次使用（快速）**
```
1. 阅读 DOCKER_QUICKSTART.md（5分钟）
2. 运行 docker-quickstart.ps1（5-15分钟）
3. 开始训练！
```

### **第一次使用（详细）**
```
1. 查看 FILES_EXPLANATION.md（这个文件，5分钟）
2. 阅读 DOCKER_GUIDE.md（20分钟）
3. 理解 Dockerfile 和 docker-compose.yml
4. 运行 docker-quickstart.ps1（5-15分钟）
5. 开始训练！
```

### **修改配置（快速）**
```
1. 修改 docker-compose.yml
2. docker-compose down && docker-compose up -d
```

### **添加依赖（需要重建）**
```
1. 修改 Dockerfile
2. docker-compose build --no-cache
3. docker-compose up -d
```

---

## 📊 文件修改影响表

| 修改文件 | 需要重建镜像 | 需要重启容器 | 立即生效 |
|---------|-----------|-----------|--------|
| Dockerfile | ✅ 是 | 是 | 否 |
| docker-compose.yml | ❌ 否 | ✅ 是 | 否 |
| .dockerignore | ✅ 是 | 是 | 否 |
| 项目代码 | ❌ 否 | ❌ 否 | ✅ 是 |
| data.yaml | ❌ 否 | ❌ 否 | ✅ 是 |

---

## 🎯 总结

| 文件 | 角色 | 重要性 | 修改频率 |
|------|------|--------|---------|
| Dockerfile | 构建规则 | ⭐⭐⭐ 必需 | 低 |
| docker-compose.yml | 运行配置 | ⭐⭐⭐ 必需 | 中 |
| .dockerignore | 优化 | ⭐⭐ 推荐 | 低 |
| 文档文件（2个） | 参考 | ⭐⭐⭐ 必读 | 无 |
| 脚本文件（2个） | 自动化 | ⭐⭐ 推荐 | 无 |

---

**现在你应该能够快速定位需要使用或修改哪个文件了！** ✅
