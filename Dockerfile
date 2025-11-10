# 使用官方 NVIDIA PyTorch 基础镜像（已包含 CUDA、cuDNN）
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/workspace/.cache/torch \
    ULTRALYTICS_CACHE=/workspace/.cache/ultralytics

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    build-essential \
    libssl-dev \
    libffi-dev \
    libopencv-dev \
    python3-opencv \
    && rm -rf /var/lib/apt/lists/*

# 设置 Python 3.10 为默认版本
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# 升级 pip
RUN pip install --upgrade pip setuptools wheel

# 安装 PyTorch（与基础镜像 CUDA 版本对应）
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 安装项目依赖
RUN pip install \
    ultralytics \
    opencv-python \
    numpy \
    scipy \
    matplotlib \
    pyyaml \
    tqdm \
    requests \
    Pillow

# 创建工作目录
WORKDIR /workspace

# 复制项目文件
COPY ultralytics /workspace/ultralytics
COPY cfg /workspace/cfg
COPY data.yaml /workspace/
COPY models /workspace/models/

# 创建缓存目录
RUN mkdir -p /workspace/.cache/torch /workspace/.cache/ultralytics

# 下载预训练权重（可选，根据需要）
RUN python -c "from ultralytics import RTDETR; model = RTDETR(); print('Model initialized')" || true

# 设置工作目录
WORKDIR /workspace/ultralytics/ultralytics

# 暴露端口（如果使用 Jupyter 或 API）
EXPOSE 8888 8000

# 健康检查
HEALTHCHECK --interval=60s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import torch; print('CUDA available:', torch.cuda.is_available())" || exit 1

# 默认命令：启动 Python 交互式环境
CMD ["python"]
