#!/bin/bash
# RT-DETR Docker 快速启动脚本

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}"
echo "╔════════════════════════════════════════╗"
echo "║    RT-DETR Docker 快速启动脚本        ║"
echo "╚════════════════════════════════════════╝"
echo -e "${NC}"

# 检查 Docker
echo -e "${YELLOW}[1/5] 检查 Docker 安装...${NC}"
if ! command -v docker &> /dev/null; then
    echo -e "${RED}✗ Docker 未安装${NC}"
    echo "请访问 https://www.docker.com/products/docker-desktop 安装"
    exit 1
fi
echo -e "${GREEN}✓ Docker 已安装: $(docker --version)${NC}"

# 检查 Docker Compose
echo -e "${YELLOW}[2/5] 检查 Docker Compose...${NC}"
if ! command -v docker-compose &> /dev/null; then
    echo -e "${RED}✗ Docker Compose 未安装${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker Compose 已安装: $(docker-compose --version)${NC}"

# 检查 GPU
echo -e "${YELLOW}[3/5] 检查 NVIDIA GPU...${NC}"
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${YELLOW}⚠ 警告：nvidia-smi 不可用（可能没有 GPU）${NC}"
    echo "    将使用 CPU 模式运行"
else
    echo -e "${GREEN}✓ NVIDIA GPU 可用:${NC}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/    /'
fi

# 构建镜像
echo -e "${YELLOW}[4/5] 构建 Docker 镜像...${NC}"
if docker-compose build --progress=plain; then
    echo -e "${GREEN}✓ 镜像构建成功${NC}"
else
    echo -e "${RED}✗ 镜像构建失败${NC}"
    exit 1
fi

# 启动容器
echo -e "${YELLOW}[5/5] 启动容器...${NC}"
read -p "启动方式 [1=交互式, 2=后台] (默认=1): " mode
mode=${mode:-1}

if [ "$mode" = "1" ]; then
    echo -e "${GREEN}启动交互式容器...${NC}"
    docker-compose run --rm rtdetr bash
elif [ "$mode" = "2" ]; then
    echo -e "${GREEN}启动后台容器...${NC}"
    docker-compose up -d
    echo -e "${GREEN}✓ 容器已启动${NC}"
    echo ""
    echo "查看日志: docker-compose logs -f"
    echo "进入容器: docker exec -it rtdetr-training bash"
    echo "停止容器: docker-compose down"
else
    echo -e "${RED}无效选择${NC}"
    exit 1
fi

echo -e "${GREEN}完成！${NC}"
