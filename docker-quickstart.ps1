# RT-DETR Docker 快速启动脚本 (Windows PowerShell)

function Write-Header {
    param([string]$text)
    Write-Host ""
    Write-Host "╔$([char]9472*40)╗" -ForegroundColor Green
    Write-Host "║  $text$([char]32 * (38 - $text.Length))║" -ForegroundColor Green
    Write-Host "╚$([char]9472*40)╝" -ForegroundColor Green
    Write-Host ""
}

function Write-Step {
    param([string]$text)
    Write-Host "[*] $text" -ForegroundColor Yellow
}

function Write-Success {
    param([string]$text)
    Write-Host "[✓] $text" -ForegroundColor Green
}

function Write-Error {
    param([string]$text)
    Write-Host "[✗] $text" -ForegroundColor Red
}

Write-Header "RT-DETR Docker 快速启动"

# 检查 Docker
Write-Step "检查 Docker 安装..."
try {
    $dockerVersion = docker --version
    Write-Success $dockerVersion
}
catch {
    Write-Error "Docker 未安装或不在 PATH 中"
    Write-Host "请访问 https://www.docker.com/products/docker-desktop 安装"
    exit 1
}

# 检查 Docker Compose
Write-Step "检查 Docker Compose..."
try {
    $composeVersion = docker-compose --version
    Write-Success $composeVersion
}
catch {
    Write-Error "Docker Compose 未安装"
    exit 1
}

# 检查 GPU
Write-Step "检查 NVIDIA GPU..."
try {
    $gpuInfo = nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    Write-Success "NVIDIA GPU 可用:"
    $gpuInfo | ForEach-Object { Write-Host "    $_" -ForegroundColor Green }
}
catch {
    Write-Host "[⚠] 警告：nvidia-smi 不可用（可能没有 GPU）" -ForegroundColor Yellow
    Write-Host "    将使用 CPU 模式运行" -ForegroundColor Yellow
}

# 构建镜像
Write-Step "构建 Docker 镜像..."
Write-Host "这可能需要 5-15 分钟，请耐心等待..." -ForegroundColor Cyan
Write-Host ""

if (docker-compose build --progress=plain) {
    Write-Success "镜像构建成功"
}
else {
    Write-Error "镜像构建失败"
    exit 1
}

# 启动容器
Write-Step "启动容器"
Write-Host ""
Write-Host "选择启动方式:" -ForegroundColor Cyan
Write-Host "  1 = 交互式（进入容器 bash）" -ForegroundColor White
Write-Host "  2 = 后台运行（仅启动容器）" -ForegroundColor White
Write-Host ""

$mode = Read-Host "请选择 [1/2]（默认=1）"
if ([string]::IsNullOrWhiteSpace($mode)) {
    $mode = "1"
}

Write-Host ""
if ($mode -eq "1") {
    Write-Success "启动交互式容器..."
    docker-compose run --rm rtdetr bash
}
elseif ($mode -eq "2") {
    Write-Success "启动后台容器..."
    docker-compose up -d
    Write-Host ""
    Write-Host "容器已启动！" -ForegroundColor Green
    Write-Host ""
    Write-Host "常用命令:" -ForegroundColor Cyan
    Write-Host "  查看日志  : docker-compose logs -f" -ForegroundColor White
    Write-Host "  进入容器  : docker exec -it rtdetr-training bash" -ForegroundColor White
    Write-Host "  停止容器  : docker-compose down" -ForegroundColor White
    Write-Host ""
}
else {
    Write-Error "无效选择"
    exit 1
}

Write-Success "完成！"
Write-Host ""
