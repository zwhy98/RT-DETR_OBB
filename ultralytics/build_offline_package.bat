@echo off
chcp 65001 >nul
echo ============================================
echo RT-DETR 项目离线打包脚本
echo ============================================
echo.

REM 设置路径变量
set "PROJECT_ROOT=E:\yolo\transformer\RT-DETR\ultralytics"
set "DATASET_ROOT=E:\yolo\datasets\FGSD2021"
set "OUTPUT_DIR=E:\yolo\offline_package"
set "CONDA_ENV=yolo11"

echo [1/11] 创建输出目录...
mkdir "%OUTPUT_DIR%" 2>nul
mkdir "%OUTPUT_DIR%\models" 2>nul
mkdir "%OUTPUT_DIR%\installers" 2>nul
echo ✓ 输出目录：%OUTPUT_DIR%
echo.

echo [2/11] 验证 conda 环境...
call conda activate %CONDA_ENV%
if errorlevel 1 (
    echo ✗ 错误：无法激活 conda 环境 %CONDA_ENV%
    echo   请确保环境名称正确
    pause
    exit /b 1
)
echo ✓ 已激活环境：%CONDA_ENV%
echo.

echo [3/11] 检查 Python 和 PyTorch...
python -c "import sys; print('  Python:', sys.executable); import torch; print('  Torch:', torch.__version__); print('  CUDA:', torch.version.cuda); print('  CUDA可用:', torch.cuda.is_available())"
if errorlevel 1 (
    echo ✗ Python 环境检查失败
    pause
    exit /b 1
)
echo.

echo [4/11] 检查 conda-pack 是否已安装...
conda list | findstr /C:"conda-pack" >nul
if errorlevel 1 (
    echo conda-pack 未安装，正在安装...
    call conda install -c conda-forge conda-pack -y
    if errorlevel 1 (
        echo ✗ conda-pack 安装失败
        pause
        exit /b 1
    )
)
echo ✓ conda-pack 已就绪
echo.

echo [5/11] 导出环境配置文件...
call conda env export -n %CONDA_ENV% --no-builds > "%OUTPUT_DIR%\environment.yml"
call conda list -n %CONDA_ENV% --export > "%OUTPUT_DIR%\conda-spec.txt"
pip freeze > "%OUTPUT_DIR%\requirements.txt"
echo ✓ 已导出 environment.yml, conda-spec.txt, requirements.txt
echo.

echo [6/11] 使用 conda-pack 打包环境（这可能需要 5-15 分钟）...
echo   正在打包环境 %CONDA_ENV%，请稍候...
call conda pack -n %CONDA_ENV% -o "%OUTPUT_DIR%\yolo11-env.tar.gz" --ignore-missing-files
if errorlevel 1 (
    echo ✗ conda-pack 打包失败，尝试忽略可编辑包...
    call conda pack -n %CONDA_ENV% -o "%OUTPUT_DIR%\yolo11-env.tar.gz" --ignore-editable-packages
    if errorlevel 1 (
        echo ✗ conda-pack 打包仍然失败
        pause
        exit /b 1
    )
)
echo ✓ 环境已打包到：%OUTPUT_DIR%\yolo11-env.tar.gz
echo.

echo [7/11] 打包项目代码...
cd /d "%PROJECT_ROOT%\.."
if exist "%OUTPUT_DIR%\rtdetr-project.tar.gz" del "%OUTPUT_DIR%\rtdetr-project.tar.gz"
tar -czf "%OUTPUT_DIR%\rtdetr-project.tar.gz" ultralytics
if errorlevel 1 (
    echo ✗ tar 打包失败，请检查是否安装了 tar 命令
    echo   提示：可以手动使用 7-Zip 压缩 ultralytics 文件夹
    pause
) else (
    echo ✓ 项目已打包到：%OUTPUT_DIR%\rtdetr-project.tar.gz
)
echo.

echo [8/11] 搜索并复制模型权重文件...
echo   正在搜索 *.pt 文件...
if exist "%PROJECT_ROOT%\rtdetr-l.pt" (
    copy "%PROJECT_ROOT%\rtdetr-l.pt" "%OUTPUT_DIR%\models\" /Y >nul
    echo ✓ 已复制：rtdetr-l.pt
)
if exist "%PROJECT_ROOT%\..\rtdetr-l.pt" (
    copy "%PROJECT_ROOT%\..\rtdetr-l.pt" "%OUTPUT_DIR%\models\" /Y >nul
    echo ✓ 已复制：rtdetr-l.pt
)
if exist "%USERPROFILE%\.cache\ultralytics\rtdetr-l.pt" (
    copy "%USERPROFILE%\.cache\ultralytics\rtdetr-l.pt" "%OUTPUT_DIR%\models\" /Y >nul
    echo ✓ 已复制：rtdetr-l.pt（从缓存）
)

echo   提示：如果未找到权重文件，请手动搜索并复制到 %OUTPUT_DIR%\models\
echo   搜索命令：dir /s /b E:\yolo\*.pt
echo.

echo [9/11] 准备数据集...
echo   选项：
echo   1 = 复制完整数据集（可能很大）
echo   2 = 跳过数据集（稍后手动复制）
echo   3 = 复制少量测试样本
set /p dataset_choice="  请选择 [1/2/3，默认=2]："
if "%dataset_choice%"=="" set dataset_choice=2

if "%dataset_choice%"=="1" (
    echo   正在复制完整数据集...
    xcopy "%DATASET_ROOT%" "%OUTPUT_DIR%\datasets\FGSD2021\" /E /I /H /Y
    echo ✓ 完整数据集已复制
) else if "%dataset_choice%"=="3" (
    echo   正在创建测试样本目录...
    mkdir "%OUTPUT_DIR%\datasets\FGSD2021\images\train" 2>nul
    mkdir "%OUTPUT_DIR%\datasets\FGSD2021\images\val" 2>nul
    mkdir "%OUTPUT_DIR%\datasets\FGSD2021\labels\train_yolo" 2>nul
    mkdir "%OUTPUT_DIR%\datasets\FGSD2021\labels\val_yolo" 2>nul
    echo   请手动复制少量测试图片和标签到对应目录
    echo ✓ 测试目录已创建
) else (
    echo ✓ 跳过数据集打包
)
echo.

echo [10/11] 生成打包清单...
dir "%OUTPUT_DIR%" /s > "%OUTPUT_DIR%\package_list.txt"
echo ✓ 打包清单已生成：%OUTPUT_DIR%\package_list.txt
echo.

echo [11/11] 打包摘要
echo ============================================
echo 输出目录：%OUTPUT_DIR%
echo.
echo 已生成的文件：
if exist "%OUTPUT_DIR%\yolo11-env.tar.gz" (
    echo   ✓ yolo11-env.tar.gz
) else (
    echo   ✗ yolo11-env.tar.gz 缺失
)
if exist "%OUTPUT_DIR%\rtdetr-project.tar.gz" (
    echo   ✓ rtdetr-project.tar.gz
) else (
    echo   ✗ rtdetr-project.tar.gz 缺失
)
echo   ✓ environment.yml
echo   ✓ requirements.txt
echo.
echo 需要手动完成的步骤：
echo   1. 下载 Miniconda 安装程序到 %OUTPUT_DIR%\installers\
echo      网址：https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe
echo.
echo   2. 下载 NVIDIA 驱动到 %OUTPUT_DIR%\installers\
echo      网址：https://www.nvidia.com/Download/index.aspx
echo.
echo   3. （可选）下载 Visual C++ Redistributable 到 %OUTPUT_DIR%\installers\
echo      网址：https://aka.ms/vs/17/release/vc_redist.x64.exe
echo.
echo   4. 如果未自动复制模型权重，请手动搜索并复制 *.pt 文件到 %OUTPUT_DIR%\models\
echo.
echo   5. 将整个 %OUTPUT_DIR% 目录复制到移动硬盘或 U 盘
echo.
echo ============================================
echo 打包完成！
echo ============================================
pause
