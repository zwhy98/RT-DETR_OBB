@echo off
chcp 65001 >nul
echo ============================================
echo RT-DETR 离线环境恢复脚本（目标机器）
echo ============================================
echo.

REM 设置变量（根据实际情况修改）
set "PACKAGE_DIR=D:\offline_package"
set "WORK_DIR=C:\rtdetr_work"
set "ENV_DIR=%WORK_DIR%\env"

echo 请确认以下路径：
echo   离线包路径：%PACKAGE_DIR%
echo   工作目录：%WORK_DIR%
echo.
set /p confirm="路径正确吗？[Y/n]："
if /i "%confirm%"=="n" (
    echo 请编辑此脚本修改路径变量
    pause
    exit /b 1
)
echo.

echo [1/10] 检查离线包...
if not exist "%PACKAGE_DIR%\yolo11-env.tar.gz" (
    echo ✗ 错误：找不到 %PACKAGE_DIR%\yolo11-env.tar.gz
    echo   请确认离线包已完整复制到目标机器
    pause
    exit /b 1
)
echo ✓ 离线包存在
echo.

echo [2/10] 创建工作目录...
mkdir "%WORK_DIR%" 2>nul
mkdir "%ENV_DIR%" 2>nul
echo ✓ 工作目录：%WORK_DIR%
echo.

echo [3/10] 检查 NVIDIA 驱动...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo ✗ 警告：nvidia-smi 命令失败
    echo   请确认 NVIDIA 驱动已正确安装
    echo   如未安装，请先运行：%PACKAGE_DIR%\installers\NVIDIA-Driver-xxx.exe
    echo.
    set /p continue="继续安装吗？[y/N]："
    if /i not "%continue%"=="y" exit /b 1
) else (
    echo ✓ NVIDIA 驱动已安装
    nvidia-smi | findstr "Driver Version"
)
echo.

echo [4/10] 解压 conda 环境（可能需要几分钟）...
echo   正在解压到：%ENV_DIR%
tar -xzf "%PACKAGE_DIR%\yolo11-env.tar.gz" -C "%ENV_DIR%"
if errorlevel 1 (
    echo ✗ 解压失败
    echo   请检查是否有 tar 命令，或使用 7-Zip 手动解压
    pause
    exit /b 1
)
echo ✓ 环境已解压
echo.

echo [5/10] 运行 conda-unpack（修正路径）...
cd /d "%ENV_DIR%"
if exist "Scripts\conda-unpack.exe" (
    Scripts\conda-unpack.exe
    if errorlevel 1 (
        echo ✗ conda-unpack 失败，尝试备用方法...
        python.exe -c "import sys; sys.path.insert(0, r'%ENV_DIR%\Lib\site-packages'); from conda_pack.core import unpack; unpack(prefix=r'%ENV_DIR%')"
    )
) else (
    echo conda-unpack.exe 不存在，尝试使用 Python 方式...
    python.exe -c "import sys; sys.path.insert(0, r'%ENV_DIR%\Lib\site-packages'); from conda_pack.core import unpack; unpack(prefix=r'%ENV_DIR%')"
)
echo ✓ conda-unpack 完成
echo.

echo [6/10] 验证 Python 环境...
"%ENV_DIR%\python.exe" -c "import sys; print('  Python:', sys.executable)"
if errorlevel 1 (
    echo ✗ Python 无法运行
    pause
    exit /b 1
)
echo ✓ Python 可运行
echo.

echo [7/10] 验证 PyTorch 和 CUDA...
"%ENV_DIR%\python.exe" -c "import torch; print('  Torch:', torch.__version__); print('  CUDA version:', torch.version.cuda); print('  CUDA available:', torch.cuda.is_available()); print('  Device count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)"
if errorlevel 1 (
    echo ✗ PyTorch 导入失败
    pause
    exit /b 1
)
echo.

echo [8/10] 解压项目代码...
cd /d "%WORK_DIR%"
tar -xzf "%PACKAGE_DIR%\rtdetr-project.tar.gz"
if errorlevel 1 (
    echo ✗ 项目解压失败，请手动解压
    pause
) else (
    echo ✓ 项目已解压到：%WORK_DIR%\ultralytics
)
echo.

echo [9/10] 复制模型权重...
if exist "%PACKAGE_DIR%\models\*.pt" (
    copy "%PACKAGE_DIR%\models\*.pt" "%WORK_DIR%\ultralytics\ultralytics\" /Y >nul
    echo ✓ 模型权重已复制
) else (
    echo ⚠ 未找到模型权重文件，请手动复制
)
echo.

echo [10/10] 处理数据集...
if exist "%PACKAGE_DIR%\datasets" (
    set /p copy_data="是否复制数据集？[Y/n]："
    if /i not "%copy_data%"=="n" (
        echo   正在复制数据集...
        xcopy "%PACKAGE_DIR%\datasets" "%WORK_DIR%\datasets\" /E /I /H /Y
        echo ✓ 数据集已复制
        echo.
        echo   请编辑 data.yaml 修改数据集路径为：
        echo   path: %WORK_DIR%\datasets\FGSD2021
    )
) else (
    echo ⚠ 离线包中没有数据集
)
echo.

echo ============================================
echo 恢复完成！
echo ============================================
echo.
echo 工作目录：%WORK_DIR%
echo Python 路径：%ENV_DIR%\python.exe
echo 项目路径：%WORK_DIR%\ultralytics\ultralytics
echo.
echo 下一步：
echo   1. 修改 data.yaml 中的数据集路径（如果需要）
echo   2. 运行测试命令验证环境：
echo      cd /d %WORK_DIR%\ultralytics\ultralytics
echo      %ENV_DIR%\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available())"
echo.
echo   3. 运行训练（小规模测试）：
echo      %ENV_DIR%\python.exe train.py
echo.
echo ============================================
pause
