@echo off
chcp 65001 >nul
echo ============================================
echo 完成打包后续任务
echo ============================================
echo.

set "PACKAGE_DIR=E:\yolo\offline_package"
set "PROJECT_DIR=E:\yolo\transformer\RT-DETR\ultralytics"

echo [1/5] 复制脚本和文档到打包目录...
copy "%PROJECT_DIR%\restore_offline.bat" "%PACKAGE_DIR%\" /Y >nul
copy "%PROJECT_DIR%\部署说明.md" "%PACKAGE_DIR%\" /Y >nul
copy "%PROJECT_DIR%\verify_environment.py" "%PACKAGE_DIR%\" /Y >nul
copy "%PROJECT_DIR%\打包说明.md" "%PACKAGE_DIR%\" /Y >nul
echo ✓ 脚本和文档已复制
echo.

echo [2/5] 检查模型权重文件...
if exist "%PACKAGE_DIR%\models\rtdetr-l.pt" (
    echo ✓ 模型权重已存在
) else (
    echo ⚠ 警告：未找到 rtdetr-l.pt
    echo   正在搜索...
    dir /s /b E:\yolo\*.pt 2>nul | findstr /i "rtdetr-l.pt"
    echo.
    echo   如果找到，请手动复制到：%PACKAGE_DIR%\models\
)
echo.

echo [3/5] 生成打包清单...
dir "%PACKAGE_DIR%" /s > "%PACKAGE_DIR%\MANIFEST.txt"
echo ✓ 清单已生成：MANIFEST.txt
echo.

echo [4/5] 检查关键文件...
echo.
echo 正在验证打包内容：
echo.

if exist "%PACKAGE_DIR%\yolo11-env.tar.gz" (
    for %%A in ("%PACKAGE_DIR%\yolo11-env.tar.gz") do (
        set size=%%~zA
        set /a sizeMB=!size! / 1048576
        echo ✓ yolo11-env.tar.gz - !sizeMB! MB
    )
) else (
    echo ✗ yolo11-env.tar.gz - 缺失！
)

if exist "%PACKAGE_DIR%\rtdetr-project.tar.gz" (
    echo ✓ rtdetr-project.tar.gz - 存在
) else (
    echo ✗ rtdetr-project.tar.gz - 缺失！
)

if exist "%PACKAGE_DIR%\models\rtdetr-l.pt" (
    echo ✓ models\rtdetr-l.pt - 存在
) else (
    echo ⚠ models\rtdetr-l.pt - 缺失（需要手动添加）
)

if exist "%PACKAGE_DIR%\restore_offline.bat" (
    echo ✓ restore_offline.bat - 存在
) else (
    echo ✗ restore_offline.bat - 缺失！
)

if exist "%PACKAGE_DIR%\部署说明.md" (
    echo ✓ 部署说明.md - 存在
) else (
    echo ✗ 部署说明.md - 缺失！
)

if exist "%PACKAGE_DIR%\verify_environment.py" (
    echo ✓ verify_environment.py - 存在
) else (
    echo ✗ verify_environment.py - 缺失！
)

echo.

echo [5/5] 计算总大小...
powershell -Command "$size = (Get-ChildItem -Path '%PACKAGE_DIR%' -Recurse -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum; Write-Host ('总大小：' + [math]::Round($size/1GB,2) + ' GB')"
echo.

echo ============================================
echo 接下来需要手动完成的任务：
echo ============================================
echo.
echo 1. 下载 Miniconda 安装程序
echo    网址：https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe
echo    保存到：%PACKAGE_DIR%\installers\Miniconda3-latest-Windows-x86_64.exe
echo.
echo 2. 下载 NVIDIA 驱动程序
echo    网址：https://www.nvidia.com/Download/index.aspx
echo    保存到：%PACKAGE_DIR%\installers\
echo.
echo 3. （可选）下载 Visual C++ Redistributable
echo    网址：https://aka.ms/vs/17/release/vc_redist.x64.exe
echo    保存到：%PACKAGE_DIR%\installers\vc_redist.x64.exe
echo.
echo 4. 如果模型权重缺失，请搜索并复制 rtdetr-l.pt 到 models 目录
echo.
echo 5. 将整个 offline_package 目录复制到移动硬盘
echo.
echo ============================================
echo 查看详细清单：
echo   notepad %PACKAGE_DIR%\最终检查清单.md
echo ============================================
pause
