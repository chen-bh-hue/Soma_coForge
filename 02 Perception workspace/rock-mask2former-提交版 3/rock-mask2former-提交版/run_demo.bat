@echo off
chcp 65001 >nul
setlocal EnableExtensions

cd /d "%~dp0"

set "CKPT=%~dp0out_mask2former_q180_v2\checkpoint-4930"
set "OUT=%~dp0predict_vis"
set "IMAGE=%~1"
if "%IMAGE%"=="" set "IMAGE=%~dp0pictures\demo_2424.png"

echo ==> 实例分割预测: %IMAGE%
python rock_predict_main.py predict --image "%IMAGE%" --checkpoint "%CKPT%" --vis_min_area_ratio 0.002
if errorlevel 1 goto :fail

echo.
echo ==> 语义过滤（CNN 自动识别岩石区域）
if not exist "%OUT%\instance_semantic_filtered" mkdir "%OUT%\instance_semantic_filtered"
python filter_instances_by_semantic.py --image "%IMAGE%" --checkpoint "%CKPT%" --vis_min_area_ratio 0.002 --out_dir "%OUT%\instance_semantic_filtered"
if errorlevel 1 goto :fail

echo.
echo 完成。结果目录: %OUT%
dir /b "%OUT%\*.png" "%OUT%\*.json" 2>nul
dir /b "%OUT%\instance_semantic_filtered\*.png" "%OUT%\instance_semantic_filtered\*.json" 2>nul
goto :end

:fail
echo.
echo 运行失败。请确认已激活虚拟环境并安装依赖: pip install -r requirements.txt
exit /b 1

:end
endlocal
