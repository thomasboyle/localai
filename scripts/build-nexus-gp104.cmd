@echo off
setlocal enabledelayedexpansion

REM Build NEXUS Phase 3 GP104 (sm_61) CUDA parity & throughput benchmark
REM for NVIDIA Pascal GP104 (GTX 1070 / 1070 Ti / 1080). Requires VS 2022 + CUDA 12.9.

set "REPO_ROOT=%~dp0.."
for %%I in ("%REPO_ROOT%") do set "REPO_ROOT=%%~fI"

set "PF86=%ProgramFiles(x86)%"
set "VCVARS="
if not defined VCVARS if exist "%PF86%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%PF86%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS echo [ERROR] Could not find Visual Studio 2022 vcvars64.bat& exit /b 1

set "CUDA_PATH_SAVED=%CUDA_PATH%"
set CUDA_PATH=
set "PATH=%SystemRoot%\system32;%SystemRoot%;%SystemRoot%\System32\Wbem"
call "%VCVARS%"
if errorlevel 1 exit /b 1

REM CUDA 13.x drops Pascal (sm_61); GP104 builds require CUDA 12.9.
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe" (
  set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
) else if defined CUDA_PATH_SAVED (
  set "CUDA_PATH=%CUDA_PATH_SAVED%"
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"

if not defined CUDA_ARCH set "CUDA_ARCH=sm_61"
if not exist "%REPO_ROOT%\build-nexus-gp104" mkdir "%REPO_ROOT%\build-nexus-gp104"
set "OUT_EXE=%REPO_ROOT%\build-nexus-gp104\nexus_gp104_bench.exe"

nvcc -O3 -std=c++17 -arch=%CUDA_ARCH% --ptxas-options=-v ^
  -I"%REPO_ROOT%\kernels" ^
  "%REPO_ROOT%\kernels\nexus_gp104_bench.cu" ^
  -o "%OUT_EXE%"
if errorlevel 1 exit /b 1

echo.
echo [DONE] Built %OUT_EXE%
echo        Run 10K vectors: "%OUT_EXE%" --n-vecs 10000 --dim 384 --rank 8
echo        Run 50K vectors: "%OUT_EXE%" --n-vecs 50000 --dim 384 --rank 8
exit /b 0
