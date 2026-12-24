@echo off
setlocal enabledelayedexpansion

REM Build Sync-Lattice ME-KV CUDA + NVENC hardware verification benchmark for GP104 (sm_61)
REM Optional: set NV_CODEC_SDK_INC=C:\path\to\Video_Codec_SDK\Interface to enable live NVENC ME-only calls.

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

if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe" (
  set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
) else if defined CUDA_PATH_SAVED (
  set "CUDA_PATH=%CUDA_PATH_SAVED%"
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"

if not defined CUDA_ARCH set "CUDA_ARCH=sm_61"
set "NVENC_FLAGS="
if defined NV_CODEC_SDK_INC (
  if exist "%NV_CODEC_SDK_INC%\nvEncodeAPI.h" (
    set "NVENC_FLAGS=-DNVENC_MEKV_ENABLE_NVENC=1 -I"%NV_CODEC_SDK_INC%""
    echo [OK] Enabling live NVENC ME-only via %NV_CODEC_SDK_INC%\nvEncodeAPI.h
  ) else (
    echo [WARN] NV_CODEC_SDK_INC set but nvEncodeAPI.h not found; building CUDA attention bench only.
  )
) else (
  echo [INFO] NV_CODEC_SDK_INC not set; building CUDA attention bench (set NV_CODEC_SDK_INC to enable live NVENC ME-only).
)

if not exist "%REPO_ROOT%\build-nvenc-mekv" mkdir "%REPO_ROOT%\build-nvenc-mekv"
set "OUT_EXE=%REPO_ROOT%\build-nvenc-mekv\nvenc_mekv_bench.exe"

nvcc -O3 -std=c++17 -arch=%CUDA_ARCH% %NVENC_FLAGS% ^
  -I"%REPO_ROOT%\kernels" ^
  "%REPO_ROOT%\kernels\nvenc_mekv_bench.cu" ^
  -lcuda -o "%OUT_EXE%"
if errorlevel 1 exit /b 1

echo [DONE] Built %OUT_EXE%
echo        Run: "%OUT_EXE%" --kv-len 16384 --n-heads 256 --compaction 2.63
exit /b 0
