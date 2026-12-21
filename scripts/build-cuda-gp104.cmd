@echo off
setlocal enabledelayedexpansion

REM GP104 (Pascal sm_61: GTX 1070 / 1070 Ti / 1080) CUDA build for Nanbeige4.3-3B + DFlash2
REM Key unlock: -DGGML_CUDA_FORCE_MMQ=ON forces native sm_61 __dp4a INT8 kernels (37.4 TOPS peak)
REM for speculative verification batches B=8..24 instead of FP32 cuBLAS fallback (~9.3 TFLOPS).

set "REPO_ROOT=%~dp0.."
for %%I in ("%REPO_ROOT%") do set "REPO_ROOT=%%~fI"

set "PF86=%ProgramFiles(x86)%"
set "VCVARS="
if not defined VCVARS if exist "%PF86%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%PF86%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS echo [ERROR] Could not find Visual Studio 2022 vcvars64.bat& exit /b 1

REM vcvars64.bat breaks when inherited PATH contains "Program Files (x86)" tokens inside parenthesized blocks.
set "CUDA_PATH_SAVED=%CUDA_PATH%"
set CUDA_PATH=
set "PATH=%SystemRoot%\system32;%SystemRoot%;%SystemRoot%\System32\Wbem"
call "%VCVARS%"
if errorlevel 1 exit /b 1
REM CUDA 13.x drops Pascal (sm_61); GP104 builds require CUDA 12.9 (same as build-cuda-inkling2).
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe" (
  set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
) else if defined CUDA_PATH_SAVED (
  set "CUDA_PATH=%CUDA_PATH_SAVED%"
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"

cd /d "%REPO_ROOT%"
if not exist "llama.cpp\CMakeLists.txt" (
  echo [ERROR] llama.cpp checkout not found at "%REPO_ROOT%\llama.cpp"
  echo         Clone upstream first: git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
  exit /b 1
)

REM Apply surgical DFlash2 + ngram-mod tail-extension patch idempotently.
set "PATCH_FILE=%REPO_ROOT%\patches\nanbeige-dflash2-gp104.patch"
if exist "%PATCH_FILE%" (
  git -C llama.cpp apply --reverse --check "%PATCH_FILE%" >nul 2>&1
  if errorlevel 1 (
    git -C llama.cpp apply --check "%PATCH_FILE%" >nul 2>&1
    if errorlevel 1 (
      echo [WARN] patches\nanbeige-dflash2-gp104.patch did not apply cleanly; continuing with stock llama.cpp.
    ) else (
      git -C llama.cpp apply "%PATCH_FILE%"
      if errorlevel 1 exit /b 1
      echo [OK] Applied patches\nanbeige-dflash2-gp104.patch
    )
  ) else (
    echo [OK] patches\nanbeige-dflash2-gp104.patch already applied
  )
)

set "BUILD_DIR=llama.cpp\build-cuda-gp104"
cmake -S llama.cpp -B "%BUILD_DIR%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=ON ^
  -DGGML_VULKAN=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=61 ^
  -DGGML_CUDA_FORCE_MMQ=ON ^
  -DGGML_CUDA_GRAPHS=ON ^
  -DGGML_NATIVE=ON ^
  -DGGML_CPU_REPACK=ON
if errorlevel 1 exit /b 1

cmake --build "%BUILD_DIR%" --config Release --target llama-server llama-bench -j
if errorlevel 1 exit /b 1

echo.
echo [DONE] Built %REPO_ROOT%\%BUILD_DIR%\bin\llama-server.exe
exit /b 0
