@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM Launch LocalAI interface configured for Track2_BNL_MicroLoop_Full (inkling2_bnl) on GP104 (sm_61):
REM   4+8+4 physical layers, M=3 L2/SMEM-pinned micro-loops, Native SB-Delta-MoE (r=128),
REM   Cross-Loop Shared MLA-384+64 KV, Exact 2-Stage SVD-INT8 LM-Head, non-speculative B=1 decode.
REM
REM Optional arguments:
REM   start-inkling-bnl-gp104.cmd [path\to\Inkling-2-Mini-BNL.gguf] [--server path\to\llama-server.exe]

set "NODE_EXE="
for /f "delims=" %%I in ('where node 2^>nul') do if not defined NODE_EXE if exist "%%I" set "NODE_EXE=%%I"
if not defined NODE_EXE if exist "%ProgramFiles%\nodejs\node.exe" set "NODE_EXE=%ProgramFiles%\nodejs\node.exe"
if not defined NODE_EXE if exist "%ProgramFiles(x86)%\nodejs\node.exe" set "NODE_EXE=%ProgramFiles(x86)%\nodejs\node.exe"
if not defined NODE_EXE if exist "%LocalAppData%\Programs\nodejs\node.exe" set "NODE_EXE=%LocalAppData%\Programs\nodejs\node.exe"

if not defined NODE_EXE (
  echo [ERROR] Node.js not found. Install Node 18+ or add node.exe to PATH.
  exit /b 1
)

REM Non-destructively merge profiles\cuda-decode\inkling2_bnl_microloop_gp104_settings.json into interface\data\settings.json
"%NODE_EXE%" "%~dp0scripts\apply-inkling-bnl-profile.js" %*
if errorlevel 1 (
  echo [ERROR] Failed to apply Track2_BNL_MicroLoop_Full GP104 profile.
  exit /b 1
)

REM GP104 (Pascal sm_61) CUDA + Track2_BNL_MicroLoop_Full runtime environment defaults
if not defined GGML_CUDA_ALLOW_PASCAL_GRAPHS set "GGML_CUDA_ALLOW_PASCAL_GRAPHS=1"
if not defined GGML_CUDA_WDDM_SPIN_US set "GGML_CUDA_WDDM_SPIN_US=2000"
if not defined GGML_CUDA_BNL_MICROLOOP set "GGML_CUDA_BNL_MICROLOOP=1"
if not defined GGML_CUDA_BNL_SOA32 set "GGML_CUDA_BNL_SOA32=1"
if not defined GGML_CUDA_BNL_SVD_HEAD set "GGML_CUDA_BNL_SVD_HEAD=1"
if not defined GGML_CUDA_BNL_AITKEN_GATE set "GGML_CUDA_BNL_AITKEN_GATE=1"
if not defined GGML_CUDA_BNL_NUCLEUS_P set "GGML_CUDA_BNL_NUCLEUS_P=0.96"
if not defined CUDA_CACHE_MAXSIZE set "CUDA_CACHE_MAXSIZE=2147483648"
if not defined CUDA_CACHE_DISABLE set "CUDA_CACHE_DISABLE=0"

echo Starting LocalAI (Track2_BNL_MicroLoop_Full / GP104 sm_61) at http://127.0.0.1:3847/
"%NODE_EXE%" "%~dp0server\index.js"
exit /b %ERRORLEVEL%
