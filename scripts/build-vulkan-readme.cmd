@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "LLVM_BIN=C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Tools\Llvm\x64\bin"
set "PATH=%LLVM_BIN%;%PATH%"
set VULKAN_SDK=C:\VulkanSDK\1.4.363.0
set PATH=%VULKAN_SDK%\Bin;%PATH%
cd /d D:\C++\LocalAI\localai
if exist llama.cpp\build-vulkan\CMakeCache.txt (
  rmdir /s /q llama.cpp\build-vulkan
)
cmake -S llama.cpp -B llama.cpp\build-vulkan -G Ninja ^
  -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl ^
  -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build llama.cpp\build-vulkan --target llama-server -j
exit /b %ERRORLEVEL%