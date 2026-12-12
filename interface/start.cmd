@echo off
setlocal
cd /d "%~dp0"
where node >nul 2>&1
if errorlevel 1 (
  echo Node.js not found on PATH. Install Node 18+ or fix PATH.
  exit /b 1
)
echo Starting LocalAI interface at http://127.0.0.1:3847/
node server\index.js
