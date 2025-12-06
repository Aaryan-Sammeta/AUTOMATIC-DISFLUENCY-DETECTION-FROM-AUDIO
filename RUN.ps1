$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "Starting Disfluency Detection Project..."

# 1. Start Backend
Write-Host "Launching Backend (Port 8001)..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "& '$ScriptDir\.venv\Scripts\Activate.ps1'; cd '$ScriptDir\BACKEND'; python -m uvicorn main:app --host 127.0.0.1 --port 8001"

# 2. Wait for Backend to initialize
Write-Host "Waiting 5 seconds for backend to initialize..."
Start-Sleep -Seconds 5

# 3. Start Frontend Server and Open Browser
Write-Host "Launching Frontend (Port 8002)..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "& '$ScriptDir\.venv\Scripts\Activate.ps1'; python -m http.server 8002"

# 4. Open Browser
Start-Sleep -Seconds 2
Start-Process "http://localhost:8002/FRONTEND.html"

Write-Host "Project Started! Check the other windows for logs."
