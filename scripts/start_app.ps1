$ErrorActionPreference = "Stop"

$portInUse = $false
try {
    $connection = New-Object System.Net.Sockets.TcpClient
    $connection.Connect("127.0.0.1", 8501)
    $portInUse = $connection.Connected
    $connection.Close()
} catch {
    $portInUse = $false
}

if ($portInUse) {
    Write-Host "Muse is already running at http://localhost:8501"
    exit 0
}

$python = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "Project virtual environment not found at $python"
}

Set-Location (Join-Path $PSScriptRoot "..")
& $python -m streamlit run app.py --server.headless true --server.address localhost --server.port 8501
