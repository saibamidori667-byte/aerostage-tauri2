# AeroStage 3D — Windows RTX 4060 8GB 一键启动脚本 (PowerShell)
param(
    [string]$Proxy = "",
    [int]$Port = 8765,
    [string]$Token = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 8 GB 显存防碎片与强制 FP16 半精度
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True,max_split_size_mb:128"
$env:AEROSTAGE_FP16 = "1"
if (-not $env:AEROSTAGE_HOST) { $env:AEROSTAGE_HOST = "0.0.0.0" }
if ($Port -gt 0) { $env:AEROSTAGE_PORT = "$Port" }
elseif (-not $env:AEROSTAGE_PORT) { $env:AEROSTAGE_PORT = "8765" }
if ($Proxy -and $Proxy.Trim() -ne "") {
    $env:HTTP_PROXY = $Proxy.Trim()
    $env:HTTPS_PROXY = $Proxy.Trim()
}
if ($Token -and $Token.Trim() -ne "") {
    $env:AEROSTAGE_API_TOKEN = $Token.Trim()
}

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$py = if (Test-Path $venvPy) { $venvPy } else { "python" }

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  AeroStage 3D Pro GPU Server (RTX 4060 8GB FP16 串行接力)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 打印本机局域网 IPv4，方便手机端直接填写
try {
    $ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
        $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown"
    } | Select-Object -ExpandProperty IPAddress
    Write-Host "本机客户端地址: http://127.0.0.1:$($env:AEROSTAGE_PORT)" -ForegroundColor Green
    foreach ($ip in $ips) {
        Write-Host "手机局域网地址: http://${ip}:$($env:AEROSTAGE_PORT)" -ForegroundColor Magenta
    }
} catch {}

Write-Host ""
& $py -m uvicorn server:app --host $env:AEROSTAGE_HOST --port $env:AEROSTAGE_PORT
