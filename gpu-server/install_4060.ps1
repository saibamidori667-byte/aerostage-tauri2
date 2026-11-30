# AeroStage 3D — Windows RTX 4060 8GB 一键部署商业级 CUDA 推理环境
param(
    [string]$Proxy = "",
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  AeroStage 3D — RTX 4060 8GB 商业级 AI 引擎一键部署脚本" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "部署目录: $PSScriptRoot" -ForegroundColor Gray

if ($Proxy -and $Proxy.Trim() -ne "") {
    $env:HTTP_PROXY = $Proxy.Trim()
    $env:HTTPS_PROXY = $Proxy.Trim()
    Write-Host "已启用下载代理: $($env:HTTPS_PROXY)" -ForegroundColor Yellow
}

# 1. 检测合适的 Python 3.10 / 3.11 / 3.12（PyTorch CUDA 12.4 兼容性最佳）
function Find-CompatiblePython {
    $candidates = @(
        @("py", "-3.11"),
        @("py", "-3.10"),
        @("py", "-3.12"),
        @("python", "")
    )
    foreach ($c in $candidates) {
        try {
            $exe = $c[0]
            $arg = $c[1]
            $ver = if ($arg) { & $exe $arg --version 2>&1 } else { & $exe --version 2>&1 }
            if ($LASTEXITCODE -eq 0 -and "$ver" -match "Python 3\.(\d+)") {
                $minor = [int]$Matches[1]
                if ($minor -ge 10 -and $minor -le 12) {
                    return @{ Exe = $exe; Arg = $arg; Ver = "$ver" }
                }
            }
        } catch {}
    }
    return $null
}

$pyInfo = Find-CompatiblePython
if (-not $pyInfo) {
    Write-Host "`n[1/5] 未检测到 Python 3.10–3.12，尝试通过 winget 自动安装 Python 3.11..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements
        $env:PATH = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
        $pyInfo = Find-CompatiblePython
    }
}
if (-not $pyInfo) {
    Write-Host "[ERROR] 请先安装 Python 3.11（https://www.python.org/downloads/），勾选 'Add Python to PATH' 后重试。" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}
Write-Host "`n[1/5] 已检测到兼容 Python: $($pyInfo.Ver)" -ForegroundColor Green

# 2. 检测并自动安装 FFmpeg
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "`n[2/5] 未检测到 FFmpeg，正在尝试通过 winget 自动安装 Gyan.FFmpeg..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
        $env:PATH = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    } else {
        Write-Host "[WARN] 未找到 winget，请手动安装 FFmpeg 并添加到 PATH。" -ForegroundColor Yellow
    }
} else {
    Write-Host "`n[2/5] FFmpeg 已就绪。" -ForegroundColor Green
}

# 3. 创建独立虚拟环境 .venv
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "`n[3/5] 正在创建独立虚拟环境 .venv ..." -ForegroundColor Cyan
    if ($pyInfo.Arg) {
        & $pyInfo.Exe $pyInfo.Arg -m venv .venv
    } else {
        & $pyInfo.Exe -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw "创建 .venv 失败" }
} else {
    Write-Host "`n[3/5] 独立虚拟环境 .venv 已存在，跳过创建。" -ForegroundColor Green
}

# 4. 安装 PyTorch CUDA 12.4 + 商业级四阶段服务端依赖
Write-Host "`n[4/5] 正在安装 PyTorch CUDA 12.4（适配 RTX 4060 8GB）..." -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA 12.4 安装失败" }

Write-Host "`n[4/5] 正在安装 BS-RoFormer-SW / 字节钢琴 / librosa / FastAPI 依赖..." -ForegroundColor Cyan
& $venvPy -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "requirements.txt 依赖安装失败" }

# 5. 校验 CUDA 与服务模块 + 透明打印当前已就绪模型 + 尝试放行防火墙端口
Write-Host "`n[5/5] 正在校验 CUDA 显卡与四阶段模块..." -ForegroundColor Cyan
& $venvPy -c "import torch, fastapi, librosa; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
& $venvPy -c "import sys; sys.path.insert(0, r'$PSScriptRoot'); from separators import get_separator_capabilities; from transcribers import get_transcriber_capabilities; s=get_separator_capabilities(); t=get_transcriber_capabilities(); print('分离引擎:', s['separator_model'], '| 鼓分离:', s['drum_separator_model']); print('转录引擎:', t['transcriber_models'])"
Write-Host "  [说明] 字节钢琴模型(ByteDance Piano FP32)已随 requirements.txt 安装，首次解析自动下载 165MB 权重。" -ForegroundColor Gray
Write-Host "  [可选] 如需启用 YourMT3+ 抗重失真转录，请参考 gpu-server/README.md 配置 AEROSTAGE_YOURMT3_DIR。" -ForegroundColor Gray
& $venvPy (Join-Path $PSScriptRoot "test_pipeline.py")

try {
    $ruleName = "AeroStage GPU Server $Port"
    if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -LocalPort $Port -Protocol TCP -Action Allow -ErrorAction Stop | Out-Null
        Write-Host "[OK] 已放行 Windows 防火墙 TCP $Port 端口（供手机局域网直连）" -ForegroundColor Green
    }
} catch {
    Write-Host "[提示] 非管理员权限，如需手机局域网连接，请以管理员身份运行:" -ForegroundColor Yellow
    Write-Host "       New-NetFirewallRule -DisplayName 'AeroStage GPU Server $Port' -Direction Inbound -LocalPort $Port -Protocol TCP -Action Allow" -ForegroundColor Gray
}

Set-Content -Path (Join-Path $PSScriptRoot ".installed_ok") -Value (Get-Date -Format "o") -Encoding utf8
Write-Host "`n==================================================================" -ForegroundColor Green
Write-Host "  [部署完成] 请回到 AeroStage 3D 点击「一键启动本机 4060 服务」！" -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Green
Read-Host "按回车键关闭此窗口"
