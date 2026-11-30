param(
    [Parameter(Mandatory = $true)]
    [string]$Version,

    [string]$Message = "",

    [switch]$DryRun,

    [switch]$SkipChecks,

    [switch]$NoPush
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# 1. Normalize & validate SemVer (X.Y.Z -> tag vX.Y.Z)
$SemVer = $Version.Trim().TrimStart("v", "V")
if ($SemVer -notmatch '^\d+\.\d+\.\d+$') {
    throw "版本号格式无效: '$Version'。请使用三段式 SemVer，例如 2.4.0 或 v2.4.0（Windows MSI/NSIS 与 Android versionCode 要求严格 X.Y.Z）。"
}
$Tag = "v$SemVer"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Write-Utf8NoBom([string]$Path, [string]$Content) {
    [System.IO.File]::WriteAllText($Path, $Content, $Utf8NoBom)
}

function Read-Utf8([string]$Path) {
    return [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
}

# 2. Branch & tag collision check
$Branch = (@(git rev-parse --abbrev-ref HEAD) -join "").Trim()
if ($Branch -notin @("main", "master")) {
    throw "当前分支为 '$Branch'，请先切换到 main 或 master 分支后再执行发版。"
}

if (-not $NoPush) {
    Write-Host "[1/5] 正在校验远端与本地标签 $Tag ..." -ForegroundColor Cyan
    $RemoteTag = (@(git ls-remote --tags origin "refs/tags/$Tag") -join "").Trim()
    if ($RemoteTag) {
        throw "远端 origin 已存在标签 $Tag！请递增版本号后重试。"
    }
}
$LocalTag = (@(git tag -l $Tag) -join "").Trim()
if ($LocalTag) {
    throw "本地已存在标签 $Tag！请递增版本号（或手动删除未推送的旧本地标签）后重试。"
}

# 3. Synchronize version across all app & server manifests (without touching ort = "=2.0.0-rc.10")
Write-Host "[2/5] 正在同步版本号至 $SemVer ..." -ForegroundColor Cyan

# 3a. package.json
$PkgPath = Join-Path $RepoRoot "package.json"
$PkgText = Read-Utf8 $PkgPath
$PkgUpdated = [regex]::Replace($PkgText, '(?m)^(\s*"version"\s*:\s*")[^"]+(")', "`${1}$SemVer`${2}", 1)
if ($PkgUpdated -eq $PkgText -and $PkgText -notmatch "`"version`"\s*:\s*`"$([regex]::Escape($SemVer))`"") {
    throw "无法在 package.json 中定位 version 字段"
}
Write-Utf8NoBom $PkgPath $PkgUpdated

# 3b. package-lock.json (root version + packages[""].version)
$PkgLockPath = Join-Path $RepoRoot "package-lock.json"
if (Test-Path $PkgLockPath) {
    $LockText = Read-Utf8 $PkgLockPath
    $LockUpdated = [regex]::Replace($LockText, '(?m)^(\s{2}"version"\s*:\s*")[^"]+(")', "`${1}$SemVer`${2}", 1)
    $LockUpdated = [regex]::Replace($LockUpdated, '(?s)(""\s*:\s*\{\s*"name"\s*:\s*"aerostage-tauri2",\s*"version"\s*:\s*")[^"]+(")', "`${1}$SemVer`${2}", 1)
    Write-Utf8NoBom $PkgLockPath $LockUpdated
}

# 3c. src-tauri/tauri.conf.json
$TauriConfPath = Join-Path $RepoRoot "src-tauri\tauri.conf.json"
$TauriConfText = Read-Utf8 $TauriConfPath
$TauriConfUpdated = [regex]::Replace($TauriConfText, '(?m)^(\s*"version"\s*:\s*")[^"]+(")', "`${1}$SemVer`${2}", 1)
if ($TauriConfUpdated -eq $TauriConfText -and $TauriConfText -notmatch "`"version`"\s*:\s*`"$([regex]::Escape($SemVer))`"") {
    throw "无法在 src-tauri/tauri.conf.json 中定位 version 字段"
}
Write-Utf8NoBom $TauriConfPath $TauriConfUpdated

# 3d. src-tauri/Cargo.toml (ONLY [package] version — never touch ort dependencies!)
$CargoTomlPath = Join-Path $RepoRoot "src-tauri\Cargo.toml"
$CargoTomlText = Read-Utf8 $CargoTomlPath
$CargoTomlUpdated = [regex]::Replace($CargoTomlText, '(?sm)(\[package\].*?^version\s*=\s*")[^"]+(")', "`${1}$SemVer`${2}", 1)
if ($CargoTomlUpdated -eq $CargoTomlText -and $CargoTomlText -notmatch "(?m)^version\s*=\s*`"$([regex]::Escape($SemVer))`"") {
    throw "无法在 src-tauri/Cargo.toml 中定位 [package] version 字段"
}
if ($CargoTomlUpdated -notmatch 'ort\s*=\s*\{\s*version\s*=\s*"=2\.0\.0-rc\.10"') {
    throw "安全校验失败：src-tauri/Cargo.toml 中 ort = `"=2.0.0-rc.10`" 约束缺失！"
}
Write-Utf8NoBom $CargoTomlPath $CargoTomlUpdated

# 3e. gpu-server/server.py
$ServerPyPath = Join-Path $RepoRoot "gpu-server\server.py"
if (Test-Path $ServerPyPath) {
    $ServerText = Read-Utf8 $ServerPyPath
    $ServerUpdated = [regex]::Replace($ServerText, '(?m)^(SERVER_VERSION\s*=\s*")[^"]+(")', "`${1}$SemVer-pro`${2}", 1)
    Write-Utf8NoBom $ServerPyPath $ServerUpdated
}

Write-Host "  已同步: package.json, package-lock.json, src-tauri/tauri.conf.json, src-tauri/Cargo.toml, gpu-server/server.py -> $SemVer" -ForegroundColor Green

# 4. Preflight checks (also refreshes src-tauri/Cargo.lock for aerostage-tauri2 version)
if (-not $SkipChecks) {
    Write-Host "[3/5] 正在运行本地构建校验（cargo check + vite build）..." -ForegroundColor Cyan
    cargo check --offline --manifest-path src-tauri/Cargo.toml
    if ($LASTEXITCODE -ne 0) { throw "cargo check 失败，已中止发版。" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build 失败，已中止发版。" }
} else {
    Write-Host "[3/5] 已跳过本地构建校验（仅刷新 Cargo.lock）..." -ForegroundColor Yellow
    cargo metadata --offline --manifest-path src-tauri/Cargo.toml --format-version 1 > $null
}

Write-Host "`n=== 变更摘要 ===" -ForegroundColor Cyan
git status --short

if ($DryRun) {
    Write-Host "`n[DRY-RUN] 版本号同步与构建校验完成，未执行 commit / tag / push。" -ForegroundColor Yellow
    exit 0
}

# 5. Commit & Tag
$CommitMsg = if ($Message.Trim().Length -gt 0) {
    $Message.Trim()
} else {
    "release($Tag): bump version to $SemVer and publish release"
}

Write-Host "[4/5] 正在提交改动并打标签 $Tag ..." -ForegroundColor Cyan
git add -A
if ($LASTEXITCODE -ne 0) { throw "git add 失败。" }
$Staged = (@(git diff --cached --name-only) -join "").Trim()
if ($Staged) {
    git commit -m $CommitMsg
    if ($LASTEXITCODE -ne 0) { throw "git commit 失败。" }
}
git tag -a $Tag -m "Release $Tag"
if ($LASTEXITCODE -ne 0) { throw "git tag 失败。" }

if ($NoPush) {
    Write-Host "`n[OK] 已完成本地提交与打标 $Tag（因指定 -NoPush 尚未推送远端）。" -ForegroundColor Green
    exit 0
}

# 6. Push branch + tag to trigger GitHub Actions Release
Write-Host "[5/5] 正在推送 $Branch 与 $Tag 至 GitHub ..." -ForegroundColor Cyan
git push origin $Branch
if ($LASTEXITCODE -ne 0) { throw "git push origin $Branch 失败。" }
git push origin $Tag
if ($LASTEXITCODE -ne 0) { throw "git push origin $Tag 失败。" }

Write-Host "`n[OK] 已成功发布 $Tag！GitHub Actions 正在自动打包 Android APK 与 Windows 安装包：" -ForegroundColor Green
Write-Host "     https://github.com/saibamidori667-byte/aerostage-tauri2/actions" -ForegroundColor White
