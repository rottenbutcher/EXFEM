# Builds installer\build\EXFEM-Setup.exe
#
#   powershell -ExecutionPolicy Bypass -File installer\build.ps1 [-Version 0.3.1] [-UvVersion 0.14.0]
#
# Needs Inno Setup 6.3+ (winget install JRSoftware.InnoSetup) and an internet connection
# (downloads uv.exe, which also builds the gfem wheel).

param(
    [string]$Version = "",
    [string]$UvVersion = "0.14.0",                   # tested version; "latest" for the newest
    [string]$Iscc = ""
)

$ErrorActionPreference = "Stop"
$here  = $PSScriptRoot
$root  = Split-Path $here -Parent
$build = Join-Path $here "build"

# version: from the tag (v0.3.1) or from pyproject.toml; both must agree
$pyver = (Select-String -LiteralPath (Join-Path $root "pyproject.toml") -Pattern '^version\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
if (-not $Version) { $Version = $pyver }
$Version = $Version.TrimStart("v")
if ($Version -ne $pyver) { throw "Version $Version does not match pyproject.toml ($pyver). Update pyproject.toml and gfem/__init__.py first." }
Write-Host "Building EXFEM $Version installer"

New-Item -ItemType Directory -Force -Path (Join-Path $build "uv"), (Join-Path $build "wheel") | Out-Null

# 1. uv.exe (installs Python and the libraries on the user's machine)
$uv = Join-Path $build "uv\uv.exe"
if (-not (Test-Path $uv)) {
    $asset = "uv-x86_64-pc-windows-msvc.zip"
    $url = if ($UvVersion -eq "latest") { "https://github.com/astral-sh/uv/releases/latest/download/$asset" }
           else { "https://github.com/astral-sh/uv/releases/download/$UvVersion/$asset" }
    $zip = Join-Path $build "uv.zip"
    $tmp = Join-Path $build "uv-unpack"
    Write-Host "Downloading $url"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
    Copy-Item -LiteralPath (Get-ChildItem -LiteralPath $tmp -Recurse -Filter "uv.exe" | Select-Object -First 1).FullName -Destination $uv
    Remove-Item -LiteralPath $zip, $tmp -Recurse -Force
}
& $uv --version

# 2. gfem wheel
Get-ChildItem -LiteralPath (Join-Path $build "wheel") -Filter "*.whl" | Remove-Item -Force
$scratch = Join-Path $root "build"                       # setuptools writes build\lib here
$hadScratch = Test-Path -LiteralPath $scratch
& $uv build --wheel --out-dir (Join-Path $build "wheel") $root
if ($LASTEXITCODE -ne 0) { throw "wheel build failed" }
if (-not $hadScratch) { Remove-Item -LiteralPath $scratch -Recurse -Force -ErrorAction SilentlyContinue }

# 3. Inno Setup
if (-not $Iscc) {
    $Iscc = @("${env:ProgramFiles(x86)}", "$env:ProgramFiles", "$env:LOCALAPPDATA\Programs") |
        Where-Object { $_ -and (Test-Path $_) } |
        ForEach-Object { Get-ChildItem -LiteralPath $_ -Directory -Filter "Inno Setup*" -ErrorAction SilentlyContinue } |
        ForEach-Object { Join-Path $_.FullName "ISCC.exe" } |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $Iscc) { $cmd = Get-Command iscc -ErrorAction SilentlyContinue; if ($cmd) { $Iscc = $cmd.Source } }
}
if (-not $Iscc) { throw "Inno Setup 6 was not found. Install it with: winget install JRSoftware.InnoSetup" }
& $Iscc "/DAppVersion=$Version" (Join-Path $here "exfem.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }

Write-Host ""
Write-Host "Installer: $(Join-Path $build 'EXFEM-Setup.exe')" -ForegroundColor Green
