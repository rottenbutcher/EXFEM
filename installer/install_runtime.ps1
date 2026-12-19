# EXFEM runtime setup: downloads a private Python and every library EXFEM needs
# into the install folder. Run by the installer after the files are copied, and
# by the "Repair EXFEM" shortcut. Nothing is installed outside the EXFEM folder.
#
#   powershell -ExecutionPolicy Bypass -File install_runtime.ps1 -AppDir "C:\...\EXFEM" [-Extras all,ai]
#
# Exit code 0 = ready to use. Everything is also written to <AppDir>\install.log.

param(
    [Parameter(Mandatory = $true)][string]$AppDir,
    [string]$Extras = "all,ai",
    [string]$PythonVersion = "3.12",
    [switch]$Pause                                   # wait for Enter at the end (Repair shortcut)
)

$ErrorActionPreference = "Stop"
try { $Host.UI.RawUI.WindowTitle = "EXFEM Setup - downloading libraries" } catch { }

$AppDir  = (Resolve-Path -LiteralPath $AppDir).Path
$Log     = Join-Path $AppDir "install.log"
$Uv      = Join-Path $AppDir "tools\uv.exe"
$Runtime = Join-Path $AppDir "runtime"
$Py      = Join-Path $Runtime "Scripts\python.exe"
$Cache   = Join-Path ([System.IO.Path]::GetTempPath()) ("exfem-uv-cache-" + [guid]::NewGuid().ToString("N"))

# uv keeps everything inside the EXFEM folder: no system Python, PATH or registry changes.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir "python"
$env:UV_PYTHON_PREFERENCE  = "only-managed"
$env:UV_CACHE_DIR          = $Cache
$env:UV_LINK_MODE          = "copy"
$env:NO_COLOR              = "1"
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue

function Write-Step([string]$Text) {
    $line = "[{0:HH:mm:ss}] {1}" -f (Get-Date), $Text
    Write-Host ""
    Write-Host $line -ForegroundColor Cyan
    Add-Content -LiteralPath $Log -Value $line -Encoding UTF8
}

# Runs a program, shows its output live and appends it to the log. Returns the exit code.
function Invoke-Logged([string]$Exe, [string[]]$Arguments) {
    Add-Content -LiteralPath $Log -Value ("> " + $Exe + " " + ($Arguments -join " ")) -Encoding UTF8
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"          # uv reports progress on stderr
    try {
        & $Exe @Arguments 2>&1 | ForEach-Object {
            $s = "$_"
            Write-Host $s
            Add-Content -LiteralPath $Log -Value $s -Encoding UTF8
        }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $old
    }
}

function Fail([string]$Text) {
    Write-Step ("FAILED: " + $Text)
    Write-Host ""
    Write-Host "The full log is in $Log" -ForegroundColor Yellow
    Write-Host "Check the internet connection (or proxy: set HTTPS_PROXY) and run 'Repair EXFEM' from the Start menu." -ForegroundColor Yellow
    Wait-IfAsked
    exit 1
}

function Wait-IfAsked {
    if ($Pause) { try { [void](Read-Host "Press Enter to close this window") } catch { } }
}

try {
    Set-Content -LiteralPath $Log -Value ("EXFEM runtime setup  {0:yyyy-MM-dd HH:mm:ss}" -f (Get-Date)) -Encoding UTF8
    Write-Host "============================================================"
    Write-Host "  EXFEM - downloading Python and the solver libraries"
    Write-Host "  (JAX, NumPy, SciPy, gmsh/OpenCASCADE, PyAMG, MKL PARDISO...)"
    Write-Host "  About 1-1.5 GB; this usually takes 3-15 minutes."
    Write-Host "  Please keep this window open."
    Write-Host "============================================================"

    if (-not (Test-Path -LiteralPath $Uv)) { Fail "tools\uv.exe is missing from $AppDir" }
    $wheel = Get-ChildItem -LiteralPath (Join-Path $AppDir "packages") -Filter "gfem-*.whl" -ErrorAction SilentlyContinue |
             Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $wheel) { Fail "the EXFEM package (packages\gfem-*.whl) is missing from $AppDir" }

    # 1. Python environment (reused on upgrade / repair when it still works)
    $reuse = $false
    if (Test-Path -LiteralPath $Py) {
        $ErrorActionPreference = "Continue"
        try { & $Py -c "import sys" 2>$null; $reuse = ($LASTEXITCODE -eq 0) } catch { $reuse = $false }
        $ErrorActionPreference = "Stop"
    }
    if ($reuse) {
        Write-Step "Using the existing Python environment"
    } else {
        Write-Step "Step 1/3  Downloading Python $PythonVersion"
        if (Test-Path -LiteralPath $Runtime) { Remove-Item -LiteralPath $Runtime -Recurse -Force }
        $code = Invoke-Logged $Uv @("venv", $Runtime, "--python", $PythonVersion, "--seed")
        if ($code -ne 0) { Fail "could not create the Python environment (uv exit code $code)" }
    }

    # 2. EXFEM and its libraries
    Write-Step "Step 2/3  Downloading and installing EXFEM libraries"
    $spec = "gfem[$Extras] @ " + ([System.Uri]($wheel.FullName)).AbsoluteUri
    $code = Invoke-Logged $Uv @("pip", "install", "--python", $Py, "--upgrade", "--reinstall-package", "gfem", $spec)
    if ($code -ne 0) { Fail "library installation failed (uv exit code $code)" }

    # 3. Check that everything imports
    Write-Step "Step 3/3  Checking the installation"
    $check = "import gfem, numpy, scipy, jax, gmsh; print('EXFEM', gfem.__version__, '| JAX', jax.__version__, '| devices:', ', '.join(str(d) for d in jax.devices()))"
    $code = Invoke-Logged $Py @("-c", $check)
    if ($code -ne 0) { Fail "EXFEM was installed but does not start (see the error above)" }

    Write-Step "Done. EXFEM is ready."
    Wait-IfAsked
    exit 0
}
catch {
    Fail ($_ | Out-String)
}
finally {
    Remove-Item -LiteralPath $Cache -Recurse -Force -ErrorAction SilentlyContinue
}
