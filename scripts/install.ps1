$ErrorActionPreference = "Stop"

Write-Host "Installing AdrianServe..." -ForegroundColor Cyan

$InstallDir = Join-Path $env:LOCALAPPDATA "AdrianServe\app"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    Write-Error "Python 3.11+ is required. Install Python from https://www.python.org/ and re-run."
    exit 1
}

& python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Python 3.11+ is required. Found older version; upgrade Python from https://www.python.org/ and re-run."
    exit 1
}

$VenvDir = Join-Path $InstallDir ".venv"
if (-not (Test-Path $VenvDir)) {
    & python -m venv $VenvDir
}

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
$VenvScripts = Join-Path $VenvDir "Scripts"
$InstallSpec = if ($env:ADRIANSERVE_INSTALL_SPEC) {
    $env:ADRIANSERVE_INSTALL_SPEC
} else {
    "https://github.com/shiroidaoqi/AdrianServe/archive/refs/heads/main.zip"
}

& $VenvPy -m pip install --upgrade pip
& $VenvPip install --upgrade $InstallSpec

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath) {
    $UserPath = ""
}
$PathEntries = $UserPath.Split(";") | Where-Object { $_ -and $_.Trim() -ne "" }
if ($PathEntries -notcontains $VenvScripts) {
    $NewPath = if ($UserPath) { "$UserPath;$VenvScripts" } else { $VenvScripts }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    $env:Path = "$env:Path;$VenvScripts"
}

Write-Host ""
Write-Host "AdrianServe installed successfully!" -ForegroundColor Green
Write-Host "Run hardware probe: adrianserve probe"
Write-Host "Start & open UI:    adrianserve up --open"
