# Set up the gateway on a new Windows machine (e.g. the more powerful PC).
# Run from the gateway folder:  powershell -ExecutionPolicy Bypass -File scripts\setup_machine.ps1
# Safe to run again: it skips what is already done.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
function Step($t) { Write-Host "`n== $t" -ForegroundColor Cyan }

Step "1/6 Python 3.12"
$py = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
if (-not (Test-Path $py)) {
    Write-Host "Installing Python 3.12 for this user (winget)..."
    winget install --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
}
& $py --version

Step "2/6 Virtual environment"
# A .venv copied from another machine does not work: recreate it if its Python is missing
$cfg = Join-Path $root '.venv\pyvenv.cfg'
if (Test-Path $cfg) {
    $home_ = ((Get-Content $cfg) | Where-Object { $_ -match '^home\s*=' }) -replace '^home\s*=\s*', ''
    if (-not (Test-Path (Join-Path $home_ 'python.exe'))) { Write-Host "Copied .venv detected - recreating"; Remove-Item .venv -Recurse -Force }
}
if (-not (Test-Path '.venv\Scripts\python.exe')) { & $py -m venv .venv }
$vpy = Join-Path $root '.venv\Scripts\python.exe'

Step "3/6 Packages (exact versions from requirements.lock.txt; spaCy model included, ~600 MB)"
& $vpy -m pip install --upgrade pip -q
& $vpy -m pip install -r requirements.lock.txt -q
& $vpy -m pip install -e . --no-deps -q
& $vpy -c "import litellm, presidio_analyzer, spacy; spacy.load('en_core_web_lg'); print('packages OK')"

Step "4/6 .env"
if (-not (Test-Path '.env')) {
    Copy-Item .env.example .env
    Write-Host "Created .env from .env.example - put the API keys in it yourself." -ForegroundColor Yellow
} else { Write-Host ".env exists (not changed)" }

Step "5/6 LM Studio and the local model"
$lms = Get-Command lms -ErrorAction SilentlyContinue
if (-not $lms) { $cand = Join-Path $env:USERPROFILE '.lmstudio\bin\lms.exe'; if (Test-Path $cand) { $lms = $cand } }
if (-not $lms) {
    Write-Host "LM Studio not found. Install it from lmstudio.ai, start it once, then run this script again." -ForegroundColor Yellow
} else {
    & $lms server start | Out-Null
    if (-not ((& $lms ls) -match 'gemma-4-e4b')) {
        Write-Host "The experiment model google/gemma-4-e4b is not downloaded (~6 GB)." -ForegroundColor Yellow
        Write-Host "Download it in LM Studio (search 'gemma-4-e4b') or run:  lms get google/gemma-4-e4b"
        Write-Host "Use the SAME model as on the laptop, so the results stay comparable."
    } else {
        & $lms load google/gemma-4-e4b -y --context-length 8192 | Out-Null
        & $lms ps
    }
}

Step "6/6 Unit tests"
& $vpy -m pytest -q

Write-Host "`nDone. Next: put the API keys in .env, then .\scripts\start_gateway.ps1 (or -Dev without keys)." -ForegroundColor Green
