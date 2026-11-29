# Start the privacy gateway (LiteLLM proxy with the privacy hook) on port 4000.
#   .\scripts\start_gateway.ps1          real cloud models, needs API keys in .env
#   .\scripts\start_gateway.ps1 -Dev     "cloud" served by the local model, no keys needed
#   .\scripts\start_gateway.ps1 -Strategy S3   default strategy for requests without a header
param([switch]$Dev, [string]$Strategy = "S6", [int]$Port = 4000)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Load .env into this process
Get-Content .env | Where-Object { $_ -match '^\s*[A-Za-z_][A-Za-z0-9_]*=' } | ForEach-Object {
    $k, $v = $_ -split '=', 2
    Set-Item "env:$($k.Trim())" $v.Trim()
}
$env:GATEWAY_DEFAULT_STRATEGY = $Strategy
$env:PYTHONIOENCODING = "utf-8"

# Make sure LM Studio serves the local model
& lms server start | Out-Null
if (-not ((& lms ps) -match 'gemma-4-e4b')) { & lms load google/gemma-4-e4b -y --context-length 8192 | Out-Null }

$config = if ($Dev) { "config\litellm_config.dev.yaml" } else { "config\litellm_config.yaml" }
Write-Host "Starting gateway on http://localhost:$Port with $config (default strategy $Strategy)"
& .\.venv\Scripts\litellm.exe --config $config --port $Port
