# Start the privacy gateway (LiteLLM proxy with the privacy hook) on port 4000.
#   .\scripts\start_gateway.ps1          real cloud models, needs API keys in .env
#   .\scripts\start_gateway.ps1 -Dev     "cloud" served by the local model, no keys needed
#   .\scripts\start_gateway.ps1 -Strategy S3   default strategy for requests without a header
#   .\scripts\start_gateway.ps1 -IgnoreSystemPrompt   route on user/assistant/tool text only (OpenClaw; not for experiment runs)
param([switch]$Dev, [string]$Strategy = "S6", [int]$Port = 4000, [switch]$IgnoreSystemPrompt)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Load .env into this process
Get-Content .env | Where-Object { $_ -match '^\s*[A-Za-z_][A-Za-z0-9_]*=' } | ForEach-Object {
    $k, $v = $_ -split '=', 2
    Set-Item "env:$($k.Trim())" $v.Trim()
}
$env:GATEWAY_DEFAULT_STRATEGY = $Strategy
if ($IgnoreSystemPrompt) { $env:GATEWAY_ROUTE_ON_SYSTEM_PROMPT = "false"; Write-Host "System prompt ignored for routing" }
$env:PYTHONIOENCODING = "utf-8"

# Make sure LM Studio serves the local model (only when it runs on this machine;
# if LMSTUDIO_API_BASE points to another PC, start and load the model there)
if (-not $env:LMSTUDIO_API_BASE -or $env:LMSTUDIO_API_BASE -match 'localhost|127\.0\.0\.1') {
    & lms server start | Out-Null
    if (-not ((& lms ps) -match 'gemma-4-e4b')) { & lms load google/gemma-4-e4b -y --context-length 8192 | Out-Null }
} else {
    Write-Host "Using LM Studio at $($env:LMSTUDIO_API_BASE)"
}

$config = if ($Dev) { "config\litellm_config.dev.yaml" } else { "config\litellm_config.yaml" }
Write-Host "Starting gateway on http://localhost:$Port with $config (default strategy $Strategy)"
& .\.venv\Scripts\litellm.exe --config $config --port $Port
