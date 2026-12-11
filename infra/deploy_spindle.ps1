# Deploy the budget 1-GPU Spindle Multi-LoRA server on Modal (Windows PowerShell 5.1 safe).
# Follows Spindle's README ("Set up the server", "Deploy"). Spindle needs Python 3.12 while this
# project needs 3.13 (CANDO), so Spindle and the Modal CLI run from a separate, pinned uv environment.
# Secrets are read from environment variables only - never hardcode them here.
#
# Before running:
#   1. Log in to Modal once:            uv run --no-project --python 3.12 --with modal -- modal token new
#   2. Pick the Modal environment:      $env:MODAL_ENVIRONMENT = "my-spindle"   (created below if missing)
#   3. Export the credentials:
#        $env:TINKER_API_KEY           = "tml-<64 hex chars>"      # your new Spindle API key
#        $env:MODAL_PROXY_TOKEN_ID     = "<Modal-Key>"             # from: modal workspace proxy-tokens create
#        $env:MODAL_PROXY_TOKEN_SECRET = "<Modal-Secret>"
#        $env:HF_TOKEN                 = "hf_..."                  # Hugging Face read token
# Optional: -Config infra\spindle_config_qwen35_9b_1gpu.py

param(
    [string]$Config = "infra\spindle_config_qwen35_4b_1gpu.py"
)

$ErrorActionPreference = "Stop"

# Commit the project's configs were validated against (DeploymentConfig.create + validate_frontend).
$SpindleSpec = "modal-spindle @ git+https://github.com/modal-projects/spindle.git@2fa51e2f180e747d3da0194e0a4fec5724c885e7"
$UvEnv = @("run", "--no-project", "--python", "3.12", "--with", $SpindleSpec, "--")

function Invoke-Checked {
    param([string[]]$UvArgs, [string]$What)
    & uv @UvEnv @UvArgs
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

foreach ($v in @("MODAL_ENVIRONMENT", "TINKER_API_KEY", "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET", "HF_TOKEN")) {
    if (-not (Get-Item "Env:$v" -ErrorAction SilentlyContinue)) {
        throw "Missing required env var: $v"
    }
}
if (-not (Test-Path $Config)) { throw "Config not found: $Config" }

Write-Host "Modal profile:"
Invoke-Checked @("modal", "profile", "current") "modal profile current"

Write-Host "Ensuring Modal environment '$env:MODAL_ENVIRONMENT' exists..."
# PS 5.1 turns redirected native stderr into errors under "Stop", so relax it for this one call;
# a non-zero exit here just means the environment already exists.
$ErrorActionPreference = "Continue"
& uv @UvEnv modal environment create $env:MODAL_ENVIRONMENT *> $null
$ErrorActionPreference = "Stop"

Write-Host "Creating / updating secrets in '$env:MODAL_ENVIRONMENT'..."
Invoke-Checked @("modal", "secret", "create", "spindle-api", "TINKER_API_KEY=$env:TINKER_API_KEY", "--force") "spindle-api secret"
Invoke-Checked @("modal", "secret", "create", "spindle-proxy", "MODAL_PROXY_TOKEN_ID=$env:MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET=$env:MODAL_PROXY_TOKEN_SECRET", "--force") "spindle-proxy secret"
Invoke-Checked @("modal", "secret", "create", "huggingface-secret", "HF_TOKEN=$env:HF_TOKEN", "--force") "huggingface-secret"
Invoke-Checked @("modal", "workspace", "proxy-tokens", "allow", $env:MODAL_PROXY_TOKEN_ID, $env:MODAL_ENVIRONMENT) "proxy token allow"

Write-Host "Deploying $Config (prints the server URL to use as TINKER_BASE_URL)..."
Invoke-Checked @("spindle", "deploy", $Config) "spindle deploy"

Write-Host ""
Write-Host "Next:"
Write-Host "  `$env:TINKER_BASE_URL = '<server URL printed above>'"
Write-Host "  python -m cando_harness.spindle_relay --port 8901     # OpenAI relay for OpenEnv (thinking off + auth)"
