$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$envFile = Join-Path $root ".env"

# Load repo-local .env only. Never read keys from another project.
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            $name = $Matches[1]
            $value = $Matches[2].Trim().Trim('"').Trim("'")
            if (-not [Environment]::GetEnvironmentVariable($name)) {
                [Environment]::SetEnvironmentVariable($name, $value, "Process")
            }
        }
    }
}

if ($env:OPENROUTER_API_KEY) {
    $env:VERIMED_READER = "openrouter"
} elseif ($env:GROQ_API_KEY) {
    $env:VERIMED_READER = "groq"
} else {
    $env:VERIMED_READER = "rule"
    Write-Host "No LLM key found; running with the deterministic evidence reader."
}
if (-not $env:VERIMED_PLANNER) { $env:VERIMED_PLANNER = "auto" }
$env:PYTHONPATH = "src"

Write-Host "VeriMed UI: http://127.0.0.1:8501"
python ui_server.py
