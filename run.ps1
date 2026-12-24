$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $runtime = "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
    if (!(Test-Path $runtime)) { $runtime = "python" }
    & $runtime model.py
    if ($LASTEXITCODE) { throw "Training failed" }
    & $runtime bench.py
    if ($LASTEXITCODE) { throw "Evaluation failed" }
} finally {
    Pop-Location
}
