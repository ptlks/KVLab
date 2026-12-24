param([string]$runtime = "python")
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & $runtime model.py
    if ($LASTEXITCODE) { throw "Training failed" }
    & $runtime bench.py
    if ($LASTEXITCODE) { throw "Evaluation failed" }
} finally {
    Pop-Location
}
