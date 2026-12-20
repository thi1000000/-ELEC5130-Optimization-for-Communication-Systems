# Short reproduction: tests, two simulations, evaluation, solver validation.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:PYTHONUTF8 = "1"
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
function Invoke-Step { & $py @args; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }
Invoke-Step -m pytest -q
Invoke-Step -m scripts.quick_check
Invoke-Step -m experiments.convergence --cond lawn_u0.1 --cvxpy
