# Full reproduction of the report results. Usage: powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1 [-Jobs 4]
# Settings are the defaults of the code, exported to configs/. Output goes to data/ and results/.
param([int]$Jobs = 4)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:PYTHONUTF8 = "1"
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
function Invoke-Step { & $py @args; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }
Invoke-Step -m scripts.export_configs
Invoke-Step -m experiments.study --stage simulate --jobs $Jobs            # (a) 90 logs; finished logs are skipped
Invoke-Step -m experiments.study --stage evaluate --jobs $Jobs            # (b) DR, Drupt, stage 1-2 (batch)
Invoke-Step -m experiments.study --stage report
Invoke-Step -m experiments.study_extras --stage causal --jobs $Jobs       # (b) causal mode
Invoke-Step -m experiments.study_extras --stage constraints --jobs $Jobs  # (c) SOC constraints and multipliers
Invoke-Step -m experiments.study_extras --stage report
Invoke-Step -m experiments.convergence --cvxpy                              # (d) KKT, duality gap, ADMM vs CVXPY
Invoke-Step -m figures.make_paper_figures                                   # (e) figures
Invoke-Step -m figures.render_scene
Invoke-Step -m scripts.compare_reference
