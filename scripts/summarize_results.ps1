$ROOT = Split-Path -Parent $PSScriptRoot
Set-Location $ROOT

python tools/summarize_results.py --root checkpoints/tsc --out results/summary.csv
