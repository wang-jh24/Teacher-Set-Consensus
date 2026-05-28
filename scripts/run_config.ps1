param(
  [Parameter(Mandatory=$true)][string]$Config,
  [int]$Gpu = 0
)

$ROOT = Split-Path -Parent $PSScriptRoot
Set-Location $ROOT
python main_tsc.py --config $Config --gpu $Gpu
