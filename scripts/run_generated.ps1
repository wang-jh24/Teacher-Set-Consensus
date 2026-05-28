param(
  [Parameter(Mandatory=$true)][string]$Manifest,
  [int]$Gpu = 0
)

$ROOT = Split-Path -Parent $PSScriptRoot
Set-Location $ROOT
$items = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
foreach ($item in $items) {
  Write-Host "Running $($item.config)"
  python main_tsc.py --config $item.config --gpu $Gpu
}
