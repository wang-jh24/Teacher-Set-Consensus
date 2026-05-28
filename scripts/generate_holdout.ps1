$ROOT = Split-Path -Parent $PSScriptRoot
Set-Location $ROOT

python tools/make_experiments.py `
  --pool configs/teacher_pool_cifar100.json `
  --out configs/generated/cifar100_holdout `
  --k 3 `
  --seeds 1 2 3 `
  --include_holdout
