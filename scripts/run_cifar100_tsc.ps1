$ROOT = Split-Path -Parent $PSScriptRoot
Set-Location $ROOT

python main_tsc.py `
  --dataset cifar100 `
  --data_root ./data `
  --teachers resnet34 resnet50 mobilenetv2 `
  --teacher_ckpts ./checkpoints/pretrained/cifar100_resnet34.pth ./checkpoints/pretrained/cifar100_resnet50.pth ./checkpoints/pretrained/cifar100_mobilenetv2.pth `
  --student resnet18 `
  --epochs 200 `
  --ep_steps 400 `
  --kd_steps 400 `
  --g_steps 100 `
  --batch_size 128 `
  --synthesis_batch_size 128 `
  --oh 1.0 `
  --bn 1.0 `
  --con 1.0 `
  --admit soft `
  --reliability_kd `
  --save_dir ./checkpoints/tsc-cifar100-r34-r50-mbv2-r18
