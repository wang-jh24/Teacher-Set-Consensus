# Reproducing Paper Tables and Figures

All runs write:

- `args.json`: resolved training configuration.
- `metrics.jsonl`: one JSON row per epoch.
- `last.pth` and `best.pth`: student checkpoints.

After experiments finish, collect the final epoch of every run:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\summarize_results.ps1
```

This creates:

```text
results/summary.csv
```

## Table 1: Main Universality Results

Purpose: compare Base, Naive-MT, and TSC on CIFAR-100 and Tiny-ImageNet.

TSC commands:

```powershell
python main_tsc.py --config configs/base_cifar100.json
python main_tsc.py --config configs/base_tinyimagenet.json
```

For Base and Naive-MT, use the same teacher checkpoints and training budget:

- Base: run with one teacher.
- Naive-MT: run with `--teacher_weighting uniform --generation_weighting uniform --con 0 --disable_reliability_kd --admit none`.
- Ours: use `configs/base_*.json`.

Report from `summary.csv`:

- `acc1`
- `best_acc1`
- mean and std over teacher subsets and seeds

## Figure 1: Teacher Subset Robustness

Generate all K=3 teacher subsets from the five-teacher pool:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\generate_teacher_subsets.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\run_generated.ps1 -Manifest configs/generated/cifar100_k3/manifest.json
```

Use `results/summary.csv` to plot:

- x-axis: method variant
- y-axis: `acc1` or `best_acc1`
- box groups: teacher subsets

Report:

- mean
- std
- median
- worst-case accuracy

## Table 2 and Figure 2: Training Stability

Use any main or teacher-subset run. `metrics.jsonl` contains:

- `acc1`
- `best_acc1`
- `acc_max`
- `gap`

Table 2 reports final:

- `acc_max`
- `acc1` as last accuracy
- `gap = |acc_max - acc1|`

Figure 2 plots `acc1` over epoch from `metrics.jsonl`.

## Figure 3: Teacher Conflict Distribution

Use columns logged from synthesis:

- `synth_conflict`
- `synth_agreement`
- `synth_reliability`
- `synth_kept_reliability`

Compare Base, Naive-MT, and Ours under the same teacher subset.

## Figure 4: Accepted vs Rejected / Admission Quality

For hard admission:

```powershell
python main_tsc.py --config configs/base_cifar100.json --admit topq --keep_ratio 0.75
```

Use:

- `synth_kept_ratio`
- `synth_reliability`
- `synth_kept_reliability`

The code logs retained quality. If rejected-sample histograms are needed for a camera-ready appendix, extend `TeacherSetConsensusSynthesizer._admit` to dump per-sample reliability arrays.

## Table 3: Hold-Out Teacher Transfer

Generate configs with held-out teachers:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\generate_holdout.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\run_generated.ps1 -Manifest configs/generated/cifar100_holdout/manifest.json
```

Report:

- `holdout_conf`
- `holdout_agreement`
- `holdout_entropy`
- `holdout_student_agreement`

## Figure 5: Diversity vs Reliability

Reliability side:

- `synth_reliability`
- `synth_conflict`
- `synth_agreement`

Diversity side is not computed by default because FID/KID feature extractors vary by setup. For the paper, compute FID/KID from generated images under each run directory:

```text
checkpoints/tsc/**/synthetic
```

## Table 4: Homogeneous vs Heterogeneous Teacher Sets

Edit `configs/teacher_pool_cifar100.json` or create explicit configs:

- homogeneous: ResNet-18, ResNet-34, ResNet-50
- heterogeneous: ResNet-34, MobileNetV2, VGG-13 or WRN-40-2

Run each with three seeds and compare `acc1`, `synth_conflict`, and `gap`.

## Figure 6: Number of Teachers Scaling

Generate configs for K=1, K=2, K=3, K=4:

```powershell
python tools/make_experiments.py --pool configs/teacher_pool_cifar100.json --out configs/generated/cifar100_k1 --k 1 --seeds 1 2 3
python tools/make_experiments.py --pool configs/teacher_pool_cifar100.json --out configs/generated/cifar100_k2 --k 2 --seeds 1 2 3
python tools/make_experiments.py --pool configs/teacher_pool_cifar100.json --out configs/generated/cifar100_k3 --k 3 --seeds 1 2 3
python tools/make_experiments.py --pool configs/teacher_pool_cifar100.json --out configs/generated/cifar100_k4 --k 4 --seeds 1 2 3
```

Run generated manifests and plot `acc1` vs K.

## Table 5-8: Ablations

Use `configs/base_cifar100.json` plus one ablation config. Config files are merged left to right:

Provided ablation fragments:

- `configs/ablations/wo_consensus_generation.json`
- `configs/ablations/wo_admission.json`
- `configs/ablations/wo_reliability_kd.json`
- `configs/ablations/w_uniform_target.json`
- `configs/ablations/w_entropy_target.json`
- `configs/ablations/w_agreement_target.json`
- `configs/ablations/topq_admission.json`

Equivalent CLI examples:

```powershell
python main_tsc.py --config configs/base_cifar100.json --con 0 --generation_weighting uniform
python main_tsc.py --config configs/base_cifar100.json --admit none
python main_tsc.py --config configs/base_cifar100.json --disable_reliability_kd
python main_tsc.py --config configs/base_cifar100.json --teacher_weighting uniform
python main_tsc.py --config configs/base_cifar100.json --teacher_weighting entropy
python main_tsc.py --config configs/base_cifar100.json --teacher_weighting agreement
python main_tsc.py --config configs/base_cifar100.json --admit topq --keep_ratio 0.75
```

Fragment example:

```powershell
python main_tsc.py --config configs/base_cifar100.json configs/ablations/wo_reliability_kd.json
```

## Table 9: Computational Overhead

Use stdout timing and final logs:

- synthesis cost printed as `[TSC] cost=...`
- total elapsed printed as `[Done] elapsed=...`
- extra teacher forward count is proportional to `len(teachers)` during generation, admission, KD, and hold-out evaluation
- peak GPU memory should be measured externally with `nvidia-smi` or PyTorch memory stats in your cluster script
