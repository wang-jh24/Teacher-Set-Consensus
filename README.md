# Teacher-Set Consensus

Official research code for **Teacher-Set Consensus as a Plug-in for Data-Free Knowledge Distillation**.

Teacher-Set Consensus (TSC) is a plug-in for generator-based data-free knowledge distillation (DFKD). It replaces single-teacher surrogate supervision with a teacher set, then uses teacher agreement, disagreement, and per-sample reliability to generate synthetic samples and train a student model more robustly.

## Highlights

- **Consensus-guided generation** optimizes synthetic samples against a teacher set rather than a single teacher.
- **Conflict-aware sample admission** scores generated samples with ensemble confidence, teacher Jensen-Shannon conflict, and augmentation instability.
- **Reliability-weighted distillation** builds per-sample teacher targets and down-weights unreliable synthetic samples.
- **Reproducible experiment configs** cover main CIFAR-100/Tiny-ImageNet runs, teacher subsets, hold-out teachers, and ablations.

## Repository Layout

```text
.
|-- main_tsc.py                  # training and evaluation entry point
|-- tsc/
|   |-- consensus.py             # teacher-set targets, reliability, and KD losses
|   `-- synthesizer.py           # TSC generator-based synthetic image pipeline
|-- configs/                     # base, pool, generated, and ablation configs
|-- scripts/                     # PowerShell launchers for Windows experiments
|-- tools/                       # config validation, experiment generation, summaries
|-- results/README.md            # table/figure reproduction guide
|-- external/README.md           # external Fast-Datafree dependency notes
|-- THIRD_PARTY.md               # third-party source policy
`-- requirements.txt
```

## Requirements

This code is tested around the Fast-Datafree codebase and PyTorch-style CIFAR/Tiny-ImageNet training.

- Python 3.8+
- PyTorch and TorchVision compatible with your CUDA driver
- A CUDA GPU is recommended for full experiments
- Git with submodule support

Install Python dependencies:

```bash
pip install -r requirements.txt
```

For a GPU machine, install the PyTorch/TorchVision wheel that matches your CUDA version before or while installing the requirements. See the official PyTorch installation selector for the exact command.

## External Dependency

TSC is implemented as a plug-in around [Fast-Datafree](https://github.com/zju-vipa/Fast-Datafree). The release layout expects it as a submodule:

```bash
git submodule update --init --recursive
```

Expected path:

```text
external/Fast-Datafree
```

For this local workspace only, `main_tsc.py` also falls back to a sibling directory:

```text
../Fast-Datafree-main
```

This fallback makes local development easier, but GitHub users should prefer the submodule layout.

## Data and Checkpoints

Datasets are not included in this repository. By default, configs use:

```text
./data
```

Teacher checkpoints are also not included. Put pretrained teacher weights under:

```text
./checkpoints/pretrained
```

Default CIFAR-100 teacher checkpoints referenced by `configs/base_cifar100.json`:

```text
checkpoints/pretrained/cifar100_resnet34.pth
checkpoints/pretrained/cifar100_resnet50.pth
checkpoints/pretrained/cifar100_mobilenetv2.pth
```

You can change checkpoint paths either in JSON configs or through `--teacher_ckpts`.

## Quick Start

Validate the JSON configs against the local Fast-Datafree registry:

```bash
python tools/validate_configs.py
```

Run the CIFAR-100 TSC config:

```bash
python main_tsc.py --config configs/base_cifar100.json
```

Windows PowerShell launcher:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_config.ps1 -Config configs/base_cifar100.json
```

Evaluate a saved student:

```bash
python main_tsc.py --config configs/base_cifar100.json --resume checkpoints/tsc/cifar100_main/best.pth --evaluate_only
```

## Configuration

Configs are JSON files and may be merged left to right:

```bash
python main_tsc.py --config configs/base_cifar100.json configs/ablations/wo_reliability_kd.json
```

Later config files override earlier ones. Explicit CLI values override config values.

Important options:

| Option | Meaning |
| --- | --- |
| `--teachers` | teacher architecture names from the Fast-Datafree registry |
| `--teacher_ckpts` | teacher checkpoint paths in the same order as `--teachers` |
| `--student` | student architecture name |
| `--con` | teacher-set JS consensus weight during generation |
| `--admit` | sample admission mode: `soft`, `topq`, `threshold`, or `none` |
| `--keep_ratio` | retained sample ratio for `topq` admission |
| `--reliability_kd` | enable reliability-weighted student KD |
| `--reliability_conflict` | conflict penalty in reliability scoring |
| `--reliability_aug` | augmentation-instability penalty in reliability scoring |
| `--teacher_weighting` | teacher target weighting: `full`, `uniform`, `confidence`, `entropy`, `agreement` |
| `--generation_weighting` | teacher weighting strategy during generator optimization |

## Reproducing Experiments

Generate teacher-subset configs:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\generate_teacher_subsets.ps1
```

Run generated configs:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_generated.ps1 -Manifest configs/generated/cifar100_k3/manifest.json
```

Generate hold-out teacher configs:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\generate_holdout.ps1
```

Summarize finished runs:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\summarize_results.ps1
```

This writes:

```text
results/summary.csv
```

See `results/README.md` for table- and figure-level reproduction notes.

## Outputs

Each run writes to `save_dir`:

- `args.json`: resolved configuration
- `metrics.jsonl`: epoch-level metrics
- `last.pth`: latest student checkpoint
- `best.pth`: best student checkpoint by validation Acc@1
- `synthetic/`: generated image pool used by the synthesizer

Large outputs are ignored by Git. Keep datasets, pretrained teachers, generated samples, and checkpoints outside commits unless you intentionally publish them through a release or artifact service.

## License

No open-source license is granted at this stage. The external Fast-Datafree dependency remains governed by its own license and citation requirements.
