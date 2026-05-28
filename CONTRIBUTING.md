# Contributing

Thanks for your interest in improving Teacher-Set Consensus.

## Development Setup

1. Install Python dependencies with `pip install -r requirements.txt`.
2. Initialize external dependencies with `git submodule update --init --recursive`.
3. Prepare datasets and teacher checkpoints outside Git-tracked files.
4. Run `python tools/validate_configs.py` before launching large experiments.

## Pull Requests

- Keep changes focused and easy to review.
- Include the exact command used for any experiment or validation result.
- Do not commit datasets, checkpoints, generated samples, logs, or private paths.
- Update `README.md` or `results/README.md` when adding new configs, scripts, or reported metrics.

## Reporting Issues

When reporting a bug, include:

- operating system and Python version
- PyTorch/TorchVision/CUDA versions
- command line or config files used
- full traceback or relevant log excerpt
- whether `external/Fast-Datafree` is initialized as a submodule
