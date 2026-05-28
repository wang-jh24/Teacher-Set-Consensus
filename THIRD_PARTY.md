# Third-Party Code

This repository reuses the model registry, datasets, generator, hooks, metrics, and utilities from:

- **Fast-Datafree**
- Repository: https://github.com/zju-vipa/Fast-Datafree
- Paper: *Up to 100x Faster Data-free Knowledge Distillation*, AAAI 2022

The paper-release layout should include Fast-Datafree as a submodule under:

```text
external/Fast-Datafree
```

The current local fallback path is:

```text
../Fast-Datafree-main
```

When publishing, keep the original Fast-Datafree license and citation files with the submodule. Do not copy or silently modify upstream files unless the changes are documented as patches.
