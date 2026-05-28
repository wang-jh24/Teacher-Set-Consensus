# External Dependencies

The intended layout for the paper release is:

```text
external/Fast-Datafree
```

This path should be a git submodule pointing to:

```text
https://github.com/zju-vipa/Fast-Datafree.git
```

On this machine `git` is not available, so the submodule was declared in `.gitmodules` but not initialized. In a normal development environment, run:

```bash
git submodule update --init --recursive
```

For local compatibility, `main_tsc.py` also falls back to the sibling reference folder:

```text
../Fast-Datafree-main
```
