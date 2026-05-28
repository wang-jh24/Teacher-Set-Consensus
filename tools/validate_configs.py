import argparse
import ast
import glob
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAST_DATAFREE = ROOT / "external" / "Fast-Datafree"
if not FAST_DATAFREE.exists():
    FAST_DATAFREE = ROOT.parent / "Fast-Datafree-main"
REGISTRY = FAST_DATAFREE / "registry.py"


def registry_dict_keys(source, dict_name):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == dict_name and isinstance(node.value, ast.Dict):
                    keys = []
                    for key in node.value.keys:
                        if isinstance(key, ast.Str):
                            keys.append(key.s)
                    return set(keys)
    return set()


def registry_dataset_names(source):
    return set(re.findall(r"name\s*==\s*['\"]([^'\"]+)['\"]", source))


def load(path):
    with open(path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Validate TSC JSON configs against the local Fast-Datafree registry.")
    parser.add_argument("paths", nargs="*", default=["configs/**/*.json"])
    args = parser.parse_args()

    files = []
    for pattern in args.paths:
        files.extend(glob.glob(pattern, recursive=True))
    files = sorted(set(files))

    ok = True
    source = REGISTRY.read_text()
    known_datasets = registry_dict_keys(source, "NORMALIZE_DICT") | registry_dataset_names(source)
    known_models = (
        registry_dict_keys(source, "MODEL_DICT")
        | registry_dict_keys(source, "IMAGENET_MODEL_DICT")
        | registry_dict_keys(source, "SEGMENTATION_MODEL_DICT")
    )

    for path in files:
        cfg = load(path)
        if "dataset" in cfg and cfg["dataset"] not in known_datasets:
            print("[ERROR] %s: unsupported dataset %r" % (path, cfg["dataset"]))
            ok = False
        names = []
        names.extend(cfg.get("teachers", []))
        if cfg.get("student"):
            names.append(cfg["student"])
        if cfg.get("holdout_teacher"):
            names.append(cfg["holdout_teacher"])
        if "teacher_pool" in cfg:
            names.extend(cfg["teacher_pool"].keys())
        for name in names:
            if name not in known_models:
                print("[ERROR] %s: unsupported model %r" % (path, name))
                ok = False
    if not ok:
        raise SystemExit(1)
    print("Validated %d config files." % len(files))


if __name__ == "__main__":
    main()
