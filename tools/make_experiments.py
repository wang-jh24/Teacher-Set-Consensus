import argparse
import itertools
import json
import os
from copy import deepcopy


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description="Generate TSC experiment configs from a teacher pool.")
    parser.add_argument("--pool", default="configs/teacher_pool_cifar100.json")
    parser.add_argument("--out", default="configs/generated/cifar100")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--students", nargs="+", default=None)
    parser.add_argument("--include_holdout", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    base = load_json(args.pool)
    pool = base.pop("teacher_pool")
    names = sorted(pool.keys())
    students = args.students or [base["student"]]

    count = 0
    manifest = []
    for subset in itertools.combinations(names, args.k):
        holdouts = [None]
        if args.include_holdout:
            holdouts.extend([name for name in names if name not in subset])
        for holdout in holdouts:
            for student in students:
                for seed in args.seeds:
                    cfg = deepcopy(base)
                    cfg["teachers"] = list(subset)
                    cfg["teacher_ckpts"] = [pool[name] for name in subset]
                    cfg["student"] = student
                    cfg["seed"] = seed
                    tag = "teachers-" + "-".join(subset) + "_student-" + student + "_seed-%d" % seed
                    if holdout is not None:
                        cfg["holdout_teacher"] = holdout
                        cfg["holdout_ckpt"] = pool[holdout]
                        tag += "_holdout-" + holdout
                    cfg["save_dir"] = "./checkpoints/tsc/generated/" + tag
                    path = os.path.join(args.out, tag + ".json")
                    dump_json(path, cfg)
                    manifest.append({"config": path.replace("\\", "/"), "tag": tag})
                    count += 1
                    if args.limit and count >= args.limit:
                        dump_json(os.path.join(args.out, "manifest.json"), manifest)
                        print("Wrote %d configs to %s" % (count, args.out))
                        return

    dump_json(os.path.join(args.out, "manifest.json"), manifest)
    print("Wrote %d configs to %s" % (count, args.out))


if __name__ == "__main__":
    main()
