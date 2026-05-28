import argparse
import csv
import glob
import json
import os


def read_last(path):
    last = None
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                last = json.loads(line)
    return last


def main():
    parser = argparse.ArgumentParser(description="Summarize TSC metrics.jsonl files into CSV.")
    parser.add_argument("--root", default="checkpoints/tsc")
    parser.add_argument("--out", default="results/summary.csv")
    args = parser.parse_args()

    rows = []
    for path in glob.glob(os.path.join(args.root, "**", "metrics.jsonl"), recursive=True):
        row = read_last(path)
        if row is None:
            continue
        args_path = os.path.join(os.path.dirname(path), "args.json")
        if os.path.exists(args_path):
            with open(args_path, "r") as f:
                cfg = json.load(f)
            row["dataset"] = cfg.get("dataset")
            row["student"] = cfg.get("student")
            row["teachers"] = "+".join(cfg.get("teachers", []))
            row["holdout_teacher"] = cfg.get("holdout_teacher", "")
            row["seed"] = cfg.get("seed")
            row["admit"] = cfg.get("admit")
            row["teacher_weighting"] = cfg.get("teacher_weighting")
            row["generation_weighting"] = cfg.get("generation_weighting")
            row["reliability_kd"] = cfg.get("reliability_kd")
        row["run_dir"] = os.path.dirname(path).replace("\\", "/")
        rows.append(row)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fieldnames = sorted(set(k for row in rows for k in row.keys()))
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote %d rows to %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
