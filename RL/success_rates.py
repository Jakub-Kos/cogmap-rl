"""Success rate of every model, read from the parquet files written by probe_data.py.

    python success_rates.py "data/probe/*.parquet"
    python success_rates.py "data/probe/*.parquet" --csv data/probe/success.csv

Uses the columns `episode`, `difficulty`, `step` and `success` (the same ones analyze_probe.py uses).
An episode counts as a success if `success` is true at any of its steps.
The rate depends on the epsilon used in probe_data.py (--epsilon), so compare models generated with the same one.
"""

import argparse
import glob
import os

import pandas as pd


def episodes_of(path):
    name = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_parquet(path, columns=["episode", "difficulty", "step", "success"])
    ep = df.groupby(["difficulty", "episode"], sort=False).agg(
        success=("success", "max"), steps=("step", lambda s: s.max() + 1)).reset_index()
    ep["success"] = ep["success"].astype(bool)
    ep.insert(0, "model", name)
    return ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help="parquet files, globs allowed")
    p.add_argument("--csv", default=None, help="write the long table (model, difficulty) to this CSV")
    args = p.parse_args()
    paths = [x for arg in args.files for x in sorted(glob.glob(arg))]
    if not paths:
        raise SystemExit("no parquet files found")

    ep = pd.concat([episodes_of(x) for x in paths], ignore_index=True)

    # one row per (model, difficulty): rate, number of episodes, mean steps of the successful ones
    long = ep.groupby(["model", "difficulty"], sort=False).apply(
        lambda g: pd.Series({"episodes": len(g), "success_rate": g["success"].mean(),
                             "mean_steps_success": g.loc[g["success"], "steps"].mean(),
                             "mean_steps_all": g["steps"].mean()}), include_groups=False).reset_index()

    order = list(dict.fromkeys(ep["difficulty"]))
    wide = long.pivot(index="model", columns="difficulty", values="success_rate")[order]
    wide["ALL"] = ep.groupby("model")["success"].mean()
    wide["steps (successes)"] = ep[ep["success"]].groupby("model")["steps"].mean()
    n = ep.groupby("model").size()
    wide.insert(0, "episodes", n)

    shown = wide.sort_values("ALL", ascending=False).copy()
    for c in order + ["ALL"]:
        shown[c] = (shown[c] * 100).map("{:.0f}%".format)
    shown["steps (successes)"] = shown["steps (successes)"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}")
    print("success rate per model and difficulty (sorted by overall rate)")
    print(shown.to_string())

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        long.to_csv(args.csv, index=False)
        print("saved", args.csv)


if __name__ == "__main__":
    main()
