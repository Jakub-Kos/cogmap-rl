"""Analysis of the parquet files written by probe_data.py: does the LSTM output hold a map?

    python analyze_probe.py "data/probe/*.parquet"
    python analyze_probe.py "data/probe/*.parquet" --isomap figures/isomap.png --summary data/probe/summary.csv

For every file (one trained model):
  * ridge regression from the features to the position (x, y) in metres, with 100 m blocks of the city left out of
    the fit ("unseen") and the rest ("seen"). Same method as city_train.py / unseen.py.
  * the same regression to the PREVIOUS position (does the state remember where the agent came from?).
  * sRSA: Spearman correlation between the cosine distance of two states and the distance between their positions.
  * controls: constant guess (ignores the features) and the LSTM input (no memory), if the file has `in*` columns.
  * error of the LSTM output by difficulty and by step number inside the episode (a map that is built from
    memory should get better as the episode goes on).
Fit and test rows are split by episode (= start position, shared by all difficulties), so the two sets never
contain the same walk.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

FOLDS, BLOCK_M, PAIRS = 5, 100.0, 200_000
LAMBDAS = np.logspace(-5, 2, 15)
STEP_BINS = [-1, 9, 29, 99, 10**9]
STEP_LABELS = ["0-9", "10-29", "30-99", "100+"]


def columns(df, prefix):
    """Feature columns out0, out1, ... (prefix 'out'), c0, c1, ... or in0, in1, ..."""
    return [c for c in df.columns if re.fullmatch(prefix + r"\d+", c)]


def fold_of(xy):
    bx, by = np.floor(xy / BLOCK_M).astype(int).T
    return (bx + 2 * by) % FOLDS


def ridge(x, y, lambdas):
    """One (weights, mean, scale, y mean) per ridge strength."""
    mean, scale = x.mean(0), x.std(0).clamp_min(0.05)
    z = (x - mean) / scale
    y_mean = y.mean(0)
    gram, cross = z.T @ z / len(z), z.T @ (y - y_mean) / len(z)
    values, vectors = torch.linalg.eigh(gram)
    projected = vectors.T @ cross
    for lam in lambdas:
        yield vectors @ (projected / (values.clamp_min(0) + lam)[:, None]), mean, scale, y_mean


def distance_error(model, x, target):
    w, mean, scale, y_mean = model
    return torch.linalg.norm(((x - mean) / scale) @ w + y_mean - target, dim=1)


def decode(fit_x, fit_y, fit_fold, test_x, test_y, test_fold):
    """Error in metres. unseen: one value per test row (the row's block was left out of the fit).
    seen: mean over the test rows outside the left-out blocks, pooled over folds."""
    unseen = torch.zeros(len(test_x), dtype=torch.float64)
    seen = []
    for f in range(FOLDS):
        left_in = fit_fold != f
        check = fit_fold == (f + 1) % FOLDS          # another group, only to choose the ridge strength
        inner = left_in & ~check
        scores = torch.stack([distance_error(m, fit_x[check], fit_y[check]).mean()
                              for m in ridge(fit_x[inner], fit_y[inner], LAMBDAS)])
        best = LAMBDAS[int(scores.argmin())]
        model = next(ridge(fit_x[left_in], fit_y[left_in], [best]))
        out = test_fold == f
        unseen[out] = distance_error(model, test_x[out], test_y[out])
        seen.append(distance_error(model, test_x[~out], test_y[~out]))
    return unseen.numpy(), torch.cat(seen).mean().item()


def probe(x, target_xy, train, test):
    """x: [N, features] float64 tensor, or None for the constant guess."""
    if x is None:
        x = torch.zeros(len(target_xy), 1, dtype=torch.float64)
    y = torch.tensor(target_xy, dtype=torch.float64)
    fold = torch.from_numpy(fold_of(target_xy))
    tr, te = torch.from_numpy(train), torch.from_numpy(test)
    return decode(x[tr], y[tr], fold[tr], x[te], y[te], fold[te])


def srsa(x, xy):
    i, j = np.random.default_rng(0).integers(len(x), size=(2, PAIRS))
    x = x.numpy()
    unit = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
    cos = 1 - (unit[i] * unit[j]).sum(1)
    return spearmanr(cos, np.linalg.norm(xy[i] - xy[j], axis=1)).statistic


def analyze(path):
    name = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_parquet(path)
    xy = df[["x", "y"]].to_numpy(float)
    prev_ok = df["prev_x"].notna().to_numpy()
    prev_xy = np.nan_to_num(df[["prev_x", "prev_y"]].to_numpy(float))
    train = df["episode"].to_numpy() % 2 == 0
    test = ~train

    feats = {"constant guess": None}
    for label, prefix in (("input (fc1)", "in"), ("LSTM output", "out"), ("cell c", "c")):
        cols = columns(df, prefix)
        if cols:
            feats[label] = torch.tensor(df[cols].to_numpy(np.float64))

    rows, output_error = [], None
    for label, x in feats.items():
        unseen, seen = probe(x, xy, train, test)
        prev_unseen, _ = probe(x, prev_xy, train & prev_ok, test & prev_ok)
        rows.append({"model": name, "features": label, "unseen_m": unseen.mean(),
                     "median_m": np.median(unseen), "seen_m": seen,
                     "prev_unseen_m": prev_unseen.mean(),
                     "sRSA": srsa(x, xy) if x is not None else np.nan})
        if label == "LSTM output":
            output_error = unseen

    result = pd.DataFrame(rows)
    by_difficulty = by_step = None
    if output_error is not None:
        t = df.loc[test, ["difficulty", "step"]].reset_index(drop=True)
        t["error_m"] = output_error
        t["step_bin"] = pd.cut(t["step"], STEP_BINS, labels=STEP_LABELS)
        by_difficulty = t.groupby("difficulty", sort=False)["error_m"].mean()
        by_step = t.groupby("step_bin", observed=True)["error_m"].mean()
    success = df.groupby(["difficulty", "episode"], sort=False)["success"].max().groupby("difficulty", sort=False).mean()
    return name, df, result, by_difficulty, by_step, success


def report(name, df, result, by_difficulty, by_step, success):
    n_train = int((df["episode"] % 2 == 0).sum())
    print(f"\n=== {name}: {len(df)} steps, {df['episode'].nunique()} start positions "
          f"({n_train} fit rows, {len(df) - n_train} test rows) ===")
    print("success rate per difficulty: " + ", ".join(f"{k} {v:.0%}" for k, v in success.items()))
    print(result.drop(columns="model").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if by_difficulty is not None:
        print("LSTM output, unseen error (m) by difficulty: " + ", ".join(f"{k} {v:.0f}" for k, v in by_difficulty.items()))
        print("LSTM output, unseen error (m) by step:       " + ", ".join(f"{k} {v:.0f}" for k, v in by_step.items()))


def colours(xy, low, high):
    """West-east runs blue to red, south-north changes the green."""
    x, y = ((xy - low) / (high - low)).T
    return np.clip(np.stack([0.1 + 0.85 * x, 0.15 + 0.7 * y, 0.95 - 0.8 * x], axis=1), 0, 1)


def fit_to_map(points, xy):
    """One rigid fit (rotation / mirror / scale) of the embedding onto the real map; Isomap's orientation is arbitrary."""
    a, b = points - points.mean(0), xy - xy.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    return a @ (u @ vt) * (s.sum() / (a ** 2).sum())


FEATURE_LABELS = {"out": ("LSTM output", "LSTM output (h)"), "in": ("input (fc1)", "LSTM input (fc1)"),
                  "c": ("cell c", "cell state c")}


def average_by_origin(df, prefix, min_step):
    """One point per (start node, node): mean of the features over every visit of that node in the episodes that
    started at that origin (all difficulties and revisits). Nothing is sampled."""
    cols = columns(df, prefix)
    d = df[df["step"] >= min_step]                       # the first steps are made with an almost empty memory
    g = d.groupby(["node"], sort=False)
    h = g[cols].mean().to_numpy(np.float32)
    xy = g[["x", "y"]].first().to_numpy(float)
    return h, xy, int(g.size().sum())


def plot_isomap(paths, out_png, summary=None, features=("out",), min_step=20, max_points=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import Isomap

    first = pd.read_parquet(paths[0], columns=["node", "x", "y"])
    nodes = first.drop_duplicates("node")[["x", "y"]].to_numpy(float)
    low, high = nodes.min(0), nodes.max(0)

    panels = [(path, feat) for path in paths for feat in features]
    n_panels = len(panels) + 1
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    axes[0].scatter(*nodes.T, c=colours(nodes, low, high), s=6)
    axes[0].set_title("Visited places (colour key)")

    for ax, (path, feat) in zip(axes[1:], panels):
        name = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_parquet(path)
        if not columns(df, feat):
            ax.text(0.5, 0.5, f"no '{feat}*' columns\nin this file", ha="center", va="center", transform=ax.transAxes)
            print(f"[isomap] {name}: no {feat}* columns")
            continue
        h, xyk, n_visits = average_by_origin(df, feat, min_step)     # all averaged points, no sampling
        label_summary, label_title = FEATURE_LABELS[feat]
        title = name if len(features) == 1 else f"{name}\n[{label_title}]"
        if summary is not None:
            row = summary[(summary["model"] == name) & (summary["features"] == label_summary)]
            if len(row):
                title += f"\nunseen {row['unseen_m'].iloc[0]:.0f} m, sRSA {row['sRSA'].iloc[0]:.2f}"
        ax.set_title(title, fontsize=9)

        # cleaning: zero-norm rows (cosine is undefined), duplicates, constant output
        ok = np.linalg.norm(h, axis=1) > 1e-6
        h, xyk = h[ok], xyk[ok]
        if len(h) < 300 or h.std(0).max() < 1e-4:
            ax.text(0.5, 0.5, "constant output\n(no information)", ha="center", va="center",
                    transform=ax.transAxes)
            print(f"[isomap] {name} [{feat}]: output is (almost) constant, panel skipped")
            continue
        try:
            h, first_idx = np.unique(h.round(5), axis=0, return_index=True)
            xyk = xyk[first_idx]
            if len(h) < 300:
                raise ValueError(f"only {len(h)} distinct states")
            if max_points and len(h) > max_points:
                keep = np.sort(np.random.default_rng(0).choice(len(h), max_points, replace=False))
                h, xyk = h[keep], xyk[keep]
            n = len(h)
            print(f"[isomap] {name} [{feat}]: {n} averaged points (from {n_visits} visits)")
            if n > 10000:
                print(f"[isomap]   warning: Isomap needs several N x N matrices; {n} points is about "
                      f"{3 * 8 * n * n / 1e9:.0f} GB of memory. Use --max-points if it runs out.")
            emb = Isomap(n_neighbors=min(150, n - 1), n_components=2, metric="cosine",
                         eigen_solver="dense").fit_transform(h)
        except Exception as error:
            ax.text(0.5, 0.5, f"Isomap failed\n{type(error).__name__}", ha="center", va="center",
                    transform=ax.transAxes)
            print(f"[isomap] {name} [{feat}]: {type(error).__name__}: {error}")
            continue
        placed = fit_to_map(emb, xyk)
        ax.scatter(*placed.T, c=colours(xyk, low, high), s=5, linewidths=0)
    for ax in axes:
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("saved", out_png)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help="parquet files, globs allowed")
    p.add_argument("--isomap", default=None, help="also write an Isomap figure (needs scikit-learn, matplotlib)")
    p.add_argument("--summary", default=None, help="write the table of all models to this CSV")
    p.add_argument("--features", nargs="+", default=["out"], choices=["out", "in", "c"],
                   help="which columns to project: out (LSTM output h), in (LSTM input), c (cell state)")
    p.add_argument("--min-step", type=int, default=20, help="ignore the first steps of each episode in the Isomap")
    p.add_argument("--max-points", type=int, default=0,
                   help="0 = project every averaged point; otherwise random subset after averaging (memory)")
    args = p.parse_args()
    paths = [x for arg in args.files for x in sorted(glob.glob(arg))]
    if not paths:
        raise SystemExit("no parquet files found")

    tables = []
    for path in paths:
        name, df, result, by_difficulty, by_step, success = analyze(path)
        report(name, df, result, by_difficulty, by_step, success)
        tables.append(result)
    summary = pd.concat(tables, ignore_index=True)

    print("\n=== summary: LSTM output vs controls (unseen error in metres, lower is better) ===")
    wide = summary.pivot(index="model", columns="features", values="unseen_m")
    wide["sRSA (output)"] = summary[summary["features"] == "LSTM output"].set_index("model")["sRSA"]
    wide["prev pos (output)"] = summary[summary["features"] == "LSTM output"].set_index("model")["prev_unseen_m"]
    print(wide.to_string(float_format=lambda v: f"{v:.2f}"))

    if args.summary:
        os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
        summary.to_csv(args.summary, index=False)
        print("saved", args.summary)
    if args.isomap:
        os.makedirs(os.path.dirname(args.isomap) or ".", exist_ok=True)
        plot_isomap(paths, args.isomap, summary, tuple(args.features), args.min_step, args.max_points)


if __name__ == "__main__":
    main()
