"""Where does the decoder put the places it was not fitted on? (whole city, masked runs: 256 units vs 512 units)

    cd replication; ../.venv/bin/python -W ignore city_decoded.py decoded_h512.png

Same test as the 'unseen' column of the run logs (city_train.blocks_error): ridge regression from the hidden state to
(x, y), fitted on a walk without the steps spent in the left-out 100 m blocks, scored on a second walk inside them.
Here we keep the predictions instead of only their mean error. Every dot is one step of the test walk inside a left-out
block. It is drawn where the decoder puts it, coloured by where the agent really was, with a thin line to the true
place. The mean error is recomputed and printed next to the number in the log so the two can be compared.
"""

import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

import city_train as ct
from city_isomap import colours

WORLD = "city_full.npz"
RUNS = [
    ("256 units, 600 steps (best seed)", "City-city_full-Masked-s2", 256, 2),
    ("512 units, seed 1", "City-city_full-Masked-seq600-h512-s1", 512, 1),
    ("512 units, seed 2", "City-city_full-Masked-seq600-h512-s2", 512, 2),
    ("512 units, seed 3", "City-city_full-Masked-seq600-h512-s3", 512, 3),
]
SHOWN = 500


def unseen_predictions(fit_x, fit_xy, test_x, test_xy):
    """As ct.blocks_error, but returns (true, predicted) for the steps inside the left-out blocks."""
    fit_fold, test_fold = ct.fold_of(fit_xy), ct.fold_of(test_xy)
    y, test_y = torch.tensor(fit_xy), torch.tensor(test_xy)

    def predict(model, x):
        w, mean, scale, y_mean = model
        return ((x - mean) / scale) @ w + y_mean

    true, guess = [], []
    for f in range(ct.FOLDS):
        left_in, check = fit_fold != f, fit_fold == (f + 1) % ct.FOLDS
        inner = left_in & ~check
        scores = [torch.linalg.norm(predict(m, fit_x[check]) - y[check], dim=1).mean()
                  for m in ct.ridge(fit_x[inner], y[inner], ct.LAMBDAS)]
        model = next(ct.ridge(fit_x[left_in], y[left_in], [ct.LAMBDAS[int(np.argmin(scores))]]))
        out = test_fold == f
        true.append(test_y[out])
        guess.append(predict(model, test_x[out]))
    return torch.cat(true).numpy(), torch.cat(guess).numpy()


def logged(folder):
    rows = re.findall(r"^\s*sequences 100000\s+\S+\s+\S+\s+([\d.]+)", Path(f"runs/logs/{folder}.log").read_text(), re.M)
    return float(rows[-1])


def main():
    out = sys.argv[1]
    warnings.simplefilter("ignore")
    world_file = WORLD if Path(WORLD).exists() else f"runs/city/{WORLD}"
    world = ct.World(world_file)
    evaluation = ct.Evaluation(world)
    low, high = world.xy.min(0), world.xy.max(0)
    segments = {tuple(sorted((world.node[s], world.node[m]))) for s, row in enumerate(world.moves) for m in row[row >= 0]}

    fig, axes = plt.subplots(1, len(RUNS), figsize=(5 * len(RUNS), 5.4))
    for ax, (label, folder, units, seed) in zip(axes, RUNS):
        torch.manual_seed(seed)
        net = ct.make_net(world, units, "Masked")
        net.pRNN.load_state_dict(torch.load(f"runs/city/{folder}/weights.pt", weights_only=True))
        features, states = [], []
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(1000)
            for s, a in evaluation.walks:
                obs, act = world.tensors(s, a)
                _, _, h = net.predict(obs, act)
                h = h.mean(dim=0).double()
                features.append(h)
                states.append(s[: len(h)])
        xy = [world.xy[world.node[s]] for s in states]
        true, guess = unseen_predictions(features[0], xy[0], features[1], xy[1])
        error = np.linalg.norm(true - guess, axis=1)
        print(f"{label}: recomputed unseen error {error.mean():.1f} m, log {logged(folder):.1f} m, "
              f"median {np.median(error):.1f} m, {len(error)} steps", flush=True)

        for a, b in segments:
            ax.plot(*world.xy[[a, b]].T, color="0.9", lw=0.6, zorder=1)
        pick = np.random.default_rng(0).choice(len(true), min(SHOWN, len(true)), replace=False)
        for t, g in zip(true[pick], guess[pick]):
            ax.plot(*np.stack([t, g]).T, color="0.6", lw=0.3, zorder=2)
        ax.scatter(*guess[pick].T, c=colours(true[pick], low, high), s=9, linewidths=0, zorder=3)
        ax.set_title(f"{label}\nmean {error.mean():.0f} m, median {np.median(error):.0f} m")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print("saved", out)


if __name__ == "__main__":
    main()
