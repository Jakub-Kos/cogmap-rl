"""Isomap picture of the step 4 networks (street grid with our observation); same settings as isomap.py.

    cd replication; ../.venv/bin/python -W ignore streets_coarse_isomap.py isomap_3b.png [seed]

Needs runs/city/Coarse-{Masked,NextStep}-s<seed>/weights.pt and the logs runs/logs/Coarse-*-s<seed>.log from
run_streets_coarse.sh. Every embedding is rotated / mirrored / scaled (one rigid fit, nothing else) to lie as close to
the real map as it can, because Isomap's orientation is arbitrary. One fixed walk, each point one time step, coloured by
where the agent was. Numbers under the titles are copied from the logs (sRSA and error at left-out places).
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
from sklearn.manifold import Isomap

import city_train as ct

WORLD, HIDDEN, LAST = "runs/city/streets_coarse.npz", 256, 40000
STEPS, POINTS = 15000, 3000


def colours(xy, low, high):
    """West-east runs blue to red, top-bottom changes the green (as in the other pictures)."""
    x, y = ((xy - low) / (high - low)).T
    return np.clip(np.stack([0.1 + 0.85 * x, 0.15 + 0.7 * y, 0.95 - 0.8 * x], axis=1), 0, 1)


def fit_to_map(points, xy):
    a, b = points - points.mean(0), xy - xy.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    return a @ (u @ vt) * (s.sum() / (a**2).sum())


def numbers(log, label):
    for line in Path(log).read_text().splitlines():
        found = re.match(rf"\s*{label}\s+(-?[\d.]+)\s+(-?[\d.]+)\s+([\d.]+)", line)
        if found:
            return f"sRSA {float(found[1]):.2f}   left-out error {float(found[3]):.0f} m"
    raise ValueError(f"{label} not in {log}")


def main():
    out = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    warnings.simplefilter("ignore")
    world = ct.World(WORLD)
    states, sectors = world.walk(np.random.default_rng(1000), STEPS)
    obs, act = world.tensors(states, sectors)
    keep = np.sort(np.random.default_rng(0).choice(np.arange(20, STEPS - 1), POINTS, replace=False))
    xy = world.xy[world.node[states[keep]]]
    low, high = world.xy.min(0), world.xy.max(0)

    def folder(variant):
        return f"Coarse-{variant}-s{seed}"

    def hidden(variant, trained):
        torch.manual_seed(seed)  # the same start as the training run, so step 0 is what its log shows
        net = ct.make_net(world, HIDDEN, variant)
        if trained:
            net.pRNN.load_state_dict(torch.load(f"runs/city/{folder(variant)}/weights.pt", weights_only=True))
        torch.manual_seed(1000)
        with torch.no_grad():
            _, _, h = net.predict(obs, act)
        return h.mean(dim=0).numpy()[keep]

    def log(variant):
        return f"runs/logs/{folder(variant)}.log"

    panels = [
        ("Raw observation (no network)", lambda: world.obs[states[keep]].numpy(), numbers(log("Masked"), "raw observation")),
        ("Untrained, masked", lambda: hidden("Masked", False), numbers(log("Masked"), "sequences 0")),
        ("Trained, masked", lambda: hidden("Masked", True), numbers(log("Masked"), f"sequences {LAST}")),
        ("Untrained, next-step", lambda: hidden("NextStep", False), numbers(log("NextStep"), "sequences 0")),
        ("Trained, next-step", lambda: hidden("NextStep", True), numbers(log("NextStep"), f"sequences {LAST}")),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    ax = axes[0, 0]
    cells = {(round(a), round(b)): i for i, (a, b) in enumerate(world.xy / 36.0)}
    for (a, b), i in cells.items():
        for step in ((1, 0), (0, 1)):
            j = cells.get((a + step[0], b + step[1]))
            if j is not None:
                ax.plot(*world.xy[[i, j]].T, color="0.8", lw=1, zorder=1)
    ax.scatter(*world.xy.T, c=colours(world.xy, low, high), s=30, zorder=2)
    ax.set_title("The street grid (colour key)")

    for ax, (label, features, text) in zip([axes[1, 0], axes[0, 1], axes[0, 2], axes[1, 1], axes[1, 2]], panels):
        flat = Isomap(n_neighbors=150, n_components=2, metric="cosine").fit_transform(features())
        placed = fit_to_map(flat, xy)
        ax.scatter(*placed.T, c=colours(xy, low, high), s=5, linewidths=0)
        ax.set_title(f"{label}\n{text}")

    for ax in axes.ravel():
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()  # row 0 at the top, as in the room pictures
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out, dpi=160)
    print("saved", out)


if __name__ == "__main__":
    main()
