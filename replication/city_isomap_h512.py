"""Isomap picture of the whole-city runs with 512 units (masked, 3 seeds), next to the best 256-unit masked run.

    cd replication; ../.venv/bin/python -W ignore city_isomap_h512.py isomap_h512.png

Needs runs/city/City-city_full-Masked-seq600-h512-s<1,2,3>/weights.pt and their logs, and for the comparison panel
runs/city/City-city_full-Masked-s2/weights.pt (the best 256-unit masked seed). Same settings as city_isomap.py: one fixed
walk, 3000 points, Isomap with 150 neighbours, 2 components, cosine; every embedding is rigidly rotated / mirrored /
scaled to lie close to the real map. Numbers under the titles are copied from the run logs.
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
from city_isomap import STEPS, POINTS, colours, fit_to_map, numbers

WORLD = "city_full.npz"
BASELINE = ("256 units, 600 steps (best seed)", "City-city_full-Masked-s2", 256, 2)
BIG = [(f"512 units, seed {s}", f"City-city_full-Masked-seq600-h512-s{s}", 512, s) for s in (1, 2, 3)]


def main():
    out = sys.argv[1]
    warnings.simplefilter("ignore")
    world_file = WORLD if Path(WORLD).exists() else f"runs/city/{WORLD}"
    world = ct.World(world_file)
    states, sectors = world.walk(np.random.default_rng(1000), STEPS)
    obs, act = world.tensors(states, sectors)
    keep = np.sort(np.random.default_rng(0).choice(np.arange(20, STEPS - 1), POINTS, replace=False))
    xy = world.xy[world.node[states[keep]]]
    low, high = world.xy.min(0), world.xy.max(0)

    def hidden(folder, units, seed):
        torch.manual_seed(seed)
        net = ct.make_net(world, units, "Masked")
        net.pRNN.load_state_dict(torch.load(f"runs/city/{folder}/weights.pt", weights_only=True))
        torch.manual_seed(1000)
        with torch.no_grad():
            _, _, h = net.predict(obs, act)
        return h.mean(dim=0).numpy()[keep]

    def final_numbers(folder):
        log = f"runs/logs/{folder}.log"
        return numbers(log, "sequences 100000")

    fig, axes = plt.subplots(2, 3, figsize=(14, 10))

    ax = axes[0, 0]
    segments = {tuple(sorted((world.node[s], world.node[m]))) for s, row in enumerate(world.moves) for m in row[row >= 0]}
    for a, b in segments:
        ax.plot(*world.xy[[a, b]].T, color="0.8", lw=0.5, zorder=1)
    ax.scatter(*world.xy.T, c=colours(world.xy, low, high), s=6, zorder=2)
    ax.set_title(f"The map: {len(world.xy)} nodes of Copenhagen\n(colour key, north up)")

    panels = [(axes[0, 1], *BASELINE), (axes[1, 0], *BIG[0]), (axes[1, 1], *BIG[1]), (axes[1, 2], *BIG[2])]
    for ax, label, folder, units, seed in panels:
        flat = Isomap(n_neighbors=150, n_components=2, metric="cosine").fit_transform(hidden(folder, units, seed))
        ax.scatter(*fit_to_map(flat, xy).T, c=colours(xy, low, high), s=5, linewidths=0)
        ax.set_title(f"{label}\n{final_numbers(folder)}")

    ax = axes[0, 2]
    flat = Isomap(n_neighbors=150, n_components=2, metric="cosine").fit_transform(world.obs[states[keep]].numpy())
    ax.scatter(*fit_to_map(flat, xy).T, c=colours(xy, low, high), s=5, linewidths=0)
    ax.set_title(f"Raw observation (no network)\n{numbers(f'runs/logs/{BASELINE[1]}.log', 'raw observation')}")

    for ax in axes.ravel():
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out, dpi=160)
    print("saved", out)


if __name__ == "__main__":
    main()
