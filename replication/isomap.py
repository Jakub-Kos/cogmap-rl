"""Isomap pictures of hidden states (paper settings: 150 neighbours, 2 components, cosine).

    .venv/bin/python -W ignore replication/isomap.py out.png "label=path.pkl" "label=path.pkl" ...
    .venv/bin/python -W ignore replication/isomap.py --env LRoom-Streets-18x18-v0 out.png "label=path.pkl" ...   (street world)

For example (seed 1 of each; this made paper/figs/isomap_room_full.png):
    isomap.py out.png "Untrained=untrained"
        "Masked=replication/runs/nets/Masked-s1-20x4000/Masked--s1.pkl"
        "Next-step=replication/runs/nets/NextStep-s1-20x4000/NextStep--s1.pkl"
        "LSTM masked=replication/runs/nets/LSTM-s1-20x4000/Masked-lstm256-s1.pkl"
(one command, written on four lines here)

A path of `untrained` builds a new masked network (500 units, seed 8) that has had no training at all.
All networks see the same walk; each point is one time step, coloured by where the agent was.
Pickle: only load networks you trained yourself.
"""

import pickle
import random
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import Isomap

import streets  # noqa: F401  (registers the street world)
from prnn.utils.agent import create_agent
from prnn.utils.env import make_env
from prnn.utils.predictiveNet import PredictiveNet

STEPS, POINTS, ONSET, SEED = 15000, 3000, 20, 1


def colours(pos, low, high):
    """Two-way colour for a position: x runs blue to red, y changes lightness of green."""
    x, y = ((pos - low) / (high - low)).T
    return np.stack([0.1 + 0.85 * x, 0.15 + 0.7 * y, 0.95 - 0.8 * x], axis=1)


def main():
    args, name = sys.argv[1:], "LRoom-18x18-v0"
    if args[0] == "--env":
        name, args = args[1], args[2:]
    out, nets = args[0], [a.split("=", 1) for a in args[1:]]
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    warnings.simplefilter("ignore")
    env = make_env(name, "farama-minigrid", "SpeedHD")
    agent = create_agent(name, env, "RandomActionAgent")
    env.env.reset(seed=SEED)
    obs, act, state, _ = env.collectObservationSequence(agent, STEPS, discretize=True)
    keep = np.sort(np.random.choice(np.arange(ONSET, STEPS), POINTS, replace=False))
    pos = state["agent_pos"][keep]
    low, high = state["agent_pos"].min(0), state["agent_pos"].max(0)
    colour = colours(pos, low, high)

    fig, axes = plt.subplots(1, len(nets) + 1, figsize=(4.2 * (len(nets) + 1), 4.4))
    cells = np.unique(state["agent_pos"], axis=0)
    axes[0].scatter(*cells.T, c=colours(cells, low, high), s=110, marker="s")
    axes[0].set_title(("The street grid" if "Streets" in name else "The room") + " (colour key)")
    axes[0].invert_yaxis()
    for ax, (label, path) in zip(axes[1:], nets):
        if path == "untrained":
            torch.manual_seed(8)
            net = PredictiveNet(env, hidden_size=500, pRNNtype="Masked", bptttrunc=600)
        else:
            with open(path, "rb") as f:
                net = pickle.load(f)
        with torch.no_grad():
            _, _, h = net.predict(obs, act)
        h = h.mean(dim=0).numpy()[keep]
        xy = Isomap(n_neighbors=150, n_components=2, metric="cosine").fit_transform(h)
        ax.scatter(*xy.T, c=colour, s=5, linewidths=0)
        ax.set_title(label)
    for ax in axes:
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
