"""Build the Copenhagen environment, print its stats, and render demo figures to figures/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
import numpy as np

from cogmap.env import CityNavEnv
from cogmap.env import render

FIG = Path(__file__).resolve().parents[1] / "figures"


def shortest_path(env: CityNavEnv):
    g = nx.Graph([(u, v) for u, nb in enumerate(env.city.adj) for v in nb])
    return nx.shortest_path(g, env.path[0], env.goal_node)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=900)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--refresh", action="store_true", help="re-download and rebuild")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)

    env = CityNavEnv(radius=a.radius, refresh=a.refresh)
    c = env.city
    print(f"{c.name}: {c.n} nodes, {int(c.is_junction.sum())} junctions, obs dim {env.observation_space.shape[0]}")
    print("landmarks:")
    for i, lm in enumerate(c.landmarks):
        print(f"  [{i:2d}] {lm.kind:10s} {lm.name:35s} visible from {int(c.vis[:, i].sum()):4d} nodes")
    render.city_overview(c, FIG / "city_overview.png")

    obs, info = env.reset(seed=a.seed)
    # move to a node that sees a landmark so the perception figure is interesting
    seen = np.flatnonzero(c.vis.sum(1) >= 2)
    env.node = int(seen[len(seen) // 3])
    render.perception(env, FIG / "perception.png")

    # random agent vs shortest path
    env.reset(seed=a.seed)
    sp = shortest_path(env)
    done = trunc = False
    while not (done or trunc):
        obs, r, done, trunc, info = env.step(env.action_space.sample())
    render.episode(env, FIG / "episode_random.png", extra_path=sp,
                   title=f"Random agent: {'reached goal' if done else 'timed out'} "
                         f"({env.t} steps, optimal {len(sp) - 1})")
    # success rate of a random agent
    wins = 0
    for s in range(50):
        env.reset(seed=100 + s)
        d = t = False
        while not (d or t):
            _, _, d, t, _ = env.step(env.action_space.sample())
        wins += d
    print(f"random agent success rate: {wins}/50 within {env.max_steps} steps")
    print(f"figures written to {FIG}")
    print(env.observation_space.shape[0])
    print(env.action_space.n)
    print(env.action_space.sample())
    


if __name__ == "__main__":
    main()
