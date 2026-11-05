"""Render animated episodes (map + the feature vector the agent sees) to figures/."""
from __future__ import annotations

import argparse
from pathlib import Path

from cogmap.env import CityNavEnv
from cogmap.env.animate import find_episode, run_policy, save_gif

FIG = Path(__file__).resolve().parents[1] / "figures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="episode seed (default: pick a good one)")
    ap.add_argument("--fps", type=int, default=8)
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    env = CityNavEnv()
    seed = find_episode(env) if a.seed is None else a.seed
    print("episode seed", seed)
    for policy, title in (("oracle", "Shortest-path walker"), ("random", "Random walker")):
        states, done = run_policy(env, seed, policy, max_moves=45)
        out = FIG / f"episode_{policy}.gif"
        print(f"{policy}: {len(states) - 1} moves, reached goal: {done} -> {out.name}", flush=True)
        save_gif(env, states, out, title=title, fps=a.fps, done=done, sub=2, dpi=64)


if __name__ == "__main__":
    main()
