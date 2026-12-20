"""Long routes: first agent from scratch vs second run that starts with the first agent's final hidden state.

For each of the N longest routes (start, goal) -- chosen over every start node x landmark of the city --:
  1. run the agent with an empty memory until it reaches the goal (up to --tries attempts, since epsilon > 0 can fail)
  2. run the same start and goal again, with the (h, c) of that successful run loaded as the initial memory
  3. plot with cogmap.env.render.draw_base (same map as render.episode): shortest path (green), first agent from
     scratch (blue), second agent with memory (red)
Also prints a table with a control (second run with an empty memory), averaged over --repeats runs, because a single
second run is noisy when epsilon > 0.

    python route_plots.py --exp nornd_curr_he --step 600000
    python route_plots.py --exp nornd_curr_he --routes 10 --epsilon 0.05 --repeats 5 --out figures/routes

Writes figures/routes/<exp>/route_XX.png, overview.png and routes.csv.
"""

import argparse
import os
import random

import numpy as np
import pandas as pd


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_path(dqn, start, heading, goal, max_steps, epsilon, hidden0=None):
    """One episode. Returns (success, steps, node sequence, final hidden)."""
    obs, _ = dqn.set_episode(start, heading, goal, max_steps)     # also empties the hidden state
    if hidden0 is not None:
        dqn.hidden = tuple(t.detach().clone() for t in hidden0)
    nodes, done, success, steps = [int(dqn.env.node)], False, False, 0
    while not done:
        action = dqn.select_action(obs, epsilon=epsilon)
        obs, _, terminated, truncated, _ = dqn.env.step(action)
        done, success = terminated or truncated, bool(terminated)
        steps += 1
        nodes.append(int(dqn.env.node))
    final = tuple(t.detach().clone() for t in dqn.hidden)
    return success, steps, nodes, final


def candidate_routes(env, bearing, min_hops, per_goal, limit, seed):
    """Longest (start, goal) pairs first; one route per start node and at most `per_goal` per landmark."""
    rng = np.random.default_rng(seed)
    city = env.city
    hops = np.stack([env._hops_from(lm.node) for lm in city.landmarks])        # (landmarks, nodes)
    pairs = [(int(hops[g, s]), s, g) for g in range(len(city.landmarks)) for s in range(city.n)
             if min_hops <= hops[g, s] < city.n and len(city.adj[s]) > 0]
    pairs.sort(key=lambda p: (-p[0], rng.random()))
    used_starts, per_goal_count, out = set(), {}, []
    for h, s, g in pairs:
        if s in used_starts or per_goal_count.get(g, 0) >= per_goal:
            continue
        nb = city.adj[s]
        heading = bearing(city.xy[nb[int(rng.integers(len(nb)))]], city.xy[s])
        out.append({"start": s, "heading": heading, "goal": g, "hops": h})
        used_starts.add(s)
        per_goal_count[g] = per_goal_count.get(g, 0) + 1
        if len(out) == limit:
            break
    return out


def draw_route(ax, city, goal_name, goal_node, optimal, first, second, title, draw_base):
    """Same look as render.episode (same base map, colours and markers), with the second trajectory added."""
    draw_base(ax, city, nodes=False, labels=False)
    xy = np.asarray(city.xy, dtype=float)

    def line(nodes, **kw):
        p = xy[list(nodes)]
        ax.plot(p[:, 0], p[:, 1], **kw)

    line(optimal, c="#2ca02c", lw=3, zorder=5, label=f"shortest path ({len(optimal) - 1} steps)")
    line(first, c="#1f77b4", lw=1.8, alpha=0.9, zorder=6, label=f"agent from scratch ({len(first) - 1} moves)")
    line(second, c="#d62728", lw=1.5, alpha=0.9, zorder=7, label=f"agent with memory ({len(second) - 1} moves)")
    ax.scatter(*xy[optimal[0]], c="#ffbf00", s=120, ec="k", zorder=8, label="start")
    ax.scatter(*xy[goal_node], marker="X", c="k", s=160, zorder=8, label=f"goal: {goal_name}")
    ax.set_title(title)


def save_figures(city, items, out_dir, draw_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    def draw(ax, it):
        draw_route(ax, city, it["goal_name"], it["goal_node"], it["optimal"], it["first"], it["second"],
                   it["title"], draw_base)

    for k, it in enumerate(items):
        fig, ax = plt.subplots(figsize=(10, 10))
        draw(ax, it)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"route_{k:02d}.png"), dpi=150)
        plt.close(fig)
    ncols = min(5, len(items))
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, it in zip(axes, items):
        draw(ax, it)
        ax.set_title(it["title"], fontsize=8)
    for ax in axes[len(items):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [l.split(" (")[0] for l in labels], loc="lower center", ncol=5, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out_dir, "overview.png"), dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--hid", type=int, default=256)
    p.add_argument("--routes", type=int, default=10)
    p.add_argument("--min-hops", type=int, default=20, help="only routes with at least this many hops")
    p.add_argument("--per-goal", type=int, default=3, help="at most this many routes per landmark")
    p.add_argument("--epsilon", type=float, default=0)
    p.add_argument("--tries", type=int, default=1, help="attempts of the first run to reach the goal")
    p.add_argument("--repeats", type=int, default=5, help="second runs (and control runs) averaged in the table")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--radius", type=float, default=900)
    p.add_argument("--out", default="figures/routes")
    a = p.parse_args()

    import networkx as nx
    from cogmap.env import CityNavEnv, render
    from cogmap.env.city import bearing
    from dqn import DRQN

    env = CityNavEnv(radius=a.radius)
    dqn = DRQN(env, hid=a.hid, replay_size=10, batch_size=1, seq_len=16, burn_in=8,
               curriculum=False, her_k=0, rnd_coef=0.0, testing=True)
    dqn.load_checkpoint(os.path.join("checkpoints", a.exp), "drqn", step=a.step, load_buffer=False)

    city = env.city
    graph = nx.Graph([(u, v) for u, nb in enumerate(city.adj) for v in nb])
    cands = candidate_routes(env, bearing, a.min_hops, a.per_goal, limit=a.routes * 6, seed=a.seed)
    out_dir = os.path.join(a.out, a.exp)

    items, rows = [], []
    for c in cands:
        if len(items) == a.routes:
            break
        s, hd, g, hops = c["start"], c["heading"], c["goal"], c["hops"]
        first = None
        for t in range(a.tries):                         # the memory source must be a run that reached the goal
            seed_all(a.seed + 7919 * len(rows) + t)
            ok, steps, nodes, final = run_path(dqn, s, hd, g, a.max_steps, a.epsilon)
            if ok:
                first = (steps, nodes, final, t + 1)
                break
        if first is None:
            print(f"[skip] start {s} -> {city.landmarks[g].name}: first agent never reached the goal in {a.tries} tries")
            continue
        steps1, nodes1, final, tries = first
        own, fresh = [], []
        for r in range(a.repeats):
            seed_all(a.seed + 104729 + 31 * len(rows) + r)
            own.append(run_path(dqn, s, hd, g, a.max_steps, a.epsilon, hidden0=final)[:3])
            seed_all(a.seed + 1299709 + 31 * len(rows) + r)
            fresh.append(run_path(dqn, s, hd, g, a.max_steps, a.epsilon)[:3])
        optimal = nx.shortest_path(graph, s, int(city.landmarks[g].node))
        eff = lambda runs: np.mean([st if ok else a.max_steps for ok, st, _ in runs])
        # the plotted second run is the first repeat that reached the goal (or repeat 0 if none did)
        shown = next((r for r in own if r[0]), own[0])
        k = len(items)
        items.append({"optimal": optimal, "first": nodes1, "second": shown[2],
                      "goal_name": city.landmarks[g].name, "goal_node": int(city.landmarks[g].node),
                      "title": f"route {k}: {city.landmarks[g].name}, {hops} hops | first {steps1}, second {shown[1]}"
                               f"{'' if shown[0] else ' (did not reach)'}"})
        rows.append({"route": k, "start": s, "goal": city.landmarks[g].name, "optimal": len(optimal) - 1,
                     "first_steps": steps1, "first_tries": tries,
                     "own_success": np.mean([ok for ok, _, _ in own]), "own_steps": eff(own),
                     "fresh_success": np.mean([ok for ok, _, _ in fresh]), "fresh_steps": eff(fresh)})
        print(f"[route {k}] {city.landmarks[g].name}: optimal {len(optimal) - 1}, first {steps1}, "
              f"with memory {eff(own):.0f}, empty-memory control {eff(fresh):.0f}")

    if not items:
        raise SystemExit("no route could be completed; lower --min-hops, raise --tries or --epsilon")
    save_figures(city, items, out_dir, render.draw_base)
    df = pd.DataFrame(rows)
    df["gain_vs_fresh"] = df["own_steps"] - df["fresh_steps"]
    df.to_csv(os.path.join(out_dir, "routes.csv"), index=False)
    print("\n(steps of the second run = mean over repeats; failures count as max_steps; gain < 0 = memory helps)")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\nmean gain of the memory vs an empty memory: {df['gain_vs_fresh'].mean():+.1f} steps over {len(df)} routes")
    print("figures written to", out_dir)


if __name__ == "__main__":
    main()
