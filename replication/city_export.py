"""Export a piece of the Copenhagen graph, or the whole city, with the coarse observation (step 5).

    cd replication; ../.venv/bin/python city_export.py [radius in m] [out.npz]
    (radius 400 is the cut-out we train on; a radius of 100000 gives the whole city)

The cut-out is the largest connected piece of the nodes within `radius` of the city centre; streets leaving it are
removed. Observations are CoarseObs (cuts taken from the FULL city), re-written so every value is in 0..1, because
the network's output is a sigmoid: the heading and each landmark bearing become one of 4 (one-hot) instead of sin/cos.
"""

import dataclasses
import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cogmap.env.city import bearing  # noqa: E402
from cogmap.env.coarse import CoarseObs  # noqa: E402
from cogmap.env.env import N_SECTORS, CityNavEnv  # noqa: E402


def cut_out(city, radius):
    inside = set(np.flatnonzero(np.linalg.norm(city.xy, axis=1) <= radius).tolist())
    graph = nx.Graph([(a, b) for a in inside for b in city.adj[a] if b in inside])
    keep = sorted(max(nx.connected_components(graph), key=len))
    new = {old: i for i, old in enumerate(keep)}
    return dataclasses.replace(
        city, xy=city.xy[keep], adj=[[new[b] for b in city.adj[a] if b in new] for a in keep],
        is_junction=city.is_junction[keep], static={k: v[keep] for k, v in city.static.items()},
        vis=city.vis[keep], lm_dist=city.lm_dist[keep], lm_bearing=city.lm_bearing[keep],
        # landmark nodes are only used for goals, which are not used here
        landmarks=[dataclasses.replace(l, node=0) for l in city.landmarks],
    )


def one_of_four(sin_cos):
    """(sin, cos) of one of 4 directions -> one-hot; (0, 0) -> all zero."""
    out = np.zeros(4)
    if np.abs(sin_cos).sum() > 0.5:
        out[int(np.round(np.arctan2(*sin_cos) / (np.pi / 2))) % 4] = 1
    return out


def encode(coarse, L):
    heading, rest, landmarks = coarse[:2], coarse[2:-4 * L], coarse[-4 * L:].reshape(L, 4)
    marks = [np.concatenate([[v], one_of_four((s, c)), [d]]) for v, s, c, d in landmarks]
    return np.concatenate([one_of_four(heading), rest, *marks]).astype(np.float32)


def main():
    radius = float(sys.argv[1]) if len(sys.argv) > 1 else 350.0
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/city/cutout.npz")
    full = CityNavEnv()
    wrapper = CoarseObs(full)
    city = cut_out(full.city, radius)
    env = CityNavEnv(city=city)
    env.goal = 0

    states = [(v, n) for n in range(city.n) for v in city.adj[n]]
    index = {s: i for i, s in enumerate(states)}
    rows, heading = [], []
    moves = np.full((len(states), N_SECTORS), -1)
    back = np.full(len(states), -1)  # sector that returns to where the agent came from
    for i, (v, n) in enumerate(states):
        env.node, env.heading = n, bearing(city.xy[v], city.xy[n])
        rows.append(encode(wrapper.observation(env._obs()), env.L))
        heading.append(int(np.argmax(rows[-1][:4])))
        for sector, m in env.exits().items():
            moves[i, sector] = index[(n, m)]
            if m == v:
                back[i] = sector
    obs = np.stack(rows)
    node = np.array([n for _, n in states])

    assert obs.min() >= 0 and obs.max() <= 1
    assert np.array_equal(obs[:, 4 : 4 + N_SECTORS] > 0, moves >= 0), "exit flags and moves disagree"
    # every move lands on the node env.exits names for that sector
    assert all({a: node[j] for a, j in enumerate(moves[i]) if j >= 0} == env.exits(n, bearing(city.xy[v], city.xy[n]))
               for i, (v, n) in enumerate(states))

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, obs=obs, node=node, heading=heading, moves=moves, back=back, xy=city.xy)
    codes = np.unique(obs, axis=0, return_inverse=True)[1].ravel()
    one_node = np.mean([len(set(node[codes == c])) == 1 for c in codes])
    seen = (city.vis.sum(1) > 0).mean()
    print(f"radius {radius:g} m: {city.n} nodes ({int(city.is_junction.sum())} junctions), {len(states)} states, "
          f"observation {obs.shape[1]} values")
    print(f"landmarks seen from {int((city.vis.sum(0) > 0).sum())} of {env.L} kinds, at {seen:.0%} of nodes; "
          f"observation fits one node in {one_node:.0%} of states")
    print("saved", out)


if __name__ == "__main__":
    main()
