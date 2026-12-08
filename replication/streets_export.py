"""Step 4: the street grid (streets.py) with our kind of observation instead of their pixel view.

    cd replication; ../.venv/bin/python streets_export.py [landmark range in squares] [out.npz]

Writes the world file that city_train.py reads (obs, node, heading, moves, back, xy). The world is the 112 street
squares of streets.py. A state is a square plus the square the agent came from (as in the city). The agent moves from
square to square through any open exit, turning back is 10 times less likely, the action input is the chosen exit
sector plus the heading before it. Positions are written in metres, 36 m per square (the spacing of the city's nodes),
so city_train.py's 100 m blocks are about 3x3 squares, as in unseen.py.

Observation (35 values, all 0 or 1, the kind of observation of our Copenhagen environment; heading and bearings are
one-hot):
    heading         4 directions
    exits           12 egocentric sector flags (a grid only uses 4 of them: ahead, right, behind, left)
    junction level  0 or 1: distance (in squares along the streets) to the nearest junction (3 or more exits),
                    cut at the median over all states
    landmarks       per coloured shape (triangle, plus, x): visible (centre within range, walls do not block, as
                    in their room), bearing relative to the heading in 4 directions, distance 0.5 or 1 (near or far
                    half of the range); all 0 when not visible
Left out because a grid has nothing to put there: road type, bridge, traffic light, lanes, building density, green,
water. The goal is dropped.
"""

import sys
from pathlib import Path

import numpy as np

import streets

SPACING_M = 36.0
SECTORS = 12
# direction 0..3 = up, right, down, left (y grows downward)
STEP = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)])
# centres of the three shapes of their room (6x6, lower left corner at pos), see streets.py
LANDMARKS = np.array([(2 + 2.5, 2 + 2.5), (10 + 2.5, 2 + 2.5), (3 + 2.5, 10 + 2.5)])


def square_graph():
    cells = [(x, y) for x in range(18) for y in range(18) if streets.is_street(x, y)]
    index = {c: i for i, c in enumerate(cells)}
    # neighbours[i][d] = index of the square in direction d, or -1
    neighbours = np.full((len(cells), 4), -1)
    for (x, y), i in index.items():
        for d, (dx, dy) in enumerate(STEP):
            neighbours[i, d] = index.get((x + dx, y + dy), -1)
    return np.array(cells), neighbours


def direction_of(vector):
    """Nearest of the 4 directions for a vector (dx, dy); ties go the way np.round does."""
    return int(np.round(np.arctan2(vector[0], -vector[1]) / (np.pi / 2))) % 4


def junction_distance(neighbours):
    """Hops along the streets from each square to the nearest square with 3 or more exits."""
    n = len(neighbours)
    dist = np.full(n, -1)
    queue = [i for i in range(n) if (neighbours[i] >= 0).sum() >= 3]
    dist[queue] = 0
    for u in queue:
        for v in neighbours[u][neighbours[u] >= 0]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def build(radius=6.0):
    cells, neighbours = square_graph()
    n = len(cells)
    jd = junction_distance(neighbours)
    states = [(v, i) for i in range(n) for v in neighbours[i] if v >= 0]  # came from v, now at i
    index = {s: k for k, s in enumerate(states)}
    cut = np.quantile(np.array([jd[i] for _, i in states], float), 0.5, method="higher")
    if cut <= min(jd):
        cut = min(jd) + 1

    obs = np.zeros((len(states), 4 + SECTORS + 1 + 3 * 6), np.float32)
    heading = np.zeros(len(states), int)
    moves = np.full((len(states), SECTORS), -1)
    back = np.full(len(states), -1)
    for k, (v, i) in enumerate(states):
        h = direction_of(cells[i] - cells[v])
        heading[k] = h
        obs[k, h] = 1
        for d in range(4):
            m = neighbours[i, d]
            if m >= 0:
                sector = ((d - h) % 4) * 3
                obs[k, 4 + sector] = 1
                moves[k, sector] = index[(i, m)]
                if m == v:
                    back[k] = sector
        obs[k, 4 + SECTORS] = float(jd[i] >= cut)
        for j, centre in enumerate(LANDMARKS):
            vector = centre - cells[i]
            distance = np.linalg.norm(vector)
            if distance <= radius:
                at = 4 + SECTORS + 1 + 6 * j
                obs[k, at] = 1
                obs[k, at + 1 + (direction_of(vector) - h) % 4] = 1
                obs[k, at + 5] = 1.0 if distance > radius / 2 else 0.5
    node = np.array([i for _, i in states])
    xy = cells.astype(float) * SPACING_M
    return dict(obs=obs, node=node, heading=heading, moves=moves, back=back, xy=xy), (cells, jd, cut)


def main():
    radius = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/city/streets_coarse.npz")
    data, (cells, jd, cut) = build(radius)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **data)
    obs, node = data["obs"], data["node"]
    codes = np.unique(obs, axis=0, return_inverse=True)[1].ravel()
    one_node = np.mean([len(set(node[codes == c])) == 1 for c in codes])
    seen = obs[:, 4 + SECTORS + 1 :].reshape(len(obs), 3, 6)[:, :, 0].sum(1)
    print(f"{len(cells)} squares, {len(obs)} states, observation {obs.shape[1]} values, landmark range {radius:g} squares")
    print(f"distinct observations {len(np.unique(codes))}; fits one square only: {one_node:.0%} of states")
    print(f"junction cut: distance >= {cut}; landmarks seen at {np.mean(seen > 0):.0%} of states "
          f"(0/1/2/3 landmarks: {[f'{np.mean(seen == q):.0%}' for q in range(4)]})")
    print("saved", out)


if __name__ == "__main__":
    main()
