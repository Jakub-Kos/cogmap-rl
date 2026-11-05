"""CityNavEnv: egocentric, coordinate-free navigation on an OSM street graph.

Observation (flat float32 vector, see `CityNavEnv.obs_layout`):
    heading         sin, cos of compass heading (last travelled direction)
    exits           N_SECTORS binary flags: is there a road leaving in this
                    egocentric sector (sector 0 = straight ahead, clockwise)
    street          road type, lanes, n exits, bridge, distance to junction
    surroundings    building density, green, water, traffic light
    landmarks       per landmark: visible, sin/cos of bearing relative to
                    heading, distance / max range (all 0 when not visible)
    goal            one-hot over landmarks
The agent NEVER sees its (x, y) position or GPS direction to the goal.

Action: Discrete(N_SECTORS) - leave through the exit in that egocentric sector.
Choosing a sector with no road keeps the agent in place (still costs -1).

Reward: -1 per step, 0 when the goal node (nearest to the goal landmark) is reached.

Curriculum: starts are drawn min_goal_hops <= hops(start, goal) <= max_goal_hops (None = no upper bound).
Change them any time (`env.set_curriculum(...)`) or per episode via `reset(options={...})`.

Goal-conditioned / HER interface (goals are landmark ids):
    info["achieved_goal"]  landmark id standing on the current node, or -1
    info["desired_goal"]   landmark id the episode asks for
    compute_reward(achieved, desired)  vectorised sparse reward for any (re)labelled goal
    relabel_goal(obs, goal)            copy of obs with the goal one-hot replaced
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .city import CityGraph, build_city, bearing

N_SECTORS = 12
SECTOR = 2 * math.pi / N_SECTORS


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class CityNavEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, city: CityGraph | None = None, max_steps: int = 400, min_goal_hops: int = 8,
                 max_goal_hops: int | None = None, goal: int | None = None, **city_kwargs):
        self.city = city or build_city(**city_kwargs)
        self.max_steps = max_steps
        self.min_goal_hops = min_goal_hops
        self.max_goal_hops = max_goal_hops
        self.fixed_goal = goal
        L = len(self.city.landmarks)
        self.L = L
        self.obs_layout = {"heading": 2, "exits": N_SECTORS, "street": 5, "surroundings": 4,
                           "landmarks": 4 * L, "goal": L}
        self.observation_space = spaces.Box(-1.0, 1.0, (sum(self.obs_layout.values()),), np.float32)
        self.action_space = spaces.Discrete(N_SECTORS)
        s = self.city.static
        self._street = np.stack([s["road_type"], s["lanes"], s["n_exits"], s["bridge"],
                                 np.clip(s["dist_to_junction"], 0, 1)], 1).astype(np.float32)
        self._surr = np.stack([s["building_density"], s["green"], s["water"], s["traffic_light"]], 1).astype(np.float32)
        self._lm_node = np.array([l.node for l in self.city.landmarks])
        self._lm_at = np.full(self.city.n, -1)  # node -> landmark id standing there (-1 = none)
        for i in range(L - 1, -1, -1):
            self._lm_at[self._lm_node[i]] = i
        self._hops: dict[int, np.ndarray] = {}
        self.node = self.goal_node = self.goal = self.t = 0
        self.heading = 0.0
        self.path: list[int] = []

    # ------------------------------------------------- curriculum / HER hooks
    def set_curriculum(self, min_goal_hops: int | None = None, max_goal_hops: int | None = ...,
                       max_steps: int | None = None):
        """Change the start-distance window (and optionally the step limit) from the next reset on.
        Pass max_goal_hops=None to remove the upper bound."""
        if min_goal_hops is not None:
            self.min_goal_hops = min_goal_hops
        if max_goal_hops is not ...:
            self.max_goal_hops = max_goal_hops
        if max_steps is not None:
            self.max_steps = max_steps

    def achieved_goal(self, node: int | None = None) -> int:
        """Landmark id standing on `node` (default: current node), or -1."""
        return int(self._lm_at[self.node if node is None else node])

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """Sparse reward for arbitrary (possibly relabelled) goals: 0 if the achieved landmark sits on the
        desired landmark's node, else -1. Works on scalars or arrays."""
        a = np.asarray(achieved_goal)
        d = np.asarray(desired_goal)
        hit = (a >= 0) & (self._lm_node[np.clip(a, 0, None)] == self._lm_node[d])
        return np.where(hit, 0.0, -1.0).astype(np.float32)

    def relabel_goal(self, obs, goal):
        """Copy of `obs` (shape (..., D)) with the goal one-hot replaced by `goal` (int or array of ints)."""
        out = np.array(obs, dtype=np.float32, copy=True)
        out[..., -self.L:] = 0.0
        idx = np.broadcast_to(np.asarray(goal), out.shape[:-1])
        np.put_along_axis(out[..., -self.L:], idx[..., None], 1.0, axis=-1)
        return out

    def _goal_info(self) -> dict:
        return {"achieved_goal": self.achieved_goal(), "desired_goal": self.goal}

    # ------------------------------------------------------------ helpers
    def _hops_from(self, src: int) -> np.ndarray:
        if src not in self._hops:
            d = np.full(self.city.n, -1)
            d[src] = 0
            q = [src]
            for u in q:
                for v in self.city.adj[u]:
                    if d[v] < 0:
                        d[v] = d[u] + 1
                        q.append(v)
            self._hops[src] = d
        return self._hops[src]

    def exits(self, node: int | None = None, heading: float | None = None) -> dict[int, int]:
        """sector -> neighbour node. Ties inside a sector go to the closer angle."""
        node = self.node if node is None else node
        heading = self.heading if heading is None else heading
        best: dict[int, tuple[float, int]] = {}
        for v in self.city.adj[node]:
            rel = wrap(bearing(self.city.xy[node], self.city.xy[v]) - heading)
            s = int(round(rel / SECTOR)) % N_SECTORS
            err = abs(wrap(rel - (s if s <= N_SECTORS // 2 else s - N_SECTORS) * SECTOR))
            if s not in best or err < best[s][0]:
                best[s] = (err, v)
        return {s: v for s, (_, v) in best.items()}

    def action_mask(self) -> np.ndarray:
        m = np.zeros(N_SECTORS, bool)
        m[list(self.exits())] = True
        return m

    def _obs(self) -> np.ndarray:
        c, n = self.city, self.node
        ex = np.zeros(N_SECTORS, np.float32)
        ex[list(self.exits())] = 1.0
        lm = np.zeros((self.L, 4), np.float32)
        for i in np.flatnonzero(c.vis[n]):
            rel = wrap(c.lm_bearing[n, i] - self.heading)
            lm[i] = (1.0, math.sin(rel), math.cos(rel), c.lm_dist[n, i] / c.landmarks[i].max_range)
        goal = np.zeros(self.L, np.float32)
        goal[self.goal] = 1.0
        return np.concatenate([[math.sin(self.heading), math.cos(self.heading)], ex, self._street[n],
                               self._surr[n], lm.ravel(), goal]).astype(np.float32)

    # ---------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        """options (all optional, this episode only): goal, min_goal_hops, max_goal_hops, max_steps."""
        super().reset(seed=seed)
        o = options or {}
        rng = self.np_random
        goal = o.get("goal", self.fixed_goal)
        self.goal = goal if goal is not None else int(rng.integers(self.L))
        self.goal_node = self.city.landmarks[self.goal].node
        if "max_steps" in o:
            self.max_steps = int(o["max_steps"])
        hops = self._hops_from(self.goal_node)
        lo = max(1, o.get("min_goal_hops", self.min_goal_hops))
        hi = o.get("max_goal_hops", self.max_goal_hops)
        hi = hops.max() if hi is None else max(hi, lo)
        cand = np.flatnonzero((hops >= lo) & (hops <= hi))
        if not len(cand):  # window lies outside what exists around this goal: use the closest distance
            valid = np.flatnonzero(hops >= 1)
            gap = np.abs(hops[valid] - min(lo, hops.max()))
            cand = valid[gap == gap.min()]
        self.node = int(rng.choice(cand))
        nb = self.city.adj[self.node]
        v = nb[int(rng.integers(len(nb)))]
        self.heading = bearing(self.city.xy[v], self.city.xy[self.node])  # as if arriving from v
        self.t = 0
        self.path = [self.node]
        self.shortest = int(hops[self.node])
        return self._obs(), {"shortest_path": self.shortest, "action_mask": self.action_mask(), **self._goal_info()}

    def step(self, action: int):
        ex = self.exits()
        moved = int(action) in ex
        if moved:
            nxt = ex[int(action)]
            self.heading = bearing(self.city.xy[self.node], self.city.xy[nxt])
            self.node = nxt
            self.path.append(nxt)
        self.t += 1
        done = self.node == self.goal_node
        trunc = (not done) and self.t >= self.max_steps
        info = {"moved": moved, "action_mask": self.action_mask(), "success": done, **self._goal_info()}
        return self._obs(), 0.0 if done else -1.0, done, trunc, info

    # hidden ground truth, for probing (RQ1) - never part of the observation
    @property
    def position(self) -> np.ndarray:
        return self.city.xy[self.node]
