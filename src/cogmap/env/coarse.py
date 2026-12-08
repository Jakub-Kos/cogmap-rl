"""Coarser CityNavEnv observation for the prediction task (step 5). The environment itself is unchanged.

One full observation nearly always identifies the node, so memory is hardly needed. Here:
    heading         sin, cos of the compass heading rounded to 4 directions
    exits           unchanged (12 egocentric flags)
    street          road type, bridge, traffic light, unchanged
    levels          lanes, distance to junction and building density: 0 or 1, cut at the median over all states.
                    Green and water: 0 = none, 1 = some (they are zero in most places, so a median cut would drop them).
    landmarks       per landmark: visible, sin/cos of bearing rounded to 4 directions, distance 0.5 (near half of
                    its range) or 1 (far half); all 0 when not visible
    goal            dropped
A "state" is a node plus the neighbour it was reached from.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import N_SECTORS, CityNavEnv

N_DIRECTIONS = 4
LEVEL_FEATURES = ["lanes", "dist_to_junction", "building_density", "green", "water"]


def _round_direction(sin, cos):
    step = 2 * math.pi / N_DIRECTIONS
    angle = (np.round(np.arctan2(sin, cos) / step) % N_DIRECTIONS) * step
    return np.round(np.stack([np.sin(angle), np.cos(angle)], -1), 6)


class CoarseObs(gym.ObservationWrapper):
    def __init__(self, env: CityNavEnv):
        super().__init__(env)
        base = env.unwrapped
        self.L = base.L
        self.obs_layout = {"heading": 2, "exits": N_SECTORS, "street": 3, "levels": len(LEVEL_FEATURES),
                           "landmarks": 4 * self.L}
        self.observation_space = spaces.Box(-1.0, 1.0, (sum(self.obs_layout.values()),), np.float32)
        self._slices, start = {}, 0
        for name, size in base.obs_layout.items():
            self._slices[name] = slice(start, start + size)
            start += size
        # columns of the level features within the base observation's "street" and "surroundings" parts
        street, surr = self._slices["street"].start, self._slices["surroundings"].start
        self._level_cols = np.array([street + 1, street + 4, surr + 0, surr + 1, surr + 2])
        self._plain_cols = np.array([street + 0, street + 3, surr + 3])  # road type, bridge, traffic light
        self._cuts = self._level_cuts(base)

    def _level_cuts(self, base):
        city = base.city
        states_per_node = [len(a) for a in city.adj]
        static = {
            "lanes": base._street[:, 1], "dist_to_junction": base._street[:, 4],
            "building_density": base._surr[:, 0], "green": base._surr[:, 1], "water": base._surr[:, 2],
        }
        cuts = []
        for name in LEVEL_FEATURES:
            x = np.repeat(static[name].astype(float), states_per_node)
            median = np.quantile(x, 0.5, method="higher")
            # if most values are the smallest one, split into smallest / anything above it
            cuts.append(median if median > x.min() else x[x > x.min()].min())
        return np.array(cuts)

    def observation(self, obs):
        obs = np.asarray(obs, dtype=float)
        heading = obs[self._slices["heading"]]
        landmarks = obs[self._slices["landmarks"]].reshape(self.L, 4)
        visible = landmarks[:, 0]
        direction = _round_direction(landmarks[:, 1], landmarks[:, 2]) * visible[:, None]
        band = np.minimum((landmarks[:, 3] * 2).astype(int), 1)
        distance = np.where(visible > 0, (band + 1) / 2, 0.0)
        return np.concatenate([
            _round_direction(heading[0], heading[1]),
            obs[self._slices["exits"]],
            obs[self._plain_cols],
            obs[self._level_cols] >= self._cuts,
            np.column_stack([visible, direction, distance]).ravel(),
        ]).astype(np.float32)
