"""Hindsight Experience Replay helpers for CityNavEnv (goals = landmark ids).

The env only supplies the hooks (info["achieved_goal"], compute_reward, relabel_goal); the replay buffer
and the learner live with the agent code.
"""
from __future__ import annotations

import numpy as np


def future_goals(achieved, t: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """HER 'future' strategy: up to k landmark ids that the agent actually reached *after* step t.

    achieved: info["achieved_goal"] for every step of one episode (-1 = no landmark under the agent).
    Returns an array of landmark ids (empty if none was reached later): relabel step t's transition
    with each of them using env.relabel_goal(obs, g) and env.compute_reward(achieved, g).
    """
    later = np.asarray(achieved)[t + 1:]
    later = np.unique(later[later >= 0])  # distinct landmarks reached later
    if not len(later):
        return later
    return rng.choice(later, size=min(k, len(later)), replace=False)
