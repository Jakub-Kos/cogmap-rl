"""Tests for the coarse observation wrapper; need the cached Copenhagen snapshot in data/."""
from collections import defaultdict

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cogmap.env import CityNavEnv
from cogmap.env.city import bearing
from cogmap.env.coarse import CoarseObs


@pytest.fixture(scope="module")
def env():
    return CoarseObs(CityNavEnv())


def all_states(env):
    """(node, observation) for every node and neighbour it can be reached from."""
    base, city = env.unwrapped, env.unwrapped.city
    base.goal = 0
    for node in range(city.n):
        for previous in city.adj[node]:
            base.node, base.heading = node, bearing(city.xy[previous], city.xy[node])
            yield node, env.observation(base._obs())


def test_passes_gymnasium_checker():
    check_env(CoarseObs(CityNavEnv()), skip_render_check=True)


def test_shape_and_values(env):
    obs, _ = env.reset(seed=0)
    assert obs.shape == (66,) and env.observation_space.contains(obs)
    parts = np.split(obs, np.cumsum(list(env.obs_layout.values()))[:-1])
    heading, exits, _, levels, landmarks = parts
    assert np.isin(heading, [-1, 0, 1]).all() and np.abs(heading).sum() == 1
    assert np.array_equal(np.flatnonzero(exits), sorted(env.unwrapped.exits()))
    assert np.isin(levels, [0, 1]).all()
    assert np.isin(landmarks.reshape(-1, 4)[:, 3], [0, 0.5, 1]).all()


def test_goal_does_not_change_observation(env):
    first, _ = env.reset(seed=3, options={"goal": 0})
    base = env.unwrapped
    base.goal = 1
    assert np.array_equal(first, env.observation(base._obs()))


def test_every_level_feature_takes_both_values(env):
    start = env.obs_layout["heading"] + env.obs_layout["exits"] + env.obs_layout["street"]
    levels = np.stack([obs[start : start + env.obs_layout["levels"]] for _, obs in all_states(env)])
    assert (levels.min(0) == 0).all() and (levels.max(0) == 1).all()


def test_ambiguity_matches_the_check(env):
    """Share of states whose observation fits one node only: 46.6% of all states (48.7% of random-walk steps)."""
    nodes, keys = defaultdict(set), []
    for node, obs in all_states(env):
        key = obs.tobytes()
        nodes[key].add(node)
        keys.append(key)
    assert len(keys) == 4800
    assert len(nodes) == 2790
    assert np.mean([len(nodes[k]) == 1 for k in keys]) == pytest.approx(0.466, abs=0.0005)
