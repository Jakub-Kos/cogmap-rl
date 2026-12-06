"""Checks for the street world. Run: .venv/Scripts/python.exe -m pytest replication/test_streets.py -q (or run it inside replication/)"""

import random

import numpy as np
import pytest

import streets
from prnn.utils.agent import create_agent
from prnn.utils.env import make_env

CELLS = {(x, y) for x in range(18) for y in range(18) if streets.is_street(x, y)}


@pytest.fixture(scope="module")
def world():
    random.seed(0)
    np.random.seed(0)
    env = make_env(streets.NAME, "farama-minigrid", "SpeedHD")
    agent = create_agent(streets.NAME, env, "RandomActionAgent")
    env.env.reset(seed=0)
    return env, agent


def test_layout_is_a_connected_street_grid(world):
    env, _ = world
    grid = env.env.unwrapped.grid
    free = {(x, y) for x in range(18) for y in range(18) if grid.get(x, y) is None or grid.get(x, y).can_overlap()}
    assert free == CELLS and len(CELLS) == 112
    seen, todo = set(), [(1, 1)]
    while todo:
        x, y = todo.pop()
        if (x, y) in CELLS and (x, y) not in seen:
            seen.add((x, y))
            todo += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    assert seen == CELLS
    # all three coloured shapes are visible somewhere on the streets
    colours = {grid.get(*c).color for c in CELLS if grid.get(*c) is not None}
    assert colours == {"blue", "red", "yellow"}


def test_same_actions_and_view_as_their_room(world):
    env, agent = world
    room = make_env("LRoom-18x18-v0", "farama-minigrid", "SpeedHD")
    assert np.allclose(agent.default_action_probability, [0.15, 0.15, 0.6, 0.1, 0, 0, 0])
    assert env.getObsSize() == room.getObsSize() and env.getActSize() == room.getActSize()


def test_walk_stays_on_streets_and_reaches_all_of_them(world):
    env, agent = world
    obs, act, state, _ = env.collectObservationSequence(agent, 15000, discretize=True)
    positions = [tuple(p) for p in state["agent_pos"]]
    assert set(positions) == CELLS
    assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1 for a, b in zip(positions, positions[1:]))
    assert obs.shape == (1, 15001, 147) and 0 <= float(obs.min()) and float(obs.max()) <= 1
