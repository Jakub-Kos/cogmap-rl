"""Checks for streets_export.py. Run: cd replication; ../.venv/bin/python -m pytest test_streets_export.py -q"""

import numpy as np
import pytest
import torch

import city_train as ct
import streets_export as se


@pytest.fixture(scope="module")
def data():
    return se.build(6.0)[0]


def test_world_is_the_street_graph(data):
    assert len(data["xy"]) == 112
    moves, node = data["moves"], data["node"]
    # exit flags and moves agree, every move goes to a neighbouring square, and never off the streets
    assert np.array_equal(data["obs"][:, 4:16] > 0, moves >= 0)
    for k in range(len(node)):
        for sector in np.flatnonzero(moves[k] >= 0):
            a, b = node[k], node[moves[k, sector]]
            assert np.abs(data["xy"][a] - data["xy"][b]).sum() == se.SPACING_M
    # the exit at 'back' leads to the square we came from, and is the one opposite the heading
    assert (data["back"] >= 0).all() and (data["back"] == 6).all()
    assert (data["obs"][:, :4].sum(1) == 1).all() and data["obs"].min() >= 0 and data["obs"].max() <= 1


def test_landmarks_follow_distance_and_bearing(data):
    obs, node, heading = data["obs"], data["node"], data["heading"]
    cells = (data["xy"] / se.SPACING_M).astype(int)
    marks = obs[:, 17:].reshape(len(obs), 3, 6)
    for k in (0, 50, 120, 200, len(obs) - 1):
        for j, centre in enumerate(se.LANDMARKS):
            vector = centre - cells[node[k]]
            visible = np.linalg.norm(vector) <= 6.0
            assert marks[k, j, 0] == visible
            if visible:
                assert marks[k, j, 1:5].argmax() == (se.direction_of(vector) - heading[k]) % 4
                assert marks[k, j, 5] in (0.5, 1.0)
            else:
                assert marks[k, j].sum() == 0


def test_works_with_city_train(data, tmp_path):
    path = tmp_path / "s.npz"
    np.savez(path, **data)
    world = ct.World(path)
    states, sectors = world.walk(np.random.default_rng(0), 5000)
    assert (world.moves[states[:-1], sectors] == states[1:]).all()
    assert len(set(world.node[states])) == 112 and (world.hops >= 0).all()
    obs, act = world.tensors(states, sectors)
    assert obs.shape == (1, 5001, 35) and act.shape == (1, 5000, 16)
    torch.manual_seed(0)
    net = ct.make_net(world, 32)
    loss = net.trainStep(*world.tensors(*world.walk(np.random.default_rng(1), 100)))[0]
    assert np.isfinite(float(loss))
    # measures run, the true position is recognised
    fit, _ = world.walk(np.random.default_rng(2), 6000)
    test, _ = world.walk(np.random.default_rng(3), 2000)
    xy = [torch.tensor(world.xy[world.node[s]]) for s in (fit, test)]
    straight, _, unseen, seen = ct.measure(world, xy[0], fit, xy[1], test)
    assert straight > 0.5 and unseen < 30 and seen < 30
