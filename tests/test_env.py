"""Tests for CityNavEnv; need the cached Copenhagen snapshot in data/ (committed, or run scripts/demo_env.py)."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cogmap.agents.her import future_goals
from cogmap.env import CityNavEnv


@pytest.fixture(scope="module")
def env():
    return CityNavEnv()


def test_passes_gymnasium_checker():
    check_env(CityNavEnv(), skip_render_check=True)


def test_obs_matches_space_and_hides_position(env):
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert "position" not in info


def test_reward_and_termination(env):
    env.reset(seed=1)
    _, r, done, trunc, _ = env.step(env.action_space.sample())
    assert r == (0.0 if done else -1.0)


def test_following_shortest_path_reaches_goal(env):
    env.reset(seed=2)
    hops = env._hops_from(env.goal_node)
    for _ in range(env.max_steps):
        ex = env.exits()
        sector = min(ex, key=lambda s: hops[ex[s]])
        _, _, done, trunc, info = env.step(sector)
        if done or trunc:
            break
    assert done and info["success"] and info["achieved_goal"] == info["desired_goal"]


# ---------------------------------------------------------------- curriculum
@pytest.mark.parametrize("lo,hi", [(1, 3), (4, 8), (9, 20)])
def test_start_distance_window(env, lo, hi):
    for seed in range(40):
        _, info = env.reset(seed=seed, options={"min_goal_hops": lo, "max_goal_hops": hi})
        assert lo <= info["shortest_path"] <= hi


def test_set_curriculum_persists_and_can_be_cleared():
    e = CityNavEnv()
    e.set_curriculum(min_goal_hops=2, max_goal_hops=4)
    assert all(2 <= e.reset(seed=s)[1]["shortest_path"] <= 4 for s in range(20))
    e.set_curriculum(max_goal_hops=None)
    assert max(e.reset(seed=s)[1]["shortest_path"] for s in range(60)) > 4


def test_impossible_window_falls_back_instead_of_crashing(env):
    _, info = env.reset(seed=0, options={"min_goal_hops": 10_000})
    assert info["shortest_path"] >= 1


def test_goal_option_forces_goal(env):
    for g in range(env.L):
        assert env.reset(seed=g, options={"goal": g})[1]["desired_goal"] == g


# ----------------------------------------------------------------------- HER
def test_achieved_goal_is_landmark_under_agent(env):
    env.reset(seed=0)
    for i, node in enumerate(env._lm_node):
        assert env.achieved_goal(int(node)) == i
    free = int(np.flatnonzero(env._lm_at < 0)[0])
    assert env.achieved_goal(free) == -1


def test_compute_reward_matches_env_reward(env):
    """The env's own reward must equal compute_reward(achieved, desired) at every step."""
    env.reset(seed=3, options={"max_goal_hops": 6})
    for _ in range(30):
        _, r, done, trunc, info = env.step(env.action_space.sample())
        assert r == env.compute_reward(info["achieved_goal"], info["desired_goal"])
        if done or trunc:
            break


def test_compute_reward_vectorised_and_relabelled(env):
    ach = np.array([-1, 0, 2, 2])
    des = np.array([0, 0, 1, 2])
    assert env.compute_reward(ach, des).tolist() == [-1.0, 0.0, -1.0, 0.0]


def test_relabel_goal_only_changes_goal_slice(env):
    obs, _ = env.reset(seed=4)
    new_goal = (env.goal + 1) % env.L
    out = env.relabel_goal(obs, new_goal)
    assert np.array_equal(out[:-env.L], obs[:-env.L])
    assert out[-env.L:].sum() == 1 and out[-env.L + new_goal] == 1
    batch = env.relabel_goal(np.stack([obs, obs]), np.array([0, 1]))
    assert batch[0, -env.L] == 1 and batch[1, -env.L + 1] == 1
    assert obs[-env.L + env.goal] == 1  # input untouched


def test_future_goals_only_from_later_steps():
    rng = np.random.default_rng(0)
    achieved = np.array([3, -1, -1, 5, -1, 5, 7])
    g = future_goals(achieved, t=0, k=2, rng=rng)
    assert set(g.tolist()) <= {5, 7} and len(g) == 2
    assert len(future_goals(achieved, t=6, k=3, rng=rng)) == 0  # nothing after the last step
    assert set(future_goals(achieved, t=3, k=5, rng=rng).tolist()) == {5, 7}
