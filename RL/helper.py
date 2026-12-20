import numpy as np
import matplotlib.pyplot as plt
import math
import time
import gymnasium as gym
import sys
from gymnasium.wrappers import RecordVideo
import torch

def rolling_window(a, window, step_size):
    """Create a rolling window view of a numpy array."""

    shape = a.shape[:-1] + (a.shape[-1] - window + 1 - step_size + 1, window)
    strides = a.strides + (a.strides[-1] * step_size,)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)


def episode_reward_plot(rewards, frame_idx, window_size=5, Title=None, step_size=1, updating=False, fig=None, ax=None):
    """Plot episode rewards rolling window mean, min-max range and standard deviation.

    Parameters
    ----------
    rewards : list
        List of episode rewards.
    frame_idx : int
        Current frame index.
    window_size : int
        Rolling window size.
    step_size: int
        Step size between windows.
    updating: bool
        You can try to set updating to True, which hinders matplotlib to create a new window for every plot.
        Doesn't work with my Pycharm SciView currently.
    """

    rewards_rolling = rolling_window(np.array(rewards), window_size, step_size)
    mean = np.mean(rewards_rolling, axis=1)
    std = np.std(rewards_rolling, axis=1)
    min = np.min(rewards_rolling, axis=1)
    max = np.max(rewards_rolling, axis=1)
    x = np.arange(math.floor(window_size / 2), len(rewards) - math.floor(window_size / 2), step_size)

    if fig is None: #or not updating:
        fig = plt.figure()
        ax = fig.add_subplot(111)
    ax.plot(x, mean, color='blue')
    ax.fill_between(x, mean - std, mean + std, alpha=0.3, facecolor='blue')
    ax.fill_between(x, min, max, alpha=0.1, facecolor='red')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title(Title)
    if updating:
        plt.ion()
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)
        plt.show()
    else:
        plt.savefig('episode_rewards.png')
        plt.close()
    return fig,ax


def rollout_agent(agent, numepisodes=10):
    """ Rollout an agent performing inside a Gym environment. """
    lreward = []
    for episode in range(numepisodes):
        obe, _ = agent.reset_env()
        treward = 0
        done = False
        while not done:
            action = agent.select_action([obe], epsilon=0)
            obe, rewarde, terminatede, truncatede, _ = agent.env.step(action)
            treward = rewarde + treward
            if terminatede or truncatede:
                done = True
        lreward.append(treward)
    return lreward



def monitorize_learning(agent, all_rewards, timestep, timesteps, fig, ax, best_mean_reward=0, successes=None):
    """
    The function "monitorize_learning" checks if the agent has solved the environment and performs some
    monitoring tasks specific to the environment.
    
    :param agent: The agent object represents the learning agent that is being monitored. It contains
    information about the environment ID (e.g., 'LunarLander-v2' or 'CartPole-v1')
    :param all_rewards: The `all_rewards` parameter is a list that stores the rewards obtained by the
    agent in each episode of the learning process
    :param timestep: The `timestep` parameter represents the current timestep or iteration of the
    learning process. It is used to keep track of the progress of the agent's learning
    :params 'fig' and 'ax' are used an returned to reus the same figure to update the plots.
    :return: a boolean value indicating whether the learning has been solved or not, and also the figure and axis 
    to reuse for updating the plots in the next iteration.
    """
    n_ep = len(all_rewards)
    window = 50
    success_rate = float(np.mean(successes[-window:])) if successes else 0.0

    # Print every 10 episodes
    if n_ep % 10 == 0:
        print(f'Episode: {n_ep} (epoch {timestep}/{timesteps}). '
                f'Success rate (last {min(window, len(successes))}): {success_rate:.2f}. '
                f'Mean return (last 10): {np.mean(all_rewards[-10:]):.1f}. '
                f'Goal hops: {agent.env.min_goal_hops}-{agent.env.max_goal_hops}. '
                f'Intrinsic reward: {agent.last_rnd_bonus}. '
                f'Aux loss: {agent.last_aux_loss:.4f} (copy baseline: {agent.last_copy_err:.4f})')

    # Solved only when the success rate is high AND the curriculum is at full difficulty
    full_difficulty = agent.env.max_goal_hops is None
    Solved = full_difficulty and len(successes) >= window and success_rate >= 0.95

    # Plot every 10 episodes (replotting at every episode is slow with long runs)
    if n_ep > 5 and n_ep % 10 == 0:
        if ax is not None:
            ax.clear()   # otherwise each call draws on top of the previous lines
        fig, ax = episode_reward_plot(all_rewards, timestep, Title='Experience rewards',
                                        window_size=5, step_size=1, updating=True, fig=fig, ax=ax)

    return Solved, fig, ax, best_mean_reward
