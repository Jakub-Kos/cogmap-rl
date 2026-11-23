
import random
import numpy as np
from collections import deque

# The `ReplayBuffer` class is a data structure that stores tuples of observations, actions, rewards,
# next observations, termination flags, and truncation flags, and allows for efficient sampling of
# random batches from the buffer.
class ReplayBuffer(object):
    """A replay buffer as commonly used for off-policy Q-Learning methods."""

    def __init__(self, capacity):
        """Initializes replay buffer with certain capacity."""
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def put(self, obs, action, reward, next_obs, terminated, truncated):
        """Put a tuple of (obs, action, rewards, next_obs, terminated) into the replay buffer.
        The max length specified by capacity should never be exceeded. 
        The oldest elements inside the replay buffer should be overwritten first.
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (obs, action, reward, next_obs, terminated, truncated)
        self.position = (self.position + 1) % self.capacity


    def get(self, batch_size):
        """Gives batch_size random samples from the replay buffer."""
        batch = random.sample(self.buffer, min(len(self.buffer),batch_size))
        state, action, reward, next_state, terminated, truncated = map(np.stack, zip(*batch))
        return state, action, reward, next_state, terminated, truncated
    
    def __len__(self):
        """Returns the number of tuples inside the replay buffer."""
        return len(self.buffer)

class EpisodeReplayBuffer:
    def __init__(self, capacity_episodes, seq_len):
        self.episodes = deque(maxlen=capacity_episodes)
        self.seq_len = seq_len

    def put_episode(self, obs, actions, rewards, terminated):
        # obs have T+1 elements (includes the last); el resto, T
        self.episodes.append((np.array(obs, dtype=np.float32),
                              np.array(actions), np.array(rewards, dtype=np.float32),
                              np.array(terminated, dtype=np.float32)))

    def get(self, batch_size):
        seq_len = self.seq_len
        obs_dim = self.episodes[0][0].shape[1]

        obs_batch = np.zeros((batch_size, seq_len + 1, obs_dim), np.float32)
        action_batch = np.zeros((batch_size, seq_len), np.int64)
        reward_batch = np.zeros((batch_size, seq_len), np.float32)
        terminated_batch = np.zeros((batch_size, seq_len), np.float32)
        mask_batch = np.zeros((batch_size, seq_len), np.float32)  # 1 = real step, 0 = padding

        sampled_episodes = random.sample(self.episodes, batch_size)

        for i, (ep_obs, ep_actions, ep_rewards, ep_terminated) in enumerate(sampled_episodes):
            episode_len = len(ep_actions)
            start = random.randint(0, episode_len - 1)
            valid_steps = min(seq_len, episode_len - start)
            end = start + valid_steps

            obs_batch[i, :valid_steps + 1] = ep_obs[start:end + 1]
            action_batch[i, :valid_steps] = ep_actions[start:end]
            reward_batch[i, :valid_steps] = ep_rewards[start:end]
            terminated_batch[i, :valid_steps] = ep_terminated[start:end]
            mask_batch[i, :valid_steps] = 1

        return obs_batch, action_batch, reward_batch, terminated_batch, mask_batch

    def __len__(self):
        return len(self.episodes)