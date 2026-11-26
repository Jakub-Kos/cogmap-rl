
import random
import numpy as np
from collections import deque

# The `ReplayBuffer` class is a data structure that stores tuples of observations, actions, rewards,
# next observations, termination flags, and truncation flags, and allows for efficient sampling of
# random batches from the buffer.
class EpisodeReplayBuffer:
    def __init__(self, capacity_episodes, seq_len, burn_in=0):
        self.episodes = deque(maxlen=capacity_episodes)
        self.seq_len = seq_len
        self.burn_in = burn_in

    def put_episode(self, obs, actions, rewards, terminated):
        self.episodes.append((np.array(obs, dtype=np.float32),
                              np.array(actions), np.array(rewards, dtype=np.float32),
                              np.array(terminated, dtype=np.float32)))

    def get(self, batch_size):
        total_len = self.burn_in + self.seq_len
        obs_dim = self.episodes[0][0].shape[1]

        obs_batch = np.zeros((batch_size, total_len + 1, obs_dim), np.float32)
        action_batch = np.zeros((batch_size, total_len), np.int64)
        reward_batch = np.zeros((batch_size, total_len), np.float32)
        terminated_batch = np.zeros((batch_size, total_len), np.float32)
        mask_batch = np.zeros((batch_size, total_len), np.float32)  # 1 = counts in the loss

        sampled_episodes = random.sample(self.episodes, batch_size)

        for i, (ep_obs, ep_actions, ep_rewards, ep_terminated) in enumerate(sampled_episodes):
            episode_len = len(ep_actions)

            learn_start = random.randint(0, episode_len - 1)   # first step that counts in the loss
            start = max(0, learn_start - self.burn_in)         # sequence start (includes burn-in)
            n_burn = learn_start - start                       # real burn-in steps (<= burn_in)

            valid_steps = min(total_len, episode_len - start)
            end = start + valid_steps

            obs_batch[i, :valid_steps + 1] = ep_obs[start:end + 1]
            action_batch[i, :valid_steps] = ep_actions[start:end]
            reward_batch[i, :valid_steps] = ep_rewards[start:end]
            terminated_batch[i, :valid_steps] = ep_terminated[start:end]
            mask_batch[i, n_burn:valid_steps] = 1              # burn-in and padding stay at 0

        return obs_batch, action_batch, reward_batch, terminated_batch, mask_batch

    def __len__(self):
        return len(self.episodes)