import gymnasium as gym
import torch
import torch.nn as nn
from cogmap.env import CityNavEnv
from cogmap.env import render
import torch.optim as optim
import argparse
import sys
from DQNNetwork import DQNNetwork, copy_target, soft_update, DRQNNetwork
from helper import episode_reward_plot, monitorize_learning
import numpy as np
from ReplayBuffer import ReplayBuffer, EpisodeReplayBuffer
import math

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("cuda:0" if torch.cuda.is_available() else "cpu")


def epsilon_by_timestep(timestep, start=1.0, end=0.05, decay=50000):
    """Exponential decay from `start` to `end`. `decay` is the time constant in env steps."""
    return end + (start - end) * math.exp(-timestep / decay)


class DRQN:
    """The DRQN method."""

    def __init__(self, env, seq_len = 10, hid=64, replay_size=500, batch_size=32, gamma=0.99, lr=5e-4, tau=1e-3, curriculum = True):
        """ Initializes the DQN method.
        
        Parameters
        ----------
        env: gym.Environment
            The gym environment the agent should learn in.
        hid: int
            The number of neurons in the 2 hidden layers of the DQN network.
        replay_size: int
            The size of the replay buffer.
        batch_size: int
            The number of replay buffer entries an optimization step should be performed on.
        gamma: float
            The discount factor.
        lr: float
            Adam optimizer learning rate.        
        """
        # Curriculum
        self.use_curriculum = curriculum
        self.curriculum = [
            (1,  3,    200),
            (1,  3,    100),
            (1,  3,    60),
            (1,  6,   200),
            (1,  6,   100),
            (1, 10,   300),
            (1, 10,   150),
            (1, 16,   440),
            (1, 16,   220),
            (1, 25,   640),
            (1, 25,   320),
            (1, 40,   900),
            (1, 40,   450),
            (1, None, 1200), 
            (1, None, 600),    # up to 65 hops
        ]
        self.stage = 0
        self.total_steps = 1
        # I have to change the env
        self.env = env
        if isinstance(self.env.action_space, gym.spaces.Box):
            raise NotImplementedError('Continuous actions not implemented!')
        
        # Store parameters as member variables
        # Manually thing about it
        self.obs_dim, self.act_dim = self.env.observation_space.shape[0], self.env.action_space.n
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.hidden = None

        self.replay_buffer = EpisodeReplayBuffer(replay_size, seq_len)

        self.dqn_net = DRQNNetwork(self.obs_dim, self.act_dim, hid=hid).to(device)

        self.dqn_target_net = DRQNNetwork(self.obs_dim, self.act_dim, hid=hid).to(device)
        copy_target(self.dqn_target_net, self.dqn_net)

        start = self.env.obs_layout["heading"]
        self.exit_slice = slice(start, start + self.act_dim)     # valid-action flags inside the obs

        self.optimizer_dqn = optim.Adam(self.dqn_net.parameters(), lr=lr)

    def apply_stage(self):
        lo, hi, steps = self.curriculum[self.stage]
        self.env.set_curriculum(min_goal_hops=lo, max_goal_hops=hi, max_steps=steps)

    def maybe_advance_curriculum(self, stage_successes, threshold=0.8, window=50):
        """Move to the next stage if the success rate in the current one is high enough."""
        if self.stage >= len(self.curriculum) - 1:
            return False
        if len(stage_successes) >= window and np.mean(stage_successes[-window:]) >= threshold:
            self.stage += 1
            self.apply_stage()
            return True
        return False

    def reset_hidden(self):
        self.hidden = None

    def reset_env(self):
        obs, info = self.env.reset()
        self.reset_hidden()
        return obs, info

    def select_action(self, state, epsilon=0.0):
        """Selects the best action based on state. With probability epsilon take random action
        We only allow valid actions to be choosen
        Returns
        -------
        int
            The action to be taken.

        Rn is epsilon greedy
        """
        state = np.asarray(state, dtype=np.float32)
        valid = state[self.exit_slice] > 0.5    # (act_dim,) I use 0.5 to check which positions are 1 in a robust way
        with torch.no_grad():
            # Since self.hidden has the information of the previous states, we only pass to the LSTM one observation
            s = torch.as_tensor(state, dtype=torch.float32, device=device).view(1, 1, -1)
            Qs, self.hidden = self.dqn_net(s, self.hidden)
        Qs = Qs.detach().cpu().numpy().reshape(-1)
        if np.random.random() <= epsilon:
            return int(np.random.choice(np.flatnonzero(valid)))
        Qs[~valid] = -np.inf
        return int(np.argmax(Qs))




    def learn(self, timesteps, epochs = 500):
        """Train the agent for timesteps steps inside self.env.
        After every step taken inside the environment observations, rewards, etc. have to be saved inside the replay buffer.
        If there are enough elements already inside the replay buffer (>batch_size), compute MSBE loss and optimize DQN network.

        Parameters
        ----------
        timesteps: int
            Number of timesteps to increase the epoch
        epoch: int
            Number of epochs done in the max difficulty of the curriculum
            
        """
        
        # Initialize all_rewards list for plotting rewards per episode
        all_rewards = []

        # Initialize figure and axis for plotting
        fig=None
        ax=None

        # Reset environment and episode reward
        if self.use_curriculum:
            self.apply_stage() 
        obs, _ = self.reset_env()

        episode_rewards = []
        episode_obs = [obs]
        episode_terminated = []
        episode_actions = []
        # successes = []
        stage_successes = []

        for epoch in range(epochs):
            for timestep in range(1, timesteps + 1):

                # No need to compute gradients when only predicting action
                with torch.no_grad():
                    epsilon = epsilon_by_timestep(timestep=self.total_steps)
                    action = self.select_action(obs, epsilon=epsilon)
                    
                    next_state, reward, terminated, truncated, _ = self.env.step(action)

                    # self.replay_buffer.put(obs, action, reward, next_state, terminated, truncated)
                    obs = next_state

                    episode_obs.append(next_state)
                    episode_actions.append(action)
                    episode_rewards.append(reward)
                    episode_terminated.append(terminated)
                    

                    # If episode ended (terminated or truncated)... 
                    if terminated or truncated:

                        # ...reset environment and log episode reward
                        all_rewards.append(sum(episode_rewards))
                        obs, _ = self.reset_env()
                        self.replay_buffer.put_episode(episode_obs, episode_actions, episode_rewards, episode_terminated)
                        # successes.append(bool(terminated))
                        stage_successes.append(bool(terminated))
                        episode_rewards = []
                        episode_obs = [obs]
                        episode_terminated = []
                        episode_actions = []
                        if self.use_curriculum:
                            if self.maybe_advance_curriculum(stage_successes):
                                stage_successes.clear()
                                print(f'>>> Curriculum stage {self.stage}: {self.curriculum[self.stage]}')

                        # ...monitorize print or plot rewards and break if solved according to conds of the environment
                        # implemented in monitorize_learning function
                        Solved, fig, ax, _ = monitorize_learning(self, all_rewards, epoch, epochs, fig, ax, successes=stage_successes)
                        if Solved: 
                            print('Solved after ', timestep,' timesteps!')
                            break
                    self.total_steps +=1

                # If there is enough data in the replay buffer, perform an optimization step
                if len(self.replay_buffer) >= self.batch_size:
                    loss = self.compute_msbe_loss()
                    self.optimizer_dqn.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.dqn_net.parameters(), 10)
                    self.optimizer_dqn.step()

                soft_update(self.dqn_target_net, self.dqn_net, self.tau)


        # Plot the rewards
        episode_reward_plot(all_rewards, timestep, Title='Experience rewards', window_size=5, step_size=1)

    

    # def compute_msbe_loss(self):
    #     """Compute the MSBE loss between self.dqn_net predictions and expected Q-values.
        
    #     Returns
    #     -------
    #     float
    #         The MSE between Q-value prediction and expected Q-values.
    #     """

    #     # Get the data. Should be 6 numpy arrays of size batch_size
    #     state_batch, action_batch, reward_batch, next_state_batch, terminated_batch, truncated_batch = self.replay_buffer.get(self.batch_size)

    #     # Move data to Tensor and also to device to take profit of GPU if available
    #     state_batch = torch.FloatTensor(state_batch).to(device)
    #     action_batch = torch.Tensor(action_batch).to(dtype=torch.long).to(device).unsqueeze(1)
    #     next_state_batch = torch.FloatTensor(next_state_batch).to(device)
    #     reward_batch = torch.FloatTensor(reward_batch).to(device).unsqueeze(1)
    #     terminated_batch = torch.FloatTensor(terminated_batch).to(dtype=torch.long).to(device).unsqueeze(1)
    #     truncated_batch = torch.FloatTensor(truncated_batch).to(dtype=torch.long).to(device).unsqueeze(1)

    #     Q_next = torch.max(self.dqn_target_net(next_state_batch).detach(), dim=1, keepdim=True)[0]

    #     target = reward_batch + self.gamma * Q_next * (1-terminated_batch)

    #     Q_expected = torch.gather(self.dqn_net(state_batch), 1, action_batch)

    #     criteria = nn.MSELoss()
    #     loss = criteria(target, Q_expected)
 
    #     return loss

    def compute_msbe_loss(self):
        """Compute the MSBE loss between self.dqn_net predictions and expected Q-values.
        
        Returns
        -------
        float
            The MSE between Q-value prediction and expected Q-values.
        Since there are more than one step, here is calculated the mse of all the predictions.
        """
        obs_batch, action_batch, reward_batch, terminated_batch, mask_batch = self.replay_buffer.get(self.batch_size)

        # Move data to tensors on the right device
        obs_batch = torch.as_tensor(obs_batch, device=device)                # (B, seq_len + 1, obs_dim)
        action_batch = torch.as_tensor(action_batch, device=device)          # (B, seq_len)
        reward_batch = torch.as_tensor(reward_batch, device=device)          # (B, seq_len)
        terminated_batch = torch.as_tensor(terminated_batch, device=device)  # (B, seq_len)
        mask_batch = torch.as_tensor(mask_batch, device=device)              # (B, seq_len)

        # Q-values of the online network for every observation in the sequence
        all_q_values, _ = self.dqn_net(obs_batch)                            # (B, seq_len + 1, act_dim)

        # Q(s_t, a_t): keep the first seq_len steps and pick the Q-value of the action taken
        current_q_values = all_q_values[:, :-1]                              # (B, seq_len, act_dim)
        q_taken = current_q_values.gather(2, action_batch.unsqueeze(-1)).squeeze(-1)  # (B, seq_len)

        # max_a' Q_target(s_{t+1}, a'): keep the last seq_len steps (the "next" observations)
        
        with torch.no_grad():
            all_target_q_values, _ = self.dqn_target_net(obs_batch)
            next_obs = obs_batch[:, 1:]                                          # (B, seq_len, obs_dim)
            valid_next = next_obs[..., self.exit_slice] > 0.5                    # (B, seq_len, act_dim)

            next_q = all_target_q_values[:, 1:].masked_fill(~valid_next, -1e9)
            max_next_q = next_q.max(dim=2)[0]
            # padding steps are all zeros -> no valid action -> avoid garbage values
            max_next_q = torch.where(valid_next.any(dim=2), max_next_q, torch.zeros_like(max_next_q))

            td_target = reward_batch + self.gamma * max_next_q * (1 - terminated_batch)

        # Masked MSE: padding steps (mask = 0) do not contribute to the loss
        squared_error = (q_taken - td_target) ** 2                           # (B, seq_len)
        loss = (squared_error * mask_batch).sum() / mask_batch.sum()

        return loss
    
 
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=900)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--refresh", action="store_true", help="re-download and rebuild")
    a = ap.parse_args()

    # Create gym environment
    env = CityNavEnv(radius=a.radius, refresh=a.refresh)
    print(env._hops_from(env.goal_node).max())
    # Create DQN agent
    dqn = DRQN(env, hid=256, replay_size=20000, batch_size=64, gamma=0.999, lr=0.0015, tau=0.2, seq_len=5) 
    
    # Train the DQN agent
    timesteps = 15000
    dqn.learn(timesteps)
    exit()
    # Visualize the agent
    env = gym.make(env_id, render_mode='human')
