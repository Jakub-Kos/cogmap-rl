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
from ReplayBuffer import EpisodeReplayBuffer
import math
import os, pickle, re, glob, random
import networkx as nx
from pathlib import Path

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("cuda:0" if torch.cuda.is_available() else "cpu")


def epsilon_by_timestep(timestep, start=1.0, end=0.05, decay=50000):
    """Exponential decay from `start` to `end`. `decay` is the time constant in env steps."""
    return end + (start - end) * math.exp(-timestep / decay)


class DRQN:
    """The DRQN method."""

    def __init__(self, env, seq_len=32, burn_in=16, hid=64, replay_size=500, batch_size=32, gamma=0.99, lr=5e-4, tau=1e-3, curriculum = True, her_k=0):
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
        self.her_k = her_k          # 0 = HER off; k > 0 = relabeled episodes per real episode
        self.her_episodes = 0       # counter, to check that HER is really producing data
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

        self.replay_buffer = EpisodeReplayBuffer(replay_size, seq_len, burn_in)

        self.dqn_net = DRQNNetwork(self.obs_dim, self.act_dim, hid=hid).to(device)

        self.dqn_target_net = DRQNNetwork(self.obs_dim, self.act_dim, hid=hid).to(device)
        copy_target(self.dqn_target_net, self.dqn_net)

        start = self.env.obs_layout["heading"]
        self.exit_slice = slice(start, start + self.act_dim)     # valid-action flags inside the obs

        self.optimizer_dqn = optim.Adam(self.dqn_net.parameters(), lr=lr)

        self.epoch = 0
        self.all_rewards = []
        self.stage_successes = []

    def _ckpt_path(self, ckpt_dir, tag, step):
        # zero-padded so alphabetical order == chronological order
        return os.path.join(ckpt_dir, f"{tag}_{step:010d}.pt")

    @staticmethod
    def list_checkpoints(ckpt_dir="checkpoints", tag="drqn"):
        """Returns [(step, path), ...] sorted from oldest to newest."""
        found = []
        for p in glob.glob(os.path.join(ckpt_dir, f"{tag}_*.pt")):
            m = re.search(rf"{re.escape(tag)}_(\d+)\.pt$", p)
            if m:
                found.append((int(m.group(1)), p))
        return sorted(found)

    def save_checkpoint(self, ckpt_dir="checkpoints", tag="drqn", save_buffer=False):
        """Atomic save: write to a temp file and rename, so a crash mid-write can't corrupt the checkpoint."""
        os.makedirs(ckpt_dir, exist_ok=True)
        path = self._ckpt_path(ckpt_dir, tag, self.total_steps)
        ckpt = {
            "dqn_net": self.dqn_net.state_dict(),
            "target_net": self.dqn_target_net.state_dict(),
            "optimizer": self.optimizer_dqn.state_dict(),
            "total_steps": self.total_steps,
            "stage": self.stage,
            "epoch": self.epoch,
            "all_rewards": self.all_rewards,
            "stage_successes": self.stage_successes,
        }
        tmp = path + ".tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, path)

        if save_buffer:
            tmp = path + ".buffer.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(list(self.replay_buffer.episodes), f)
            os.replace(tmp, path + ".buffer")
        print(f"[checkpoint] saved at step {self.total_steps} -> {path}")

    def load_checkpoint(self, ckpt_dir="checkpoints", tag="drqn", step=None, load_buffer=True):
        """step=None -> latest version. step=N -> exactly that version.
        You can also pass a full file path as ckpt_dir (and ignore tag/step)."""
        if os.path.isfile(ckpt_dir):
            path = ckpt_dir
        else:
            versions = self.list_checkpoints(ckpt_dir, tag)
            if not versions:
                raise FileNotFoundError(f"No checkpoints '{tag}_*.pt' in {ckpt_dir}")
            if step is None:
                path = versions[-1][1]
            else:
                matches = [p for s, p in versions if s == step]
                if not matches:
                    raise FileNotFoundError(f"No version with step {step}. "
                                            f"Available: {[s for s, _ in versions]}")
                path = matches[0]

        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.dqn_net.load_state_dict(ckpt["dqn_net"])
        self.dqn_target_net.load_state_dict(ckpt["target_net"])
        self.optimizer_dqn.load_state_dict(ckpt["optimizer"])
        self.total_steps = ckpt["total_steps"]
        self.stage = ckpt["stage"]
        self.epoch = ckpt["epoch"]
        self.all_rewards = ckpt["all_rewards"]
        self.stage_successes = ckpt["stage_successes"]

        if load_buffer and os.path.exists(path + ".buffer"):
            with open(path + ".buffer", "rb") as f:
                self.replay_buffer.episodes.extend(pickle.load(f))
        print(f"[checkpoint] loaded {os.path.basename(path)}: step {self.total_steps}, "
            f"stage {self.stage}, buffer episodes {len(self.replay_buffer)}")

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

    def reset_env(self, **kwargs):
        obs, info = self.env.reset(**kwargs)    # e.g. seed=..., options={...}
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

    def add_her_episodes(self, ep_obs, ep_actions, goal, ep_achieved):
        """Hindsight relabeling: for landmarks the agent happened to reach, store a copy of the episode
        (truncated at the first visit) as if that landmark had been the goal."""
        obs = np.asarray(ep_obs, dtype=np.float32)          # (T+1, obs_dim)
        actions = np.asarray(ep_actions)                    # (T,)
        achieved = np.asarray(ep_achieved)                  # (T+1,) landmark id on each visited node, or -1
        lm_node = self.env._lm_node
        goal_node = lm_node[goal]

        # First step t >= 1 at which each (distinct) landmark node is reached, excluding the original goal
        first_visit = {}
        for t in range(1, len(achieved)):
            a = achieved[t]
            if a >= 0 and lm_node[a] != goal_node and lm_node[a] not in first_visit:
                first_visit[lm_node[a]] = t
        if not first_visit:
            return

        chosen = random.sample(list(first_visit.values()), min(self.her_k, len(first_visit)))
        for t in chosen:
            new_goal = int(achieved[t])
            new_obs = self.env.relabel_goal(obs[:t + 1], new_goal)               # (t+1, obs_dim)
            new_actions = actions[:t]                                            # (t,)
            new_rewards = self.env.compute_reward(achieved[1:t + 1], new_goal)   # (t,): -1 ... -1, 0
            new_terminated = (new_rewards == 0)                                  # True only at the last step
            self.replay_buffer.put_episode(new_obs, new_actions, new_rewards, new_terminated)
            self.her_episodes += 1


    def learn(self, timesteps, epochs=500, save_every=50000, ckpt_dir="checkpoints",
          tag="drqn", save_buffer=False):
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
        # all_rewards = [] # it is in self now

        # Initialize figure and axis for plotting
        fig=None
        ax=None

        # Reset environment and episode reward
        if self.use_curriculum:
            self.apply_stage() 
        obs, info = self.reset_env()
        episode_goal = info["desired_goal"]
        episode_achieved = [info["achieved_goal"]]
        episode_rewards = []
        episode_obs = [obs]
        episode_terminated = []
        episode_actions = []
        # successes = []
        # stage_successes = [] # it is in self now
        epochs = epochs - self.epoch
        try:
            for epoch in range(epochs):
                self.epoch += 1
                for timestep in range(1, timesteps + 1):

                    # No need to compute gradients when only predicting action
                    with torch.no_grad():
                        epsilon = epsilon_by_timestep(timestep=self.total_steps)
                        action = self.select_action(obs, epsilon=epsilon)
                        
                        next_state, reward, terminated, truncated, info = self.env.step(action)
                        episode_achieved.append(info["achieved_goal"])
                        # self.replay_buffer.put(obs, action, reward, next_state, terminated, truncated)
                        obs = next_state

                        episode_obs.append(next_state)
                        episode_actions.append(action)
                        episode_rewards.append(reward)
                        episode_terminated.append(terminated)
                        

                        # If episode ended (terminated or truncated)... 
                        if terminated or truncated:

                            # ...reset environment and log episode reward
                            self.all_rewards.append(sum(episode_rewards))
                            if self.her_k > 0:
                                self.add_her_episodes(episode_obs, episode_actions, episode_goal, episode_achieved)
                            obs, info = self.reset_env()
                            episode_goal = info["desired_goal"]
                            episode_achieved = [info["achieved_goal"]]
                            self.replay_buffer.put_episode(episode_obs, episode_actions, episode_rewards, episode_terminated)
                            # successes.append(bool(terminated))
                            self.stage_successes.append(bool(terminated))
                            episode_rewards = []
                            episode_obs = [obs]
                            episode_terminated = []
                            episode_actions = []
                            if self.use_curriculum:
                                if self.maybe_advance_curriculum(self.stage_successes):
                                    self.stage_successes.clear()
                                    print(f'>>> Curriculum stage {self.stage}: {self.curriculum[self.stage]}')

                            # ...monitorize print or plot rewards and break if solved according to conds of the environment
                            # implemented in monitorize_learning function
                            Solved, fig, ax, _ = monitorize_learning(self, self.all_rewards, epoch, epochs, fig, ax, successes=self.stage_successes)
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

                    if self.total_steps % save_every == 0:
                        self.save_checkpoint(ckpt_dir, tag, save_buffer=save_buffer)
        except KeyboardInterrupt:
            print("Interrupted by user, saving checkpoint...")
        finally:
            self.save_checkpoint(ckpt_dir, tag, save_buffer=save_buffer)

        # Plot the rewards
        episode_reward_plot(self.all_rewards, timesteps, Title='Experience rewards', window_size=5, step_size=1)
    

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
    
    def evaluate(self, n_episodes=10, out_dir="figures/eval", min_hops=1, max_hops=None,
                max_steps=600, seed=1000):
        """Greedy rollout (epsilon=0). Renders each episode against the shortest path."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.env.set_curriculum(min_goal_hops=min_hops, max_goal_hops=max_hops, max_steps=max_steps)

        graph = nx.Graph([(u, v) for u, nb in enumerate(self.env.city.adj) for v in nb])
        results = []

        for ep in range(n_episodes):
            obs, _ = self.reset_env(seed=seed + ep)        # also resets the LSTM hidden state
            done = trunc = False
            while not (done or trunc):
                action = self.select_action(obs, epsilon=0.02)
                obs, _, done, trunc, _ = self.env.step(action)

            optimal = nx.shortest_path(graph, self.env.path[0], self.env.goal_node)
            steps, best = self.env.t, len(optimal) - 1
            results.append((bool(done), steps, best))

            render.episode(self.env, out_dir / f"eval_{ep:03d}.png", extra_path=optimal,
                        title=f"Greedy agent: {'reached goal' if done else 'timed out'} "
                                f"({steps} steps, optimal {best})")

        wins = [r for r in results if r[0]]
        print(f"[eval] success {len(wins)}/{n_episodes}")
        if wins:
            ratio = np.mean([s / b for _, s, b in wins])
            print(f"[eval] mean steps / optimal (successful episodes): {ratio:.2f}")
        print(f"[eval] figures written to {out_dir}")
        return results
 
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    ap.add_argument("--step", type=int, default=None, help="resume from this specific version")
    ap.add_argument("--list", action="store_true", help="list available versions and exit")
    ap.add_argument("--radius", type=float, default=900)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--refresh", action="store_true", help="re-download and rebuild")
    ap.add_argument("--eval", action="store_true", help="evaluate a checkpoint and render episodes")
    a = ap.parse_args()

    # Create gym environment
    env = CityNavEnv(radius=a.radius, refresh=a.refresh)
    env.reset(seed=a.seed)
    print(env._hops_from(env.goal_node).max())
    for g, lm in enumerate(env.city.landmarks):
        hops = env._hops_from(lm.node)
        print(f"[{g:2d}] {lm.name:35s} max hops: {hops.max()}")

    worst = max(env._hops_from(lm.node).max() for lm in env.city.landmarks)
    print("Worst-case optimal steps:", worst)
    # Create DQN agent
    dqn = DRQN(env, hid=256, replay_size=20000, batch_size=64, gamma=0.999, lr=0.0003, tau=0.2, seq_len=16, burn_in=8, her_k=4)
    if a.eval:
        dqn.load_checkpoint("checkpoints", "drqn", step=a.step)
        dqn.evaluate(n_episodes=10, out_dir=f"figures/eval_{dqn.total_steps}")
        sys.exit()
    if a.list:
        for step, path in DRQN.list_checkpoints("checkpoints", "drqn"):
            print(step, path)
        sys.exit()

    if a.resume or a.step is not None:
        dqn.load_checkpoint("checkpoints", "drqn", step=a.step)   # step=None -> latest
    # Train the DQN agent
    dqn.learn(timesteps=15000, epochs=500, save_every=50000)
