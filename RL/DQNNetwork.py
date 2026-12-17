
import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np

class RNDModule(nn.Module):
    """Random Network Distillation: novelty = prediction error against a frozen random network."""
    def __init__(self, in_dim, hid=128, out_dim=64):
        super().__init__()
        def mlp():
            return nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, out_dim))
        self.target = mlp() # Random weights
        self.predictor = mlp() # Random weights (since using the function, different init than target)
        for p in self.target.parameters():
            p.requires_grad_(False)          # the target never trains

    def forward(self, x):                    # x: (..., in_dim) -> error (...,)
        with torch.no_grad():
            t = self.target(x)
        return ((self.predictor(x) - t) ** 2).mean(-1)

class RunningMeanStd:
    """Running mean/variance (parallel update formula).
    Is used to normalize the observation (not everything has the same rang).

    """
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):                     # x: (N, *shape)
        x = np.asarray(x, np.float64)
        b_mean, b_var, b_n = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean = self.mean + delta * b_n / tot # Is the same as recalculating the mean taking into account both means, the new one and the previous one
        m2 = self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot # Variance correction using delta
        self.var = m2 / tot
        self.count = tot

class DRQNNetwork(nn.Module):
    def __init__(self, num_obs, num_actions, hid=64, aux_dim=0):
        super().__init__()
        self.fc1 = nn.Linear(num_obs, hid)
        self.lstm = nn.LSTM(hid, hid, batch_first=True)
        self.Q = nn.Linear(hid, num_actions)
        self.num_actions = num_actions
        self.aux = None
        if aux_dim > 0:                      # next-observation head; absent if the aux task is off
            self.aux = nn.Sequential(nn.Linear(hid + num_actions, hid), nn.ReLU(),
                                     nn.Linear(hid, aux_dim))

    def forward(self, x, hidden=None, return_x=False):          # x: (B, T, obs)
        x = F.relu(self.fc1(x))
        x, hidden = self.lstm(x, hidden)        # hidden = (h, c)
        if return_x:
            return self.Q(x), hidden, x
        return self.Q(x), hidden                # Q: (B, T, act)
    
    def predict_next(self, feat, actions):
        """feat: (B, T, hid), actions: (B, T) int64 -> predicted next obs (B, T, aux_dim)."""
        a = F.one_hot(actions, self.num_actions).to(feat.dtype)
        return self.aux(torch.cat([feat, a], dim=-1))


def copy_target(target, source):
    """Copies the parameters from the source network to the target network.
    Args:
     -target (nn.Module): The target network to copy the parameters to.
     -source (nn.Module): The source network to copy the parameters from.
    """
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)

def soft_update(target_model, local_model,tau):
    """
    The function performs a soft update of the target model's parameters using the local model's
    parameters and a given tau value.
    Args:
     - target_model (nn.Module) : The target_model is the model that we want to update gradually towards the
    local_model
     - local_model (nn.Module): The local_model is the model whose parameters we want to update. It is the model
    that we want to use to update the target_model
     - tau (float): The parameter "tau" is a value between 0 and 1 that determines the weight given to the
    local model's parameters when updating the target model's parameters. A higher value of tau gives
    more weight to the local model's parameters, while a lower value gives more weight to the target
    model's
    """
    for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
          target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)

