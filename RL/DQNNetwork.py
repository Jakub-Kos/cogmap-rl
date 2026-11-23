
import torch.nn as nn
import torch.nn.functional as F


class DQNNetwork(nn.Module):
    """The neural network used to approximate the Q-function. Should output n_actions Q-values per state."""

    def __init__(self, num_obs, num_actions, hid=64):
        super(DQNNetwork, self).__init__()

        self.fc1 = nn.Linear(num_obs, hid)  # entrada
        self.fc2 = nn.Linear(hid, hid)  # hidden 1
        self.fc3 = nn.Linear(hid, hid)  # hidden 2
        self.Q = nn.Linear(hid, num_actions)  # sortida



    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        output = self.Q(x)

        return output


    def init_weights(self, m):
        if type(m) == nn.Linear:
            nn.init.orthogonal_(m.weight)

class DRQNNetwork(nn.Module):
    def __init__(self, num_obs, num_actions, hid=64):
        super().__init__()
        self.fc1 = nn.Linear(num_obs, hid)
        self.lstm = nn.LSTM(hid, hid, batch_first=True)
        self.Q = nn.Linear(hid, num_actions)

    def forward(self, x, hidden=None):          # x: (B, T, obs)
        x = F.relu(self.fc1(x))
        x, hidden = self.lstm(x, hidden)        # hidden = (h, c)
        return self.Q(x), hidden                # Q: (B, T, act)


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

