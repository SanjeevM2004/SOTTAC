import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions.normal import Normal


def layer_init(layer, bias_const=0.0):
    torch.nn.init.xavier_uniform_(layer.weight, gain=1.0)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class GaussianPolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_sizes=(32, 32), action_scale=2.0):
        super().__init__()

        self.action_scale = action_scale
        input_layer = layer_init(nn.Linear(state_dim, hidden_sizes[0]))
        output_layer = layer_init(nn.Linear(hidden_sizes[-1], action_dim))

        hidden_layers = []
        for i in range(1, len(hidden_sizes)):
            layer = layer_init(nn.Linear(hidden_sizes[i-1], hidden_sizes[i]))
            hidden_layers += [nn.Softmax(dim=-1), layer]

        layers = [input_layer] + hidden_layers + [nn.Softmax(dim=-1), output_layer]

        self.mean_network = nn.Sequential(*layers)
        self.std_network = nn.Sequential(*layers)
        self.min_std = 1e-6

    def forward(self, state):

        mean = torch.tanh(self.mean_network(state)) * self.action_scale
        log_std = self.std_network(state)
        log_std = torch.clamp(log_std, -5.0, 2.0)
        std = torch.exp(log_std)
        std = torch.clamp(std, min=self.min_std, max=10.0)

        return mean, std

def select_action(policy, state):
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    mean, std = policy(state)
    dist = Normal(mean, std)
    raw_action = dist.sample()
    action = torch.tanh(raw_action)
    log_prob = dist.log_prob(raw_action).sum(dim=-1)
    action = action.detach().cpu().numpy().reshape(-1)

    return action, log_prob

def compute_returns(rewards, gamma=0.99):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns
