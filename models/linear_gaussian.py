import torch
import torch.nn as nn

import torch
import torch.nn as nn


class LinearGaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_sizes=[64, 64], log_std_init=-0.5):
        super().__init__()

        # Build MLP for mean
        layers = []
        in_dim = state_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())  # Tanh activates Non-Linear geometric learning
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))

        self.mean_net = nn.Sequential(*layers)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

    def forward(self, state):
        mean = self.mean_net(state)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std
 
def select_action(policy, state):
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    mean, std = policy(state)
    dist = torch.distributions.Normal(mean, std)
    action = dist.sample()
    log_prob = dist.log_prob(action).sum(dim=-1)
    return action.squeeze(0).detach().numpy(), log_prob

def compute_returns(rewards, gamma=0.99):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns