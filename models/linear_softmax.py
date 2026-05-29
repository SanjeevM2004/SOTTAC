import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearSoftmaxPolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.linear = nn.Linear(state_dim, action_dim)

    def forward(self, state):
        logits = self.linear(state)
        return logits

def select_action(policy, state):
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    logits = policy(state)
    probs = F.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    log_prob = dist.log_prob(action)

    return action.item(), log_prob

def compute_returns(rewards, gamma=0.99):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns