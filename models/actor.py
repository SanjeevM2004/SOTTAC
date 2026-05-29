import torch
import torch.nn as nn
import torch.nn.functional as F
from .linear_softmax import LinearSoftmaxPolicy
from .policy_network import PolicyNetwork
from .gaussian_policy_network import GaussianPolicyNetwork
from .linear_gaussian import LinearGaussianPolicy


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, model_type="LinearSoftmax"):
        super().__init__()
        if model_type == "LinearSoftmax":
            self.policy = LinearSoftmaxPolicy(state_dim, action_dim)
        elif model_type == "PolicyNetwork":
            self.policy = PolicyNetwork(state_dim, action_dim)
        elif model_type == "GaussianPolicyNetwork":
            self.policy = GaussianPolicyNetwork(state_dim, action_dim)
        elif model_type == "LinearGaussian":
            self.policy = LinearGaussianPolicy(state_dim, action_dim)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    def forward(self, state):
        """
        Input: state tensor of shape (batch, state_dim)
        Output: logits of shape (batch, action_dim)
        """
        return self.policy(state)


def select_action(policy, state, device="cpu"):
    state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    out = policy(state)
    
    if isinstance(out, tuple):
        mean, std = out
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action.squeeze(0).cpu().numpy(), log_prob, entropy
    else:
        dist = torch.distributions.Categorical(logits=out)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action.item(), log_prob, entropy

def compute_returns(rewards, gamma=0.99):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns