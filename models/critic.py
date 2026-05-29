import torch
import torch.nn as nn
import numpy as np

class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        if not torch.is_tensor(state):
            state = torch.as_tensor(state, dtype=torch.float32)
        device = next(self.parameters()).device
        state = state.to(device)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        value = self.net(state)
        return value.squeeze(-1)