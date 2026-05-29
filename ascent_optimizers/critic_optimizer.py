import torch
import torch.nn as nn
import torch.nn.functional as F

def critic_optimizer(params, values, targets, adam_optimizer):
    critic_loss = F.mse_loss(values, targets)
    adam_optimizer.zero_grad()
    critic_loss.backward()
    adam_optimizer.step()
    return critic_loss.item()