import torch
import torch.nn as nn
import torch.nn.functional as F

def vga_optimizer(params, log_probs, returns, lr=1e-2, negative_returns=False):
    params = list(params)
    if negative_returns:
        returns = returns - returns.min()
    returns = returns - returns.mean()
    loss = 0
    for log_prob, G in zip(log_probs, returns):
        loss += -log_prob * G
    loss = loss / len(log_probs)
    grads = torch.autograd.grad(loss, params)
    with torch.no_grad():
        for param, grad in zip(params, grads):
            if grad is None:
                continue
            param -= lr * grad