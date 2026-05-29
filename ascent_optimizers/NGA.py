import torch
import torch.nn as nn
import torch.nn.functional as F

def nga_optimizer(params, log_probs, returns, lr=1e-3, cg_iters=15, damping=1e-8, negative_returns=False):

    if negative_returns:
        returns = returns - returns.min()
    returns_grad = (returns - returns.mean()) / (returns.std() + 1e-8)
    params = list(params)
    reward = 0.0
    for log_prob, G in zip(log_probs, returns_grad):
        reward += log_prob * G
    reward /= len(log_probs)

    # Compute Gradient 
    grads = torch.autograd.grad(reward, params, retain_graph=True)
    grad_vec = torch.cat([
        (g if g is not None else torch.zeros_like(p)).flatten()
        for p, g in zip(params, grads)
    ])

    # Fisher Information matrix (F) vector product (Fv)
    def Fvp(v):
        result = torch.zeros_like(v)
        for log_prob in zip(log_probs):
            score_grads = torch.autograd.grad(log_prob, params, retain_graph=True)
            g_t = torch.cat([
                (g if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params, score_grads)
            ])
            gv = torch.dot(g_t, v)
            result += gv * g_t
        result /= len(log_probs)
        # Ridge regularization
        result += damping * v
        return result

    # HVP-based iterative delta update
    delta = torch.zeros_like(grad_vec)
    r = grad_vec.clone()
    p = r.clone()
    for _ in range(cg_iters):
        Hp = Fvp(p)
        denom = torch.dot(p, Hp)
        if denom.abs() < 1e-10:
            break
        alpha = torch.dot(r, r) / (denom + 1e-8)
        delta = delta + alpha * p
        r_new = r - alpha * Hp
        if torch.norm(r_new) < 1e-8:
            break
        beta = torch.dot(r_new, r_new) / (torch.dot(r, r) + 1e-8)
        p = r_new + beta * p
        r = r_new
    delta = delta.detach()

    # Policy parameter update
    idx = 0
    with torch.no_grad():
        for param in params:
            numel = param.numel()
            update = delta[idx:idx + numel].view_as(param)
            param += lr * update
            idx += numel