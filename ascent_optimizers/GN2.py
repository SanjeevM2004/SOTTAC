import torch
import torch.nn as nn
import torch.nn.functional as F

def gn2_optimizer(params, log_probs, returns, lr=1e-3, cg_iters=10, damping=1e-2, negative_returns=False):

    params = list(params)
    if negative_returns:    
        returns = returns - returns.min()
    returns_grad = (returns - returns.mean()) / (returns.std() + 1e-8)
    returns_hess = torch.clamp(returns_grad, min=0.0)

    reward = 0.0
    for log_prob, G in zip(log_probs, returns_grad):
        reward += log_prob * G
    reward /= len(log_probs)

    grads = torch.autograd.grad(reward, params, retain_graph=True, create_graph=True)
    grad_vec = torch.cat([
        (g if g is not None else torch.zeros_like(p)).flatten()
        for p, g in zip(params, grads)
    ]).detach()

    g_list = []
    for log_prob in log_probs:
        score_grads = torch.autograd.grad(log_prob, params, retain_graph=True, create_graph=True)
        g_t = torch.cat([
            (gr if gr is not None else torch.zeros_like(p)).flatten()
            for p, gr in zip(params, score_grads)
        ])
        g_list.append(g_t)

    def Fvp(v, returns_hess):
        result = torch.zeros_like(v)

        for g_t, G in zip(g_list, returns_hess):
            gtv = torch.dot(g_t, v)
            hv = torch.autograd.grad(gtv, params, retain_graph=True)
            hv_vec = torch.cat([
                (h if h is not None else torch.zeros_like(p)).flatten()
                for p, h in zip(params, hv)
            ])
            result += G * hv_vec

        result /= len(g_list)
        return -result + damping * v

    delta = torch.zeros_like(grad_vec)
    r = grad_vec.clone()
    p = r.clone()

    for i in range(cg_iters):
        Hp = Fvp(p, returns_hess)
        denom = torch.dot(p, Hp)

        if denom <= 1e-8:
            break
        
        rr = torch.dot(r, r)
        alpha = rr / (denom + 1e-8)
        delta = delta + alpha * p
        r_new = r - alpha * Hp

        if torch.norm(r_new) < 1e-8:
            break

        beta = torch.dot(r_new, r_new) / (rr + 1e-8)
        p = r_new + beta * p
        r = r_new

    delta = delta.detach()

    #Hp = Fvp(delta, returns)
    #if torch.dot(delta, Hp) < 0:
    #    delta = grad_vec

    idx = 0
    with torch.no_grad():
        for param in params:
            numel = param.numel()
            update = delta[idx:idx + numel].view_as(param)
            param += lr * update
            idx += numel