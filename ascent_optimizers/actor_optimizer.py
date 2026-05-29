import torch
import torch.nn.functional as F

def actor_optimizer(params, log_probs, advantages, entropies, optimizer_type, sgd_optimizer, lr, cg_iters=30, damping=1e-2, negative_returns=False, entropy_coef=0.01, max_delta_norm=1.0,):
    params = list(params)

    for group in sgd_optimizer.param_groups:
        group["lr"] = lr

    sgd_optimizer.zero_grad(set_to_none=True)
    
    advantage = advantages.detach()

    if advantage.numel() > 1:
        adv_std = advantage.std(unbiased=False)
        advantage = advantage - advantage.mean()
        if adv_std > 1e-8:
            advantage = advantage / (adv_std + 1e-8)

    B = log_probs.numel()

    # We maximize this objective.
    objective = (log_probs * advantage).mean() + entropy_coef * entropies.mean()

    is_second_order = optimizer_type != "Vanilla GA"

    def flat_grad(scalar_or_vector, params, grad_outputs=None, retain_graph=True, create_graph=True):
        grads = torch.autograd.grad(scalar_or_vector, params, grad_outputs=grad_outputs, retain_graph=retain_graph, create_graph=create_graph, allow_unused=True)

        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])

    grad_vec = flat_grad(objective, params, retain_graph=is_second_order, create_graph=is_second_order).detach()

    def compute_Jv(v):
        u = torch.zeros_like(log_probs, requires_grad=True)
        JTu = flat_grad(log_probs, params, grad_outputs=u, retain_graph=True, create_graph=True)
        JTu_dot_v = torch.dot(JTu, v)
        Jv = torch.autograd.grad(JTu_dot_v, u, retain_graph=True, create_graph=True)[0]
        return Jv

    def empirical_fisher_vp(v, weights=None):

        Jv = compute_Jv(v)
        if weights is None:
            grad_outputs = Jv / B
        else:
            grad_outputs = (weights.detach() * Jv) / B
        Fv = flat_grad(log_probs, params, grad_outputs=grad_outputs, retain_graph=True, create_graph=True)
        return Fv

    def weighted_logprob_hvp(v, weights):
        scalar = (weights.detach() * log_probs).mean()
        g = flat_grad(scalar,params,retain_graph=True,create_graph=True) 
        gv = torch.dot(g, v)
        Hv = flat_grad(gv, params, retain_graph=True, create_graph=True)
        return Hv

    def objective_hvp(v):

        g = flat_grad(objective, params, retain_graph=True, create_graph=True)
        gv = torch.dot(g, v)
        Hv = flat_grad(gv, params, retain_graph=True, create_graph=True)
        return Hv

    if optimizer_type in ["Policy Hessian", "GN1", "GN2", "Natural GA"]:

        def Fvp(v):
            if optimizer_type == "Natural GA":
                result = empirical_fisher_vp(v)

            elif optimizer_type == "GN1":
                result = empirical_fisher_vp(v, weights=advantage.abs())
                result = result + weighted_logprob_hvp(v, weights=advantage)

            elif optimizer_type == "GN2":
                result = weighted_logprob_hvp(v, weights=advantage)

            elif optimizer_type == "Policy Hessian":
                result = objective_hvp(v)

            return -result + damping * v

        delta = torch.zeros_like(grad_vec)
        r = grad_vec.clone()
        p = r.clone()

        for k in range(cg_iters):
            Hp = Fvp(p).detach()
            denom = torch.dot(p, Hp)
            if denom <= 1e-10:
                if k == 0:
                    delta = grad_vec.clone()
                break
            rr = torch.dot(r, r)
            alpha = rr / (denom + 1e-8)
            delta = delta + alpha * p
            r_new = r - alpha * Hp
            if torch.norm(r_new) < 1e-2:
                break
            beta = torch.dot(r_new, r_new) / (rr + 1e-8)
            p = r_new + beta * p
            r = r_new
        delta = delta.detach()

    elif optimizer_type == "Vanilla GA":
        delta = grad_vec.detach()

    else:
        raise ValueError(f"Unknown optimizer_type: {optimizer_type}")

    delta_norm = torch.norm(delta)

    idx = 0
    for param in params:
        numel = param.numel()
        delta_slice = delta[idx:idx + numel].view_as(param)
        param.grad = (-delta_slice).detach().clone()
        idx += numel

    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
    sgd_optimizer.step()

    return {
        "objective": objective.detach().item(),
        "delta_norm": delta_norm.detach().item(),
        "grad_norm": torch.norm(grad_vec).detach().item(),
    }

'''
import torch.nn as nn
import torch.nn.functional as F

def actor_optimizer(params, log_probs, advantages, entropies, optimizer_type, sgd_optimizer, lr, cg_iters=30, damping=1e-2, negative_returns=False):
    params = list(params)
    sgd_optimizer.zero_grad()
    advantage = advantages.detach()
    if advantage.numel() > 1:
        adv_std = advantage.std()
        if adv_std > 1e-8:
            advantage = (advantage - advantage.mean()) / (adv_std + 1e-8)
        else:
            advantage = advantage - advantage.mean()

    mean_log_prob = log_probs.mean()
    actor_loss = -(log_probs * advantage).mean() - 0.01 * entropies.mean()

    is_second_order = optimizer_type != "Vanilla GA"
    grads = torch.autograd.grad(actor_loss, params, retain_graph=is_second_order, create_graph=is_second_order)
    grad_vec = torch.cat([
        (g if g is not None else torch.zeros_like(p)).flatten()
        for p, g in zip(params, grads)
    ]).detach()

    if optimizer_type in ["Policy Hessian", "GN1", "GN2", "Natural GA"]:
        score_grads = torch.autograd.grad(mean_log_prob, params, retain_graph=True, create_graph=True)
        g_t = torch.cat([
            (g if g is not None else torch.zeros_like(p)).flatten()
            for p, g in zip(params, score_grads)
        ])

        def Fvp(v, advantages_mean):
            result = torch.zeros_like(v)
            gtv = torch.dot(g_t, v)
            h1 = gtv * g_t

            if optimizer_type == "Policy Hessian":
                a_grad = advantages_mean * g_t
                phv = torch.dot(a_grad, v)
                ph_grads = torch.autograd.grad(phv, params, retain_graph=True)
                ph_vec = torch.cat([
                    (h if h is not None else torch.zeros_like(p)).flatten()
                    for p, h in zip(params, ph_grads)
                ])
                result += advantages_mean * h1 + ph_vec
            elif optimizer_type == "Natural GA":
                result += h1
            elif optimizer_type in ["GN1", "GN2"]:
                h2_v = torch.autograd.grad(gtv, params, retain_graph=True)
                h2_vec = torch.cat([
                    (h if h is not None else torch.zeros_like(p)).flatten()
                    for p, h in zip(params, h2_v)
                ])
                if optimizer_type == "GN1":
                    result += advantages_mean * (h1 + h2_vec)
                elif optimizer_type == "GN2":
                    result += advantages_mean * h2_vec
            return result + damping * v

        adv_mean = advantages.mean()
        delta = torch.zeros_like(grad_vec)
        r = grad_vec.clone()
        p = r.clone()
        for _ in range(cg_iters):
            Hp = Fvp(p, adv_mean)
            denom = torch.dot(p, Hp)
            if denom <= 1e-10:
                if _ == 0:
                    delta = grad_vec.clone()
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
    elif optimizer_type == "Vanilla GA":
        delta = grad_vec

    delta_norm = torch.norm(delta)
    if delta_norm > 1.0:
        delta = delta * (1.0 / delta_norm)

    idx = 0
    with torch.no_grad():
        for param in params:
            numel = param.numel()
            param.grad = -delta[idx:idx + numel].view_as(param)
            idx += numel
    sgd_optimizer.step()

'''