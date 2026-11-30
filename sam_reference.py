"""
PyTorch Reference Implementation of Sharpness-Aware Minimization (SAM)
Paper: "Sharpness-Aware Minimization for Efficiently Improving Generalization"
       (Foret et al., ICLR 2021) | Official JAX repo: google-research/sam

Maps Algorithm 1 & Eq. (2)-(3) to PyTorch and mirrors dual_vector / tree_map in JAX.
Run: python sam_reference.py
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SAM(torch.optim.Optimizer):
    """SAM optimizer (Algorithm 1): 2-step ascent-descent wrapper around any base optimizer."""

    def __init__(self, params, base_optimizer, rho=0.05, p=2, **kwargs):
        assert rho >= 0.0 and p in (2, float("inf")), "Supports L2 (p=2) and Linf (p=inf)"
        super().__init__(params, dict(rho=rho, p=p, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """Eq. (2): w_adv = w + eps_hat(w). Mirrors google-research/sam `dual_vector` + `tree_map`."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            rho, p_norm = group["rho"], group["p"]
            scale = rho / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = p.grad * scale.to(p) if p_norm == 2 else rho * p.grad.sign()
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """Eq. (3): restore w and apply base optimizer using gradient evaluated at w_adv."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        dev = self.param_groups[0]["params"][0].device
        norms = [p.grad.norm(p=2).to(dev) for g in self.param_groups for p in g["params"] if p.grad is not None]
        return torch.norm(torch.stack(norms), p=2) if norms else torch.tensor(0.0, device=dev)


def dual_perturbation(g: np.ndarray, rho: float, p=2) -> np.ndarray:
    """Closed-form Eq. (2) via Holder's inequality (1/p + 1/q = 1)."""
    if p == 2:
        return rho * g / (np.linalg.norm(g, ord=2) + 1e-12)
    if math.isinf(p):
        return rho * np.sign(g)
    if p == 1:
        eps = np.zeros_like(g)
        idx = int(np.argmax(np.abs(g)))
        eps[idx] = rho * np.sign(g[idx])
        return eps
    q = p / (p - 1.0)
    num = np.sign(g) * (np.abs(g) ** (q - 1.0))
    return rho * num / ((np.sum(np.abs(g) ** q) ** (1.0 / p)) + 1e-12)


def make_two_moons(n=300, noise=0.14, label_noise=0.35, seed=42):
    rng = np.random.default_rng(seed)
    n0 = n // 2
    t0 = rng.uniform(0, math.pi, n0)
    t1 = rng.uniform(0, math.pi, n - n0)
    x0 = np.stack([np.cos(t0), np.sin(t0)], axis=1)
    x1 = np.stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)], axis=1)
    X = np.vstack([x0, x1]) + rng.normal(0, noise, (n, 2))
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    y_clean = np.concatenate([np.zeros(n0), np.ones(n - n0)]).astype(np.float32)
    y_obs = y_clean.copy()
    if label_noise > 0:
        flip = rng.choice(n, size=int(n * label_noise), replace=False)
        y_obs[flip] = 1.0 - y_obs[flip]
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y_obs), torch.tensor(y_clean)


def top_hessian_eigenvalue(model, x, y, n_iter=20):
    """Power iteration with autograd Hessian-Vector Product (HVP)."""
    params = [p for p in model.parameters() if p.requires_grad]
    v = [torch.randn_like(p) for p in params]
    v_norm = torch.sqrt(sum((vi * vi).sum() for vi in v) + 1e-12)
    v = [vi / v_norm for vi in v]
    lam = 0.0
    for _ in range(n_iter):
        logits = model(x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        hv = torch.autograd.grad(sum((g * vi).sum() for g, vi in zip(grads, v)), params)
        lam = float(sum((vi * hvi).sum() for vi, hvi in zip(v, hv)).item())
        hn = torch.sqrt(sum((hvi * hvi).sum() for hvi in hv) + 1e-12)
        v = [hvi.detach() / hn for hvi in hv]
    return lam


def main():
    torch.manual_seed(42)
    # 1. Dual Norm verification
    g = np.array([1.8, -0.7, 0.4, -2.5])
    for p, q in [(1, math.inf), (2, 2), (math.inf, 1)]:
        eps = dual_perturbation(g, rho=0.4, p=p)
        err = abs(float(np.dot(eps, g)) - 0.4 * float(np.linalg.norm(g, ord=q)))
        assert err < 1e-6
    print("[1/3] Dual Norm Holder equality verified (max error < 1e-6).")

    # 2. Pure Algorithm 1 (no momentum) on Zero-Loss Sharp-to-Flat Manifold
    def manifold_loss(w):
        c = 0.15 + 3.6 / (1.0 + torch.exp(2.2 * w[0]))
        return c * (w[1] ** 2) + 0.002 * torch.relu(w[0] - 1.8) ** 2

    results_2d = {}
    for name, use_sam in [("SGD", False), ("SAM", True)]:
        w = torch.tensor([-1.2, 0.55], dtype=torch.float64, requires_grad=True)
        opt = SAM([w], torch.optim.SGD, rho=0.45, lr=0.10) if use_sam else torch.optim.SGD([w], lr=0.10)
        for _ in range(140):
            if use_sam:
                manifold_loss(w).backward(); opt.first_step(zero_grad=True)
                manifold_loss(w).backward(); opt.second_step(zero_grad=True)
            else:
                opt.zero_grad(); manifold_loss(w).backward(); opt.step()
        lam = float(2.0 * (0.15 + 3.6 / (1.0 + math.exp(2.2 * w[0].item()))))
        results_2d[name] = (w.detach().numpy(), float(manifold_loss(w).item()), lam)
        print(f"[2/3] Manifold {name}: w={w.detach().numpy().round(3)}, L={results_2d[name][1]:.5f}, lambda_max={lam:.3f}")
    assert results_2d["SGD"][2] > 10.0 * results_2d["SAM"][2]

    # 3. 35% Label Noise Two Moons: SGD vs SAM (clean test accuracy & lambda_max)
    X_tr, y_tr_noisy, _ = make_two_moons(n=180, noise=0.14, label_noise=0.35, seed=42)
    X_te, _, y_te_clean = make_two_moons(n=400, noise=0.14, label_noise=0.0, seed=99)

    def make_mlp():
        return nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))

    torch.manual_seed(7)
    base_state = make_mlp().state_dict()
    stats = {}
    for name, use_sam in [("SGD", False), ("SAM", True)]:
        torch.manual_seed(7)
        model = make_mlp()
        model.load_state_dict(base_state)
        opt = SAM(model.parameters(), torch.optim.SGD, rho=0.25, lr=0.6) if use_sam else torch.optim.SGD(model.parameters(), lr=0.6)
        for _ in range(800):
            if use_sam:
                F.binary_cross_entropy_with_logits(model(X_tr).squeeze(-1), y_tr_noisy).backward()
                opt.first_step(zero_grad=True)
                F.binary_cross_entropy_with_logits(model(X_tr).squeeze(-1), y_tr_noisy).backward()
                opt.second_step(zero_grad=True)
            else:
                opt.zero_grad()
                F.binary_cross_entropy_with_logits(model(X_tr).squeeze(-1), y_tr_noisy).backward()
                opt.step()
        with torch.no_grad():
            test_acc = ((model(X_te).squeeze(-1) > 0).float() == y_te_clean).float().mean().item()
        lam_max = top_hessian_eigenvalue(model, X_tr, y_tr_noisy)
        stats[name] = (test_acc, lam_max)
        print(f"[3/3] Noisy Two Moons (35%) {name}: Clean Test Acc={test_acc*100:.1f}%, lambda_max={lam_max:.2f}")
    assert stats["SAM"][0] > stats["SGD"][0] + 0.08 and stats["SAM"][1] < stats["SGD"][1]


if __name__ == "__main__":
    main()
