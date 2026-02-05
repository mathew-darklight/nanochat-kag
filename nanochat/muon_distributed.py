"""
Distributed Muon Optimizer - Ported from MoonshotAI/Moonlight

Muon - MomentUm Orthogonalized by Newton-Schulz

This optimizer runs standard SGD-momentum, then orthogonalizes each 2D parameter's
update using Newton-Schulz iteration. For FSDP compatibility, gradients are gathered
before orthogonalization (ZeRO-1 style).

Reference:
- https://github.com/MoonshotAI/Moonlight
- https://arxiv.org/abs/2502.16982 (Muon is Scalable for LLM Training)
"""

import math
import torch
import torch.distributed as dist


@torch.compile
def zeropower_via_newtonschulz5(G, steps=5):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.

    Uses quintic iteration with coefficients selected to maximize slope at zero.
    Produces something like US'V^T where S' ~ Uniform(0.5, 1.5), which works well
    in practice.

    Args:
        G: 2D gradient tensor
        steps: Number of Newton-Schulz iterations (5-6 is usually enough)

    Returns:
        Orthogonalized gradient tensor
    """
    if len(G.shape) != 2:
        # Handle non-2D tensors by reshaping
        orig_shape = G.shape
        G = G.view(G.shape[0], -1)
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    # Ensure spectral norm is at most 1
    X = X / (X.norm() + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """
    Muon optimizer with AdamW fallback for non-2D parameters.

    Compatible with FSDP via Accelerate (gradients are automatically gathered
    by FSDP before optimizer step).

    Args:
        muon_params: Parameters to optimize with Muon (must be 2D weight matrices)
        adamw_params: Parameters to optimize with AdamW (embeddings, norms, etc.)
        lr: Learning rate (0.02 is a good default for Muon)
        wd: Weight decay (0.1 is typical)
        momentum: SGD momentum for Muon (0.95 default)
        nesterov: Use Nesterov momentum (recommended)
        ns_steps: Newton-Schulz iterations (5-6 is enough)
        adamw_betas: Betas for AdamW fallback
        adamw_eps: Epsilon for AdamW fallback
    """

    def __init__(
        self,
        muon_params,
        adamw_params=None,
        lr=0.02,
        wd=0.1,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adamw_betas=(0.9, 0.95),
        adamw_eps=1e-8,
    ):
        defaults = dict(
            lr=lr,
            initial_lr=lr,  # For LR schedulers that expect this
            wd=wd,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            kind='muon',  # For nanochat's LR scheduler compatibility
        )

        params = list(muon_params)
        adamw_params = list(adamw_params) if adamw_params is not None else []
        params.extend(adamw_params)
        super().__init__(params, defaults)

        # Mark which parameters use Muon vs AdamW
        for p in muon_params:
            assert p.ndim == 2, f"Muon requires 2D params, got {p.ndim}D"
            self.state[p]["use_muon"] = True
        for p in adamw_params:
            self.state[p]["use_muon"] = False

    def adjust_lr_for_muon(self, lr, param_shape):
        """Adjust LR based on matrix size for consistent update RMS."""
        A, B = param_shape[:2]
        # Scale by sqrt(max(A,B)) as described in Moonlight paper
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
        return lr * adjusted_ratio

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["wd"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            # ================================
            # Muon update for 2D parameters
            # ================================
            for p in group["params"]:
                if not self.state[p].get("use_muon", False):
                    continue

                g = p.grad
                if g is None:
                    continue

                # Handle non-2D tensors: skip Muon, use AdamW instead
                if g.ndim != 2:
                    # Fall back to simple SGD for non-2D tensors
                    p.data.mul_(1 - lr * wd)
                    p.data.add_(g, alpha=-lr)
                    continue

                state = self.state[p]

                # Initialize momentum buffer
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]

                # Apply momentum
                buf.mul_(momentum).add_(g)
                if nesterov:
                    g = g.add(buf, alpha=momentum)
                else:
                    g = buf

                # Orthogonalize via Newton-Schulz
                u = zeropower_via_newtonschulz5(g, steps=ns_steps)

                # Scale LR by matrix size
                adjusted_lr = self.adjust_lr_for_muon(lr, p.shape)

                # Apply weight decay (decoupled)
                p.data.mul_(1 - lr * wd)

                # Apply orthogonalized update
                p.data.add_(u, alpha=-adjusted_lr)

            # ================================
            # AdamW update for other params
            # ================================
            beta1, beta2 = group["adamw_betas"]
            eps = group["adamw_eps"]

            for p in group["params"]:
                if self.state[p].get("use_muon", False):
                    continue

                g = p.grad
                if g is None:
                    continue

                state = self.state[p]

                # Initialize Adam state
                if "step" not in state:
                    state["step"] = 0
                    state["moment1"] = torch.zeros_like(g)
                    state["moment2"] = torch.zeros_like(g)

                state["step"] += 1
                step = state["step"]
                buf1 = state["moment1"]
                buf2 = state["moment2"]

                # Update moments
                buf1.lerp_(g, 1 - beta1)
                buf2.lerp_(g.square(), 1 - beta2)

                # Compute update with bias correction
                g = buf1 / (eps + buf2.sqrt())
                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                scale = bias_correction1 / bias_correction2**0.5

                # Apply weight decay and update
                p.data.mul_(1 - lr * wd)
                p.data.add_(g, alpha=-lr / scale)

        return loss


def create_muon_optimizer(model, lr=0.02, wd=0.1, momentum=0.95, ns_steps=5,
                          adamw_betas=(0.9, 0.95), embed_names=('embed', 'wte', 'lm_head')):
    """
    Create Muon optimizer with automatic parameter separation.

    Args:
        model: The model to optimize
        lr: Learning rate
        wd: Weight decay
        momentum: SGD momentum for Muon
        ns_steps: Newton-Schulz iterations
        adamw_betas: Betas for AdamW (used for embeddings/norms)
        embed_names: Substrings to identify embedding/head layers (use AdamW)

    Returns:
        Muon optimizer instance
    """
    muon_params = []
    adamw_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # Use AdamW for embeddings, heads, and non-2D params
        is_embed = any(emb in name.lower() for emb in embed_names)
        if p.ndim < 2 or is_embed:
            adamw_params.append(p)
        else:
            muon_params.append(p)

    print(f"Muon optimizer: {len(muon_params)} Muon params, {len(adamw_params)} AdamW params")

    return Muon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr=lr,
        wd=wd,
        momentum=momentum,
        ns_steps=ns_steps,
        adamw_betas=adamw_betas,
    )
