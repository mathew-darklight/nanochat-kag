"""
KAN (Kolmogorov-Arnold Network) MLP layers for nanochat.

Ported from KANGPT with adaptations for nanochat conventions:
- No internal LayerNorm (nanochat uses pre-norm at block level)
- No internal residual (handled at block level)
- No dropout (handled at block level)
- bf16 compatible

Key classes:
- KANLayer: Polynomial basis layer using Hermite or Chebyshev polynomials
- KANMLP: Same-dimension KAN MLP replacement for standard MLP
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLayer(nn.Module):
    """Polynomial basis layer using Hermite or Chebyshev polynomials.

    Maps in_dim -> out_dim using learnable polynomial coefficients:
        output_j = sum_i sum_k C[j,i,k] * basis_k(x_i)

    Args:
        in_dim: Input dimension
        out_dim: Output dimension
        degrees: List of polynomial degrees to use, e.g., [3, 5]
        basis_type: 'hermite' or 'chebyshev'
        envelope_sigma: sigma^2 for Hermite Gaussian envelope exp(-x^2/sigma^2)
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        degrees: list[int] = [3, 5],
        basis_type: str = 'hermite',
        envelope_sigma: float = 16.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.degrees_list = sorted(degrees)
        self.num_degrees = len(self.degrees_list)
        self.basis_type = basis_type

        # Coefficient tensor: (out_dim, in_dim, num_degrees)
        self.C = nn.Parameter(torch.empty(out_dim, in_dim, self.num_degrees))

        # Hermite envelope: exp(-x^2 / sigma^2), stored as log for numerical stability
        self.register_buffer('log_envelope_sigma_sq', torch.tensor(float(envelope_sigma)).log())

        # Register degrees as buffer for use in forward pass
        self.register_buffer('_degrees_tensor', torch.tensor(self.degrees_list, dtype=torch.long))

    def hermite(self, x: torch.Tensor) -> torch.Tensor:
        """Gaussian-weighted probabilist's Hermite: He_n(x) * exp(-x^2/sigma^2) / sqrt(n!)

        This is the proper orthonormal basis on (-inf, inf). Raw Hermite explodes for |x| > 2.

        Recurrence: He_0(x) = 1, He_1(x) = x, He_n(x) = x * He_{n-1}(x) - (n-1) * He_{n-2}(x)
        """
        max_degree = max(self.degrees_list)

        # Precompute normalization factors: 1/sqrt(n!)
        factorials = [1.0]
        for n in range(1, max_degree + 1):
            factorials.append(factorials[-1] * n)
        norm_factors = [1.0 / math.sqrt(f) for f in factorials]

        # Gaussian envelope for stability
        sigma_sq = self.log_envelope_sigma_sq.exp()
        gauss_weight = torch.exp(-x**2 / sigma_sq)

        H_all = []
        H_prev2 = torch.ones_like(x)  # He_0 = 1
        H_prev1 = x                    # He_1 = x

        if max_degree >= 0:
            H_all.append(H_prev2 * gauss_weight * norm_factors[0])

        if max_degree >= 1:
            H_all.append(H_prev1 * gauss_weight * norm_factors[1])

        # Recurrence: He_n = x * He_{n-1} - (n-1) * He_{n-2}
        for n in range(2, max_degree + 1):
            H_n = x * H_prev1 - (n - 1) * H_prev2
            H_all.append(H_n * gauss_weight * norm_factors[n])
            H_prev2, H_prev1 = H_prev1, H_n

        # Stack all polynomials: shape (..., in_dim, max_degree+1)
        H_stacked = torch.stack(H_all, dim=-1)

        # Select only the degrees we want
        result = H_stacked[..., self.degrees_list]

        return result  # shape: (..., in_dim, num_degrees)

    def chebyshev(self, x: torch.Tensor) -> torch.Tensor:
        """Chebyshev polynomials T_n(x) using recurrence relation.

        T_0(x) = 1, T_1(x) = x, T_n(x) = 2x * T_{n-1}(x) - T_{n-2}(x)

        Note: Input should be in [-1, 1] for proper Chebyshev behavior.
        """
        max_degree = max(self.degrees_list)

        T_all = []

        if max_degree >= 0:
            T0 = torch.ones_like(x)
            T_all.append(T0)

        if max_degree >= 1:
            T1 = x
            T_all.append(T1)

        T_prev2, T_prev1 = T0 if max_degree >= 0 else None, T1 if max_degree >= 1 else None
        for n in range(2, max_degree + 1):
            T_n = 2 * x * T_prev1 - T_prev2
            T_all.append(T_n)
            T_prev2, T_prev1 = T_prev1, T_n

        T_stacked = torch.stack(T_all, dim=-1)
        result = T_stacked[..., self.degrees_list]

        return result

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        """Compute polynomial basis based on configured basis_type."""
        if self.basis_type == 'hermite':
            return self.hermite(x)
        else:  # chebyshev
            # Chebyshev requires input in [-1, 1]
            x = torch.tanh(x)
            return self.chebyshev(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x (..., in_dim) -> output (..., out_dim)"""
        # Compute basis: (..., in_dim) -> (..., in_dim, num_degrees)
        basis_vals = self.basis(x)

        # Contract with coefficients: einsum handles arbitrary batch dims
        # basis_vals: (..., in_dim, num_degrees)
        # C: (out_dim, in_dim, num_degrees)
        # output: (..., out_dim)
        output = torch.einsum('...id,oid->...o', basis_vals, self.C)

        return output


class KANMLP(nn.Module):
    """KAN-based MLP for nanochat, replaces standard MLP.

    Same-dimension transform: n_embd -> n_embd using polynomial basis.
    Optionally supports multiplicative branches (A*B) and Pade denominator (1+C^2).

    Args:
        config: GPTConfig with KAN settings (kan_degrees, kan_basis_type, etc.)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        n_embd = config.n_embd
        degrees = list(config.kan_degrees) if hasattr(config, 'kan_degrees') else [3, 5]
        basis_type = getattr(config, 'kan_basis_type', 'hermite')
        envelope_sigma = getattr(config, 'kan_envelope_sigma', 16.0)

        # Primary KAN transform (strand A)
        self.kan_transform = KANLayer(
            in_dim=n_embd,
            out_dim=n_embd,
            degrees=degrees,
            basis_type=basis_type,
            envelope_sigma=envelope_sigma,
        )

        # Multiplicative branch (strand B) - creates cross-feature products
        self.use_multiplicative = getattr(config, 'kan_use_multiplicative', False)
        if self.use_multiplicative:
            self.kan_transform_B = KANLayer(
                in_dim=n_embd,
                out_dim=n_embd,
                degrees=degrees,
                basis_type=basis_type,
                envelope_sigma=envelope_sigma,
            )

        # Pade denominator branch (strand C) - provides learnable gradient sparsity
        self.use_pade = getattr(config, 'kan_use_pade', False)
        if self.use_pade:
            self.kan_transform_C = KANLayer(
                in_dim=n_embd,
                out_dim=n_embd,
                degrees=degrees,
                basis_type=basis_type,
                envelope_sigma=envelope_sigma,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x (B, T, n_embd) -> output (B, T, n_embd)

        Note: x should already be pre-normed by Block.
        """
        # Strand A
        strand_A = self.kan_transform(x)

        # Multiplicative: A * B creates cross-feature products
        if self.use_multiplicative:
            strand_B = self.kan_transform_B(x)
            numerator = strand_A * strand_B
        else:
            numerator = strand_A

        # Pade denominator: output / (1 + C^2) provides learnable suppression
        if self.use_pade:
            strand_C = self.kan_transform_C(x)
            output = numerator / (1.0 + strand_C ** 2)
        else:
            output = numerator

        return output
