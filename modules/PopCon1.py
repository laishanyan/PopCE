import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MultiQueryTokenPool(nn.Module):
    """Multi-query pooling with optional coverage-aware competitive attention.

    coverage_lambda=0 recovers the original attention computation.
    Padding mask convention: True denotes a position to ignore.
    """

    def __init__(
        self,
        dim: int = 768,
        num_queries: int = 8,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        temperature: float = 1.0,
        coverage_lambda: float = 0.05,
    ):
        super().__init__()
        if num_queries < 1:
            raise ValueError("num_queries must be >= 1")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if coverage_lambda < 0:
            raise ValueError("coverage_lambda must be >= 0")
        self.dim = dim
        self.num_queries = num_queries
        self.temperature = temperature
        self.coverage_lambda = float(coverage_lambda)
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.ln_in = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ln_out = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

    def forward(
        self,
        X: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        if X.dim() != 3:
            raise ValueError("X must be (B,L,D)")
        B, L, D = X.shape
        if D != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {D}")
        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, L):
                raise ValueError("key_padding_mask must be (B,L)")
            key_padding_mask = key_padding_mask.bool()
            if key_padding_mask.all(dim=-1).any():
                raise ValueError("Every sample must contain at least one unmasked token")

        Xn = self.ln_in(X)
        K = self.k_proj(Xn)
        V = self.v_proj(Xn)
        Q = self.q_proj(self.queries).unsqueeze(0).expand(B, self.num_queries, D)
        scores = torch.matmul(Q, K.transpose(1, 2)) / ((D ** 0.5) * self.temperature)

        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1), float("-inf"))

        # Compute coverage from deterministic pre-dropout attention.
        initial_attn = F.softmax(scores, dim=-1)  # [B,P,L]
        if self.coverage_lambda > 0 and self.num_queries > 1:
            # Mean attention paid by all *other* queries at each position.
            other_coverage = (
                initial_attn.sum(dim=1, keepdim=True) - initial_attn
            ) / (self.num_queries - 1)  # [B,P,L]

            # L_eff rescales the normalized attention distribution. For
            # padded text, use the actual number of valid tokens per sample.
            if key_padding_mask is None:
                length_scale = float(L)
            else:
                length_scale = (~key_padding_mask).sum(dim=-1).to(scores.dtype).view(B, 1, 1)
            adjusted_scores = scores - self.coverage_lambda * length_scale * other_coverage
            # Preserve the original padding semantics explicitly.
            if key_padding_mask is not None:
                adjusted_scores = adjusted_scores.masked_fill(
                    key_padding_mask.unsqueeze(1), float("-inf")
                )
            attention = F.softmax(adjusted_scores, dim=-1)
        else:
            attention = initial_attn

        # Keep dropout behavior identical to the original implementation.
        attn = self.dropout(attention)
        Y = torch.matmul(attn, V)
        Y = self.out(Y)
        Y = self.ln_out(Y)

        if return_attn:
            return Y, attn
        return Y


class PopulationConstructor(nn.Module):
    def __init__(
        self,
        dim: int = 768,
        P_t: int = 8,
        P_v: int = 8,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        normalize_individuals: bool = True,
        temperature: float = 1.0,
        add_global_individual: bool = True,
        coverage_lambda: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.P_t = P_t
        self.P_v = P_v
        self.add_global = add_global_individual
        self.normalize_individuals = normalize_individuals

        self.pool_t = MultiQueryTokenPool(
            dim=dim, num_queries=P_t, dropout=dropout,
            use_layernorm=use_layernorm, temperature=temperature,
            coverage_lambda=coverage_lambda,
        )
        self.pool_v = MultiQueryTokenPool(
            dim=dim, num_queries=P_v, dropout=dropout,
            use_layernorm=use_layernorm, temperature=temperature,
            coverage_lambda=coverage_lambda,
        )

        self.ln_t = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.ln_v = nn.LayerNorm(dim) if use_layernorm else nn.Identity()
        self.proj_global = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(
        self,
        Z_t: torch.Tensor,
        Z_v: torch.Tensor,
        attn_mask_t: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> torch.Tensor:
        if Z_t.dim() != 3 or Z_v.dim() != 3:
            raise ValueError("Z_t and Z_v must be 3D tensors")
        B, Lt, D = Z_t.shape
        B2, Lv, D2 = Z_v.shape
        if B != B2 or D != D2 or D != self.dim:
            raise ValueError("Batch/dim mismatch")
        if Lt != 32:
            raise ValueError(f"Expected text length 32, got {Lt}")
        if Lv != 196:
            raise ValueError(f"Expected vision length 196, got {Lv}")

        key_padding_mask_t = None
        if attn_mask_t is not None:
            if attn_mask_t.shape != (B, Lt):
                raise ValueError("attn_mask_t must have shape (B,32)")
            key_padding_mask_t = attn_mask_t == 0

        pop_t, attn_t = self.pool_t(Z_t, key_padding_mask=key_padding_mask_t, return_attn=True)
        pop_v, attn_v = self.pool_v(Z_v, key_padding_mask=None, return_attn=True)

        if self.add_global:
            if attn_mask_t is None:
                h_t = Z_t[:, 0, :]
            else:
                w = attn_mask_t.float()
                h_t = (Z_t * w.unsqueeze(-1)).sum(dim=1) / (w.sum(dim=1, keepdim=True) + 1e-6)
            h_v = Z_v.mean(dim=1)
            h_t = self.proj_global(self.ln_t(h_t)).unsqueeze(1)
            h_v = self.proj_global(self.ln_v(h_v)).unsqueeze(1)
            pop_t = torch.cat([h_t, pop_t], dim=1)
            pop_v = torch.cat([h_v, pop_v], dim=1)

        if self.normalize_individuals:
            pop_t = F.normalize(pop_t, p=2, dim=-1)
            pop_v = F.normalize(pop_v, p=2, dim=-1)

        population = torch.cat([pop_t, pop_v], dim=1)
        # Preserve the original API: return population only, even when
        # return_aux=True. To inspect attention, use the pool modules directly.
        return population
