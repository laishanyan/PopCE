import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


class MultiQueryTokenPool(nn.Module):
    def __init__(
        self,
        dim: int = 768,
        num_queries: int = 8,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_queries = num_queries
        self.temperature = temperature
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
        return_attn: bool = False
    ):
        assert X.dim() == 3, "X must be (B,L,D)"
        B, L, D = X.shape
        assert D == self.dim, f"Expected dim={self.dim}, got {D}"

        Xn = self.ln_in(X)
        K = self.k_proj(Xn)  # (B,L,D)
        V = self.v_proj(Xn)  # (B,L,D)

        Q = self.q_proj(self.queries).unsqueeze(0).expand(B, self.num_queries, D)
        scores = torch.matmul(Q, K.transpose(1, 2)) / ((D ** 0.5) * self.temperature)

        if key_padding_mask is not None:
            assert key_padding_mask.shape == (B, L)
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1), float("-inf"))

        attn = F.softmax(scores, dim=-1)           # (B,P,L)
        attn = self.dropout(attn)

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
        add_global_individual: bool = True,  # add one "global" individual per modality
    ):
        super().__init__()
        self.dim = dim
        self.P_t = P_t
        self.P_v = P_v
        self.add_global = add_global_individual
        self.normalize_individuals = normalize_individuals

        self.pool_t = MultiQueryTokenPool(
            dim=dim, num_queries=P_t, dropout=dropout, use_layernorm=use_layernorm, temperature=temperature
        )
        self.pool_v = MultiQueryTokenPool(
            dim=dim, num_queries=P_v, dropout=dropout, use_layernorm=use_layernorm, temperature=temperature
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
    ) -> Dict[str, torch.Tensor]:
        assert Z_t.dim() == 3 and Z_v.dim() == 3
        B, Lt, D = Z_t.shape
        B2, Lv, D2 = Z_v.shape
        assert B == B2 and D == D2 == self.dim, "Batch/dim mismatch"
        assert Lt == 32, f"Expected text length 32, got {Lt}"
        assert Lv == 196, f"Expected vision length 196, got {Lv}"

        key_padding_mask_t = None
        if attn_mask_t is not None:
            assert attn_mask_t.shape == (B, Lt)
            key_padding_mask_t = (attn_mask_t == 0)

        pop_t, attn_t = self.pool_t(Z_t, key_padding_mask=key_padding_mask_t, return_attn=True)  # (B,P_t,D)
        pop_v, attn_v = self.pool_v(Z_v, key_padding_mask=None, return_attn=True)                # (B,P_v,D)

        if self.add_global:
            if attn_mask_t is None:
                h_t = Z_t[:, 0, :]  # assume CLS at position 0
            else:
                w = attn_mask_t.float()
                h_t = (Z_t * w.unsqueeze(-1)).sum(dim=1) / (w.sum(dim=1, keepdim=True) + 1e-6)

            h_v = Z_v.mean(dim=1)

            h_t = self.proj_global(self.ln_t(h_t)).unsqueeze(1)  # (B,1,D)
            h_v = self.proj_global(self.ln_v(h_v)).unsqueeze(1)  # (B,1,D)

            pop_t = torch.cat([h_t, pop_t], dim=1)  # (B,1+P_t,D)
            pop_v = torch.cat([h_v, pop_v], dim=1)  # (B,1+P_v,D)

        if self.normalize_individuals:
            pop_t = F.normalize(pop_t, p=2, dim=-1)
            pop_v = F.normalize(pop_v, p=2, dim=-1)

        population = torch.cat([pop_t, pop_v], dim=1)  # (B,P_total,D)

        out = {
            "pop_t": pop_t,
            "pop_v": pop_v,
            "population": population,
        }

        if return_aux:
            out.update({
                "attn_t": attn_t,  # (B,P_t,Lt) (note: if add_global, attention for pooled queries only)
                "attn_v": attn_v,  # (B,P_v,Lv)
                "P_total": torch.tensor(population.shape[1], device=population.device),
            })

        return population
