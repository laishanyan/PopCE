import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class PopulationComplementaryEvolution(nn.Module):

    def __init__(
        self,
        dim: int = 768,
        pop_size: int = 12,
        elite_k: int = 4,
        num_offspring: int = 8,
        hidden: int = 256,
        dropout: float = 0.1,
        mutation_std: float = 0.05,
        learnable_mutation: bool = True,
        temperature: float = 1.0,   # soft selection temperature
        use_layernorm: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert elite_k <= pop_size
        self.dim = dim
        self.pop_size = pop_size
        self.elite_k = elite_k
        self.num_offspring = num_offspring
        self.temperature = temperature
        self.eps = eps

        self.fitness_net = nn.Sequential(
            nn.LayerNorm(dim) if use_layernorm else nn.Identity(),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

        self.crossover_gate = nn.Sequential(
            nn.LayerNorm(3 * dim) if use_layernorm else nn.Identity(),
            nn.Linear(3 * dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Sigmoid(),
        )

        # Mutation scale
        if learnable_mutation:
            self.mut_raw = nn.Parameter(torch.tensor(float(mutation_std)))
        else:
            self.register_buffer("mut_raw", torch.tensor(float(mutation_std)), persistent=False)
        self.learnable_mutation = learnable_mutation

        # Output normalization
        self.out_ln = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

    def _mutation_sigma(self) -> torch.Tensor:
        # keep it non-negative and stable
        return F.softplus(self.mut_raw)

    def _cosine_sim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x: (B,P,D), y: (B,P,D) -> sim: (B,P,P)
        x_n = x / (x.norm(dim=-1, keepdim=True) + self.eps)
        y_n = y / (y.norm(dim=-1, keepdim=True) + self.eps)
        return torch.matmul(x_n, y_n.transpose(1, 2))

    def forward(
        self,
        pop: torch.Tensor,
        pop_t: Optional[torch.Tensor] = None,
        pop_v: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        pop: (B,P,D)
        """
        assert pop.dim() == 3, "pop must be (B,P,D)"
        B, P, D = pop.shape
        assert D == self.dim, f"Expected D={self.dim}, got {D}"
        assert P == self.pop_size, f"Expected pop_size={self.pop_size}, got {P}"

        fitness = self.fitness_net(pop).squeeze(-1)  # (B,P)

        sel_w = F.softmax(fitness / max(self.temperature, 1e-6), dim=1)  # (B,P)

        sim = self._cosine_sim(pop, pop)  # (B,P,P)

        eye = torch.eye(P, device=pop.device).unsqueeze(0)  # (1,P,P)
        sim = sim + eye * 1e9
        partner_idx = sim.argmin(dim=-1)  # (B,P)

        idx = partner_idx.unsqueeze(-1).expand(B, P, D)     # (B,P,D)
        partner = torch.gather(pop, dim=1, index=idx)       # (B,P,D)

        u = torch.cat([pop, partner, pop - partner], dim=-1)   # (B,P,3D)
        gate = self.crossover_gate(u)                          # (B,P,D)
        offspring_all = gate * pop + (1.0 - gate) * partner    # (B,P,D)

        topk = torch.topk(sel_w, k=min(self.num_offspring, P), dim=1).indices  # (B,K)
        topk_exp = topk.unsqueeze(-1).expand(B, topk.size(1), D)               # (B,K,D)
        offspring = torch.gather(offspring_all, dim=1, index=topk_exp)         # (B,K,D)

        sigma = self._mutation_sigma()
        noise = torch.randn_like(offspring) * sigma
        offspring = offspring + noise
        offspring = self.out_ln(offspring)

        elite_idx = torch.topk(fitness, k=self.elite_k, dim=1).indices         # (B,E)
        elite_exp = elite_idx.unsqueeze(-1).expand(B, self.elite_k, D)
        elite = torch.gather(pop, dim=1, index=elite_exp)                      # (B,E,D)

        soft_pool = torch.sum(pop * sel_w.unsqueeze(-1), dim=1, keepdim=True)  # (B,1,D)

        remaining = P - self.elite_k
        if offspring.size(1) < remaining:
            rep = remaining - offspring.size(1)
            filler = soft_pool.repeat(1, rep, 1)  # (B,rep,D)
            evolved_rest = torch.cat([offspring, filler], dim=1)  # (B,remaining,D)
        else:
            evolved_rest = offspring[:, :remaining, :]

        evolved_pop = torch.cat([elite, evolved_rest], dim=1)  # (B,P,D)
        evolved_pop = self.out_ln(evolved_pop)

        fitness_evo = self.fitness_net(evolved_pop).squeeze(-1)        # (B,P)
        w_evo = F.softmax(fitness_evo / max(self.temperature, 1e-6), dim=1)  # (B,P)
        h_evo = torch.sum(evolved_pop * w_evo.unsqueeze(-1), dim=1)    # (B,D)

        if not return_aux:
            return evolved_pop, h_evo

        aux: Dict[str, torch.Tensor] = {
            "fitness": fitness,            # (B,P) before evolution
            "sel_w": sel_w,                # (B,P)
            "partner_idx": partner_idx,    # (B,P)
            "gate": gate,                  # (B,P,D)
            "sigma": sigma.detach(),       # scalar
            "fitness_evo": fitness_evo,    # (B,P) after evolution
            "w_evo": w_evo,                # (B,P)
        }
        return evolved_pop, h_evo, aux
