import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


class PopulationSelectionAggregation(nn.Module):

    def __init__(
        self,
        dim: int = 768,
        hidden: int = 256,
        topk: int = 8,
        use_hard_topk: bool = False,   # True: hard select topk; False: soft weighting over all
        temperature: float = 1.1,      # softmax temperature for weights
        dropout: float = 0.1,
        use_layernorm: bool = True,
        learn_fitness_if_missing: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.topk = topk
        self.use_hard_topk = use_hard_topk
        self.temperature = temperature
        self.learn_fitness_if_missing = learn_fitness_if_missing

        self.ln_pop = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

        if learn_fitness_if_missing:
            self.fitness_net = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1)   # per individual score
            )
        else:
            self.fitness_net = None

        self.post = nn.Sequential(
            nn.LayerNorm(dim) if use_layernorm else nn.Identity(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(
        self,
        pop: torch.Tensor,
        fitness: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        pop: (B,P,D)
        fitness: (B,P) optional
        """
        assert pop.dim() == 3, "pop must be (B,P,D)"
        B, P, D = pop.shape
        assert D == self.dim, f"Expected dim={self.dim}, got {D}"

        pop_n = self.ln_pop(pop)

        if fitness is None:
            if self.fitness_net is None:
                raise ValueError("fitness is None and learn_fitness_if_missing=False")
            fitness = self.fitness_net(pop_n).squeeze(-1)  # (B,P)
        else:
            assert fitness.shape == (B, P), "fitness must be (B,P)"

        if self.use_hard_topk:
            k = min(self.topk, P)
            topv, topi = torch.topk(fitness, k=k, dim=1, largest=True, sorted=True)  # (B,k)
            elites = pop_n.gather(1, topi.unsqueeze(-1).expand(B, k, D))              # (B,k,D)

            w = F.softmax(topv / max(self.temperature, 1e-6), dim=1)                 # (B,k)
            h = (elites * w.unsqueeze(-1)).sum(dim=1)                                # (B,D)
            weights_full = None  # not defined in hard mode
        else:
            weights_full = F.softmax(fitness / max(self.temperature, 1e-6), dim=1)   # (B,P)
            h = (pop_n * weights_full.unsqueeze(-1)).sum(dim=1)                      # (B,D)

            k = min(self.topk, P)
            _, topi = torch.topk(fitness, k=k, dim=1, largest=True, sorted=True)
            elites = pop_n.gather(1, topi.unsqueeze(-1).expand(B, k, D))

        h = h + self.post(h)  # residual refinement

        if not return_aux:
            return h

        aux: Dict[str, torch.Tensor] = {
            "fitness": fitness,
            "elites": elites,  # (B,k,D)
        }
        if weights_full is not None:
            aux["weights"] = weights_full  # (B,P)
        return h, aux


