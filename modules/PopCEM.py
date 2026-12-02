import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class PopulationComplementaryEvolution(nn.Module):
    """Original PopCEM with quality-aware complementary pairing (QCP).

    Only partner selection is changed. The public forward signature and output
    structure are compatible with the original implementation.

    pairing_alpha=0.0: original minimum-cosine-similarity pairing.
    pairing_alpha=1.0: highest-fitness (non-self) partner pairing.
    """

    def __init__(
        self,
        dim: int = 768,
        pop_size: int = 18,
        elite_k: int = 4,
        num_offspring: int = 8,
        hidden: int = 256,
        dropout: float = 0.1,
        mutation_std: float = 0.05,
        learnable_mutation: bool = True,
        temperature: float = 1.0,
        use_layernorm: bool = True,
        eps: float = 1e-6,
        pairing_alpha: float = 0.5,
    ):
        super().__init__()
        if not (0 <= elite_k <= pop_size):
            raise ValueError("elite_k must be between 0 and pop_size")
        if pop_size < 2:
            raise ValueError("pop_size must be at least 2 for non-self pairing")
        if not (0.0 <= pairing_alpha <= 1.0):
            raise ValueError("pairing_alpha must be in [0, 1]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.dim = dim
        self.pop_size = pop_size
        self.elite_k = elite_k
        self.num_offspring = num_offspring
        self.temperature = temperature
        self.eps = eps
        self.pairing_alpha = pairing_alpha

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

        if learnable_mutation:
            self.mut_raw = nn.Parameter(torch.tensor(float(mutation_std)))
        else:
            self.register_buffer(
                "mut_raw", torch.tensor(float(mutation_std)), persistent=False
            )
        self.learnable_mutation = learnable_mutation
        self.out_ln = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

    def _mutation_sigma(self) -> torch.Tensor:
        return F.softplus(self.mut_raw)

    def _cosine_sim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_n = x / (x.norm(dim=-1, keepdim=True) + self.eps)
        y_n = y / (y.norm(dim=-1, keepdim=True) + self.eps)
        return torch.matmul(x_n, y_n.transpose(1, 2))

    def _quality_aware_pairing(self, pop: torch.Tensor, fitness: torch.Tensor):
        """Score source i -> candidate j, return pairing indices and diagnostics.

        Similarity is in [-1, 1]. Relative fitness is z-scored per sample and
        bounded with tanh, preventing its arbitrary logit scale from dominating
        the cosine term. In particular, a constant fitness gives quality=0.
        """
        B, P, _ = pop.shape
        sim = self._cosine_sim(pop, pop)  # [B,P,P]
        centered = fitness - fitness.mean(dim=1, keepdim=True)
        scale = torch.sqrt(centered.square().mean(dim=1, keepdim=True) + self.eps)
        quality = torch.tanh(centered / scale)  # [B,P], bounded [-1,1]

        score = (
            self.pairing_alpha * quality.unsqueeze(1)
            - (1.0 - self.pairing_alpha) * sim
        )  # [B,P,P]; quality applies to candidate j
        diagonal = torch.eye(P, device=pop.device, dtype=torch.bool).unsqueeze(0)
        score = score.masked_fill(diagonal, float("-inf"))
        partner_idx = score.argmax(dim=-1)
        return partner_idx, score, sim, quality

    def forward(
        self,
        pop: torch.Tensor,
        pop_t: Optional[torch.Tensor] = None,
        pop_v: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """Args:
            pop: [B,P,D]
            pop_t, pop_v: retained for backward signature compatibility (unused).
            return_aux: if True return diagnostics as third output.
        """
        if pop.dim() != 3:
            raise ValueError("pop must be (B,P,D)")
        B, P, D = pop.shape
        if D != self.dim or P != self.pop_size:
            raise ValueError(
                f"Expected pop shape [B,{self.pop_size},{self.dim}], got {tuple(pop.shape)}"
            )

        fitness = self.fitness_net(pop).squeeze(-1)
        sel_w = F.softmax(fitness / self.temperature, dim=1)

        # QCP: the ONLY change to the original PopCEM algorithm.
        partner_idx, pairing_score, similarity, pairing_quality = (
            self._quality_aware_pairing(pop, fitness)
        )
        idx = partner_idx.unsqueeze(-1).expand(B, P, D)
        partner = torch.gather(pop, dim=1, index=idx)

        u = torch.cat([pop, partner, pop - partner], dim=-1)
        gate = self.crossover_gate(u)
        offspring_all = gate * pop + (1.0 - gate) * partner

        topk = torch.topk(sel_w, k=min(self.num_offspring, P), dim=1).indices
        topk_exp = topk.unsqueeze(-1).expand(B, topk.size(1), D)
        offspring = torch.gather(offspring_all, dim=1, index=topk_exp)

        sigma = self._mutation_sigma()
        noise = torch.randn_like(offspring) * sigma
        offspring = self.out_ln(offspring + noise)

        elite_idx = torch.topk(fitness, k=self.elite_k, dim=1).indices
        elite_exp = elite_idx.unsqueeze(-1).expand(B, self.elite_k, D)
        elite = torch.gather(pop, dim=1, index=elite_exp)

        soft_pool = torch.sum(pop * sel_w.unsqueeze(-1), dim=1, keepdim=True)
        remaining = P - self.elite_k
        if offspring.size(1) < remaining:
            rep = remaining - offspring.size(1)
            filler = soft_pool.repeat(1, rep, 1)
            evolved_rest = torch.cat([offspring, filler], dim=1)
        else:
            evolved_rest = offspring[:, :remaining, :]
        evolved_pop = torch.cat([elite, evolved_rest], dim=1)
        evolved_pop = self.out_ln(evolved_pop)

        fitness_evo = self.fitness_net(evolved_pop).squeeze(-1)
        w_evo = F.softmax(fitness_evo / self.temperature, dim=1)
        h_evo = torch.sum(evolved_pop * w_evo.unsqueeze(-1), dim=1)

        if not return_aux:
            return evolved_pop, h_evo

        aux: Dict[str, torch.Tensor] = {
            "fitness": fitness,
            "sel_w": sel_w,
            "partner_idx": partner_idx,
            "gate": gate,
            "sigma": sigma.detach(),
            "fitness_evo": fitness_evo,
            "w_evo": w_evo,
            # New diagnostic outputs for controlled pairing experiments:
            "pairing_score": pairing_score,
            "pairing_quality": pairing_quality,
            "pairing_similarity": similarity,
        }
        return evolved_pop, h_evo, aux
