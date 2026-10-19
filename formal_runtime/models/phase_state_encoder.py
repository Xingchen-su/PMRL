from __future__ import annotations

import torch
from torch import nn


class PhaseStateRelationEncoder(nn.Module):
    """Encode typed candidate-to-movement phase roles to a fixed-width vector.

    The encoder consumes the relation IDs already produced by the semantic
    candidate builder.  It has no dependency on raw phase-state string length,
    TLS identity, or a scenario-specific movement count.  Dynamic movement
    positions are reduced with token/candidate masks, so the output is always
    ``[B, K, hidden_dim]``.
    """

    def __init__(self, *, hidden_dim: int, relation_count: int = 4) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.relation_count = int(relation_count)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.relation_count != 4:
            raise ValueError("phase-state relation schema must contain IDs 0..3")
        self.relation_embedding = nn.Embedding(self.relation_count, self.hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def forward(
        self,
        *,
        relation_ids: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        movement_token_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        relation_ids = torch.as_tensor(relation_ids, dtype=torch.long)
        service_mask = torch.as_tensor(candidate_movement_mask, dtype=torch.bool, device=relation_ids.device)
        token_mask = torch.as_tensor(movement_token_mask, dtype=torch.bool, device=relation_ids.device)
        valid_candidates = torch.as_tensor(candidate_mask, dtype=torch.bool, device=relation_ids.device)
        if relation_ids.ndim != 3 or service_mask.shape != relation_ids.shape:
            raise ValueError("relation_ids and candidate_movement_mask must have shape [B,K,T]")
        if token_mask.ndim != 2 or valid_candidates.ndim != 2:
            raise ValueError("movement_token_mask and candidate_mask must be rank-2")
        expected = (relation_ids.shape[0], relation_ids.shape[1], relation_ids.shape[2])
        if tuple(token_mask.shape) != (expected[0], expected[2]):
            raise ValueError("movement_token_mask must match relation_ids [B,T]")
        if tuple(valid_candidates.shape) != (expected[0], expected[1]):
            raise ValueError("candidate_mask must match relation_ids [B,K]")
        if bool(((relation_ids < 0) | (relation_ids >= self.relation_count)).any().detach().cpu().item()):
            raise ValueError("relation_ids values must be in [0, 3]")
        if not torch.equal(service_mask, relation_ids > 0):
            raise ValueError("candidate_movement_mask must equal relation_ids > 0")

        valid = token_mask[:, None, :] & valid_candidates[:, :, None]
        embedded = self.relation_embedding(relation_ids)
        valid_float = valid.to(dtype=embedded.dtype)[..., None]
        count = valid_float.sum(dim=2, keepdim=False).clamp_min(1.0)
        mean = (embedded * valid_float).sum(dim=2) / count
        masked = embedded.masked_fill(~valid[..., None], torch.finfo(embedded.dtype).min)
        maximum = masked.max(dim=2).values
        maximum = torch.where(valid.any(dim=2, keepdim=False)[..., None], maximum, torch.zeros_like(maximum))
        encoded = self.output(torch.cat((mean, maximum), dim=-1))
        return torch.where(valid_candidates[..., None], encoded, torch.zeros_like(encoded))


__all__ = ["PhaseStateRelationEncoder"]
