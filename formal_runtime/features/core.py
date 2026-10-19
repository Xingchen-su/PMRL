from __future__ import annotations
"""Merged features implementation: readable source sections."""

# ===== original module: attention_ready_tokens.py =====
import math
from typing import Any

import torch
from torch import nn


class MovementTokenEncoder(nn.Module):
    def __init__(self, movement_token_dim: int, hidden_dim: int = 64, output_dim: int | None = None) -> None:
        super().__init__()
        output = int(hidden_dim if output_dim is None else output_dim)
        self.encoder = nn.Sequential(
            nn.Linear(int(movement_token_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), output),
        )

    def forward(self, movement_tokens: torch.Tensor) -> torch.Tensor:
        if movement_tokens.dim() != 3:
            raise ValueError(
                f"movement_tokens must have shape [N, T, Fm], got {tuple(movement_tokens.shape)}."
            )
        return self.encoder(movement_tokens)


class PhaseTokenEncoder(nn.Module):
    def __init__(self, phase_feature_dim: int, hidden_dim: int = 64, output_dim: int | None = None) -> None:
        super().__init__()
        output = int(hidden_dim if output_dim is None else output_dim)
        self.encoder = nn.Sequential(
            nn.Linear(int(phase_feature_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), output),
        )

    def forward(self, phase_features: torch.Tensor) -> torch.Tensor:
        if phase_features.dim() != 3:
            raise ValueError(
                f"phase_features must have shape [N, K, Fp], got {tuple(phase_features.shape)}."
            )
        return self.encoder(phase_features)


class PhaseConditionedAttentionScorer(nn.Module):
    """Prototype phase-conditioned single-head attention scorer.

    This branch is explicitly opt-in. It does not replace the default
    CandidateScoringActor path.
    """

    def __init__(
        self,
        *,
        movement_token_dim: int,
        phase_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
        use_candidate_movement_context: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_candidate_movement_context = bool(use_candidate_movement_context)
        self.candidate_movement_context_dim = int(candidate_movement_context_dim)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if self.use_candidate_movement_context and self.candidate_movement_context_dim <= 0:
            raise ValueError(
                "candidate_movement_context_dim must be positive when "
                "use_candidate_movement_context=True."
            )

        phase_input_dim = int(phase_feature_dim) + (
            self.candidate_movement_context_dim if self.use_candidate_movement_context else 0
        )
        self.movement_encoder = MovementTokenEncoder(
            movement_token_dim=int(movement_token_dim),
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
        )
        self.phase_encoder = PhaseTokenEncoder(
            phase_feature_dim=phase_input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
        )
        self.score_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(
        self,
        *,
        movement_tokens,
        cand_feat,
        cand_mask,
        candidate_movement_mask,
        movement_token_mask=None,
        candidate_movement_context=None,
        selected_action_idx=None,
        candidate_phase_ids=None,
        movement_ids=None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        tokens = _to_float_tensor(movement_tokens, "movement_tokens")
        phase_features = _to_float_tensor(cand_feat, "cand_feat", device=tokens.device)
        phase_mask = _to_bool_tensor(cand_mask, "cand_mask", device=tokens.device)
        relation_mask = _to_bool_tensor(
            candidate_movement_mask,
            "candidate_movement_mask",
            device=tokens.device,
        )
        token_mask = _resolve_movement_token_mask(
            movement_tokens=tokens,
            candidate_movement_mask=relation_mask,
            movement_token_mask=movement_token_mask,
        )
        _validate_base_shapes(
            movement_tokens=tokens,
            cand_feat=phase_features,
            cand_mask=phase_mask,
            candidate_movement_mask=relation_mask,
            movement_token_mask=token_mask,
        )

        context_shape = ""
        if self.use_candidate_movement_context:
            if candidate_movement_context is None:
                raise ValueError(
                    "candidate_movement_context is required when use_candidate_movement_context=True."
                )
            context = _to_float_tensor(
                candidate_movement_context,
                "candidate_movement_context",
                device=tokens.device,
            )
            if context.dim() != 3 or context.shape[:2] != phase_features.shape[:2]:
                raise ValueError(
                    "candidate_movement_context must have shape [N, K, Fc] and share [N, K] "
                    f"with cand_feat, got context={tuple(context.shape)}, "
                    f"cand_feat={tuple(phase_features.shape)}."
                )
            if context.shape[2] != self.candidate_movement_context_dim:
                raise ValueError(
                    "candidate_movement_context last dimension mismatch: "
                    f"expected {self.candidate_movement_context_dim}, got {context.shape[2]}."
                )
            phase_encoder_input = torch.cat([phase_features, context], dim=-1)
            context_shape = _format_shape(context.shape)
        else:
            phase_encoder_input = phase_features

        movement_token_emb = self.movement_encoder(tokens)
        phase_token_emb = self.phase_encoder(phase_encoder_input)
        attention_scale = 1.0 / math.sqrt(float(self.hidden_dim))
        attn_scores = torch.einsum("nkd,ntd->nkt", phase_token_emb, movement_token_emb)
        attn_scores = attn_scores * float(attention_scale)
        final_attention_mask = relation_mask & token_mask[:, None, :]
        attn_weights = safe_masked_softmax(attn_scores, final_attention_mask, dim=2)
        phase_context = torch.einsum("nkt,ntd->nkd", attn_weights, movement_token_emb)
        score_input = torch.cat([phase_token_emb, phase_context], dim=-1)
        attention_logits = self.score_head(score_input).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~phase_mask, -1e9)

        selected_trace = trace_selected_attention_scores(
            attn_weights=attn_weights,
            candidate_movement_mask=relation_mask,
            movement_token_mask=token_mask,
            selected_action_idx=selected_action_idx,
            candidate_phase_ids=candidate_phase_ids,
            movement_ids=movement_ids,
            top_k=int(top_k),
        )
        selected_first = selected_trace[0] if selected_trace else {}
        nonempty_candidate_mask = final_attention_mask.any(dim=2)
        nonempty_weight_sums = attn_weights.sum(dim=2)[nonempty_candidate_mask]
        if nonempty_weight_sums.numel() == 0:
            weight_sum_min = 0.0
            weight_sum_max = 0.0
            weight_sum_mean = 0.0
        else:
            weight_sum_min = float(nonempty_weight_sums.min().detach().cpu().item())
            weight_sum_max = float(nonempty_weight_sums.max().detach().cpu().item())
            weight_sum_mean = float(nonempty_weight_sums.mean().detach().cpu().item())

        diagnostics = {
            "use_phase_conditioned_attention": True,
            "use_candidate_movement_context": bool(self.use_candidate_movement_context),
            "movement_tokens_shape": _format_shape(tokens.shape),
            "cand_feat_shape": _format_shape(phase_features.shape),
            "candidate_movement_context_shape": context_shape,
            "phase_encoder_input_shape": _format_shape(phase_encoder_input.shape),
            "movement_token_emb_shape": _format_shape(movement_token_emb.shape),
            "phase_token_emb_shape": _format_shape(phase_token_emb.shape),
            "attention_relation_mask_shape": _format_shape(relation_mask.shape),
            "final_attention_mask_shape": _format_shape(final_attention_mask.shape),
            "attn_scores_shape": _format_shape(attn_scores.shape),
            "attn_weights_shape": _format_shape(attn_weights.shape),
            "phase_context_shape": _format_shape(phase_context.shape),
            "attention_logits_shape": _format_shape(attention_logits.shape),
            "cand_mask_shape": _format_shape(phase_mask.shape),
            "movement_token_mask_shape": _format_shape(token_mask.shape),
            "hidden_dim": int(self.hidden_dim),
            "attention_temperature_or_scale": float(attention_scale),
            "empty_attention_candidate_count": int((~nonempty_candidate_mask).sum().item()),
            "attn_weight_nan_count": _nan_count(attn_weights),
            "attn_weight_inf_count": _inf_count(attn_weights),
            "phase_context_nan_count": _nan_count(phase_context),
            "phase_context_inf_count": _inf_count(phase_context),
            "attention_logits_nan_count": _nan_count(attention_logits),
            "attention_logits_inf_count": _inf_count(attention_logits),
            "attention_weight_sum_min": weight_sum_min,
            "attention_weight_sum_max": weight_sum_max,
            "attention_weight_sum_mean": weight_sum_mean,
            "masked_attention_weight_abs_sum": float(
                attn_weights.masked_select(~final_attention_mask).abs().sum().detach().cpu().item()
            ),
            "selected_action_idx": selected_first.get("selected_action_idx", ""),
            "selected_phase_id": selected_first.get("selected_phase_id", ""),
            "selected_relation_true_count": selected_first.get("selected_relation_true_count", 0),
            "selected_attention_top_movement_ids": selected_first.get(
                "selected_attention_top_movement_ids",
                [],
            ),
            "selected_attention_top_weights": selected_first.get(
                "selected_attention_top_weights",
                [],
            ),
            "selected_served_movement_ids": selected_first.get("selected_served_movement_ids", []),
            "selected_attention_mask_violation_count": selected_first.get(
                "selected_attention_mask_violation_count",
                0,
            ),
        }
        return {
            "movement_token_emb": movement_token_emb,
            "phase_token_emb": phase_token_emb,
            "attention_relation_mask": relation_mask,
            "final_attention_mask": final_attention_mask,
            "attn_scores": attn_scores,
            "attn_weights": attn_weights,
            "phase_context": phase_context,
            "attention_logits": attention_logits,
            "diagnostics": diagnostics,
            "selected_attention_trace": selected_trace,
        }


def safe_masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if scores.shape != mask.shape:
        raise ValueError(f"scores and mask must share shape, got {scores.shape} and {mask.shape}.")
    bool_mask = mask.to(dtype=torch.bool, device=scores.device)
    masked_scores = scores.masked_fill(~bool_mask, -1e9)
    weights = torch.softmax(masked_scores, dim=dim)
    weights = weights * bool_mask.to(dtype=weights.dtype)
    normalizer = weights.sum(dim=dim, keepdim=True)
    weights = torch.where(
        normalizer > 0.0,
        weights / normalizer.clamp_min(1e-12),
        torch.zeros_like(weights),
    )
    return weights


def build_attention_ready_tokens(
    *,
    movement_tokens,
    cand_feat,
    cand_mask,
    candidate_movement_mask,
    movement_token_mask=None,
    hidden_dim: int = 64,
    use_candidate_movement_context: bool = False,
    candidate_movement_context=None,
    selected_action_idx=None,
    candidate_phase_ids=None,
    movement_ids=None,
) -> dict[str, Any]:
    """Project movement and candidate phase features into attention-ready tokens.

    P3 intentionally stops at the token and mask interface. A later P4 scorer can
    use Q=phase_token_emb and K/V=movement_token_emb with attention_relation_mask.
    """
    if int(hidden_dim) <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")

    tokens = _to_float_tensor(movement_tokens, "movement_tokens")
    phase_features = _to_float_tensor(cand_feat, "cand_feat", device=tokens.device)
    phase_mask = _to_bool_tensor(cand_mask, "cand_mask", device=tokens.device)
    relation_mask = _to_bool_tensor(
        candidate_movement_mask,
        "candidate_movement_mask",
        device=tokens.device,
    )
    token_mask = _resolve_movement_token_mask(
        movement_tokens=tokens,
        candidate_movement_mask=relation_mask,
        movement_token_mask=movement_token_mask,
    )
    _validate_base_shapes(
        movement_tokens=tokens,
        cand_feat=phase_features,
        cand_mask=phase_mask,
        candidate_movement_mask=relation_mask,
        movement_token_mask=token_mask,
    )

    context_shape = ""
    if use_candidate_movement_context:
        if candidate_movement_context is None:
            raise ValueError(
                "candidate_movement_context is required when use_candidate_movement_context=True."
            )
        context = _to_float_tensor(
            candidate_movement_context,
            "candidate_movement_context",
            device=tokens.device,
        )
        if context.dim() != 3 or context.shape[:2] != phase_features.shape[:2]:
            raise ValueError(
                "candidate_movement_context must have shape [N, K, Fc] and share [N, K] "
                f"with cand_feat, got context={tuple(context.shape)}, cand_feat={tuple(phase_features.shape)}."
            )
        phase_encoder_input = torch.cat([phase_features, context], dim=-1)
        context_shape = _format_shape(context.shape)
    else:
        phase_encoder_input = phase_features

    movement_encoder = MovementTokenEncoder(
        movement_token_dim=int(tokens.shape[2]),
        hidden_dim=int(hidden_dim),
        output_dim=int(hidden_dim),
    ).to(device=tokens.device)
    phase_encoder = PhaseTokenEncoder(
        phase_feature_dim=int(phase_encoder_input.shape[2]),
        hidden_dim=int(hidden_dim),
        output_dim=int(hidden_dim),
    ).to(device=tokens.device)

    with torch.no_grad():
        movement_token_emb = movement_encoder(tokens)
        phase_token_emb = phase_encoder(phase_encoder_input)

    selected_trace = trace_selected_attention_relation(
        candidate_movement_mask=relation_mask,
        movement_token_mask=token_mask,
        selected_action_idx=selected_action_idx,
        candidate_phase_ids=candidate_phase_ids,
        movement_ids=movement_ids,
    )
    selected_first = selected_trace[0] if selected_trace else {}

    diagnostics = {
        "use_candidate_movement_context": bool(use_candidate_movement_context),
        "movement_tokens_shape": _format_shape(tokens.shape),
        "cand_feat_shape": _format_shape(phase_features.shape),
        "candidate_movement_context_shape": context_shape,
        "phase_encoder_input_shape": _format_shape(phase_encoder_input.shape),
        "movement_token_emb_shape": _format_shape(movement_token_emb.shape),
        "phase_token_emb_shape": _format_shape(phase_token_emb.shape),
        "movement_token_mask_shape": _format_shape(token_mask.shape),
        "phase_token_mask_shape": _format_shape(phase_mask.shape),
        "attention_relation_mask_shape": _format_shape(relation_mask.shape),
        "attention_relation_mask_dtype": str(relation_mask.dtype),
        "hidden_dim": int(hidden_dim),
        "movement_token_emb_nan_count": _nan_count(movement_token_emb),
        "movement_token_emb_inf_count": _inf_count(movement_token_emb),
        "phase_token_emb_nan_count": _nan_count(phase_token_emb),
        "phase_token_emb_inf_count": _inf_count(phase_token_emb),
        "attention_relation_mask_true_count": int(relation_mask.sum().item()),
        "attention_relation_mask_false_count": int((~relation_mask).sum().item()),
        "empty_candidate_relation_count": int((relation_mask.sum(dim=2) == 0).sum().item()),
        "selected_action_idx": selected_first.get("selected_action_idx", ""),
        "selected_phase_id": selected_first.get("selected_phase_id", ""),
        "selected_relation_true_count": selected_first.get("selected_relation_true_count", 0),
        "selected_served_movement_ids": selected_first.get("selected_served_movement_ids", []),
    }
    return {
        "movement_token_emb": movement_token_emb,
        "phase_token_emb": phase_token_emb,
        "movement_token_mask": token_mask,
        "phase_token_mask": phase_mask,
        "attention_relation_mask": relation_mask,
        "diagnostics": diagnostics,
        "selected_attention_relation_trace": selected_trace,
    }


def trace_selected_attention_relation(
    *,
    candidate_movement_mask,
    movement_token_mask=None,
    selected_action_idx=None,
    candidate_phase_ids=None,
    movement_ids=None,
) -> list[dict[str, Any]]:
    relation_mask = _to_bool_tensor(candidate_movement_mask, "candidate_movement_mask")
    if relation_mask.dim() != 3:
        raise ValueError(
            "candidate_movement_mask must have shape [N, K, T], "
            f"got {tuple(relation_mask.shape)}."
        )
    if selected_action_idx is None:
        return []

    if movement_token_mask is None:
        token_mask = torch.ones(
            (relation_mask.shape[0], relation_mask.shape[2]),
            dtype=torch.bool,
            device=relation_mask.device,
        )
    else:
        token_mask = _to_bool_tensor(
            movement_token_mask,
            "movement_token_mask",
            device=relation_mask.device,
        )
    if token_mask.shape != relation_mask.shape[0:1] + relation_mask.shape[2:3]:
        raise ValueError(
            "movement_token_mask shape mismatch: "
            f"movement_token_mask={tuple(token_mask.shape)}, candidate_movement_mask={tuple(relation_mask.shape)}."
        )

    actions = _to_long_tensor(selected_action_idx, "selected_action_idx", device=relation_mask.device).reshape(-1)
    if actions.shape[0] != relation_mask.shape[0]:
        raise ValueError(
            f"selected_action_idx length must match N={relation_mask.shape[0]}, got {actions.shape[0]}."
        )
    phase_ids = None
    if candidate_phase_ids is not None:
        phase_ids = _to_long_tensor(candidate_phase_ids, "candidate_phase_ids", device=relation_mask.device)
        if phase_ids.shape != relation_mask.shape[:2]:
            raise ValueError(
                f"candidate_phase_ids must have shape {tuple(relation_mask.shape[:2])}, got {tuple(phase_ids.shape)}."
            )

    rows: list[dict[str, Any]] = []
    for tls_index, action in enumerate(actions.tolist()):
        action_int = int(action)
        if action_int < 0 or action_int >= relation_mask.shape[1]:
            raise ValueError(f"selected_action_idx out of range for row {tls_index}: {action_int}.")
        selected_mask = relation_mask[tls_index, action_int] & token_mask[tls_index]
        selected_indices = torch.nonzero(selected_mask, as_tuple=False).reshape(-1).cpu().tolist()
        rows.append(
            {
                "tls_index": int(tls_index),
                "selected_action_idx": action_int,
                "selected_phase_id": (
                    int(phase_ids[tls_index, action_int].item()) if phase_ids is not None else ""
                ),
                "selected_relation_true_count": int(selected_mask.sum().item()),
                "selected_served_movement_ids": _movement_ids_for_indices(
                    movement_ids=movement_ids,
                    tls_index=int(tls_index),
                    indices=selected_indices,
                ),
                "selected_relation_indices": [int(index) for index in selected_indices],
            }
        )
    return rows


def trace_selected_attention_scores(
    *,
    attn_weights,
    candidate_movement_mask,
    movement_token_mask=None,
    selected_action_idx=None,
    candidate_phase_ids=None,
    movement_ids=None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    weights = _to_float_tensor(attn_weights, "attn_weights")
    relation_mask = _to_bool_tensor(
        candidate_movement_mask,
        "candidate_movement_mask",
        device=weights.device,
    )
    if weights.shape != relation_mask.shape:
        raise ValueError(
            f"attn_weights and candidate_movement_mask must share shape, got "
            f"{tuple(weights.shape)} and {tuple(relation_mask.shape)}."
        )
    if selected_action_idx is None:
        return []
    if movement_token_mask is None:
        token_mask = torch.ones(
            (relation_mask.shape[0], relation_mask.shape[2]),
            dtype=torch.bool,
            device=relation_mask.device,
        )
    else:
        token_mask = _to_bool_tensor(
            movement_token_mask,
            "movement_token_mask",
            device=relation_mask.device,
        )
    if token_mask.shape != relation_mask.shape[0:1] + relation_mask.shape[2:3]:
        raise ValueError(
            "movement_token_mask shape mismatch: "
            f"movement_token_mask={tuple(token_mask.shape)}, candidate_movement_mask={tuple(relation_mask.shape)}."
        )
    actions = _to_long_tensor(selected_action_idx, "selected_action_idx", device=weights.device).reshape(-1)
    if actions.shape[0] != relation_mask.shape[0]:
        raise ValueError(
            f"selected_action_idx length must match N={relation_mask.shape[0]}, got {actions.shape[0]}."
        )
    phase_ids = None
    if candidate_phase_ids is not None:
        phase_ids = _to_long_tensor(candidate_phase_ids, "candidate_phase_ids", device=weights.device)
        if phase_ids.shape != relation_mask.shape[:2]:
            raise ValueError(
                f"candidate_phase_ids must have shape {tuple(relation_mask.shape[:2])}, got {tuple(phase_ids.shape)}."
            )

    rows: list[dict[str, Any]] = []
    for tls_index, action in enumerate(actions.tolist()):
        action_int = int(action)
        if action_int < 0 or action_int >= relation_mask.shape[1]:
            raise ValueError(f"selected_action_idx out of range for row {tls_index}: {action_int}.")
        selected_mask = relation_mask[tls_index, action_int] & token_mask[tls_index]
        selected_indices = torch.nonzero(selected_mask, as_tuple=False).reshape(-1)
        selected_weights = weights[tls_index, action_int]
        top_count = min(max(int(top_k), 0), int(selected_indices.numel()))
        if top_count > 0:
            served_weights = selected_weights[selected_indices]
            top_values, top_local_indices = torch.topk(served_weights, k=top_count)
            top_indices = selected_indices[top_local_indices].detach().cpu().tolist()
            top_weights = [float(value) for value in top_values.detach().cpu().tolist()]
        else:
            top_indices = []
            top_weights = []
        violation_count = int(
            sum(
                0
                if bool(selected_mask[int(index)].detach().cpu().item())
                else 1
                for index in top_indices
            )
        )
        rows.append(
            {
                "tls_index": int(tls_index),
                "selected_action_idx": action_int,
                "selected_phase_id": (
                    int(phase_ids[tls_index, action_int].item()) if phase_ids is not None else ""
                ),
                "selected_relation_true_count": int(selected_mask.sum().item()),
                "selected_served_movement_ids": _movement_ids_for_indices(
                    movement_ids=movement_ids,
                    tls_index=int(tls_index),
                    indices=[int(index) for index in selected_indices.detach().cpu().tolist()],
                ),
                "selected_attention_top_movement_ids": _movement_ids_for_indices(
                    movement_ids=movement_ids,
                    tls_index=int(tls_index),
                    indices=[int(index) for index in top_indices],
                ),
                "selected_attention_top_weights": top_weights,
                "selected_attention_top_indices": [int(index) for index in top_indices],
                "selected_attention_mask_violation_count": int(violation_count),
            }
        )
    return rows


def _resolve_movement_token_mask(
    *,
    movement_tokens: torch.Tensor,
    candidate_movement_mask: torch.Tensor,
    movement_token_mask,
) -> torch.Tensor:
    if movement_token_mask is not None:
        return _to_bool_tensor(movement_token_mask, "movement_token_mask", device=movement_tokens.device)
    finite_rows = torch.isfinite(movement_tokens).all(dim=2)
    if candidate_movement_mask.dim() == 3:
        return finite_rows & candidate_movement_mask.any(dim=1)
    return finite_rows


def _validate_base_shapes(
    *,
    movement_tokens: torch.Tensor,
    cand_feat: torch.Tensor,
    cand_mask: torch.Tensor,
    candidate_movement_mask: torch.Tensor,
    movement_token_mask: torch.Tensor,
) -> None:
    if movement_tokens.dim() != 3:
        raise ValueError(
            f"movement_tokens must have shape [N, T, Fm], got {tuple(movement_tokens.shape)}."
        )
    if cand_feat.dim() != 3:
        raise ValueError(f"cand_feat must have shape [N, K, Fp], got {tuple(cand_feat.shape)}.")
    if cand_mask.dim() != 2:
        raise ValueError(f"cand_mask must have shape [N, K], got {tuple(cand_mask.shape)}.")
    if candidate_movement_mask.dim() != 3:
        raise ValueError(
            "candidate_movement_mask must have shape [N, K, T], "
            f"got {tuple(candidate_movement_mask.shape)}."
        )
    if movement_token_mask.dim() != 2:
        raise ValueError(
            f"movement_token_mask must have shape [N, T], got {tuple(movement_token_mask.shape)}."
        )

    n_count, token_count, _ = movement_tokens.shape
    cand_n, cand_count, _ = cand_feat.shape
    if cand_n != n_count or cand_mask.shape != (n_count, cand_count):
        raise ValueError(
            "Candidate dimensions are inconsistent: "
            f"movement_tokens={tuple(movement_tokens.shape)}, "
            f"cand_feat={tuple(cand_feat.shape)}, cand_mask={tuple(cand_mask.shape)}."
        )
    if candidate_movement_mask.shape != (n_count, cand_count, token_count):
        raise ValueError(
            "candidate_movement_mask shape mismatch: "
            f"expected {(n_count, cand_count, token_count)}, got {tuple(candidate_movement_mask.shape)}."
        )
    if movement_token_mask.shape != (n_count, token_count):
        raise ValueError(
            "movement_token_mask shape mismatch: "
            f"expected {(n_count, token_count)}, got {tuple(movement_token_mask.shape)}."
        )


def _to_float_tensor(value, name: str, device: torch.device | None = None) -> torch.Tensor:
    tensor = value.detach().clone() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.to(dtype=torch.float32, device=device)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or inf values.")
    return tensor


def _to_bool_tensor(value, name: str, device: torch.device | None = None) -> torch.Tensor:
    tensor = value.detach().clone() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.to(dtype=torch.bool, device=device)
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty.")
    return tensor


def _to_long_tensor(value, name: str, device: torch.device | None = None) -> torch.Tensor:
    tensor = value.detach().clone() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.to(dtype=torch.long, device=device)
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty.")
    return tensor


def _movement_ids_for_indices(*, movement_ids, tls_index: int, indices: list[int]) -> list[str]:
    if movement_ids is None:
        return [str(int(index)) for index in indices]
    movement_id_rows = list(movement_ids)
    if not movement_id_rows:
        return [str(int(index)) for index in indices]
    if all(isinstance(item, str) for item in movement_id_rows):
        row_ids = [str(item) for item in movement_id_rows]
    else:
        row_ids = [str(item) for item in list(movement_id_rows[int(tls_index)])]
    return [row_ids[int(index)] if int(index) < len(row_ids) else str(int(index)) for index in indices]


def _nan_count(tensor: torch.Tensor) -> int:
    return int(torch.isnan(tensor).sum().item())


def _inf_count(tensor: torch.Tensor) -> int:
    return int(torch.isinf(tensor).sum().item())


def _format_shape(shape) -> str:
    return "[" + ", ".join(str(int(value)) for value in tuple(shape)) + "]"


# ===== original module: candidate_features.py =====
from formal_runtime.env.sumo_backend import BACKEND_TRACI_PROXY as traci


DEFAULT_CANDIDATE_FEATURE_VERSION = "v0"
FEATURE_V2_DEMAND_BALANCE_ALIAS = "feature_v2_demand_balance"
FEATURE_V3_FIXED_SCALAR = "v3_fixed_scalar"
FEATURE_RELEASE_BLOCKAGE_V1 = "release_blockage_v1"
FEATURE_V23_QUEUE_WAIT_ONLY_V1 = "v23_queue_wait_only_v1"
FEATURE_V23_DOWNSTREAM_ONLY_V1 = "v23_downstream_only_v1"
FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1 = "v23_compact_queue_wait_downstream_v1"
FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1 = "v79_queue_wait_downstream_v1"
FEATURE_QKV8_CANDIDATE_V1 = "qkv8_candidate_v1"
FEATURE_QKV8_CANDIDATE_V2_1 = "qkv8_candidate_v2_1"
FEATURE_QKV8_CANDIDATE_V2_2 = "qkv8_candidate_v2_2"
FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1 = "phase_movement_structural_v1"
FEATURE_MASK_ONLY_PHASE_RELATION_V1 = "mask_only_phase_relation_v1"
FEATURE_V82_CURRENT_PHASE_ONLY_V1 = "v82_current_phase_only_v1"
FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT = "qkv8_candidate_v2_3_release_switch_compact"
FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM = (
    "qkv8_candidate_v2_3_release_switch_compact_downstream"
)
CANDIDATE_FEATURE_PROFILE_DEFAULT = "default"
CANDIDATE_FEATURE_PROFILE_RELEASE_BLOCKAGE_V1 = "release_blockage_v1"
CANDIDATE_FEATURE_PROFILES = (
    CANDIDATE_FEATURE_PROFILE_DEFAULT,
    CANDIDATE_FEATURE_PROFILE_RELEASE_BLOCKAGE_V1,
)
FEATURE_GENERIC_MOVEMENT_TOKEN_V1 = "generic_movement_token_v1"
FEATURE_DOWNSTREAM_COMPACT_V1 = "downstream_compact_v1"
FEATURE_MOVEMENT_ADDITIVE_V1_1 = "movement_additive_v1_1"
FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2 = "movement_additive_active_p_v1_2"
FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1 = "movement_additive_active_p_v1_2_1"
FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2 = "movement_additive_active_p_v1_2_2"
CANDIDATE_FEATURE_VERSIONS = (
    "v0",
    "v1",
    "v2",
    FEATURE_V2_DEMAND_BALANCE_ALIAS,
    FEATURE_V3_FIXED_SCALAR,
    FEATURE_RELEASE_BLOCKAGE_V1,
    FEATURE_V23_QUEUE_WAIT_ONLY_V1,
    FEATURE_V23_DOWNSTREAM_ONLY_V1,
    FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
    FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
    FEATURE_QKV8_CANDIDATE_V1,
    FEATURE_QKV8_CANDIDATE_V2_1,
    FEATURE_QKV8_CANDIDATE_V2_2,
    FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1,
    FEATURE_MASK_ONLY_PHASE_RELATION_V1,
    FEATURE_V82_CURRENT_PHASE_ONLY_V1,
    FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
    FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
    FEATURE_GENERIC_MOVEMENT_TOKEN_V1,
    FEATURE_DOWNSTREAM_COMPACT_V1,
    FEATURE_MOVEMENT_ADDITIVE_V1_1,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
)
GREEN_SIGNALS = frozenset({"G", "g", "s"})
DEMAND_FEATURE_NAMES = (
    "served_halt_total_norm",
    "served_wait_total_norm",
    "served_lane_count_norm",
    "served_halt_mean_norm",
    "served_wait_mean_norm",
    "served_halt_share",
    "served_wait_share",
)
DEMAND_BALANCE_FEATURE_NAMES = (
    "unserved_halt_total_norm",
    "unserved_wait_total_norm",
    "unserved_halt_share",
    "unserved_wait_share",
    "served_minus_unserved_halt_norm",
    "served_minus_unserved_wait_norm",
)
GENERIC_MOVEMENT_TOKEN_FEATURE_NAMES = (
    "candidate_served_movement_count",
    "candidate_unserved_movement_count",
    "candidate_served_queue_sum",
    "candidate_unserved_queue_sum",
    "candidate_served_wait_sum",
    "candidate_unserved_wait_sum",
    "candidate_max_served_service_age",
    "candidate_max_unserved_service_age",
    "candidate_mean_unserved_service_age",
    "candidate_queue_coverage_ratio",
    "candidate_wait_coverage_ratio",
    "candidate_service_age_coverage_ratio",
    "candidate_starvation_pressure",
    "candidate_high_queue_ignored_flag",
    "candidate_low_served_high_unserved_flag",
)
DOWNSTREAM_COMPACT_CANDIDATE_FEATURE_NAMES = (
    "transition_cost_norm",
    "served_movement_share",
    "served_demand_share",
    "served_waiting_burden_share",
    "served_blocked_demand_ratio",
)
DOWNSTREAM_COMPACT_QUERY_FEATURE_NAMES = DOWNSTREAM_COMPACT_CANDIDATE_FEATURE_NAMES[:2]
DOWNSTREAM_COMPACT_POST_ATTENTION_FEATURE_NAMES = DOWNSTREAM_COMPACT_CANDIDATE_FEATURE_NAMES[2:]
RELEASE_BLOCKAGE_FEATURE_NAMES = (
    "served_demand_share",
    "served_waiting_burden_share",
    "served_time_loss_burden",
    "served_delay_burden",
    "served_blocked_demand_ratio",
    "candidate_release_potential",
    "candidate_blockage_risk",
    "served_time_loss_available",
    "served_delay_available",
    "downstream_relation_coverage",
)
V23_QUEUE_WAIT_ONLY_FEATURE_NAMES = (
    "served_queue_share",
    "served_waiting_burden_share",
    "unserved_active_queue_share",
    "unserved_waiting_burden_share",
)
V23_DOWNSTREAM_ONLY_FEATURE_NAMES = (
    "served_blocked_demand_ratio",
    "downstream_available_ratio",
)
V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_FEATURE_NAMES = (
    "served_queue_share",
    "served_waiting_burden_share",
    "served_blocked_demand_ratio",
    "downstream_available_ratio",
)
V79_QUEUE_WAIT_DOWNSTREAM_FEATURE_NAMES = (
    *V23_QUEUE_WAIT_ONLY_FEATURE_NAMES,
    *V23_DOWNSTREAM_ONLY_FEATURE_NAMES,
)
QKV8_CANDIDATE_FEATURE_NAMES = (
    "is_current_phase",
    "need_switch",
    "feasible_flag",
    "green_count_norm",
    "duration_norm",
    "served_movement_share",
    "served_queue_share",
    "served_wait_share",
)
QKV8_CANDIDATE_V2_1_FEATURE_NAMES = (
    "is_current_phase",
    "duration_norm",
    "served_movement_share",
    "served_queue_share",
    "unserved_queue_share",
    "served_wait_share",
    "unserved_wait_share",
    "served_pressure_advantage_01",
)
QKV8_CANDIDATE_V2_2_FEATURE_NAMES = (
    "is_current_phase",
    "duration_norm",
    "served_queue_share",
    "unserved_queue_share",
    "served_wait_share",
    "unserved_wait_share",
    "switch_pressure_gain_01",
    "serves_top_pressure_movement",
)
PHASE_MOVEMENT_STRUCTURAL_V1_FEATURE_NAMES = (
    "served_movement_count_norm",
    "served_incoming_group_count_norm",
    "served_outgoing_group_count_norm",
)
MASK_ONLY_PHASE_RELATION_FEATURE_NAMES = (
    "candidate_relation_placeholder",
)
V82_CURRENT_PHASE_ONLY_FEATURE_NAMES = (
    "is_current_phase",
)
QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_FEATURE_NAMES = QKV8_CANDIDATE_V2_2_FEATURE_NAMES + (
    "candidate_vs_current_release_gain_01",
    "candidate_vs_current_unserved_reduction_01",
    "release_pressure_rank_01",
    "high_unserved_state_01",
    "high_unserved_reduction_signal_01",
    "top_pressure_movement_score_01",
    "top_pressure_movement_rank_01",
)
QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM_FEATURE_NAMES = (
    QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_FEATURE_NAMES
    + (
        "downstream_risk_score_01",
        "downstream_safe_score_01",
    )
)
MOVEMENT_ADDITIVE_SERVICE_AGE_FEATURE_NAMES = (
    "candidate_max_unserved_service_age_norm",
    "candidate_mean_unserved_service_age_norm",
    "candidate_service_age_gap_norm",
)
MOVEMENT_ADDITIVE_QUEUE_WAIT_FEATURE_NAMES = (
    "candidate_queue_coverage_ratio",
    "candidate_wait_coverage_ratio",
    "candidate_unserved_queue_share",
    "candidate_unserved_wait_share",
)
MOVEMENT_ADDITIVE_STARVATION_FEATURE_NAMES = (
    "candidate_starvation_pressure",
    "candidate_high_starvation_flag",
)
MOVEMENT_ADDITIVE_ACTIVE_P_FEATURE_NAMES = (
    "candidate_active_starvation_pressure",
    "candidate_active_high_starvation_flag",
    "candidate_active_max_unserved_service_age_norm",
    "candidate_active_mean_unserved_service_age_norm",
    "candidate_active_unserved_demand_share",
)
MOVEMENT_ADDITIVE_WEIGHTED_ACTIVE_P_FEATURE_NAMES = (
    "candidate_weighted_active_starvation_pressure",
    "candidate_weighted_active_high_starvation_flag",
    "candidate_weighted_active_max_unserved_service_age_norm",
    "candidate_weighted_active_mean_unserved_service_age_norm",
    "candidate_weighted_active_unserved_demand_share",
)
MOVEMENT_ADDITIVE_GROUP_FEATURES = {
    "none": (),
    "S": MOVEMENT_ADDITIVE_SERVICE_AGE_FEATURE_NAMES,
    "Q": MOVEMENT_ADDITIVE_QUEUE_WAIT_FEATURE_NAMES,
    "P": MOVEMENT_ADDITIVE_STARVATION_FEATURE_NAMES,
    "all": MOVEMENT_ADDITIVE_SERVICE_AGE_FEATURE_NAMES
    + MOVEMENT_ADDITIVE_QUEUE_WAIT_FEATURE_NAMES
    + MOVEMENT_ADDITIVE_STARVATION_FEATURE_NAMES,
    "active_p": MOVEMENT_ADDITIVE_ACTIVE_P_FEATURE_NAMES,
}
MOVEMENT_ADDITIVE_FEATURE_GROUP_CHOICES = tuple(MOVEMENT_ADDITIVE_GROUP_FEATURES.keys())
RAW_TAIL_FEATURE_NAMES = (
    "is_current_phase",
    "need_switch",
    "num_green",
    "duration_norm",
)
SEMANTIC_TAIL_FEATURE_NAMES = (
    "is_current_phase",
    "need_switch",
    "num_green",
    "duration_norm",
    "is_steady_green",
    "served_movement_share",
    "feasible_flag",
)
_EPSILON = 1e-6
_HALT_SCALE = 10.0
_WAIT_SCALE = 100.0


def validate_candidate_feature_profile(candidate_feature_profile: str | None = None) -> str:
    normalized_profile = str(candidate_feature_profile or CANDIDATE_FEATURE_PROFILE_DEFAULT)
    if normalized_profile in {"current", "default/current"}:
        normalized_profile = CANDIDATE_FEATURE_PROFILE_DEFAULT
    if normalized_profile not in CANDIDATE_FEATURE_PROFILES:
        supported = ", ".join(CANDIDATE_FEATURE_PROFILES)
        raise ValueError(
            f"Unsupported candidate_feature_profile '{normalized_profile}'. Supported profiles: {supported}."
        )
    return normalized_profile


def resolve_candidate_feature_profile(
    *,
    candidate_feature_profile: str | None = None,
    candidate_feature_version: str | None = None,
) -> dict[str, str]:
    profile = validate_candidate_feature_profile(candidate_feature_profile)
    version = str(candidate_feature_version or FEATURE_V3_FIXED_SCALAR)
    if profile == CANDIDATE_FEATURE_PROFILE_RELEASE_BLOCKAGE_V1:
        if version not in {FEATURE_V3_FIXED_SCALAR, FEATURE_RELEASE_BLOCKAGE_V1}:
            raise ValueError(
                "release_blockage_v1 requires candidate_feature_version "
                f"'{FEATURE_V3_FIXED_SCALAR}', got '{version}'."
            )
        version = FEATURE_RELEASE_BLOCKAGE_V1
    return {
        "candidate_feature_profile": profile,
        "candidate_feature_version": version,
    }


def candidate_feature_profile_for_version(candidate_feature_version: str) -> str:
    return (
        CANDIDATE_FEATURE_PROFILE_RELEASE_BLOCKAGE_V1
        if str(candidate_feature_version) == FEATURE_RELEASE_BLOCKAGE_V1
        else CANDIDATE_FEATURE_PROFILE_DEFAULT
    )


def normalize_movement_feature_group(movement_feature_group: str | None = None) -> str:
    normalized_group = str(movement_feature_group or "all")
    if normalized_group not in MOVEMENT_ADDITIVE_GROUP_FEATURES:
        supported = ", ".join(MOVEMENT_ADDITIVE_FEATURE_GROUP_CHOICES)
        raise ValueError(
            f"Unsupported movement_feature_group '{normalized_group}'. Supported groups: {supported}."
        )
    return normalized_group


def validate_candidate_feature_version(candidate_feature_version: str) -> str:
    normalized_version = str(candidate_feature_version or DEFAULT_CANDIDATE_FEATURE_VERSION)
    if normalized_version == FEATURE_V2_DEMAND_BALANCE_ALIAS:
        normalized_version = "v2"
    if normalized_version not in CANDIDATE_FEATURE_VERSIONS:
        supported = ", ".join(CANDIDATE_FEATURE_VERSIONS)
        raise ValueError(
            "Unsupported candidate_feature_version "
            f"'{normalized_version}'. Supported versions: {supported}."
        )
    return normalized_version


def resolve_candidate_feature_version(
    *,
    candidate_feature_version: str | None = None,
    feature_schema_version: str | None = None,
    enable_generic_movement_token_feature: bool = False,
) -> str:
    if bool(enable_generic_movement_token_feature):
        return FEATURE_GENERIC_MOVEMENT_TOKEN_V1
    if feature_schema_version not in (None, ""):
        return validate_candidate_feature_version(str(feature_schema_version))
    return validate_candidate_feature_version(str(candidate_feature_version or DEFAULT_CANDIDATE_FEATURE_VERSION))


def candidate_feature_uses_green_mask(candidate_feature_version: str) -> bool:
    return validate_candidate_feature_version(candidate_feature_version) not in {
        FEATURE_V3_FIXED_SCALAR,
        FEATURE_RELEASE_BLOCKAGE_V1,
        FEATURE_V23_QUEUE_WAIT_ONLY_V1,
        FEATURE_V23_DOWNSTREAM_ONLY_V1,
        FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_QKV8_CANDIDATE_V1,
        FEATURE_QKV8_CANDIDATE_V2_1,
        FEATURE_QKV8_CANDIDATE_V2_2,
        FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1,
        FEATURE_MASK_ONLY_PHASE_RELATION_V1,
        FEATURE_V82_CURRENT_PHASE_ONLY_V1,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
        FEATURE_GENERIC_MOVEMENT_TOKEN_V1,
        FEATURE_DOWNSTREAM_COMPACT_V1,
        FEATURE_MOVEMENT_ADDITIVE_V1_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    }


def candidate_feature_includes_demand(candidate_feature_version: str) -> bool:
    return validate_candidate_feature_version(candidate_feature_version) in {
        "v1",
        "v2",
        FEATURE_V3_FIXED_SCALAR,
        FEATURE_RELEASE_BLOCKAGE_V1,
        FEATURE_V23_QUEUE_WAIT_ONLY_V1,
        FEATURE_V23_DOWNSTREAM_ONLY_V1,
        FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_MOVEMENT_ADDITIVE_V1_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    }


def candidate_feature_includes_demand_balance(candidate_feature_version: str) -> bool:
    return validate_candidate_feature_version(candidate_feature_version) in {
        "v2",
        FEATURE_V3_FIXED_SCALAR,
        FEATURE_RELEASE_BLOCKAGE_V1,
        FEATURE_V23_QUEUE_WAIT_ONLY_V1,
        FEATURE_V23_DOWNSTREAM_ONLY_V1,
        FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_MOVEMENT_ADDITIVE_V1_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    }


def candidate_feature_includes_generic_movement_token(candidate_feature_version: str) -> bool:
    return validate_candidate_feature_version(candidate_feature_version) == FEATURE_GENERIC_MOVEMENT_TOKEN_V1


def candidate_feature_is_downstream_compact(candidate_feature_version: str) -> bool:
    return validate_candidate_feature_version(candidate_feature_version) == FEATURE_DOWNSTREAM_COMPACT_V1


def candidate_feature_is_release_blockage(candidate_feature_version: str) -> bool:
    return validate_candidate_feature_version(candidate_feature_version) == FEATURE_RELEASE_BLOCKAGE_V1


def candidate_feature_includes_movement_additive(candidate_feature_version: str) -> bool:
    return validate_candidate_feature_version(candidate_feature_version) in {
        FEATURE_MOVEMENT_ADDITIVE_V1_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    }


def get_candidate_feature_schema(
    candidate_feature_version: str,
    max_state_len: int,
    mode: str,
    movement_feature_group: str | None = None,
) -> list[str]:
    candidate_feature_version = validate_candidate_feature_version(candidate_feature_version)
    normalized_mode = str(mode)
    if normalized_mode not in {"raw", "semantic"}:
        raise ValueError(f"Unsupported candidate feature schema mode: {normalized_mode}")

    if candidate_feature_version == FEATURE_DOWNSTREAM_COMPACT_V1:
        return list(DOWNSTREAM_COMPACT_CANDIDATE_FEATURE_NAMES)

    if candidate_feature_version == FEATURE_RELEASE_BLOCKAGE_V1:
        return get_candidate_feature_schema(
            candidate_feature_version=FEATURE_V3_FIXED_SCALAR,
            max_state_len=max_state_len,
            mode=normalized_mode,
            movement_feature_group=movement_feature_group,
        ) + list(RELEASE_BLOCKAGE_FEATURE_NAMES)

    if candidate_feature_version == FEATURE_V23_QUEUE_WAIT_ONLY_V1:
        return get_candidate_feature_schema(
            candidate_feature_version=FEATURE_V3_FIXED_SCALAR,
            max_state_len=max_state_len,
            mode=normalized_mode,
            movement_feature_group=movement_feature_group,
        ) + list(V23_QUEUE_WAIT_ONLY_FEATURE_NAMES)

    if candidate_feature_version == FEATURE_V23_DOWNSTREAM_ONLY_V1:
        return get_candidate_feature_schema(
            candidate_feature_version=FEATURE_V3_FIXED_SCALAR,
            max_state_len=max_state_len,
            mode=normalized_mode,
            movement_feature_group=movement_feature_group,
        ) + list(V23_DOWNSTREAM_ONLY_FEATURE_NAMES)

    if candidate_feature_version == FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1:
        return get_candidate_feature_schema(
            candidate_feature_version=FEATURE_V3_FIXED_SCALAR,
            max_state_len=max_state_len,
            mode=normalized_mode,
            movement_feature_group=movement_feature_group,
        ) + list(V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_FEATURE_NAMES)

    if candidate_feature_version == FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1:
        return get_candidate_feature_schema(
            candidate_feature_version=FEATURE_V3_FIXED_SCALAR,
            max_state_len=max_state_len,
            mode=normalized_mode,
            movement_feature_group=movement_feature_group,
        ) + list(V79_QUEUE_WAIT_DOWNSTREAM_FEATURE_NAMES)

    if candidate_feature_version == FEATURE_QKV8_CANDIDATE_V1:
        return list(QKV8_CANDIDATE_FEATURE_NAMES)
    if candidate_feature_version == FEATURE_QKV8_CANDIDATE_V2_1:
        return list(QKV8_CANDIDATE_V2_1_FEATURE_NAMES)
    if candidate_feature_version == FEATURE_QKV8_CANDIDATE_V2_2:
        return list(QKV8_CANDIDATE_V2_2_FEATURE_NAMES)
    if candidate_feature_version == FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1:
        return list(PHASE_MOVEMENT_STRUCTURAL_V1_FEATURE_NAMES)
    if candidate_feature_version == FEATURE_MASK_ONLY_PHASE_RELATION_V1:
        return list(MASK_ONLY_PHASE_RELATION_FEATURE_NAMES)
    if candidate_feature_version == FEATURE_V82_CURRENT_PHASE_ONLY_V1:
        return list(V82_CURRENT_PHASE_ONLY_FEATURE_NAMES)
    if candidate_feature_version == FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT:
        return list(QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_FEATURE_NAMES)
    if candidate_feature_version == FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM:
        return list(QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM_FEATURE_NAMES)

    if candidate_feature_version in {
        FEATURE_MOVEMENT_ADDITIVE_V1_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    }:
        feature_schema = get_candidate_feature_schema(
            candidate_feature_version=FEATURE_V3_FIXED_SCALAR,
            max_state_len=max_state_len,
            mode=normalized_mode,
        )
        if candidate_feature_version in {
            FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
            FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        }:
            feature_schema.extend(MOVEMENT_ADDITIVE_ACTIVE_P_FEATURE_NAMES)
        elif candidate_feature_version == FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2:
            feature_schema.extend(MOVEMENT_ADDITIVE_WEIGHTED_ACTIVE_P_FEATURE_NAMES)
        else:
            feature_schema.extend(
                MOVEMENT_ADDITIVE_GROUP_FEATURES[normalize_movement_feature_group(movement_feature_group)]
            )
        return feature_schema

    feature_schema: list[str] = []
    if candidate_feature_uses_green_mask(candidate_feature_version):
        feature_schema.extend(f"green_mask_{index}" for index in range(int(max_state_len)))
    if normalized_mode == "raw":
        feature_schema.extend(RAW_TAIL_FEATURE_NAMES)
    else:
        feature_schema.extend(SEMANTIC_TAIL_FEATURE_NAMES)

    if candidate_feature_includes_demand(candidate_feature_version):
        feature_schema.extend(DEMAND_FEATURE_NAMES)
    if candidate_feature_includes_demand_balance(candidate_feature_version):
        feature_schema.extend(DEMAND_BALANCE_FEATURE_NAMES)
    if candidate_feature_includes_generic_movement_token(candidate_feature_version):
        feature_schema.extend(GENERIC_MOVEMENT_TOKEN_FEATURE_NAMES)
    return feature_schema


def build_generic_movement_token_candidate_features(
    *,
    candidate_movement_mask,
    movement_ids: list[str] | None = None,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_service_age_by_id: dict[str, float] | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    token_count = max((len(row) for row in relation), default=0)
    resolved_movement_ids = _normalize_movement_ids(movement_ids, token_count)
    resolved_movement_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, token_count)
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    service_age_by_id = {
        str(movement_id): _sanitize_metric(age)
        for movement_id, age in dict(movement_service_age_by_id or {}).items()
        if str(movement_id)
    }

    movement_rows: list[dict[str, float]] = []
    missing_lane_metric_count = 0
    missing_queue_metric_count = 0
    missing_wait_metric_count = 0
    missing_service_age_count = 0
    for token_index in range(token_count):
        movement_id = resolved_movement_ids[token_index]
        lane_ids = resolved_movement_lane_ids[token_index]
        if not lane_ids:
            missing_lane_metric_count += 1
        queue_sum = 0.0
        wait_sum = 0.0
        for lane_id in lane_ids:
            lane_metrics = metrics_by_lane.get(str(lane_id))
            if lane_metrics is None:
                missing_lane_metric_count += 1
                missing_queue_metric_count += 1
                missing_wait_metric_count += 1
                continue
            queue_value, queue_available = _extract_first_metric(
                lane_metrics,
                ("queue_length_meters", "queue_length", "queue", "vehicle_count", "halt_count"),
            )
            wait_value, wait_available = _extract_first_metric(
                lane_metrics,
                ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
            )
            if not queue_available:
                missing_queue_metric_count += 1
            if not wait_available:
                missing_wait_metric_count += 1
            queue_sum += queue_value
            wait_sum += wait_value
        if movement_id not in service_age_by_id:
            missing_service_age_count += 1
        movement_rows.append(
            {
                "queue": float(queue_sum),
                "wait": float(wait_sum),
                "service_age": float(service_age_by_id.get(movement_id, 0.0)),
            }
        )

    total_queue = float(sum(row["queue"] for row in movement_rows))
    total_wait = float(sum(row["wait"] for row in movement_rows))
    max_service_age = float(max([row["service_age"] for row in movement_rows], default=0.0))
    movement_count_scale = float(max(1, token_count))
    service_age_scale = float(max(1.0, max_service_age))

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            token_index
            for token_index in range(token_count)
            if token_index < len(relation_row) and bool(relation_row[token_index])
        ]
        unserved_indices = [
            token_index
            for token_index in range(token_count)
            if token_index not in set(served_indices)
        ]
        served_queue_raw = float(sum(movement_rows[index]["queue"] for index in served_indices))
        unserved_queue_raw = float(sum(movement_rows[index]["queue"] for index in unserved_indices))
        served_wait_raw = float(sum(movement_rows[index]["wait"] for index in served_indices))
        unserved_wait_raw = float(sum(movement_rows[index]["wait"] for index in unserved_indices))
        served_ages = [movement_rows[index]["service_age"] for index in served_indices]
        unserved_ages = [movement_rows[index]["service_age"] for index in unserved_indices]
        max_served_age_raw = float(max(served_ages, default=0.0))
        max_unserved_age_raw = float(max(unserved_ages, default=0.0))
        mean_unserved_age_raw = (
            float(sum(unserved_ages) / float(len(unserved_ages)))
            if unserved_ages
            else 0.0
        )
        served_count_feature = _bounded_ratio(float(len(served_indices)), movement_count_scale)
        unserved_count_feature = _bounded_ratio(float(len(unserved_indices)), movement_count_scale)
        served_queue_feature = _bounded_ratio(served_queue_raw, max(1.0, total_queue))
        unserved_queue_feature = _bounded_ratio(unserved_queue_raw, max(1.0, total_queue))
        served_wait_feature = _bounded_ratio(served_wait_raw, max(1.0, total_wait))
        unserved_wait_feature = _bounded_ratio(unserved_wait_raw, max(1.0, total_wait))
        max_served_age_feature = _bounded_ratio(max_served_age_raw, service_age_scale)
        max_unserved_age_feature = _bounded_ratio(max_unserved_age_raw, service_age_scale)
        mean_unserved_age_feature = _bounded_ratio(mean_unserved_age_raw, service_age_scale)
        queue_coverage_ratio = _bounded_ratio(served_queue_raw, max(1.0, served_queue_raw + unserved_queue_raw))
        wait_coverage_ratio = _bounded_ratio(served_wait_raw, max(1.0, served_wait_raw + unserved_wait_raw))
        service_age_coverage_ratio = _bounded_ratio(
            max_served_age_raw,
            max(1.0, max_served_age_raw + max_unserved_age_raw),
        )
        starvation_pressure = _bounded_ratio(
            unserved_queue_feature + unserved_wait_feature + max_unserved_age_feature,
            3.0,
        )
        high_queue_ignored_flag = 1.0 if unserved_queue_raw > max(0.0, served_queue_raw) else 0.0
        low_served_high_unserved_flag = (
            1.0
            if len(served_indices) <= len(unserved_indices)
            and (unserved_queue_raw > served_queue_raw or unserved_wait_raw > served_wait_raw)
            else 0.0
        )
        row = [
            served_count_feature,
            unserved_count_feature,
            served_queue_feature,
            unserved_queue_feature,
            served_wait_feature,
            unserved_wait_feature,
            max_served_age_feature,
            max_unserved_age_feature,
            mean_unserved_age_feature,
            queue_coverage_ratio,
            wait_coverage_ratio,
            service_age_coverage_ratio,
            starvation_pressure,
            high_queue_ignored_flag,
            low_served_high_unserved_flag,
        ]
        feature_rows.append([_finite_float(value) for value in row])
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_ids": [resolved_movement_ids[index] for index in served_indices],
                "unserved_movement_ids": [resolved_movement_ids[index] for index in unserved_indices],
                "served_queue_sum_raw": float(served_queue_raw),
                "unserved_queue_sum_raw": float(unserved_queue_raw),
                "served_wait_sum_raw": float(served_wait_raw),
                "unserved_wait_sum_raw": float(unserved_wait_raw),
                "max_served_service_age_raw": float(max_served_age_raw),
                "max_unserved_service_age_raw": float(max_unserved_age_raw),
            }
        )

    return {
        "features": feature_rows,
        "feature_schema": list(GENERIC_MOVEMENT_TOKEN_FEATURE_NAMES),
        "phase_debug": phase_debug,
        "diagnostics": {
            "movement_count": int(token_count),
            "candidate_count": int(len(feature_rows)),
            "missing_lane_metric_count": int(missing_lane_metric_count),
            "missing_queue_metric_count": int(missing_queue_metric_count),
            "missing_wait_metric_count": int(missing_wait_metric_count),
            "missing_service_age_count": int(missing_service_age_count),
            "total_queue_raw": float(total_queue),
            "total_wait_raw": float(total_wait),
            "max_service_age_raw": float(max_service_age),
        },
    }


def build_release_blockage_candidate_features(
    *,
    candidate_movement_mask,
    candidate_feature_version: str = FEATURE_QKV8_CANDIDATE_V1,
    movement_lane_ids: list[list[str]] | None = None,
    movement_receiving_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_downstream_blockage_values: list[float] | None = None,
    movement_downstream_relation_available: list[bool] | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    movement_count = max((len(row) for row in relation), default=0)
    resolved_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, movement_count)
    resolved_receiving_lane_ids = _normalize_movement_lane_ids(
        movement_receiving_lane_ids,
        movement_count,
    )
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    blockage_values = [
        _bounded_ratio(_sanitize_metric(value), 1.0)
        for value in list(movement_downstream_blockage_values or [])[:movement_count]
    ]
    blockage_values.extend([0.0] * max(0, movement_count - len(blockage_values)))
    if movement_downstream_relation_available is None:
        relation_available = [bool(values) for values in resolved_receiving_lane_ids]
    else:
        relation_available = [
            bool(value)
            for value in list(movement_downstream_relation_available)[:movement_count]
        ]
        relation_available.extend([False] * max(0, movement_count - len(relation_available)))

    raw_lane_reference_count = sum(
        len(_unique_preserve_order([str(value) for value in lane_ids if str(value)]))
        for lane_ids in resolved_lane_ids
    )
    all_lane_ids = _unique_preserve_order(
        [
            str(lane_id)
            for lane_ids in resolved_lane_ids
            for lane_id in lane_ids
            if str(lane_id)
        ]
    )

    lane_values: dict[str, dict[str, Any]] = {}
    for lane_id in all_lane_ids:
        metrics = dict(metrics_by_lane.get(lane_id, {}) or {})
        demand = max(0.0, _sanitize_metric(metrics.get("vehicle_count", 0.0)))
        waiting = max(0.0, _sanitize_metric(metrics.get("waiting_time_total", 0.0)))
        time_loss_value = 0.0
        time_loss_available = False
        for key in ("time_loss_total", "time_loss", "timeLoss", "accumulated_time_loss"):
            if key in metrics:
                time_loss_value = max(0.0, _sanitize_metric(metrics.get(key)))
                time_loss_available = True
                break
        if not time_loss_available and "mean_speed" in metrics and "speed_limit" in metrics:
            speed_limit = max(0.0, _sanitize_metric(metrics.get("speed_limit")))
            mean_speed = max(0.0, _sanitize_metric(metrics.get("mean_speed")))
            if speed_limit > _EPSILON:
                time_loss_value = demand * _bounded_ratio(
                    max(0.0, speed_limit - mean_speed),
                    speed_limit,
                )
                time_loss_available = True
        delay_value = 0.0
        delay_available = False
        for key in ("delay_total", "delay"):
            if key in metrics:
                delay_value = max(0.0, _sanitize_metric(metrics.get(key)))
                delay_available = True
                break
        lane_values[lane_id] = {
            "demand": float(demand),
            "waiting": float(waiting),
            "time_loss": float(time_loss_value),
            "delay": float(delay_value),
            "time_loss_available": bool(time_loss_available),
            "delay_available": bool(delay_available),
        }

    total_demand = float(sum(values["demand"] for values in lane_values.values()))
    total_waiting = float(sum(values["waiting"] for values in lane_values.values()))
    global_time_loss_available = bool(all_lane_ids) and all(
        bool(lane_values[lane_id]["time_loss_available"])
        for lane_id in all_lane_ids
    )
    global_delay_available = bool(all_lane_ids) and all(
        bool(lane_values[lane_id]["delay_available"])
        for lane_id in all_lane_ids
    )
    total_time_loss = (
        float(sum(values["time_loss"] for values in lane_values.values()))
        if global_time_loss_available
        else 0.0
    )
    total_delay = (
        float(sum(values["delay"] for values in lane_values.values()))
        if global_delay_available
        else 0.0
    )

    normalized_feature_version = validate_candidate_feature_version(candidate_feature_version)
    if normalized_feature_version not in {
        FEATURE_QKV8_CANDIDATE_V1,
        FEATURE_QKV8_CANDIDATE_V2_1,
        FEATURE_QKV8_CANDIDATE_V2_2,
        FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1,
        FEATURE_MASK_ONLY_PHASE_RELATION_V1,
        FEATURE_V82_CURRENT_PHASE_ONLY_V1,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
    }:
        raise ValueError(f"Unsupported qkv8 candidate feature version: {candidate_feature_version!r}.")
    if normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_2:
        feature_schema = list(QKV8_CANDIDATE_V2_2_FEATURE_NAMES)
    elif normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_1:
        feature_schema = list(QKV8_CANDIDATE_V2_1_FEATURE_NAMES)
    else:
        feature_schema = list(QKV8_CANDIDATE_FEATURE_NAMES)
    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_movement_indices = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        ]
        served_lane_ids = _unique_preserve_order(
            [
                str(lane_id)
                for movement_index in served_movement_indices
                for lane_id in resolved_lane_ids[movement_index]
                if str(lane_id)
            ]
        )
        served_demand = float(sum(lane_values[lane_id]["demand"] for lane_id in served_lane_ids))
        served_waiting = float(sum(lane_values[lane_id]["waiting"] for lane_id in served_lane_ids))
        served_time_loss = (
            float(sum(lane_values[lane_id]["time_loss"] for lane_id in served_lane_ids))
            if global_time_loss_available and served_lane_ids
            else 0.0
        )
        served_delay = (
            float(sum(lane_values[lane_id]["delay"] for lane_id in served_lane_ids))
            if global_delay_available and served_lane_ids
            else 0.0
        )

        known_lane_risk: dict[str, float] = {}
        for lane_id in served_lane_ids:
            risks = [
                blockage_values[movement_index]
                for movement_index in served_movement_indices
                if lane_id in resolved_lane_ids[movement_index]
                and bool(relation_available[movement_index])
            ]
            if risks:
                known_lane_risk[lane_id] = float(max(risks))
        known_demand = float(
            sum(lane_values[lane_id]["demand"] for lane_id in known_lane_risk)
        )
        if served_demand > _EPSILON:
            downstream_coverage = _bounded_ratio(known_demand, served_demand)
            blockage_denominator = known_demand
            blocked_demand = float(
                sum(
                    lane_values[lane_id]["demand"] * risk
                    for lane_id, risk in known_lane_risk.items()
                )
            )
        else:
            downstream_coverage = _bounded_ratio(
                float(len(known_lane_risk)),
                float(max(1, len(served_lane_ids))),
            )
            blockage_denominator = float(len(known_lane_risk))
            blocked_demand = float(sum(known_lane_risk.values()))
        blockage_available = bool(known_lane_risk and downstream_coverage > 0.0)
        blockage_risk = (
            _bounded_ratio(blocked_demand, max(_EPSILON, blockage_denominator))
            if blockage_available
            else 0.0
        )

        served_demand_share = _bounded_ratio(served_demand, max(_EPSILON, total_demand))
        served_waiting_share = _bounded_ratio(served_waiting, max(_EPSILON, total_waiting))
        served_time_loss_share = (
            _bounded_ratio(served_time_loss, max(_EPSILON, total_time_loss))
            if global_time_loss_available
            else 0.0
        )
        served_delay_share = (
            _bounded_ratio(served_delay, max(_EPSILON, total_delay))
            if global_delay_available
            else 0.0
        )
        available_burdens = [served_demand_share, served_waiting_share]
        if global_time_loss_available:
            available_burdens.append(served_time_loss_share)
        if global_delay_available:
            available_burdens.append(served_delay_share)
        mean_burden = float(sum(available_burdens) / max(1, len(available_burdens)))
        release_potential = _bounded_ratio(
            mean_burden * max(0.0, 1.0 - blockage_risk) * downstream_coverage,
            1.0,
        )
        row = [
            served_demand_share,
            served_waiting_share,
            served_time_loss_share,
            served_delay_share,
            blockage_risk,
            release_potential,
            blockage_risk,
            1.0 if global_time_loss_available else 0.0,
            1.0 if global_delay_available else 0.0,
            downstream_coverage,
        ]
        feature_rows.append(
            [_finite_float(_bounded_ratio(value, 1.0)) for value in row]
        )
        missing_relation_count = sum(
            1
            for movement_index in served_movement_indices
            if not bool(relation_available[movement_index])
        )
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_indices": [int(value) for value in served_movement_indices],
                "served_lane_ids": list(served_lane_ids),
                "served_unique_lane_count": int(len(served_lane_ids)),
                "served_demand_raw": float(served_demand),
                "served_waiting_raw": float(served_waiting),
                "served_time_loss_raw": float(served_time_loss),
                "served_delay_raw": float(served_delay),
                "candidate_blockage_available": bool(blockage_available),
                "known_downstream_lane_count": int(len(known_lane_risk)),
                "missing_downstream_relation_count": int(missing_relation_count),
                "candidate_quality_score": float(release_potential - blockage_risk),
            }
        )

    return {
        "features": feature_rows,
        "feature_schema": list(RELEASE_BLOCKAGE_FEATURE_NAMES),
        "phase_debug": phase_debug,
        "diagnostics": {
            "candidate_feature_version": str(candidate_feature_version),
            "candidate_count": int(len(feature_rows)),
            "movement_count": int(movement_count),
            "raw_lane_reference_count": int(raw_lane_reference_count),
            "unique_lane_count": int(len(all_lane_ids)),
            "duplicate_lane_reference_count": int(max(0, raw_lane_reference_count - len(all_lane_ids))),
            "missing_downstream_relation_movement_count": int(
                sum(1 for value in relation_available if not bool(value))
            ),
            "time_loss_available": bool(global_time_loss_available),
            "delay_available": bool(global_delay_available),
            "total_demand_raw": float(total_demand),
            "total_waiting_raw": float(total_waiting),
            "total_time_loss_raw": float(total_time_loss),
            "total_delay_raw": float(total_delay),
        },
    }


def build_v23_queue_wait_only_candidate_features(
    *,
    candidate_movement_mask,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    movement_count = max((len(row) for row in relation), default=0)
    resolved_movement_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, movement_count)
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }

    movement_rows: list[dict[str, float]] = []
    for movement_index in range(movement_count):
        lane_ids = resolved_movement_lane_ids[movement_index]
        queue_sum = 0.0
        wait_sum = 0.0
        active = False
        for lane_id in lane_ids:
            lane_metrics = metrics_by_lane.get(str(lane_id), {})
            queue_value, _queue_ok = _extract_first_metric(
                lane_metrics,
                ("queue_length_meters", "queue_length", "queue", "vehicle_count", "halt_count"),
            )
            wait_value, _wait_ok = _extract_first_metric(
                lane_metrics,
                ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
            )
            queue_sum += float(queue_value)
            wait_sum += float(wait_value)
        if queue_sum > _EPSILON or wait_sum > _EPSILON:
            active = True
        movement_rows.append(
            {
                "queue": float(queue_sum),
                "wait": float(wait_sum),
                "active": 1.0 if active else 0.0,
            }
        )

    total_queue = float(sum(row["queue"] for row in movement_rows))
    total_wait = float(sum(row["wait"] for row in movement_rows))
    active_queue_total = float(
        sum(row["queue"] for row in movement_rows if row["active"] > 0.0)
    )

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        ]
        served_set = set(served_indices)
        unserved_indices = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index not in served_set
        ]
        served_queue = float(sum(movement_rows[index]["queue"] for index in served_indices))
        served_wait = float(sum(movement_rows[index]["wait"] for index in served_indices))
        unserved_active_queue = float(
            sum(
                movement_rows[index]["queue"]
                for index in unserved_indices
                if movement_rows[index]["active"] > 0.0
            )
        )
        unserved_wait = float(sum(movement_rows[index]["wait"] for index in unserved_indices))
        row = [
            _bounded_ratio(served_queue, max(1.0, total_queue)),
            _bounded_ratio(served_wait, max(1.0, total_wait)),
            _bounded_ratio(unserved_active_queue, max(1.0, active_queue_total)),
            _bounded_ratio(unserved_wait, max(1.0, total_wait)),
        ]
        feature_rows.append([_finite_float(_bounded_ratio(value, 1.0)) for value in row])
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_indices": [int(index) for index in served_indices],
                "unserved_movement_indices": [int(index) for index in unserved_indices],
                "served_queue_raw": float(served_queue),
                "served_wait_raw": float(served_wait),
                "unserved_active_queue_raw": float(unserved_active_queue),
                "unserved_wait_raw": float(unserved_wait),
            }
        )

    return {
        "features": feature_rows,
        "feature_schema": list(V23_QUEUE_WAIT_ONLY_FEATURE_NAMES),
        "phase_debug": phase_debug,
        "diagnostics": {
            "candidate_count": int(len(feature_rows)),
            "movement_count": int(movement_count),
            "total_queue_raw": float(total_queue),
            "total_wait_raw": float(total_wait),
            "active_queue_total_raw": float(active_queue_total),
        },
    }


def build_v23_downstream_only_candidate_features(
    *,
    candidate_movement_mask,
    movement_tokens,
    movement_token_mask=None,
) -> dict[str, Any]:
    compact = build_downstream_compact_candidate_features(
        candidate_movement_mask=candidate_movement_mask,
        movement_tokens=movement_tokens,
        movement_token_mask=movement_token_mask,
    )
    schema = list(compact.get("feature_schema", []))
    feature_rows = [list(row or []) for row in list(compact.get("features", []))]
    blocked_index = schema.index("served_blocked_demand_ratio")
    availability_values = [
        1.0
        if (
            len(dict(row or {}).get("served_movement_indices", []))
            if isinstance(row, dict)
            else True
        )
        else 0.0
        for row in list(compact.get("phase_debug", []))
    ]
    selected_rows = []
    for candidate_index, row in enumerate(feature_rows):
        selected_rows.append(
            [
                _finite_float(_bounded_ratio(row[blocked_index], 1.0)),
                float(availability_values[candidate_index]) if candidate_index < len(availability_values) else 0.0,
            ]
        )
    return {
        "features": selected_rows,
        "feature_schema": list(V23_DOWNSTREAM_ONLY_FEATURE_NAMES),
        "phase_debug": list(compact.get("phase_debug", [])),
        "diagnostics": dict(compact.get("diagnostics", {})),
    }


def build_v23_compact_queue_wait_downstream_candidate_features(
    *,
    candidate_movement_mask,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_tokens=None,
    movement_token_mask=None,
) -> dict[str, Any]:
    queue_wait = build_v23_queue_wait_only_candidate_features(
        candidate_movement_mask=candidate_movement_mask,
        movement_lane_ids=movement_lane_ids,
        lane_metrics_by_id=lane_metrics_by_id,
    )
    downstream = build_v23_downstream_only_candidate_features(
        candidate_movement_mask=candidate_movement_mask,
        movement_tokens=[] if movement_tokens is None else movement_tokens,
        movement_token_mask=movement_token_mask,
    )
    q_schema = list(queue_wait.get("feature_schema", []))
    d_schema = list(downstream.get("feature_schema", []))
    q_rows = [list(row or []) for row in list(queue_wait.get("features", []))]
    d_rows = [list(row or []) for row in list(downstream.get("features", []))]

    merged_rows: list[list[float]] = []
    for candidate_index in range(max(len(q_rows), len(d_rows))):
        q_row = q_rows[candidate_index] if candidate_index < len(q_rows) else [0.0] * len(q_schema)
        d_row = d_rows[candidate_index] if candidate_index < len(d_rows) else [0.0] * len(d_schema)
        merged_rows.append(
            [
                float(q_row[q_schema.index("served_queue_share")]),
                float(q_row[q_schema.index("served_waiting_burden_share")]),
                float(d_row[d_schema.index("served_blocked_demand_ratio")]),
                float(d_row[d_schema.index("downstream_available_ratio")]),
            ]
        )

    diagnostics = dict(queue_wait.get("diagnostics", {}))
    diagnostics.update(
        {
            "downstream_candidate_count": int(len(d_rows)),
            "downstream_movement_count": int(
                dict(downstream.get("diagnostics", {})).get("movement_count", 0)
            ),
        }
    )
    return {
        "features": merged_rows,
        "feature_schema": list(V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_FEATURE_NAMES),
        "phase_debug": list(queue_wait.get("phase_debug", [])),
        "diagnostics": diagnostics,
    }


def build_v79_queue_wait_downstream_candidate_features(
    *,
    candidate_movement_mask,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_tokens=None,
    movement_token_mask=None,
    movement_token_field_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    queue_wait = build_v23_queue_wait_only_candidate_features(
        candidate_movement_mask=candidate_movement_mask,
        movement_lane_ids=movement_lane_ids,
        lane_metrics_by_id=lane_metrics_by_id,
    )
    relation = _coerce_bool_matrix(candidate_movement_mask)
    tokens = _coerce_float_matrix([] if movement_tokens is None else movement_tokens)
    field_names = [str(value) for value in list(movement_token_field_names or [])]
    token_count = max((len(row) for row in relation), default=len(tokens))
    token_mask = _normalize_token_mask(movement_token_mask, token_count)
    field_count = len(field_names)
    while len(tokens) < token_count:
        tokens.append([0.0] * field_count)
    tokens = [_pad_or_trim_float_row(row, field_count) for row in tokens[:token_count]]

    required_fields = {
        "in_queue_load",
        "in_wait_urgency",
        "in_arrival_load",
        "downstream_receiving_capacity",
        "downstream_blocked_release_risk",
    }
    missing_fields = sorted(required_fields.difference(field_names))
    if missing_fields:
        raise ValueError(
            "v79 downstream candidate features require named core8 movement fields; "
            f"missing {missing_fields}."
        )
    field_index = {name: index for index, name in enumerate(field_names)}

    downstream_rows: list[list[float]] = []
    downstream_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            movement_index
            for movement_index in range(token_count)
            if movement_index < len(relation_row)
            and bool(relation_row[movement_index])
            and bool(token_mask[movement_index])
        ]
        demand_weights = [
            max(
                0.0,
                float(tokens[index][field_index["in_queue_load"]])
                + float(tokens[index][field_index["in_wait_urgency"]])
                + float(tokens[index][field_index["in_arrival_load"]]),
            )
            for index in served_indices
        ]
        total_weight = float(sum(demand_weights))
        if served_indices and total_weight <= _EPSILON:
            demand_weights = [1.0] * len(served_indices)
            total_weight = float(len(served_indices))
        blocked_ratio = _bounded_ratio(
            sum(
                weight
                * float(tokens[index][field_index["downstream_blocked_release_risk"]])
                for index, weight in zip(served_indices, demand_weights)
            ),
            max(_EPSILON, total_weight),
        )
        available_ratio = _bounded_ratio(
            sum(
                weight
                * float(tokens[index][field_index["downstream_receiving_capacity"]])
                for index, weight in zip(served_indices, demand_weights)
            ),
            max(_EPSILON, total_weight),
        )
        downstream_rows.append(
            [
                _finite_float(blocked_ratio),
                _finite_float(available_ratio),
            ]
        )
        downstream_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_indices": [int(index) for index in served_indices],
                "served_demand_weight": float(total_weight),
                "served_blocked_demand_ratio": float(blocked_ratio),
                "downstream_available_ratio": float(available_ratio),
            }
        )

    q_rows = [list(row or []) for row in list(queue_wait.get("features", []))]
    merged_rows: list[list[float]] = []
    for candidate_index in range(max(len(q_rows), len(downstream_rows))):
        q_row = q_rows[candidate_index] if candidate_index < len(q_rows) else [0.0] * 4
        d_row = downstream_rows[candidate_index] if candidate_index < len(downstream_rows) else [0.0] * 2
        merged_rows.append([float(value) for value in q_row + d_row])

    diagnostics = dict(queue_wait.get("diagnostics", {}))
    diagnostics.update(
        {
            "movement_token_field_names": list(field_names),
            "downstream_candidate_count": int(len(downstream_rows)),
            "downstream_valid_movement_count": int(sum(bool(value) for value in token_mask)),
        }
    )
    return {
        "features": merged_rows,
        "feature_schema": list(V79_QUEUE_WAIT_DOWNSTREAM_FEATURE_NAMES),
        "phase_debug": downstream_debug,
        "diagnostics": diagnostics,
    }


def _lane_group_id(lane_id: Any) -> str:
    text = str(lane_id or "").strip()
    if not text:
        return ""
    if text.startswith(":"):
        text = text[1:]
    head, separator, tail = text.rpartition("_")
    if separator and head and tail.isdigit():
        return head
    return text


def _movement_lane_groups(lane_ids: list[str]) -> list[str]:
    return _unique_preserve_order(
        [
            group_id
            for group_id in (_lane_group_id(lane_id) for lane_id in list(lane_ids or []))
            if group_id
        ]
    )


def build_phase_movement_structural_candidate_features(
    *,
    candidate_movement_mask,
    movement_lane_ids: list[list[str]] | None = None,
    movement_receiving_lane_ids: list[list[str]] | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    movement_count = max((len(row) for row in relation), default=0)
    resolved_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, movement_count)
    resolved_receiving_lane_ids = _normalize_movement_lane_ids(
        movement_receiving_lane_ids,
        movement_count,
    )
    incoming_groups_by_movement = [
        _movement_lane_groups(lane_ids) for lane_ids in resolved_lane_ids
    ]
    outgoing_groups_by_movement = [
        _movement_lane_groups(lane_ids) for lane_ids in resolved_receiving_lane_ids
    ]
    all_incoming_groups = _unique_preserve_order(
        [group for groups in incoming_groups_by_movement for group in groups]
    )
    all_outgoing_groups = _unique_preserve_order(
        [group for groups in outgoing_groups_by_movement for group in groups]
    )

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        ]
        served_incoming_groups = _unique_preserve_order(
            [
                group
                for movement_index in served_indices
                for group in incoming_groups_by_movement[movement_index]
            ]
        )
        served_outgoing_groups = _unique_preserve_order(
            [
                group
                for movement_index in served_indices
                for group in outgoing_groups_by_movement[movement_index]
            ]
        )
        row = [
            _bounded_ratio(float(len(served_indices)), float(max(1, movement_count))),
            _bounded_ratio(float(len(served_incoming_groups)), float(max(1, len(all_incoming_groups)))),
            _bounded_ratio(float(len(served_outgoing_groups)), float(max(1, len(all_outgoing_groups)))),
        ]
        feature_row = [_finite_float(value) for value in row]
        feature_rows.append(feature_row)
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_indices": [int(index) for index in served_indices],
                "served_movement_count": int(len(served_indices)),
                "movement_count": int(movement_count),
                "served_incoming_groups": list(served_incoming_groups),
                "served_outgoing_groups": list(served_outgoing_groups),
                "incoming_group_count": int(len(all_incoming_groups)),
                "outgoing_group_count": int(len(all_outgoing_groups)),
                **{
                    name: float(feature_row[index])
                    for index, name in enumerate(PHASE_MOVEMENT_STRUCTURAL_V1_FEATURE_NAMES)
                },
            }
        )

    return {
        "features": feature_rows,
        "feature_schema": list(PHASE_MOVEMENT_STRUCTURAL_V1_FEATURE_NAMES),
        "phase_debug": phase_debug,
        "diagnostics": {
            "candidate_feature_version": FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1,
            "candidate_count": int(len(feature_rows)),
            "movement_count": int(movement_count),
            "incoming_group_count": int(len(all_incoming_groups)),
            "outgoing_group_count": int(len(all_outgoing_groups)),
        },
    }


def build_qkv8_candidate_features(
    *,
    candidate_feature_version: str = FEATURE_QKV8_CANDIDATE_V1,
    candidate_movement_mask,
    candidate_phase_ids: list[int] | None = None,
    current_phase_id: int | None = None,
    phase_states_by_id: dict[int, str] | None = None,
    phase_summary_by_id: dict[int, dict[str, Any]] | None = None,
    phase_durations_by_id: dict[int, float] | None = None,
    max_state_len: int = 0,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_downstream_blockage_values: list[float] | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    candidate_count = len(relation)
    movement_count = max((len(row) for row in relation), default=0)
    phase_ids = _normalize_candidate_phase_ids(candidate_phase_ids, candidate_count)
    normalized_feature_version = validate_candidate_feature_version(
        candidate_feature_version
    )
    if normalized_feature_version in {
        FEATURE_MASK_ONLY_PHASE_RELATION_V1,
        FEATURE_V82_CURRENT_PHASE_ONLY_V1,
    }:
        feature_schema = (
            list(V82_CURRENT_PHASE_ONLY_FEATURE_NAMES)
            if normalized_feature_version == FEATURE_V82_CURRENT_PHASE_ONLY_V1
            else list(MASK_ONLY_PHASE_RELATION_FEATURE_NAMES)
        )
        feature_rows: list[list[float]] = []
        phase_debug: list[dict[str, Any]] = []
        for candidate_index, relation_row in enumerate(relation):
            phase_id = int(phase_ids[candidate_index])
            feature_value = (
                1.0
                if normalized_feature_version
                == FEATURE_V82_CURRENT_PHASE_ONLY_V1
                and current_phase_id is not None
                and phase_id == int(current_phase_id)
                else 0.0
            )
            row = [float(feature_value)]
            feature_rows.append(row)
            served_indices = [
                int(index)
                for index, served in enumerate(relation_row)
                if bool(served)
            ]
            phase_debug.append(
                {
                    "candidate_index": int(candidate_index),
                    "phase_id": int(phase_id),
                    "served_movement_indices": served_indices,
                    "fast_path": "fp1_static_relation_v160",
                    str(feature_schema[0]): float(feature_value),
                }
            )
        return {
            "features": feature_rows,
            "feature_schema": feature_schema,
            "phase_debug": phase_debug,
            "diagnostics": {
                "candidate_count": int(candidate_count),
                "movement_count": int(movement_count),
                "total_queue_raw": 0.0,
                "total_wait_raw": 0.0,
                "fast_path": "fp1_static_relation_v160",
            },
        }
    normalized_phase_states = {
        int(phase_id): str(phase_state or "")
        for phase_id, phase_state in dict(phase_states_by_id or {}).items()
    }
    summaries = {
        int(phase_id): dict(summary or {})
        for phase_id, summary in dict(phase_summary_by_id or {}).items()
    }
    durations = {
        int(phase_id): _sanitize_metric(duration)
        for phase_id, duration in dict(phase_durations_by_id or {}).items()
    }
    resolved_movement_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, movement_count)
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    movement_rows: list[dict[str, float]] = []
    for movement_index in range(movement_count):
        queue_sum = 0.0
        wait_sum = 0.0
        for lane_id in resolved_movement_lane_ids[movement_index]:
            lane_metrics = metrics_by_lane.get(str(lane_id), {})
            queue_value, _queue_ok = _extract_first_metric(
                lane_metrics,
                ("queue_length_meters", "queue_length", "queue", "vehicle_count", "halt_count"),
            )
            wait_value, _wait_ok = _extract_first_metric(
                lane_metrics,
                ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
            )
            queue_sum += float(queue_value)
            wait_sum += float(wait_value)
        movement_rows.append({"queue": float(queue_sum), "wait": float(wait_sum)})

    total_queue = float(sum(row["queue"] for row in movement_rows))
    total_wait = float(sum(row["wait"] for row in movement_rows))
    downstream_values = [
        _bounded_ratio(
            float(movement_downstream_blockage_values[index])
            if movement_downstream_blockage_values is not None and index < len(movement_downstream_blockage_values)
            else 0.0,
            1.0,
        )
        for index in range(movement_count)
    ]
    normalized_feature_version = validate_candidate_feature_version(candidate_feature_version)
    qkv8_supported_versions = {
        FEATURE_QKV8_CANDIDATE_V1,
        FEATURE_QKV8_CANDIDATE_V2_1,
        FEATURE_QKV8_CANDIDATE_V2_2,
        FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1,
        FEATURE_MASK_ONLY_PHASE_RELATION_V1,
        FEATURE_V82_CURRENT_PHASE_ONLY_V1,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
    }
    if normalized_feature_version not in qkv8_supported_versions:
        raise ValueError(f"Unsupported qkv8 candidate feature version: {candidate_feature_version!r}.")
    if normalized_feature_version == FEATURE_V82_CURRENT_PHASE_ONLY_V1:
        feature_schema = list(V82_CURRENT_PHASE_ONLY_FEATURE_NAMES)
    elif normalized_feature_version == FEATURE_MASK_ONLY_PHASE_RELATION_V1:
        feature_schema = list(MASK_ONLY_PHASE_RELATION_FEATURE_NAMES)
    elif normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM:
        feature_schema = list(QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM_FEATURE_NAMES)
    elif normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT:
        feature_schema = list(QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_FEATURE_NAMES)
    elif normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_2:
        feature_schema = list(QKV8_CANDIDATE_V2_2_FEATURE_NAMES)
    elif normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_1:
        feature_schema = list(QKV8_CANDIDATE_V2_1_FEATURE_NAMES)
    else:
        feature_schema = list(QKV8_CANDIDATE_FEATURE_NAMES)

    movement_pressure_scores = [
        0.5 * _bounded_ratio(row["queue"], max(1.0, total_queue))
        + 0.5 * _bounded_ratio(row["wait"], max(1.0, total_wait))
        for row in movement_rows
    ]
    top_pressure_movement_index = (
        int(max(range(len(movement_pressure_scores)), key=lambda index: movement_pressure_scores[index]))
        if movement_pressure_scores and max(movement_pressure_scores) > _EPSILON
        else -1
    )

    def _candidate_pressure_score(relation_row: list[bool]) -> float:
        served = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        ]
        served_q = float(sum(movement_rows[index]["queue"] for index in served))
        served_w = float(sum(movement_rows[index]["wait"] for index in served))
        return 0.5 * _bounded_ratio(served_q, max(1.0, total_queue)) + 0.5 * _bounded_ratio(served_w, max(1.0, total_wait))

    def _candidate_unserved_pressure_score(relation_row: list[bool]) -> float:
        served = {
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        }
        unserved_q = float(
            sum(movement_rows[index]["queue"] for index in range(movement_count) if index not in served)
        )
        unserved_w = float(
            sum(movement_rows[index]["wait"] for index in range(movement_count) if index not in served)
        )
        return 0.5 * _bounded_ratio(unserved_q, max(1.0, total_queue)) + 0.5 * _bounded_ratio(
            unserved_w,
            max(1.0, total_wait),
        )

    def _candidate_top_pressure_score(relation_row: list[bool]) -> float:
        served_pressure = float(
            sum(
                movement_pressure_scores[index]
                for index in range(movement_count)
                if index < len(relation_row) and bool(relation_row[index])
            )
        )
        max_pressure = float(max(movement_pressure_scores, default=0.0))
        return _bounded_ratio(served_pressure, max_pressure) if max_pressure > _EPSILON else 0.0

    def _candidate_downstream_risk_score(relation_row: list[bool]) -> float:
        served = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        ]
        if not served:
            return 0.0
        weights = [max(float(movement_pressure_scores[index]), _EPSILON) for index in served]
        weighted_sum = float(sum(downstream_values[index] * weight for index, weight in zip(served, weights)))
        weight_sum = float(sum(weights))
        return _bounded_ratio(weighted_sum, weight_sum)

    def _rank01(values: list[float], value: float) -> float:
        if len(values) <= 1:
            return 1.0
        sorted_values = sorted((float(item) for item in values), reverse=True)
        rank = sorted_values.index(float(value))
        return _bounded_ratio(float(len(sorted_values) - 1 - rank), float(len(sorted_values) - 1))

    candidate_pressure_scores = [_candidate_pressure_score(row) for row in relation]
    candidate_unserved_pressure_scores = [_candidate_unserved_pressure_score(row) for row in relation]
    candidate_top_pressure_scores = [_candidate_top_pressure_score(row) for row in relation]

    current_pressure_score = 0.0
    current_unserved_pressure_score = 0.0
    if current_phase_id is not None:
        for candidate_index, candidate_phase_id in enumerate(phase_ids):
            if int(candidate_phase_id) == int(current_phase_id) and candidate_index < len(relation):
                current_pressure_score = candidate_pressure_scores[candidate_index]
                current_unserved_pressure_score = candidate_unserved_pressure_scores[candidate_index]
                break

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        phase_id = int(phase_ids[candidate_index]) if candidate_index < len(phase_ids) else candidate_index
        phase_state = normalized_phase_states.get(phase_id, "")
        phase_summary = dict(summaries.get(phase_id, {}))
        if not phase_summary:
            num_green = int(sum(signal in GREEN_SIGNALS for signal in phase_state))
            is_steady_green = bool(num_green > 0 and "y" not in phase_state and "Y" not in phase_state)
        else:
            num_green = int(phase_summary.get("num_green", 0))
            is_steady_green = bool(phase_summary.get("is_steady_green", False))
        served_indices = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        ]
        served_queue = float(sum(movement_rows[index]["queue"] for index in served_indices))
        served_wait = float(sum(movement_rows[index]["wait"] for index in served_indices))
        unserved_indices = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index not in set(served_indices)
        ]
        unserved_queue = float(sum(movement_rows[index]["queue"] for index in unserved_indices))
        unserved_wait = float(sum(movement_rows[index]["wait"] for index in unserved_indices))
        served_queue_share = _bounded_ratio(served_queue, max(1.0, total_queue))
        served_wait_share = _bounded_ratio(served_wait, max(1.0, total_wait))
        unserved_queue_share = _bounded_ratio(unserved_queue, max(1.0, total_queue))
        unserved_wait_share = _bounded_ratio(unserved_wait, max(1.0, total_wait))
        candidate_pressure_score_debug = 0.5 * served_queue_share + 0.5 * served_wait_share
        candidate_unserved_pressure_score_debug = 0.5 * unserved_queue_share + 0.5 * unserved_wait_share
        candidate_top_pressure_score_debug = (
            candidate_top_pressure_scores[candidate_index]
            if candidate_index < len(candidate_top_pressure_scores)
            else 0.0
        )
        candidate_top_pressure_max_debug = float(max(movement_pressure_scores, default=0.0))
        served_downstream_values = [float(downstream_values[index]) for index in served_indices]
        served_movement_pressure_scores = [float(movement_pressure_scores[index]) for index in served_indices]
        downstream_weights = [max(float(value), _EPSILON) for value in served_movement_pressure_scores]
        downstream_weight_sum = float(sum(downstream_weights))
        downstream_weighted_risk_sum = float(
            sum(value * weight for value, weight in zip(served_downstream_values, downstream_weights))
        )
        downstream_risk_score_raw = (
            _bounded_ratio(downstream_weighted_risk_sum, downstream_weight_sum)
            if downstream_weight_sum > _EPSILON
            else 0.0
        )
        release_pressure_delta_debug = float(candidate_pressure_score_debug - current_pressure_score)
        unserved_reduction_delta_debug = float(
            current_unserved_pressure_score - candidate_unserved_pressure_score_debug
        )
        served_top_pressure_movement_debug = 1.0 if top_pressure_movement_index in set(served_indices) else 0.0
        valid_movement_count = max(1, movement_count)
        green_reference = max(1, int(max_state_len), len(phase_state), movement_count)
        if normalized_feature_version == FEATURE_V82_CURRENT_PHASE_ONLY_V1:
            row = [
                1.0
                if current_phase_id is not None and phase_id == int(current_phase_id)
                else 0.0
            ]
        elif normalized_feature_version == FEATURE_MASK_ONLY_PHASE_RELATION_V1:
            row = [0.0]
        elif normalized_feature_version in {
            FEATURE_QKV8_CANDIDATE_V2_2,
            FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
            FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
        }:
            candidate_pressure_score = candidate_pressure_score_debug
            switch_pressure_gain = 0.5 + 0.5 * (candidate_pressure_score - current_pressure_score)
            row = [
                1.0 if current_phase_id is not None and phase_id == int(current_phase_id) else 0.0,
                _bounded_ratio(durations.get(phase_id, 0.0), 100.0),
                served_queue_share,
                unserved_queue_share,
                served_wait_share,
                unserved_wait_share,
                _bounded_ratio(switch_pressure_gain, 1.0),
                1.0 if top_pressure_movement_index in set(served_indices) else 0.0,
            ]
            if normalized_feature_version in {
                FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
                FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
            }:
                candidate_unserved_pressure_score = candidate_unserved_pressure_score_debug
                candidate_vs_current_release_gain = _bounded_ratio(
                    0.5 + 0.5 * (candidate_pressure_score - current_pressure_score),
                    1.0,
                )
                candidate_vs_current_unserved_reduction = _bounded_ratio(
                    0.5 + 0.5 * (current_unserved_pressure_score - candidate_unserved_pressure_score),
                    1.0,
                )
                release_pressure_rank = _rank01(candidate_pressure_scores, candidate_pressure_score)
                high_unserved_state = _bounded_ratio(current_unserved_pressure_score, 1.0)
                high_unserved_reduction_signal = _bounded_ratio(
                    high_unserved_state * candidate_vs_current_unserved_reduction,
                    1.0,
                )
                top_pressure_movement_score = (
                    candidate_top_pressure_score_debug
                )
                top_pressure_movement_rank = _rank01(candidate_top_pressure_scores, top_pressure_movement_score)
                row.extend(
                    [
                        candidate_vs_current_release_gain,
                        candidate_vs_current_unserved_reduction,
                        release_pressure_rank,
                        high_unserved_state,
                        high_unserved_reduction_signal,
                        top_pressure_movement_score,
                        top_pressure_movement_rank,
                    ]
                )
                if normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM:
                    downstream_risk = _candidate_downstream_risk_score(relation_row)
                    row.extend([downstream_risk, 1.0 - downstream_risk])
        elif normalized_feature_version == FEATURE_QKV8_CANDIDATE_V2_1:
            queue_advantage = 0.5 + 0.5 * (served_queue_share - unserved_queue_share)
            wait_advantage = 0.5 + 0.5 * (served_wait_share - unserved_wait_share)
            pressure_advantage = 0.5 * queue_advantage + 0.5 * wait_advantage
            row = [
                1.0 if current_phase_id is not None and phase_id == int(current_phase_id) else 0.0,
                _bounded_ratio(durations.get(phase_id, 0.0), 100.0),
                _bounded_ratio(float(len(served_indices)), float(valid_movement_count)),
                served_queue_share,
                unserved_queue_share,
                served_wait_share,
                unserved_wait_share,
                _bounded_ratio(pressure_advantage, 1.0),
            ]
        else:
            row = [
                1.0 if current_phase_id is not None and phase_id == int(current_phase_id) else 0.0,
                0.0 if current_phase_id is not None and phase_id == int(current_phase_id) else 1.0,
                1.0 if is_steady_green else 0.0,
                _bounded_ratio(float(num_green), float(green_reference)),
                _bounded_ratio(durations.get(phase_id, 0.0), 100.0),
                _bounded_ratio(float(len(served_indices)), float(valid_movement_count)),
                served_queue_share,
                served_wait_share,
            ]
        feature_row = [_finite_float(_bounded_ratio(value, 1.0)) for value in row]
        feature_rows.append(feature_row)
        row_debug = {name: float(feature_row[index]) for index, name in enumerate(feature_schema)}
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "phase_id": int(phase_id),
                "served_movement_indices": [int(index) for index in served_indices],
                "served_queue_raw": float(served_queue),
                "served_wait_raw": float(served_wait),
                "unserved_queue_raw": float(unserved_queue),
                "unserved_wait_raw": float(unserved_wait),
                "total_queue_raw": float(total_queue),
                "total_wait_raw": float(total_wait),
                "green_reference": int(green_reference),
                "candidate_pressure_score": float(candidate_pressure_score_debug),
                "candidate_unserved_pressure_score": float(candidate_unserved_pressure_score_debug),
                "current_pressure_score": float(current_pressure_score),
                "current_unserved_pressure_score": float(current_unserved_pressure_score),
                "release_pressure_delta": float(release_pressure_delta_debug),
                "unserved_reduction_delta": float(unserved_reduction_delta_debug),
                "movement_pressure_scores": [float(value) for value in movement_pressure_scores],
                "top_pressure_movement_index": int(top_pressure_movement_index),
                "candidate_top_pressure_score": float(candidate_top_pressure_score_debug),
                "candidate_top_pressure_max": float(candidate_top_pressure_max_debug),
                "served_top_pressure_movement": float(served_top_pressure_movement_debug),
                "served_movement_count_norm": _bounded_ratio(float(len(served_indices)), float(valid_movement_count)),
                "served_incoming_group_count_norm": _bounded_ratio(float(len(served_indices)), float(valid_movement_count)),
                "served_outgoing_group_count_norm": _bounded_ratio(float(len(served_indices)), float(valid_movement_count)),
                "downstream_values": [float(value) for value in downstream_values],
                "served_downstream_values": [float(value) for value in served_downstream_values],
                "served_movement_pressure_scores": [float(value) for value in served_movement_pressure_scores],
                "downstream_weight_sum": float(downstream_weight_sum),
                "downstream_weighted_risk_sum": float(downstream_weighted_risk_sum),
                "downstream_risk_score_raw": float(downstream_risk_score_raw),
                **row_debug,
            }
        )
    return {
        "features": feature_rows,
        "feature_schema": list(feature_schema),
        "phase_debug": phase_debug,
        "diagnostics": {
            "candidate_count": int(candidate_count),
            "movement_count": int(movement_count),
            "total_queue_raw": float(total_queue),
            "total_wait_raw": float(total_wait),
        },
    }


def build_downstream_compact_candidate_features(
    *,
    candidate_movement_mask,
    movement_tokens,
    movement_token_mask=None,
    current_phase_id: int | None = None,
    candidate_phase_ids: list[int] | None = None,
    phase_states_by_id: dict[int, str] | None = None,
    phase_durations_by_id: dict[int, float] | None = None,
    phase_min_durations_by_id: dict[int, float] | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    tokens = _coerce_float_matrix(movement_tokens)
    candidate_count = len(relation)
    token_count = max((len(row) for row in relation), default=len(tokens))
    token_mask = _normalize_token_mask(movement_token_mask, token_count)
    while len(tokens) < token_count:
        tokens.append([0.0] * 5)
    tokens = [(_pad_or_trim_float_row(row, 5)) for row in tokens[:token_count]]
    phase_ids = _normalize_candidate_phase_ids(candidate_phase_ids, candidate_count)
    phase_states = {int(k): str(v or "") for k, v in dict(phase_states_by_id or {}).items()}
    phase_durations = {
        int(k): _sanitize_metric(v)
        for k, v in dict(phase_durations_by_id or {}).items()
    }
    phase_min_durations = {
        int(k): _sanitize_metric(v)
        for k, v in dict(phase_min_durations_by_id or {}).items()
    }
    current_phase_state = phase_states.get(int(current_phase_id), "") if current_phase_id is not None else ""
    valid_movement_count = max(1, sum(1 for value in token_mask if bool(value)))
    demand_weights = [
        _bounded_ratio(float(row[0]) + float(row[1]), 2.0) if bool(token_mask[index]) else 0.0
        for index, row in enumerate(tokens)
    ]
    wait_weights = [
        _bounded_ratio(float(row[2]), 1.0) if bool(token_mask[index]) else 0.0
        for index, row in enumerate(tokens)
    ]
    blockage_values = [
        _bounded_ratio(float(row[3]), 1.0) if bool(token_mask[index]) else 0.0
        for index, row in enumerate(tokens)
    ]
    total_demand = float(sum(demand_weights))
    total_wait = float(sum(wait_weights))

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            token_index
            for token_index in range(token_count)
            if token_index < len(relation_row)
            and bool(relation_row[token_index])
            and bool(token_mask[token_index])
        ]
        served_count = len(served_indices)
        served_demand = float(sum(demand_weights[index] for index in served_indices))
        served_wait = float(sum(wait_weights[index] for index in served_indices))
        blocked_demand = float(
            sum(demand_weights[index] * blockage_values[index] for index in served_indices)
        )
        phase_id = phase_ids[candidate_index] if candidate_index < len(phase_ids) else candidate_index
        phase_state = phase_states.get(int(phase_id), "")
        transition_cost_norm = _estimate_transition_cost_norm(
            current_phase_id=current_phase_id,
            current_phase_state=current_phase_state,
            candidate_phase_id=phase_id,
            candidate_phase_state=phase_state,
            phase_durations_by_id=phase_durations,
            phase_min_durations_by_id=phase_min_durations,
        )
        served_movement_share = _bounded_ratio(float(served_count), float(valid_movement_count))
        served_demand_share = _bounded_ratio(served_demand, max(_EPSILON, total_demand))
        served_wait_share = _bounded_ratio(served_wait, max(_EPSILON, total_wait))
        served_blocked_ratio = _bounded_ratio(blocked_demand, max(_EPSILON, served_demand))
        row = [
            transition_cost_norm,
            served_movement_share,
            served_demand_share,
            served_wait_share,
            served_blocked_ratio,
        ]
        feature_rows.append([_finite_float(_bounded_ratio(value, 1.0)) for value in row])
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "phase_id": int(phase_id),
                "transition_cost_norm": float(transition_cost_norm),
                "served_movement_share": float(served_movement_share),
                "served_demand_share": float(served_demand_share),
                "served_waiting_burden_share": float(served_wait_share),
                "served_blocked_demand_ratio": float(served_blocked_ratio),
                "served_movement_indices": [int(index) for index in served_indices],
                "served_demand_weight": float(served_demand),
                "served_wait_weight": float(served_wait),
                "served_blocked_demand_weight": float(blocked_demand),
            }
        )

    return {
        "features": feature_rows,
        "feature_schema": list(DOWNSTREAM_COMPACT_CANDIDATE_FEATURE_NAMES),
        "query_feature_names": list(DOWNSTREAM_COMPACT_QUERY_FEATURE_NAMES),
        "post_attention_feature_names": list(DOWNSTREAM_COMPACT_POST_ATTENTION_FEATURE_NAMES),
        "phase_debug": phase_debug,
        "diagnostics": {
            "movement_count": int(token_count),
            "candidate_count": int(candidate_count),
            "valid_movement_count": int(sum(1 for value in token_mask if bool(value))),
            "total_demand_weight": float(total_demand),
            "total_wait_weight": float(total_wait),
        },
    }


def build_movement_additive_candidate_features(
    *,
    candidate_movement_mask,
    movement_ids: list[str] | None = None,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_service_age_by_id: dict[str, float] | None = None,
    movement_feature_group: str | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    token_count = max((len(row) for row in relation), default=0)
    resolved_group = normalize_movement_feature_group(movement_feature_group)
    resolved_movement_ids = _normalize_movement_ids(movement_ids, token_count)
    resolved_movement_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, token_count)
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    service_age_by_id = {
        str(movement_id): _sanitize_metric(age)
        for movement_id, age in dict(movement_service_age_by_id or {}).items()
        if str(movement_id)
    }

    movement_rows: list[dict[str, float]] = []
    missing_lane_metric_count = 0
    missing_queue_metric_count = 0
    missing_wait_metric_count = 0
    missing_service_age_count = 0
    for token_index in range(token_count):
        movement_id = resolved_movement_ids[token_index]
        lane_ids = resolved_movement_lane_ids[token_index]
        if not lane_ids:
            missing_lane_metric_count += 1
        queue_sum = 0.0
        wait_sum = 0.0
        for lane_id in lane_ids:
            lane_metrics = metrics_by_lane.get(str(lane_id))
            if lane_metrics is None:
                missing_lane_metric_count += 1
                missing_queue_metric_count += 1
                missing_wait_metric_count += 1
                continue
            queue_value, queue_available = _extract_first_metric(
                lane_metrics,
                ("queue_length_meters", "queue_length", "queue", "vehicle_count", "halt_count"),
            )
            wait_value, wait_available = _extract_first_metric(
                lane_metrics,
                ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
            )
            if not queue_available:
                missing_queue_metric_count += 1
            if not wait_available:
                missing_wait_metric_count += 1
            queue_sum += queue_value
            wait_sum += wait_value
        if movement_id not in service_age_by_id:
            missing_service_age_count += 1
        movement_rows.append(
            {
                "queue": float(queue_sum),
                "wait": float(wait_sum),
                "service_age": float(service_age_by_id.get(movement_id, 0.0)),
            }
        )

    total_queue = float(sum(row["queue"] for row in movement_rows))
    total_wait = float(sum(row["wait"] for row in movement_rows))
    max_service_age = float(max([row["service_age"] for row in movement_rows], default=0.0))
    service_age_scale = float(max(1.0, max_service_age))
    selected_feature_names = list(MOVEMENT_ADDITIVE_GROUP_FEATURES[resolved_group])

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            token_index
            for token_index in range(token_count)
            if token_index < len(relation_row) and bool(relation_row[token_index])
        ]
        served_index_set = set(served_indices)
        unserved_indices = [
            token_index for token_index in range(token_count) if token_index not in served_index_set
        ]
        served_queue_raw = float(sum(movement_rows[index]["queue"] for index in served_indices))
        unserved_queue_raw = float(sum(movement_rows[index]["queue"] for index in unserved_indices))
        served_wait_raw = float(sum(movement_rows[index]["wait"] for index in served_indices))
        unserved_wait_raw = float(sum(movement_rows[index]["wait"] for index in unserved_indices))
        served_ages = [movement_rows[index]["service_age"] for index in served_indices]
        unserved_ages = [movement_rows[index]["service_age"] for index in unserved_indices]
        max_served_age_raw = float(max(served_ages, default=0.0))
        max_unserved_age_raw = float(max(unserved_ages, default=0.0))
        mean_unserved_age_raw = float(sum(unserved_ages) / len(unserved_ages)) if unserved_ages else 0.0
        max_unserved_age_feature = _bounded_ratio(max_unserved_age_raw, service_age_scale)
        mean_unserved_age_feature = _bounded_ratio(mean_unserved_age_raw, service_age_scale)
        service_age_gap_feature = _bounded_ratio(
            max(0.0, max_unserved_age_raw - max_served_age_raw),
            service_age_scale,
        )
        queue_coverage_ratio = _bounded_ratio(
            served_queue_raw,
            max(1.0, served_queue_raw + unserved_queue_raw),
        )
        wait_coverage_ratio = _bounded_ratio(
            served_wait_raw,
            max(1.0, served_wait_raw + unserved_wait_raw),
        )
        unserved_queue_share = _bounded_ratio(unserved_queue_raw, max(1.0, total_queue))
        unserved_wait_share = _bounded_ratio(unserved_wait_raw, max(1.0, total_wait))
        starvation_pressure = _bounded_ratio(
            max_unserved_age_feature + unserved_queue_share + unserved_wait_share,
            3.0,
        )
        high_starvation_flag = 1.0 if starvation_pressure >= 0.5 else 0.0
        values_by_name = {
            "candidate_max_unserved_service_age_norm": max_unserved_age_feature,
            "candidate_mean_unserved_service_age_norm": mean_unserved_age_feature,
            "candidate_service_age_gap_norm": service_age_gap_feature,
            "candidate_queue_coverage_ratio": queue_coverage_ratio,
            "candidate_wait_coverage_ratio": wait_coverage_ratio,
            "candidate_unserved_queue_share": unserved_queue_share,
            "candidate_unserved_wait_share": unserved_wait_share,
            "candidate_starvation_pressure": starvation_pressure,
            "candidate_high_starvation_flag": high_starvation_flag,
        }
        feature_rows.append([_finite_float(values_by_name[name]) for name in selected_feature_names])
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_ids": [resolved_movement_ids[index] for index in served_indices],
                "unserved_movement_ids": [resolved_movement_ids[index] for index in unserved_indices],
                "served_queue_sum_raw": float(served_queue_raw),
                "unserved_queue_sum_raw": float(unserved_queue_raw),
                "served_wait_sum_raw": float(served_wait_raw),
                "unserved_wait_sum_raw": float(unserved_wait_raw),
                "max_served_service_age_raw": float(max_served_age_raw),
                "max_unserved_service_age_raw": float(max_unserved_age_raw),
            }
        )

    return {
        "features": feature_rows,
        "feature_schema": selected_feature_names,
        "phase_debug": phase_debug,
        "diagnostics": {
            "movement_feature_group": str(resolved_group),
            "movement_count": int(token_count),
            "candidate_count": int(len(feature_rows)),
            "missing_lane_metric_count": int(missing_lane_metric_count),
            "missing_queue_metric_count": int(missing_queue_metric_count),
            "missing_wait_metric_count": int(missing_wait_metric_count),
            "missing_service_age_count": int(missing_service_age_count),
            "total_queue_raw": float(total_queue),
            "total_wait_raw": float(total_wait),
            "max_service_age_raw": float(max_service_age),
        },
    }


def build_active_demand_starvation_candidate_features(
    *,
    candidate_movement_mask,
    movement_ids: list[str] | None = None,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_service_age_by_id: dict[str, float] | None = None,
    recently_active_movement_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    recent_activity_window: int | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    token_count = max((len(row) for row in relation), default=0)
    resolved_movement_ids = _normalize_movement_ids(movement_ids, token_count)
    resolved_movement_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, token_count)
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    service_age_by_id = {
        str(movement_id): _sanitize_metric(age)
        for movement_id, age in dict(movement_service_age_by_id or {}).items()
        if str(movement_id)
    }
    recent_active_set = {
        str(movement_id)
        for movement_id in (recently_active_movement_ids or [])
        if str(movement_id)
    }
    resolved_recent_activity_window = max(0, int(recent_activity_window or 0))

    movement_rows: list[dict[str, Any]] = []
    missing_lane_metric_count = 0
    missing_queue_metric_count = 0
    missing_halt_metric_count = 0
    missing_wait_metric_count = 0
    missing_service_age_count = 0
    for token_index in range(token_count):
        movement_id = resolved_movement_ids[token_index]
        lane_ids = resolved_movement_lane_ids[token_index]
        if not lane_ids:
            missing_lane_metric_count += 1
        queue_sum = 0.0
        halt_sum = 0.0
        wait_sum = 0.0
        for lane_id in lane_ids:
            lane_metrics = metrics_by_lane.get(str(lane_id))
            if lane_metrics is None:
                missing_lane_metric_count += 1
                missing_queue_metric_count += 1
                missing_halt_metric_count += 1
                missing_wait_metric_count += 1
                continue
            queue_value, queue_available = _extract_first_metric(
                lane_metrics,
                ("queue_length_meters", "queue_length", "queue", "vehicle_count"),
            )
            halt_value, halt_available = _extract_first_metric(
                lane_metrics,
                ("halt_count", "halting_number", "halting_count", "halting_vehicle_count"),
            )
            wait_value, wait_available = _extract_first_metric(
                lane_metrics,
                ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
            )
            if not (queue_available or halt_available):
                missing_queue_metric_count += 1
            if not halt_available:
                missing_halt_metric_count += 1
            if not wait_available:
                missing_wait_metric_count += 1
            queue_sum += queue_value
            halt_sum += halt_value
            wait_sum += wait_value
        if movement_id not in service_age_by_id:
            missing_service_age_count += 1
        demand_sum = float(queue_sum + halt_sum + wait_sum)
        current_active = bool(queue_sum > 0.0 or halt_sum > 0.0 or wait_sum > 0.0)
        recently_active = bool(movement_id in recent_active_set)
        movement_rows.append(
            {
                "movement_id": str(movement_id),
                "queue": float(queue_sum),
                "halt": float(halt_sum),
                "wait": float(wait_sum),
                "demand": demand_sum,
                "service_age": float(service_age_by_id.get(movement_id, 0.0)),
                "active": bool(current_active or recently_active),
                "current_active": bool(current_active),
                "recently_active": bool(recently_active),
            }
        )

    active_indices = [index for index, row in enumerate(movement_rows) if bool(row["active"])]
    active_index_set = set(active_indices)
    inactive_indices = [index for index in range(token_count) if index not in active_index_set]
    recent_activity_enabled = bool(recent_active_set or resolved_recent_activity_window > 0)
    all_max_service_age = float(max([float(row["service_age"]) for row in movement_rows], default=0.0))
    active_max_service_age = float(max([float(movement_rows[index]["service_age"]) for index in active_indices], default=0.0))
    active_service_age_scale = float(max(1.0, active_max_service_age))
    active_total_demand = float(sum(float(movement_rows[index]["demand"]) for index in active_indices))

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            token_index
            for token_index in range(token_count)
            if token_index < len(relation_row) and bool(relation_row[token_index])
        ]
        served_index_set = set(served_indices)
        unserved_indices = [token_index for token_index in range(token_count) if token_index not in served_index_set]
        active_served_indices = [index for index in served_indices if bool(movement_rows[index]["active"])]
        active_unserved_indices = [index for index in unserved_indices if bool(movement_rows[index]["active"])]

        active_unserved_ages = [float(movement_rows[index]["service_age"]) for index in active_unserved_indices]
        active_unserved_demands = [float(movement_rows[index]["demand"]) for index in active_unserved_indices]
        active_max_unserved_age_raw = float(max(active_unserved_ages, default=0.0))
        active_mean_unserved_age_raw = (
            float(sum(active_unserved_ages) / len(active_unserved_ages))
            if active_unserved_ages
            else 0.0
        )
        active_unserved_demand_raw = float(sum(active_unserved_demands))
        active_max_unserved_age_norm = _bounded_ratio(active_max_unserved_age_raw, active_service_age_scale)
        active_mean_unserved_age_norm = _bounded_ratio(active_mean_unserved_age_raw, active_service_age_scale)
        active_unserved_demand_share = _bounded_ratio(active_unserved_demand_raw, max(1.0, active_total_demand))
        active_starvation_pressure = _bounded_ratio(
            active_max_unserved_age_norm + active_mean_unserved_age_norm + active_unserved_demand_share,
            3.0,
        )
        active_high_starvation_flag = 1.0 if active_starvation_pressure >= 0.5 else 0.0
        values_by_name = {
            "candidate_active_starvation_pressure": active_starvation_pressure,
            "candidate_active_high_starvation_flag": active_high_starvation_flag,
            "candidate_active_max_unserved_service_age_norm": active_max_unserved_age_norm,
            "candidate_active_mean_unserved_service_age_norm": active_mean_unserved_age_norm,
            "candidate_active_unserved_demand_share": active_unserved_demand_share,
        }
        feature_rows.append([_finite_float(values_by_name[name]) for name in MOVEMENT_ADDITIVE_ACTIVE_P_FEATURE_NAMES])
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_ids": [resolved_movement_ids[index] for index in served_indices],
                "unserved_movement_ids": [resolved_movement_ids[index] for index in unserved_indices],
                "active_served_movement_ids": [resolved_movement_ids[index] for index in active_served_indices],
                "active_unserved_movement_ids": [resolved_movement_ids[index] for index in active_unserved_indices],
                "active_unserved_demand_raw": float(active_unserved_demand_raw),
                "active_max_unserved_service_age_raw": float(active_max_unserved_age_raw),
                "active_mean_unserved_service_age_raw": float(active_mean_unserved_age_raw),
                "active_starvation_pressure": float(active_starvation_pressure),
            }
        )

    return {
        "features": feature_rows,
        "feature_schema": list(MOVEMENT_ADDITIVE_ACTIVE_P_FEATURE_NAMES),
        "phase_debug": phase_debug,
        "diagnostics": {
            "movement_feature_group": "active_p",
            "active_movement_definition": (
                "queue > 0 or halt > 0 or wait > 0 from realtime lane_metric_snapshot "
                "or recently_active_within_window"
                if recent_activity_enabled
                else "queue > 0 or halt > 0 or wait > 0 from realtime lane_metric_snapshot"
            ),
            "recent_activity_window": int(resolved_recent_activity_window),
            "recently_active_movement_count": int(
                sum(1 for row in movement_rows if bool(row.get("recently_active", False)))
            ),
            "movement_count": int(token_count),
            "candidate_count": int(len(feature_rows)),
            "active_movement_count": int(len(active_indices)),
            "inactive_movement_count": int(len(inactive_indices)),
            "active_movement_rate": float(len(active_indices) / token_count) if token_count else 0.0,
            "inactive_movement_rate": float(len(inactive_indices) / token_count) if token_count else 0.0,
            "missing_lane_metric_count": int(missing_lane_metric_count),
            "missing_queue_metric_count": int(missing_queue_metric_count),
            "missing_halt_metric_count": int(missing_halt_metric_count),
            "missing_wait_metric_count": int(missing_wait_metric_count),
            "missing_service_age_count": int(missing_service_age_count),
            "active_total_demand_raw": float(active_total_demand),
            "all_max_service_age_raw": float(all_max_service_age),
            "active_max_service_age_raw": float(active_max_service_age),
            "service_age_max_delta_all_minus_active": float(max(0.0, all_max_service_age - active_max_service_age)),
        },
    }


def _recent_activity_decay(
    movement_id: str,
    *,
    recently_active_movement_ids: set[str],
    recent_activity_age_by_movement_id: dict[str, float],
    recent_activity_window: int,
) -> float:
    if recent_activity_window <= 0:
        return 1.0 if movement_id in recently_active_movement_ids else 0.0
    if movement_id in recent_activity_age_by_movement_id:
        age = max(0.0, _sanitize_metric(recent_activity_age_by_movement_id.get(movement_id, 0.0)))
        return _bounded_ratio(float(recent_activity_window) - age + 1.0, float(recent_activity_window))
    return 1.0 if movement_id in recently_active_movement_ids else 0.0


def build_weighted_active_demand_starvation_candidate_features(
    *,
    candidate_movement_mask,
    movement_ids: list[str] | None = None,
    movement_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    movement_service_age_by_id: dict[str, float] | None = None,
    recently_active_movement_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    recent_activity_age_by_movement_id: dict[str, float] | None = None,
    recent_activity_window: int | None = None,
) -> dict[str, Any]:
    relation = _coerce_bool_matrix(candidate_movement_mask)
    token_count = max((len(row) for row in relation), default=0)
    resolved_movement_ids = _normalize_movement_ids(movement_ids, token_count)
    resolved_movement_lane_ids = _normalize_movement_lane_ids(movement_lane_ids, token_count)
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    service_age_by_id = {
        str(movement_id): _sanitize_metric(age)
        for movement_id, age in dict(movement_service_age_by_id or {}).items()
        if str(movement_id)
    }
    recent_active_set = {
        str(movement_id)
        for movement_id in (recently_active_movement_ids or [])
        if str(movement_id)
    }
    recent_age_by_id = {
        str(movement_id): _sanitize_metric(age)
        for movement_id, age in dict(recent_activity_age_by_movement_id or {}).items()
        if str(movement_id)
    }
    resolved_recent_activity_window = max(0, int(recent_activity_window or 0))

    raw_rows: list[dict[str, Any]] = []
    missing_lane_metric_count = 0
    missing_queue_metric_count = 0
    missing_halt_metric_count = 0
    missing_wait_metric_count = 0
    missing_service_age_count = 0
    for token_index in range(token_count):
        movement_id = resolved_movement_ids[token_index]
        lane_ids = resolved_movement_lane_ids[token_index]
        if not lane_ids:
            missing_lane_metric_count += 1
        queue_sum = 0.0
        halt_sum = 0.0
        wait_sum = 0.0
        for lane_id in lane_ids:
            lane_metrics = metrics_by_lane.get(str(lane_id))
            if lane_metrics is None:
                missing_lane_metric_count += 1
                missing_queue_metric_count += 1
                missing_halt_metric_count += 1
                missing_wait_metric_count += 1
                continue
            queue_value, queue_available = _extract_first_metric(
                lane_metrics,
                ("queue_length_meters", "queue_length", "queue", "vehicle_count"),
            )
            halt_value, halt_available = _extract_first_metric(
                lane_metrics,
                ("halt_count", "halting_number", "halting_count", "halting_vehicle_count"),
            )
            wait_value, wait_available = _extract_first_metric(
                lane_metrics,
                ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
            )
            if not (queue_available or halt_available):
                missing_queue_metric_count += 1
            if not halt_available:
                missing_halt_metric_count += 1
            if not wait_available:
                missing_wait_metric_count += 1
            queue_sum += queue_value
            halt_sum += halt_value
            wait_sum += wait_value
        if movement_id not in service_age_by_id:
            missing_service_age_count += 1
        raw_rows.append(
            {
                "movement_id": str(movement_id),
                "queue": float(queue_sum),
                "halt": float(halt_sum),
                "wait": float(wait_sum),
                "service_age": float(service_age_by_id.get(movement_id, 0.0)),
            }
        )

    queue_scale = float(max([row["queue"] for row in raw_rows], default=0.0))
    halt_scale = float(max([row["halt"] for row in raw_rows], default=0.0))
    wait_scale = float(max([row["wait"] for row in raw_rows], default=0.0))
    movement_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        movement_id = str(row["movement_id"])
        queue_norm = _bounded_ratio(float(row["queue"]), queue_scale) if queue_scale > 0.0 else 0.0
        halt_norm = _bounded_ratio(float(row["halt"]), halt_scale) if halt_scale > 0.0 else 0.0
        wait_norm = _bounded_ratio(float(row["wait"]), wait_scale) if wait_scale > 0.0 else 0.0
        recent_decay = _recent_activity_decay(
            movement_id,
            recently_active_movement_ids=recent_active_set,
            recent_activity_age_by_movement_id=recent_age_by_id,
            recent_activity_window=resolved_recent_activity_window,
        )
        active_weight = _bounded_ratio(max(queue_norm, halt_norm, wait_norm, recent_decay), 1.0)
        movement_rows.append(
            {
                **row,
                "queue_norm": float(queue_norm),
                "halt_norm": float(halt_norm),
                "wait_norm": float(wait_norm),
                "recent_activity_decay": float(recent_decay),
                "active_weight": float(active_weight),
                "active": bool(active_weight > 0.0),
                "recently_active": bool(movement_id in recent_active_set or movement_id in recent_age_by_id),
                "demand": float(row["queue"] + row["halt"] + row["wait"]),
                "weighted_demand": float(active_weight * (row["queue"] + row["halt"] + row["wait"])),
            }
        )

    active_indices = [index for index, row in enumerate(movement_rows) if float(row["active_weight"]) > 0.0]
    active_index_set = set(active_indices)
    inactive_indices = [index for index in range(token_count) if index not in active_index_set]
    active_weights = [float(movement_rows[index]["active_weight"]) for index in active_indices]
    active_max_service_age = float(max([float(movement_rows[index]["service_age"]) for index in active_indices], default=0.0))
    active_service_age_scale = float(max(1.0, active_max_service_age))
    active_total_weight = float(sum(active_weights))
    active_total_weighted_demand = float(
        sum(float(movement_rows[index]["active_weight"]) * float(movement_rows[index]["demand"]) for index in active_indices)
    )

    feature_rows: list[list[float]] = []
    phase_debug: list[dict[str, Any]] = []
    for candidate_index, relation_row in enumerate(relation):
        served_indices = [
            token_index
            for token_index in range(token_count)
            if token_index < len(relation_row) and bool(relation_row[token_index])
        ]
        served_index_set = set(served_indices)
        unserved_indices = [token_index for token_index in range(token_count) if token_index not in served_index_set]
        weighted_active_served_indices = [
            index for index in served_indices if float(movement_rows[index]["active_weight"]) > 0.0
        ]
        weighted_active_unserved_indices = [
            index for index in unserved_indices if float(movement_rows[index]["active_weight"]) > 0.0
        ]

        weighted_active_unserved_weight_sum = float(
            sum(float(movement_rows[index]["active_weight"]) for index in weighted_active_unserved_indices)
        )
        weighted_active_unserved_demand_raw = float(
            sum(
                float(movement_rows[index]["active_weight"]) * float(movement_rows[index]["demand"])
                for index in weighted_active_unserved_indices
            )
        )
        weighted_active_unserved_ages = [
            float(movement_rows[index]["service_age"]) for index in weighted_active_unserved_indices
        ]
        weighted_active_unserved_age_values = [
            float(movement_rows[index]["service_age"]) * float(movement_rows[index]["active_weight"])
            for index in weighted_active_unserved_indices
        ]
        weighted_active_max_unserved_age_raw = float(max(weighted_active_unserved_ages, default=0.0))
        weighted_active_max_unserved_age_norm = float(
            max(
                [
                    _bounded_ratio(float(movement_rows[index]["service_age"]), active_service_age_scale)
                    * float(movement_rows[index]["active_weight"])
                    for index in weighted_active_unserved_indices
                ],
                default=0.0,
            )
        )
        weighted_active_mean_unserved_age_raw = (
            float(sum(weighted_active_unserved_age_values) / weighted_active_unserved_weight_sum)
            if weighted_active_unserved_weight_sum > 0.0
            else 0.0
        )
        weighted_active_mean_unserved_age_norm = _bounded_ratio(
            weighted_active_mean_unserved_age_raw,
            active_service_age_scale,
        )
        weighted_active_unserved_demand_share = _bounded_ratio(
            weighted_active_unserved_demand_raw,
            max(1.0, active_total_weighted_demand),
        )
        weighted_active_starvation_pressure = _bounded_ratio(
            weighted_active_max_unserved_age_norm
            + weighted_active_mean_unserved_age_norm
            + weighted_active_unserved_demand_share,
            3.0,
        )
        weighted_active_high_starvation_flag = 1.0 if weighted_active_starvation_pressure >= 0.5 else 0.0
        values_by_name = {
            "candidate_weighted_active_starvation_pressure": weighted_active_starvation_pressure,
            "candidate_weighted_active_high_starvation_flag": weighted_active_high_starvation_flag,
            "candidate_weighted_active_max_unserved_service_age_norm": weighted_active_max_unserved_age_norm,
            "candidate_weighted_active_mean_unserved_service_age_norm": weighted_active_mean_unserved_age_norm,
            "candidate_weighted_active_unserved_demand_share": weighted_active_unserved_demand_share,
        }
        feature_rows.append(
            [_finite_float(values_by_name[name]) for name in MOVEMENT_ADDITIVE_WEIGHTED_ACTIVE_P_FEATURE_NAMES]
        )
        phase_debug.append(
            {
                "candidate_index": int(candidate_index),
                "served_movement_ids": [resolved_movement_ids[index] for index in served_indices],
                "unserved_movement_ids": [resolved_movement_ids[index] for index in unserved_indices],
                "weighted_active_served_movement_ids": [
                    resolved_movement_ids[index] for index in weighted_active_served_indices
                ],
                "weighted_active_unserved_movement_ids": [
                    resolved_movement_ids[index] for index in weighted_active_unserved_indices
                ],
                "weighted_active_unserved_demand_raw": float(weighted_active_unserved_demand_raw),
                "weighted_active_max_unserved_service_age_raw": float(weighted_active_max_unserved_age_raw),
                "weighted_active_mean_unserved_service_age_raw": float(weighted_active_mean_unserved_age_raw),
                "weighted_active_starvation_pressure": float(weighted_active_starvation_pressure),
            }
        )

    active_weight_by_movement_id = {
        str(row["movement_id"]): float(row["active_weight"])
        for row in movement_rows
    }
    return {
        "features": feature_rows,
        "feature_schema": list(MOVEMENT_ADDITIVE_WEIGHTED_ACTIVE_P_FEATURE_NAMES),
        "phase_debug": phase_debug,
        "diagnostics": {
            "movement_feature_group": "weighted_active_p",
            "active_movement_definition": (
                "max(queue_norm, halt_norm, wait_norm, recent_activity_decay) > 0 "
                "from TLS-relative lane_metric_snapshot scales"
            ),
            "recent_activity_window": int(resolved_recent_activity_window),
            "recently_active_movement_count": int(
                sum(1 for row in movement_rows if bool(row.get("recently_active", False)))
            ),
            "movement_count": int(token_count),
            "candidate_count": int(len(feature_rows)),
            "active_movement_count": int(len(active_indices)),
            "inactive_movement_count": int(len(inactive_indices)),
            "active_movement_rate": float(len(active_indices) / token_count) if token_count else 0.0,
            "inactive_movement_rate": float(len(inactive_indices) / token_count) if token_count else 0.0,
            "active_weight_by_movement_id": active_weight_by_movement_id,
            "active_weight_nonzero_count": int(sum(1 for value in active_weight_by_movement_id.values() if value > 0.0)),
            "active_weight_mean": float(sum(active_weights) / len(active_weights)) if active_weights else 0.0,
            "active_weight_min_nonzero": float(min(active_weights)) if active_weights else 0.0,
            "active_weight_max": float(max(active_weights)) if active_weights else 0.0,
            "active_total_weight": float(active_total_weight),
            "missing_lane_metric_count": int(missing_lane_metric_count),
            "missing_queue_metric_count": int(missing_queue_metric_count),
            "missing_halt_metric_count": int(missing_halt_metric_count),
            "missing_wait_metric_count": int(missing_wait_metric_count),
            "missing_service_age_count": int(missing_service_age_count),
            "active_total_weighted_demand_raw": float(active_total_weighted_demand),
            "active_max_service_age_raw": float(active_max_service_age),
        },
    }


def build_green_mask(phase_state: str, max_state_len: int) -> list[float]:
    green_mask = [1.0 if signal in GREEN_SIGNALS else 0.0 for signal in str(phase_state)]
    if len(green_mask) < max_state_len:
        green_mask.extend([0.0] * (max_state_len - len(green_mask)))
    return green_mask


def build_tls_demand_context(
    tls_id: str,
    *,
    controlled_lanes_by_signal: list[str] | None = None,
    controlled_links: list | None = None,
    unique_controlled_lanes: list[str] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
) -> dict:
    if controlled_lanes_by_signal is None:
        controlled_lanes_by_signal = [
            str(lane_id)
            for lane_id in list(traci.trafficlight.getControlledLanes(tls_id) or [])
            if str(lane_id)
        ]
    else:
        controlled_lanes_by_signal = [
            str(lane_id)
            for lane_id in list(controlled_lanes_by_signal or [])
            if str(lane_id)
        ]
    controlled_lanes = (
        [str(lane_id) for lane_id in list(unique_controlled_lanes or []) if str(lane_id)]
        if unique_controlled_lanes is not None
        else _unique_preserve_order(controlled_lanes_by_signal)
    )

    if controlled_links is None:
        try:
            controlled_links = list(traci.trafficlight.getControlledLinks(tls_id) or [])
        except Exception:
            controlled_links = []
    else:
        controlled_links = list(controlled_links or [])

    lane_halt_by_id: dict[str, float] = {}
    lane_wait_by_id: dict[str, float] = {}
    normalized_lane_metrics = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    for lane_id in controlled_lanes:
        if normalized_lane_metrics:
            lane_metrics = normalized_lane_metrics.get(lane_id, {})
            lane_halt_by_id[lane_id] = _sanitize_metric(
                lane_metrics.get("halt_count", 0.0)
            )
            lane_wait_by_id[lane_id] = _sanitize_metric(
                lane_metrics.get("waiting_time_total", 0.0)
            )
            continue
        lane_halt_by_id[lane_id] = _sanitize_metric(_safe_lane_metric(lane_id, "halt"))
        lane_wait_by_id[lane_id] = _sanitize_metric(_safe_lane_metric(lane_id, "wait"))

    total_halt = float(sum(lane_halt_by_id.values()))
    total_wait = float(sum(lane_wait_by_id.values()))

    return {
        "controlled_lanes_by_signal": controlled_lanes_by_signal,
        "controlled_lanes": controlled_lanes,
        "controlled_links": controlled_links,
        "lane_halt_by_id": lane_halt_by_id,
        "lane_wait_by_id": lane_wait_by_id,
        "total_halt": total_halt,
        "total_wait": total_wait,
    }


def build_phase_demand_features(
    phase_state: str,
    demand_context: dict | None,
    candidate_feature_version: str = "v1",
) -> tuple[list[float], dict]:
    candidate_feature_version = validate_candidate_feature_version(candidate_feature_version)
    normalized_state = str(phase_state or "")
    if not demand_context:
        return list(_zero_demand_features(candidate_feature_version)), _empty_demand_debug(candidate_feature_version)

    controlled_lanes = [
        str(lane_id)
        for lane_id in list(demand_context.get("controlled_lanes", []))
        if str(lane_id)
    ]
    controlled_lanes_by_signal = [
        str(lane_id)
        for lane_id in list(demand_context.get("controlled_lanes_by_signal", []))
        if str(lane_id)
    ]
    controlled_links = list(demand_context.get("controlled_links", []))
    lane_halt_by_id = {
        str(lane_id): _sanitize_metric(value)
        for lane_id, value in dict(demand_context.get("lane_halt_by_id", {})).items()
    }
    lane_wait_by_id = {
        str(lane_id): _sanitize_metric(value)
        for lane_id, value in dict(demand_context.get("lane_wait_by_id", {})).items()
    }
    total_halt = _sanitize_metric(demand_context.get("total_halt", 0.0))
    total_wait = _sanitize_metric(demand_context.get("total_wait", 0.0))

    served_lane_ids = _collect_served_lane_ids(
        phase_state=normalized_state,
        controlled_lanes_by_signal=controlled_lanes_by_signal,
        controlled_links=controlled_links,
    )
    served_lane_count = float(len(served_lane_ids))
    controlled_lane_count = float(len(controlled_lanes))
    served_halt_total = float(sum(lane_halt_by_id.get(lane_id, 0.0) for lane_id in served_lane_ids))
    served_wait_total = float(sum(lane_wait_by_id.get(lane_id, 0.0) for lane_id in served_lane_ids))
    served_halt_mean = served_halt_total / served_lane_count if served_lane_count > 0 else 0.0
    served_wait_mean = served_wait_total / served_lane_count if served_lane_count > 0 else 0.0
    unserved_halt_total = max(0.0, total_halt - served_halt_total)
    unserved_wait_total = max(0.0, total_wait - served_wait_total)
    served_minus_unserved_halt = served_halt_total - unserved_halt_total
    served_minus_unserved_wait = served_wait_total - unserved_wait_total

    demand_features = [
        _bounded_scale(served_halt_total, _HALT_SCALE),
        _bounded_scale(served_wait_total, _WAIT_SCALE),
        (served_lane_count / controlled_lane_count) if controlled_lane_count > 0 else 0.0,
        _bounded_scale(served_halt_mean, _HALT_SCALE),
        _bounded_scale(served_wait_mean, _WAIT_SCALE),
        (served_halt_total / max(total_halt, _EPSILON)) if total_halt > 0 else 0.0,
        (served_wait_total / max(total_wait, _EPSILON)) if total_wait > 0 else 0.0,
    ]
    if candidate_feature_includes_demand_balance(candidate_feature_version):
        demand_features.extend(
            [
                _bounded_scale(unserved_halt_total, _HALT_SCALE),
                _bounded_scale(unserved_wait_total, _WAIT_SCALE),
                (unserved_halt_total / max(total_halt, _EPSILON)) if total_halt > 0 else 0.0,
                (unserved_wait_total / max(total_wait, _EPSILON)) if total_wait > 0 else 0.0,
                _bounded_signed_scale(served_minus_unserved_halt, _HALT_SCALE),
                _bounded_signed_scale(served_minus_unserved_wait, _WAIT_SCALE),
            ]
        )
    demand_debug = {
        "served_lane_ids": served_lane_ids,
        "served_lane_count": int(served_lane_count),
        "controlled_lane_count": int(controlled_lane_count),
        "served_halt_total": float(served_halt_total),
        "served_wait_total": float(served_wait_total),
        "served_halt_mean": float(served_halt_mean),
        "served_wait_mean": float(served_wait_mean),
        "served_halt_share": float(demand_features[5]),
        "served_wait_share": float(demand_features[6]),
        "unserved_halt_total": float(unserved_halt_total),
        "unserved_wait_total": float(unserved_wait_total),
        "unserved_halt_share": float(unserved_halt_total / max(total_halt, _EPSILON)) if total_halt > 0 else 0.0,
        "unserved_wait_share": float(unserved_wait_total / max(total_wait, _EPSILON)) if total_wait > 0 else 0.0,
        "served_minus_unserved_halt": float(served_minus_unserved_halt),
        "served_minus_unserved_wait": float(served_minus_unserved_wait),
        "total_halt_on_controlled_lanes": float(total_halt),
        "total_wait_on_controlled_lanes": float(total_wait),
    }
    if candidate_feature_includes_demand_balance(candidate_feature_version):
        demand_debug.update(
            {
                "unserved_halt_total_norm": float(demand_features[7]),
                "unserved_wait_total_norm": float(demand_features[8]),
                "unserved_halt_share": float(demand_features[9]),
                "unserved_wait_share": float(demand_features[10]),
                "served_minus_unserved_halt_norm": float(demand_features[11]),
                "served_minus_unserved_wait_norm": float(demand_features[12]),
            }
        )
    return demand_features, demand_debug


def _safe_lane_metric(lane_id: str, metric_name: str) -> float:
    if metric_name == "halt":
        try:
            return float(traci.lane.getLastStepHaltingNumber(lane_id))
        except Exception:
            return 0.0
    if metric_name == "wait":
        try:
            return float(traci.lane.getWaitingTime(lane_id))
        except Exception:
            return 0.0
    raise ValueError(f"Unsupported lane metric name: {metric_name}")


def _collect_served_lane_ids(
    *,
    phase_state: str,
    controlled_lanes_by_signal: list[str],
    controlled_links: list,
) -> list[str]:
    served_lane_ids: list[str] = []
    max_signal_count = len(phase_state)
    for signal_index in range(max_signal_count):
        if phase_state[signal_index] not in GREEN_SIGNALS:
            continue

        lane_ids_from_links = _extract_lane_ids_from_controlled_links(controlled_links, signal_index)
        if lane_ids_from_links:
            served_lane_ids.extend(lane_ids_from_links)
            continue

        if signal_index < len(controlled_lanes_by_signal):
            lane_id = str(controlled_lanes_by_signal[signal_index])
            if lane_id:
                served_lane_ids.append(lane_id)

    return _unique_preserve_order(served_lane_ids)


def _extract_lane_ids_from_controlled_links(controlled_links: list, signal_index: int) -> list[str]:
    if signal_index >= len(controlled_links):
        return []

    signal_links = controlled_links[signal_index]
    if not signal_links:
        return []

    lane_ids: list[str] = []
    for link in signal_links:
        lane_id = ""
        if isinstance(link, (list, tuple)) and link:
            lane_id = str(link[0] or "")
        if lane_id:
            lane_ids.append(lane_id)
    return _unique_preserve_order(lane_ids)


def _unique_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered_values: list[str] = []
    for value in values:
        normalized_value = str(value or "")
        if not normalized_value or normalized_value in seen:
            continue
        seen.add(normalized_value)
        ordered_values.append(normalized_value)
    return ordered_values


def _sanitize_metric(value) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric_value):
        return 0.0
    return max(0.0, numeric_value)


def _bounded_scale(value: float, scale: float) -> float:
    sanitized_value = _sanitize_metric(value)
    sanitized_scale = max(_EPSILON, float(scale))
    return float(sanitized_value / (sanitized_value + sanitized_scale))


def _bounded_ratio(numerator: float, denominator: float) -> float:
    sanitized_denominator = max(_EPSILON, _sanitize_metric(denominator))
    ratio = _sanitize_metric(numerator) / sanitized_denominator
    return float(min(1.0, max(0.0, ratio)))


def _bounded_signed_scale(value: float, scale: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric_value):
        return 0.0
    sanitized_scale = max(_EPSILON, float(scale))
    magnitude = abs(numeric_value)
    return float(numeric_value / (magnitude + sanitized_scale))


def _finite_float(value) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric_value):
        return 0.0
    return float(numeric_value)


def _coerce_bool_matrix(value) -> list[list[bool]]:
    if value is None:
        return []
    rows = value.tolist() if hasattr(value, "tolist") else list(value)
    return [[bool(item) for item in list(row)] for row in rows]


def _coerce_float_matrix(value) -> list[list[float]]:
    if value is None:
        return []
    rows = value.tolist() if hasattr(value, "tolist") else list(value)
    return [[_finite_float(item) for item in list(row)] for row in rows]


def _pad_or_trim_float_row(row: list[float], width: int) -> list[float]:
    values = [_finite_float(value) for value in list(row or [])]
    while len(values) < int(width):
        values.append(0.0)
    return values[: int(width)]


def _normalize_token_mask(movement_token_mask, token_count: int) -> list[bool]:
    if movement_token_mask is None:
        return [True] * int(token_count)
    values = movement_token_mask.tolist() if hasattr(movement_token_mask, "tolist") else list(movement_token_mask)
    mask = [bool(value) for value in values]
    while len(mask) < int(token_count):
        mask.append(False)
    return mask[: int(token_count)]


def _normalize_candidate_phase_ids(candidate_phase_ids: list[int] | None, candidate_count: int) -> list[int]:
    values = [int(value) for value in list(candidate_phase_ids or [])]
    while len(values) < int(candidate_count):
        values.append(len(values))
    return values[: int(candidate_count)]


def _estimate_transition_cost_norm(
    *,
    current_phase_id: int | None,
    current_phase_state: str,
    candidate_phase_id: int,
    candidate_phase_state: str,
    phase_durations_by_id: dict[int, float],
    phase_min_durations_by_id: dict[int, float],
) -> float:
    if current_phase_id is not None and int(candidate_phase_id) == int(current_phase_id):
        return 0.0
    current_green = {
        index
        for index, signal in enumerate(str(current_phase_state or ""))
        if signal in GREEN_SIGNALS
    }
    candidate_green = {
        index
        for index, signal in enumerate(str(candidate_phase_state or ""))
        if signal in GREEN_SIGNALS
    }
    changed_green_count = len(current_green.symmetric_difference(candidate_green))
    signal_count = max(1, len(current_green.union(candidate_green)))
    topology_cost = _bounded_ratio(float(changed_green_count), float(signal_count))
    duration_reference = max(
        1.0,
        max([float(value) for value in phase_durations_by_id.values()] or [1.0]),
        max([float(value) for value in phase_min_durations_by_id.values()] or [1.0]),
    )
    min_dur_cost = _bounded_ratio(
        phase_min_durations_by_id.get(int(candidate_phase_id), 0.0),
        duration_reference,
    )
    return _bounded_ratio(0.75 * topology_cost + 0.25 * min_dur_cost, 1.0)


def _normalize_movement_ids(movement_ids: list[str] | None, token_count: int) -> list[str]:
    resolved = [str(value) for value in list(movement_ids or [])]
    while len(resolved) < int(token_count):
        resolved.append(f"signal_{len(resolved)}")
    return resolved[: int(token_count)]


def _normalize_movement_lane_ids(
    movement_lane_ids: list[list[str]] | None,
    token_count: int,
) -> list[list[str]]:
    resolved = [
        [str(lane_id) for lane_id in list(lane_ids or []) if str(lane_id)]
        for lane_ids in list(movement_lane_ids or [])
    ]
    while len(resolved) < int(token_count):
        resolved.append([])
    return resolved[: int(token_count)]


def _extract_first_metric(
    metrics: dict[str, Any],
    names: tuple[str, ...],
) -> tuple[float, bool]:
    for name in names:
        if name in metrics and metrics.get(name) not in (None, ""):
            return _sanitize_metric(metrics.get(name)), True
    return 0.0, False


def _zero_demand_features(candidate_feature_version: str) -> tuple[float, ...]:
    feature_names = list(DEMAND_FEATURE_NAMES)
    if candidate_feature_includes_demand_balance(candidate_feature_version):
        feature_names.extend(DEMAND_BALANCE_FEATURE_NAMES)
    return (0.0,) * len(feature_names)

def _empty_demand_debug(candidate_feature_version: str) -> dict:
    return {
        "served_lane_ids": [],
        "served_lane_count": 0,
        "controlled_lane_count": 0,
        "served_halt_total": 0.0,
        "served_wait_total": 0.0,
        "served_halt_mean": 0.0,
        "served_wait_mean": 0.0,
        "served_halt_share": 0.0,
        "served_wait_share": 0.0,
        "unserved_halt_total": 0.0,
        "unserved_wait_total": 0.0,
        "unserved_halt_share": 0.0,
        "unserved_wait_share": 0.0,
        "served_minus_unserved_halt": 0.0,
        "served_minus_unserved_wait": 0.0,
        "total_halt_on_controlled_lanes": 0.0,
        "total_wait_on_controlled_lanes": 0.0,
        **(
            {
                "unserved_halt_total_norm": 0.0,
                "unserved_wait_total_norm": 0.0,
                "unserved_halt_share": 0.0,
                "unserved_wait_share": 0.0,
                "served_minus_unserved_halt_norm": 0.0,
                "served_minus_unserved_wait_norm": 0.0,
            }
            if candidate_feature_includes_demand_balance(candidate_feature_version)
            else {}
        ),
    }


# ===== original module: candidate_invariants.py =====
"""Canonical candidate-set invariants at runtime boundaries.

The physical SUMO phase may be a transition/all-red phase while the Actor's
candidate set contains only legal stable-green candidates.  Therefore an
inactive/padded candidate row must never carry ``is_current_phase=1``.

This module deliberately does *not* activate candidates, alter phase IDs,
relations, masks, rewards, or policy credit.  It only clears the current-phase
feature on rows that are already inactive according to ``cand_mask`` and
reports how many rows required repair.  The downstream V126/V127 fail-closed
assertion remains in place as the final guard.
"""
from typing import Any, Sequence

import numpy as np
CURRENT_PHASE_FEATURE_NAME = "is_current_phase"


def current_phase_feature_index(feature_names: Sequence[str] | None) -> int | None:
    names = [str(v) for v in list(feature_names or [])]
    matches = [i for i, name in enumerate(names) if name == CURRENT_PHASE_FEATURE_NAME]
    if len(matches) > 1:
        raise ValueError("candidate feature schema contains duplicate is_current_phase fields")
    return matches[0] if matches else None


def canonicalize_numpy_current_candidate(
    cand_feat: Any,
    cand_mask: Any,
    *,
    feature_names: Sequence[str] | None,
) -> tuple[np.ndarray, int]:
    """Clear ``is_current_phase`` on inactive candidate rows, preserving all else."""
    features = np.asarray(cand_feat, dtype=np.float32)
    mask = np.asarray(cand_mask, dtype=np.bool_)
    if features.ndim < 2:
        raise ValueError(f"cand_feat must have at least 2 dims [...,K,F], got {features.shape}")
    if tuple(features.shape[:-1]) != tuple(mask.shape):
        raise ValueError(
            "cand_feat/cand_mask shape mismatch: "
            f"{features.shape[:-1]} vs {mask.shape}"
        )
    index = current_phase_feature_index(feature_names)
    if index is None:
        return features, 0
    if int(index) >= int(features.shape[-1]):
        raise ValueError(
            f"candidate schema index {index} exceeds cand_feat dim {features.shape[-1]}"
        )
    current = features[..., int(index)]
    invalid = (current > 0.5) & ~mask
    repair_count = int(np.count_nonzero(invalid))
    if repair_count:
        features = features.copy()
        features[..., int(index)] = np.where(mask, current, np.float32(0.0))
    if bool(np.any((features[..., int(index)] > 0.5) & ~mask)):
        raise RuntimeError("inactive current-candidate canonicalization failed")
    return features, repair_count


def canonicalize_torch_current_candidate(
    cand_feat: torch.Tensor,
    cand_mask: torch.Tensor,
    *,
    feature_names: Sequence[str] | None,
) -> tuple[torch.Tensor, int]:
    """Torch equivalent used at the V105/V107/V126 tensor conversion boundary."""
    features = torch.as_tensor(cand_feat)
    mask = torch.as_tensor(cand_mask, dtype=torch.bool, device=features.device)
    if features.dim() < 2:
        raise ValueError(f"cand_feat must have at least 2 dims [...,K,F], got {tuple(features.shape)}")
    if tuple(features.shape[:-1]) != tuple(mask.shape):
        raise ValueError(
            "cand_feat/cand_mask shape mismatch: "
            f"{tuple(features.shape[:-1])} vs {tuple(mask.shape)}"
        )
    index = current_phase_feature_index(feature_names)
    if index is None:
        return features, 0
    if int(index) >= int(features.shape[-1]):
        raise ValueError(
            f"candidate schema index {index} exceeds cand_feat dim {features.shape[-1]}"
        )
    current = features[..., int(index)]
    invalid = (current > 0.5) & ~mask
    repair_count = int(invalid.sum().detach().cpu().item())
    if repair_count:
        features = features.clone()
        features[..., int(index)] = torch.where(mask, current, torch.zeros_like(current))
    if bool(((features[..., int(index)] > 0.5) & ~mask).any().item()):
        raise RuntimeError("inactive current-candidate tensor canonicalization failed")
    return features, repair_count


# ===== original module: controlled_tls_adjacency.py =====
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

@dataclass(frozen=True)
class ControlledTlsAdjacency:
    adjacency_mask: torch.Tensor
    diagnostics: dict[str, Any]


def lane_id_to_edge_id(lane_id: str | None) -> str | None:
    """Return the SUMO edge id for a normal lane id; ignore internal lanes."""

    normalized = str(lane_id or "").strip()
    if not normalized or normalized.startswith(":"):
        return None
    edge_id, separator, lane_index = normalized.rpartition("_")
    if not separator or not edge_id or not lane_index.isdigit():
        return None
    return edge_id


def _edge_ids(lane_groups: Sequence[Sequence[str]] | None) -> frozenset[str]:
    return frozenset(
        edge_id
        for lane_group in list(lane_groups or [])
        for lane_id in list(lane_group or [])
        if (edge_id := lane_id_to_edge_id(lane_id)) is not None
    )


def build_controlled_tls_adjacency(
    *,
    tls_ids: Sequence[str],
    tls_static_contexts: Mapping[str, Any],
    device: torch.device | str | None = None,
) -> ControlledTlsAdjacency:
    """Build symmetric direct controlled-TLS adjacency from existing lane maps."""

    ordered_tls_ids = [str(tls_id) for tls_id in tls_ids]
    if len(set(ordered_tls_ids)) != len(ordered_tls_ids):
        raise ValueError("tls_ids must be unique when building controlled TLS adjacency.")
    missing = [
        tls_id for tls_id in ordered_tls_ids if tls_id not in tls_static_contexts
    ]
    if missing:
        raise ValueError(
            "Missing static context for controlled TLSs: " + ",".join(missing)
        )

    incoming_by_tls: dict[str, frozenset[str]] = {}
    outgoing_by_tls: dict[str, frozenset[str]] = {}
    for tls_id in ordered_tls_ids:
        context = tls_static_contexts[tls_id]
        incoming_by_tls[tls_id] = _edge_ids(
            getattr(context, "movement_lane_ids", None)
        )
        outgoing_by_tls[tls_id] = _edge_ids(
            getattr(context, "movement_receiving_lane_ids", None)
        )

    n = len(ordered_tls_ids)
    adjacency = torch.zeros((n, n), dtype=torch.bool, device=device)
    edge_rows: list[dict[str, Any]] = []
    for left_index in range(n):
        left_id = ordered_tls_ids[left_index]
        for right_index in range(left_index + 1, n):
            right_id = ordered_tls_ids[right_index]
            left_to_right = sorted(
                outgoing_by_tls[left_id] & incoming_by_tls[right_id]
            )
            right_to_left = sorted(
                outgoing_by_tls[right_id] & incoming_by_tls[left_id]
            )
            if not left_to_right and not right_to_left:
                continue
            adjacency[left_index, right_index] = True
            adjacency[right_index, left_index] = True
            edge_rows.append(
                {
                    "left_tls_id": left_id,
                    "right_tls_id": right_id,
                    "left_to_right_edges": left_to_right,
                    "right_to_left_edges": right_to_left,
                }
            )

    degree = adjacency.sum(dim=1)
    diagnostics = {
        "tls_count": n,
        "undirected_edge_count": int(adjacency.sum().item() // 2),
        "connected_tls_count": int((degree > 0).sum().item()),
        "isolated_tls_count": int((degree == 0).sum().item()),
        "degree_by_tls": {
            tls_id: int(degree[index].item())
            for index, tls_id in enumerate(ordered_tls_ids)
        },
        "edge_rows": edge_rows,
        "topology_source": "static_movement_lane_direct_edge_intersection",
        "all_other_fallback": False,
    }
    return ControlledTlsAdjacency(
        adjacency_mask=adjacency,
        diagnostics=diagnostics,
    )


__all__ = [
    "ControlledTlsAdjacency",
    "build_controlled_tls_adjacency",
    "lane_id_to_edge_id",
]


# ===== original module: downstream_movement_masks.py =====
import re

def _directed_corridor_id(lane_id: object) -> str:
    lane = str(lane_id or "")
    if not lane or lane.startswith(":"):
        return ""
    edge_id = re.sub(r"_\d+$", "", lane)
    return edge_id.split("#", 1)[0]


def build_candidate_downstream_movement_mask(
    *,
    candidate_movement_mask,
    movement_receiving_lane_ids,
    all_movement_lane_ids,
    target_tls_index: int,
    tls_count: int,
    token_count: int,
) -> torch.Tensor:
    relation = torch.as_tensor(candidate_movement_mask).bool()
    output = torch.zeros(
        (int(relation.shape[0]), int(tls_count), int(token_count)),
        dtype=torch.bool,
    )
    receiving = list(movement_receiving_lane_ids or [])
    all_lanes = list(all_movement_lane_ids or [])
    for candidate_index in range(int(relation.shape[0])):
        served_lanes = {
            str(lane)
            for movement_index, is_served in enumerate(
                relation[candidate_index].tolist()[: len(receiving)]
            )
            if bool(is_served)
            for lane in list(receiving[movement_index] or [])
            if str(lane)
        }
        for tls_index, movement_rows in enumerate(all_lanes[: int(tls_count)]):
            if tls_index == int(target_tls_index):
                continue
            for token_index, lane_ids in enumerate(
                list(movement_rows or [])[: int(token_count)]
            ):
                if served_lanes.intersection(str(lane) for lane in list(lane_ids or [])):
                    output[candidate_index, tls_index, token_index] = True
        if output[candidate_index].any():
            continue
        served_corridors = {
            corridor
            for lane in served_lanes
            if (corridor := _directed_corridor_id(lane))
        }
        for tls_index, movement_rows in enumerate(all_lanes[: int(tls_count)]):
            if tls_index == int(target_tls_index):
                continue
            for token_index, lane_ids in enumerate(
                list(movement_rows or [])[: int(token_count)]
            ):
                token_corridors = {
                    corridor
                    for lane in list(lane_ids or [])
                    if (corridor := _directed_corridor_id(lane))
                }
                if served_corridors.intersection(token_corridors):
                    output[candidate_index, tls_index, token_index] = True
    return output


def build_all_candidate_downstream_movement_masks(
    *,
    candidate_movement_mask,
    movement_receiving_lane_ids,
    all_movement_lane_ids,
) -> torch.Tensor:
    relation = torch.as_tensor(candidate_movement_mask).bool()
    n, k, t = relation.shape
    output = torch.zeros((n, k, n, t), dtype=torch.bool)
    for target in range(n):
        output[target] = build_candidate_downstream_movement_mask(
            candidate_movement_mask=relation[target],
            movement_receiving_lane_ids=list(movement_receiving_lane_ids or [])[target],
            all_movement_lane_ids=all_movement_lane_ids,
            target_tls_index=target,
            tls_count=n,
            token_count=t,
        )
    return output


__all__ = [
    "build_all_candidate_downstream_movement_masks",
    "build_candidate_downstream_movement_mask",
]


# ===== original module: next_controlled_tls_topology.py =====
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

@dataclass(frozen=True)
class NextControlledTlsTopologyV107:
    tls_ids: tuple[str, ...]
    outgoing_mask: torch.Tensor
    incoming_mask: torch.Tensor
    hop_count: torch.Tensor
    topology_hash: str
    diagnostics: dict[str, Any]


def _lane_id_to_edge_id(lane_id: str | None) -> str | None:
    normalized = str(lane_id or "").strip()
    if not normalized or normalized.startswith(":"):
        return None
    edge_id, separator, lane_index = normalized.rpartition("_")
    if not separator or not edge_id or not lane_index.isdigit():
        return None
    return edge_id


def _edge_ids(lane_groups: Sequence[Sequence[str]] | None) -> frozenset[str]:
    resolved: set[str] = set()
    for lane_group in list(lane_groups or []):
        lanes = [lane_group] if isinstance(lane_group, str) else list(lane_group or [])
        for lane_id in lanes:
            edge_id = _lane_id_to_edge_id(lane_id)
            if edge_id is not None:
                resolved.add(edge_id)
    return frozenset(resolved)


def _parse_road_graph(
    net_file: Path,
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    edge_to_junction: dict[str, str] = {}
    outgoing_by_junction: dict[str, list[str]] = defaultdict(list)
    root = ET.parse(net_file).getroot()
    for node in root.findall("edge"):
        edge_id = str(node.attrib.get("id", "")).strip()
        from_junction = str(node.attrib.get("from", "")).strip()
        to_junction = str(node.attrib.get("to", "")).strip()
        if (
            not edge_id
            or edge_id.startswith(":")
            or str(node.attrib.get("function", "")).strip().lower() == "internal"
            or not from_junction
            or not to_junction
        ):
            continue
        edge_to_junction[edge_id] = to_junction
        outgoing_by_junction[from_junction].append(edge_id)
    return edge_to_junction, {
        junction: tuple(sorted(edge_ids))
        for junction, edge_ids in outgoing_by_junction.items()
    }


def _topology_hash(
    tls_ids: Sequence[str], outgoing_mask: torch.Tensor, hop_count: torch.Tensor
) -> str:
    payload = {
        "tls_ids": [str(tls_id) for tls_id in tls_ids],
        "outgoing_mask": outgoing_mask.detach().cpu().to(torch.int8).tolist(),
        "hop_count": hop_count.detach().cpu().to(torch.int64).tolist(),
    }
    canonical = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_next_controlled_tls_topology_v107(
    *,
    tls_ids: Sequence[str],
    tls_static_contexts: Mapping[str, Any],
    net_file: str | Path,
    max_edge_hops: int = 64,
    device: torch.device | str | None = None,
) -> NextControlledTlsTopologyV107:
    """Connect each controlled TLS to the next controlled TLS on each road branch."""

    ordered_tls_ids = tuple(str(tls_id) for tls_id in tls_ids)
    if len(set(ordered_tls_ids)) != len(ordered_tls_ids):
        raise ValueError("tls_ids must be unique for V107 topology.")
    missing = [
        tls_id for tls_id in ordered_tls_ids if tls_id not in tls_static_contexts
    ]
    if missing:
        raise ValueError("Missing static context for controlled TLSs: " + ",".join(missing))
    hop_limit = int(max_edge_hops)
    if hop_limit <= 0:
        raise ValueError("max_edge_hops must be positive.")
    resolved_net_file = Path(net_file).resolve()
    if not resolved_net_file.is_file():
        raise FileNotFoundError(f"SUMO net file does not exist: {resolved_net_file}")

    incoming_by_tls: dict[str, frozenset[str]] = {}
    outgoing_by_tls: dict[str, frozenset[str]] = {}
    for tls_id in ordered_tls_ids:
        context = tls_static_contexts[tls_id]
        incoming_by_tls[tls_id] = _edge_ids(
            getattr(context, "movement_lane_ids", None)
        )
        outgoing_by_tls[tls_id] = _edge_ids(
            getattr(context, "movement_receiving_lane_ids", None)
        )
    edge_to_junction, outgoing_by_junction = _parse_road_graph(resolved_net_file)

    count = len(ordered_tls_ids)
    outgoing_mask = torch.zeros((count, count), dtype=torch.bool, device=device)
    hop_count = torch.zeros((count, count), dtype=torch.long, device=device)
    edge_rows: list[dict[str, Any]] = []
    for source_index, source_tls_id in enumerate(ordered_tls_ids):
        queue: deque[tuple[str, int]] = deque(
            (edge_id, 1) for edge_id in sorted(outgoing_by_tls[source_tls_id])
        )
        visited_hop: dict[str, int] = {}
        while queue:
            edge_id, hop = queue.popleft()
            previous_hop = visited_hop.get(edge_id)
            if previous_hop is not None and previous_hop <= hop:
                continue
            visited_hop[edge_id] = hop
            reached_indices = [
                target_index
                for target_index, target_tls_id in enumerate(ordered_tls_ids)
                if target_index != source_index
                and edge_id in incoming_by_tls[target_tls_id]
            ]
            if reached_indices:
                for target_index in reached_indices:
                    existing_hop = int(hop_count[source_index, target_index].item())
                    if existing_hop and existing_hop <= hop:
                        continue
                    outgoing_mask[source_index, target_index] = True
                    hop_count[source_index, target_index] = int(hop)
                continue
            if hop >= hop_limit:
                continue
            to_junction = edge_to_junction.get(edge_id)
            if to_junction is None:
                continue
            for next_edge_id in outgoing_by_junction.get(to_junction, ()):
                queue.append((next_edge_id, hop + 1))

        for target_index, target_tls_id in enumerate(ordered_tls_ids):
            hops = int(hop_count[source_index, target_index].item())
            if hops <= 0:
                continue
            edge_rows.append(
                {
                    "source_index": source_index,
                    "source_tls_id": source_tls_id,
                    "target_index": target_index,
                    "target_tls_id": target_tls_id,
                    "shortest_edge_hops": hops,
                }
            )

    incoming_mask = outgoing_mask.transpose(0, 1).contiguous()
    outgoing_degree = outgoing_mask.sum(dim=1)
    incoming_degree = incoming_mask.sum(dim=1)
    isolated = (outgoing_degree + incoming_degree) == 0
    topology_hash = _topology_hash(ordered_tls_ids, outgoing_mask, hop_count)
    diagnostics = {
        "tls_count": count,
        "directed_edge_count": int(outgoing_mask.sum().item()),
        "connected_tls_count": int((~isolated).sum().item()),
        "isolated_tls_count": int(isolated.sum().item()),
        "isolated_tls_ids": [
            tls_id
            for index, tls_id in enumerate(ordered_tls_ids)
            if bool(isolated[index].item())
        ],
        "incoming_degree_by_tls": {
            tls_id: int(incoming_degree[index].item())
            for index, tls_id in enumerate(ordered_tls_ids)
        },
        "outgoing_degree_by_tls": {
            tls_id: int(outgoing_degree[index].item())
            for index, tls_id in enumerate(ordered_tls_ids)
        },
        "edge_rows": edge_rows,
        "max_edge_hops": hop_limit,
        "net_file": str(resolved_net_file),
        "topology_hash": topology_hash,
        "topology_source": "next_controlled_tls_directed_road_reachability_v107",
        "directed": True,
        "all_other_fallback": False,
    }
    return NextControlledTlsTopologyV107(
        tls_ids=ordered_tls_ids,
        outgoing_mask=outgoing_mask,
        incoming_mask=incoming_mask,
        hop_count=hop_count,
        topology_hash=topology_hash,
        diagnostics=diagnostics,
    )


__all__ = [
    "NextControlledTlsTopologyV107",
    "build_next_controlled_tls_topology_v107",
]


# ===== original module: state_features.py =====
DEFAULT_STATE_FEATURE_VERSION = "state_v0"
STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY = "state_v2_local_demand_summary"
STATE_FEATURE_VERSIONS = (
    "state_v0",
    "legacy",
    STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY,
)
STATE_FEATURE_V0_FIELD_NAMES = (
    "sim_time_norm",
    "phase_norm",
    "stop_total",
    "wait_total",
)
STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES = (
    "sim_time_norm",
    "phase_norm",
    "stop_total",
    "wait_total",
    "total_halt_norm",
    "total_wait_norm",
    "mean_halt_norm",
    "mean_wait_norm",
    "max_halt_norm",
    "max_wait_norm",
    "active_movement_count_norm",
    "demand_imbalance_norm",
)

_EPSILON = 1e-6
_HALT_SCALE = 10.0
_WAIT_SCALE = 100.0
_NORMALIZED_FIELD_NAMES = {
    "phase_norm",
    "total_halt_norm",
    "total_wait_norm",
    "mean_halt_norm",
    "mean_wait_norm",
    "max_halt_norm",
    "max_wait_norm",
    "active_movement_count_norm",
    "demand_imbalance_norm",
}


def validate_state_feature_version(state_feature_version: str | None) -> str:
    normalized_version = str(state_feature_version or DEFAULT_STATE_FEATURE_VERSION)
    if normalized_version == "legacy":
        normalized_version = DEFAULT_STATE_FEATURE_VERSION
    if normalized_version not in {DEFAULT_STATE_FEATURE_VERSION, STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY}:
        supported = ", ".join(STATE_FEATURE_VERSIONS)
        raise ValueError(
            "Unsupported state_feature_version "
            f"'{normalized_version}'. Supported versions: {supported}."
        )
    return normalized_version


def get_state_feature_schema(state_feature_version: str | None = None) -> list[str]:
    normalized_version = validate_state_feature_version(state_feature_version)
    if normalized_version == DEFAULT_STATE_FEATURE_VERSION:
        return list(STATE_FEATURE_V0_FIELD_NAMES)
    if normalized_version == STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY:
        return list(STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES)
    raise ValueError(f"Unhandled state_feature_version: {normalized_version}")


def get_state_dim(state_feature_version: str | None = None) -> int:
    return len(get_state_feature_schema(state_feature_version))


def build_tls_state_feature(
    *,
    tls_id: str,
    logic,
    state_feature_version: str | None = None,
) -> np.ndarray:
    resolved_tls_id = str(tls_id)
    current_phase_index = _safe_int(traci.trafficlight.getPhase(resolved_tls_id), default=0)
    num_phases = max(1, len(getattr(logic, "phases", [])))

    sim_time_norm = _sanitize_metric(traci.simulation.getTime()) / 100.0
    phase_norm = (
        float(current_phase_index) / float(num_phases - 1)
        if num_phases > 1
        else 0.0
    )

    controlled_lanes = _unique_preserve_order(
        [
            str(lane_id)
            for lane_id in list(traci.trafficlight.getControlledLanes(resolved_tls_id) or [])
            if str(lane_id)
        ]
    )
    stop_total = float(
        sum(_safe_lane_metric(lane_id, "halt_count") for lane_id in controlled_lanes)
    )
    wait_total = float(
        sum(_safe_lane_metric(lane_id, "waiting_time_total") for lane_id in controlled_lanes)
    )
    movement_snapshot = build_tls_movement_demand_snapshot(resolved_tls_id)

    return build_state_feature_from_components(
        state_feature_version=state_feature_version,
        sim_time_norm=sim_time_norm,
        phase_norm=phase_norm,
        stop_total=stop_total,
        wait_total=wait_total,
        movement_halt_totals=movement_snapshot["movement_halt_totals"],
        movement_wait_totals=movement_snapshot["movement_wait_totals"],
        movement_vehicle_totals=movement_snapshot["movement_vehicle_totals"],
    )


def build_state_feature_from_components(
    *,
    state_feature_version: str | None,
    sim_time_norm: float,
    phase_norm: float,
    stop_total: float,
    wait_total: float,
    movement_halt_totals=None,
    movement_wait_totals=None,
    movement_vehicle_totals=None,
) -> np.ndarray:
    normalized_version = validate_state_feature_version(state_feature_version)
    legacy_values = [
        _finite_or_zero(sim_time_norm),
        _finite_or_zero(phase_norm),
        _sanitize_metric(stop_total),
        _sanitize_metric(wait_total),
    ]
    if normalized_version == DEFAULT_STATE_FEATURE_VERSION:
        return np.asarray(legacy_values, dtype=np.float32)

    halt_values, wait_values, vehicle_values = _aligned_nonnegative_arrays(
        movement_halt_totals,
        movement_wait_totals,
        movement_vehicle_totals,
    )
    movement_count = int(halt_values.size)
    if movement_count == 0:
        demand_values = np.zeros(0, dtype=np.float64)
        active_count = 0
        halt_total = wait_total_raw = halt_mean = wait_mean = halt_max = wait_max = 0.0
    else:
        halt_total = float(halt_values.sum())
        wait_total_raw = float(wait_values.sum())
        halt_mean = float(halt_values.mean())
        wait_mean = float(wait_values.mean())
        halt_max = float(halt_values.max())
        wait_max = float(wait_values.max())
        active_count = int(
            np.count_nonzero(
                (halt_values > _EPSILON)
                | (wait_values > _EPSILON)
                | (vehicle_values > _EPSILON)
            )
        )
        halt_norm_by_movement = np.asarray(
            [_bounded_scale(value, _HALT_SCALE) for value in halt_values],
            dtype=np.float64,
        )
        wait_norm_by_movement = np.asarray(
            [_bounded_scale(value, _WAIT_SCALE) for value in wait_values],
            dtype=np.float64,
        )
        demand_values = np.maximum(halt_norm_by_movement, wait_norm_by_movement)

    demand_imbalance_norm = (
        _clamp01(float(demand_values.max() - demand_values.mean()))
        if demand_values.size
        else 0.0
    )
    state_values = legacy_values + [
        _bounded_scale(halt_total, _HALT_SCALE),
        _bounded_scale(wait_total_raw, _WAIT_SCALE),
        _bounded_scale(halt_mean, _HALT_SCALE),
        _bounded_scale(wait_mean, _WAIT_SCALE),
        _bounded_scale(halt_max, _HALT_SCALE),
        _bounded_scale(wait_max, _WAIT_SCALE),
        (float(active_count) / float(movement_count)) if movement_count > 0 else 0.0,
        demand_imbalance_norm,
    ]
    return np.asarray(state_values, dtype=np.float32)


def build_tls_movement_demand_snapshot(tls_id: str) -> dict[str, list[float]]:
    controlled_lanes_by_signal = [
        str(lane_id)
        for lane_id in list(traci.trafficlight.getControlledLanes(str(tls_id)) or [])
        if str(lane_id)
    ]
    try:
        controlled_links = list(traci.trafficlight.getControlledLinks(str(tls_id)) or [])
    except Exception:
        controlled_links = []

    signal_count = max(len(controlled_lanes_by_signal), len(controlled_links))
    halt_totals: list[float] = []
    wait_totals: list[float] = []
    vehicle_totals: list[float] = []
    for signal_index in range(signal_count):
        lane_ids = _lane_ids_for_signal_index(
            signal_index=signal_index,
            controlled_lanes_by_signal=controlled_lanes_by_signal,
            controlled_links=controlled_links,
        )
        halt_totals.append(
            float(sum(_safe_lane_metric(lane_id, "halt_count") for lane_id in lane_ids))
        )
        wait_totals.append(
            float(sum(_safe_lane_metric(lane_id, "waiting_time_total") for lane_id in lane_ids))
        )
        vehicle_totals.append(
            float(sum(_safe_lane_metric(lane_id, "vehicle_count") for lane_id in lane_ids))
        )
    return {
        "movement_halt_totals": halt_totals,
        "movement_wait_totals": wait_totals,
        "movement_vehicle_totals": vehicle_totals,
    }


def summarize_state_feature_array(
    *,
    state_samples,
    state_feature_version: str | None,
) -> list[dict[str, Any]]:
    normalized_version = validate_state_feature_version(state_feature_version)
    state_array = np.asarray(state_samples, dtype=np.float32)
    if state_array.ndim == 1:
        state_array = state_array.reshape(1, -1)
    if state_array.ndim != 2:
        raise ValueError(f"state_samples must have shape [N, state_dim], got {state_array.shape}.")

    state_dim = int(state_array.shape[1])
    schema = get_state_feature_schema(normalized_version)
    field_names = schema if state_dim == len(schema) else [f"state_field_{index}" for index in range(state_dim)]
    rows: list[dict[str, Any]] = []
    for field_index, field_name in enumerate(field_names):
        stats = _summarize_numeric_values(state_array[:, field_index])
        rows.append(
            {
                "state_feature_version": normalized_version,
                "state_dim": state_dim,
                "field_index": int(field_index),
                "field_name": str(field_name),
                **stats,
                "out_of_expected_range": _out_of_expected_range(
                    values=state_array[:, field_index],
                    field_name=str(field_name),
                ),
            }
        )
    return rows


def _summarize_numeric_values(values) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    record_count = int(array.size)
    nan_count = int(np.count_nonzero(np.isnan(array)))
    inf_count = int(np.count_nonzero(np.isinf(array)))
    finite_values = array[np.isfinite(array)]
    finite_count = int(finite_values.size)
    if finite_count == 0:
        return {
            "record_count": record_count,
            "min": "",
            "max": "",
            "mean": "",
            "std": "",
            "finite_count": 0,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "zero_count": 0,
            "zero_ratio": "",
        }
    zero_count = int(np.count_nonzero(np.abs(finite_values) <= _EPSILON))
    return {
        "record_count": record_count,
        "min": float(np.min(finite_values)),
        "max": float(np.max(finite_values)),
        "mean": float(np.mean(finite_values)),
        "std": float(np.std(finite_values)),
        "finite_count": finite_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_count": zero_count,
        "zero_ratio": float(zero_count / finite_count),
    }


def _out_of_expected_range(*, values, field_name: str) -> bool:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    finite_values = array[np.isfinite(array)]
    if int(finite_values.size) != int(array.size):
        return True
    if field_name in _NORMALIZED_FIELD_NAMES:
        return bool(np.any(finite_values < -_EPSILON) or np.any(finite_values > 1.0 + _EPSILON))
    if field_name in {"sim_time_norm", "stop_total", "wait_total"}:
        return bool(np.any(finite_values < -_EPSILON))
    return False


def _aligned_nonnegative_arrays(*arrays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sanitized = [_sanitize_array(array) for array in arrays]
    target_size = max((int(array.size) for array in sanitized), default=0)
    if target_size == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    padded_arrays = []
    for array in sanitized:
        padded = np.zeros(target_size, dtype=np.float64)
        padded[: int(array.size)] = array[:target_size]
        padded_arrays.append(padded)
    return padded_arrays[0], padded_arrays[1], padded_arrays[2]


def _sanitize_array(values) -> np.ndarray:
    if values is None:
        return np.zeros(0, dtype=np.float64)
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    array[~np.isfinite(array)] = 0.0
    array[array < 0.0] = 0.0
    return array


def _lane_ids_for_signal_index(
    *,
    signal_index: int,
    controlled_lanes_by_signal: list[str],
    controlled_links: list,
) -> list[str]:
    lane_ids = _extract_lane_ids_from_controlled_links(controlled_links, signal_index)
    if lane_ids:
        return lane_ids
    if signal_index < len(controlled_lanes_by_signal):
        lane_id = str(controlled_lanes_by_signal[signal_index] or "")
        if lane_id:
            return [lane_id]
    return []


def _safe_lane_metric(lane_id: str, metric_name: str) -> float:
    try:
        if metric_name == "halt_count":
            return _sanitize_metric(traci.lane.getLastStepHaltingNumber(lane_id))
        if metric_name == "waiting_time_total":
            return _sanitize_metric(traci.lane.getWaitingTime(lane_id))
        if metric_name == "vehicle_count":
            return _sanitize_metric(traci.lane.getLastStepVehicleNumber(lane_id))
    except Exception:
        return 0.0
    raise ValueError(f"Unsupported lane metric name: {metric_name}")


def _finite_or_zero(value) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric_value):
        return 0.0
    return numeric_value


def _clamp01(value: float) -> float:
    if not math.isfinite(float(value)):
        return 0.0
    return float(max(0.0, min(1.0, float(value))))


def _safe_int(value, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


# ===== original module: observation_tokens.py =====
import time
from formal_runtime.features.core import canonicalize_numpy_current_candidate

from formal_runtime.features.core import GREEN_SIGNALS
from formal_runtime.training.phase import (
    resolve_hard_min_durations_v162,
)
from formal_runtime.features.core import (
    DEFAULT_STATE_FEATURE_VERSION,
    STATE_FEATURE_V0_FIELD_NAMES,
    STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES,
    build_state_feature_from_components,
    build_tls_state_feature as build_versioned_tls_state_feature,
    get_state_feature_schema,
    summarize_state_feature_array,
    validate_state_feature_version,
)


STATE_FEATURE_FIELD_NAMES = STATE_FEATURE_V0_FIELD_NAMES
STATE_FEATURE_V2_FIELD_NAMES = STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES
STATE_SCHEMA_SOURCE = "SumoEnv.get_state"
STATE_FEATURE_CONSTRUCTION_LOCATIONS = (
    "sumo_env.py:73 SumoEnv.get_state returns np.float32 [sim_time_norm, phase_norm, stop_total, wait_total]",
    "train.py:176 _to_batch_tensors builds state_feat = torch.from_numpy(state).unsqueeze(0).float()",
    "train.py:183 _to_state_tensor builds state_feat = torch.from_numpy(state).unsqueeze(0).float()",
    "evaluate_checkpoint.py imports train._to_state_tensor/_to_batch_tensors for evaluation state_feat",
)

_V160_OBSERVATION_TIMING: dict[str, float] = {}
_LANE_VALUE_FIELD_NAMES = (
    "halt_count",
    "waiting_time_total",
    "vehicle_count",
    "queue_length_meters",
    "storage_capacity",
    "running_vehicle_space",
    "occupancy_ratio",
    "speed_ratio",
    "queue_storage_ratio",
)
_V160_CORE8_PLAN_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


class LaneMetricValueSnapshot(dict):
    """Scene-wide normalized lane values plus one dense numeric matrix."""

    def __init__(self, values: dict[str, dict[str, float]]) -> None:
        super().__init__(values)
        self.lane_ids = tuple(str(lane_id) for lane_id in self.keys())
        self.index_by_lane = {
            lane_id: index for index, lane_id in enumerate(self.lane_ids)
        }
        self.matrix = np.asarray(
            [
                [float(self[lane_id][field]) for field in _LANE_VALUE_FIELD_NAMES]
                for lane_id in self.lane_ids
            ],
            dtype=np.float64,
        )
        if self.matrix.size == 0:
            self.matrix = np.zeros((0, len(_LANE_VALUE_FIELD_NAMES)), dtype=np.float64)


def reset_v160_observation_timing() -> None:
    _V160_OBSERVATION_TIMING.clear()


def record_v160_observation_timing(name: str, seconds: float, count: int = 0) -> None:
    seconds_key = f"{str(name)}_seconds"
    _V160_OBSERVATION_TIMING[seconds_key] = float(
        _V160_OBSERVATION_TIMING.get(seconds_key, 0.0) + float(seconds)
    )
    if count:
        count_key = f"{str(name)}_count"
        _V160_OBSERVATION_TIMING[count_key] = int(
            _V160_OBSERVATION_TIMING.get(count_key, 0) + int(count)
        )


def get_v160_observation_timing() -> dict[str, float]:
    return dict(_V160_OBSERVATION_TIMING)

CURRENT5_MOVEMENT_TOKEN_VERSION = "current5"
UNICORN7_MOVEMENT_TOKEN_VERSION = "unicorn6_plus_current_served_v1"
QKV8_MOVEMENT_TOKEN_VERSION = "qkv8_movement_v1"
QKV8_MOVEMENT_TOKEN_VERSION_V2_1 = "qkv8_movement_v2_1"
QKV8_MOVEMENT_TOKEN_VERSION_V2_2 = "qkv8_movement_v2_2"
UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION = "updown_traffic_v3_core8"
UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_VERSION = "updown_traffic_core6_v1"
MOVEMENT_TOKEN_VERSION_CHOICES = (
    CURRENT5_MOVEMENT_TOKEN_VERSION,
    UNICORN7_MOVEMENT_TOKEN_VERSION,
    QKV8_MOVEMENT_TOKEN_VERSION,
    QKV8_MOVEMENT_TOKEN_VERSION_V2_1,
    QKV8_MOVEMENT_TOKEN_VERSION_V2_2,
    UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION,
    UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_VERSION,
)
NEIGHBOR_CONTEXT_MODE_OFF = "off"
NEIGHBOR_CONTEXT_MODE_ONE_HOP_MEAN_V1 = "one_hop_mean_v1"
NEIGHBOR_CONTEXT_MODES = (
    NEIGHBOR_CONTEXT_MODE_OFF,
    NEIGHBOR_CONTEXT_MODE_ONE_HOP_MEAN_V1,
)
CANDIDATE_MOVEMENT_RELATION_BY_SIGNAL = {
    "g": 1,
    "G": 2,
    "s": 3,
}

MOVEMENT_TOKEN_FIELD_NAMES = (
    "upstream_queue_ratio",
    "upstream_running_ratio",
    "upstream_wait_urgency",
    "downstream_blockage",
    "served_by_current_phase",
)
UNICORN7_MOVEMENT_TOKEN_FIELD_NAMES = (
    "in_queue_ratio",
    "out_queue_ratio",
    "in_running_ratio",
    "out_running_ratio",
    "in_occupancy_ratio",
    "out_occupancy_ratio",
    "served_by_current_phase",
)
QKV8_MOVEMENT_TOKEN_FIELD_NAMES = (
    "in_queue_ratio",
    "out_queue_ratio",
    "in_running_ratio",
    "out_running_ratio",
    "in_occupancy_ratio",
    "out_occupancy_ratio",
    "downstream_blockage",
    "served_by_current_phase",
)
QKV8_MOVEMENT_TOKEN_V2_1_FIELD_NAMES = (
    "in_queue_load",
    "out_queue_load",
    "in_wait_urgency",
    "out_wait_urgency",
    "in_running_space",
    "out_running_space",
    "downstream_blockage_load",
    "served_by_current_phase",
)
QKV8_MOVEMENT_TOKEN_V2_2_FIELD_NAMES = (
    "in_queue_log_load",
    "out_queue_log_load",
    "in_wait_urgency_fast",
    "out_wait_urgency_fast",
    "in_running_space_log",
    "out_running_space_log",
    "downstream_blockage_log_load",
    "served_by_current_phase",
)
UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_FIELD_NAMES = (
    "in_queue_load",
    "in_wait_urgency",
    "in_arrival_load",
    "in_time_loss_urgency",
    "out_queue_load",
    "out_occupancy_load",
    "downstream_receiving_capacity",
    "downstream_blocked_release_risk",
)
UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_FIELD_NAMES = (
    "in_queue_load",
    "in_wait_urgency",
    "in_arrival_load",
    "in_time_loss_urgency",
    "downstream_receiving_capacity",
    "downstream_blocked_release_risk",
)
ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES = (
    "neighbor_downstream_queue_mean",
    "neighbor_downstream_occupancy_mean",
    "neighbor_downstream_running_mean",
    "neighbor_downstream_blockage_mean",
    "neighbor_receiving_coverage",
    "neighbor_served_movement_share",
)
MOVEMENT_TOKEN_FIELDS_BY_VERSION = {
    CURRENT5_MOVEMENT_TOKEN_VERSION: MOVEMENT_TOKEN_FIELD_NAMES,
    UNICORN7_MOVEMENT_TOKEN_VERSION: UNICORN7_MOVEMENT_TOKEN_FIELD_NAMES,
    QKV8_MOVEMENT_TOKEN_VERSION: QKV8_MOVEMENT_TOKEN_FIELD_NAMES,
    QKV8_MOVEMENT_TOKEN_VERSION_V2_1: QKV8_MOVEMENT_TOKEN_V2_1_FIELD_NAMES,
    QKV8_MOVEMENT_TOKEN_VERSION_V2_2: QKV8_MOVEMENT_TOKEN_V2_2_FIELD_NAMES,
    UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION: UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_FIELD_NAMES,
    UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_VERSION: UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_FIELD_NAMES,
}
MOVEMENT_TOKEN_FIELD_AVAILABILITY = {
    "upstream_queue_ratio": "available",
    "upstream_running_ratio": "available",
    "upstream_wait_urgency": "available",
    "downstream_blockage": "available",
    "in_queue_ratio": "available",
    "out_queue_ratio": "available",
    "in_running_ratio": "available",
    "out_running_ratio": "available",
    "in_occupancy_ratio": "available",
    "out_occupancy_ratio": "available",
    "in_queue_log_load": "available",
    "out_queue_log_load": "available",
    "in_wait_urgency_fast": "available",
    "out_wait_urgency_fast": "available",
    "in_running_space_log": "available",
    "out_running_space_log": "available",
    "downstream_blockage_log_load": "available",
    "in_arrival_load": "available",
    "in_time_loss_urgency": "available",
    "out_occupancy_load": "available",
    "downstream_receiving_capacity": "available",
    "downstream_blocked_release_risk": "available",
    "served_by_current_phase": "available",
}

_EPSILON = 1e-6
_HALT_SCALE = 10.0
_QUEUE_LENGTH_SCALE = 50.0
_WAIT_SCALE = 100.0
_VEHICLE_SCALE = 10.0
_QUEUE_SPEED_THRESHOLD = 0.1
_DEFAULT_QUEUE_VEHICLE_LENGTH_METERS = 5.0
_DEFAULT_LANE_STORAGE_METERS = 75.0
_WAIT_URGENCY_REFERENCE = 60.0
_FAST_WAIT_URGENCY_REFERENCE = 20.0
_LOG_LOAD_REFERENCE = 0.005


@dataclass(frozen=True)
class TlsStaticContext:
    tls_id: str
    program_id: str
    candidate_phase_ids: np.ndarray
    phase_states_by_id: dict[int, str]
    phase_durations_by_id: dict[int, float]
    phase_summary_by_id: dict[int, dict[str, Any]]
    phase_green_mask_by_id: dict[int, list[float]]
    controlled_lanes_by_signal: list[str]
    controlled_links: list
    unique_controlled_lanes: list[str]
    movement_ids: list[str]
    movement_names: list[str]
    movement_lane_ids: list[list[str]]
    movement_receiving_lane_ids: list[list[str]]
    movement_link_counts: list[int]
    max_state_len: int
    candidate_movement_mask_template: np.ndarray
    phase_min_durations_by_id: dict[int, float] | None = None
    phase_next_by_id: dict[int, list[int]] | None = None
    legal_candidate_phase_ids: np.ndarray | None = None
    candidate_movement_relation_template: np.ndarray | None = None


def build_tls_static_context_from_parts(
    *,
    tls_id: str,
    program_id: str,
    phase_states_by_id: dict[int, str],
    phase_durations_by_id: dict[int, float] | None,
    phase_min_durations_by_id: dict[int, float] | None = None,
    phase_next_by_id: dict[int, list[int]] | None = None,
    legal_candidate_phase_ids: list[int] | np.ndarray | None = None,
    controlled_lanes_by_signal: list[str],
    controlled_links: list,
) -> TlsStaticContext:
    from semantic_interface.semantic_adapter import summarize_phase_state
    from formal_runtime.features.core import build_green_mask

    normalized_phase_states = {
        int(phase_id): str(phase_state or "")
        for phase_id, phase_state in dict(phase_states_by_id or {}).items()
    }
    normalized_phase_durations = {
        int(phase_id): float(phase_durations_by_id.get(phase_id, 0.0) or 0.0)
        for phase_id in normalized_phase_states
    }
    normalized_phase_min_durations = {
        int(phase_id): float((phase_min_durations_by_id or {}).get(phase_id, 0.0) or 0.0)
        for phase_id in normalized_phase_states
    }
    # SUMO Phase.next is optional.  Keep only explicit, valid edges; an empty
    # mapping deliberately means "use the program's ordinary sequential order".
    normalized_phase_next = {
        int(phase_id): [
            int(next_phase)
            for next_phase in list(next_values or [])
            if int(next_phase) in normalized_phase_states
        ]
        for phase_id, next_values in dict(phase_next_by_id or {}).items()
        if int(phase_id) in normalized_phase_states and list(next_values or [])
    }
    normalized_controlled_lanes = [
        str(lane_id)
        for lane_id in list(controlled_lanes_by_signal or [])
        if str(lane_id)
    ]
    normalized_controlled_links = list(controlled_links or [])
    candidate_phase_ids = np.asarray(
        sorted(normalized_phase_states.keys()),
        dtype=np.int32,
    )
    if legal_candidate_phase_ids is None:
        normalized_legal_candidate_phase_ids = candidate_phase_ids.copy()
    else:
        normalized_legal_candidate_phase_ids = np.asarray(
            [
                int(phase_id)
                for phase_id in list(legal_candidate_phase_ids)
                if int(phase_id) in normalized_phase_states
            ],
            dtype=np.int32,
        )
    max_state_len = max(
        [len(phase_state) for phase_state in normalized_phase_states.values()] or [0]
    )
    max_signal_count = _infer_signal_count(
        phase_states_by_id=normalized_phase_states,
        controlled_lanes_by_signal=normalized_controlled_lanes,
        controlled_links=normalized_controlled_links,
    )
    movement_ids: list[str] = []
    movement_names: list[str] = []
    movement_lane_ids: list[list[str]] = []
    movement_receiving_lane_ids: list[list[str]] = []
    movement_link_counts: list[int] = []
    for signal_index in range(max_signal_count):
        lane_ids = _lane_ids_for_signal_index(
            signal_index=signal_index,
            controlled_lanes_by_signal=normalized_controlled_lanes,
            controlled_links=normalized_controlled_links,
        )
        movement_ids.append(f"signal_{signal_index}")
        movement_names.append(
            f"signal_{signal_index}:{','.join(lane_ids) if lane_ids else 'no_lane_group'}"
        )
        movement_lane_ids.append(list(lane_ids))
        movement_receiving_lane_ids.append(
            _receiving_lane_ids_for_signal_index(
                controlled_links=normalized_controlled_links,
                signal_index=signal_index,
            )
        )
        movement_link_counts.append(
            int(_link_count_for_signal_index(normalized_controlled_links, signal_index))
        )
    unique_controlled_lanes = _collect_lane_ids_from_signal_groups(
        controlled_lanes_by_signal=normalized_controlled_lanes,
        controlled_links=normalized_controlled_links,
    )
    phase_summary_by_id = {
        int(phase_id): summarize_phase_state(phase_state)
        for phase_id, phase_state in normalized_phase_states.items()
    }
    phase_green_mask_by_id = {
        int(phase_id): build_green_mask(phase_state, max_state_len)
        for phase_id, phase_state in normalized_phase_states.items()
    }
    candidate_movement_relation_template = np.zeros(
        (len(candidate_phase_ids), len(movement_ids)),
        dtype=np.int64,
    )
    for phase_row_index, phase_id in enumerate(candidate_phase_ids.tolist()):
        phase_state = normalized_phase_states.get(int(phase_id), "")
        for token_index in range(len(movement_ids)):
            if token_index < len(phase_state):
                candidate_movement_relation_template[phase_row_index, token_index] = (
                    CANDIDATE_MOVEMENT_RELATION_BY_SIGNAL.get(phase_state[token_index], 0)
                )
    candidate_movement_mask_template = candidate_movement_relation_template > 0
    return TlsStaticContext(
        tls_id=str(tls_id),
        program_id=str(program_id),
        candidate_phase_ids=candidate_phase_ids,
        phase_states_by_id=normalized_phase_states,
        phase_durations_by_id=normalized_phase_durations,
        phase_summary_by_id=phase_summary_by_id,
        phase_green_mask_by_id=phase_green_mask_by_id,
        controlled_lanes_by_signal=normalized_controlled_lanes,
        controlled_links=normalized_controlled_links,
        unique_controlled_lanes=unique_controlled_lanes,
        movement_ids=movement_ids,
        movement_names=movement_names,
        movement_lane_ids=movement_lane_ids,
        movement_receiving_lane_ids=movement_receiving_lane_ids,
        movement_link_counts=movement_link_counts,
        max_state_len=int(max_state_len),
        candidate_movement_mask_template=candidate_movement_mask_template,
        phase_min_durations_by_id=normalized_phase_min_durations,
        phase_next_by_id=normalized_phase_next,
        legal_candidate_phase_ids=normalized_legal_candidate_phase_ids,
        candidate_movement_relation_template=candidate_movement_relation_template,
    )


def build_tls_static_context(
    env,
    tls_id: str,
) -> TlsStaticContext:
    resolved_tls_id = str(tls_id)
    logic = env._get_active_logic(resolved_tls_id)
    phase_states_by_id = {
        int(phase_id): str(getattr(phase, "state", "") or "")
        for phase_id, phase in enumerate(getattr(logic, "phases", []))
    }
    phase_durations_by_id = {
        int(phase_id): float(getattr(phase, "duration", 0.0) or 0.0)
        for phase_id, phase in enumerate(getattr(logic, "phases", []))
    }
    raw_phase_min_durations_by_id = {
        int(phase_id): float(getattr(phase, "minDur", 0.0) or 0.0)
        for phase_id, phase in enumerate(getattr(logic, "phases", []))
    }
    phase_min_durations_by_id = resolve_hard_min_durations_v162(
        logic_type=getattr(logic, "type", None),
        phase_states_by_id=phase_states_by_id,
        phase_durations_by_id=phase_durations_by_id,
        phase_min_durations_by_id=raw_phase_min_durations_by_id,
    )
    phase_next_by_id = {
        int(phase_id): [int(value) for value in list(getattr(phase, "next", []) or [])]
        for phase_id, phase in enumerate(getattr(logic, "phases", []))
        if list(getattr(phase, "next", []) or [])
    }
    controlled_lanes_by_signal = list(
        traci.trafficlight.getControlledLanes(resolved_tls_id) or []
    )
    try:
        controlled_links = list(
            traci.trafficlight.getControlledLinks(resolved_tls_id) or []
        )
    except Exception:
        controlled_links = []
    return build_tls_static_context_from_parts(
        tls_id=resolved_tls_id,
        program_id=str(getattr(logic, "programID", "")),
        phase_states_by_id=phase_states_by_id,
        phase_durations_by_id=phase_durations_by_id,
        phase_min_durations_by_id=phase_min_durations_by_id,
        phase_next_by_id=phase_next_by_id,
        controlled_lanes_by_signal=controlled_lanes_by_signal,
        controlled_links=controlled_links,
    )


def get_tls_static_context(
    env,
    tls_id: str,
    *,
    use_cache: bool = True,
) -> TlsStaticContext:
    resolved_tls_id = str(tls_id)
    cache = getattr(env, "_tls_static_context_cache", None)
    if use_cache and isinstance(cache, dict) and resolved_tls_id in cache:
        return cache[resolved_tls_id]
    static_context = build_tls_static_context(env, resolved_tls_id)
    if use_cache:
        if not isinstance(cache, dict):
            cache = {}
        cache[resolved_tls_id] = static_context
        setattr(env, "_tls_static_context_cache", cache)
    return static_context


def build_lane_metric_snapshot(
    *,
    lane_ids: list[str],
    lane_metric_reader=None,
    subscription_owner=None,
) -> dict[str, dict[str, float]]:
    normalized_lane_ids = _unique_preserve_order(
        [str(value) for value in lane_ids if str(value)]
    )
    if lane_metric_reader is None and subscription_owner is not None:
        subscribed = _build_v160_subscribed_lane_metric_snapshot(
            lane_ids=normalized_lane_ids,
            subscription_owner=subscription_owner,
        )
        if subscribed is not None:
            return subscribed
    reader = lane_metric_reader or _read_lane_metrics
    snapshot: dict[str, dict[str, float]] = {}
    for lane_id in normalized_lane_ids:
        snapshot[lane_id] = {
            key: _sanitize_metric(value)
            for key, value in dict(reader(lane_id) or {}).items()
        }
    return snapshot


def build_tls_lane_metric_snapshot(
    *,
    static_contexts: list[TlsStaticContext],
    lane_metric_reader=None,
    subscription_owner=None,
) -> dict[str, dict[str, float]]:
    lane_ids: list[str] = []
    for static_context in static_contexts:
        lane_ids.extend(static_context.unique_controlled_lanes)
        for receiving_lane_ids in static_context.movement_receiving_lane_ids:
            lane_ids.extend(receiving_lane_ids)
    return build_lane_metric_snapshot(
        lane_ids=lane_ids,
        lane_metric_reader=lane_metric_reader,
        subscription_owner=subscription_owner,
    )


def audit_state_feature_schema(
    *,
    state_samples,
    scenario: str,
    controlled_tls_id: str,
    num_tls_in_network: int,
    all_tls_ids: list[str],
    state_schema_source: str = STATE_SCHEMA_SOURCE,
    state_feature_version: str = DEFAULT_STATE_FEATURE_VERSION,
) -> list[dict[str, Any]]:
    normalized_state_feature_version = validate_state_feature_version(state_feature_version)
    state_array = np.asarray(state_samples, dtype=np.float32)
    if state_array.ndim == 1:
        state_array = state_array.reshape(1, -1)
    if state_array.ndim != 2:
        raise ValueError(f"state_samples must have shape [N, state_dim], got {state_array.shape}.")

    state_dim = int(state_array.shape[1])
    field_names = _state_field_names_for_dim(
        state_dim,
        state_feature_version=normalized_state_feature_version,
    )
    summary_rows = summarize_state_feature_array(
        state_samples=state_array,
        state_feature_version=normalized_state_feature_version,
    )
    rows: list[dict[str, Any]] = []
    for field_index, field_name in enumerate(field_names):
        stats = {
            key: value
            for key, value in summary_rows[field_index].items()
            if key not in {"state_feature_version", "state_dim", "field_index", "field_name"}
        }
        rows.append(
            {
                "scenario": str(scenario),
                "controlled_tls_id": str(controlled_tls_id),
                "num_tls_in_network": int(num_tls_in_network),
                "all_tls_ids": "|".join(str(value) for value in all_tls_ids),
                "control_scope": "single_controlled_tls",
                "can_split_by_tls": False,
                "state_schema_source": str(state_schema_source),
                "state_feat_construct_locations": " || ".join(STATE_FEATURE_CONSTRUCTION_LOCATIONS),
                "state_feature_version": normalized_state_feature_version,
                "state_dim": state_dim,
                "field_index": int(field_index),
                "field_name": field_name,
                **stats,
            }
        )
    return rows


def build_tls_state_feature(
    env,
    tls_id: str,
    state_feature_version: str = DEFAULT_STATE_FEATURE_VERSION,
    *,
    static_context: TlsStaticContext | None = None,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
    current_phase_id: int | None = None,
    movement_tokens_result: dict[str, Any] | None = None,
) -> np.ndarray:
    resolved_tls_id = str(tls_id)
    if (
        static_context is None
        and lane_metric_snapshot is None
        and current_phase_id is None
        and movement_tokens_result is None
    ):
        logic = env._get_active_logic(resolved_tls_id)
        return build_versioned_tls_state_feature(
            tls_id=resolved_tls_id,
            logic=logic,
            state_feature_version=state_feature_version,
        )
    resolved_static_context = static_context or get_tls_static_context(env, resolved_tls_id)
    resolved_current_phase_id = (
        _safe_int(traci.trafficlight.getPhase(resolved_tls_id), default=0)
        if current_phase_id is None
        else _safe_int(current_phase_id, default=0)
    )
    resolved_lane_metric_snapshot = lane_metric_snapshot or build_lane_metric_snapshot(
        lane_ids=resolved_static_context.unique_controlled_lanes,
    )
    resolved_movement_tokens_result = movement_tokens_result or build_movement_tokens(
        env,
        tls_id=resolved_tls_id,
        static_context=resolved_static_context,
        lane_metric_snapshot=resolved_lane_metric_snapshot,
        current_phase_id=resolved_current_phase_id,
    )
    num_phases = max(1, len(resolved_static_context.phase_states_by_id))
    sim_time_norm = _sanitize_metric(traci.simulation.getTime()) / 100.0
    phase_norm = (
        float(resolved_current_phase_id) / float(num_phases - 1)
        if num_phases > 1
        else 0.0
    )
    stop_total = float(
        sum(
            _sanitize_metric(
                resolved_lane_metric_snapshot.get(lane_id, {}).get("halt_count", 0.0)
            )
            for lane_id in resolved_static_context.unique_controlled_lanes
        )
    )
    wait_total = float(
        sum(
            _sanitize_metric(
                resolved_lane_metric_snapshot.get(lane_id, {}).get(
                    "waiting_time_total",
                    0.0,
                )
            )
            for lane_id in resolved_static_context.unique_controlled_lanes
        )
    )
    return build_state_feature_from_components(
        state_feature_version=state_feature_version,
        sim_time_norm=sim_time_norm,
        phase_norm=phase_norm,
        stop_total=stop_total,
        wait_total=wait_total,
        movement_halt_totals=resolved_movement_tokens_result.get(
            "movement_halt_totals",
            [],
        ),
        movement_wait_totals=resolved_movement_tokens_result.get(
            "movement_wait_totals",
            [],
        ),
        movement_vehicle_totals=resolved_movement_tokens_result.get(
            "movement_vehicle_totals",
            [],
        ),
    )


def build_tls_multi_control_observation(
    env,
    tls_id: str,
    *,
    candidate_feature_version: str = "v2",
    semantic_mask_mode: str = "strict",
    candidate_set_mode: str = "all_phases",
    state_feature_version: str = DEFAULT_STATE_FEATURE_VERSION,
    static_context: TlsStaticContext | None = None,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
    lane_metric_values_snapshot: dict[str, dict[str, float]] | None = None,
    precomputed_movement_tokens_result: dict[str, Any] | None = None,
    movement_service_age_by_id: dict[str, float] | None = None,
    recently_active_movement_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    recent_activity_age_by_movement_id: dict[str, float] | None = None,
    recent_activity_window: int | None = None,
    movement_feature_group: str | None = None,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
    neighbor_context_mode: str = NEIGHBOR_CONTEXT_MODE_OFF,
) -> dict[str, Any]:
    from semantic_interface.semantic_adapter import build_semantic_candidate_phases

    total_started = time.perf_counter()
    resolved_tls_id = str(tls_id)
    normalized_state_feature_version = validate_state_feature_version(state_feature_version)
    resolved_static_context = static_context or get_tls_static_context(
        env,
        resolved_tls_id,
    )
    phase_started = time.perf_counter()
    resolved_current_phase_id = _safe_int(
        traci.trafficlight.getPhase(resolved_tls_id),
        default=0,
    )
    record_v160_observation_timing(
        "tls_current_phase", time.perf_counter() - phase_started, 1
    )
    resolved_lane_metric_snapshot = lane_metric_snapshot or build_lane_metric_snapshot(
        lane_ids=resolved_static_context.unique_controlled_lanes,
    )
    movement_started = time.perf_counter()
    movement_tokens_result = (
        precomputed_movement_tokens_result
        if precomputed_movement_tokens_result is not None
        else build_movement_tokens(
            env,
            tls_id=resolved_tls_id,
            static_context=resolved_static_context,
            lane_metric_snapshot=resolved_lane_metric_snapshot,
            current_phase_id=resolved_current_phase_id,
            movement_token_version=movement_token_version,
            lane_metric_values_snapshot=lane_metric_values_snapshot,
        )
    )
    record_v160_observation_timing(
        "tls_movement_tokens", time.perf_counter() - movement_started, 1
    )
    state_started = time.perf_counter()
    state_feat = build_tls_state_feature(
        env,
        resolved_tls_id,
        state_feature_version=normalized_state_feature_version,
        static_context=resolved_static_context,
        lane_metric_snapshot=resolved_lane_metric_snapshot,
        current_phase_id=resolved_current_phase_id,
        movement_tokens_result=movement_tokens_result,
    )
    record_v160_observation_timing(
        "tls_state_feature", time.perf_counter() - state_started, 1
    )
    semantic_started = time.perf_counter()
    semantic_candidates = build_semantic_candidate_phases(
        _TLSProxyEnv(resolved_tls_id),
        semantic_mask_mode=semantic_mask_mode,
        candidate_set_mode=candidate_set_mode,
        candidate_feature_version=candidate_feature_version,
        static_context=resolved_static_context,
        lane_metric_snapshot=resolved_lane_metric_snapshot,
        current_phase_id=resolved_current_phase_id,
        movement_service_age_by_id=movement_service_age_by_id,
        recently_active_movement_ids=recently_active_movement_ids,
        recent_activity_age_by_movement_id=recent_activity_age_by_movement_id,
        recent_activity_window=recent_activity_window,
        movement_feature_group=movement_feature_group,
        movement_tokens_result=movement_tokens_result,
    )
    record_v160_observation_timing(
        "tls_semantic_candidates", time.perf_counter() - semantic_started, 1
    )
    cand_feat = np.asarray(semantic_candidates["cand_feat"], dtype=np.float32)
    cand_mask = np.asarray(semantic_candidates["cand_mask"], dtype=np.bool_)
    candidate_phase_ids = np.asarray(semantic_candidates["candidate_phase_ids"], dtype=np.int32)
    debug_info = dict(semantic_candidates.get("debug_info", {}))
    relation_started = time.perf_counter()
    relation_result = build_candidate_movement_mask(
        candidate_phase_ids=candidate_phase_ids,
        phase_states_by_id=resolved_static_context.phase_states_by_id,
        movement_token_count=int(movement_tokens_result["movement_token_count"]),
        movement_ids=list(movement_tokens_result["movement_ids"]),
        static_context=resolved_static_context,
    )
    neighbor_context_result = build_candidate_movement_neighbor_context(
        candidate_movement_mask=relation_result["candidate_movement_mask"],
        movement_receiving_lane_ids=movement_tokens_result["movement_receiving_lane_ids"],
        lane_metrics_by_id=resolved_lane_metric_snapshot,
        neighbor_context_mode=neighbor_context_mode,
    )
    compare_result = compare_candidate_movement_mask_to_cand_feat(
        candidate_movement_mask=relation_result["candidate_movement_mask"],
        cand_feat=cand_feat,
        feature_schema=debug_info.get("feature_schema", []),
    )
    record_v160_observation_timing(
        "tls_relation_context", time.perf_counter() - relation_started, 1
    )
    result = {
        "tls_id": resolved_tls_id,
        "current_phase_id": int(resolved_current_phase_id),
        "state_feat": state_feat,
        "movement_tokens": movement_tokens_result["movement_tokens"],
        "movement_token_mask": movement_tokens_result["movement_token_mask"],
        "movement_ids": movement_tokens_result["movement_ids"],
        "movement_names": movement_tokens_result["movement_names"],
        "movement_token_field_names": movement_tokens_result["movement_token_field_names"],
        "field_availability": movement_tokens_result["field_availability"],
        "movement_token_count": int(movement_tokens_result["movement_token_count"]),
        "movement_token_feature_dim": int(movement_tokens_result["movement_token_feature_dim"]),
        "movement_token_version": movement_tokens_result.get("movement_token_version", movement_token_version),
        "movement_lane_ids": movement_tokens_result["movement_lane_ids"],
        "movement_receiving_lane_ids": movement_tokens_result["movement_receiving_lane_ids"],
        "receiving_segment_lane_ids": movement_tokens_result["receiving_segment_lane_ids"],
        "movement_halt_totals": list(
            movement_tokens_result.get(
                "movement_halt_totals",
                [0.0] * int(movement_tokens_result["movement_token_count"]),
            )
        ),
        "movement_queue_length_totals": list(
            movement_tokens_result.get(
                "movement_queue_length_totals",
                [0.0] * int(movement_tokens_result["movement_token_count"]),
            )
        ),
        "movement_wait_totals": list(
            movement_tokens_result.get(
                "movement_wait_totals",
                [0.0] * int(movement_tokens_result["movement_token_count"]),
            )
        ),
        "movement_vehicle_totals": list(
            movement_tokens_result.get(
                "movement_vehicle_totals",
                [0.0] * int(movement_tokens_result["movement_token_count"]),
            )
        ),
        "movement_incoming_demand_totals": movement_tokens_result["movement_incoming_demand_totals"],
        "movement_allocated_upstream_storage_totals": list(movement_tokens_result.get("movement_allocated_upstream_storage_totals", [])),
        "movement_allocated_running_space_totals": list(movement_tokens_result.get("movement_allocated_running_space_totals", [])),
        "movement_queue_storage_ratios": list(movement_tokens_result.get("movement_queue_storage_ratios", [])),
        "movement_upstream_running_ratios": list(movement_tokens_result.get("movement_upstream_running_ratios", [])),
        "movement_wait_urgency_values": list(movement_tokens_result.get("movement_wait_urgency_values", [])),
        "movement_downstream_blockage_values": list(movement_tokens_result.get("movement_downstream_blockage_values", [])),
        "movement_incoming_demand_total": float(movement_tokens_result["movement_incoming_demand_total"]),
        "deduped_incoming_demand_total": float(movement_tokens_result["deduped_incoming_demand_total"]),
        "movement_incoming_demand_duplicate_factor": float(
            movement_tokens_result["movement_incoming_demand_duplicate_factor"]
        ),
        "outgoing_data_coverage": float(movement_tokens_result["outgoing_data_coverage"]),
        "receiving_segment_valid_count": int(movement_tokens_result["receiving_segment_valid_count"]),
        "cand_feat": cand_feat,
        "cand_mask": cand_mask,
        "candidate_phase_ids": candidate_phase_ids,
        "candidate_movement_mask": relation_result["candidate_movement_mask"],
        "candidate_movement_relation": relation_result["candidate_movement_relation"],
        "neighbor_context_mode": neighbor_context_result["neighbor_context_mode"],
        "candidate_movement_context": neighbor_context_result["candidate_movement_context"],
        "candidate_movement_context_field_names": neighbor_context_result[
            "candidate_movement_context_field_names"
        ],
        "candidate_movement_context_dim": int(neighbor_context_result["candidate_movement_context_dim"]),
        "candidate_movement_context_diagnostics": dict(
            neighbor_context_result.get("candidate_movement_context_diagnostics", {})
        ),
        "candidate_served_movement_ids": relation_result["candidate_served_movement_ids"],
        "candidate_phase_states": relation_result["candidate_phase_states"],
        "green_mask_mismatch_count": int(compare_result["green_mask_mismatch_count"]),
        "green_mask_compared_count": int(compare_result["green_mask_compared_count"]),
        "missing_green_field_count": int(compare_result["missing_green_field_count"]),
        "mask_mismatch": bool(compare_result["mask_mismatch"]),
        "feature_schema": list(debug_info.get("feature_schema", [])),
        "debug_info": debug_info,
        "generic_movement_token_feature_diagnostics": dict(
            debug_info.get("generic_movement_token_feature_diagnostics", {})
        ),
        "movement_additive_feature_diagnostics": dict(
            debug_info.get("movement_additive_feature_diagnostics", {})
        ),
        "movement_feature_group": str(debug_info.get("movement_feature_group", movement_feature_group or "all")),
        "recently_active_movement_ids": [
            str(movement_id)
            for movement_id in list(recently_active_movement_ids or [])
            if str(movement_id)
        ],
        "recent_activity_age_by_movement_id": {
            str(movement_id): float(age)
            for movement_id, age in dict(recent_activity_age_by_movement_id or {}).items()
            if str(movement_id)
        },
        "recent_activity_window": int(recent_activity_window or 0),
        "base_candidate_feature_dim": int(debug_info.get("base_candidate_feature_dim", cand_feat.shape[1] if cand_feat.ndim == 2 else 0)),
        "added_feature_dim": int(debug_info.get("added_feature_dim", 0)),
        "final_candidate_feature_dim": int(debug_info.get("final_candidate_feature_dim", cand_feat.shape[1] if cand_feat.ndim == 2 else 0)),
        "candidate_feature_version": str(candidate_feature_version),
        "semantic_mask_mode": str(semantic_mask_mode),
        "candidate_set_mode": str(candidate_set_mode),
        "phase_states_by_id": resolved_static_context.phase_states_by_id,
        "phase_min_durations_by_id": dict(
            getattr(resolved_static_context, "phase_min_durations_by_id", {}) or {}
        ),
        "phase_next_by_id": dict(
            getattr(resolved_static_context, "phase_next_by_id", {}) or {}
        ),
        "state_feature_version": normalized_state_feature_version,
        "state_field_names": get_state_feature_schema(normalized_state_feature_version),
        "controlled_lane_ids": list(resolved_static_context.unique_controlled_lanes),
        "program_id": str(resolved_static_context.program_id),
    }
    record_v160_observation_timing(
        "tls_total", time.perf_counter() - total_started, 1
    )
    return result


def build_movement_tokens(
    env,
    tls_id: str | None = None,
    *,
    static_context: TlsStaticContext | None = None,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
    lane_metric_values_snapshot: dict[str, dict[str, float]] | None = None,
    current_phase_id: int | None = None,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
) -> dict[str, Any]:
    resolved_tls_id = str(tls_id or env.get_tls_id())
    resolved_static_context = static_context or get_tls_static_context(env, resolved_tls_id)
    resolved_current_phase_id = (
        _safe_int(traci.trafficlight.getPhase(resolved_tls_id), default=0)
        if current_phase_id is None
        else _safe_int(current_phase_id, default=0)
    )
    lane_metrics_by_id = lane_metric_snapshot or build_lane_metric_snapshot(
        lane_ids=resolved_static_context.unique_controlled_lanes,
    )

    return build_movement_tokens_from_snapshot(
        phase_states_by_id=resolved_static_context.phase_states_by_id,
        current_phase_id=resolved_current_phase_id,
        controlled_lanes_by_signal=resolved_static_context.controlled_lanes_by_signal,
        controlled_links=resolved_static_context.controlled_links,
        lane_metrics_by_id=lane_metrics_by_id,
        movement_ids=resolved_static_context.movement_ids,
        movement_names=resolved_static_context.movement_names,
        movement_lane_ids=resolved_static_context.movement_lane_ids,
        movement_receiving_lane_ids=resolved_static_context.movement_receiving_lane_ids,
        movement_link_counts=resolved_static_context.movement_link_counts,
        movement_token_version=movement_token_version,
        lane_metric_values_snapshot=lane_metric_values_snapshot,
    )


def get_movement_tokens(
    env,
    tls_id: str | None = None,
    *,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
) -> dict[str, Any]:
    return build_movement_tokens(env, tls_id=tls_id, movement_token_version=movement_token_version)


def audit_movement_tokens(
    env,
    tls_id: str | None = None,
    *,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
) -> dict[str, Any]:
    return build_movement_tokens(env, tls_id=tls_id, movement_token_version=movement_token_version)


def build_movement_tokens_from_snapshot(
    *,
    phase_states_by_id: dict[int, str],
    current_phase_id: int,
    controlled_lanes_by_signal: list[str],
    controlled_links: list,
    lane_metrics_by_id: dict[str, dict[str, float]],
    movement_ids: list[str] | None = None,
    movement_names: list[str] | None = None,
    movement_lane_ids: list[list[str]] | None = None,
    movement_receiving_lane_ids: list[list[str]] | None = None,
    movement_link_counts: list[int] | None = None,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
    lane_metric_values_snapshot: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    normalized_phase_states = {
        int(phase_id): str(phase_state or "")
        for phase_id, phase_state in dict(phase_states_by_id).items()
    }
    controlled_lanes_by_signal = [
        str(lane_id)
        for lane_id in list(controlled_lanes_by_signal or [])
        if str(lane_id)
    ]
    controlled_links = list(controlled_links or [])
    lane_metrics_by_id = {
        str(lane_id): metrics
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    normalized_movement_token_version = validate_movement_token_version(movement_token_version)
    movement_token_field_names = MOVEMENT_TOKEN_FIELDS_BY_VERSION[normalized_movement_token_version]

    current_phase_state = normalized_phase_states.get(int(current_phase_id), "")
    resolved_movement_ids = list(movement_ids or [])
    resolved_movement_names = list(movement_names or [])
    resolved_movement_lane_ids = [list(value) for value in list(movement_lane_ids or [])]
    resolved_movement_receiving_lane_ids = [
        list(value) for value in list(movement_receiving_lane_ids or [])
    ]
    resolved_movement_link_counts = [int(value) for value in list(movement_link_counts or [])]
    if not resolved_movement_lane_ids:
        max_signal_count = _infer_signal_count(
            phase_states_by_id=normalized_phase_states,
            controlled_lanes_by_signal=controlled_lanes_by_signal,
            controlled_links=controlled_links,
        )
        for signal_index in range(max_signal_count):
            lane_ids = _lane_ids_for_signal_index(
                signal_index=signal_index,
                controlled_lanes_by_signal=controlled_lanes_by_signal,
                controlled_links=controlled_links,
            )
            resolved_movement_lane_ids.append(list(lane_ids))
            resolved_movement_receiving_lane_ids.append(
                _receiving_lane_ids_for_signal_index(
                    controlled_links=controlled_links,
                    signal_index=signal_index,
                )
            )
            resolved_movement_link_counts.append(
                int(_link_count_for_signal_index(controlled_links, signal_index))
            )
            resolved_movement_ids.append(f"signal_{signal_index}")
            resolved_movement_names.append(
                f"signal_{signal_index}:{','.join(lane_ids) if lane_ids else 'no_lane_group'}"
            )
    elif not resolved_movement_ids:
        resolved_movement_ids = [
            f"signal_{signal_index}"
            for signal_index in range(len(resolved_movement_lane_ids))
        ]
    elif len(resolved_movement_ids) != len(resolved_movement_lane_ids):
        raise ValueError(
            "movement_ids length must match movement_lane_ids length: "
            f"{len(resolved_movement_ids)} != {len(resolved_movement_lane_ids)}."
        )
    if not resolved_movement_names:
        resolved_movement_names = [
            f"signal_{signal_index}:{','.join(lane_ids) if lane_ids else 'no_lane_group'}"
            for signal_index, lane_ids in enumerate(resolved_movement_lane_ids)
        ]
    if not resolved_movement_link_counts:
        resolved_movement_link_counts = [0] * len(resolved_movement_lane_ids)
    if not resolved_movement_receiving_lane_ids:
        resolved_movement_receiving_lane_ids = [
            _receiving_lane_ids_for_signal_index(
                controlled_links=controlled_links,
                signal_index=signal_index,
            )
            for signal_index in range(len(resolved_movement_lane_ids))
        ]
    if len(resolved_movement_names) != len(resolved_movement_lane_ids):
        raise ValueError(
            "movement_names length must match movement_lane_ids length: "
            f"{len(resolved_movement_names)} != {len(resolved_movement_lane_ids)}."
        )
    if len(resolved_movement_link_counts) != len(resolved_movement_lane_ids):
        raise ValueError(
            "movement_link_counts length must match movement_lane_ids length: "
            f"{len(resolved_movement_link_counts)} != {len(resolved_movement_lane_ids)}."
        )
    if len(resolved_movement_receiving_lane_ids) != len(resolved_movement_lane_ids):
        raise ValueError(
            "movement_receiving_lane_ids length must match movement_lane_ids length: "
            f"{len(resolved_movement_receiving_lane_ids)} != {len(resolved_movement_lane_ids)}."
        )
    if (
        normalized_movement_token_version
        == UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION
        and isinstance(lane_metric_values_snapshot, LaneMetricValueSnapshot)
    ):
        return _build_v160_core8_movement_tokens(
            values_snapshot=lane_metric_values_snapshot,
            movement_ids=resolved_movement_ids,
            movement_names=resolved_movement_names,
            movement_lane_ids=resolved_movement_lane_ids,
            movement_receiving_lane_ids=resolved_movement_receiving_lane_ids,
            movement_link_counts=resolved_movement_link_counts,
            movement_token_field_names=movement_token_field_names,
        )
    token_rows: list[list[float]] = []
    token_mask: list[bool] = []
    movement_halt_totals: list[float] = []
    movement_queue_length_totals: list[float] = []
    movement_wait_totals: list[float] = []
    movement_vehicle_totals: list[float] = []
    movement_incoming_demand_totals: list[float] = []
    movement_allocated_upstream_storage_totals: list[float] = []
    movement_allocated_running_space_totals: list[float] = []
    movement_queue_storage_ratios: list[float] = []
    movement_upstream_running_ratios: list[float] = []
    movement_wait_urgency_values: list[float] = []
    movement_downstream_blockage_values: list[float] = []
    receiving_segment_valid_count = 0
    movement_out_queue_storage_ratios: list[float] = []
    movement_in_running_ratios: list[float] = []
    movement_out_running_ratios: list[float] = []
    movement_in_occupancy_ratios: list[float] = []
    movement_out_occupancy_ratios: list[float] = []
    movement_missing_incoming_lane_metric_count = 0
    movement_missing_outgoing_lane_metric_count = 0

    incoming_lane_to_movement_count: dict[str, int] = {}
    for lane_ids in resolved_movement_lane_ids:
        for lane_id in _unique_preserve_order([str(value) for value in lane_ids if str(value)]):
            incoming_lane_to_movement_count[lane_id] = incoming_lane_to_movement_count.get(lane_id, 0) + 1
    outgoing_lane_to_movement_count: dict[str, int] = {}
    for receiving_lane_ids in resolved_movement_receiving_lane_ids:
        for lane_id in _unique_preserve_order([str(value) for value in receiving_lane_ids if str(value)]):
            outgoing_lane_to_movement_count[lane_id] = outgoing_lane_to_movement_count.get(lane_id, 0) + 1
    # Build only metrics touched by this TLS.  ``lane_metrics_by_id`` is the
    # scene-wide snapshot, so eagerly normalizing it once per TLS multiplies the
    # work by the number of intersections.  The lazy cache preserves identical
    # token values while each referenced lane is normalized at most once here.
    lane_metric_values_by_id: dict[str, dict[str, float]] = (
        lane_metric_values_snapshot
        if lane_metric_values_snapshot is not None
        else {}
    )

    def lane_values(lane_id: str) -> dict[str, float]:
        return _get_lane_metric_values(
            lane_id=str(lane_id),
            lane_metrics_by_id=lane_metrics_by_id,
            lane_metric_values_by_id=lane_metric_values_by_id,
        )

    deduped_incoming_demand_total = float(
        sum(
            lane_values(lane_id)["vehicle_count"]
            for lane_id in incoming_lane_to_movement_count
        )
    )
    deduped_outgoing_storage_total = float(
        sum(
            lane_values(lane_id)["storage_capacity"]
            for lane_id in outgoing_lane_to_movement_count
            if lane_id in lane_metrics_by_id
        )
    )

    for signal_index, lane_ids in enumerate(resolved_movement_lane_ids):
        link_count = int(resolved_movement_link_counts[signal_index])
        token_valid = bool(lane_ids)
        halt_total = sum(
            lane_values(lane_id)["halt_count"]
            for lane_id in lane_ids
        )
        queue_length_total = sum(
            lane_values(lane_id)["queue_length_meters"]
            for lane_id in lane_ids
        )
        wait_total = sum(
            lane_values(lane_id)["waiting_time_total"]
            for lane_id in lane_ids
        )
        vehicle_total = sum(
            lane_values(lane_id)["vehicle_count"]
            for lane_id in lane_ids
        )
        lane_count = len(lane_ids)
        unique_lane_ids = _unique_preserve_order([str(value) for value in lane_ids if str(value)])
        incoming_demand_total = sum(
            lane_values(lane_id)["vehicle_count"]
            / float(max(1, incoming_lane_to_movement_count.get(str(lane_id), 1)))
            for lane_id in unique_lane_ids
        )
        upstream_storage = sum(
            lane_values(lane_id)["storage_capacity"]
            for lane_id in lane_ids
        )
        allocated_upstream_storage = sum(
            lane_values(lane_id)["storage_capacity"]
            / float(max(1, incoming_lane_to_movement_count.get(str(lane_id), 1)))
            for lane_id in unique_lane_ids
        )
        allocated_queue_length = sum(
            lane_values(lane_id)["queue_length_meters"]
            / float(max(1, incoming_lane_to_movement_count.get(str(lane_id), 1)))
            for lane_id in unique_lane_ids
        )
        allocated_running_space = sum(
            lane_values(lane_id)["running_vehicle_space"]
            / float(max(1, incoming_lane_to_movement_count.get(str(lane_id), 1)))
            for lane_id in unique_lane_ids
        )
        upstream_queue_ratio = _bounded_ratio(allocated_queue_length, allocated_upstream_storage)
        upstream_running_ratio = _bounded_ratio(allocated_running_space, allocated_upstream_storage)
        wait_per_vehicle = wait_total / max(1.0, vehicle_total)
        upstream_wait_urgency = _asymptotic_ratio(wait_per_vehicle, _WAIT_URGENCY_REFERENCE)
        receiving_lane_ids = list(resolved_movement_receiving_lane_ids[signal_index])
        unique_receiving_lane_ids = _unique_preserve_order([str(value) for value in receiving_lane_ids if str(value)])
        downstream_blockage = _compute_downstream_blockage(
            receiving_lane_ids=receiving_lane_ids,
            lane_metrics_by_id=lane_metrics_by_id,
            lane_metric_values_by_id=lane_metric_values_by_id,
        )
        incoming_share_count = {lane_id: max(1, incoming_lane_to_movement_count.get(str(lane_id), 1)) for lane_id in unique_lane_ids}
        outgoing_share_count = {lane_id: max(1, outgoing_lane_to_movement_count.get(str(lane_id), 1)) for lane_id in unique_receiving_lane_ids}
        in_queue_ratio = _shared_lane_ratio(lane_ids=unique_lane_ids, lane_metrics_by_id=lane_metrics_by_id, share_count_by_lane=incoming_share_count, numerator_key="queue_length_meters", lane_metric_values_by_id=lane_metric_values_by_id)
        out_queue_ratio = _shared_lane_ratio(lane_ids=unique_receiving_lane_ids, lane_metrics_by_id=lane_metrics_by_id, share_count_by_lane=outgoing_share_count, numerator_key="queue_length_meters", lane_metric_values_by_id=lane_metric_values_by_id)
        out_wait_total = sum(lane_values(lane_id)["waiting_time_total"] for lane_id in unique_receiving_lane_ids)
        out_vehicle_total = sum(lane_values(lane_id)["vehicle_count"] for lane_id in unique_receiving_lane_ids)
        out_wait_urgency = _asymptotic_ratio(out_wait_total / max(1.0, out_vehicle_total), _WAIT_URGENCY_REFERENCE)
        incoming_vehicle_capacity = allocated_upstream_storage / _DEFAULT_QUEUE_VEHICLE_LENGTH_METERS
        in_arrival_ratio = _bounded_ratio(incoming_demand_total, incoming_vehicle_capacity)
        in_time_loss_weight = 0.0
        in_time_loss_weight_denominator = 0.0
        for lane_id in unique_lane_ids:
            values = lane_values(lane_id)
            share_count = float(max(1, incoming_lane_to_movement_count.get(str(lane_id), 1)))
            vehicle_weight = values["vehicle_count"] / share_count
            in_time_loss_weight += vehicle_weight * (1.0 - values["speed_ratio"])
            in_time_loss_weight_denominator += vehicle_weight
        in_time_loss_urgency = _bounded_ratio(in_time_loss_weight, in_time_loss_weight_denominator) if in_time_loss_weight_denominator > 0.0 else 0.0
        in_running_ratio = _shared_lane_ratio(lane_ids=unique_lane_ids, lane_metrics_by_id=lane_metrics_by_id, share_count_by_lane=incoming_share_count, numerator_key="running_vehicle_space", lane_metric_values_by_id=lane_metric_values_by_id)
        out_running_ratio = _shared_lane_ratio(lane_ids=unique_receiving_lane_ids, lane_metrics_by_id=lane_metrics_by_id, share_count_by_lane=outgoing_share_count, numerator_key="running_vehicle_space", lane_metric_values_by_id=lane_metric_values_by_id)
        in_occupancy_ratio = _shared_lane_occupancy_ratio(lane_ids=unique_lane_ids, lane_metrics_by_id=lane_metrics_by_id, share_count_by_lane=incoming_share_count, lane_metric_values_by_id=lane_metric_values_by_id)
        out_occupancy_ratio = _shared_lane_occupancy_ratio(lane_ids=unique_receiving_lane_ids, lane_metrics_by_id=lane_metrics_by_id, share_count_by_lane=outgoing_share_count, lane_metric_values_by_id=lane_metric_values_by_id)
        movement_missing_incoming_lane_metric_count += sum(1 for lane_id in unique_lane_ids if lane_id not in lane_metrics_by_id)
        movement_missing_outgoing_lane_metric_count += sum(1 for lane_id in unique_receiving_lane_ids if lane_id not in lane_metrics_by_id)
        if unique_receiving_lane_ids and any(lane_id in lane_metrics_by_id for lane_id in unique_receiving_lane_ids):
            receiving_segment_valid_count += 1
        served_by_current_phase = (
            signal_index < len(current_phase_state)
            and current_phase_state[signal_index] in GREEN_SIGNALS
        )

        token_mask.append(token_valid)
        movement_halt_totals.append(float(halt_total))
        movement_queue_length_totals.append(float(queue_length_total))
        movement_wait_totals.append(float(wait_total))
        movement_vehicle_totals.append(float(vehicle_total))
        movement_incoming_demand_totals.append(float(incoming_demand_total))
        movement_allocated_upstream_storage_totals.append(float(allocated_upstream_storage))
        movement_allocated_running_space_totals.append(float(allocated_running_space))
        movement_queue_storage_ratios.append(float(upstream_queue_ratio))
        movement_upstream_running_ratios.append(float(upstream_running_ratio))
        movement_wait_urgency_values.append(float(upstream_wait_urgency))
        movement_downstream_blockage_values.append(float(downstream_blockage))
        movement_out_queue_storage_ratios.append(float(out_queue_ratio))
        movement_in_running_ratios.append(float(in_running_ratio))
        movement_out_running_ratios.append(float(out_running_ratio))
        movement_in_occupancy_ratios.append(float(in_occupancy_ratio))
        movement_out_occupancy_ratios.append(float(out_occupancy_ratio))
        if normalized_movement_token_version == QKV8_MOVEMENT_TOKEN_VERSION:
            token_rows.append([
                in_queue_ratio,
                out_queue_ratio,
                in_running_ratio,
                out_running_ratio,
                in_occupancy_ratio,
                out_occupancy_ratio,
                downstream_blockage,
                1.0 if served_by_current_phase else 0.0,
            ])
        elif normalized_movement_token_version == QKV8_MOVEMENT_TOKEN_VERSION_V2_1:
            token_rows.append([
                _sqrt_unit_load(in_queue_ratio),
                _sqrt_unit_load(out_queue_ratio),
                upstream_wait_urgency,
                out_wait_urgency,
                _sqrt_unit_load(in_running_ratio),
                _sqrt_unit_load(out_running_ratio),
                _sqrt_unit_load(downstream_blockage),
                1.0 if served_by_current_phase else 0.0,
            ])
        elif normalized_movement_token_version == QKV8_MOVEMENT_TOKEN_VERSION_V2_2:
            token_rows.append([
                _log_unit_load(in_queue_ratio),
                _log_unit_load(out_queue_ratio),
                _asymptotic_ratio(wait_per_vehicle, _FAST_WAIT_URGENCY_REFERENCE),
                _asymptotic_ratio(out_wait_total / max(1.0, out_vehicle_total), _FAST_WAIT_URGENCY_REFERENCE),
                _log_unit_load(in_running_ratio),
                _log_unit_load(out_running_ratio),
                _log_unit_load(downstream_blockage),
                1.0 if served_by_current_phase else 0.0,
            ])
        elif normalized_movement_token_version in {
            UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION,
            UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_VERSION,
        }:
            in_queue_load = _log_unit_load(in_queue_ratio)
            in_wait_urgency = _asymptotic_ratio(wait_per_vehicle, _FAST_WAIT_URGENCY_REFERENCE)
            in_arrival_load = _log_unit_load(in_arrival_ratio)
            out_queue_load = _log_unit_load(out_queue_ratio)
            downstream_blockage_core = _bounded_ratio(downstream_blockage, 1.0)
            downstream_receiving_capacity = 1.0 - downstream_blockage_core
            upstream_release_need = _bounded_ratio(
                0.35 * in_queue_load
                + 0.30 * in_wait_urgency
                + 0.15 * in_arrival_load
                + 0.20 * in_time_loss_urgency,
                1.0,
            )
            downstream_blocked_release_risk = _bounded_ratio(
                upstream_release_need * downstream_blockage_core,
                1.0,
            )
            if normalized_movement_token_version == UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_VERSION:
                token_rows.append([
                    in_queue_load,
                    in_wait_urgency,
                    in_arrival_load,
                    in_time_loss_urgency,
                    downstream_receiving_capacity,
                    downstream_blocked_release_risk,
                ])
            else:
                token_rows.append([
                    in_queue_load,
                    in_wait_urgency,
                    in_arrival_load,
                    in_time_loss_urgency,
                    out_queue_load,
                    out_occupancy_ratio,
                    downstream_receiving_capacity,
                    downstream_blocked_release_risk,
                ])
        elif normalized_movement_token_version == UNICORN7_MOVEMENT_TOKEN_VERSION:
            token_rows.append([
                in_queue_ratio,
                out_queue_ratio,
                in_running_ratio,
                out_running_ratio,
                in_occupancy_ratio,
                out_occupancy_ratio,
                1.0 if served_by_current_phase else 0.0,
            ])
        else:
            token_rows.append([
                upstream_queue_ratio,
                upstream_running_ratio,
                upstream_wait_urgency,
                downstream_blockage,
                1.0 if served_by_current_phase else 0.0,
            ])

    movement_tokens = np.asarray(token_rows, dtype=np.float32)
    if movement_tokens.size == 0:
        movement_tokens = np.zeros((0, len(movement_token_field_names)), dtype=np.float32)

    return {
        "movement_tokens": movement_tokens,
        "movement_token_mask": np.asarray(token_mask, dtype=np.bool_),
        "movement_ids": resolved_movement_ids,
        "movement_names": resolved_movement_names,
        "movement_lane_ids": resolved_movement_lane_ids,
        "movement_receiving_lane_ids": resolved_movement_receiving_lane_ids,
        "receiving_segment_lane_ids": resolved_movement_receiving_lane_ids,
        "movement_link_counts": resolved_movement_link_counts,
        "movement_token_field_names": list(movement_token_field_names),
        "field_availability": {
            field_name: MOVEMENT_TOKEN_FIELD_AVAILABILITY.get(field_name, "available")
            for field_name in movement_token_field_names
        },
        "movement_token_version": normalized_movement_token_version,
        "movement_token_count": int(movement_tokens.shape[0]),
        "movement_token_feature_dim": int(movement_tokens.shape[1]),
        "movement_halt_totals": movement_halt_totals,
        "movement_queue_length_totals": movement_queue_length_totals,
        "movement_wait_totals": movement_wait_totals,
        "movement_vehicle_totals": movement_vehicle_totals,
        "movement_incoming_demand_totals": movement_incoming_demand_totals,
        "movement_allocated_upstream_storage_totals": movement_allocated_upstream_storage_totals,
        "movement_allocated_running_space_totals": movement_allocated_running_space_totals,
        "movement_queue_storage_ratios": movement_queue_storage_ratios,
        "movement_upstream_running_ratios": movement_upstream_running_ratios,
        "movement_wait_urgency_values": movement_wait_urgency_values,
        "movement_downstream_blockage_values": movement_downstream_blockage_values,
        "movement_out_queue_storage_ratios": movement_out_queue_storage_ratios,
        "movement_in_running_ratios": movement_in_running_ratios,
        "movement_out_running_ratios": movement_out_running_ratios,
        "movement_in_occupancy_ratios": movement_in_occupancy_ratios,
        "movement_out_occupancy_ratios": movement_out_occupancy_ratios,
        "movement_missing_incoming_lane_metric_count": int(movement_missing_incoming_lane_metric_count),
        "movement_missing_outgoing_lane_metric_count": int(movement_missing_outgoing_lane_metric_count),
        "movement_incoming_demand_total": float(sum(movement_incoming_demand_totals)),
        "deduped_incoming_demand_total": float(deduped_incoming_demand_total),
        "deduped_outgoing_storage_total": float(deduped_outgoing_storage_total),
        "movement_incoming_demand_duplicate_factor": float(
            sum(movement_incoming_demand_totals) / max(_EPSILON, deduped_incoming_demand_total)
        )
        if deduped_incoming_demand_total > 0.0
        else 1.0,
        "movement_incoming_lane_duplicate_factor": float(
            sum(len(_unique_preserve_order([str(value) for value in lane_ids if str(value)])) for lane_ids in resolved_movement_lane_ids)
            / max(1, len(incoming_lane_to_movement_count))
        ),
        "movement_outgoing_lane_duplicate_factor": float(
            sum(len(_unique_preserve_order([str(value) for value in lane_ids if str(value)])) for lane_ids in resolved_movement_receiving_lane_ids)
            / max(1, len(outgoing_lane_to_movement_count))
        ) if outgoing_lane_to_movement_count else 1.0,
        "outgoing_data_coverage": float(
            receiving_segment_valid_count / max(1, len(resolved_movement_lane_ids))
        ),
        "receiving_segment_valid_count": int(receiving_segment_valid_count),
    }


def build_candidate_movement_mask(
    *,
    candidate_phase_ids,
    phase_states_by_id: dict[int, str],
    movement_token_count: int,
    movement_ids: list[str] | None = None,
    static_context: TlsStaticContext | None = None,
) -> dict[str, Any]:
    candidate_phase_id_list = [int(value) for value in list(candidate_phase_ids)]
    normalized_phase_states = {
        int(phase_id): str(phase_state or "")
        for phase_id, phase_state in dict(phase_states_by_id).items()
    }
    token_count = int(movement_token_count)
    resolved_movement_ids = list(movement_ids or [f"signal_{index}" for index in range(token_count)])
    if len(resolved_movement_ids) != token_count:
        raise ValueError(
            "movement_ids length must match movement_token_count: "
            f"{len(resolved_movement_ids)} != {token_count}."
        )
    if static_context is not None and token_count == len(static_context.movement_ids):
        static_phase_ids = static_context.candidate_phase_ids.tolist()
        static_index_by_phase = {
            int(phase_id): index for index, phase_id in enumerate(static_phase_ids)
        }
        static_row_indices = [
            static_index_by_phase.get(int(phase_id), -1)
            for phase_id in candidate_phase_id_list
        ]
        if all(index >= 0 for index in static_row_indices):
            relation = np.asarray(
                static_context.candidate_movement_mask_template,
                dtype=np.bool_,
            )[static_row_indices].copy()
            static_relation_ids = getattr(
                static_context, "candidate_movement_relation_template", None
            )
            relation_ids = (
                None
                if static_relation_ids is None
                else np.asarray(static_relation_ids, dtype=np.int64)[
                    static_row_indices
                ].copy()
            )
        else:
            relation = None
            relation_ids = None
        if relation is not None:
            if relation_ids is None:
                relation_ids = _build_candidate_movement_relation_array(
                    candidate_phase_ids=candidate_phase_id_list,
                    phase_states_by_id=normalized_phase_states,
                    movement_token_count=token_count,
                )
            relation_ids = np.asarray(relation_ids, dtype=np.int64).copy()
            if relation_ids.shape != relation.shape or not np.array_equal(relation, relation_ids > 0):
                raise ValueError("Static candidate movement relation is not aligned with the binary mask.")
            candidate_phase_states = [
                normalized_phase_states.get(int(phase_id), "")
                for phase_id in candidate_phase_id_list
            ]
            candidate_served_movement_ids = [
                [
                    str(resolved_movement_ids[token_index])
                    for token_index, is_served in enumerate(row.tolist())
                    if is_served
                ]
                for row in relation
            ]
            return {
                "candidate_movement_mask": relation,
                "candidate_movement_relation": relation_ids,
                "candidate_phase_ids": candidate_phase_id_list,
                "candidate_phase_states": candidate_phase_states,
                "candidate_served_movement_ids": candidate_served_movement_ids,
            }

    relation_ids = _build_candidate_movement_relation_array(
        candidate_phase_ids=candidate_phase_id_list,
        phase_states_by_id=normalized_phase_states,
        movement_token_count=token_count,
    )
    relation = relation_ids > 0
    candidate_served_movement_ids: list[list[str]] = []
    candidate_phase_states: list[str] = []
    for row_index, phase_id in enumerate(candidate_phase_id_list):
        phase_state = normalized_phase_states.get(int(phase_id), "")
        candidate_phase_states.append(phase_state)
        served_ids: list[str] = []
        for token_index in range(token_count):
            if relation[row_index, token_index]:
                served_ids.append(str(resolved_movement_ids[token_index]))
        candidate_served_movement_ids.append(served_ids)

    return {
        "candidate_movement_mask": relation,
        "candidate_movement_relation": relation_ids,
        "candidate_phase_ids": candidate_phase_id_list,
        "candidate_phase_states": candidate_phase_states,
        "candidate_served_movement_ids": candidate_served_movement_ids,
    }


def _build_candidate_movement_relation_array(
    *,
    candidate_phase_ids: list[int],
    phase_states_by_id: dict[int, str],
    movement_token_count: int,
) -> np.ndarray:
    relation = np.zeros((len(candidate_phase_ids), int(movement_token_count)), dtype=np.int64)
    for row_index, phase_id in enumerate(candidate_phase_ids):
        phase_state = str(phase_states_by_id.get(int(phase_id), "") or "")
        for token_index in range(int(movement_token_count)):
            if token_index < len(phase_state):
                relation[row_index, token_index] = CANDIDATE_MOVEMENT_RELATION_BY_SIGNAL.get(
                    phase_state[token_index], 0
                )
    return relation


def validate_neighbor_context_mode(neighbor_context_mode: str | None) -> str:
    normalized_mode = str(neighbor_context_mode or NEIGHBOR_CONTEXT_MODE_OFF)
    if normalized_mode not in NEIGHBOR_CONTEXT_MODES:
        raise ValueError(
            "neighbor_context_mode must be one of "
            f"{NEIGHBOR_CONTEXT_MODES}, got {neighbor_context_mode!r}."
        )
    return normalized_mode


def build_candidate_movement_neighbor_context(
    *,
    candidate_movement_mask,
    movement_receiving_lane_ids: list[list[str]] | None = None,
    lane_metrics_by_id: dict[str, dict[str, float]] | None = None,
    neighbor_context_mode: str = NEIGHBOR_CONTEXT_MODE_OFF,
) -> dict[str, Any]:
    normalized_mode = validate_neighbor_context_mode(neighbor_context_mode)
    if normalized_mode == NEIGHBOR_CONTEXT_MODE_OFF:
        return {
            "neighbor_context_mode": normalized_mode,
            "candidate_movement_context": None,
            "candidate_movement_context_field_names": [],
            "candidate_movement_context_dim": 0,
            "candidate_movement_context_diagnostics": {
                "mode": normalized_mode,
                "enabled": False,
            },
        }

    relation = np.asarray(candidate_movement_mask, dtype=np.bool_)
    if relation.ndim != 2:
        raise ValueError(f"candidate_movement_mask must have shape [K,T], got {relation.shape}.")
    movement_count = int(relation.shape[1])
    resolved_receiving_lane_ids = [
        [str(lane_id) for lane_id in list(lane_ids or []) if str(lane_id)]
        for lane_ids in list(movement_receiving_lane_ids or [])
    ]
    while len(resolved_receiving_lane_ids) < movement_count:
        resolved_receiving_lane_ids.append([])
    resolved_receiving_lane_ids = resolved_receiving_lane_ids[:movement_count]
    metrics_by_lane = {
        str(lane_id): dict(metrics or {})
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }
    lane_metric_values_by_id: dict[str, dict[str, float]] = {}
    movement_rows: list[dict[str, float]] = []
    observed_movement_count = 0
    for receiving_lane_ids in resolved_receiving_lane_ids:
        lane_ids = _unique_preserve_order([str(value) for value in receiving_lane_ids if str(value)])
        observed_lane_ids = [lane_id for lane_id in lane_ids if lane_id in metrics_by_lane]
        if observed_lane_ids:
            observed_movement_count += 1
        queue_values: list[float] = []
        occupancy_values: list[float] = []
        running_values: list[float] = []
        blockage_values: list[float] = []
        for lane_id in observed_lane_ids:
            values = _get_lane_metric_values(
                lane_id=lane_id,
                lane_metrics_by_id=metrics_by_lane,
                lane_metric_values_by_id=lane_metric_values_by_id,
            )
            queue_values.append(_bounded_ratio(values["queue_length_meters"], values["storage_capacity"]))
            occupancy_values.append(_bounded_ratio(values["occupancy_ratio"], 1.0))
            running_values.append(_bounded_ratio(values["running_vehicle_space"], values["storage_capacity"]))
        if observed_lane_ids:
            blockage_values.append(
                _compute_downstream_blockage(
                    receiving_lane_ids=observed_lane_ids,
                    lane_metrics_by_id=metrics_by_lane,
                    lane_metric_values_by_id=lane_metric_values_by_id,
                )
            )
        movement_rows.append(
            {
                "queue": _mean_float(queue_values),
                "occupancy": _mean_float(occupancy_values),
                "running": _mean_float(running_values),
                "blockage": _mean_float(blockage_values),
                "coverage": 1.0 if observed_lane_ids else 0.0,
            }
        )

    context_rows: list[list[float]] = []
    for relation_row in relation.tolist():
        served_indices = [
            movement_index
            for movement_index in range(movement_count)
            if movement_index < len(relation_row) and bool(relation_row[movement_index])
        ]
        served_rows = [movement_rows[index] for index in served_indices]
        context_rows.append(
            [
                _mean_float([row["queue"] for row in served_rows]),
                _mean_float([row["occupancy"] for row in served_rows]),
                _mean_float([row["running"] for row in served_rows]),
                _mean_float([row["blockage"] for row in served_rows]),
                _mean_float([row["coverage"] for row in served_rows]),
                _bounded_ratio(float(len(served_indices)), float(max(1, movement_count))),
            ]
        )
    context = np.asarray(context_rows, dtype=np.float32)
    if context.size == 0:
        context = np.zeros((int(relation.shape[0]), len(ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES)), dtype=np.float32)
    return {
        "neighbor_context_mode": normalized_mode,
        "candidate_movement_context": context,
        "candidate_movement_context_field_names": list(ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES),
        "candidate_movement_context_dim": int(context.shape[1]),
        "candidate_movement_context_diagnostics": {
            "mode": normalized_mode,
            "enabled": True,
            "candidate_count": int(relation.shape[0]),
            "movement_count": int(movement_count),
            "observed_neighbor_movement_count": int(observed_movement_count),
            "observed_neighbor_movement_rate": _bounded_ratio(
                float(observed_movement_count),
                float(max(1, movement_count)),
            ),
        },
    }


def compare_candidate_movement_mask_to_cand_feat(
    *,
    candidate_movement_mask,
    cand_feat,
    feature_schema,
) -> dict[str, Any]:
    relation = np.asarray(candidate_movement_mask, dtype=np.bool_)
    features = np.asarray(cand_feat, dtype=np.float32)
    feature_schema_list = [str(field_name) for field_name in list(feature_schema or [])]
    schema_index_by_name = {
        field_name: int(index)
        for index, field_name in enumerate(feature_schema_list)
    }
    green_field_names = [
        field_name
        for field_name in feature_schema_list
        if field_name.startswith("green_mask_")
    ]

    mismatch_count = 0
    compared_count = 0
    missing_green_field_count = 0
    if features.ndim != 2 or relation.ndim != 2 or features.shape[0] != relation.shape[0]:
        return {
            "green_mask_mismatch_count": int(relation.size),
            "green_mask_compared_count": 0,
            "missing_green_field_count": int(relation.shape[1] if relation.ndim == 2 else 0),
            "mask_mismatch": True,
            "note": f"shape_mismatch: candidate_movement_mask={relation.shape}, cand_feat={features.shape}",
        }
    if not green_field_names:
        return {
            "green_mask_mismatch_count": 0,
            "green_mask_compared_count": 0,
            "missing_green_field_count": 0,
            "mask_mismatch": False,
            "note": "green_mask_not_applicable",
        }

    for token_index in range(int(relation.shape[1])):
        field_index = schema_index_by_name.get(f"green_mask_{token_index}")
        if field_index is None or field_index >= int(features.shape[1]):
            missing_green_field_count += int(relation.shape[0])
            continue
        green_values = features[:, int(field_index)] > 0.5
        expected_values = relation[:, token_index]
        mismatch_count += int(np.count_nonzero(green_values != expected_values))
        compared_count += int(relation.shape[0])

    return {
        "green_mask_mismatch_count": int(mismatch_count),
        "green_mask_compared_count": int(compared_count),
        "missing_green_field_count": int(missing_green_field_count),
        "mask_mismatch": bool(mismatch_count > 0),
        "note": "",
    }


def build_padded_multi_control_batch(tls_observations: list[dict[str, Any]]) -> dict[str, Any]:
    observations = [dict(observation) for observation in list(tls_observations or [])]
    dimension_rows: list[dict[str, Any]] = []
    blocking_reasons: list[str] = []

    for observation in observations:
        tls_id = str(observation.get("tls_id", ""))
        state_feat = np.asarray(observation.get("state_feat", []), dtype=np.float32)
        movement_tokens = np.asarray(observation.get("movement_tokens", []), dtype=np.float32)
        movement_token_mask = np.asarray(
            observation.get("movement_token_mask", []),
            dtype=np.bool_,
        )
        cand_feat = np.asarray(observation.get("cand_feat", []), dtype=np.float32)
        cand_mask = np.asarray(observation.get("cand_mask", []), dtype=np.bool_)
        feature_schema = [str(value) for value in list(observation.get("feature_schema", []) or [])]
        raw_candidate_movement_context = observation.get("candidate_movement_context")
        candidate_movement_context = (
            None
            if raw_candidate_movement_context is None
            else np.asarray(raw_candidate_movement_context, dtype=np.float32)
        )
        candidate_phase_ids = np.asarray(
            observation.get("candidate_phase_ids", []),
            dtype=np.int32,
        )
        candidate_movement_mask = np.asarray(
            observation.get("candidate_movement_mask", []),
            dtype=np.bool_,
        )
        raw_candidate_movement_relation = observation.get("candidate_movement_relation")
        candidate_movement_relation = (
            candidate_movement_mask.astype(np.int64) * 2
            if raw_candidate_movement_relation is None
            else np.asarray(raw_candidate_movement_relation, dtype=np.int64)
        )

        if state_feat.ndim != 1:
            blocking_reasons.append(f"{tls_id}:state_feat_not_1d")
        if movement_tokens.ndim != 2:
            blocking_reasons.append(f"{tls_id}:movement_tokens_not_2d")
        if cand_feat.ndim != 2:
            blocking_reasons.append(f"{tls_id}:cand_feat_not_2d")
        if candidate_movement_mask.ndim != 2:
            blocking_reasons.append(f"{tls_id}:candidate_movement_mask_not_2d")
        if candidate_movement_relation.ndim != 2:
            blocking_reasons.append(f"{tls_id}:candidate_movement_relation_not_2d")
        if candidate_movement_context is not None and candidate_movement_context.ndim != 2:
            blocking_reasons.append(f"{tls_id}:candidate_movement_context_not_2d")

        T = int(movement_tokens.shape[0]) if movement_tokens.ndim == 2 else 0
        Fm = int(movement_tokens.shape[1]) if movement_tokens.ndim == 2 else 0
        K = int(cand_feat.shape[0]) if cand_feat.ndim == 2 else 0
        Fp = int(cand_feat.shape[1]) if cand_feat.ndim == 2 else 0
        Fc = int(candidate_movement_context.shape[1]) if candidate_movement_context is not None and candidate_movement_context.ndim == 2 else 0
        Fs = int(state_feat.shape[0]) if state_feat.ndim == 1 else 0

        if movement_token_mask.shape != (T,):
            blocking_reasons.append(f"{tls_id}:movement_token_mask_shape_mismatch")
        if cand_mask.shape != (K,):
            blocking_reasons.append(f"{tls_id}:cand_mask_shape_mismatch")
        if candidate_phase_ids.shape != (K,):
            blocking_reasons.append(f"{tls_id}:candidate_phase_ids_shape_mismatch")
        if candidate_movement_mask.shape != (K, T):
            blocking_reasons.append(f"{tls_id}:candidate_movement_mask_shape_mismatch")
        if candidate_movement_relation.shape != (K, T):
            blocking_reasons.append(f"{tls_id}:candidate_movement_relation_shape_mismatch")
        elif np.any((candidate_movement_relation < 0) | (candidate_movement_relation > 3)):
            blocking_reasons.append(f"{tls_id}:candidate_movement_relation_out_of_range")
        elif not np.array_equal(candidate_movement_mask, candidate_movement_relation > 0):
            blocking_reasons.append(f"{tls_id}:candidate_movement_relation_mask_mismatch")
        elif cand_mask.shape == (K,) and bool(np.any(candidate_movement_relation[~cand_mask] != 0)):
            blocking_reasons.append(f"{tls_id}:inactive_candidate_relation_nonzero")
        if candidate_movement_context is not None and candidate_movement_context.shape[0] != K:
            blocking_reasons.append(f"{tls_id}:candidate_movement_context_shape_mismatch")

        dimension_rows.append(
            {
                "tls_id": tls_id,
                "Fs": Fs,
                "T": T,
                "Fm": Fm,
                "K": K,
                "Fp": Fp,
                "Fc": Fc,
                "has_candidate_movement_context": bool(candidate_movement_context is not None),
                "candidate_feature_names": feature_schema,
            }
        )

    N = len(observations)
    max_T = max((int(row["T"]) for row in dimension_rows), default=0)
    max_K = max((int(row["K"]) for row in dimension_rows), default=0)
    fs_values = sorted({int(row["Fs"]) for row in dimension_rows})
    fm_values = sorted({int(row["Fm"]) for row in dimension_rows})
    fp_values = sorted({int(row["Fp"]) for row in dimension_rows})
    candidate_feature_schema_values = [
        tuple(str(value) for value in list(row.get("candidate_feature_names", []) or []))
        for row in dimension_rows
        if row.get("candidate_feature_names")
    ]
    context_enabled = any(bool(row.get("has_candidate_movement_context", False)) for row in dimension_rows)
    fc_values = sorted({int(row["Fc"]) for row in dimension_rows if bool(row.get("has_candidate_movement_context", False))})
    Fs_consistent = len(fs_values) <= 1
    Fm_consistent = len(fm_values) <= 1
    Fp_consistent = len(fp_values) <= 1
    candidate_feature_schema_consistent = len(set(candidate_feature_schema_values)) <= 1
    Fc_consistent = len(fc_values) <= 1

    if not Fs_consistent:
        blocking_reasons.append("state_dim_inconsistent")
    if not Fm_consistent:
        blocking_reasons.append("movement_token_dim_inconsistent")
    if not Fp_consistent:
        blocking_reasons.append("candidate_feature_dim_inconsistent")
    if not candidate_feature_schema_consistent:
        blocking_reasons.append("candidate_feature_schema_inconsistent")
    if context_enabled:
        for row in dimension_rows:
            if not bool(row.get("has_candidate_movement_context", False)):
                blocking_reasons.append("candidate_movement_context_missing")
                break
        if not Fc_consistent:
            blocking_reasons.append("candidate_movement_context_dim_inconsistent")

    padding_valid = bool(N > 0 and not blocking_reasons)
    Fs = fs_values[0] if Fs_consistent and fs_values else 0
    Fm = fm_values[0] if Fm_consistent and fm_values else 0
    Fp = fp_values[0] if Fp_consistent and fp_values else 0
    Fc = fc_values[0] if context_enabled and Fc_consistent and fc_values else 0

    result: dict[str, Any] = {
        "N": int(N),
        "max_T": int(max_T),
        "max_K": int(max_K),
        "Fs": int(Fs),
        "Fm": int(Fm),
        "Fp": int(Fp),
        "Fc": int(Fc),
        "Fs_consistent": bool(Fs_consistent),
        "Fm_consistent": bool(Fm_consistent),
        "Fp_consistent": bool(Fp_consistent),
        "Fc_consistent": bool(Fc_consistent),
        "padding_valid": bool(padding_valid),
        "blocking_reasons": list(dict.fromkeys(blocking_reasons)),
        "dimension_rows": dimension_rows,
        "state_feat": None,
        "movement_tokens": None,
        "movement_token_mask": None,
        "cand_feat": None,
        "cand_mask": None,
        "candidate_phase_ids": None,
        "candidate_phase_id_mask": None,
        "candidate_movement_mask": None,
        "candidate_movement_relation": None,
        "candidate_movement_context": None,
        "candidate_movement_context_dim": int(Fc),
        "candidate_movement_context_field_names": [],
        "candidate_feature_names": list(candidate_feature_schema_values[0])
        if candidate_feature_schema_values
        else [],
        "candidate_movement_context_padding_zero": True,
        "movement_ids": [list(observation.get("movement_ids", []) or []) for observation in observations],
        "movement_lane_ids": [list(observation.get("movement_lane_ids", []) or []) for observation in observations],
        "movement_receiving_lane_ids": [list(observation.get("movement_receiving_lane_ids", []) or []) for observation in observations],
    }

    if N == 0:
        result["blocking_reasons"].append("no_tls_observations")
        return result

    if Fs_consistent:
        result["state_feat"] = np.zeros((N, Fs), dtype=np.float32)
    if Fm_consistent:
        result["movement_tokens"] = np.zeros((N, max_T, Fm), dtype=np.float32)
        result["movement_token_mask"] = np.zeros((N, max_T), dtype=np.bool_)
    if Fp_consistent:
        result["cand_feat"] = np.zeros((N, max_K, Fp), dtype=np.float32)
    result["cand_mask"] = np.zeros((N, max_K), dtype=np.bool_)
    result["candidate_phase_ids"] = np.full((N, max_K), -1, dtype=np.int32)
    result["candidate_phase_id_mask"] = np.zeros((N, max_K), dtype=np.bool_)
    result["candidate_movement_mask"] = np.zeros((N, max_K, max_T), dtype=np.bool_)
    result["candidate_movement_relation"] = np.zeros((N, max_K, max_T), dtype=np.int64)
    if context_enabled and Fc_consistent:
        result["candidate_movement_context"] = np.zeros((N, max_K, Fc), dtype=np.float32)
        for observation in observations:
            names = list(observation.get("candidate_movement_context_field_names", []) or [])
            if names:
                result["candidate_movement_context_field_names"] = [str(value) for value in names]
                break

    for observation_index, observation in enumerate(observations):
        state_feat = np.asarray(observation["state_feat"], dtype=np.float32)
        movement_tokens = np.asarray(observation["movement_tokens"], dtype=np.float32)
        movement_token_mask = np.asarray(observation["movement_token_mask"], dtype=np.bool_)
        cand_feat = np.asarray(observation["cand_feat"], dtype=np.float32)
        cand_mask = np.asarray(observation["cand_mask"], dtype=np.bool_)
        candidate_phase_ids = np.asarray(observation["candidate_phase_ids"], dtype=np.int32)
        candidate_movement_mask = np.asarray(
            observation["candidate_movement_mask"],
            dtype=np.bool_,
        )
        raw_candidate_movement_relation = observation.get("candidate_movement_relation")
        candidate_movement_relation = (
            candidate_movement_mask.astype(np.int64) * 2
            if raw_candidate_movement_relation is None
            else np.asarray(raw_candidate_movement_relation, dtype=np.int64)
        )
        candidate_movement_context = (
            None
            if observation.get("candidate_movement_context") is None
            else np.asarray(observation.get("candidate_movement_context"), dtype=np.float32)
        )
        T = int(movement_tokens.shape[0])
        K = int(cand_feat.shape[0])

        if result["state_feat"] is not None:
            result["state_feat"][observation_index, : state_feat.shape[0]] = state_feat
        if result["movement_tokens"] is not None:
            result["movement_tokens"][observation_index, :T, :] = movement_tokens
            result["movement_token_mask"][observation_index, :T] = movement_token_mask
        if result["cand_feat"] is not None:
            result["cand_feat"][observation_index, :K, :] = cand_feat
        result["cand_mask"][observation_index, :K] = cand_mask
        result["candidate_phase_ids"][observation_index, :K] = candidate_phase_ids
        result["candidate_phase_id_mask"][observation_index, :K] = True
        result["candidate_movement_mask"][observation_index, :K, :T] = candidate_movement_mask
        result["candidate_movement_relation"][observation_index, :K, :T] = candidate_movement_relation
        if result["candidate_movement_context"] is not None and candidate_movement_context is not None:
            result["candidate_movement_context"][observation_index, :K, :] = candidate_movement_context

    result["movement_padding_false"] = (
        bool(_padded_tail_is_false(result["movement_token_mask"], [row["T"] for row in dimension_rows]))
        if result["movement_token_mask"] is not None
        else False
    )
    result["candidate_padding_false"] = bool(
        _padded_tail_is_false(result["candidate_phase_id_mask"], [row["K"] for row in dimension_rows])
        and _padded_tail_is_false(result["cand_mask"], [row["K"] for row in dimension_rows])
    )
    result["candidate_movement_padding_false"] = bool(
        _candidate_movement_padded_area_is_false(
            result["candidate_movement_mask"],
            K_values=[row["K"] for row in dimension_rows],
            T_values=[row["T"] for row in dimension_rows],
        )
    )
    result["candidate_movement_relation_padding_zero"] = bool(
        _candidate_movement_padded_area_is_false(
            result["candidate_movement_relation"],
            K_values=[row["K"] for row in dimension_rows],
            T_values=[row["T"] for row in dimension_rows],
        )
    )
    if result["candidate_movement_context"] is not None:
        result["candidate_movement_context_padding_zero"] = bool(
            _candidate_context_padded_area_is_zero(
                result["candidate_movement_context"],
                K_values=[row["K"] for row in dimension_rows],
            )
        )

    # Final candidate-set semantic boundary.  A SUMO transition/all-red phase is
    # a physical current phase, but it is not an Actor candidate when cand_mask
    # marks the row inactive.  Clear only the inactive ``is_current_phase`` bit;
    # never activate candidates or alter phase IDs/relations/action semantics.
    if result["cand_feat"] is not None and result["cand_mask"] is not None:
        canonical_feat, repair_count = canonicalize_numpy_current_candidate(
            result["cand_feat"],
            result["cand_mask"],
            feature_names=result.get("candidate_feature_names", []),
        )
        result["cand_feat"] = canonical_feat
        result["inactive_current_candidate_repair_count"] = int(repair_count)
    else:
        result["inactive_current_candidate_repair_count"] = 0

    result["padding_valid"] = bool(
        padding_valid
        and result["movement_padding_false"]
        and result["candidate_padding_false"]
        and result["candidate_movement_padding_false"]
        and result["candidate_movement_relation_padding_zero"]
        and result["candidate_movement_context_padding_zero"]
    )
    return result


def summarize_numeric_values(values) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    record_count = int(array.size)
    if record_count == 0:
        return {
            "record_count": 0,
            "min": "",
            "max": "",
            "mean": "",
            "std": "",
            "finite_count": 0,
            "nan_count": 0,
            "inf_count": 0,
            "zero_count": 0,
            "all_zero": False,
        }

    nan_count = int(np.count_nonzero(np.isnan(array)))
    inf_count = int(np.count_nonzero(np.isinf(array)))
    finite_values = array[np.isfinite(array)]
    finite_count = int(finite_values.size)
    zero_count = int(np.count_nonzero(np.abs(finite_values) <= _EPSILON))
    if finite_count == 0:
        return {
            "record_count": record_count,
            "min": "",
            "max": "",
            "mean": "",
            "std": "",
            "finite_count": 0,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "zero_count": 0,
            "all_zero": False,
        }
    return {
        "record_count": record_count,
        "min": float(np.min(finite_values)),
        "max": float(np.max(finite_values)),
        "mean": float(np.mean(finite_values)),
        "std": float(np.std(finite_values)),
        "finite_count": finite_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_count": zero_count,
        "all_zero": bool(zero_count == finite_count),
    }


def _padded_tail_is_false(mask_array, lengths: list[int]) -> bool:
    if mask_array is None:
        return False
    mask = np.asarray(mask_array, dtype=np.bool_)
    if mask.ndim != 2:
        return False
    for row_index, valid_length in enumerate(lengths):
        if row_index >= int(mask.shape[0]):
            return False
        if bool(mask[row_index, int(valid_length):].any()):
            return False
    return True


def _candidate_movement_padded_area_is_false(
    mask_array,
    *,
    K_values: list[int],
    T_values: list[int],
) -> bool:
    if mask_array is None:
        return False
    mask = np.asarray(mask_array, dtype=np.bool_)
    if mask.ndim != 3:
        return False
    for row_index, (K, T) in enumerate(zip(K_values, T_values)):
        if row_index >= int(mask.shape[0]):
            return False
        if bool(mask[row_index, int(K):, :].any()):
            return False
        if bool(mask[row_index, :, int(T):].any()):
            return False
    return True


def _candidate_context_padded_area_is_zero(
    context_array,
    *,
    K_values: list[int],
) -> bool:
    if context_array is None:
        return True
    context = np.asarray(context_array, dtype=np.float32)
    if context.ndim != 3:
        return False
    for row_index, K in enumerate(K_values):
        if row_index >= int(context.shape[0]):
            return False
        tail = context[row_index, int(K):, :]
        if tail.size and bool(np.any(np.abs(tail) > _EPSILON)):
            return False
    return True


def _get_phase_states_by_id(env, tls_id: str) -> dict[int, str]:
    logic = env._get_active_logic(tls_id)
    return {
        int(phase_id): str(getattr(phase, "state", "") or "")
        for phase_id, phase in enumerate(getattr(logic, "phases", []))
    }


class _TLSProxyEnv:
    def __init__(self, tls_id: str) -> None:
        self._tls_id = str(tls_id)

    def get_tls_id(self) -> str:
        return self._tls_id


def _state_field_names_for_dim(
    state_dim: int,
    state_feature_version: str = DEFAULT_STATE_FEATURE_VERSION,
) -> list[str]:
    field_names = get_state_feature_schema(state_feature_version)
    if int(state_dim) == len(field_names):
        return list(field_names)
    return [f"state_field_{index}" for index in range(int(state_dim))]


def _infer_signal_count(
    *,
    phase_states_by_id: dict[int, str],
    controlled_lanes_by_signal: list[str],
    controlled_links: list,
) -> int:
    max_phase_state_len = max((len(str(state)) for state in phase_states_by_id.values()), default=0)
    return max(max_phase_state_len, len(controlled_lanes_by_signal), len(controlled_links))


def _receiving_lane_ids_for_signal_index(*, controlled_links: list, signal_index: int) -> list[str]:
    if signal_index >= len(controlled_links):
        return []
    signal_links = controlled_links[signal_index]
    if not signal_links:
        return []

    receiving_lane_ids: list[str] = []
    for link in signal_links:
        receiving_lane = _first_non_internal_receiving_lane_from_link(link)
        if receiving_lane:
            receiving_lane_ids.append(receiving_lane)
    return _unique_preserve_order(receiving_lane_ids)


def _first_non_internal_receiving_lane_from_link(link: Any) -> str:
    if not isinstance(link, (list, tuple)) or len(link) < 2:
        return ""
    candidates: list[str] = []
    if len(link) > 2:
        candidates.append(str(link[2] or ""))
    if len(link) > 1:
        candidates.append(str(link[1] or ""))
    for lane_id in candidates:
        if lane_id and not _is_internal_lane_id(lane_id):
            return lane_id
    return ""


def _is_internal_lane_id(lane_id: Any) -> bool:
    lane_id_str = str(lane_id or "")
    return lane_id_str.startswith(":")


def _link_count_for_signal_index(controlled_links: list, signal_index: int) -> int:
    if signal_index >= len(controlled_links):
        return 0
    signal_links = controlled_links[signal_index]
    if not signal_links:
        return 0
    return len(signal_links)


def _collect_lane_ids_from_signal_groups(
    *,
    controlled_lanes_by_signal: list[str],
    controlled_links: list,
) -> list[str]:
    lane_ids: list[str] = []
    signal_count = max(len(controlled_lanes_by_signal), len(controlled_links))
    for signal_index in range(signal_count):
        lane_ids.extend(
            _lane_ids_for_signal_index(
                signal_index=signal_index,
                controlled_lanes_by_signal=controlled_lanes_by_signal,
                controlled_links=controlled_links,
            )
        )
    return _unique_preserve_order(lane_ids)


def _read_lane_metrics(lane_id: str) -> dict[str, float]:
    return {
        "halt_count": _safe_lane_metric(lane_id, "halt_count"),
        "queue_length_meters": _safe_lane_metric(lane_id, "queue_length_meters"),
        "waiting_time_total": _safe_lane_metric(lane_id, "waiting_time_total"),
        "vehicle_count": _safe_lane_metric(lane_id, "vehicle_count"),
        "occupancy": _safe_lane_metric(lane_id, "occupancy"),
        "mean_speed": _safe_lane_metric(lane_id, "mean_speed"),
        "speed_limit": _safe_lane_metric(lane_id, "speed_limit"),
        "lane_length_meters": _safe_lane_metric(lane_id, "lane_length_meters"),
    }


_V160_LANE_STATIC_METRIC_CACHE: dict[tuple[str, str], float] = {}
_V160_LANE_SUBSCRIPTION_VAR_IDS = (16, 17, 20, 122, 19, 21)
_V160_LANE_SUBSCRIPTION_FIELDS = {
    "vehicle_count": 16,
    "mean_speed": 17,
    "halt_count": 20,
    "waiting_time_total": 122,
    "occupancy": 19,
    "mean_length": 21,
}


def clear_v160_lane_static_metric_cache() -> None:
    _V160_LANE_STATIC_METRIC_CACHE.clear()


def _build_v160_subscribed_lane_metric_snapshot(
    *, lane_ids: list[str], subscription_owner
) -> dict[str, dict[str, float]] | None:
    """Read all dynamic lane values through one subscription result map.

    Subscription ownership is attached to the live environment object so a
    freshly started SUMO instance always subscribes again, including eval.
    Unsupported backends fall back to the unchanged direct-reader path.
    """
    lane_api = getattr(traci, "lane", None)
    subscribe = getattr(lane_api, "subscribe", None)
    read_all = getattr(lane_api, "getAllSubscriptionResults", None)
    if not callable(subscribe) or not callable(read_all):
        return None
    subscribed_ids = set(
        getattr(subscription_owner, "_v160_subscribed_lane_ids", set()) or set()
    )
    try:
        for lane_id in lane_ids:
            if lane_id in subscribed_ids:
                continue
            subscribe(lane_id, _V160_LANE_SUBSCRIPTION_VAR_IDS)
            subscribed_ids.add(lane_id)
        setattr(
            subscription_owner,
            "_v160_subscribed_lane_ids",
            subscribed_ids,
        )
        results = dict(read_all() or {})
    except Exception:
        return None

    snapshot: dict[str, dict[str, float]] = {}
    subscribed_result_count = 0
    for lane_id in lane_ids:
        values = dict(results.get(lane_id, {}) or {})
        if not values:
            snapshot[lane_id] = _read_lane_metrics(lane_id)
            continue
        subscribed_result_count += 1

        def value(field: str, fallback_metric: str) -> float:
            var_id = _V160_LANE_SUBSCRIPTION_FIELDS[field]
            if var_id in values:
                return _sanitize_metric(values[var_id])
            return _safe_lane_metric(lane_id, fallback_metric)

        halting = value("halt_count", "halt_count")
        mean_length_var = _V160_LANE_SUBSCRIPTION_FIELDS["mean_length"]
        queue_length_meters = (
            float(halting * _sanitize_metric(values[mean_length_var]))
            if mean_length_var in values
            else _safe_lane_queue_length_meters(lane_id)
        )
        snapshot[lane_id] = {
            "halt_count": halting,
            "queue_length_meters": queue_length_meters,
            "waiting_time_total": value(
                "waiting_time_total", "waiting_time_total"
            ),
            "vehicle_count": value("vehicle_count", "vehicle_count"),
            "occupancy": value("occupancy", "occupancy"),
            "mean_speed": value("mean_speed", "mean_speed"),
            "speed_limit": _safe_lane_metric(lane_id, "speed_limit"),
            "lane_length_meters": _safe_lane_metric(
                lane_id, "lane_length_meters"
            ),
        }
    setattr(
        subscription_owner,
        "_v160_lane_subscription_diagnostics",
        {
            "requested_lane_count": len(lane_ids),
            "subscribed_result_count": subscribed_result_count,
            "coverage": (
                float(subscribed_result_count / len(lane_ids))
                if lane_ids
                else 1.0
            ),
        },
    )
    return snapshot


def _safe_lane_metric(lane_id: str, metric_name: str) -> float:
    cache_key = (str(lane_id), str(metric_name))
    if metric_name in {"speed_limit", "lane_length_meters"}:
        cached = _V160_LANE_STATIC_METRIC_CACHE.get(cache_key)
        if cached is not None:
            return float(cached)
    try:
        if metric_name == "halt_count":
            return _sanitize_metric(traci.lane.getLastStepHaltingNumber(lane_id))
        if metric_name == "queue_length_meters":
            return _safe_lane_queue_length_meters(lane_id)
        if metric_name == "waiting_time_total":
            return _sanitize_metric(traci.lane.getWaitingTime(lane_id))
        if metric_name == "vehicle_count":
            return _sanitize_metric(traci.lane.getLastStepVehicleNumber(lane_id))
        if metric_name == "occupancy":
            return _sanitize_metric(traci.lane.getLastStepOccupancy(lane_id))
        if metric_name == "mean_speed":
            return _sanitize_metric(traci.lane.getLastStepMeanSpeed(lane_id))
        if metric_name == "speed_limit":
            value = _sanitize_metric(traci.lane.getMaxSpeed(lane_id))
            _V160_LANE_STATIC_METRIC_CACHE[cache_key] = value
            return value
        if metric_name == "lane_length_meters":
            value = _sanitize_metric(traci.lane.getLength(lane_id))
            _V160_LANE_STATIC_METRIC_CACHE[cache_key] = value
            return value
    except Exception:
        return 0.0
    raise ValueError(f"Unsupported lane metric name: {metric_name}")


def _resolve_lane_queue_length_meters(lane_metrics: dict[str, float]) -> float:
    metrics = dict(lane_metrics or {})
    for key in ("queue_length_meters", "queue_length"):
        if key in metrics:
            return _sanitize_metric(metrics.get(key, 0.0))
    return _sanitize_metric(metrics.get("halt_count", 0.0)) * _DEFAULT_QUEUE_VEHICLE_LENGTH_METERS


def _lane_storage_capacity(lane_metrics: dict[str, float]) -> float:
    metrics = dict(lane_metrics or {})
    for key in ("storage_capacity_meters", "lane_length_meters", "length"):
        if key in metrics:
            value = _sanitize_metric(metrics.get(key, 0.0))
            if value > 0.0:
                return value
    vehicle_capacity = _sanitize_metric(metrics.get("vehicle_capacity", 0.0))
    if vehicle_capacity > 0.0:
        return vehicle_capacity * _DEFAULT_QUEUE_VEHICLE_LENGTH_METERS
    return _DEFAULT_LANE_STORAGE_METERS


def _lane_vehicle_count(lane_metrics: dict[str, float]) -> float:
    metrics = dict(lane_metrics or {})
    if "vehicle_count" in metrics:
        return _sanitize_metric(metrics.get("vehicle_count", 0.0))
    return _sanitize_metric(metrics.get("halt_count", 0.0))


def _asymptotic_ratio(value: float, reference: float) -> float:
    sanitized_value = _sanitize_metric(value)
    sanitized_reference = max(_EPSILON, float(reference))
    return float(sanitized_value / (sanitized_value + sanitized_reference))


def _sqrt_unit_load(value: float) -> float:
    return float(math.sqrt(_bounded_ratio(_sanitize_metric(value), 1.0)))


def _log_unit_load(value: float, reference: float = _LOG_LOAD_REFERENCE) -> float:
    unit_value = _bounded_ratio(_sanitize_metric(value), 1.0)
    unit_reference = max(_EPSILON, float(reference))
    return float(math.log1p(unit_value / unit_reference) / math.log1p(1.0 / unit_reference))


def _mean_float(values: list[float]) -> float:
    finite_values = []
    for value in list(values or []):
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric_value):
            finite_values.append(numeric_value)
    if not finite_values:
        return 0.0
    return float(sum(finite_values) / len(finite_values))


def validate_movement_token_version(movement_token_version: str | None) -> str:
    normalized_version = str(movement_token_version or CURRENT5_MOVEMENT_TOKEN_VERSION)
    if normalized_version not in MOVEMENT_TOKEN_VERSION_CHOICES:
        raise ValueError(
            "movement_token_version must be one of "
            f"{MOVEMENT_TOKEN_VERSION_CHOICES}, got {movement_token_version!r}."
        )
    return normalized_version


def movement_token_field_names_for_version(
    movement_token_version: str | None = CURRENT5_MOVEMENT_TOKEN_VERSION,
) -> tuple[str, ...]:
    return MOVEMENT_TOKEN_FIELDS_BY_VERSION[validate_movement_token_version(movement_token_version)]


_EMPTY_LANE_METRIC_VALUES = {
    "halt_count": 0.0,
    "waiting_time_total": 0.0,
    "vehicle_count": 0.0,
    "queue_length_meters": 0.0,
    "storage_capacity": _DEFAULT_LANE_STORAGE_METERS,
    "running_vehicle_space": 0.0,
    "occupancy_ratio": 0.0,
    "speed_ratio": 0.0,
    "queue_storage_ratio": 0.0,
}


def _build_lane_metric_values(lane_metrics: dict[str, float]) -> dict[str, float]:
    metrics = dict(lane_metrics or {})
    halt_count = _sanitize_metric(metrics.get("halt_count", 0.0))
    waiting_time_total = _sanitize_metric(metrics.get("waiting_time_total", 0.0))
    vehicle_count = _lane_vehicle_count(metrics)
    queue_length_meters = _resolve_lane_queue_length_meters(metrics)
    storage_capacity = _lane_storage_capacity(metrics)
    running_vehicle_space = max(0.0, vehicle_count - halt_count) * _DEFAULT_QUEUE_VEHICLE_LENGTH_METERS
    occupancy_ratio = _bounded_ratio(_sanitize_metric(metrics.get("occupancy", 0.0)), 100.0)
    speed_limit = max(_EPSILON, _sanitize_metric(metrics.get("speed_limit", 0.0)))
    speed_ratio = _bounded_ratio(_sanitize_metric(metrics.get("mean_speed", 0.0)), speed_limit)
    queue_storage_ratio = _bounded_ratio(queue_length_meters, storage_capacity)
    return {
        "halt_count": float(halt_count),
        "waiting_time_total": float(waiting_time_total),
        "vehicle_count": float(vehicle_count),
        "queue_length_meters": float(queue_length_meters),
        "storage_capacity": float(storage_capacity),
        "running_vehicle_space": float(running_vehicle_space),
        "occupancy_ratio": float(occupancy_ratio),
        "speed_ratio": float(speed_ratio),
        "queue_storage_ratio": float(queue_storage_ratio),
    }


def _build_lane_metric_values_by_id(
    lane_metrics_by_id: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    return {
        str(lane_id): _build_lane_metric_values(metrics)
        for lane_id, metrics in dict(lane_metrics_by_id or {}).items()
        if str(lane_id)
    }


def build_lane_metric_values_snapshot(
    lane_metrics_by_id: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Normalize one scene-wide dynamic lane snapshot exactly once per decision."""
    return LaneMetricValueSnapshot(_build_lane_metric_values_by_id(lane_metrics_by_id))


def _v160_core8_projection_plan(
    *,
    values_snapshot: LaneMetricValueSnapshot,
    movement_lane_ids: list[list[str]],
    movement_receiving_lane_ids: list[list[str]],
    movement_group_ids: list[str] | None = None,
) -> dict[str, Any]:
    resolved_group_ids = list(
        movement_group_ids or ["__single_tls__"] * len(movement_lane_ids)
    )
    if len(resolved_group_ids) != len(movement_lane_ids):
        raise ValueError("movement_group_ids must align with movement rows")
    key = (
        values_snapshot.lane_ids,
        tuple(tuple(str(value) for value in row) for row in movement_lane_ids),
        tuple(
            tuple(str(value) for value in row)
            for row in movement_receiving_lane_ids
        ),
        tuple(str(value) for value in resolved_group_ids),
    )
    cached = _V160_CORE8_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    lane_count = len(values_snapshot.lane_ids)
    movement_count = len(movement_lane_ids)
    raw_in = np.zeros((movement_count, lane_count), dtype=np.float64)
    shared_in = np.zeros_like(raw_in)
    shared_out = np.zeros_like(raw_in)
    binary_out = np.zeros_like(raw_in)
    missing_allocated_storage = np.zeros(movement_count, dtype=np.float64)
    incoming_counts: dict[tuple[str, str], int] = {}
    outgoing_counts: dict[tuple[str, str], int] = {}
    normalized_in_rows = [
        _unique_preserve_order([str(value) for value in row if str(value)])
        for row in movement_lane_ids
    ]
    normalized_out_rows = [
        _unique_preserve_order([str(value) for value in row if str(value)])
        for row in movement_receiving_lane_ids
    ]
    for movement_index, row in enumerate(normalized_in_rows):
        group_id = str(resolved_group_ids[movement_index])
        for lane_id in row:
            count_key = (group_id, lane_id)
            incoming_counts[count_key] = incoming_counts.get(count_key, 0) + 1
    for movement_index, row in enumerate(normalized_out_rows):
        group_id = str(resolved_group_ids[movement_index])
        for lane_id in row:
            count_key = (group_id, lane_id)
            outgoing_counts[count_key] = outgoing_counts.get(count_key, 0) + 1
    for movement_index, row in enumerate(movement_lane_ids):
        group_id = str(resolved_group_ids[movement_index])
        for lane_id_value in row:
            lane_index = values_snapshot.index_by_lane.get(str(lane_id_value))
            if lane_index is not None:
                raw_in[movement_index, lane_index] += 1.0
        for lane_id in normalized_in_rows[movement_index]:
            lane_index = values_snapshot.index_by_lane.get(lane_id)
            count_key = (group_id, lane_id)
            if lane_index is not None:
                shared_in[movement_index, lane_index] = 1.0 / float(
                    max(1, incoming_counts.get(count_key, 1))
                )
            else:
                missing_allocated_storage[movement_index] += (
                    _DEFAULT_LANE_STORAGE_METERS
                    / float(max(1, incoming_counts.get(count_key, 1)))
                )
    for movement_index, row in enumerate(normalized_out_rows):
        group_id = str(resolved_group_ids[movement_index])
        for lane_id in row:
            lane_index = values_snapshot.index_by_lane.get(lane_id)
            if lane_index is not None:
                binary_out[movement_index, lane_index] = 1.0
                shared_out[movement_index, lane_index] = 1.0 / float(
                    max(1, outgoing_counts.get((group_id, lane_id), 1))
                )
    plan = {
        "raw_in": raw_in,
        "shared_in": shared_in,
        "shared_out": shared_out,
        "binary_out": binary_out,
        "missing_allocated_storage": missing_allocated_storage,
        "token_mask": np.asarray([bool(row) for row in movement_lane_ids], dtype=np.bool_),
        "incoming_counts": incoming_counts,
        "outgoing_counts": outgoing_counts,
        "normalized_in_rows": normalized_in_rows,
        "normalized_out_rows": normalized_out_rows,
        "movement_group_ids": resolved_group_ids,
        "missing_incoming": int(
            sum(
                1
                for row in normalized_in_rows
                for lane_id in row
                if lane_id not in values_snapshot.index_by_lane
            )
        ),
        "missing_outgoing": int(
            sum(
                1
                for row in normalized_out_rows
                for lane_id in row
                if lane_id not in values_snapshot.index_by_lane
            )
        ),
    }
    if len(_V160_CORE8_PLAN_CACHE) >= 256:
        _V160_CORE8_PLAN_CACHE.clear()
    _V160_CORE8_PLAN_CACHE[key] = plan
    return plan


def _v160_unit_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.clip(
        np.maximum(0.0, numerator)
        / np.maximum(_EPSILON, np.maximum(0.0, denominator)),
        0.0,
        1.0,
    )


def _build_v160_core8_movement_tokens(
    *,
    values_snapshot: LaneMetricValueSnapshot,
    movement_ids: list[str],
    movement_names: list[str],
    movement_lane_ids: list[list[str]],
    movement_receiving_lane_ids: list[list[str]],
    movement_link_counts: list[int],
    movement_token_field_names: tuple[str, ...],
    movement_group_ids: list[str] | None = None,
) -> dict[str, Any]:
    plan = _v160_core8_projection_plan(
        values_snapshot=values_snapshot,
        movement_lane_ids=movement_lane_ids,
        movement_receiving_lane_ids=movement_receiving_lane_ids,
        movement_group_ids=movement_group_ids,
    )
    matrix = values_snapshot.matrix
    field = {name: index for index, name in enumerate(_LANE_VALUE_FIELD_NAMES)}
    raw_in = plan["raw_in"]
    shared_in = plan["shared_in"]
    shared_out = plan["shared_out"]
    binary_out = plan["binary_out"]
    halt = matrix[:, field["halt_count"]]
    wait = matrix[:, field["waiting_time_total"]]
    vehicle = matrix[:, field["vehicle_count"]]
    queue = matrix[:, field["queue_length_meters"]]
    storage = matrix[:, field["storage_capacity"]]
    running = matrix[:, field["running_vehicle_space"]]
    occupancy = matrix[:, field["occupancy_ratio"]]
    speed_ratio = matrix[:, field["speed_ratio"]]
    queue_storage = matrix[:, field["queue_storage_ratio"]]

    halt_total = raw_in @ halt
    queue_total = raw_in @ queue
    wait_total = raw_in @ wait
    vehicle_total = raw_in @ vehicle
    incoming_demand = shared_in @ vehicle
    observed_in_storage = shared_in @ storage
    allocated_storage = observed_in_storage + plan["missing_allocated_storage"]
    allocated_running = shared_in @ running
    allocated_queue = shared_in @ queue
    upstream_queue_ratio = _v160_unit_ratio(allocated_queue, allocated_storage)
    upstream_running_ratio = _v160_unit_ratio(allocated_running, allocated_storage)
    in_queue_ratio = _v160_unit_ratio(allocated_queue, observed_in_storage)
    in_running_ratio = _v160_unit_ratio(allocated_running, observed_in_storage)
    in_occupancy_ratio = _v160_unit_ratio(
        shared_in @ (occupancy * storage), observed_in_storage
    )
    out_storage = shared_out @ storage
    out_queue_ratio = _v160_unit_ratio(shared_out @ queue, out_storage)
    out_running_ratio = _v160_unit_ratio(shared_out @ running, out_storage)
    out_occupancy_ratio = _v160_unit_ratio(
        shared_out @ (occupancy * storage), out_storage
    )
    wait_per_vehicle = wait_total / np.maximum(1.0, vehicle_total)
    incoming_capacity = allocated_storage / _DEFAULT_QUEUE_VEHICLE_LENGTH_METERS
    in_arrival_ratio = _v160_unit_ratio(incoming_demand, incoming_capacity)
    in_time_loss_numerator = shared_in @ (vehicle * (1.0 - speed_ratio))
    in_time_loss_denominator = shared_in @ vehicle
    in_time_loss = _v160_unit_ratio(
        in_time_loss_numerator, in_time_loss_denominator
    )

    lane_blockage = np.clip(
        1.0 - (1.0 - queue_storage) * (1.0 - occupancy * (1.0 - speed_ratio)),
        0.0,
        1.0,
    )
    receiving_storage = binary_out @ storage
    receiving_count = binary_out.sum(axis=1)
    weighted_blockage = np.divide(
        binary_out @ (lane_blockage * storage),
        np.maximum(_EPSILON, receiving_storage),
    )
    if lane_blockage.size:
        max_blockage = np.where(
            receiving_count > 0,
            np.max(
                np.where(binary_out > 0, lane_blockage[None, :], -np.inf),
                axis=1,
            ),
            0.0,
        )
    else:
        max_blockage = np.zeros(len(movement_lane_ids), dtype=np.float64)
    downstream_blockage = np.where(
        receiving_count <= 0,
        0.0,
        np.where(
            receiving_count == 1,
            weighted_blockage,
            0.85 * weighted_blockage + 0.15 * max_blockage,
        ),
    )
    downstream_blockage = np.clip(downstream_blockage, 0.0, 1.0)

    token_rows: list[list[float]] = []
    wait_urgency_values: list[float] = []
    for index in range(len(movement_lane_ids)):
        in_queue_load = _log_unit_load(float(in_queue_ratio[index]))
        wait_urgency = _asymptotic_ratio(
            float(wait_per_vehicle[index]), _FAST_WAIT_URGENCY_REFERENCE
        )
        arrival_load = _log_unit_load(float(in_arrival_ratio[index]))
        out_queue_load = _log_unit_load(float(out_queue_ratio[index]))
        blockage = float(downstream_blockage[index])
        receiving_capacity = 1.0 - blockage
        release_need = _bounded_ratio(
            0.35 * in_queue_load
            + 0.30 * wait_urgency
            + 0.15 * arrival_load
            + 0.20 * float(in_time_loss[index]),
            1.0,
        )
        blocked_release_risk = _bounded_ratio(release_need * blockage, 1.0)
        wait_urgency_values.append(
            _asymptotic_ratio(float(wait_per_vehicle[index]), _WAIT_URGENCY_REFERENCE)
        )
        token_rows.append(
            [
                in_queue_load,
                wait_urgency,
                arrival_load,
                float(in_time_loss[index]),
                out_queue_load,
                float(out_occupancy_ratio[index]),
                receiving_capacity,
                blocked_release_risk,
            ]
        )
    movement_tokens = np.asarray(token_rows, dtype=np.float32)
    if movement_tokens.size == 0:
        movement_tokens = np.zeros((0, len(movement_token_field_names)), dtype=np.float32)

    incoming_union_indices = [
        values_snapshot.index_by_lane[lane_id]
        for lane_id in dict.fromkeys(key[1] for key in plan["incoming_counts"])
        if lane_id in values_snapshot.index_by_lane
    ]
    outgoing_union_indices = [
        values_snapshot.index_by_lane[lane_id]
        for lane_id in dict.fromkeys(key[1] for key in plan["outgoing_counts"])
        if lane_id in values_snapshot.index_by_lane
    ]
    deduped_incoming = float(vehicle[incoming_union_indices].sum()) if incoming_union_indices else 0.0
    deduped_outgoing_storage = float(storage[outgoing_union_indices].sum()) if outgoing_union_indices else 0.0
    total_incoming = float(incoming_demand.sum())
    incoming_unique_occurrences = sum(len(row) for row in plan["normalized_in_rows"])
    outgoing_unique_occurrences = sum(len(row) for row in plan["normalized_out_rows"])
    receiving_valid_count = int(np.count_nonzero(receiving_count > 0))
    return {
        "movement_tokens": movement_tokens,
        "movement_token_mask": plan["token_mask"].copy(),
        "movement_ids": movement_ids,
        "movement_names": movement_names,
        "movement_lane_ids": movement_lane_ids,
        "movement_receiving_lane_ids": movement_receiving_lane_ids,
        "receiving_segment_lane_ids": movement_receiving_lane_ids,
        "movement_link_counts": movement_link_counts,
        "movement_token_field_names": list(movement_token_field_names),
        "field_availability": {
            name: MOVEMENT_TOKEN_FIELD_AVAILABILITY.get(name, "available")
            for name in movement_token_field_names
        },
        "movement_token_version": UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION,
        "movement_token_count": int(movement_tokens.shape[0]),
        "movement_token_feature_dim": int(movement_tokens.shape[1]),
        "movement_halt_totals": halt_total.astype(float).tolist(),
        "movement_queue_length_totals": queue_total.astype(float).tolist(),
        "movement_wait_totals": wait_total.astype(float).tolist(),
        "movement_vehicle_totals": vehicle_total.astype(float).tolist(),
        "movement_incoming_demand_totals": incoming_demand.astype(float).tolist(),
        "movement_allocated_upstream_storage_totals": allocated_storage.astype(float).tolist(),
        "movement_allocated_running_space_totals": allocated_running.astype(float).tolist(),
        "movement_queue_storage_ratios": upstream_queue_ratio.astype(float).tolist(),
        "movement_upstream_running_ratios": upstream_running_ratio.astype(float).tolist(),
        "movement_wait_urgency_values": wait_urgency_values,
        "movement_downstream_blockage_values": downstream_blockage.astype(float).tolist(),
        "movement_out_queue_storage_ratios": out_queue_ratio.astype(float).tolist(),
        "movement_in_running_ratios": in_running_ratio.astype(float).tolist(),
        "movement_out_running_ratios": out_running_ratio.astype(float).tolist(),
        "movement_in_occupancy_ratios": in_occupancy_ratio.astype(float).tolist(),
        "movement_out_occupancy_ratios": out_occupancy_ratio.astype(float).tolist(),
        "movement_missing_incoming_lane_metric_count": int(plan["missing_incoming"]),
        "movement_missing_outgoing_lane_metric_count": int(plan["missing_outgoing"]),
        "movement_incoming_demand_total": total_incoming,
        "deduped_incoming_demand_total": deduped_incoming,
        "deduped_outgoing_storage_total": deduped_outgoing_storage,
        "movement_incoming_demand_duplicate_factor": (
            total_incoming / max(_EPSILON, deduped_incoming)
            if deduped_incoming > 0.0
            else 1.0
        ),
        "movement_incoming_lane_duplicate_factor": float(
            incoming_unique_occurrences / max(1, len(plan["incoming_counts"]))
        ),
        "movement_outgoing_lane_duplicate_factor": (
            float(outgoing_unique_occurrences / max(1, len(plan["outgoing_counts"])))
            if plan["outgoing_counts"]
            else 1.0
        ),
        "outgoing_data_coverage": float(
            receiving_valid_count / max(1, len(movement_lane_ids))
        ),
        "receiving_segment_valid_count": receiving_valid_count,
        "v160_core8_projection_fast_path": True,
    }


def build_multi_tls_core8_movement_results(
    *,
    static_contexts: list[TlsStaticContext],
    lane_metric_values_snapshot: LaneMetricValueSnapshot,
) -> dict[str, dict[str, Any]]:
    """Project all TLS movements in one scene-level dense operation."""
    flat_ids: list[str] = []
    flat_names: list[str] = []
    flat_in: list[list[str]] = []
    flat_out: list[list[str]] = []
    flat_links: list[int] = []
    group_ids: list[str] = []
    slices: list[tuple[TlsStaticContext, int, int]] = []
    for context in static_contexts:
        start = len(flat_ids)
        count = len(context.movement_ids)
        flat_ids.extend(list(context.movement_ids))
        flat_names.extend(list(context.movement_names))
        flat_in.extend([list(row) for row in context.movement_lane_ids])
        flat_out.extend([list(row) for row in context.movement_receiving_lane_ids])
        flat_links.extend([int(value) for value in context.movement_link_counts])
        group_ids.extend([str(context.tls_id)] * count)
        slices.append((context, start, start + count))
    combined = _build_v160_core8_movement_tokens(
        values_snapshot=lane_metric_values_snapshot,
        movement_ids=flat_ids,
        movement_names=flat_names,
        movement_lane_ids=flat_in,
        movement_receiving_lane_ids=flat_out,
        movement_link_counts=flat_links,
        movement_token_field_names=UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_FIELD_NAMES,
        movement_group_ids=group_ids,
    )
    per_movement_list_keys = (
        "movement_ids",
        "movement_names",
        "movement_lane_ids",
        "movement_receiving_lane_ids",
        "receiving_segment_lane_ids",
        "movement_link_counts",
        "movement_halt_totals",
        "movement_queue_length_totals",
        "movement_wait_totals",
        "movement_vehicle_totals",
        "movement_incoming_demand_totals",
        "movement_allocated_upstream_storage_totals",
        "movement_allocated_running_space_totals",
        "movement_queue_storage_ratios",
        "movement_upstream_running_ratios",
        "movement_wait_urgency_values",
        "movement_downstream_blockage_values",
        "movement_out_queue_storage_ratios",
        "movement_in_running_ratios",
        "movement_out_running_ratios",
        "movement_in_occupancy_ratios",
        "movement_out_occupancy_ratios",
    )
    results: dict[str, dict[str, Any]] = {}
    vehicle_index = _LANE_VALUE_FIELD_NAMES.index("vehicle_count")
    storage_index = _LANE_VALUE_FIELD_NAMES.index("storage_capacity")
    for context, start, end in slices:
        row = {
            key: value
            for key, value in combined.items()
            if key not in per_movement_list_keys
            and key not in {"movement_tokens", "movement_token_mask"}
        }
        for key in per_movement_list_keys:
            row[key] = list(combined[key][start:end])
        row["movement_tokens"] = combined["movement_tokens"][start:end].copy()
        row["movement_token_mask"] = combined["movement_token_mask"][start:end].copy()
        row["movement_token_count"] = int(end - start)
        incoming_rows = [
            _unique_preserve_order([str(value) for value in values if str(value)])
            for values in context.movement_lane_ids
        ]
        outgoing_rows = [
            _unique_preserve_order([str(value) for value in values if str(value)])
            for values in context.movement_receiving_lane_ids
        ]
        incoming_union = list(dict.fromkeys(lane for values in incoming_rows for lane in values))
        outgoing_union = list(dict.fromkeys(lane for values in outgoing_rows for lane in values))
        incoming_indices = [
            lane_metric_values_snapshot.index_by_lane[lane]
            for lane in incoming_union
            if lane in lane_metric_values_snapshot.index_by_lane
        ]
        outgoing_indices = [
            lane_metric_values_snapshot.index_by_lane[lane]
            for lane in outgoing_union
            if lane in lane_metric_values_snapshot.index_by_lane
        ]
        total_incoming = float(sum(row["movement_incoming_demand_totals"]))
        deduped_incoming = (
            float(lane_metric_values_snapshot.matrix[incoming_indices, vehicle_index].sum())
            if incoming_indices
            else 0.0
        )
        deduped_outgoing_storage = (
            float(lane_metric_values_snapshot.matrix[outgoing_indices, storage_index].sum())
            if outgoing_indices
            else 0.0
        )
        receiving_valid_count = sum(
            1
            for values in outgoing_rows
            if any(lane in lane_metric_values_snapshot.index_by_lane for lane in values)
        )
        row.update(
            {
                "movement_missing_incoming_lane_metric_count": int(
                    sum(
                        1
                        for values in incoming_rows
                        for lane in values
                        if lane not in lane_metric_values_snapshot.index_by_lane
                    )
                ),
                "movement_missing_outgoing_lane_metric_count": int(
                    sum(
                        1
                        for values in outgoing_rows
                        for lane in values
                        if lane not in lane_metric_values_snapshot.index_by_lane
                    )
                ),
                "movement_incoming_demand_total": total_incoming,
                "deduped_incoming_demand_total": deduped_incoming,
                "deduped_outgoing_storage_total": deduped_outgoing_storage,
                "movement_incoming_demand_duplicate_factor": (
                    total_incoming / max(_EPSILON, deduped_incoming)
                    if deduped_incoming > 0.0
                    else 1.0
                ),
                "movement_incoming_lane_duplicate_factor": float(
                    sum(len(values) for values in incoming_rows)
                    / max(1, len(incoming_union))
                ),
                "movement_outgoing_lane_duplicate_factor": (
                    float(
                        sum(len(values) for values in outgoing_rows)
                        / max(1, len(outgoing_union))
                    )
                    if outgoing_union
                    else 1.0
                ),
                "outgoing_data_coverage": float(
                    receiving_valid_count / max(1, len(incoming_rows))
                ),
                "receiving_segment_valid_count": int(receiving_valid_count),
                "v160_scene_batched_core8": True,
            }
        )
        results[str(context.tls_id)] = row
    return results


def _get_lane_metric_values(
    *,
    lane_id: str,
    lane_metrics_by_id: dict[str, dict[str, float]],
    lane_metric_values_by_id: dict[str, dict[str, float]],
) -> dict[str, float]:
    normalized_lane_id = str(lane_id)
    if not normalized_lane_id or normalized_lane_id not in lane_metrics_by_id:
        return _EMPTY_LANE_METRIC_VALUES
    if normalized_lane_id not in lane_metric_values_by_id:
        lane_metric_values_by_id[normalized_lane_id] = _build_lane_metric_values(
            lane_metrics_by_id.get(normalized_lane_id, {})
        )
    return lane_metric_values_by_id[normalized_lane_id]


def _shared_lane_ratio(
    *,
    lane_ids: list[str],
    lane_metrics_by_id: dict[str, dict[str, float]],
    share_count_by_lane: dict[str, int],
    numerator_key: str,
    lane_metric_values_by_id: dict[str, dict[str, float]] | None = None,
) -> float:
    numerator = 0.0
    denominator = 0.0
    values_by_id = lane_metric_values_by_id if lane_metric_values_by_id is not None else {}
    for lane_id in _unique_preserve_order([str(value) for value in lane_ids if str(value)]):
        if lane_id not in lane_metrics_by_id:
            continue
        values = values_by_id.get(lane_id)
        if values is None:
            values = _get_lane_metric_values(
                lane_id=lane_id,
                lane_metrics_by_id=lane_metrics_by_id,
                lane_metric_values_by_id=values_by_id,
            )
        share_count = float(max(1, int(share_count_by_lane.get(lane_id, 1))))
        numerator += _sanitize_metric(values.get(numerator_key, 0.0)) / share_count
        denominator += values["storage_capacity"] / share_count
    return _bounded_ratio(numerator, denominator) if denominator > 0.0 else 0.0


def _shared_lane_occupancy_ratio(
    *,
    lane_ids: list[str],
    lane_metrics_by_id: dict[str, dict[str, float]],
    share_count_by_lane: dict[str, int],
    lane_metric_values_by_id: dict[str, dict[str, float]] | None = None,
) -> float:
    numerator = 0.0
    denominator = 0.0
    values_by_id = lane_metric_values_by_id if lane_metric_values_by_id is not None else {}
    for lane_id in _unique_preserve_order([str(value) for value in lane_ids if str(value)]):
        if lane_id not in lane_metrics_by_id:
            continue
        values = values_by_id.get(lane_id)
        if values is None:
            values = _get_lane_metric_values(
                lane_id=lane_id,
                lane_metrics_by_id=lane_metrics_by_id,
                lane_metric_values_by_id=values_by_id,
            )
        share_count = float(max(1, int(share_count_by_lane.get(lane_id, 1))))
        storage_capacity = values["storage_capacity"]
        occupancy_ratio = values["occupancy_ratio"]
        numerator += occupancy_ratio * storage_capacity / share_count
        denominator += storage_capacity / share_count
    return _bounded_ratio(numerator, denominator) if denominator > 0.0 else 0.0


def _lane_running_vehicle_space(lane_metrics: dict[str, float]) -> float:
    metrics = dict(lane_metrics or {})
    running_vehicle_count = max(
        0.0,
        _lane_vehicle_count(metrics) - _sanitize_metric(metrics.get("halt_count", 0.0)),
    )
    return float(running_vehicle_count * _DEFAULT_QUEUE_VEHICLE_LENGTH_METERS)


def _compute_downstream_blockage(
    *,
    receiving_lane_ids: list[str],
    lane_metrics_by_id: dict[str, dict[str, float]],
    lane_metric_values_by_id: dict[str, dict[str, float]] | None = None,
) -> float:
    lane_ids = _unique_preserve_order([str(value) for value in receiving_lane_ids if str(value)])
    if not lane_ids:
        return 0.0
    values_by_id = lane_metric_values_by_id if lane_metric_values_by_id is not None else {}
    weighted_sum = 0.0
    capacity_sum = 0.0
    max_blockage = 0.0
    observed_lane_count = 0
    for lane_id in lane_ids:
        if lane_id not in lane_metrics_by_id:
            continue
        values = values_by_id.get(lane_id)
        if values is None:
            values = _get_lane_metric_values(
                lane_id=lane_id,
                lane_metrics_by_id=lane_metrics_by_id,
                lane_metric_values_by_id=values_by_id,
            )
        storage_capacity = values["storage_capacity"]
        queue_storage_ratio = values["queue_storage_ratio"]
        occupancy_ratio = values["occupancy_ratio"]
        speed_ratio = values["speed_ratio"]
        slow_occupancy = occupancy_ratio * (1.0 - speed_ratio)
        lane_blockage = 1.0 - (1.0 - queue_storage_ratio) * (1.0 - slow_occupancy)
        lane_blockage = _bounded_ratio(lane_blockage, 1.0)
        capacity = max(_EPSILON, storage_capacity)
        weighted_sum += lane_blockage * capacity
        capacity_sum += capacity
        max_blockage = max(max_blockage, lane_blockage)
        observed_lane_count += 1
    if observed_lane_count <= 0 or capacity_sum <= 0.0:
        return 0.0
    weighted_mean = weighted_sum / capacity_sum
    if observed_lane_count == 1:
        return float(_bounded_ratio(weighted_mean, 1.0))
    return float(_bounded_ratio(0.85 * weighted_mean + 0.15 * max_blockage, 1.0))


def _safe_lane_queue_length_meters(lane_id: str) -> float:
    # SUMO defines both values over the same last-step vehicle population. The
    # aggregate path avoids one vehicle-id RPC plus two RPCs per queued vehicle.
    try:
        halting = _sanitize_metric(
            traci.lane.getLastStepHaltingNumber(lane_id)
        )
        mean_length = _sanitize_metric(traci.lane.getLastStepLength(lane_id))
        if halting >= 0.0 and mean_length > 0.0:
            return float(halting * mean_length)
    except Exception:
        pass
    try:
        vehicle_ids = list(traci.lane.getLastStepVehicleIDs(lane_id) or [])
    except Exception:
        return 0.0

    total_length = 0.0
    for vehicle_id in vehicle_ids:
        try:
            speed = _sanitize_metric(traci.vehicle.getSpeed(vehicle_id))
            if speed > _QUEUE_SPEED_THRESHOLD:
                continue
            total_length += _sanitize_metric(traci.vehicle.getLength(vehicle_id))
        except Exception:
            continue
    return float(total_length)


def _bounded_ratio(value: float, denominator: float) -> float:
    sanitized_value = _sanitize_metric(value)
    sanitized_denominator = max(_EPSILON, float(denominator))
    return float(max(0.0, min(1.0, sanitized_value / sanitized_denominator)))


# ===== original module: observation_batch.py =====
from formal_runtime.features.core import (
    CURRENT5_MOVEMENT_TOKEN_VERSION,
    NEIGHBOR_CONTEXT_MODE_OFF,
    build_padded_multi_control_batch,
    build_lane_metric_values_snapshot,
    build_multi_tls_core8_movement_results,
    build_tls_lane_metric_snapshot,
    build_tls_multi_control_observation,
    get_tls_static_context,
    record_v160_observation_timing,
)
from formal_runtime.env.sumo_env import SumoEnv
from semantic_interface.semantic_adapter import DEFAULT_CANDIDATE_SET_MODE


def compute_local_wait_norm(observation: dict[str, Any]) -> float:
    wait_totals = observation.get("movement_wait_totals")
    if wait_totals is not None:
        values = np.asarray(wait_totals, dtype=np.float64).reshape(-1)
        finite_values = values[np.isfinite(values)]
        if int(finite_values.size) > 0:
            return float(sum(max(0.0, float(value)) for value in finite_values))
    tokens = np.asarray(observation.get("movement_tokens", []), dtype=np.float32)
    if tokens.ndim != 2 or tokens.shape[0] == 0:
        return 0.0
    field_names = [str(value) for value in observation.get("movement_token_field_names", [])]
    try:
        wait_index = field_names.index("waiting_time_total_norm")
    except ValueError:
        return 0.0
    if wait_index >= int(tokens.shape[1]):
        return 0.0
    mask = np.asarray(observation.get("movement_token_mask", np.ones(tokens.shape[0], dtype=np.bool_)), dtype=np.bool_)
    if mask.shape != (tokens.shape[0],):
        mask = np.ones(tokens.shape[0], dtype=np.bool_)
    return float(np.asarray(tokens[mask, wait_index], dtype=np.float64).sum())

def collect_multi_tls_observation_batch(
    *,
    env: SumoEnv,
    candidate_feature_version: str,
    state_feature_version: str,
    semantic_mask_mode: str,
    candidate_set_mode: str = DEFAULT_CANDIDATE_SET_MODE,
    static_context_cache: bool = False,
    lane_metric_snapshot: bool = False,
    movement_service_age_by_tls: dict[str, dict[str, float]] | None = None,
    recently_active_movement_ids_by_tls: dict[str, set[str] | list[str] | tuple[str, ...]] | None = None,
    recent_activity_age_by_tls: dict[str, dict[str, float]] | None = None,
    recent_activity_window: int | None = None,
    movement_feature_group: str | None = None,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
    neighbor_context_mode: str = NEIGHBOR_CONTEXT_MODE_OFF,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    batch_started = time.perf_counter()
    tls_ids = [str(tls_id) for tls_id in env.get_all_tls_ids()]
    static_started = time.perf_counter()
    static_contexts = {
        tls_id: get_tls_static_context(env, tls_id, use_cache=bool(static_context_cache))
        for tls_id in tls_ids
    }
    record_v160_observation_timing(
        "batch_static_context", time.perf_counter() - static_started, 1
    )
    lane_started = time.perf_counter()
    shared_lane_metric_snapshot = (
        build_tls_lane_metric_snapshot(
            static_contexts=list(static_contexts.values()),
            subscription_owner=env,
        )
        if lane_metric_snapshot
        else None
    )
    record_v160_observation_timing(
        "batch_lane_snapshot", time.perf_counter() - lane_started, 1
    )
    lane_values_started = time.perf_counter()
    shared_lane_metric_values_snapshot = (
        build_lane_metric_values_snapshot(shared_lane_metric_snapshot)
        if shared_lane_metric_snapshot is not None
        else None
    )
    record_v160_observation_timing(
        "batch_lane_values", time.perf_counter() - lane_values_started, 1
    )
    core8_started = time.perf_counter()
    precomputed_core8_by_tls = (
        build_multi_tls_core8_movement_results(
            static_contexts=list(static_contexts.values()),
            lane_metric_values_snapshot=shared_lane_metric_values_snapshot,
        )
        if (
            movement_token_version == "updown_traffic_v3_core8"
            and shared_lane_metric_values_snapshot is not None
        )
        else {}
    )
    record_v160_observation_timing(
        "batch_core8_movement", time.perf_counter() - core8_started, 1
    )
    observations_started = time.perf_counter()
    observations = [
        build_tls_multi_control_observation(
            env,
            tls_id=tls_id,
            candidate_feature_version=candidate_feature_version,
            semantic_mask_mode=semantic_mask_mode,
            candidate_set_mode=candidate_set_mode,
            state_feature_version=state_feature_version,
            static_context=static_contexts.get(tls_id),
            lane_metric_snapshot=shared_lane_metric_snapshot,
            lane_metric_values_snapshot=shared_lane_metric_values_snapshot,
            precomputed_movement_tokens_result=precomputed_core8_by_tls.get(tls_id),
            movement_service_age_by_id=dict((movement_service_age_by_tls or {}).get(tls_id, {})),
            recently_active_movement_ids=list((recently_active_movement_ids_by_tls or {}).get(tls_id, [])),
            recent_activity_age_by_movement_id=dict((recent_activity_age_by_tls or {}).get(tls_id, {})),
            recent_activity_window=recent_activity_window,
            movement_feature_group=movement_feature_group,
            movement_token_version=movement_token_version,
            neighbor_context_mode=neighbor_context_mode,
        )
        for tls_id in tls_ids
    ]
    record_v160_observation_timing(
        "batch_tls_observations", time.perf_counter() - observations_started, 1
    )
    setattr(
        env,
        "_latest_observation_runtime",
        {
            "tls_ids": tls_ids,
            "tls_static_contexts": static_contexts,
            "lane_metric_snapshot": dict(shared_lane_metric_snapshot or {}),
            "lane_metric_values_snapshot_count": int(
                len(shared_lane_metric_values_snapshot or {})
            ),
            "lane_ids": list((shared_lane_metric_snapshot or {}).keys()),
            "movement_service_age_by_tls": dict(movement_service_age_by_tls or {}),
            "recently_active_movement_ids_by_tls": {
                str(tls_id): list(values or [])
                for tls_id, values in dict(recently_active_movement_ids_by_tls or {}).items()
            },
            "recent_activity_age_by_tls": {
                str(tls_id): dict(values or {})
                for tls_id, values in dict(recent_activity_age_by_tls or {}).items()
            },
            "recent_activity_window": int(recent_activity_window or 0),
            "movement_feature_group": str(movement_feature_group or "all"),
            "movement_token_version": str(movement_token_version),
            "neighbor_context_mode": str(neighbor_context_mode),
            "candidate_set_mode": str(candidate_set_mode),
            "lane_subscription_diagnostics": dict(
                getattr(env, "_v160_lane_subscription_diagnostics", {}) or {}
            ),
        },
    )
    padding_started = time.perf_counter()
    padded = build_padded_multi_control_batch(observations)
    record_v160_observation_timing(
        "batch_padding", time.perf_counter() - padding_started, 1
    )
    record_v160_observation_timing(
        "batch_total", time.perf_counter() - batch_started, 1
    )
    return observations, padded


__all__ = [
    "collect_multi_tls_observation_batch",
    "compute_local_wait_norm",
]

