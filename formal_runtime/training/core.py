from __future__ import annotations
"""Merged training implementation: readable source sections."""

# ===== original module: action_legality.py =====
from typing import Any

import torch

DECISION_ELIGIBILITY_MODE_OFF = "off"
DECISION_ELIGIBILITY_MODE_ACTOR_LOSS_MASK_ONLY = "actor_loss_mask_only"
DECISION_ELIGIBILITY_MODE_HARD_PRESAMPLE_MASK = "hard_presample_mask"
DECISION_ELIGIBILITY_MODES = (
    DECISION_ELIGIBILITY_MODE_OFF,
    DECISION_ELIGIBILITY_MODE_ACTOR_LOSS_MASK_ONLY,
    DECISION_ELIGIBILITY_MODE_HARD_PRESAMPLE_MASK,
)

PRE_DISPATCH_LEGAL_MASK_MODE_OFF = "off"
PRE_DISPATCH_LEGAL_MASK_MODE_ACTOR_LOSS_MASK_ONLY = "actor_loss_mask_only"
PRE_DISPATCH_LEGAL_MASK_MODE_HARD_PRESAMPLE_MASK = "hard_presample_mask"
PRE_DISPATCH_LEGAL_MASK_MODES = (
    PRE_DISPATCH_LEGAL_MASK_MODE_OFF,
    PRE_DISPATCH_LEGAL_MASK_MODE_ACTOR_LOSS_MASK_ONLY,
    PRE_DISPATCH_LEGAL_MASK_MODE_HARD_PRESAMPLE_MASK,
)


def phase_state_is_transition_like(phase_state: Any) -> bool:
    state = str(phase_state or "")
    if not state:
        return True
    lowered = state.lower()
    has_green = any(signal in lowered for signal in ("g", "s"))
    has_yellow = "y" in lowered
    return bool(has_yellow or not has_green)


def normalize_decision_eligibility_mode(
    mode: str | None,
    *,
    legacy_enable_decision_eligibility_mask: bool = False,
) -> str:
    if mode is None or str(mode).strip() == "":
        return (
            DECISION_ELIGIBILITY_MODE_HARD_PRESAMPLE_MASK
            if bool(legacy_enable_decision_eligibility_mask)
            else DECISION_ELIGIBILITY_MODE_OFF
        )
    normalized = str(mode).strip().lower()
    if normalized not in DECISION_ELIGIBILITY_MODES:
        supported = ", ".join(DECISION_ELIGIBILITY_MODES)
        raise ValueError(f"Unsupported decision_eligibility_mode={mode!r}. Supported: {supported}.")
    return normalized


def normalize_pre_dispatch_legal_mask_mode(
    mode: str | None,
    *,
    legacy_enable_pre_dispatch_legal_mask: bool = False,
) -> str:
    if mode is None or str(mode).strip() == "":
        return (
            PRE_DISPATCH_LEGAL_MASK_MODE_HARD_PRESAMPLE_MASK
            if bool(legacy_enable_pre_dispatch_legal_mask)
            else PRE_DISPATCH_LEGAL_MASK_MODE_OFF
        )
    normalized = str(mode).strip().lower()
    if normalized not in PRE_DISPATCH_LEGAL_MASK_MODES:
        supported = ", ".join(PRE_DISPATCH_LEGAL_MASK_MODES)
        raise ValueError(f"Unsupported pre_dispatch_legal_mask_mode={mode!r}. Supported: {supported}.")
    return normalized


def build_action_legality_masks(
    *,
    tls_ids: list[str],
    candidate_phase_ids,
    cand_mask,
    current_phase_by_tls: dict[str, int] | None = None,
    phase_hold_steps_by_tls: dict[str, int] | None = None,
    phase_states_by_tls: dict[str, dict[int, str]] | None = None,
    min_hold_decisions: int = 0,
    enable_decision_eligibility_mask: bool = False,
    enable_pre_dispatch_legal_mask: bool = False,
    decision_eligibility_mode: str | None = None,
    pre_dispatch_legal_mask_mode: str | None = None,
) -> dict[str, Any]:
    decision_mode = normalize_decision_eligibility_mode(
        decision_eligibility_mode,
        legacy_enable_decision_eligibility_mask=enable_decision_eligibility_mask,
    )
    legal_mode = normalize_pre_dispatch_legal_mask_mode(
        pre_dispatch_legal_mask_mode,
        legacy_enable_pre_dispatch_legal_mask=enable_pre_dispatch_legal_mask,
    )
    phase_tensor = torch.as_tensor(candidate_phase_ids, dtype=torch.long)
    base_mask = torch.as_tensor(cand_mask, dtype=torch.bool, device=phase_tensor.device)
    if phase_tensor.dim() != 2 or base_mask.shape != phase_tensor.shape:
        raise ValueError(
            "candidate_phase_ids and cand_mask must have matching shape [N, K], "
            f"got {tuple(phase_tensor.shape)} and {tuple(base_mask.shape)}."
        )
    tls_id_list = [str(tls_id) for tls_id in list(tls_ids or [])]
    if len(tls_id_list) != int(phase_tensor.shape[0]):
        raise ValueError(
            f"tls_ids length must match N={int(phase_tensor.shape[0])}, got {len(tls_id_list)}."
        )

    current_phase_by_tls = {str(k): int(v) for k, v in dict(current_phase_by_tls or {}).items()}
    phase_hold_steps_by_tls = {
        str(k): int(v) for k, v in dict(phase_hold_steps_by_tls or {}).items()
    }
    phase_states_by_tls = {
        str(tls_id): {int(k): str(v) for k, v in dict(states or {}).items()}
        for tls_id, states in dict(phase_states_by_tls or {}).items()
    }
    min_hold = max(0, int(min_hold_decisions))
    legal_candidate_mask = base_mask.clone()
    if legal_mode != PRE_DISPATCH_LEGAL_MASK_MODE_OFF:
        for row_index, tls_id in enumerate(tls_id_list):
            phase_states = phase_states_by_tls.get(tls_id, {})
            for candidate_index in range(int(phase_tensor.shape[1])):
                if not bool(base_mask[row_index, candidate_index].item()):
                    legal_candidate_mask[row_index, candidate_index] = False
                    continue
                phase_id = int(phase_tensor[row_index, candidate_index].item())
                if phase_state_is_transition_like(phase_states.get(phase_id, "")):
                    legal_candidate_mask[row_index, candidate_index] = False

    hold_action_idx = torch.full(
        (int(phase_tensor.shape[0]),),
        -1,
        dtype=torch.long,
        device=phase_tensor.device,
    )
    decision_eligible_values: list[bool] = []
    reason_min_hold = 0
    reason_transition = 0
    reason_forced_hold = 0
    reason_no_legal_candidate = 0

    for row_index, tls_id in enumerate(tls_id_list):
        current_phase = current_phase_by_tls.get(tls_id)
        phase_states = phase_states_by_tls.get(tls_id, {})
        current_transition = (
            True
            if current_phase is None
            else phase_state_is_transition_like(phase_states.get(int(current_phase), ""))
        )
        hold_steps = int(phase_hold_steps_by_tls.get(tls_id, 0))
        min_hold_blocked = hold_steps < min_hold
        if current_phase is not None:
            current_matches = (phase_tensor[row_index] == int(current_phase)) & base_mask[row_index]
            indices = torch.nonzero(current_matches, as_tuple=False).reshape(-1)
            if indices.numel() > 0:
                hold_action_idx[row_index] = int(indices[0].item())
        candidate_mask_for_eligibility = (
            legal_candidate_mask[row_index]
            if legal_mode != PRE_DISPATCH_LEGAL_MASK_MODE_OFF
            else base_mask[row_index]
        )
        has_eligible_candidate = bool(candidate_mask_for_eligibility.any().item())
        has_base_candidate = bool(base_mask[row_index].any().item())
        if decision_mode == DECISION_ELIGIBILITY_MODE_OFF:
            eligible = has_base_candidate
        else:
            eligible = bool(has_eligible_candidate and not current_transition and not min_hold_blocked)
        decision_eligible_values.append(eligible)
        if not eligible:
            if current_transition and decision_mode != DECISION_ELIGIBILITY_MODE_OFF:
                reason_transition += 1
            if min_hold_blocked and decision_mode != DECISION_ELIGIBILITY_MODE_OFF:
                reason_min_hold += 1
                reason_forced_hold += 1
            if not has_eligible_candidate:
                reason_no_legal_candidate += 1

    decision_eligible_mask = torch.tensor(
        decision_eligible_values,
        dtype=torch.bool,
        device=phase_tensor.device,
    )
    action_selection_mask = (
        legal_candidate_mask.clone()
        if legal_mode == PRE_DISPATCH_LEGAL_MASK_MODE_HARD_PRESAMPLE_MASK
        else base_mask.clone()
    )
    if decision_mode == DECISION_ELIGIBILITY_MODE_HARD_PRESAMPLE_MASK:
        for row_index in range(int(action_selection_mask.shape[0])):
            if bool(decision_eligible_mask[row_index].item()):
                continue
            row_mask = torch.zeros_like(action_selection_mask[row_index])
            hold_idx = int(hold_action_idx[row_index].item())
            if 0 <= hold_idx < int(action_selection_mask.shape[1]):
                row_mask[hold_idx] = True
            elif bool(base_mask[row_index].any().item()):
                first_idx = int(torch.nonzero(base_mask[row_index], as_tuple=False)[0].item())
                row_mask[first_idx] = True
            action_selection_mask[row_index] = row_mask

    candidate_before = int(base_mask.sum().item())
    candidate_after = int(action_selection_mask.sum().item())
    legal_counts = legal_candidate_mask.sum(dim=1).to(dtype=torch.float32)
    diagnostics = {
        "decision_eligibility_mode": decision_mode,
        "pre_dispatch_legal_mask_mode": legal_mode,
        "decision_eligible_count": int(decision_eligible_mask.sum().item()),
        "decision_ineligible_count": int((~decision_eligible_mask).sum().item()),
        "decision_eligible_rate": float(
            decision_eligible_mask.float().mean().item()
            if decision_eligible_mask.numel()
            else 0.0
        ),
        "ineligible_reason_min_hold": int(reason_min_hold),
        "ineligible_reason_transition": int(reason_transition),
        "ineligible_reason_forced_hold": int(reason_forced_hold),
        "ineligible_reason_no_legal_candidate": int(reason_no_legal_candidate),
        "legal_candidate_count_mean": float(legal_counts.mean().item())
        if legal_counts.numel()
        else 0.0,
        "legal_candidate_count_min": int(legal_counts.min().item())
        if legal_counts.numel()
        else 0,
        "legal_candidate_count_max": int(legal_counts.max().item())
        if legal_counts.numel()
        else 0,
        "no_legal_candidate_count": int((legal_counts <= 0).sum().item()),
        "pre_dispatch_mask_applied_count": int(candidate_before - int(legal_candidate_mask.sum().item()))
        if legal_mode != PRE_DISPATCH_LEGAL_MASK_MODE_OFF
        else 0,
        "candidate_mask_before_legal_count": int(candidate_before),
        "candidate_mask_after_legal_count": int(candidate_after),
    }
    return {
        "decision_eligible_mask": decision_eligible_mask,
        "legal_candidate_mask": legal_candidate_mask,
        "action_selection_mask": action_selection_mask,
        "hold_action_idx": hold_action_idx,
        "diagnostics": diagnostics,
    }


# ===== original module: action_selection.py =====
from typing import Optional

TRAIN_ACTION_MODES = ("greedy", "categorical", "epsilon_greedy", "temperature")
EVAL_ACTION_MODES = ("greedy",)


def select_candidate_actions(
    logits,
    cand_mask,
    mode: str,
    temperature: float = 1.0,
    epsilon: float = 0.0,
    generator: Optional[torch.Generator] = None,
):
    """
    Select candidate actions from masked logits.

    Returns:
      action_idx
      greedy_action_idx
      action_log_prob
      action_entropy
      greedy_match_mask
      selection_diagnostics
    """
    if str(mode) not in TRAIN_ACTION_MODES:
        raise ValueError(f"Unsupported train action mode: {mode!r}")
    logits_tensor = torch.as_tensor(logits)
    if logits_tensor.dim() != 2:
        raise ValueError(f"logits must have shape [N, K], got {tuple(logits_tensor.shape)}.")
    mask = torch.as_tensor(cand_mask, device=logits_tensor.device, dtype=torch.bool)
    if mask.shape != logits_tensor.shape:
        raise ValueError(
            "cand_mask shape must match logits shape, "
            f"got cand_mask={tuple(mask.shape)}, logits={tuple(logits_tensor.shape)}."
        )
    if logits_tensor.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
        logits_tensor = logits_tensor.float()

    logits_nan_count = int(torch.isnan(logits_tensor).sum().detach().cpu().item())
    logits_inf_count = int(torch.isinf(logits_tensor).sum().detach().cpu().item())
    valid_count = mask.sum(dim=1)
    no_valid_mask = valid_count <= 0
    effective_mask = mask.clone()
    if bool(no_valid_mask.any().item()):
        effective_mask[no_valid_mask, 0] = True

    sanitized_logits = torch.nan_to_num(
        logits_tensor.float(),
        nan=0.0,
        posinf=1.0e6,
        neginf=-1.0e6,
    )
    masked_logits = sanitized_logits.masked_fill(~effective_mask, -1.0e9)
    greedy_action_idx = torch.argmax(masked_logits, dim=1)

    normalized_mode = str(mode)
    if normalized_mode == "greedy":
        action_idx = greedy_action_idx.clone()
    elif normalized_mode in {"categorical", "temperature"}:
        scaled_logits = masked_logits / max(float(temperature), 1.0e-6)
        probs = torch.softmax(scaled_logits, dim=1) * effective_mask.to(dtype=torch.float32)
        probs = _renormalize_probabilities(probs, effective_mask)
        action_idx = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
    elif normalized_mode == "epsilon_greedy":
        probs = _uniform_valid_probabilities(effective_mask)
        random_action_idx = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
        explore = _rand_like(valid_count.float(), generator=generator) < float(epsilon)
        action_idx = torch.where(explore, random_action_idx, greedy_action_idx)
    else:  # pragma: no cover - guarded above.
        raise ValueError(f"Unsupported train action mode: {mode!r}")

    log_probs = torch.log_softmax(masked_logits / max(float(temperature), 1.0e-6), dim=1)
    probs_for_entropy = torch.softmax(
        masked_logits / max(float(temperature), 1.0e-6),
        dim=1,
    ) * effective_mask.to(dtype=torch.float32)
    probs_for_entropy = _renormalize_probabilities(probs_for_entropy, effective_mask)
    action_log_prob = log_probs.gather(1, action_idx[:, None]).squeeze(1)
    action_entropy = -(
        probs_for_entropy * torch.log(torch.clamp(probs_for_entropy, min=1.0e-12))
    ).sum(dim=1)
    greedy_match_mask = action_idx == greedy_action_idx
    invalid_candidate_sampled = ~mask.gather(1, action_idx[:, None]).squeeze(1)
    invalid_candidate_sampled_count = int(
        invalid_candidate_sampled.sum().detach().cpu().item()
    )

    top2_margin = _top2_logit_margins(masked_logits, effective_mask)
    diagnostics = {
        "train_action_mode": normalized_mode,
        "sampling_temperature": float(temperature),
        "epsilon_value": float(epsilon),
        "greedy_sample_match_rate": _mean_float(greedy_match_mask.float()),
        "sampled_action_entropy": _mean_float(action_entropy),
        "greedy_action_entropy": _mean_float(action_entropy),
        "top1_action_share": _top1_share(action_idx),
        "top2_logit_margin_mean": _mean_float(top2_margin),
        "top2_logit_margin_std": _std_float(top2_margin),
        "invalid_candidate_sampled_count": int(invalid_candidate_sampled_count),
        "valid_candidate_count_mean": _mean_float(valid_count.float()),
        "no_valid_candidate_fallback_count": int(no_valid_mask.sum().detach().cpu().item()),
        "logits_nan_count": int(logits_nan_count),
        "logits_inf_count": int(logits_inf_count),
    }
    return (
        action_idx.to(dtype=torch.long),
        greedy_action_idx.to(dtype=torch.long),
        action_log_prob,
        action_entropy,
        greedy_match_mask,
        diagnostics,
    )


def select_candidate_actions_with_actor_eligibility(
    logits,
    cand_mask,
    *,
    actor_eligible_mask=None,
    fallback_action_idx=None,
    mode: str,
    temperature: float = 1.0,
    epsilon: float = 0.0,
    generator: Optional[torch.Generator] = None,
):
    if actor_eligible_mask is None:
        action_idx, greedy_action_idx, action_log_prob, action_entropy, greedy_match_mask, diagnostics = (
            select_candidate_actions(
                logits,
                cand_mask,
                mode=mode,
                temperature=temperature,
                epsilon=epsilon,
                generator=generator,
            )
        )
        diagnostics.update(
            {
                "actor_eligible_tls_count": int(action_idx.numel()),
                "actor_sampled_tls_count": int(action_idx.numel()),
                "actor_blocked_tls_count": 0,
            }
        )
        return action_idx, greedy_action_idx, action_log_prob, action_entropy, greedy_match_mask, diagnostics

    logits_tensor = torch.as_tensor(logits)
    if logits_tensor.dim() != 2:
        raise ValueError(f"logits must have shape [N, K], got {tuple(logits_tensor.shape)}.")
    if logits_tensor.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
        logits_tensor = logits_tensor.float()
    mask_tensor = torch.as_tensor(cand_mask, device=logits_tensor.device, dtype=torch.bool)
    if mask_tensor.shape != logits_tensor.shape:
        raise ValueError(
            "cand_mask shape must match logits shape, "
            f"got cand_mask={tuple(mask_tensor.shape)}, logits={tuple(logits_tensor.shape)}."
        )
    eligible = torch.as_tensor(
        actor_eligible_mask,
        dtype=torch.bool,
        device=logits_tensor.device,
    ).reshape(-1)
    expected_shape = (int(logits_tensor.shape[0]),)
    if tuple(eligible.shape) != expected_shape:
        raise ValueError(
            f"actor_eligible_mask must have shape [N], got {tuple(eligible.shape)} for N={int(logits_tensor.shape[0])}."
        )
    if fallback_action_idx is None:
        fallback = _first_valid_action_indices(mask_tensor, device=logits_tensor.device)
    else:
        fallback = torch.as_tensor(
            fallback_action_idx,
            dtype=torch.long,
            device=logits_tensor.device,
        ).reshape(-1)
    if tuple(fallback.shape) != expected_shape:
        raise ValueError(
            f"fallback_action_idx must have shape [N], got {tuple(fallback.shape)} for N={int(logits_tensor.shape[0])}."
        )
    first_valid = _first_valid_action_indices(mask_tensor, device=logits_tensor.device)
    fallback_clamped = torch.clamp(fallback, min=0, max=max(0, int(mask_tensor.shape[1]) - 1))
    fallback_points_to_valid = mask_tensor.gather(1, fallback_clamped[:, None]).squeeze(1)
    fallback_invalid = (
        (fallback < 0)
        | (fallback >= int(mask_tensor.shape[1]))
        | (~fallback_points_to_valid)
    )
    fallback = torch.where(fallback_invalid, first_valid, fallback)
    final_action_idx = fallback.clone()
    final_greedy_idx = fallback.clone()
    final_log_prob = torch.zeros(expected_shape, dtype=logits_tensor.float().dtype, device=logits_tensor.device)
    final_entropy = torch.zeros(expected_shape, dtype=logits_tensor.float().dtype, device=logits_tensor.device)
    final_match = torch.ones(expected_shape, dtype=torch.bool, device=logits_tensor.device)
    diagnostics = {
        "train_action_mode": str(mode),
        "sampling_temperature": float(temperature),
        "epsilon_value": float(epsilon),
        "greedy_sample_match_rate": 1.0,
        "sampled_action_entropy": 0.0,
        "greedy_action_entropy": 0.0,
        "top1_action_share": 0.0,
        "top2_logit_margin_mean": 0.0,
        "top2_logit_margin_std": 0.0,
        "invalid_candidate_sampled_count": 0,
        "valid_candidate_count_mean": 0.0,
        "no_valid_candidate_fallback_count": 0,
        "logits_nan_count": int(torch.isnan(logits_tensor).sum().detach().cpu().item()),
        "logits_inf_count": int(torch.isinf(logits_tensor).sum().detach().cpu().item()),
    }
    if bool(eligible.any().item()):
        (
            eligible_action_idx,
            eligible_greedy_idx,
            eligible_log_prob,
            eligible_entropy,
            eligible_match,
            diagnostics,
        ) = select_candidate_actions(
            logits_tensor[eligible],
            mask_tensor[eligible],
            mode=mode,
            temperature=temperature,
            epsilon=epsilon,
            generator=generator,
        )
        final_action_idx[eligible] = eligible_action_idx
        final_greedy_idx[eligible] = eligible_greedy_idx
        final_log_prob[eligible] = eligible_log_prob
        final_entropy[eligible] = eligible_entropy
        final_match[eligible] = eligible_match
    diagnostics.update(
        {
            "actor_eligible_tls_count": int(eligible.sum().detach().cpu().item()),
            "actor_sampled_tls_count": int(eligible.sum().detach().cpu().item()),
            "actor_blocked_tls_count": int((~eligible).sum().detach().cpu().item()),
        }
    )
    return (
        final_action_idx.to(dtype=torch.long),
        final_greedy_idx.to(dtype=torch.long),
        final_log_prob,
        final_entropy,
        final_match,
        diagnostics,
    )


def validate_action_modes(train_action_mode: str, eval_action_mode: str) -> tuple[str, str]:
    normalized_train = str(train_action_mode).strip().lower()
    normalized_eval = str(eval_action_mode).strip().lower()
    if normalized_train not in TRAIN_ACTION_MODES:
        raise ValueError(f"Unsupported train_action_mode: {train_action_mode!r}")
    if normalized_eval not in EVAL_ACTION_MODES:
        raise ValueError(f"Unsupported eval_action_mode: {eval_action_mode!r}")
    return normalized_train, normalized_eval


def epsilon_for_episode(
    episode: int,
    *,
    epsilon_start: float,
    epsilon_end: float,
    epsilon_decay_episodes: int,
) -> float:
    decay = max(1, int(epsilon_decay_episodes))
    progress = min(1.0, max(0.0, float(episode) / float(decay)))
    return float(epsilon_start) + (float(epsilon_end) - float(epsilon_start)) * progress


def _renormalize_probabilities(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_probs = probs * mask.to(dtype=probs.dtype)
    denom = masked_probs.sum(dim=1, keepdim=True)
    fallback = _uniform_valid_probabilities(mask).to(device=probs.device, dtype=probs.dtype)
    return torch.where(denom > 0.0, masked_probs / torch.clamp(denom, min=1.0e-12), fallback)


def _uniform_valid_probabilities(mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=torch.float32)
    denom = torch.clamp(weights.sum(dim=1, keepdim=True), min=1.0)
    return weights / denom


def _first_valid_action_indices(cand_mask, *, device: torch.device) -> torch.Tensor:
    mask = torch.as_tensor(cand_mask, dtype=torch.bool, device=device)
    if mask.dim() != 2:
        raise ValueError(f"cand_mask must have shape [N, K], got {tuple(mask.shape)}.")
    result = torch.zeros(int(mask.shape[0]), dtype=torch.long, device=device)
    for row_index in range(int(mask.shape[0])):
        indices = torch.nonzero(mask[row_index], as_tuple=False).reshape(-1)
        if indices.numel() > 0:
            result[row_index] = int(indices[0].item())
    return result


def _rand_like(values: torch.Tensor, *, generator: Optional[torch.Generator]) -> torch.Tensor:
    return torch.rand(
        values.shape,
        generator=generator,
        device=values.device,
        dtype=values.dtype,
    )


def _top2_logit_margins(masked_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    K = int(masked_logits.shape[1])
    if K <= 1:
        return torch.zeros(masked_logits.shape[0], device=masked_logits.device)
    top2 = torch.topk(masked_logits, k=2, dim=1).values
    valid_count = mask.sum(dim=1)
    margins = top2[:, 0] - top2[:, 1]
    return torch.where(valid_count >= 2, margins, torch.zeros_like(margins))


def _top1_share(action_idx: torch.Tensor) -> float:
    if action_idx.numel() == 0:
        return 0.0
    _, counts = torch.unique(action_idx.detach().cpu(), return_counts=True)
    return float(counts.max().item() / max(1, int(action_idx.numel())))


def _mean_float(values: torch.Tensor) -> float:
    finite = values.detach().float().reshape(-1)
    finite = finite[torch.isfinite(finite)]
    return 0.0 if finite.numel() == 0 else float(finite.mean().item())


def _std_float(values: torch.Tensor) -> float:
    finite = values.detach().float().reshape(-1)
    finite = finite[torch.isfinite(finite)]
    return 0.0 if finite.numel() <= 1 else float(finite.std(unbiased=False).item())


# ===== original module: actor_decision_event_returns.py =====
from dataclasses import dataclass
RETURN_TARGET_SEMANTICS_V93 = "per_tls_actor_decision_event_smdp_gae"


@dataclass
class _ActorEvent:
    time_index: int
    tls_index: int
    flat_index: int
    closed: bool
    terminal_closed: bool
    duration: int
    delta: torch.Tensor | None
    target: torch.Tensor | None = None
    advantage: torch.Tensor | None = None


def _validate_inputs(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    event_mask: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> None:
    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [T,N].")
    if values.shape != rewards.shape:
        raise ValueError("values shape must match rewards [T,N] shape.")
    if dones.shape != rewards.shape:
        raise ValueError("dones shape must match rewards [T,N] shape.")
    if event_mask.shape != rewards.shape:
        raise ValueError("event_mask shape must match rewards [T,N] shape.")
    if not (
        rewards.device == values.device == dones.device == event_mask.device
    ):
        raise ValueError("rewards, values, dones, and event_mask must share a device.")
    if not torch.is_floating_point(rewards) or not torch.is_floating_point(values):
        raise ValueError("rewards and values must be floating-point tensors.")
    if not bool(torch.isfinite(rewards).all().item()):
        raise ValueError("rewards must contain only finite values.")
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("values must contain only finite values.")
    if not 0.0 <= float(gamma) <= 1.0:
        raise ValueError("gamma must be within [0,1].")
    if not 0.0 <= float(gae_lambda) <= 1.0:
        raise ValueError("gae_lambda must be within [0,1].")


def _discounted_reward(
    rewards: torch.Tensor,
    *,
    start: int,
    duration: int,
    tls_index: int,
    gamma: float,
) -> torch.Tensor:
    offsets = torch.arange(duration, device=rewards.device, dtype=rewards.dtype)
    discounts = torch.pow(
        torch.as_tensor(gamma, device=rewards.device, dtype=rewards.dtype), offsets
    )
    return torch.sum(rewards[start : start + duration, tls_index] * discounts)


def _empty_vector(reference: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty((0,), device=reference.device, dtype=dtype)


def compute_actor_decision_event_returns_v93(
    rewards: torch.Tensor,
    values: torch.Tensor,
    *,
    dones: torch.Tensor,
    event_mask: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> dict[str, Any]:
    """Build per-TLS asynchronous Actor-event SMDP GAE targets.

    Values are detached at the boundary. Events are started only by ``event_mask``.
    A final non-terminal event is diagnosed as incomplete and excluded from loss.
    """

    _validate_inputs(
        rewards,
        values,
        dones,
        event_mask,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    rewards_detached = rewards.detach()
    values_detached = values.detach()
    dones_bool = dones.detach().bool()
    event_mask_bool = event_mask.detach().bool()
    time_steps, num_agents = rewards_detached.shape

    all_events: list[_ActorEvent] = []
    terminal_closed_count = 0
    incomplete_count = 0

    for tls_index in range(num_agents):
        event_times = torch.nonzero(
            event_mask_bool[:, tls_index], as_tuple=False
        ).flatten().tolist()
        terminal_times = torch.nonzero(
            dones_bool[:, tls_index], as_tuple=False
        ).flatten().tolist()
        terminal_time = int(terminal_times[0]) if terminal_times else None
        if terminal_time is not None and any(
            int(event_time) > terminal_time for event_time in event_times
        ):
            raise ValueError(
                f"TLS {tls_index} has an Actor event after terminal time {terminal_time}."
            )

        tls_events: list[_ActorEvent] = []
        for event_index, raw_start in enumerate(event_times):
            start = int(raw_start)
            next_start = (
                int(event_times[event_index + 1])
                if event_index + 1 < len(event_times)
                else None
            )
            terminal_closes_event = terminal_time is not None and (
                next_start is None or terminal_time < next_start
            )

            if terminal_closes_event:
                duration = int(terminal_time - start + 1)
                event_reward = _discounted_reward(
                    rewards_detached,
                    start=start,
                    duration=duration,
                    tls_index=tls_index,
                    gamma=float(gamma),
                )
                delta = event_reward - values_detached[start, tls_index]
                event = _ActorEvent(
                    time_index=start,
                    tls_index=tls_index,
                    flat_index=start * num_agents + tls_index,
                    closed=True,
                    terminal_closed=True,
                    duration=duration,
                    delta=delta,
                )
                terminal_closed_count += 1
            elif next_start is not None:
                duration = int(next_start - start)
                event_reward = _discounted_reward(
                    rewards_detached,
                    start=start,
                    duration=duration,
                    tls_index=tls_index,
                    gamma=float(gamma),
                )
                bootstrap_discount = float(gamma) ** duration
                delta = (
                    event_reward
                    + bootstrap_discount * values_detached[next_start, tls_index]
                    - values_detached[start, tls_index]
                )
                event = _ActorEvent(
                    time_index=start,
                    tls_index=tls_index,
                    flat_index=start * num_agents + tls_index,
                    closed=True,
                    terminal_closed=False,
                    duration=duration,
                    delta=delta,
                )
            else:
                event = _ActorEvent(
                    time_index=start,
                    tls_index=tls_index,
                    flat_index=start * num_agents + tls_index,
                    closed=False,
                    terminal_closed=False,
                    duration=0,
                    delta=None,
                )
                incomplete_count += 1
            tls_events.append(event)

        running_advantage: torch.Tensor | None = None
        next_event_closed = False
        for event in reversed(tls_events):
            if not event.closed:
                running_advantage = None
                next_event_closed = False
                continue
            if event.delta is None:
                raise RuntimeError("Closed V93 event is missing its TD residual.")
            if event.terminal_closed or not next_event_closed or running_advantage is None:
                advantage = event.delta
            else:
                trace_discount = (float(gamma) * float(gae_lambda)) ** event.duration
                advantage = event.delta + trace_discount * running_advantage
            event.advantage = advantage
            event.target = values_detached[event.time_index, tls_index] + advantage
            running_advantage = advantage
            next_event_closed = True
        all_events.extend(tls_events)

    closed_events = sorted(
        (event for event in all_events if event.closed), key=lambda event: event.flat_index
    )
    if closed_events:
        event_flat_indices = torch.tensor(
            [event.flat_index for event in closed_events],
            device=rewards.device,
            dtype=torch.long,
        )
        event_tls_indices = torch.tensor(
            [event.tls_index for event in closed_events],
            device=rewards.device,
            dtype=torch.long,
        )
        event_durations = torch.tensor(
            [event.duration for event in closed_events],
            device=rewards.device,
            dtype=torch.long,
        )
        event_td_residuals = torch.stack(
            [event.delta for event in closed_events if event.delta is not None]
        )
        event_advantages = torch.stack(
            [event.advantage for event in closed_events if event.advantage is not None]
        )
        event_targets = torch.stack(
            [event.target for event in closed_events if event.target is not None]
        )
    else:
        event_flat_indices = _empty_vector(rewards, dtype=torch.long)
        event_tls_indices = _empty_vector(rewards, dtype=torch.long)
        event_durations = _empty_vector(rewards, dtype=torch.long)
        event_td_residuals = _empty_vector(rewards, dtype=rewards.dtype)
        event_advantages = _empty_vector(rewards, dtype=rewards.dtype)
        event_targets = _empty_vector(rewards, dtype=rewards.dtype)

    closed_event_mask = torch.zeros_like(event_mask_bool)
    for event in closed_events:
        closed_event_mask[event.time_index, event.tls_index] = True
    dense_targets = values_detached.clone()
    dense_td_residuals = torch.zeros_like(values_detached)
    dense_advantages = torch.zeros_like(values_detached)
    if event_flat_indices.numel() > 0:
        dense_targets.reshape(-1)[event_flat_indices] = event_targets
        dense_td_residuals.reshape(-1)[event_flat_indices] = event_td_residuals
        dense_advantages.reshape(-1)[event_flat_indices] = event_advantages

    nonfinite_count = int(
        (~torch.isfinite(event_targets)).sum().item()
        + (~torch.isfinite(event_advantages)).sum().item()
    )
    started_count = int(event_mask_bool.sum().item())
    closed_count = len(closed_events)
    duration_float = event_durations.to(dtype=rewards.dtype)
    local_vs_gae_corr = 0.0
    local_td_std = 0.0
    gae_adv_std = 0.0
    future_trace_abs_mean = 0.0
    future_trace_fraction_mean = 0.0
    if closed_count:
        local_td_std = float(event_td_residuals.float().std(unbiased=False).item())
        gae_adv_std = float(event_advantages.float().std(unbiased=False).item())
        future_component = event_advantages - event_td_residuals
        future_trace_abs_mean = float(future_component.abs().mean().item())
        future_trace_fraction_mean = float(
            (future_component.abs() / event_advantages.abs().clamp_min(1.0e-6)).mean().item()
        )
        if closed_count >= 2 and local_td_std > 1.0e-8 and gae_adv_std > 1.0e-8:
            local_vs_gae_corr = float(
                torch.corrcoef(torch.stack([event_td_residuals.float(), event_advantages.float()]))[0, 1].item()
            )
    diagnostics: dict[str, int | float | str] = {
        "return_target_semantics": RETURN_TARGET_SEMANTICS_V93,
        "actor_event_started_count": started_count,
        "actor_event_closed_count": closed_count,
        "actor_event_terminal_closed_count": int(terminal_closed_count),
        "actor_event_incomplete_boundary_count": int(incomplete_count),
        "actor_event_incomplete_boundary_rate": (
            float(incomplete_count) / float(started_count) if started_count else 0.0
        ),
        "actor_event_duration_mean": (
            float(duration_float.mean().item()) if closed_count else 0.0
        ),
        "actor_event_duration_min": (
            int(event_durations.min().item()) if closed_count else 0
        ),
        "actor_event_duration_max": (
            int(event_durations.max().item()) if closed_count else 0
        ),
        "actor_event_target_mean": (
            float(event_targets.mean().item()) if closed_count else 0.0
        ),
        "actor_event_target_std": (
            float(event_targets.float().std(unbiased=False).item())
            if closed_count
            else 0.0
        ),
        "actor_event_nonfinite_count": nonfinite_count,
        "continuation_value_bootstrap_count": 0,
        "event_local_td_residual_std": local_td_std,
        "event_gae_advantage_std": gae_adv_std,
        "event_local_td_vs_gae_correlation": local_vs_gae_corr,
        "event_future_trace_abs_mean": future_trace_abs_mean,
        "event_future_trace_fraction_mean": future_trace_fraction_mean,
    }
    return {
        "event_flat_indices": event_flat_indices,
        "event_targets": event_targets,
        "event_td_residuals": event_td_residuals,
        "event_advantages": event_advantages,
        "event_durations": event_durations,
        "event_tls_indices": event_tls_indices,
        "closed_event_mask": closed_event_mask,
        "dense_targets": dense_targets,
        "dense_td_residuals": dense_td_residuals,
        "dense_advantages": dense_advantages,
        "diagnostics": diagnostics,
    }


__all__ = [
    "RETURN_TARGET_SEMANTICS_V93",
    "compute_actor_decision_event_returns_v93",
]


# ===== original module: actor_update_accumulator.py =====
_ACTOR_BATCH_KEYS = (
    "logits",
    "values_detached",
    "cand_mask",
    "learning_action_idx",
    "target_returns",
    "agent_mask",
    "actor_loss_mask",
)

_OPTIONAL_ACTOR_INPUT_KEYS = (
    "movement_tokens",
    "movement_token_mask",
    "cand_feat",
    "actor_cand_mask",
    "candidate_movement_mask",
    "candidate_movement_relation",
    "actor_context",
    "rollout_selected_logprob",
    "current_phase_ids",
    "selected_sumo_phase_ids",
    "candidate_action_values",
    "executed_action_advantages",
    "executed_action_valid_mask",
    "counterfactual_candidate_advantages",
    "policy_advantage_target_override",
    "execution_match_weight",
    "candidate_quality_rank_targets",
    "candidate_quality_rank_mask",
)

_OPTIONAL_ACTOR_METADATA_KEYS = (
    "tls_ids",
)

_NEIGHBOR_TOPOLOGY_KEY = "candidate_downstream_movement_mask"


class ActorUpdateAccumulator:
    """Accumulates valid actor-learning samples across rollout chunks."""

    def __init__(self) -> None:
        self._items: list[dict[str, torch.Tensor]] = []
        self._valid_samples = 0

    @property
    def rollout_count(self) -> int:
        return len(self._items)

    @property
    def valid_sample_count(self) -> int:
        return int(self._valid_samples)

    def clear(self) -> None:
        self._items.clear()
        self._valid_samples = 0

    def add_rollout(
        self,
        sample: dict[str, Any],
        *,
        min_valid_samples: int,
        max_rollouts: int,
    ) -> dict[str, Any]:
        item = self._normalize_sample(sample)
        valid_count = int(item["actor_loss_mask"].detach().bool().sum().cpu().item())
        self._items.append(item)
        self._valid_samples += valid_count
        return self.decision(
            min_valid_samples=min_valid_samples,
            max_rollouts=max_rollouts,
        )

    def decision(self, *, min_valid_samples: int, max_rollouts: int) -> dict[str, Any]:
        min_samples = max(1, int(min_valid_samples))
        max_chunks = max(1, int(max_rollouts))
        enough_samples = int(self._valid_samples) >= min_samples
        hit_rollout_cap = len(self._items) >= max_chunks
        zero_valid = int(self._valid_samples) <= 0
        should_update = bool(enough_samples or (hit_rollout_cap and not zero_valid))
        low_sample = bool(should_update and not enough_samples)
        return {
            "actor_accumulated_rollouts": int(len(self._items)),
            "actor_accumulated_valid_samples": int(self._valid_samples),
            "should_update": bool(should_update),
            "actor_update_low_sample": bool(low_sample),
            "actor_update_skipped_due_to_zero_valid_samples": int(
                1 if hit_rollout_cap and zero_valid else 0
            ),
        }

    def build_batch(self) -> dict[str, Any]:
        if not self._items:
            raise ValueError("ActorUpdateAccumulator is empty.")
        batch = {
            key: torch.cat([item[key] for item in self._items], dim=0)
            for key in _ACTOR_BATCH_KEYS
        }
        for key in _OPTIONAL_ACTOR_INPUT_KEYS:
            if all(key in item for item in self._items):
                batch[key] = torch.cat([item[key] for item in self._items], dim=0)
        if all(_NEIGHBOR_TOPOLOGY_KEY in item for item in self._items):
            blocks = [item[_NEIGHBOR_TOPOLOGY_KEY] for item in self._items]
            candidate_count = int(blocks[0].shape[1])
            token_count = int(blocks[0].shape[3])
            if any(
                int(block.shape[1]) != candidate_count
                or int(block.shape[3]) != token_count
                for block in blocks
            ):
                raise ValueError(
                    "ActorUpdateAccumulator neighbor topology requires fixed candidate and token padding."
                )
            total = sum(int(block.shape[0]) for block in blocks)
            topology = torch.zeros(
                (total, candidate_count, total, token_count),
                dtype=torch.bool,
                device=blocks[0].device,
            )
            offset = 0
            for block in blocks:
                count = int(block.shape[0])
                topology[offset : offset + count, :, offset : offset + count, :] = block
                offset += count
            batch[_NEIGHBOR_TOPOLOGY_KEY] = topology
        for key in _OPTIONAL_ACTOR_METADATA_KEYS:
            if all(key in item for item in self._items):
                values: list[Any] = []
                for item in self._items:
                    values.extend(list(item[key]))
                batch[key] = values
        return batch

    @staticmethod
    def _normalize_sample(sample: dict[str, Any]) -> dict[str, Any]:
        missing = [key for key in _ACTOR_BATCH_KEYS if key not in sample]
        if missing:
            raise ValueError("Missing actor accumulator sample keys: " + ",".join(missing))
        item = {
            "logits": sample["logits"],
            "values_detached": sample["values_detached"].detach(),
            "cand_mask": sample["cand_mask"].detach().bool(),
            "learning_action_idx": sample["learning_action_idx"].detach().long(),
            "target_returns": sample["target_returns"].detach().float(),
            "agent_mask": sample["agent_mask"].detach().bool(),
            "actor_loss_mask": sample["actor_loss_mask"].detach().bool(),
        }
        for key in _OPTIONAL_ACTOR_INPUT_KEYS:
            if key in sample:
                item[key] = sample[key].detach()
        if _NEIGHBOR_TOPOLOGY_KEY in sample:
            item[_NEIGHBOR_TOPOLOGY_KEY] = sample[_NEIGHBOR_TOPOLOGY_KEY].detach().bool()
        for key in _OPTIONAL_ACTOR_METADATA_KEYS:
            if key in sample:
                item[key] = list(sample[key])
        return item


__all__ = ["ActorUpdateAccumulator"]


# ===== original module: atomic_io.py =====

import csv
import io
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

def _replace_with_retry(source: str | Path, target: str | Path, *, attempts: int = 8) -> None:
    """Replace a file atomically with bounded Windows lock retries.

    Windows Defender, file indexers and editors can transiently open a newly
    written checkpoint/CSV and make ``os.replace`` raise PermissionError.  The
    previous V120 run stopped for this non-model reason.  Retrying the identical
    atomic operation does not weaken fresh-run or immutability semantics.
    """
    source_path = str(source)
    target_path = str(target)
    delay = 0.05
    last_error: BaseException | None = None
    for attempt in range(max(1, int(attempts))):
        try:
            os.replace(source_path, target_path)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt + 1 >= int(attempts):
                break
            time.sleep(delay)
            delay = min(1.0, delay * 2.0)
    assert last_error is not None
    raise last_error

def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    _ensure_parent(path)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f'.{path.name}.', suffix='.tmp')
    try:
        with os.fdopen(tmp_fd, 'w', encoding='utf-8', newline='') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp_name, path)
        _fsync_directory(path.parent)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _csv_text(fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=[str(field) for field in fieldnames])
    writer.writeheader()
    for row in rows:
        writer.writerow({str(field): row.get(field, '') for field in fieldnames})
    return output.getvalue()


def _load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file() or path.stat().st_size == 0:
        return [], []
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    text = json.dumps(dict(payload), ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(target, text)


def atomic_write_csv(path: str | Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    target = Path(path)
    _atomic_write_text(target, _csv_text(fieldnames, rows))


def append_csv_rows_durable(path: str | Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    target = Path(path)
    existing_fields, existing_rows = _load_csv(target)
    normalized_fields = [str(field) for field in fieldnames]
    if existing_fields and existing_fields != normalized_fields:
        raise ValueError(
            f'Existing CSV header for {target} does not match requested schema. '
            f'existing={existing_fields!r} requested={normalized_fields!r}'
        )
    merged_rows = list(existing_rows)
    merged_rows.extend(dict(row) for row in rows)
    atomic_write_csv(target, normalized_fields, merged_rows)


def upsert_csv_row_atomic(
    path: str | Path,
    fieldnames: Sequence[str],
    row: Mapping[str, Any],
    *,
    key_fields: Sequence[str],
) -> None:
    target = Path(path)
    normalized_fields = [str(field) for field in fieldnames]
    existing_fields, existing_rows = _load_csv(target)
    if existing_fields and existing_fields != normalized_fields:
        raise ValueError(
            f'Existing CSV header for {target} does not match requested schema. '
            f'existing={existing_fields!r} requested={normalized_fields!r}'
        )
    key_names = [str(field) for field in key_fields]
    normalized_row = {str(field): row.get(field, '') for field in normalized_fields}

    def build_key(item: Mapping[str, Any]) -> tuple[str, ...]:
        return tuple(str(item.get(field, '')) for field in key_names)

    target_key = build_key(normalized_row)
    merged_rows: list[dict[str, Any]] = []
    replaced = False
    for existing in existing_rows:
        if build_key(existing) == target_key:
            if not replaced:
                merged_rows.append(dict(normalized_row))
                replaced = True
            continue
        merged_rows.append(existing)
    if not replaced:
        merged_rows.append(dict(normalized_row))
    atomic_write_csv(target, normalized_fields, merged_rows)


def atomic_torch_save(path: str | Path, payload: Mapping[str, Any] | Any) -> None:
    target = Path(path)
    _ensure_parent(target)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f'.{target.name}.', suffix='.tmp')
    os.close(tmp_fd)
    try:
        with open(tmp_name, 'wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp_name, target)
        _fsync_directory(target.parent)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


# ===== original module: clean_output_contract.py =====
V83_CLEAN_TRAIN_IDENTITY_FIELDS = (
    "train_episode",
    "episode_cycle",
    "scenario",
    "experiment_label",
    "base_seed",
    "seed",
    "episode_seed",
    "episode_seed_mode",
    "sumo_seed",
    "sumo_steps_per_decision",
    "status",
    "execution_status",
    "training_update_status",
    "training_quality_status",
)
V83_CLEAN_SHAPE_FIELDS = ("N", "Fs", "Fm", "Fp", "Fc", "max_K", "max_T")
V83_CLEAN_POLICY_FIELDS = (
    "episode_decision_count",
    "transition_count",
    "dispatch_success_count",
    "logits_nan_count",
    "logits_inf_count",
    "train_action_mode",
    "eval_action_mode",
    "sampling_temperature",
    "sampled_action_entropy",
    "invalid_candidate_sampled_count",
    "valid_candidate_count_mean",
    "no_valid_candidate_fallback_count",
    "candidate_logits_mean",
    "candidate_logits_std",
    "candidate_logits_top2_margin_mean",
    "mean_actor_loss",
    "mean_critic_loss",
    "mean_total_loss",
    "executed_action_advantage_loss",
    "executed_action_advantage_loss_valid_count",
    "executed_action_advantage_pred_mean",
    "executed_action_advantage_pred_std",
    "executed_action_advantage_target_mean",
    "executed_action_advantage_target_std",
    "executed_action_advantage_target_correlation",
    "executed_action_advantage_mae",
    "actor_advantage_source",
    "rollout_update_count",
    "optimizer_update_count",
    "actor_updates_per_episode",
    "critic_updates_per_episode",
    "learning_action_source",
    "actor_executed_action_match_rate",
    "executed_action_mappable_rate",
    "actor_loss_valid_count",
    "actor_loss_valid_rate",
    "critic_loss_valid_count",
    "critic_only_transition_count",
    "actor_decision_event_accepted_count",
    "actor_decision_route_accepted_count",
    "actor_decision_continuation_excluded_count",
    "actor_decision_min_hold_excluded_count",
    "actor_decision_illegal_excluded_count",
    "actor_decision_dispatch_failure_excluded_count",
    "actor_decision_override_excluded_count",
    "mean_actor_grad_norm",
    "mean_critic_grad_norm",
    "actor_parameter_delta_abs_sum",
    "critic_parameter_delta_abs_sum",
)
V83_CLEAN_RETURN_REWARD_FIELDS = (
    "mean_reward",
    "total_reward",
    "reward_mean",
    "reward_std",
    "reward_min",
    "reward_max",
    "reward_profile",
    "reward_mode",
    "return_mode",
    "policy_update_mode",
    "gamma",
    "gae_lambda",
    "rollout_update_steps",
    "return_mean",
    "return_std",
    "return_min",
    "return_max",
    "advantage_mean",
    "advantage_std",
    "value_mean",
    "value_std",
    "mean_entropy",
    "reward_nan_count",
    "reward_inf_count",
)
V83_CLEAN_TRAFFIC_FIELDS = (
    "phase_switch_count",
    "mean_queue_vehicle_count",
    "mean_total_waiting_time_sec",
    "mean_vehicle_time_loss_sec",
    "throughput_vehicle_count",
    "average_travel_time",
    "average_waiting_time",
    "average_queue_length",
    "throughput",
    "total_waiting_time",
    "halting_vehicles",
    "average_speed",
    "delay",
    "phase_switch_frequency",
    "all_tripinfo_count",
    "completed_tripinfo_count",
    "unfinished_tripinfo_count",
    "observed_vehicle_count",
    "completion_rate",
    "completion_rate_valid",
    "completion_rate_denominator",
    "completion_rate_status",
    "metric_consistency_warning",
    "completed_average_waiting_time",
    "arrived_vehicle_count",
    "departed_vehicle_count",
    "starting_teleport_count",
    "ending_teleport_count",
    "collision_vehicle_count",
    "emergency_brake_vehicle_count",
)
V83_CLEAN_TIMING_FIELDS = (
    "episode_setup_seconds",
    "rollout_loop_seconds",
    "observation_seconds",
    "model_forward_seconds",
    "action_selection_seconds",
    "action_legality_seconds",
    "dispatch_seconds",
    "reward_return_seconds",
    "env_close_seconds",
    "metric_parse_seconds",
    "env_seconds",
    "training_update_seconds",
    "episode_wall_time_sec",
    "total_wall_time_sec",
)
V83_CLEAN_TRAIN_METRIC_FIELDS = (
    *V83_CLEAN_TRAIN_IDENTITY_FIELDS,
    *V83_CLEAN_SHAPE_FIELDS,
    *V83_CLEAN_POLICY_FIELDS,
    *V83_CLEAN_RETURN_REWARD_FIELDS,
    *V83_CLEAN_TRAFFIC_FIELDS,
    *V83_CLEAN_TIMING_FIELDS,
)

V83_CLEAN_SUMMARY_FIELDS = (
    "train_scenarios",
    "eval_scenarios",
    "requested_train_episodes",
    "resume",
    "start_episode",
    "end_episode",
    "next_train_episode",
    "next_eval_round",
    "eval_interval_episodes",
    "completed_train_episodes",
    "passed_train_episode_count",
    "failed_train_episode_count",
    "train_scenario_count",
    "eval_scenario_count",
    "eval_round_count",
    "scenario_trend_count",
    "improved_scenario_count",
    "stable_or_improved_scenario_count",
    "best_eval_round",
    "best_eval_mean_reward",
    "latest_eval_round",
    "latest_eval_mean_reward",
    "mean_train_reward",
    "mean_actor_loss",
    "mean_critic_loss",
    "mean_total_loss",
    "executed_action_advantage_loss",
    "executed_action_advantage_loss_valid_count",
    "executed_action_advantage_pred_mean",
    "executed_action_advantage_pred_std",
    "executed_action_advantage_target_mean",
    "executed_action_advantage_target_std",
    "executed_action_advantage_target_correlation",
    "executed_action_advantage_mae",
    "actor_advantage_source",
    "mean_train_queue_vehicle_count",
    "mean_eval_queue_vehicle_count",
    "mean_train_total_waiting_time_sec",
    "mean_eval_total_waiting_time_sec",
    "mean_train_vehicle_time_loss_sec",
    "mean_eval_vehicle_time_loss_sec",
    "Fs_values",
    "Fm_values",
    "Fp_values",
    "Fc_values",
    "N_values",
    "max_K_values",
    "max_T_values",
    "Fs_consistent",
    "Fm_consistent",
    "Fp_consistent",
    "Fc_consistent",
    "train_total_decision_count",
    "eval_total_decision_count",
    "train_total_actor_decision_event_accepted_count",
    "train_total_actor_decision_route_accepted_count",
    "train_total_actor_decision_continuation_excluded_count",
    "train_total_actor_decision_min_hold_excluded_count",
    "train_total_actor_decision_illegal_excluded_count",
    "train_total_actor_decision_dispatch_failure_excluded_count",
    "train_total_actor_decision_override_excluded_count",
    "train_total_throughput_vehicle_count",
    "eval_total_throughput_vehicle_count",
    "train_total_arrived_vehicle_count",
    "eval_total_arrived_vehicle_count",
    "train_total_departed_vehicle_count",
    "eval_total_departed_vehicle_count",
    "train_total_starting_teleport_count",
    "eval_total_starting_teleport_count",
    "train_total_ending_teleport_count",
    "eval_total_ending_teleport_count",
    "train_total_collision_vehicle_count",
    "eval_total_collision_vehicle_count",
    "train_total_emergency_brake_vehicle_count",
    "eval_total_emergency_brake_vehicle_count",
    "train_total_transition_count",
    "eval_total_transition_count",
    "train_total_wall_time_sec",
    "eval_total_wall_time_sec",
    "total_wall_time_sec",
    "shared_actor_training_success",
    "scenario_trend_success",
    "stage_m17_success",
    "failed_execution_episode_count",
    "execution_status",
    "training_quality_status",
    "last_committed_episode",
    "checkpoint_path",
    "best_checkpoint_path",
    "train_metrics_csv",
    "eval_csv",
    "eval_round_summary_csv",
    "scenario_trend_csv",
    "status",
)

V84_CLEAN_TRAIN_METRIC_FIELDS = tuple(
    field
    for field in V83_CLEAN_TRAIN_METRIC_FIELDS
    if not field.startswith("executed_action_advantage_")
)
V84_CLEAN_SUMMARY_FIELDS = tuple(
    field
    for field in V83_CLEAN_SUMMARY_FIELDS
    if not field.startswith("executed_action_advantage_")
)
V85_CLEAN_TRAIN_METRIC_FIELDS = V84_CLEAN_TRAIN_METRIC_FIELDS
V85_CLEAN_SUMMARY_FIELDS = V84_CLEAN_SUMMARY_FIELDS
V86_CLEAN_TRAIN_METRIC_FIELDS = V84_CLEAN_TRAIN_METRIC_FIELDS
V86_CLEAN_SUMMARY_FIELDS = V84_CLEAN_SUMMARY_FIELDS
V87_CANDIDATE_ADVANTAGE_FIELDS = (
    "selected_candidate_advantage_loss",
    "selected_candidate_advantage_loss_weight",
    "selected_candidate_advantage_loss_valid_count",
    "selected_candidate_advantage_pred_mean",
    "selected_candidate_advantage_pred_std",
    "selected_candidate_advantage_target_mean",
    "selected_candidate_advantage_target_std",
    "selected_candidate_advantage_target_correlation",
    "selected_candidate_advantage_mae",
    "candidate_advantage_spread_mean",
)
V87_CLEAN_TRAIN_METRIC_FIELDS = (
    *V84_CLEAN_TRAIN_METRIC_FIELDS,
    *V87_CANDIDATE_ADVANTAGE_FIELDS,
)
V87_CLEAN_SUMMARY_FIELDS = (
    *V84_CLEAN_SUMMARY_FIELDS,
    *V87_CANDIDATE_ADVANTAGE_FIELDS,
)
V89_CANDIDATE_Q_FIELDS = (
    "candidate_action_q_loss",
    "candidate_action_q_loss_weight",
    "candidate_action_q_loss_valid_count",
    "candidate_action_q_selected_mean",
    "candidate_action_q_target_mean",
    "candidate_action_q_target_std",
    "candidate_action_q_target_correlation",
    "candidate_action_q_td_abs_mean",
    "candidate_action_q_spread_mean",
    "candidate_action_q_invalid_finite_count",
)
V89_CLEAN_TRAIN_METRIC_FIELDS = (
    *V87_CLEAN_TRAIN_METRIC_FIELDS,
    *V89_CANDIDATE_Q_FIELDS,
)
V89_CLEAN_SUMMARY_FIELDS = (
    *V87_CLEAN_SUMMARY_FIELDS,
    *V89_CANDIDATE_Q_FIELDS,
)
V90_ADJACENT_BASELINE_FIELDS = (
    "selected_action_value_aux_loss",
    "selected_action_value_aux_loss_weight",
    "selected_action_value_aux_loss_valid_count",
)
V90_CLEAN_TRAIN_METRIC_FIELDS = (
    *V87_CLEAN_TRAIN_METRIC_FIELDS,
    *V90_ADJACENT_BASELINE_FIELDS,
)
V90_CLEAN_SUMMARY_FIELDS = (
    *V87_CLEAN_SUMMARY_FIELDS,
    *V90_ADJACENT_BASELINE_FIELDS,
)
V91_JOINT_DUELING_FIELDS = (
    "selected_joint_action_value_loss",
    "selected_joint_action_value_loss_weight",
    "selected_joint_action_value_loss_valid_count",
    "selected_joint_action_value_pred_mean",
    "selected_joint_action_value_pred_std",
    "selected_joint_action_value_target_mean",
    "selected_joint_action_value_target_std",
    "selected_joint_action_value_target_correlation",
    "selected_joint_action_value_mae",
    "effective_state_value_loss_weight",
)
V91_CLEAN_TRAIN_METRIC_FIELDS = (
    *V87_CLEAN_TRAIN_METRIC_FIELDS,
    *V91_JOINT_DUELING_FIELDS,
)
V91_CLEAN_SUMMARY_FIELDS = (
    *V87_CLEAN_SUMMARY_FIELDS,
    *V91_JOINT_DUELING_FIELDS,
)
V92_CLEAN_TRAIN_METRIC_FIELDS = V91_CLEAN_TRAIN_METRIC_FIELDS
V92_CLEAN_SUMMARY_FIELDS = V91_CLEAN_SUMMARY_FIELDS
V93_ACTOR_EVENT_FIELDS = (
    "actor_event_started_count",
    "actor_event_closed_count",
    "actor_event_terminal_closed_count",
    "actor_event_incomplete_boundary_count",
    "actor_event_incomplete_boundary_rate",
    "actor_event_duration_mean",
    "actor_event_duration_min",
    "actor_event_duration_max",
    "actor_event_target_mean",
    "actor_event_target_std",
    "actor_event_nonfinite_count",
    "continuation_value_bootstrap_count",
)
V93_CLEAN_TRAIN_METRIC_FIELDS = (
    *V92_CLEAN_TRAIN_METRIC_FIELDS,
    *V93_ACTOR_EVENT_FIELDS,
)
V93_CLEAN_SUMMARY_FIELDS = (
    *V92_CLEAN_SUMMARY_FIELDS,
    *V93_ACTOR_EVENT_FIELDS,
)
V97R_HOLD_INTERACTION_FIELDS = (
    "interaction_abs_mean",
    "base_vs_corrected_greedy_change_rate",
)
V97R_CLEAN_TRAIN_METRIC_FIELDS = (
    *V93_CLEAN_TRAIN_METRIC_FIELDS,
    *V97R_HOLD_INTERACTION_FIELDS,
)
V97R_CLEAN_SUMMARY_FIELDS = (
    *V93_CLEAN_SUMMARY_FIELDS,
    *V97R_HOLD_INTERACTION_FIELDS,
)
V98_CONDITIONAL_UTILITY_FIELDS = (
    "conditional_modulation_abs_mean",
    "conditional_modulation_max_abs",
    "base_vs_conditioned_greedy_change_rate",
    "current_candidate_utility_shift_mean",
    "condition_scale_abs_mean",
    "condition_scale_max_abs",
)
V98_CLEAN_TRAIN_METRIC_FIELDS = (
    *V93_CLEAN_TRAIN_METRIC_FIELDS,
    *V98_CONDITIONAL_UTILITY_FIELDS,
)
V98_CLEAN_SUMMARY_FIELDS = (
    *V93_CLEAN_SUMMARY_FIELDS,
    *V98_CONDITIONAL_UTILITY_FIELDS,
)
V99_RELATIVE_UTILITY_FIELDS = (
    "relative_utility_contribution_abs_mean",
    "relative_utility_contribution_abs_p95",
    "base_vs_relative_greedy_change_rate",
    "legal_top2_margin_p05",
)
V99_CLEAN_TRAIN_METRIC_FIELDS = (
    *V93_CLEAN_TRAIN_METRIC_FIELDS,
    *V99_RELATIVE_UTILITY_FIELDS,
)
V99_CLEAN_SUMMARY_FIELDS = (
    *V93_CLEAN_SUMMARY_FIELDS,
    *V99_RELATIVE_UTILITY_FIELDS,
)
V100_CANDIDATE_ATTENTION_FIELDS = (
    "candidate_attention_offdiag_mass_mean",
    "candidate_fusion_gate_abs_mean",
    "base_vs_attention_greedy_change_rate",
)
V100_CLEAN_TRAIN_METRIC_FIELDS = (
    *V93_CLEAN_TRAIN_METRIC_FIELDS,
    *V100_CANDIDATE_ATTENTION_FIELDS,
)
V100_CLEAN_SUMMARY_FIELDS = (
    *V93_CLEAN_SUMMARY_FIELDS,
    *V100_CANDIDATE_ATTENTION_FIELDS,
)
V102_RELATIVE_CREDIT_FIELDS = (
    "candidate_relative_credit_valid_count",
    "candidate_relative_credit_loss",
    "candidate_relative_contrast_mean",
    "candidate_relative_wrong_sign_rate",
    "candidate_relative_negative_high_confidence_rate",
)
V102_CLEAN_TRAIN_METRIC_FIELDS = (
    *V93_CLEAN_TRAIN_METRIC_FIELDS,
    *V102_RELATIVE_CREDIT_FIELDS,
)
V102_CLEAN_SUMMARY_FIELDS = (
    *V93_CLEAN_SUMMARY_FIELDS,
    *V102_RELATIVE_CREDIT_FIELDS,
)

__all__ = [
    "V83_CLEAN_TRAIN_METRIC_FIELDS",
    "V83_CLEAN_SUMMARY_FIELDS",
    "V84_CLEAN_TRAIN_METRIC_FIELDS",
    "V84_CLEAN_SUMMARY_FIELDS",
    "V85_CLEAN_TRAIN_METRIC_FIELDS",
    "V85_CLEAN_SUMMARY_FIELDS",
    "V86_CLEAN_TRAIN_METRIC_FIELDS",
    "V86_CLEAN_SUMMARY_FIELDS",
    "V87_CANDIDATE_ADVANTAGE_FIELDS",
    "V87_CLEAN_TRAIN_METRIC_FIELDS",
    "V87_CLEAN_SUMMARY_FIELDS",
    "V89_CANDIDATE_Q_FIELDS",
    "V89_CLEAN_TRAIN_METRIC_FIELDS",
    "V89_CLEAN_SUMMARY_FIELDS",
    "V90_ADJACENT_BASELINE_FIELDS",
    "V90_CLEAN_TRAIN_METRIC_FIELDS",
    "V90_CLEAN_SUMMARY_FIELDS",
    "V91_JOINT_DUELING_FIELDS",
    "V91_CLEAN_TRAIN_METRIC_FIELDS",
    "V91_CLEAN_SUMMARY_FIELDS",
    "V92_CLEAN_TRAIN_METRIC_FIELDS",
    "V92_CLEAN_SUMMARY_FIELDS",
    "V93_ACTOR_EVENT_FIELDS",
    "V93_CLEAN_TRAIN_METRIC_FIELDS",
    "V93_CLEAN_SUMMARY_FIELDS",
    "V97R_HOLD_INTERACTION_FIELDS",
    "V97R_CLEAN_TRAIN_METRIC_FIELDS",
    "V97R_CLEAN_SUMMARY_FIELDS",
    "V98_CONDITIONAL_UTILITY_FIELDS",
    "V98_CLEAN_TRAIN_METRIC_FIELDS",
    "V98_CLEAN_SUMMARY_FIELDS",
    "V99_RELATIVE_UTILITY_FIELDS",
    "V99_CLEAN_TRAIN_METRIC_FIELDS",
    "V99_CLEAN_SUMMARY_FIELDS",
    "V100_CANDIDATE_ATTENTION_FIELDS",
    "V100_CLEAN_TRAIN_METRIC_FIELDS",
    "V100_CLEAN_SUMMARY_FIELDS",
    "V102_RELATIVE_CREDIT_FIELDS",
    "V102_CLEAN_TRAIN_METRIC_FIELDS",
    "V102_CLEAN_SUMMARY_FIELDS",
]


# ===== original module: decoupled_actor_value_objective.py =====
import math
from typing import Mapping

V94_POLICY_ADVANTAGE_SOURCE = "state_value_residual_v94_decoupled_event"
V94_CRITIC_TARGET_PROFILE = "none"
V94_VALUE_COEF = 1.0


def _require_zero_weight(name: str, value: float) -> None:
    numeric = float(value)
    if not math.isfinite(numeric) or abs(numeric) > 1.0e-12:
        raise ValueError(f"V94 requires {name}=0, got {value!r}.")


def build_decoupled_actor_value_terms_v94(
    *,
    values: torch.Tensor,
    target_returns: torch.Tensor,
    agent_mask: torch.Tensor,
    critic_loss_mask: torch.Tensor,
    value_coef: float,
    critic_target_profile: str,
    selected_joint_action_value_loss_weight: float,
    auxiliary_loss_weights: Mapping[str, float],
) -> dict[str, object]:
    values_tensor = torch.as_tensor(values)
    if values_tensor.dim() != 1:
        raise ValueError("V94 values must have shape [N].")
    targets = torch.as_tensor(
        target_returns, device=values_tensor.device, dtype=values_tensor.dtype
    ).reshape(-1)
    agents = torch.as_tensor(
        agent_mask, device=values_tensor.device, dtype=torch.bool
    ).reshape(-1)
    requested_mask = torch.as_tensor(
        critic_loss_mask, device=values_tensor.device, dtype=torch.bool
    ).reshape(-1)
    if not (
        values_tensor.shape == targets.shape == agents.shape == requested_mask.shape
    ):
        raise ValueError("V94 value, target, agent, and critic masks must match.")
    if str(critic_target_profile).strip().lower() != V94_CRITIC_TARGET_PROFILE:
        raise ValueError("V94 fixes critic_target_profile='none'.")
    if not math.isfinite(float(value_coef)) or abs(float(value_coef) - 1.0) > 1.0e-12:
        raise ValueError("V94 fixes value_coef=1.0.")
    _require_zero_weight(
        "selected_joint_action_value_loss_weight",
        selected_joint_action_value_loss_weight,
    )
    for name, weight in auxiliary_loss_weights.items():
        _require_zero_weight(str(name), float(weight))

    valid_mask = agents & requested_mask
    if bool((~torch.isfinite(values_tensor[valid_mask])).any().detach().cpu().item()):
        raise ValueError("V94 values must be finite on closed Actor events.")
    detached_targets = targets.detach()
    if bool((~torch.isfinite(detached_targets[valid_mask])).any().detach().cpu().item()):
        raise ValueError("V94 targets must be finite on closed Actor events.")

    raw_policy_advantage = detached_targets - values_tensor.detach()
    valid_count = int(valid_mask.sum().detach().cpu().item())
    if valid_count == 0:
        value_loss = values_tensor.sum() * 0.0
    else:
        value_loss = (
            values_tensor[valid_mask] - detached_targets[valid_mask]
        ).pow(2).mean()
    return {
        "raw_policy_advantage": raw_policy_advantage,
        "value_loss": value_loss,
        "critic_loss_mask": valid_mask,
        "valid_count": valid_count,
        "skip_update": valid_count == 0,
        "effective_state_value_loss_weight": V94_VALUE_COEF,
    }


def compose_decoupled_actor_value_total_v94(
    *, policy_loss: torch.Tensor, value_loss: torch.Tensor, value_coef: float
) -> torch.Tensor:
    if not math.isfinite(float(value_coef)) or abs(float(value_coef) - 1.0) > 1.0e-12:
        raise ValueError("V94 fixes value_coef=1.0.")
    return policy_loss + float(value_coef) * value_loss


__all__ = [
    "V94_CRITIC_TARGET_PROFILE",
    "V94_POLICY_ADVANTAGE_SOURCE",
    "V94_VALUE_COEF",
    "build_decoupled_actor_value_terms_v94",
    "compose_decoupled_actor_value_total_v94",
]


# ===== original module: determinism.py =====
import hashlib
import random
from collections import OrderedDict
from typing import Any, Iterable

import numpy as np
SEED_TRACE_COMPACT_FIELDS = [
    "run_label",
    "experiment_group",
    "seed",
    "base_seed",
    "episode",
    "episode_seed",
    "sumo_seed",
    "episode_seed_mode",
    "torch_seed",
    "numpy_seed",
    "python_random_seed",
    "model_init_seed",
    "optimizer_init_seed",
    "exploration_seed",
    "PYTHONHASHSEED",
    "cuda_available",
    "torch_deterministic_algorithms_enabled",
    "cudnn_deterministic",
    "cudnn_benchmark",
]

MODEL_INIT_FINGERPRINT_FIELDS = [
    "run_label",
    "seed",
    "actor_init_fingerprint",
    "critic_init_fingerprint",
    "actor_param_count",
    "critic_param_count",
    "fingerprint_status",
]

OPTIMIZER_INIT_FINGERPRINT_FIELDS = [
    "run_label",
    "seed",
    "actor_optimizer_fingerprint",
    "critic_optimizer_fingerprint",
    "optimizer_type",
    "learning_rate",
    "fingerprint_status",
]

_LAST_GLOBAL_DETERMINISM_TRACE: dict[str, Any] = {}


def _normalize_seed(seed: Any) -> int:
    value = int(seed)
    if value < 0:
        raise ValueError(f"seed must be non-negative, got {seed!r}.")
    return value


def _numpy_seed(seed: int) -> int:
    return int(seed) % (2**32)


def _torch_deterministic_algorithms_enabled() -> bool:
    try:
        return bool(torch.are_deterministic_algorithms_enabled())
    except AttributeError:
        return False


def _cudnn_flag(name: str) -> Any:
    cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
    if cudnn is None:
        return "not_available"
    return bool(getattr(cudnn, name))


def set_global_determinism(
    seed: int,
    *,
    deterministic_algorithms: bool = False,
) -> dict[str, Any]:
    """Seed Python, NumPy, Torch, and CUDA RNGs without changing episode seed semantics."""

    normalized_seed = _normalize_seed(seed)
    normalized_numpy_seed = _numpy_seed(normalized_seed)
    random.seed(normalized_seed)
    np.random.seed(normalized_numpy_seed)
    torch.manual_seed(normalized_seed)
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        torch.cuda.manual_seed_all(normalized_seed)
    if bool(deterministic_algorithms):
        torch.use_deterministic_algorithms(True)
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn is not None:
            cudnn.deterministic = True
            cudnn.benchmark = False

    pythonhashseed = os.environ.get("PYTHONHASHSEED", "not_set")
    trace = {
        "seed": int(normalized_seed),
        "python_random_seed": int(normalized_seed),
        "numpy_seed": int(normalized_numpy_seed),
        "torch_seed": int(torch.initial_seed()),
        "PYTHONHASHSEED": pythonhashseed,
        "PYTHONHASHSEED_warning": "not_set_before_interpreter_start"
        if pythonhashseed in {"", "not_set"}
        else "",
        "cuda_available": bool(cuda_available),
        "torch_deterministic_algorithms_enabled": _torch_deterministic_algorithms_enabled(),
        "cudnn_deterministic": _cudnn_flag("deterministic"),
        "cudnn_benchmark": _cudnn_flag("benchmark"),
    }
    _LAST_GLOBAL_DETERMINISM_TRACE.clear()
    _LAST_GLOBAL_DETERMINISM_TRACE.update(trace)
    return dict(trace)


def build_seed_trace(
    *,
    run_label: str,
    experiment_group: str,
    seed: int,
    base_seed: int,
    episode: int | str,
    episode_seed: int | str,
    sumo_seed: int | str,
    episode_seed_mode: str,
    model_init_seed: int | str,
    optimizer_init_seed: int | str,
    exploration_seed: int | str | None,
    global_seed_trace: dict[str, Any] | None = None,
) -> OrderedDict[str, Any]:
    trace = dict(_LAST_GLOBAL_DETERMINISM_TRACE)
    if global_seed_trace is not None:
        trace.update(global_seed_trace)
    row = OrderedDict()
    row["run_label"] = str(run_label)
    row["experiment_group"] = str(experiment_group)
    row["seed"] = int(seed)
    row["base_seed"] = int(base_seed)
    row["episode"] = episode
    row["episode_seed"] = episode_seed
    row["sumo_seed"] = sumo_seed
    row["episode_seed_mode"] = str(episode_seed_mode)
    row["torch_seed"] = trace.get("torch_seed", "not_recorded")
    row["numpy_seed"] = trace.get("numpy_seed", "not_recorded")
    row["python_random_seed"] = trace.get("python_random_seed", "not_recorded")
    row["model_init_seed"] = model_init_seed
    row["optimizer_init_seed"] = optimizer_init_seed
    row["exploration_seed"] = "not_set" if exploration_seed is None else exploration_seed
    row["PYTHONHASHSEED"] = trace.get("PYTHONHASHSEED", "not_recorded")
    row["cuda_available"] = trace.get("cuda_available", "not_recorded")
    row["torch_deterministic_algorithms_enabled"] = trace.get(
        "torch_deterministic_algorithms_enabled",
        "not_recorded",
    )
    row["cudnn_deterministic"] = trace.get("cudnn_deterministic", "not_recorded")
    row["cudnn_benchmark"] = trace.get("cudnn_benchmark", "not_recorded")
    return row


def _ensure_parent(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _append_csv_row(path: str | Path, fields: list[str], row: dict[str, Any]) -> None:
    output_path = _ensure_parent(path)
    exists = output_path.exists() and output_path.stat().st_size > 0
    with output_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def write_seed_trace_row(path: str | Path, row: dict[str, Any]) -> None:
    _append_csv_row(path, SEED_TRACE_COMPACT_FIELDS, row)


def _update_hash_with_tensor(hasher: Any, name: str, tensor: torch.Tensor) -> None:
    detached = tensor.detach().cpu().contiguous()
    hasher.update(name.encode("utf-8"))
    hasher.update(str(tuple(detached.shape)).encode("utf-8"))
    hasher.update(str(detached.dtype).encode("utf-8"))
    hasher.update(detached.numpy().tobytes())


def fingerprint_torch_module(module: torch.nn.Module | None) -> dict[str, Any]:
    if module is None:
        return {
            "fingerprint": "not_available",
            "param_count": 0,
            "fingerprint_status": "missing_module",
        }
    try:
        hasher = hashlib.sha256()
        for name, tensor in module.state_dict().items():
            _update_hash_with_tensor(hasher, name, tensor)
        param_count = sum(int(param.numel()) for param in module.parameters())
        return {
            "fingerprint": hasher.hexdigest(),
            "param_count": int(param_count),
            "fingerprint_status": "ok",
        }
    except Exception as exc:  # pragma: no cover - defensive diagnostics
        return {
            "fingerprint": f"error:{type(exc).__name__}",
            "param_count": 0,
            "fingerprint_status": "error",
        }


def _stable_optimizer_payload(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        detached = value.detach().cpu().contiguous()
        return {
            "shape": list(detached.shape),
            "dtype": str(detached.dtype),
            "sha256": hashlib.sha256(detached.numpy().tobytes()).hexdigest(),
        }
    if isinstance(value, dict):
        return {str(key): _stable_optimizer_payload(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_stable_optimizer_payload(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def fingerprint_optimizer(optimizer: torch.optim.Optimizer | None) -> dict[str, Any]:
    if optimizer is None:
        return {
            "fingerprint": "not_available",
            "optimizer_type": "not_available",
            "learning_rate": "not_available",
            "fingerprint_status": "missing_optimizer",
        }
    try:
        payload = _stable_optimizer_payload(optimizer.state_dict())
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        param_groups = list(getattr(optimizer, "param_groups", []))
        learning_rate = param_groups[0].get("lr", "not_available") if param_groups else "not_available"
        return {
            "fingerprint": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
            "optimizer_type": type(optimizer).__name__,
            "learning_rate": learning_rate,
            "fingerprint_status": "ok",
        }
    except Exception as exc:  # pragma: no cover - defensive diagnostics
        return {
            "fingerprint": f"error:{type(exc).__name__}",
            "optimizer_type": type(optimizer).__name__,
            "learning_rate": "not_available",
            "fingerprint_status": "error",
        }


def build_model_init_fingerprint_row(
    *,
    run_label: str,
    seed: int,
    actor: torch.nn.Module | None,
    critic: torch.nn.Module | None,
) -> OrderedDict[str, Any]:
    actor_fp = fingerprint_torch_module(actor)
    critic_fp = fingerprint_torch_module(critic)
    status = "ok" if actor_fp["fingerprint_status"] == critic_fp["fingerprint_status"] == "ok" else "partial"
    row = OrderedDict()
    row["run_label"] = str(run_label)
    row["seed"] = int(seed)
    row["actor_init_fingerprint"] = actor_fp["fingerprint"]
    row["critic_init_fingerprint"] = critic_fp["fingerprint"]
    row["actor_param_count"] = actor_fp["param_count"]
    row["critic_param_count"] = critic_fp["param_count"]
    row["fingerprint_status"] = status
    return row


def write_model_init_fingerprint_row(path: str | Path, row: dict[str, Any]) -> None:
    _append_csv_row(path, MODEL_INIT_FINGERPRINT_FIELDS, row)


def build_optimizer_init_fingerprint_row(
    *,
    run_label: str,
    seed: int,
    actor_optimizer: torch.optim.Optimizer | None,
    critic_optimizer: torch.optim.Optimizer | None,
) -> OrderedDict[str, Any]:
    actor_fp = fingerprint_optimizer(actor_optimizer)
    critic_fp = fingerprint_optimizer(critic_optimizer)
    optimizer_types = sorted(
        {
            str(actor_fp.get("optimizer_type", "not_available")),
            str(critic_fp.get("optimizer_type", "not_available")),
        }
    )
    learning_rates = sorted(
        {
            str(actor_fp.get("learning_rate", "not_available")),
            str(critic_fp.get("learning_rate", "not_available")),
        }
    )
    status = "ok" if actor_fp["fingerprint_status"] == critic_fp["fingerprint_status"] == "ok" else "partial"
    row = OrderedDict()
    row["run_label"] = str(run_label)
    row["seed"] = int(seed)
    row["actor_optimizer_fingerprint"] = actor_fp["fingerprint"]
    row["critic_optimizer_fingerprint"] = critic_fp["fingerprint"]
    row["optimizer_type"] = ";".join(optimizer_types)
    row["learning_rate"] = ";".join(learning_rates)
    row["fingerprint_status"] = status
    return row


def write_optimizer_init_fingerprint_row(path: str | Path, row: dict[str, Any]) -> None:
    _append_csv_row(path, OPTIMIZER_INIT_FINGERPRINT_FIELDS, row)


def build_same_config_repeated_run_specs(
    *,
    seeds: Iterable[int],
    episodes: int = 5,
    profile: str = "strict_current",
    repeats: Iterable[str] = ("A", "B"),
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for seed in seeds:
        for repeat in repeats:
            specs.append(
                {
                    "run_label": f"{profile}_seed{int(seed)}_repeat{repeat}_ep{int(episodes)}",
                    "experiment_group": "same_config_repeated_run",
                    "seed": int(seed),
                    "train_episodes": int(episodes),
                    "actor_update_safety_profile": str(profile),
                    "late_margin_soft_start_episode": int(episodes),
                    "repeat": str(repeat),
                }
            )
    return specs


def build_inactive_profile_equivalence_specs(
    *,
    seeds: Iterable[int],
    episodes: int = 5,
    late_margin_soft_start_episode: int | None = None,
) -> list[dict[str, Any]]:
    start_episode = int(episodes if late_margin_soft_start_episode is None else late_margin_soft_start_episode)
    specs: list[dict[str, Any]] = []
    for seed in seeds:
        for profile in ("strict_current", "late_margin_soft"):
            label_profile = "inactive_late_margin_soft" if profile == "late_margin_soft" else "inactive_strict_current"
            specs.append(
                {
                    "run_label": f"{label_profile}_seed{int(seed)}_ep{int(episodes)}",
                    "experiment_group": "inactive_profile_equivalence",
                    "seed": int(seed),
                    "train_episodes": int(episodes),
                    "actor_update_safety_profile": profile,
                    "late_margin_soft_start_episode": int(start_episode),
                }
            )
    return specs


# ===== original module: execution_contract.py =====
import ast
from typing import Any, Iterable, Mapping

EXECUTION_STATUS_COMPLETED = "completed"
EXECUTION_STATUS_FAILED_EXECUTION = "failed_execution"

TRAINING_UPDATE_STATUS_APPLIED = "applied"
TRAINING_UPDATE_STATUS_PARTIALLY_APPLIED = "partially_applied"
TRAINING_UPDATE_STATUS_SAFELY_SKIPPED = "safely_skipped"
TRAINING_UPDATE_STATUS_NO_VALID_SAMPLES = "no_valid_samples"
TRAINING_UPDATE_STATUS_FROZEN = "frozen"
TRAINING_UPDATE_STATUS_FAILED_UPDATE = "failed_update"

TRAINING_QUALITY_STATUS_NOT_EVALUATED = "not_evaluated"
TRAINING_QUALITY_STATUS_HEALTHY = "healthy"
TRAINING_QUALITY_STATUS_WARNING = "warning"
TRAINING_QUALITY_STATUS_DEGRADED = "degraded"

RUN_STATUS_STARTED = "started"
RUN_STATUS_RUNNING = "running"
RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_INTERRUPTED = "interrupted"
RUN_STATUS_FAILED = "failed"

_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_QUALITY_ORDER = {
    TRAINING_QUALITY_STATUS_NOT_EVALUATED: 0,
    TRAINING_QUALITY_STATUS_HEALTHY: 1,
    TRAINING_QUALITY_STATUS_WARNING: 2,
    TRAINING_QUALITY_STATUS_DEGRADED: 3,
}


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUE_VALUES


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _existing_status(metrics: Mapping[str, Any], key: str, allowed: set[str]) -> str | None:
    value = str(metrics.get(key, "")).strip()
    return value if value in allowed else None


def derive_execution_status(metrics: Mapping[str, Any]) -> str:
    existing = _existing_status(
        metrics,
        "execution_status",
        {EXECUTION_STATUS_COMPLETED, EXECUTION_STATUS_FAILED_EXECUTION},
    )
    if existing is not None:
        return existing
    decision_count = _int(metrics.get("episode_decision_count", metrics.get("decision_count", 0)))
    transition_count = _int(metrics.get("transition_count", decision_count))
    dispatch_success_count = _int(metrics.get("dispatch_success_count", 0))
    next_observation_valid_count = _int(metrics.get("next_observation_valid_count", 0))
    invalid_candidate_sampled_count = _int(metrics.get("invalid_candidate_sampled_count", 0))
    logits_nan_count = _int(metrics.get("logits_nan_count", 0))
    logits_inf_count = _int(metrics.get("logits_inf_count", 0))
    values_nan_count = _int(metrics.get("values_nan_count", 0))
    values_inf_count = _int(metrics.get("values_inf_count", 0))
    mismatch_count = sum(
        _int(metrics.get(key, 0))
        for key in (
            "non_transition_dispatch_mismatch_count",
            "action_mapping_mismatch_count",
            "transition_target_mismatch_count",
            "pending_target_mismatch_count",
        )
    )
    ok = (
        decision_count > 0
        and transition_count > 0
        and dispatch_success_count == transition_count
        and next_observation_valid_count == transition_count
        and invalid_candidate_sampled_count == 0
        and logits_nan_count == 0
        and logits_inf_count == 0
        and values_nan_count == 0
        and values_inf_count == 0
        and mismatch_count == 0
    )
    return EXECUTION_STATUS_COMPLETED if ok else EXECUTION_STATUS_FAILED_EXECUTION


def derive_training_update_status(metrics: Mapping[str, Any]) -> str:
    existing = _existing_status(
        metrics,
        "training_update_status",
        {
            TRAINING_UPDATE_STATUS_APPLIED,
            TRAINING_UPDATE_STATUS_PARTIALLY_APPLIED,
            TRAINING_UPDATE_STATUS_SAFELY_SKIPPED,
            TRAINING_UPDATE_STATUS_NO_VALID_SAMPLES,
            TRAINING_UPDATE_STATUS_FROZEN,
            TRAINING_UPDATE_STATUS_FAILED_UPDATE,
        },
    )
    if existing is not None:
        return existing
    if _bool(metrics.get("freeze_actor_updates", False)):
        return TRAINING_UPDATE_STATUS_FROZEN
    executed_count = _int(metrics.get("actor_update_executed_count", 0))
    skipped_count = _int(metrics.get("actor_update_skipped_count", 0))
    valid_count = _int(metrics.get("actor_loss_valid_count", 0))
    zero_valid_skip = _int(metrics.get("actor_update_skipped_due_to_zero_valid_samples", 0))
    optimizer_update_count = _int(metrics.get("optimizer_update_count", 0))
    if executed_count > 0 and skipped_count > 0:
        return TRAINING_UPDATE_STATUS_PARTIALLY_APPLIED
    if executed_count > 0:
        return TRAINING_UPDATE_STATUS_APPLIED
    if valid_count <= 0 or zero_valid_skip > 0:
        return TRAINING_UPDATE_STATUS_NO_VALID_SAMPLES
    if skipped_count > 0 or str(metrics.get("actor_update_skip_reasons", "")).strip():
        return TRAINING_UPDATE_STATUS_SAFELY_SKIPPED
    if optimizer_update_count > 0:
        return TRAINING_UPDATE_STATUS_FAILED_UPDATE
    return TRAINING_UPDATE_STATUS_NO_VALID_SAMPLES


def derive_training_quality_status(metrics: Mapping[str, Any]) -> str:
    existing = _existing_status(
        metrics,
        "training_quality_status",
        {
            TRAINING_QUALITY_STATUS_NOT_EVALUATED,
            TRAINING_QUALITY_STATUS_HEALTHY,
            TRAINING_QUALITY_STATUS_WARNING,
            TRAINING_QUALITY_STATUS_DEGRADED,
        },
    )
    if existing is not None:
        return existing
    execution_status = derive_execution_status(metrics)
    update_status = derive_training_update_status(metrics)
    if execution_status != EXECUTION_STATUS_COMPLETED:
        return TRAINING_QUALITY_STATUS_DEGRADED
    if update_status == TRAINING_UPDATE_STATUS_FAILED_UPDATE:
        return TRAINING_QUALITY_STATUS_DEGRADED
    if update_status in {
        TRAINING_UPDATE_STATUS_PARTIALLY_APPLIED,
        TRAINING_UPDATE_STATUS_SAFELY_SKIPPED,
        TRAINING_UPDATE_STATUS_NO_VALID_SAMPLES,
        TRAINING_UPDATE_STATUS_FROZEN,
    }:
        return TRAINING_QUALITY_STATUS_WARNING
    if update_status == TRAINING_UPDATE_STATUS_APPLIED:
        return TRAINING_QUALITY_STATUS_HEALTHY
    return TRAINING_QUALITY_STATUS_NOT_EVALUATED


def aggregate_training_quality_status(rows: Iterable[Mapping[str, Any]]) -> str:
    values = [derive_training_quality_status(dict(row)) for row in list(rows or [])]
    if not values:
        return TRAINING_QUALITY_STATUS_NOT_EVALUATED
    return max(values, key=lambda value: _QUALITY_ORDER.get(value, -1))


def summarize_episode_contract_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    normalized_rows = [dict(row) for row in list(rows or [])]
    completed_train_episodes = len(normalized_rows)
    failed_execution_episode_count = sum(
        1
        for row in normalized_rows
        if derive_execution_status(row) != EXECUTION_STATUS_COMPLETED
    )
    safely_skipped_update_count = sum(
        1
        for row in normalized_rows
        if derive_training_update_status(row) == TRAINING_UPDATE_STATUS_SAFELY_SKIPPED
    )
    last_committed_episode = max(
        (_int(row.get("train_episode", -1), -1) for row in normalized_rows),
        default=-1,
    )
    execution_status = (
        EXECUTION_STATUS_FAILED_EXECUTION
        if failed_execution_episode_count > 0
        else EXECUTION_STATUS_COMPLETED
        if completed_train_episodes > 0
        else "not_started"
    )
    return {
        "completed_train_episodes": int(completed_train_episodes),
        "failed_execution_episode_count": int(failed_execution_episode_count),
        "safely_skipped_update_count": int(safely_skipped_update_count),
        "execution_status": execution_status,
        "training_quality_status": aggregate_training_quality_status(normalized_rows),
        "last_committed_episode": int(last_committed_episode),
    }


def required_artifacts_ready(paths: Iterable[str | Path]) -> bool:
    required = [Path(path) for path in list(paths or []) if str(path)]
    return bool(required) and all(path.is_file() for path in required)


def derive_run_status(
    *,
    requested_train_episodes: int,
    completed_train_episodes: int,
    failed_execution_episode_count: int,
    required_paths: Iterable[str | Path],
    checkpoint_path: str | Path,
) -> str:
    if int(failed_execution_episode_count) > 0:
        return RUN_STATUS_FAILED
    if (
        int(completed_train_episodes) == int(requested_train_episodes)
        and int(requested_train_episodes) > 0
        and required_artifacts_ready(required_paths)
    ):
        return RUN_STATUS_COMPLETED
    if (
        int(completed_train_episodes) < int(requested_train_episodes)
        and str(checkpoint_path)
        and Path(checkpoint_path).is_file()
    ):
        return RUN_STATUS_INTERRUPTED
    return RUN_STATUS_FAILED


# Checkpoint RNG helpers previously lived in rng_checkpoint.py.
def _recursive_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_recursive_tuple(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_recursive_tuple(item) for item in value)
    return value


def capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python_random_state": random.getstate(),
        "numpy_random_state": (
            numpy_state[0],
            numpy_state[1].tolist(),
            int(numpy_state[2]),
            int(numpy_state[3]),
            float(numpy_state[4]),
        ),
        "torch_random_state": torch.random.get_rng_state(),
        "cuda_random_state_all": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
    }


def restore_legacy_rng_state_from_payload(payload: dict[str, Any]) -> None:
    python_state = payload.get("rng_state_python")
    if python_state:
        random.setstate(_recursive_tuple(ast.literal_eval(str(python_state))))
    numpy_state = payload.get("rng_state_numpy")
    if numpy_state:
        restored_numpy_state = eval(
            str(numpy_state),
            {"__builtins__": {}},
            {"array": np.array, "uint32": np.uint32},
        )
        np.random.set_state(restored_numpy_state)
    torch_state = payload.get("rng_state_torch")
    if torch_state:
        torch.random.set_rng_state(
            torch.as_tensor(ast.literal_eval(str(torch_state)), dtype=torch.uint8).cpu()
        )
    cuda_state = payload.get("cuda_rng_state")
    if cuda_state and torch.cuda.is_available():
        cuda_text = str(cuda_state)
        if cuda_text.strip().lower() != "unavailable":
            cuda_states = eval(
                cuda_text,
                {"__builtins__": {}},
                {"tensor": torch.tensor, "torch": torch},
            )
            torch.cuda.set_rng_state_all(
                [torch.as_tensor(state, dtype=torch.uint8).cpu() for state in cuda_states]
            )


def restore_rng_state_from_payload(payload: dict[str, Any]) -> None:
    rng_state = dict(payload.get("rng_state", {}) or {})
    if not rng_state:
        restore_legacy_rng_state_from_payload(payload)
        return
    python_state = rng_state.get("python_random_state")
    if python_state is not None:
        random.setstate(_recursive_tuple(python_state))
    numpy_state = rng_state.get("numpy_random_state")
    if numpy_state is not None:
        name, keys, pos, has_gauss, cached_gaussian = numpy_state
        np.random.set_state(
            (
                str(name),
                np.asarray(keys, dtype=np.uint32),
                int(pos),
                int(has_gauss),
                float(cached_gaussian),
            )
        )
    torch_state = rng_state.get("torch_random_state")
    if torch_state is not None:
        torch.random.set_rng_state(torch.as_tensor(torch_state, dtype=torch.uint8).cpu())
    cuda_states = rng_state.get("cuda_random_state_all")
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [torch.as_tensor(state, dtype=torch.uint8).cpu() for state in cuda_states]
        )


# Resume reconciliation helpers previously lived in resume_contract.py.
class ResumeContractError(ValueError):
    pass


def _int_or_none(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def checkpoint_next_train_episode(metadata: Mapping[str, Any]) -> int:
    for key in ("next_train_episode", "next_train_step", "next_episode"):
        value = _int_or_none(metadata.get(key))
        if value is not None:
            return value
    committed = _int_or_none(metadata.get("committed_train_episode"))
    if committed is not None:
        return committed + 1
    return 0


def checkpoint_next_eval_round(metadata: Mapping[str, Any]) -> int:
    value = _int_or_none(metadata.get("next_eval_round"))
    return value if value is not None else 0


def reconcile_csv_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    index_field: str,
    next_index: int,
) -> dict[str, Any]:
    normalized_rows = [dict(row) for row in list(rows or [])]
    parsed_indices = [
        value
        for value in (_int_or_none(row.get(index_field)) for row in normalized_rows)
        if value is not None
    ]
    max_index = max(parsed_indices, default=-1)
    expected_next = int(next_index)
    if max_index < 0:
        if expected_next == 0:
            return {
                "rows": normalized_rows,
                "resume_reconciliation": "exact_match",
                "max_index": -1,
            }
        raise ResumeContractError(
            f"CSV behind checkpoint for {index_field}: no committed rows, checkpoint expects next={expected_next}."
        )
    if max_index + 1 == expected_next:
        return {
            "rows": normalized_rows,
            "resume_reconciliation": "exact_match",
            "max_index": int(max_index),
        }
    if max_index >= expected_next:
        trimmed_rows = []
        for row in normalized_rows:
            value = _int_or_none(row.get(index_field))
            if value is None or value < expected_next:
                trimmed_rows.append(row)
        return {
            "rows": trimmed_rows,
            "resume_reconciliation": "csv_ahead_trimmed",
            "max_index": int(max_index),
        }
    raise ResumeContractError(
        f"CSV behind checkpoint for {index_field}: csv_max={max_index}, checkpoint_next={expected_next}."
    )


def reconcile_resume_state(
    *,
    checkpoint_metadata: Mapping[str, Any],
    train_rows: Iterable[Mapping[str, Any]],
    eval_rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    next_train_episode = checkpoint_next_train_episode(checkpoint_metadata)
    next_eval_round = checkpoint_next_eval_round(checkpoint_metadata)
    train_result = reconcile_csv_rows(
        train_rows,
        index_field="train_episode",
        next_index=next_train_episode,
    )
    eval_result = reconcile_csv_rows(
        eval_rows,
        index_field="eval_round",
        next_index=next_eval_round,
    )
    resume_reconciliation = "csv_ahead_trimmed" if (
        train_result["resume_reconciliation"] == "csv_ahead_trimmed"
        or eval_result["resume_reconciliation"] == "csv_ahead_trimmed"
    ) else "exact_match"
    return {
        "next_train_episode": int(next_train_episode),
        "next_eval_round": int(next_eval_round),
        "train_rows": list(train_result["rows"]),
        "eval_rows": list(eval_result["rows"]),
        "train_resume_reconciliation": str(train_result["resume_reconciliation"]),
        "eval_resume_reconciliation": str(eval_result["resume_reconciliation"]),
        "resume_reconciliation": resume_reconciliation,
    }


# ===== original module: legacy_training_semantics.py =====
"""Legacy semantics still referenced by the shared training loop.

Kept together so the current Relation trainer has one compatibility boundary.
"""

# training_semantics_compat
V107_VARIANT = "v107_event_response_action_conditioned_ctde"


@dataclass(frozen=True)
class V107TrainingSemantics:
    variant: str = V107_VARIANT
    paired_role: str = "single_treatment"
    actor_arch: str = "event_response_candidate_actor_v107"
    critic_arch: str = "global_topology_action_conditioned_critic_v107"
    policy_update_mode: str = "ppo_clip"
    policy_advantage_source: str = "selected_joint_dueling_advantage_v91"
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    movement_token_version: str = "updown_traffic_v3_core8"
    candidate_feature_version: str = "v82_current_phase_only_v1"
    candidate_feature_dim: int = 1
    movement_token_dim: int = 8
    ppo_clip_coef: float = 0.2
    ppo_epochs: int = 1
    response_loss_weight: float = 0.25
    response_target_semantics: str = "v107_event_response_v1"
    candidate_dynamics_aux_loss_weight: float = 0.25
    fresh_initialization: bool = True
    resume: bool = False
    counterfactual_enabled: bool = False
    actor_topology_input_enabled: bool = False
    temporal_model_enabled: bool = False
    new_observation_variables: bool = False


V107_SEMANTICS = V107TrainingSemantics()


__all__ = ["V107_SEMANTICS", "V107_VARIANT", "V107TrainingSemantics"]


# training_semantics_compat_2
V108_VARIANT = "v108_response_decoupled_nearfield_stability_gated_ctde"


@dataclass(frozen=True)
class V108TrainingSemantics:
    variant: str = V108_VARIANT
    paired_role: str = "single_treatment"
    actor_arch: str = "response_decoupled_candidate_actor_v108"
    critic_arch: str = "nearfield_action_conditioned_critic_v108"
    policy_update_mode: str = "ppo_clip"
    policy_advantage_source: str = "selected_joint_dueling_advantage_v91"
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    movement_token_version: str = "updown_traffic_v3_core8"
    candidate_feature_version: str = "v82_current_phase_only_v1"
    candidate_feature_dim: int = 1
    movement_token_dim: int = 8
    ppo_clip_coef: float = 0.2
    ppo_epochs: int = 1
    response_loss_weight: float = 0.25
    response_target_semantics: str = "v108_selected_event_response_v1"
    candidate_dynamics_aux_loss_weight: float = 0.25
    nearfield_hop_cap: int = 4
    action_interaction_scope: str = "nearfield_only"
    directed_context_usage: str = "reference_only"
    centralized_context_scope: str = "global_state_value_plus_nearfield_directed_residual"
    response_utility_decoupled: bool = True
    actor_critic_gradient_separated: bool = True
    stability_gate_enabled: bool = True
    fresh_initialization: bool = True
    resume: bool = False
    counterfactual_enabled: bool = False
    actor_topology_input_enabled: bool = False
    temporal_model_enabled: bool = False
    new_observation_variables: bool = False


V108_SEMANTICS = V108TrainingSemantics()


__all__ = ["V108_SEMANTICS", "V108_VARIANT", "V108TrainingSemantics"]


# training_semantics_compat_3
V109_VARIANT = "v109_v107_credit_grounded"
V109_POLICY_ADVANTAGE_SOURCE = (
    "event_return_residual_with_critic_only_joint_q_v109"
)
V109_RESPONSE_ROUTE_SEMANTICS = "v109_v107_event_response_actor_owned_v1"


@dataclass(frozen=True)
class V109TrainingSemantics:
    variant: str = V109_VARIANT
    lineage_base: str = "V107R4"
    paired_role: str = "single_treatment"
    actor_arch: str = "event_response_candidate_actor_v107"
    critic_arch: str = "credit_grounded_action_conditioned_critic_v109"
    policy_update_mode: str = "ppo_clip"
    policy_advantage_source: str = V109_POLICY_ADVANTAGE_SOURCE
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    movement_token_version: str = "updown_traffic_v3_core8"
    candidate_feature_version: str = "v82_current_phase_only_v1"
    candidate_feature_dim: int = 1
    movement_token_dim: int = 8
    ppo_clip_coef: float = 0.2
    ppo_epochs: int = 1
    value_coef: float = 1.0
    selected_joint_action_value_loss_weight: float = 1.0
    selected_candidate_advantage_loss_weight: float = 0.0
    response_loss_weight: float = 0.25
    response_target_semantics: str = "v107_event_response_v1"
    candidate_dynamics_aux_loss_weight: float = 0.25
    fresh_initialization: bool = True
    resume: bool = False
    counterfactual_enabled: bool = False
    actor_topology_input_enabled: bool = False
    temporal_model_enabled: bool = False
    new_observation_variables: bool = False


V109_SEMANTICS = V109TrainingSemantics()


def _require_close(name: str, actual: float, expected: float) -> None:
    value = float(actual)
    if not math.isfinite(value) or abs(value - float(expected)) > 1.0e-12:
        raise ValueError(f"V109 requires {name}={expected}, got {actual!r}.")


def validate_v109_runtime(
    *,
    resume: bool,
    allow_resume: bool = False,
    episode_seed_mode: str,
    sumo_backend: str,
    policy_update_mode: str,
    ppo_clip_coef: float,
    ppo_epochs: int,
    candidate_dynamics_aux_loss_weight: float,
    selected_joint_action_value_loss_weight: float,
    selected_candidate_advantage_loss_weight: float,
    value_coef: float,
    counterfactual_enabled: bool,
) -> None:
    if bool(resume) and not bool(allow_resume):
        raise ValueError("V109 requires fresh initialization and resume=false.")
    if str(episode_seed_mode).strip().lower() != "fixed":
        raise ValueError("V109 requires episode_seed_mode=fixed.")
    if str(sumo_backend).strip().lower() != "libsumo":
        raise ValueError("V109 requires sumo_backend=libsumo.")
    if str(policy_update_mode).strip().lower() != "ppo_clip":
        raise ValueError("V109 requires policy_update_mode=ppo_clip.")
    if int(ppo_epochs) != 1:
        raise ValueError("V109 requires ppo_epochs=1.")
    _require_close("ppo_clip_coef", ppo_clip_coef, V109_SEMANTICS.ppo_clip_coef)
    _require_close(
        "candidate_dynamics_aux_loss_weight",
        candidate_dynamics_aux_loss_weight,
        V109_SEMANTICS.candidate_dynamics_aux_loss_weight,
    )
    _require_close(
        "selected_joint_action_value_loss_weight",
        selected_joint_action_value_loss_weight,
        V109_SEMANTICS.selected_joint_action_value_loss_weight,
    )
    _require_close(
        "selected_candidate_advantage_loss_weight",
        selected_candidate_advantage_loss_weight,
        V109_SEMANTICS.selected_candidate_advantage_loss_weight,
    )
    _require_close("value_coef", value_coef, V109_SEMANTICS.value_coef)
    if bool(counterfactual_enabled):
        raise ValueError("V109 permanently prohibits counterfactual execution.")


__all__ = [
    "V109_POLICY_ADVANTAGE_SOURCE",
    "V109_RESPONSE_ROUTE_SEMANTICS",
    "V109_SEMANTICS",
    "V109_VARIANT",
    "V109TrainingSemantics",
    "validate_v109_runtime",
]


V110_EVENT_RESPONSE_TARGET_SEMANTICS = "v110_closed_actor_event_duration_aggregated_response_v1"
V112_FACTUAL_TARGET_INDICES = (0, 1, 3, 4, 5, 7)
V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS = "v112_closed_actor_event_movement_delta_per_duration_v1"

# training_semantics_compat_4
V110_VARIANT = "v110_event_aligned_readonly_response"
V110_RESPONSE_ROUTE_SEMANTICS = V110_EVENT_RESPONSE_TARGET_SEMANTICS


@dataclass(frozen=True)
class V110TrainingSemantics:
    variant: str = V110_VARIANT
    lineage_base: str = "V109R4"
    paired_role: str = "single_treatment"
    actor_arch: str = "event_aligned_readonly_response_actor_v110"
    critic_arch: str = "credit_grounded_action_conditioned_critic_v109"
    policy_update_mode: str = "ppo_clip"
    policy_advantage_source: str = V109_POLICY_ADVANTAGE_SOURCE
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    movement_token_version: str = "updown_traffic_v3_core8"
    candidate_feature_version: str = "v82_current_phase_only_v1"
    candidate_feature_dim: int = 1
    movement_token_dim: int = 8
    ppo_clip_coef: float = 0.2
    ppo_epochs: int = 1
    value_coef: float = 1.0
    selected_joint_action_value_loss_weight: float = 1.0
    selected_candidate_advantage_loss_weight: float = 0.0
    response_loss_weight: float = 0.25
    response_target_semantics: str = V110_EVENT_RESPONSE_TARGET_SEMANTICS
    candidate_dynamics_aux_loss_weight: float = 0.25
    fresh_initialization: bool = True
    resume: bool = False
    counterfactual_enabled: bool = False
    actor_topology_input_enabled: bool = False
    actor_temporal_model_enabled: bool = False
    new_observation_variables: bool = False


V110_SEMANTICS = V110TrainingSemantics()


def _require_close(name: str, actual: float, expected: float) -> None:
    value = float(actual)
    if not math.isfinite(value) or abs(value - float(expected)) > 1.0e-12:
        raise ValueError(f"V110 requires {name}={expected}, got {actual!r}.")


def validate_v110_runtime(
    *,
    resume: bool,
    episode_seed_mode: str,
    sumo_backend: str,
    policy_update_mode: str,
    ppo_clip_coef: float,
    ppo_epochs: int,
    candidate_dynamics_aux_loss_weight: float,
    selected_joint_action_value_loss_weight: float,
    selected_candidate_advantage_loss_weight: float,
    value_coef: float,
    counterfactual_enabled: bool,
) -> None:
    if bool(resume):
        raise ValueError("V110 requires fresh initialization and resume=false.")
    if str(episode_seed_mode).strip().lower() != "fixed":
        raise ValueError("V110 requires episode_seed_mode=fixed.")
    if str(sumo_backend).strip().lower() != "libsumo":
        raise ValueError("V110 requires sumo_backend=libsumo.")
    if str(policy_update_mode).strip().lower() != "ppo_clip":
        raise ValueError("V110 requires policy_update_mode=ppo_clip.")
    if int(ppo_epochs) != 1:
        raise ValueError("V110 requires ppo_epochs=1.")
    _require_close("ppo_clip_coef", ppo_clip_coef, V110_SEMANTICS.ppo_clip_coef)
    _require_close(
        "candidate_dynamics_aux_loss_weight",
        candidate_dynamics_aux_loss_weight,
        V110_SEMANTICS.candidate_dynamics_aux_loss_weight,
    )
    _require_close(
        "selected_joint_action_value_loss_weight",
        selected_joint_action_value_loss_weight,
        V110_SEMANTICS.selected_joint_action_value_loss_weight,
    )
    _require_close(
        "selected_candidate_advantage_loss_weight",
        selected_candidate_advantage_loss_weight,
        V110_SEMANTICS.selected_candidate_advantage_loss_weight,
    )
    _require_close("value_coef", value_coef, V110_SEMANTICS.value_coef)
    if bool(counterfactual_enabled):
        raise ValueError("V110 permanently prohibits counterfactual execution.")


__all__ = [
    "V110_RESPONSE_ROUTE_SEMANTICS",
    "V110_SEMANTICS",
    "V110_VARIANT",
    "V110TrainingSemantics",
    "validate_v110_runtime",
]


# training_semantics_compat_5
V111_VARIANT = "v111_current_relative_isolated_response"
V111_RESPONSE_ROUTE_SEMANTICS = V110_EVENT_RESPONSE_TARGET_SEMANTICS


@dataclass(frozen=True)
class V111TrainingSemantics:
    variant: str = V111_VARIANT
    lineage_base: str = "V110R2"
    paired_role: str = "single_treatment"
    actor_arch: str = "event_grounded_current_relative_isolated_response_actor_v111"
    critic_arch: str = "credit_grounded_action_conditioned_critic_v109"
    policy_update_mode: str = "ppo_clip"
    policy_advantage_source: str = V109_POLICY_ADVANTAGE_SOURCE
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    movement_token_version: str = "updown_traffic_v3_core8"
    candidate_feature_version: str = "v82_current_phase_only_v1"
    candidate_feature_dim: int = 1
    movement_token_dim: int = 8
    ppo_clip_coef: float = 0.2
    ppo_epochs: int = 1
    value_coef: float = 1.0
    selected_joint_action_value_loss_weight: float = 1.0
    selected_candidate_advantage_loss_weight: float = 0.0
    response_loss_weight: float = 0.25
    response_target_semantics: str = V110_EVENT_RESPONSE_TARGET_SEMANTICS
    candidate_dynamics_aux_loss_weight: float = 0.25
    fresh_initialization: bool = True
    resume: bool = False
    counterfactual_enabled: bool = False
    actor_topology_input_enabled: bool = False
    actor_temporal_model_enabled: bool = False
    new_observation_variables: bool = False


V111_SEMANTICS = V111TrainingSemantics()


def _require_close(name: str, actual: float, expected: float) -> None:
    value = float(actual)
    if not math.isfinite(value) or abs(value - float(expected)) > 1.0e-12:
        raise ValueError(f"V111 requires {name}={expected}, got {actual!r}.")


def validate_v111_runtime(
    *,
    resume: bool,
    episode_seed_mode: str,
    sumo_backend: str,
    policy_update_mode: str,
    ppo_clip_coef: float,
    ppo_epochs: int,
    candidate_dynamics_aux_loss_weight: float,
    selected_joint_action_value_loss_weight: float,
    selected_candidate_advantage_loss_weight: float,
    value_coef: float,
    counterfactual_enabled: bool,
) -> None:
    if bool(resume):
        raise ValueError("V111 requires fresh initialization and resume=false.")
    if str(episode_seed_mode).strip().lower() != "fixed":
        raise ValueError("V111 requires episode_seed_mode=fixed.")
    if str(sumo_backend).strip().lower() != "libsumo":
        raise ValueError("V111 requires sumo_backend=libsumo.")
    if str(policy_update_mode).strip().lower() != "ppo_clip":
        raise ValueError("V111 requires policy_update_mode=ppo_clip.")
    if int(ppo_epochs) != 1:
        raise ValueError("V111 requires ppo_epochs=1.")
    _require_close("ppo_clip_coef", ppo_clip_coef, V111_SEMANTICS.ppo_clip_coef)
    _require_close(
        "candidate_dynamics_aux_loss_weight",
        candidate_dynamics_aux_loss_weight,
        V111_SEMANTICS.candidate_dynamics_aux_loss_weight,
    )
    _require_close(
        "selected_joint_action_value_loss_weight",
        selected_joint_action_value_loss_weight,
        V111_SEMANTICS.selected_joint_action_value_loss_weight,
    )
    _require_close(
        "selected_candidate_advantage_loss_weight",
        selected_candidate_advantage_loss_weight,
        V111_SEMANTICS.selected_candidate_advantage_loss_weight,
    )
    _require_close("value_coef", value_coef, V111_SEMANTICS.value_coef)
    if bool(counterfactual_enabled):
        raise ValueError("V111 permanently prohibits counterfactual execution.")


__all__ = [
    "V111_RESPONSE_ROUTE_SEMANTICS",
    "V111_SEMANTICS",
    "V111_VARIANT",
    "V111TrainingSemantics",
    "validate_v111_runtime",
]


# training_semantics_compat_6
V112_VARIANT = "v112_movement_factual_anchor_attention"
V112_FACTUAL_ROUTE_SEMANTICS = V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS


@dataclass(frozen=True)
class V112TrainingSemantics:
    variant: str = V112_VARIANT
    lineage_base: str = "V111HZ1"
    paired_role: str = "single_treatment"
    actor_arch: str = "movement_factual_anchor_attention_actor_v112"
    critic_arch: str = "credit_grounded_action_conditioned_critic_v109"
    policy_update_mode: str = "ppo_clip"
    policy_advantage_source: str = V109_POLICY_ADVANTAGE_SOURCE
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    movement_token_version: str = "updown_traffic_v3_core8"
    candidate_feature_version: str = "v82_current_phase_only_v1"
    candidate_feature_dim: int = 1
    movement_token_dim: int = 8
    factual_target_indices: tuple[int, ...] = V112_FACTUAL_TARGET_INDICES
    factual_target_semantics: str = V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS
    factual_prediction_dim: int = 6
    ema_decay: float = 0.995
    ppo_clip_coef: float = 0.2
    ppo_epochs: int = 1
    value_coef: float = 1.0
    selected_joint_action_value_loss_weight: float = 1.0
    selected_candidate_advantage_loss_weight: float = 0.0
    candidate_dynamics_aux_loss_weight: float = 0.25
    fresh_initialization: bool = True
    resume: bool = False
    counterfactual_enabled: bool = False
    actor_topology_input_enabled: bool = False
    actor_temporal_model_enabled: bool = False
    new_observation_variables: bool = False


V112_SEMANTICS = V112TrainingSemantics()


def _require_close(name: str, actual: float, expected: float) -> None:
    value = float(actual)
    if not math.isfinite(value) or abs(value - float(expected)) > 1.0e-12:
        raise ValueError(f"V112 requires {name}={expected}, got {actual!r}.")


def validate_v112_runtime(
    *,
    resume: bool,
    episode_seed_mode: str,
    sumo_backend: str,
    policy_update_mode: str,
    ppo_clip_coef: float,
    ppo_epochs: int,
    candidate_dynamics_aux_loss_weight: float,
    selected_joint_action_value_loss_weight: float,
    selected_candidate_advantage_loss_weight: float,
    value_coef: float,
    counterfactual_enabled: bool,
) -> None:
    if bool(resume):
        raise ValueError("V112 requires fresh initialization and resume=false.")
    if str(episode_seed_mode).strip().lower() != "fixed":
        raise ValueError("V112 requires episode_seed_mode=fixed.")
    if str(sumo_backend).strip().lower() != "libsumo":
        raise ValueError("V112 requires sumo_backend=libsumo.")
    if str(policy_update_mode).strip().lower() != "ppo_clip":
        raise ValueError("V112 requires policy_update_mode=ppo_clip.")
    if int(ppo_epochs) != 1:
        raise ValueError("V112 requires ppo_epochs=1.")
    _require_close("ppo_clip_coef", ppo_clip_coef, V112_SEMANTICS.ppo_clip_coef)
    _require_close(
        "candidate_dynamics_aux_loss_weight",
        candidate_dynamics_aux_loss_weight,
        V112_SEMANTICS.candidate_dynamics_aux_loss_weight,
    )
    _require_close(
        "selected_joint_action_value_loss_weight",
        selected_joint_action_value_loss_weight,
        V112_SEMANTICS.selected_joint_action_value_loss_weight,
    )
    _require_close(
        "selected_candidate_advantage_loss_weight",
        selected_candidate_advantage_loss_weight,
        V112_SEMANTICS.selected_candidate_advantage_loss_weight,
    )
    _require_close("value_coef", value_coef, V112_SEMANTICS.value_coef)
    if bool(counterfactual_enabled):
        raise ValueError("V112 permanently prohibits counterfactual execution.")


__all__ = [
    "V112_FACTUAL_ROUTE_SEMANTICS",
    "V112_SEMANTICS",
    "V112_VARIANT",
    "V112TrainingSemantics",
    "validate_v112_runtime",
]


# training_semantics_compat_7
V113_VARIANT = "v113_ema_factual_outcome_policy"
V113_FACTUAL_ROUTE_SEMANTICS = V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS


@dataclass(frozen=True)
class V113TrainingSemantics:
    variant: str = V113_VARIANT
    lineage_base: str = "V112HZ4"
    paired_role: str = "single_treatment"
    actor_arch: str = "movement_factual_outcome_policy_actor_v113"
    critic_arch: str = "credit_grounded_action_conditioned_critic_v109"
    policy_update_mode: str = "ppo_clip"
    policy_advantage_source: str = V109_POLICY_ADVANTAGE_SOURCE
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    movement_token_version: str = "updown_traffic_v3_core8"
    candidate_feature_version: str = "v82_current_phase_only_v1"
    candidate_feature_dim: int = 1
    movement_token_dim: int = 8
    factual_target_indices: tuple[int, ...] = V112_FACTUAL_TARGET_INDICES
    factual_target_semantics: str = V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS
    factual_prediction_dim: int = 6
    ema_decay: float = 0.995
    ppo_clip_coef: float = 0.2
    ppo_epochs: int = 1
    value_coef: float = 1.0
    selected_joint_action_value_loss_weight: float = 1.0
    selected_candidate_advantage_loss_weight: float = 0.0
    candidate_dynamics_aux_loss_weight: float = 0.25
    fresh_initialization: bool = True
    resume: bool = False
    counterfactual_enabled: bool = False
    actor_topology_input_enabled: bool = False
    actor_temporal_model_enabled: bool = False
    new_observation_variables: bool = False
    outcome_to_policy_forward: bool = True
    policy_reads_ema_factual_predictor: bool = True
    ppo_to_factual_predictor: bool = False
    full_predictor_ema: bool = True
    zero_initialized_outcome_residual: bool = True


V113_SEMANTICS = V113TrainingSemantics()


def _require_close(name: str, actual: float, expected: float) -> None:
    value = float(actual)
    if not math.isfinite(value) or abs(value - float(expected)) > 1.0e-12:
        raise ValueError(f"V113 requires {name}={expected}, got {actual!r}.")


def validate_v113_runtime(
    *,
    resume: bool,
    episode_seed_mode: str,
    sumo_backend: str,
    policy_update_mode: str,
    ppo_clip_coef: float,
    ppo_epochs: int,
    candidate_dynamics_aux_loss_weight: float,
    selected_joint_action_value_loss_weight: float,
    selected_candidate_advantage_loss_weight: float,
    value_coef: float,
    counterfactual_enabled: bool,
) -> None:
    if bool(resume):
        raise ValueError("V113 requires fresh initialization and resume=false.")
    if str(episode_seed_mode).strip().lower() != "fixed":
        raise ValueError("V113 requires episode_seed_mode=fixed.")
    if str(sumo_backend).strip().lower() != "libsumo":
        raise ValueError("V113 requires sumo_backend=libsumo.")
    if str(policy_update_mode).strip().lower() != "ppo_clip":
        raise ValueError("V113 requires policy_update_mode=ppo_clip.")
    if int(ppo_epochs) != 1:
        raise ValueError("V113 requires ppo_epochs=1.")
    _require_close("ppo_clip_coef", ppo_clip_coef, V113_SEMANTICS.ppo_clip_coef)
    _require_close(
        "candidate_dynamics_aux_loss_weight",
        candidate_dynamics_aux_loss_weight,
        V113_SEMANTICS.candidate_dynamics_aux_loss_weight,
    )
    _require_close(
        "selected_joint_action_value_loss_weight",
        selected_joint_action_value_loss_weight,
        V113_SEMANTICS.selected_joint_action_value_loss_weight,
    )
    _require_close(
        "selected_candidate_advantage_loss_weight",
        selected_candidate_advantage_loss_weight,
        V113_SEMANTICS.selected_candidate_advantage_loss_weight,
    )
    _require_close("value_coef", value_coef, V113_SEMANTICS.value_coef)
    if bool(counterfactual_enabled):
        raise ValueError("V113 permanently prohibits counterfactual execution.")


__all__ = [
    "V113_FACTUAL_ROUTE_SEMANTICS",
    "V113_SEMANTICS",
    "V113_VARIANT",
    "V113TrainingSemantics",
    "validate_v113_runtime",
]


# ===== original module: native_transition_context.py =====
"""Universal native transition semantics for candidate-phase scoring.

The context is intentionally independent of traffic demand, scenario identity,
TLS identifiers, historical ATT, and route-file statistics.  It describes only
how the currently active signal program executes a candidate phase switch.

The production SUMO dispatcher enters the first transition phase located on the
program path from the current steady-green phase to the requested target, then
commits the target once the transition has completed.  V136 mirrors that exact
contract: it does not sum every intermediate program phase and does not invent a
new transition graph.
"""
from typing import Any, Mapping

from formal_runtime.diagnostics.core import (
    audit_phase_execution_switch,
)
from formal_runtime.features.core import GREEN_SIGNALS

V136_CONTEXT_VERSION = "native_transition_semantics_v136_r1"
V136_CONTEXT_FIELD_NAMES = (
    "transition_entry_duration_ratio",
    "target_any_service_retention",
    "target_protected_service_retention",
    "current_any_service_retention",
    "transition_route_missing",
)
V136_CONTEXT_DIM = len(V136_CONTEXT_FIELD_NAMES)
V136_REFERENCE_DECISION_SECONDS = 5.0

_PROTECTED_GREEN = frozenset({"G"})
_PERMISSIVE_GREEN = frozenset({"g", "s"})


def _state_weights(state: str, *, protected_only: bool = False) -> np.ndarray:
    values: list[float] = []
    for signal in str(state or ""):
        if protected_only:
            values.append(1.0 if signal in _PROTECTED_GREEN else 0.0)
        elif signal in _PROTECTED_GREEN:
            values.append(1.0)
        elif signal in _PERMISSIVE_GREEN:
            # "Any service" is deliberately binary.  Protected service is
            # represented by a separate field, avoiding an arbitrary 0.5
            # weighting for permissive greens.
            values.append(1.0)
        else:
            values.append(0.0)
    return np.asarray(values, dtype=np.float32)


def _retention_fraction(
    *, reference_state: str, transition_state: str, protected_only: bool = False
) -> float:
    reference = _state_weights(reference_state, protected_only=protected_only)
    transition = _state_weights(transition_state, protected_only=protected_only)
    if reference.size == 0:
        return 0.0
    if transition.size < reference.size:
        transition = np.pad(transition, (0, reference.size - transition.size))
    elif transition.size > reference.size:
        transition = transition[: reference.size]
    denominator = float(reference.sum())
    if denominator <= 1.0e-8:
        return 0.0
    numerator = float(np.minimum(reference, transition).sum())
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def _is_steady_green(state: str) -> bool:
    text = str(state or "")
    return bool(any(signal in GREEN_SIGNALS for signal in text)) and not any(
        signal in {"Y", "y"} for signal in text
    )


@dataclass(frozen=True)
class NativeTransitionContextBatchV136:
    context: np.ndarray
    valid_mask: np.ndarray


class NativeTransitionContextBuilderV136:
    """Build a cached, bounded [N,K,5] transition-semantics tensor."""

    def __init__(
        self,
        *,
        decision_reference_seconds: float = V136_REFERENCE_DECISION_SECONDS,
    ) -> None:
        reference = float(decision_reference_seconds)
        if not np.isfinite(reference) or reference <= 0.0:
            raise ValueError("decision_reference_seconds must be finite and positive.")
        self.decision_reference_seconds = reference
        self.build_count = 0
        self._cache: dict[tuple[Any, ...], tuple[np.ndarray, bool]] = {}
        self._field_values: list[list[float]] = [
            [] for _ in range(V136_CONTEXT_DIM)
        ]
        self._valid_count = 0
        self._switch_count = 0
        self._missing_route_count = 0
        self._missing_phase_state_count = 0
        self._zero_transition_duration_count = 0
        self._candidate_phase_missing_count = 0
        self._program_mismatch_count = 0

    def _cache_key(
        self,
        *,
        tls_id: str,
        current_phase_id: int,
        target_phase_id: int,
        phase_states_by_id: Mapping[int, str],
        phase_durations_by_id: Mapping[int, float],
    ) -> tuple[Any, ...]:
        return (
            str(tls_id),
            int(current_phase_id),
            int(target_phase_id),
            tuple(sorted((int(k), str(v or "")) for k, v in phase_states_by_id.items())),
            tuple(
                sorted(
                    (int(k), float(v or 0.0))
                    for k, v in phase_durations_by_id.items()
                )
            ),
            float(self.decision_reference_seconds),
        )

    def _pair_context(
        self,
        *,
        tls_id: str,
        current_phase_id: int,
        target_phase_id: int,
        phase_states_by_id: Mapping[int, str],
        phase_durations_by_id: Mapping[int, float],
    ) -> tuple[np.ndarray, bool]:
        key = self._cache_key(
            tls_id=tls_id,
            current_phase_id=current_phase_id,
            target_phase_id=target_phase_id,
            phase_states_by_id=phase_states_by_id,
            phase_durations_by_id=phase_durations_by_id,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached[0].copy(), bool(cached[1])

        current_state = str(phase_states_by_id.get(int(current_phase_id), "") or "")
        target_state = str(phase_states_by_id.get(int(target_phase_id), "") or "")
        if not current_state or not target_state:
            self._missing_phase_state_count += 1
            result = (np.zeros(V136_CONTEXT_DIM, dtype=np.float32), False)
            self._cache[key] = (result[0].copy(), result[1])
            return result
        if not _is_steady_green(current_state) or not _is_steady_green(target_state):
            result = (np.zeros(V136_CONTEXT_DIM, dtype=np.float32), False)
            self._cache[key] = (result[0].copy(), result[1])
            return result
        if int(current_phase_id) == int(target_phase_id):
            result = (np.zeros(V136_CONTEXT_DIM, dtype=np.float32), True)
            self._cache[key] = (result[0].copy(), result[1])
            return result

        audit = audit_phase_execution_switch(
            current_phase_id=int(current_phase_id),
            target_phase_id=int(target_phase_id),
            phase_states_by_id={int(k): str(v or "") for k, v in phase_states_by_id.items()},
        )
        transition_ids = [
            int(value)
            for value in list(audit.get("transition_phase_ids_between", []) or [])
        ]
        transition_missing = not bool(transition_ids)
        if transition_missing:
            transition_phase_id = None
            transition_state = ""
            transition_duration = 0.0
            self._missing_route_count += 1
        else:
            # This mirrors dispatch_safety.py, which enters only the first
            # transition phase before committing the requested target.
            transition_phase_id = int(transition_ids[0])
            transition_state = str(
                phase_states_by_id.get(transition_phase_id, "") or ""
            )
            transition_duration = max(
                0.0,
                float(phase_durations_by_id.get(transition_phase_id, 0.0) or 0.0),
            )
            if transition_duration <= 0.0:
                self._zero_transition_duration_count += 1

        duration_ratio = transition_duration / (
            transition_duration + self.decision_reference_seconds
        ) if transition_duration > 0.0 else 0.0
        context = np.asarray(
            [
                float(np.clip(duration_ratio, 0.0, 1.0)),
                _retention_fraction(
                    reference_state=target_state,
                    transition_state=transition_state,
                    protected_only=False,
                ),
                _retention_fraction(
                    reference_state=target_state,
                    transition_state=transition_state,
                    protected_only=True,
                ),
                _retention_fraction(
                    reference_state=current_state,
                    transition_state=transition_state,
                    protected_only=False,
                ),
                1.0 if transition_missing else 0.0,
            ],
            dtype=np.float32,
        )
        if not np.isfinite(context).all():
            raise RuntimeError("V136 native transition context contains NaN/Inf.")
        context = np.clip(context, 0.0, 1.0).astype(np.float32, copy=False)
        result = (context, True)
        self._cache[key] = (context.copy(), True)
        return result

    def build(
        self,
        *,
        observations: list[dict[str, Any]],
        batch: Mapping[str, Any],
        tls_static_contexts: Mapping[str, Any],
    ) -> NativeTransitionContextBatchV136:
        n = int(batch.get("N", 0))
        k = int(batch.get("max_K", 0))
        phase_ids = np.asarray(batch.get("candidate_phase_ids"), dtype=np.int64)
        candidate_mask = np.asarray(batch.get("cand_mask"), dtype=np.bool_)
        if phase_ids.shape != (n, k) or candidate_mask.shape != (n, k):
            raise ValueError(
                "V136 candidate_phase_ids/cand_mask shape mismatch: "
                f"expected {(n, k)}, got {phase_ids.shape}/{candidate_mask.shape}."
            )
        if len(observations) != n:
            raise ValueError(
                f"V136 observations length must equal N={n}, got {len(observations)}."
            )

        context = np.zeros((n, k, V136_CONTEXT_DIM), dtype=np.float32)
        valid_mask = np.zeros((n, k), dtype=np.bool_)
        for row_index, observation in enumerate(observations):
            tls_id = str(observation.get("tls_id", ""))
            static = tls_static_contexts.get(tls_id)
            if static is None:
                raise RuntimeError(
                    f"V136 missing static signal context for TLS {tls_id!r}."
                )
            observed_program = str(observation.get("program_id", "") or "")
            static_program = str(getattr(static, "program_id", "") or "")
            if observed_program and static_program and observed_program != static_program:
                self._program_mismatch_count += 1
                raise RuntimeError(
                    "V136 active signal program changed after static-context construction: "
                    f"tls={tls_id!r}, observed={observed_program!r}, "
                    f"cached={static_program!r}."
                )
            current_phase_id = int(observation.get("current_phase_id", -1))
            states = {
                int(key): str(value or "")
                for key, value in dict(
                    getattr(static, "phase_states_by_id", {}) or {}
                ).items()
            }
            durations = {
                int(key): float(value or 0.0)
                for key, value in dict(
                    getattr(static, "phase_durations_by_id", {}) or {}
                ).items()
            }
            for candidate_index in range(k):
                if not candidate_mask[row_index, candidate_index]:
                    continue
                target_phase_id = int(phase_ids[row_index, candidate_index])
                if target_phase_id not in states:
                    self._candidate_phase_missing_count += 1
                    continue
                values, valid = self._pair_context(
                    tls_id=tls_id,
                    current_phase_id=current_phase_id,
                    target_phase_id=target_phase_id,
                    phase_states_by_id=states,
                    phase_durations_by_id=durations,
                )
                context[row_index, candidate_index] = values
                valid_mask[row_index, candidate_index] = bool(valid)
                if valid:
                    self._valid_count += 1
                    if target_phase_id != current_phase_id:
                        self._switch_count += 1
                    for field_index, value in enumerate(values.tolist()):
                        self._field_values[field_index].append(float(value))

        if not np.isfinite(context).all():
            raise RuntimeError("V136 native transition batch contains NaN/Inf.")
        context[~candidate_mask] = 0.0
        valid_mask &= candidate_mask
        self.build_count += 1
        return NativeTransitionContextBatchV136(
            context=context,
            valid_mask=valid_mask,
        )

    def summary(self) -> dict[str, Any]:
        field_summary: dict[str, dict[str, float]] = {}
        for name, values in zip(V136_CONTEXT_FIELD_NAMES, self._field_values):
            array = np.asarray(values, dtype=np.float64)
            if array.size == 0:
                stats = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
            else:
                stats = {
                    "mean": float(array.mean()),
                    "std": float(array.std()),
                    "min": float(array.min()),
                    "max": float(array.max()),
                }
            field_summary[str(name)] = stats
        return {
            "version": V136_CONTEXT_VERSION,
            "field_names": list(V136_CONTEXT_FIELD_NAMES),
            "context_dim": int(V136_CONTEXT_DIM),
            "decision_reference_seconds": float(self.decision_reference_seconds),
            "build_count": int(self.build_count),
            "valid_candidate_context_count": int(self._valid_count),
            "switch_candidate_context_count": int(self._switch_count),
            "transition_route_missing_count": int(self._missing_route_count),
            "missing_phase_state_count": int(self._missing_phase_state_count),
            "candidate_phase_missing_count": int(self._candidate_phase_missing_count),
            "active_program_mismatch_count": int(self._program_mismatch_count),
            "zero_transition_duration_count": int(
                self._zero_transition_duration_count
            ),
            "field_summary": field_summary,
            "traffic_feature_access": False,
            "scene_id_feature_access": False,
            "tls_id_feature_access": False,
            "extra_traci_query_count": 0,
            "execution_contract_mirror": "first_transition_entry_then_target_commit",
        }


__all__ = [
    "NativeTransitionContextBatchV136",
    "NativeTransitionContextBuilderV136",
    "V136_CONTEXT_DIM",
    "V136_CONTEXT_FIELD_NAMES",
    "V136_CONTEXT_VERSION",
    "V136_REFERENCE_DECISION_SECONDS",
]


# ===== original module: pure_margin_route.py =====
DEFAULT_ENABLE_PURE_MARGIN_BOUNDED_ROUTE = False
PURE_MARGIN_ROUTE_ALPHA075 = 0.75

PURE_MARGIN_ROUTE_SAFETY_FIELDS = [
    "enable_pure_margin_bounded_route",
    "pure_margin_skip_detected_count",
    "pure_margin_hard_veto_count",
    "pure_margin_routed_count",
    "pure_margin_bounded_attempt_count",
    "pure_margin_under_cap_applied_count",
    "pure_margin_alpha075_applied_count",
    "pure_margin_over_cap_skip_count",
    "mixed_reason_margin_skip_count",
    "unchecked_traffic_aware_full_accept_count",
]

PURE_MARGIN_ROUTE_TRACE_FIELDS = [
    "pure_margin_route_enabled",
    "pure_margin_route_event",
    "pure_margin_source_skip_reasons",
]

_SKIP_REASON_FIELDS = (
    "actor_update_skip_reason_low_valid_rate",
    "actor_update_skip_reason_low_valid_count",
    "actor_update_skip_reason_high_advantage_std",
    "actor_update_skip_reason_high_return_std",
    "actor_update_skip_reason_high_critic_loss",
    "actor_update_skip_reason_high_logit_margin",
    "actor_update_skip_reason_high_logit_delta",
    "actor_update_skip_reason_high_action_change",
    "actor_update_skip_reason_nan_inf",
)
_NON_MARGIN_SKIP_FIELDS = tuple(
    field for field in _SKIP_REASON_FIELDS if field != "actor_update_skip_reason_high_logit_margin"
)
_BLOCKED_REASON_NAMES = {
    "freeze_actor",
    "high_critic_loss",
    "invalid_advantage",
    "insufficient_valid_samples",
    "low_valid_rate",
    "low_valid_count",
    "high_advantage_std",
    "high_return_std",
    "high_logit_delta",
    "high_action_change",
    "nan_inf",
    "unsafe_policy_shift",
    "trust_region_reject",
    "soft_trust_region_reject",
}


def pure_margin_route_interpolation_alphas(
    *,
    route_actor_update: bool,
    configured_alphas: Any,
) -> Any:
    if not route_actor_update:
        return configured_alphas
    return (PURE_MARGIN_ROUTE_ALPHA075,)


def _to_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _reason_set(row: dict[str, Any]) -> set[str]:
    return {part.strip() for part in str(row.get("actor_update_skip_reasons", "")).split(";") if part.strip()}


def is_pure_high_logit_margin_skip(row: dict[str, Any]) -> bool:
    if _to_int(row.get("actor_update_skip_reason_high_logit_margin")) != 1:
        return False
    if any(_to_int(row.get(field)) for field in _NON_MARGIN_SKIP_FIELDS):
        return False
    reasons = _reason_set(row)
    if reasons and reasons != {"high_logit_margin"}:
        return False
    if any(reason in _BLOCKED_REASON_NAMES for reason in reasons if reason != "high_logit_margin"):
        return False
    return True


def is_mixed_high_logit_margin_skip(row: dict[str, Any]) -> bool:
    return bool(_to_int(row.get("actor_update_skip_reason_high_logit_margin")) == 1 and not is_pure_high_logit_margin_skip(row))


def build_pure_margin_route_decision(
    safety_decision: dict[str, Any],
    *,
    enable_pure_margin_bounded_route: bool = DEFAULT_ENABLE_PURE_MARGIN_BOUNDED_ROUTE,
    actor_batch_available: bool,
    freeze_actor_updates: bool,
) -> dict[str, Any]:
    pure = is_pure_high_logit_margin_skip(safety_decision)
    mixed = is_mixed_high_logit_margin_skip(safety_decision)
    route = bool(enable_pure_margin_bounded_route and pure and actor_batch_available and not freeze_actor_updates)
    return {
        "enable_pure_margin_bounded_route": bool(enable_pure_margin_bounded_route),
        "pure_margin_skip_detected_count": int(1 if pure else 0),
        "pure_margin_hard_veto_count": int(1 if pure and not route else 0),
        "pure_margin_routed_count": int(1 if route else 0),
        "mixed_reason_margin_skip_count": int(1 if mixed else 0),
        "pure_margin_source_skip_reasons": str(safety_decision.get("actor_update_skip_reasons", "")),
        "route_actor_update": bool(route),
    }


def classify_pure_margin_bounded_result(
    soft_result: dict[str, Any] | None,
    *,
    route_actor_update: bool,
) -> dict[str, int]:
    if not route_actor_update:
        return {
            "pure_margin_bounded_attempt_count": 0,
            "pure_margin_under_cap_applied_count": 0,
            "pure_margin_alpha075_applied_count": 0,
            "pure_margin_over_cap_skip_count": 0,
            "unchecked_traffic_aware_full_accept_count": 0,
        }
    result = dict(soft_result or {})
    action = str(result.get("final_action", ""))
    try:
        alpha = float(result.get("final_alpha", 0.0))
    except (TypeError, ValueError):
        alpha = 0.0
    alpha075_applied_actions = {
        "traffic_aware_bounded_interpolated_applied",
        "interpolated_applied",
    }
    under_cap_actions = {"traffic_aware_cap_checked_applied", "applied"}
    return {
        "pure_margin_bounded_attempt_count": 1,
        "pure_margin_under_cap_applied_count": int(action in under_cap_actions),
        "pure_margin_alpha075_applied_count": int(action in alpha075_applied_actions and abs(alpha - 0.75) < 1e-9),
        "pure_margin_over_cap_skip_count": int(action == "traffic_aware_bounded_skip_over_cap" or not bool(result.get("soft_trust_region_pass", False))),
        "unchecked_traffic_aware_full_accept_count": int(_to_int(result.get("traffic_aware_full_accept_count"))),
    }


def committed_unsafe_count_for_route(
    *,
    route_actor_update: bool,
    actor_update_committed: bool,
    final_movement_violates_cap: bool,
) -> int:
    return int(bool(actor_update_committed) and bool(final_movement_violates_cap))


def validate_pure_margin_route_contract(summary: dict[str, Any]) -> dict[str, Any]:
    failed: list[str] = []
    counts = summary.get("episode_count_per_group", {}) or {}
    if str(summary.get("initial_equivalence_passed")) != "yes":
        failed.append("initial_equivalence_passed")
    if str(summary.get("episode_range")) != "120..129":
        failed.append("episode_range")
    if int(counts.get("control", 0)) != 10 or int(counts.get("repair", 0)) != 10:
        failed.append("episode_count_per_group")
    if str(summary.get("route_lifecycle_consistent")) != "yes":
        failed.append("route_lifecycle_consistent")
    if int(summary.get("repair_pure_margin_routed", 0) or 0) <= 0:
        failed.append("repair_pure_margin_routed")
    if int(summary.get("mixed_reason_routed", 0) or 0) != 0:
        failed.append("mixed_reason_routed")
    if int(summary.get("committed_unsafe_policy_shift", 0) or 0) != 0:
        failed.append("committed_unsafe_policy_shift")
    if int(summary.get("unchecked_full_accept_count", 0) or 0) != 0:
        failed.append("unchecked_full_accept_count")
    if str(summary.get("state_bundle_strict_resume")) != "yes":
        failed.append("state_bundle_strict_resume")
    return {"passed": not failed, "failed_checks": failed}


__all__ = [
    "DEFAULT_ENABLE_PURE_MARGIN_BOUNDED_ROUTE",
    "PURE_MARGIN_ROUTE_ALPHA075",
    "PURE_MARGIN_ROUTE_SAFETY_FIELDS",
    "PURE_MARGIN_ROUTE_TRACE_FIELDS",
    "build_pure_margin_route_decision",
    "classify_pure_margin_bounded_result",
    "committed_unsafe_count_for_route",
    "is_mixed_high_logit_margin_skip",
    "is_pure_high_logit_margin_skip",
    "pure_margin_route_interpolation_alphas",
    "validate_pure_margin_route_contract",
]


# ===== original module: relation_variants.py =====
from typing import Dict, Tuple


@dataclass(frozen=True)
class RelationVariant:
    name: str
    assignment_mode: str
    demand_mode: str
    rc_mode: str
    reward_profile: str = "default"
    phase_execution: str = "v155_exact_selected_target"
    return_semantics: str = "per_tls_actor_decision_event_smdp_gae"
    effective_decision_event: bool = True
    observation_schema: str = "v156_core8_fp1"
    static_duration_is_hard_min_green: bool = False
    fresh_init: bool = True
    resume: bool = False

    def __post_init__(self) -> None:
        if self.assignment_mode not in {"relational", "global_pool"}:
            raise ValueError("invalid V169 assignment mode")
        if self.demand_mode not in {"live_demand", "role_only"}:
            raise ValueError("invalid V169 demand mode")
        if self.rc_mode not in {"current_relative", "independent"}:
            raise ValueError("invalid V169 RC mode")

    @property
    def modes(self) -> Tuple[str, str, str]:
        return self.assignment_mode, self.demand_mode, self.rc_mode


V169_VARIANTS: Dict[str, RelationVariant] = {
    "full": RelationVariant("full", "relational", "live_demand", "current_relative"),
    "wo_assignment": RelationVariant("wo_assignment", "global_pool", "live_demand", "current_relative"),
    "wo_demand": RelationVariant("wo_demand", "relational", "role_only", "current_relative"),
    "wo_rs": RelationVariant("wo_rs", "relational", "live_demand", "independent"),
    "wo_effective_event": RelationVariant(
        "wo_effective_event", "relational", "live_demand", "current_relative",
        return_semantics="ordinary_step_gae", effective_decision_event=False,
    ),
}


def validate_variant_contract_v169(value: RelationVariant) -> None:
    canonical = V169_VARIANTS.get(str(value.name))
    if canonical is None or canonical != value:
        raise ValueError("variant must be canonical V169")
    if value.reward_profile != "default":
        raise ValueError("V169 reward profile must stay unchanged")
    if value.phase_execution != "v155_exact_selected_target":
        raise ValueError("V169 phase execution must stay at V155 exact native semantics")
    if value.effective_decision_event:
        if value.return_semantics != "per_tls_actor_decision_event_smdp_gae":
            raise ValueError("V169 event variants require event-aligned return semantics")
    elif value.return_semantics != "ordinary_step_gae":
        raise ValueError("w/o-effective-event requires ordinary step GAE")
    if value.observation_schema != "v156_core8_fp1":
        raise ValueError("V169 observation schema must stay unchanged")
    if value.static_duration_is_hard_min_green:
        raise ValueError("static phase duration is not a hard min-green")
    if not value.fresh_init or value.resume:
        raise ValueError("V169 variants require fresh initialization")


__all__ = ["RelationVariant", "V169_VARIANTS", "validate_variant_contract_v169"]


# ===== original module: return_targets.py =====
DECISION_STEP_RETURN_MODES = ("immediate", "one_step_td")
ROLLOUT_RETURN_MODES = (
    "n_step", "gae", "monte_carlo", "one_step_td_rollout", "immediate_rollout"
)
RETURN_MODES = DECISION_STEP_RETURN_MODES + ROLLOUT_RETURN_MODES


def compute_return_targets(
    rewards,
    values,
    *,
    dones=None,
    next_values=None,
    return_mode: str = "n_step",
    gamma: float = 0.99,
    n_step: int = 5,
    gae_lambda: float = 0.95,
    bootstrap: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    normalized_mode = str(return_mode or "n_step").strip().lower()
    if normalized_mode not in RETURN_MODES:
        raise ValueError(f"Unsupported return_mode: {return_mode!r}")
    if normalized_mode in ROLLOUT_RETURN_MODES:
        return compute_rollout_return_targets(
            rewards,
            values,
            dones=dones,
            next_values=next_values,
            return_mode=normalized_mode,
            gamma=float(gamma),
            n_step=int(n_step),
            gae_lambda=float(gae_lambda),
            bootstrap=bool(bootstrap),
        )
    if normalized_mode == "one_step_td":
        return compute_decision_step_return_targets(
            rewards,
            values,
            dones=dones,
            next_values=next_values,
            return_mode=normalized_mode,
            gamma=float(gamma),
        )
    reward_tensor = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
    value_tensor = torch.as_tensor(values, dtype=torch.float32, device=reward_tensor.device).reshape(-1)
    if reward_tensor.shape != value_tensor.shape:
        raise ValueError(
            f"rewards and values must have the same flattened shape, got {tuple(reward_tensor.shape)} and {tuple(value_tensor.shape)}."
        )
    if dones is None:
        done_tensor = torch.zeros_like(reward_tensor, dtype=torch.bool)
        if reward_tensor.numel() > 0:
            done_tensor[-1] = True
    else:
        done_tensor = torch.as_tensor(dones, dtype=torch.bool, device=reward_tensor.device).reshape(-1)
    if done_tensor.shape != reward_tensor.shape:
        raise ValueError(
            f"dones must have the same flattened shape as rewards, got {tuple(done_tensor.shape)} and {tuple(reward_tensor.shape)}."
        )
    next_value_tensor = None
    if next_values is not None:
        next_value_tensor = torch.as_tensor(next_values, dtype=torch.float32, device=reward_tensor.device).reshape(-1)
        if next_value_tensor.shape != reward_tensor.shape:
            raise ValueError(
                f"next_values must have the same flattened shape as rewards, got {tuple(next_value_tensor.shape)} and {tuple(reward_tensor.shape)}."
            )

    nonfinite_input_count = int(
        (~torch.isfinite(reward_tensor)).sum().item()
        + (~torch.isfinite(value_tensor)).sum().item()
        + (0 if next_value_tensor is None else (~torch.isfinite(next_value_tensor)).sum().item())
    )
    reward_tensor = torch.nan_to_num(reward_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    value_tensor = torch.nan_to_num(value_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if next_value_tensor is not None:
        next_value_tensor = torch.nan_to_num(next_value_tensor, nan=0.0, posinf=0.0, neginf=0.0)

    if normalized_mode == "immediate":
        returns = reward_tensor.clone()
        bootstrap_values = torch.zeros_like(returns)
        bootstrap_used = torch.zeros_like(returns, dtype=torch.bool)
    elif normalized_mode == "gae":
        returns, bootstrap_values, bootstrap_used = _gae_returns(
            rewards=reward_tensor,
            values=value_tensor,
            dones=done_tensor,
            next_values=next_value_tensor,
            gamma=float(gamma),
            gae_lambda=float(gae_lambda),
            bootstrap=bool(bootstrap),
        )
    else:
        returns, bootstrap_values, bootstrap_used = _n_step_returns(
            rewards=reward_tensor,
            values=value_tensor,
            dones=done_tensor,
            gamma=float(gamma),
            n_step=int(n_step),
            bootstrap=bool(bootstrap),
        )
    returns = torch.nan_to_num(returns.float(), nan=0.0, posinf=0.0, neginf=0.0)
    diagnostics = _return_diagnostics(
        returns,
        return_mode=normalized_mode,
        gamma=float(gamma),
        n_step=int(n_step),
        gae_lambda=float(gae_lambda),
        bootstrap_values=bootstrap_values,
        bootstrap_used=bootstrap_used,
    )
    diagnostics["return_nonfinite_input_count"] = int(nonfinite_input_count)
    return returns, diagnostics


def compute_rollout_return_targets(
    rewards,
    values,
    *,
    dones=None,
    next_values=None,
    return_mode: str = "gae",
    gamma: float = 0.99,
    n_step: int = 5,
    gae_lambda: float = 0.95,
    bootstrap: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute rollout targets along time while keeping TLS agents separate.

    Inputs must be shaped [T, N], where T is rollout time and N is the number
    of controlled TLS agents. This is intentionally separate from the legacy
    per-decision helper so agents are never flattened into a fake time axis.
    """

    normalized_mode = str(return_mode or "gae").strip().lower()
    if normalized_mode not in ROLLOUT_RETURN_MODES:
        supported = ", ".join(ROLLOUT_RETURN_MODES)
        raise ValueError(
            f"return_mode={return_mode!r}: rollout targets support only: {supported}."
        )

    reward_tensor = torch.as_tensor(rewards, dtype=torch.float32)
    value_tensor = torch.as_tensor(values, dtype=torch.float32, device=reward_tensor.device)
    if reward_tensor.dim() != 2 or value_tensor.dim() != 2:
        raise ValueError(
            "rollout rewards and values must have shape [T, N], "
            f"got rewards={tuple(reward_tensor.shape)} and values={tuple(value_tensor.shape)}."
        )
    if reward_tensor.shape != value_tensor.shape:
        raise ValueError(
            f"rewards and values must have the same [T, N] shape, got {tuple(reward_tensor.shape)} and {tuple(value_tensor.shape)}."
        )
    if dones is None:
        done_tensor = torch.zeros_like(reward_tensor, dtype=torch.bool)
    else:
        done_tensor = torch.as_tensor(dones, dtype=torch.bool, device=reward_tensor.device)
        if done_tensor.dim() == 1:
            if int(done_tensor.shape[0]) != int(reward_tensor.shape[0]):
                raise ValueError(
                    f"1-D dones must have length T={int(reward_tensor.shape[0])}, got {tuple(done_tensor.shape)}."
                )
            done_tensor = done_tensor[:, None].expand_as(reward_tensor)
    if done_tensor.shape != reward_tensor.shape:
        raise ValueError(
            f"dones must have shape [T, N] or [T], got {tuple(done_tensor.shape)} for rewards={tuple(reward_tensor.shape)}."
        )

    next_value_tensor = None
    if next_values is not None:
        next_value_tensor = torch.as_tensor(next_values, dtype=torch.float32, device=reward_tensor.device).reshape(-1)
        if int(next_value_tensor.shape[0]) != int(reward_tensor.shape[1]):
            raise ValueError(
                f"next_values must have shape [N] with N={int(reward_tensor.shape[1])}, got {tuple(next_value_tensor.shape)}."
            )

    nonfinite_input_count = int(
        (~torch.isfinite(reward_tensor)).sum().item()
        + (~torch.isfinite(value_tensor)).sum().item()
        + (0 if next_value_tensor is None else (~torch.isfinite(next_value_tensor)).sum().item())
    )
    reward_tensor = torch.nan_to_num(reward_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    value_tensor = torch.nan_to_num(value_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if next_value_tensor is not None:
        next_value_tensor = torch.nan_to_num(next_value_tensor, nan=0.0, posinf=0.0, neginf=0.0)

    if normalized_mode == "immediate_rollout":
        returns = reward_tensor.clone()
        bootstrap_values = torch.zeros_like(reward_tensor)
        bootstrap_used = torch.zeros_like(done_tensor)
    elif normalized_mode == "one_step_td_rollout":
        if next_value_tensor is None:
            final_next_values = torch.zeros_like(value_tensor[-1])
        else:
            final_next_values = next_value_tensor
        next_values_by_step = torch.cat(
            [value_tensor[1:].detach(), final_next_values[None, :]], dim=0
        )
        bootstrap_used = (~done_tensor) & bool(bootstrap)
        bootstrap_values = torch.where(
            bootstrap_used, next_values_by_step, torch.zeros_like(next_values_by_step)
        )
        returns = reward_tensor + float(gamma) * bootstrap_values
    elif normalized_mode == "gae":
        returns, bootstrap_values, bootstrap_used = _gae_rollout_returns(
            rewards=reward_tensor,
            values=value_tensor,
            dones=done_tensor,
            next_values=next_value_tensor,
            gamma=float(gamma),
            gae_lambda=float(gae_lambda),
            bootstrap=bool(bootstrap),
        )
    elif normalized_mode == "n_step":
        returns, bootstrap_values, bootstrap_used = _n_step_rollout_returns(
            rewards=reward_tensor,
            values=value_tensor,
            dones=done_tensor,
            next_values=next_value_tensor,
            gamma=float(gamma),
            n_step=int(n_step),
            bootstrap=bool(bootstrap),
        )
    else:
        returns, bootstrap_values, bootstrap_used = _n_step_rollout_returns(
            rewards=reward_tensor,
            values=value_tensor,
            dones=done_tensor,
            next_values=None,
            gamma=float(gamma),
            n_step=int(reward_tensor.shape[0]),
            bootstrap=False,
        )

    returns = torch.nan_to_num(returns.float(), nan=0.0, posinf=0.0, neginf=0.0)
    diagnostics = _return_diagnostics(
        returns.reshape(-1),
        return_mode=normalized_mode,
        gamma=float(gamma),
        n_step=int(n_step),
        gae_lambda=float(gae_lambda),
        bootstrap_values=bootstrap_values.reshape(-1),
        bootstrap_used=bootstrap_used.reshape(-1),
    )
    advantages = returns - value_tensor
    diagnostics.update(
        {
            "rollout_time_steps": int(reward_tensor.shape[0]),
            "agent_count": int(reward_tensor.shape[1]),
            "return_nonfinite_input_count": int(nonfinite_input_count),
            "advantage_mean": _mean_float(advantages),
            "advantage_std": _std_float(advantages),
        }
    )
    return returns, diagnostics


def compute_decision_step_return_targets(
    rewards,
    values,
    *,
    dones=None,
    next_values=None,
    return_mode: str = "one_step_td",
    gamma: float = 0.99,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute per-decision multi-agent targets without treating agents as time.

    The current formal trainer updates after each SUMO decision step, so a reward
    vector has shape [N] for intersections at the same timestep. Rollout returns
    such as n-step or GAE require an explicit [T, N] buffer and must not flatten
    agents into a fake temporal sequence.
    """

    normalized_mode = str(return_mode or "one_step_td").strip().lower()
    if normalized_mode not in DECISION_STEP_RETURN_MODES:
        supported = ", ".join(DECISION_STEP_RETURN_MODES)
        raise ValueError(
            f"return_mode={return_mode!r}: rollout return modes require a rollout buffer with explicit [T, N] time axis; "
            f"per-decision multi-agent updates support only: {supported}."
        )

    reward_tensor = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
    value_tensor = torch.as_tensor(values, dtype=torch.float32, device=reward_tensor.device).reshape(-1)
    if reward_tensor.shape != value_tensor.shape:
        raise ValueError(
            f"rewards and values must have the same flattened shape, got {tuple(reward_tensor.shape)} and {tuple(value_tensor.shape)}."
        )
    if dones is None:
        done_tensor = torch.zeros_like(reward_tensor, dtype=torch.bool)
    else:
        done_tensor = torch.as_tensor(dones, dtype=torch.bool, device=reward_tensor.device).reshape(-1)
    if done_tensor.shape != reward_tensor.shape:
        raise ValueError(
            f"dones must have the same flattened shape as rewards, got {tuple(done_tensor.shape)} and {tuple(reward_tensor.shape)}."
        )

    next_values_available = next_values is not None
    if next_values_available:
        next_value_tensor = torch.as_tensor(next_values, dtype=torch.float32, device=reward_tensor.device).reshape(-1)
        if next_value_tensor.shape != reward_tensor.shape:
            raise ValueError(
                f"next_values must have the same flattened shape as rewards, got {tuple(next_value_tensor.shape)} and {tuple(reward_tensor.shape)}."
            )
    else:
        next_value_tensor = torch.zeros_like(reward_tensor)

    nonfinite_input_count = int(
        (~torch.isfinite(reward_tensor)).sum().item()
        + (~torch.isfinite(value_tensor)).sum().item()
        + (0 if not next_values_available else (~torch.isfinite(next_value_tensor)).sum().item())
    )
    reward_tensor = torch.nan_to_num(reward_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    value_tensor = torch.nan_to_num(value_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    next_value_tensor = torch.nan_to_num(next_value_tensor, nan=0.0, posinf=0.0, neginf=0.0)

    if normalized_mode == "immediate":
        returns = reward_tensor.clone()
        bootstrap_values = torch.zeros_like(returns)
        bootstrap_used = torch.zeros_like(done_tensor, dtype=torch.bool)
    else:
        nonterminal = (~done_tensor).float()
        bootstrap_values = next_value_tensor * nonterminal
        bootstrap_used = (~done_tensor) & bool(next_values_available)
        returns = reward_tensor + float(gamma) * bootstrap_values

    returns = torch.nan_to_num(returns.float(), nan=0.0, posinf=0.0, neginf=0.0)
    diagnostics = _return_diagnostics(
        returns,
        return_mode=normalized_mode,
        gamma=float(gamma),
        n_step=1,
        gae_lambda=0.0,
        bootstrap_values=bootstrap_values,
        bootstrap_used=bootstrap_used,
    )
    diagnostics.update(
        {
            "multi_agent_step_target": True,
            "agent_count": int(reward_tensor.numel()),
            "return_nonfinite_input_count": int(nonfinite_input_count),
        }
    )
    return returns, diagnostics


def compute_advantages(returns, values) -> tuple[torch.Tensor, dict[str, float]]:
    return_tensor = torch.as_tensor(returns, dtype=torch.float32).reshape(-1)
    value_tensor = torch.as_tensor(values, dtype=torch.float32, device=return_tensor.device).reshape(-1)
    if return_tensor.shape != value_tensor.shape:
        raise ValueError(
            f"returns and values must have the same flattened shape, got {tuple(return_tensor.shape)} and {tuple(value_tensor.shape)}."
        )
    advantage = torch.nan_to_num(return_tensor - value_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    return advantage, {
        "advantage_mean": _mean_float(advantage),
        "advantage_std": _std_float(advantage),
        "advantage_abs_mean": _mean_float(advantage.abs()),
    }


def _n_step_returns(
    *,
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    n_step: int,
    bootstrap: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = int(rewards.numel())
    returns = torch.zeros_like(rewards)
    bootstrap_values = torch.zeros_like(rewards)
    bootstrap_used = torch.zeros_like(dones, dtype=torch.bool)
    horizon = max(1, int(n_step))
    for start in range(count):
        total = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
        discount = 1.0
        terminated = False
        steps_taken = 0
        for offset in range(horizon):
            index = start + offset
            if index >= count:
                break
            total = total + float(discount) * rewards[index]
            steps_taken += 1
            if bool(dones[index].item()):
                terminated = True
                break
            discount *= float(gamma)
        bootstrap_index = start + steps_taken
        if bootstrap and not terminated and bootstrap_index < count:
            bootstrap_values[start] = values[bootstrap_index]
            bootstrap_used[start] = True
            total = total + float(discount) * values[bootstrap_index]
        returns[start] = total
    return returns, bootstrap_values, bootstrap_used


def _gae_returns(
    *,
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_values: torch.Tensor | None,
    gamma: float,
    gae_lambda: float,
    bootstrap: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = int(rewards.numel())
    returns = torch.zeros_like(rewards)
    advantages = torch.zeros_like(rewards)
    bootstrap_values = torch.zeros_like(rewards)
    bootstrap_used = torch.zeros_like(dones, dtype=torch.bool)
    running_advantage = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
    for index in range(count - 1, -1, -1):
        if bool(dones[index].item()):
            next_value = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
            next_nonterminal = 0.0
            running_advantage = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
        else:
            next_nonterminal = 1.0
            if index + 1 < count:
                next_value = values[index + 1]
            elif bootstrap and next_values is not None:
                next_value = next_values[index]
                bootstrap_values[index] = next_value
                bootstrap_used[index] = True
            else:
                next_value = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
        delta = rewards[index] + float(gamma) * next_value * next_nonterminal - values[index]
        running_advantage = delta + float(gamma) * float(gae_lambda) * next_nonterminal * running_advantage
        advantages[index] = running_advantage
        returns[index] = advantages[index] + values[index]
    return returns, bootstrap_values, bootstrap_used


def _n_step_rollout_returns(
    *,
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_values: torch.Tensor | None,
    gamma: float,
    n_step: int,
    bootstrap: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    time_steps, agent_count = int(rewards.shape[0]), int(rewards.shape[1])
    returns = torch.zeros_like(rewards)
    bootstrap_values = torch.zeros_like(rewards)
    bootstrap_used = torch.zeros_like(dones, dtype=torch.bool)
    horizon = max(1, int(n_step))
    for t in range(time_steps):
        for n in range(agent_count):
            total = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
            discount = 1.0
            terminated = False
            steps_taken = 0
            for offset in range(horizon):
                index = t + offset
                if index >= time_steps:
                    break
                total = total + float(discount) * rewards[index, n]
                steps_taken += 1
                if bool(dones[index, n].item()):
                    terminated = True
                    break
                discount *= float(gamma)
            bootstrap_index = t + steps_taken
            if bootstrap and not terminated:
                if bootstrap_index < time_steps:
                    bootstrap_values[t, n] = values[bootstrap_index, n]
                    bootstrap_used[t, n] = True
                    total = total + float(discount) * values[bootstrap_index, n]
                elif next_values is not None:
                    bootstrap_values[t, n] = next_values[n]
                    bootstrap_used[t, n] = True
                    total = total + float(discount) * next_values[n]
            returns[t, n] = total
    return returns, bootstrap_values, bootstrap_used


def _gae_rollout_returns(
    *,
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_values: torch.Tensor | None,
    gamma: float,
    gae_lambda: float,
    bootstrap: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    time_steps, agent_count = int(rewards.shape[0]), int(rewards.shape[1])
    returns = torch.zeros_like(rewards)
    advantages = torch.zeros_like(rewards)
    bootstrap_values = torch.zeros_like(rewards)
    bootstrap_used = torch.zeros_like(dones, dtype=torch.bool)
    running_advantage = torch.zeros(agent_count, dtype=rewards.dtype, device=rewards.device)
    for t in range(time_steps - 1, -1, -1):
        nonterminal = (~dones[t]).to(dtype=rewards.dtype)
        if t + 1 < time_steps:
            next_value = values[t + 1]
        elif bootstrap and next_values is not None:
            next_value = next_values
            bootstrap_values[t] = next_value * nonterminal
            bootstrap_used[t] = ~dones[t]
        else:
            next_value = torch.zeros(agent_count, dtype=rewards.dtype, device=rewards.device)
        delta = rewards[t] + float(gamma) * next_value * nonterminal - values[t]
        running_advantage = (
            delta
            + float(gamma) * float(gae_lambda) * nonterminal * running_advantage
        )
        running_advantage = running_advantage * nonterminal + delta * (1.0 - nonterminal)
        advantages[t] = running_advantage
        returns[t] = advantages[t] + values[t]
    return returns, bootstrap_values, bootstrap_used


def _return_diagnostics(
    returns: torch.Tensor,
    *,
    return_mode: str,
    gamma: float,
    n_step: int,
    gae_lambda: float,
    bootstrap_values: torch.Tensor,
    bootstrap_used: torch.Tensor,
) -> dict[str, Any]:
    used_values = bootstrap_values[bootstrap_used]
    return {
        "return_mode": str(return_mode),
        "gamma": float(gamma),
        "n_step": int(n_step),
        "gae_lambda": float(gae_lambda),
        "return_mean": _mean_float(returns),
        "return_std": _std_float(returns),
        "return_min": _min_float(returns),
        "return_max": _max_float(returns),
        "bootstrap_value_mean": _mean_float(used_values),
        "bootstrap_used_rate": float(bootstrap_used.float().mean().item()) if bootstrap_used.numel() else 0.0,
    }


def _finite(values: torch.Tensor) -> torch.Tensor:
    flat = values.detach().float().reshape(-1)
    return flat[torch.isfinite(flat)]


def _mean_float(values: torch.Tensor) -> float:
    finite = _finite(values)
    return 0.0 if finite.numel() == 0 else float(finite.mean().item())


def _std_float(values: torch.Tensor) -> float:
    finite = _finite(values)
    return 0.0 if finite.numel() <= 1 else float(finite.std(unbiased=False).item())


def _min_float(values: torch.Tensor) -> float:
    finite = _finite(values)
    return 0.0 if finite.numel() == 0 else float(finite.min().item())


def _max_float(values: torch.Tensor) -> float:
    finite = _finite(values)
    return 0.0 if finite.numel() == 0 else float(finite.max().item())


# ===== original module: semantic_update_guard.py =====
SEMANTIC_UPDATE_GUARD_VERSION_OFF = "off"
SEMANTIC_UPDATE_GUARD_VERSION_V1 = "traffic_semantic_update_guard_v1"
SEMANTIC_UPDATE_GUARD_VERSIONS = (
    SEMANTIC_UPDATE_GUARD_VERSION_OFF,
    SEMANTIC_UPDATE_GUARD_VERSION_V1,
)
SEMANTIC_UPDATE_GUARD_MODE_OFF = "off"
SEMANTIC_UPDATE_GUARD_MODE_ACTIVE = "active"
SEMANTIC_UPDATE_GUARD_MODES = (
    SEMANTIC_UPDATE_GUARD_MODE_OFF,
    SEMANTIC_UPDATE_GUARD_MODE_ACTIVE,
)
SEMANTIC_UPDATE_GUARD_SCALE_DOWN_ALPHAS = (0.5, 0.25)

SEMANTIC_UPDATE_GUARD_CORR_FIELDS = (
    "corr_logit_q_served_queue_share",
    "corr_logit_q_served_wait_share",
    "corr_logit_q_unserved_active_queue_share",
    "corr_logit_q_unserved_wait_share",
    "corr_logit_served_need_share",
    "corr_logit_served_need_mean",
    "corr_logit_unserved_need_max",
)
SEMANTIC_UPDATE_GUARD_GAP_FIELDS = (
    "selected_vs_best_queue_wait_gap",
    "selected_vs_best_served_need_gap",
)
SEMANTIC_UPDATE_GUARD_CSV_FIELDS = (
    "semantic_update_guard_version",
    "semantic_update_guard_mode",
    "semantic_guard_triggered",
    "semantic_guard_reason",
    "semantic_guard_action",
    "actor_update_accepted",
    "actor_update_scaled",
    "actor_update_skipped",
    "actor_update_rollback",
    "semantic_guard_scale_alpha",
    "corr_before",
    "corr_after",
    "selected_vs_best_gap_before",
    "selected_vs_best_gap_after",
    "candidate_logits_top2_margin",
    "semantic_guard_greedy_sample_match_rate",
    *tuple(f"{field}_before" for field in SEMANTIC_UPDATE_GUARD_CORR_FIELDS),
    *tuple(f"{field}_after" for field in SEMANTIC_UPDATE_GUARD_CORR_FIELDS),
    *tuple(f"{field}_before" for field in SEMANTIC_UPDATE_GUARD_GAP_FIELDS),
    *tuple(f"{field}_after" for field in SEMANTIC_UPDATE_GUARD_GAP_FIELDS),
)


def normalize_semantic_update_guard_version(value: str | None) -> str:
    normalized = str(value or SEMANTIC_UPDATE_GUARD_VERSION_OFF).strip().lower()
    if normalized in {"", "none", "disabled", "false", "0"}:
        normalized = SEMANTIC_UPDATE_GUARD_VERSION_OFF
    if normalized not in SEMANTIC_UPDATE_GUARD_VERSIONS:
        raise ValueError(
            "Unsupported semantic_update_guard_version "
            f"{value!r}; expected one of {SEMANTIC_UPDATE_GUARD_VERSIONS}."
        )
    return normalized


def normalize_semantic_update_guard_mode(value: str | None) -> str:
    normalized = str(value or SEMANTIC_UPDATE_GUARD_MODE_OFF).strip().lower()
    if normalized in {"", "none", "disabled", "false", "0"}:
        normalized = SEMANTIC_UPDATE_GUARD_MODE_OFF
    if normalized not in SEMANTIC_UPDATE_GUARD_MODES:
        raise ValueError(
            "Unsupported semantic_update_guard_mode "
            f"{value!r}; expected one of {SEMANTIC_UPDATE_GUARD_MODES}."
        )
    return normalized


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _zeros_like_candidates(reference: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(reference, dtype=torch.float32)


def _candidate_feature(cand_feat: torch.Tensor | None, index: int, reference: torch.Tensor) -> torch.Tensor:
    if not isinstance(cand_feat, torch.Tensor) or cand_feat.ndim < 3 or cand_feat.shape[-1] <= int(index):
        return _zeros_like_candidates(reference)
    return cand_feat[..., int(index)].detach().to(device=reference.device, dtype=torch.float32)


def _movement_need_signals(
    *,
    movement_tokens: torch.Tensor | None,
    movement_token_mask: torch.Tensor | None,
    candidate_movement_mask: torch.Tensor | None,
    candidate_reference: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if not (
        isinstance(movement_tokens, torch.Tensor)
        and isinstance(candidate_movement_mask, torch.Tensor)
        and movement_tokens.ndim == 3
        and candidate_movement_mask.ndim == 3
        and movement_tokens.shape[-1] >= 4
    ):
        return None, None, None
    device = candidate_reference.device
    tokens = movement_tokens.detach().to(device=device, dtype=torch.float32)
    cand_mov = candidate_movement_mask.detach().to(device=device, dtype=torch.bool)
    if movement_token_mask is None:
        token_mask = torch.ones(tokens.shape[:2], device=device, dtype=torch.bool)
    else:
        token_mask = movement_token_mask.detach().to(device=device, dtype=torch.bool)
    need = torch.clamp(
        0.35 * tokens[..., 0]
        + 0.30 * tokens[..., 1]
        + 0.15 * tokens[..., 2]
        + 0.20 * tokens[..., 3],
        min=0.0,
        max=1.0,
    )
    served_mask = cand_mov & token_mask[:, None, :]
    served_need_sum = (need[:, None, :] * served_mask.to(dtype=torch.float32)).sum(dim=-1)
    served_count = served_mask.to(dtype=torch.float32).sum(dim=-1).clamp_min(1.0)
    served_need_mean = served_need_sum / served_count
    total_need = (need * token_mask.to(dtype=torch.float32)).sum(dim=-1).clamp_min(1.0e-6)
    served_need_share = torch.clamp(served_need_sum / total_need[:, None], min=0.0, max=1.0)
    unserved_mask = (~cand_mov) & token_mask[:, None, :]
    unserved_values = need[:, None, :].masked_fill(~unserved_mask, -float("inf"))
    unserved_need_max = unserved_values.max(dim=-1).values
    unserved_need_max = torch.where(
        torch.isfinite(unserved_need_max),
        unserved_need_max,
        torch.zeros_like(unserved_need_max),
    )
    return served_need_share, served_need_mean, unserved_need_max


def _safe_corr(logits: torch.Tensor, signal: torch.Tensor, mask: torch.Tensor) -> float:
    valid = mask & torch.isfinite(logits) & torch.isfinite(signal)
    if int(valid.sum().detach().cpu().item()) < 2:
        return 0.0
    x = logits[valid].detach().float()
    y = signal[valid].detach().float()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt(torch.clamp((x * x).sum() * (y * y).sum(), min=1.0e-12))
    if float(denom.detach().cpu().item()) <= 1.0e-9:
        return 0.0
    value = float(((x * y).sum() / denom).detach().cpu().item())
    return value if math.isfinite(value) else 0.0


def _masked_top2_margin(logits: torch.Tensor, mask: torch.Tensor) -> float:
    valid_counts = mask.sum(dim=1)
    rows = valid_counts >= 2
    if int(rows.sum().detach().cpu().item()) == 0:
        return 0.0
    masked = logits.detach().float().masked_fill(~mask, -1.0e9)
    top2 = torch.topk(masked[rows], k=2, dim=1).values
    return _as_float((top2[:, 0] - top2[:, 1]).mean().detach().cpu().item())


def _selected_vs_best_gap(
    signal: torch.Tensor,
    mask: torch.Tensor,
    selected_action_idx: torch.Tensor | None,
) -> float:
    if selected_action_idx is None:
        return 0.0
    if signal.ndim != 2 or mask.ndim != 2:
        return 0.0
    selected = selected_action_idx.detach().to(device=signal.device, dtype=torch.long).reshape(-1)
    if selected.numel() != signal.shape[0]:
        return 0.0
    row_idx = torch.arange(signal.shape[0], device=signal.device)
    selected = selected.clamp(min=0, max=max(0, signal.shape[1] - 1))
    selected_valid = mask[row_idx, selected]
    if int(selected_valid.sum().detach().cpu().item()) == 0:
        return 0.0
    best = signal.detach().float().masked_fill(~mask, -1.0e9).max(dim=1).values
    chosen = signal[row_idx, selected].detach().float()
    gap = (best - chosen)[selected_valid]
    return _as_float(gap.mean().detach().cpu().item())


def _greedy_match_rate(
    post_logits: torch.Tensor,
    mask: torch.Tensor,
    selected_action_idx: torch.Tensor | None,
) -> float:
    if selected_action_idx is None:
        return 0.0
    selected = selected_action_idx.detach().to(device=post_logits.device, dtype=torch.long).reshape(-1)
    if selected.numel() != post_logits.shape[0]:
        return 0.0
    greedy = post_logits.detach().float().masked_fill(~mask, -1.0e9).argmax(dim=1)
    row_idx = torch.arange(post_logits.shape[0], device=post_logits.device)
    selected = selected.clamp(min=0, max=max(0, post_logits.shape[1] - 1))
    valid = mask[row_idx, selected]
    if int(valid.sum().detach().cpu().item()) == 0:
        return 0.0
    return _as_float((greedy[valid] == selected[valid]).float().mean().detach().cpu().item())


def _semantic_signals(
    *,
    cand_feat: torch.Tensor | None,
    logits_reference: torch.Tensor,
    movement_tokens: torch.Tensor | None,
    movement_token_mask: torch.Tensor | None,
    candidate_movement_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    served_queue = _candidate_feature(cand_feat, 0, logits_reference)
    served_wait = _candidate_feature(cand_feat, 1, logits_reference)
    unserved_queue = _candidate_feature(cand_feat, 2, logits_reference)
    unserved_wait = _candidate_feature(cand_feat, 3, logits_reference)
    served_need_share, served_need_mean, unserved_need_max = _movement_need_signals(
        movement_tokens=movement_tokens,
        movement_token_mask=movement_token_mask,
        candidate_movement_mask=candidate_movement_mask,
        candidate_reference=logits_reference,
    )
    if served_need_share is None:
        served_need_share = torch.clamp(0.5 * (served_queue + served_wait), min=0.0, max=1.0)
    if served_need_mean is None:
        served_need_mean = served_need_share
    if unserved_need_max is None:
        unserved_need_max = torch.clamp(0.5 * (unserved_queue + unserved_wait), min=0.0, max=1.0)
    return {
        "corr_logit_q_served_queue_share": served_queue,
        "corr_logit_q_served_wait_share": served_wait,
        "corr_logit_q_unserved_active_queue_share": unserved_queue,
        "corr_logit_q_unserved_wait_share": unserved_wait,
        "corr_logit_served_need_share": served_need_share,
        "corr_logit_served_need_mean": served_need_mean,
        "corr_logit_unserved_need_max": unserved_need_max,
        "queue_wait_need": served_queue + served_wait,
        "served_need": served_need_mean,
    }


def _jsonable_float_dict(values: dict[str, Any]) -> dict[str, float]:
    return {str(key): round(_as_float(value), 8) for key, value in values.items()}


def _base_decision(*, version: str, mode: str) -> dict[str, Any]:
    return {
        "semantic_update_guard_version": version,
        "semantic_update_guard_mode": mode,
        "semantic_guard_triggered": False,
        "semantic_guard_reason": "disabled"
        if version == SEMANTIC_UPDATE_GUARD_VERSION_OFF or mode == SEMANTIC_UPDATE_GUARD_MODE_OFF
        else "",
        "semantic_guard_action": "none",
        "actor_update_accepted": True,
        "actor_update_scaled": 0,
        "actor_update_skipped": 0,
        "actor_update_rollback": 0,
        "semantic_guard_scale_alpha": 1.0,
        "critic_update_should_continue": True,
        "corr_before": {field: 0.0 for field in SEMANTIC_UPDATE_GUARD_CORR_FIELDS},
        "corr_after": {field: 0.0 for field in SEMANTIC_UPDATE_GUARD_CORR_FIELDS},
        "selected_vs_best_gap_before": {field: 0.0 for field in SEMANTIC_UPDATE_GUARD_GAP_FIELDS},
        "selected_vs_best_gap_after": {field: 0.0 for field in SEMANTIC_UPDATE_GUARD_GAP_FIELDS},
        "candidate_logits_top2_margin": 0.0,
        "greedy_sample_match_rate": 0.0,
    }


def with_semantic_guard_outcome(
    decision: dict[str, Any],
    *,
    action: str,
    accepted: bool,
    scaled: int = 0,
    skipped: int = 0,
    rollback: int = 0,
    scale_alpha: float = 1.0,
) -> dict[str, Any]:
    result = dict(decision)
    result.update(
        {
            "semantic_guard_action": str(action),
            "actor_update_accepted": bool(accepted),
            "actor_update_scaled": int(scaled),
            "actor_update_skipped": int(skipped),
            "actor_update_rollback": int(rollback),
            "semantic_guard_scale_alpha": float(scale_alpha),
            "critic_update_should_continue": True,
        }
    )
    return result


def evaluate_semantic_update_guard(
    *,
    pre_logits: torch.Tensor,
    post_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    cand_feat: torch.Tensor | None = None,
    movement_tokens: torch.Tensor | None = None,
    movement_token_mask: torch.Tensor | None = None,
    candidate_movement_mask: torch.Tensor | None = None,
    selected_action_idx: torch.Tensor | None = None,
    version: str | None = SEMANTIC_UPDATE_GUARD_VERSION_OFF,
    mode: str | None = SEMANTIC_UPDATE_GUARD_MODE_OFF,
    min_corr_drop: float = 0.75,
    min_selected_gap_abs: float = 0.50,
) -> dict[str, Any]:
    normalized_version = normalize_semantic_update_guard_version(version)
    normalized_mode = normalize_semantic_update_guard_mode(mode)
    decision = _base_decision(version=normalized_version, mode=normalized_mode)
    if normalized_version == SEMANTIC_UPDATE_GUARD_VERSION_OFF or normalized_mode == SEMANTIC_UPDATE_GUARD_MODE_OFF:
        return decision
    mask = cand_mask.detach().to(device=post_logits.device, dtype=torch.bool)
    pre = pre_logits.detach().to(device=post_logits.device, dtype=torch.float32)
    post = post_logits.detach().to(dtype=torch.float32)
    signals = _semantic_signals(
        cand_feat=cand_feat,
        logits_reference=post,
        movement_tokens=movement_tokens,
        movement_token_mask=movement_token_mask,
        candidate_movement_mask=candidate_movement_mask,
    )
    corr_before = {field: _safe_corr(pre, signals[field], mask) for field in SEMANTIC_UPDATE_GUARD_CORR_FIELDS}
    corr_after = {field: _safe_corr(post, signals[field], mask) for field in SEMANTIC_UPDATE_GUARD_CORR_FIELDS}
    gap_before = {
        "selected_vs_best_queue_wait_gap": _selected_vs_best_gap(signals["queue_wait_need"], mask, selected_action_idx),
        "selected_vs_best_served_need_gap": _selected_vs_best_gap(signals["served_need"], mask, selected_action_idx),
    }
    gap_after = dict(gap_before)
    top2_margin = _masked_top2_margin(post, mask)
    greedy_match = _greedy_match_rate(post, mask, selected_action_idx)
    reasons: list[str] = []
    for field in (
        "corr_logit_q_served_queue_share",
        "corr_logit_q_served_wait_share",
        "corr_logit_served_need_share",
        "corr_logit_served_need_mean",
    ):
        if (
            corr_before[field] > 0.0
            and corr_after[field] < 0.0
            and (corr_before[field] - corr_after[field]) >= float(min_corr_drop)
        ):
            reasons.append(f"corr_drop:{field}")
    for field in SEMANTIC_UPDATE_GUARD_GAP_FIELDS:
        if gap_after[field] >= float(min_selected_gap_abs):
            reasons.append(f"selected_gap:{field}")
    triggered = bool(reasons)
    decision.update(
        {
            "semantic_guard_triggered": triggered,
            "semantic_guard_reason": ";".join(reasons),
            "semantic_guard_action": "actor_update_scale_down" if triggered else "none",
            "actor_update_accepted": not triggered,
            "actor_update_scaled": 1 if triggered else 0,
            "actor_update_skipped": 0,
            "actor_update_rollback": 0,
            "corr_before": _jsonable_float_dict(corr_before),
            "corr_after": _jsonable_float_dict(corr_after),
            "selected_vs_best_gap_before": _jsonable_float_dict(gap_before),
            "selected_vs_best_gap_after": _jsonable_float_dict(gap_after),
            "candidate_logits_top2_margin": round(_as_float(top2_margin), 8),
            "greedy_sample_match_rate": round(_as_float(greedy_match), 8),
        }
    )
    return decision


def _coerce_float_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return dict(parsed)
    return {}


def semantic_guard_csv_diagnostics(decision: dict[str, Any] | None) -> dict[str, Any]:
    source = dict(
        decision
        or _base_decision(version=SEMANTIC_UPDATE_GUARD_VERSION_OFF, mode=SEMANTIC_UPDATE_GUARD_MODE_OFF)
    )
    corr_before = _coerce_float_mapping(source.get("corr_before", {}))
    corr_after = _coerce_float_mapping(source.get("corr_after", {}))
    gap_before = _coerce_float_mapping(source.get("selected_vs_best_gap_before", {}))
    gap_after = _coerce_float_mapping(source.get("selected_vs_best_gap_after", {}))
    row: dict[str, Any] = {
        "semantic_update_guard_version": str(source.get("semantic_update_guard_version", SEMANTIC_UPDATE_GUARD_VERSION_OFF)),
        "semantic_update_guard_mode": str(source.get("semantic_update_guard_mode", SEMANTIC_UPDATE_GUARD_MODE_OFF)),
        "semantic_guard_triggered": bool(source.get("semantic_guard_triggered", False)),
        "semantic_guard_reason": str(source.get("semantic_guard_reason", "")),
        "semantic_guard_action": str(source.get("semantic_guard_action", "none")),
        "actor_update_accepted": bool(source.get("actor_update_accepted", True)),
        "actor_update_scaled": int(source.get("actor_update_scaled", 0) or 0),
        "actor_update_skipped": int(source.get("actor_update_skipped", 0) or 0),
        "actor_update_rollback": int(source.get("actor_update_rollback", 0) or 0),
        "semantic_guard_scale_alpha": _as_float(source.get("semantic_guard_scale_alpha", 1.0), 1.0),
        "corr_before": json.dumps(_jsonable_float_dict(corr_before), sort_keys=True),
        "corr_after": json.dumps(_jsonable_float_dict(corr_after), sort_keys=True),
        "selected_vs_best_gap_before": json.dumps(_jsonable_float_dict(gap_before), sort_keys=True),
        "selected_vs_best_gap_after": json.dumps(_jsonable_float_dict(gap_after), sort_keys=True),
        "candidate_logits_top2_margin": _as_float(source.get("candidate_logits_top2_margin", 0.0)),
        "semantic_guard_greedy_sample_match_rate": _as_float(source.get("greedy_sample_match_rate", 0.0)),
    }
    for field in SEMANTIC_UPDATE_GUARD_CORR_FIELDS:
        row[f"{field}_before"] = _as_float(corr_before.get(field, 0.0))
        row[f"{field}_after"] = _as_float(corr_after.get(field, 0.0))
    for field in SEMANTIC_UPDATE_GUARD_GAP_FIELDS:
        row[f"{field}_before"] = _as_float(gap_before.get(field, 0.0))
        row[f"{field}_after"] = _as_float(gap_after.get(field, 0.0))
    return row


# ===== original module: training_semantics.py =====
V105_CONTROL_VARIANT = "v105_role_decomposed_control"
V105_TREATMENT_VARIANT = "v105_cardinality_calibrated_unified_role_utility"
V167_RELATION_VARIANT = "v167_relation_decomposition"
V169_RELATION_VARIANT = "v169_relation_functional_decomposition"
V105_PAIR_VARIANTS = frozenset(
    {V105_CONTROL_VARIANT, V105_TREATMENT_VARIANT}
)


@dataclass(frozen=True)
class V105TrainingSemantics:
    variant: str
    paired_role: str
    actor_arch: str
    policy_update_mode: str = "vanilla_pg"
    critic_arch: str = "standalone_state_value_critic_v105"
    actor_decision_event: bool = True
    unified_actor_eligibility: bool = True
    decoupled_actor_value_update: bool = True
    clean_actor_decision_event_mask: bool = True
    policy_advantage_source: str = "state_value_residual_v95_eligibility_event"
    reward_profile: str = "downstream_network_efficiency_v96_explicit_nonduplicated"
    learning_action_source: str = "guarded_executed_only"
    bypass_joint_q_diagnostic: bool = True
    requires_behavior_policy_probabilities: bool = False
    single_utility_head: bool = True
    new_observation_variables: bool = False


_CONTROL = V105TrainingSemantics(
    variant=V105_CONTROL_VARIANT,
    paired_role="control",
    actor_arch="role_decomposed_control_actor_v105",
)
_TREATMENT = V105TrainingSemantics(
    variant=V105_TREATMENT_VARIANT,
    paired_role="treatment",
    actor_arch="cardinality_calibrated_unified_role_utility_v105",
)
_V169_RELATION = V105TrainingSemantics(
    variant=V169_RELATION_VARIANT,
    paired_role="treatment",
    actor_arch="relation_functional_actor_v169",
    policy_update_mode="ppo_clip",
    critic_arch="standalone_state_value_critic_v105",
    policy_advantage_source="state_value_residual_v95_eligibility_event",
)
_V167_RELATION = V105TrainingSemantics(
    variant=V167_RELATION_VARIANT,
    paired_role="treatment",
    actor_arch="relation_decomposition_actor_v167",
    policy_update_mode="ppo_clip",
    critic_arch="standalone_state_value_critic_v105",
    policy_advantage_source="state_value_residual_v95_eligibility_event",
)
_BY_VARIANT = {
    _CONTROL.variant: _CONTROL,
    _TREATMENT.variant: _TREATMENT,
    _V167_RELATION.variant: _V167_RELATION,
    _V169_RELATION.variant: _V169_RELATION,
}


def resolve_v105_training_semantics(
    candidate_structure_variant: str | None,
) -> V105TrainingSemantics | None:
    return _BY_VARIANT.get(str(candidate_structure_variant or "").strip().lower())


def is_v105_pair_variant(candidate_structure_variant: str | None) -> bool:
    return resolve_v105_training_semantics(candidate_structure_variant) is not None


__all__ = [
    "V105_CONTROL_VARIANT",
    "V105_TREATMENT_VARIANT",
    "V167_RELATION_VARIANT",
    "V169_RELATION_VARIANT",
    "V105_PAIR_VARIANTS",
    "V105TrainingSemantics",
    "resolve_v105_training_semantics",
    "is_v105_pair_variant",
]



# ===== original module: update_safety.py =====
ACTOR_UPDATE_SAFETY_PROFILE_STRICT_CURRENT = "strict_current"
ACTOR_UPDATE_SAFETY_PROFILE_LATE_MARGIN_SOFT = "late_margin_soft"
ACTOR_UPDATE_SAFETY_PROFILES = (
    ACTOR_UPDATE_SAFETY_PROFILE_STRICT_CURRENT,
    ACTOR_UPDATE_SAFETY_PROFILE_LATE_MARGIN_SOFT,
)
DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE = ACTOR_UPDATE_SAFETY_PROFILE_STRICT_CURRENT
DEFAULT_LATE_MARGIN_SOFT_START_EPISODE = 20
DEFAULT_LATE_MARGIN_ACTOR_LOSS_SCALE = 0.5
DEFAULT_LATE_LOGIT_MARGIN_THRESHOLD_MULTIPLIER = 1.25


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _has_nan_inf(payload: dict[str, Any] | None) -> bool:
    for value in dict(payload or {}).values():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            try:
                if not math.isfinite(float(value)):
                    return True
            except (TypeError, ValueError):
                return True
    return False


def normalize_actor_update_safety_profile(value: Any) -> str:
    normalized = str(value or DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE).strip().lower()
    if normalized not in ACTOR_UPDATE_SAFETY_PROFILES:
        supported = ", ".join(ACTOR_UPDATE_SAFETY_PROFILES)
        raise ValueError(
            f"Unsupported actor_update_safety_profile={value!r}. Supported: {supported}."
        )
    return normalized


def _threshold_label(name: str, value: float | None) -> str:
    if value is None:
        return f"{name}<=disabled"
    return f"{name}<={float(value)}"


def resolve_actor_update_safety_profile(
    *,
    enable_update_safety: bool = True,
    actor_update_safety_profile: str = DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE,
    current_episode: int | None = None,
    max_top2_logit_margin_mean: float = 5.0,
    max_mean_abs_logit_delta: float | None = None,
    max_top1_action_change_rate: float | None = None,
    late_margin_soft_start_episode: int = DEFAULT_LATE_MARGIN_SOFT_START_EPISODE,
    late_margin_actor_loss_scale: float = DEFAULT_LATE_MARGIN_ACTOR_LOSS_SCALE,
    late_logit_margin_threshold_multiplier: float = DEFAULT_LATE_LOGIT_MARGIN_THRESHOLD_MULTIPLIER,
) -> dict[str, Any]:
    profile = normalize_actor_update_safety_profile(actor_update_safety_profile)
    start_episode = max(0, int(late_margin_soft_start_episode))
    episode_value = -1 if current_episode is None else int(current_episode)
    threshold_multiplier = float(late_logit_margin_threshold_multiplier)
    actor_loss_scale = float(late_margin_actor_loss_scale)
    if not math.isfinite(threshold_multiplier) or threshold_multiplier < 1.0:
        raise ValueError(
            "late_logit_margin_threshold_multiplier must be finite and >= 1.0."
        )
    if not math.isfinite(actor_loss_scale) or actor_loss_scale <= 0.0 or actor_loss_scale > 1.0:
        raise ValueError("late_margin_actor_loss_scale must be finite and in (0, 1].")

    late_margin_soft_active = bool(
        bool(enable_update_safety)
        and profile == ACTOR_UPDATE_SAFETY_PROFILE_LATE_MARGIN_SOFT
        and episode_value >= start_episode
    )
    base_margin_threshold = float(max_top2_logit_margin_mean)
    effective_margin_threshold = (
        base_margin_threshold * threshold_multiplier
        if late_margin_soft_active
        else base_margin_threshold
    )
    effective_actor_loss_scale = actor_loss_scale if late_margin_soft_active else 1.0
    unsafe_threshold_label = ";".join(
        (
            _threshold_label("mean_abs_logit_delta", max_mean_abs_logit_delta),
            _threshold_label("top1_action_change_rate", max_top1_action_change_rate),
        )
    )
    return {
        "actor_update_safety_profile": profile,
        "late_margin_soft_active": bool(late_margin_soft_active),
        "late_margin_soft_start_episode": int(start_episode),
        "late_logit_margin_threshold_multiplier": float(threshold_multiplier),
        "actor_loss_scale_applied": float(effective_actor_loss_scale),
        "high_logit_margin_threshold_effective": float(effective_margin_threshold),
        "mean_abs_logit_delta_threshold_effective": (
            "" if max_mean_abs_logit_delta is None else float(max_mean_abs_logit_delta)
        ),
        "top1_action_change_rate_threshold_effective": (
            "" if max_top1_action_change_rate is None else float(max_top1_action_change_rate)
        ),
        "unsafe_policy_shift_threshold_effective": unsafe_threshold_label,
    }


def evaluate_update_safety(
    *,
    enable_update_safety: bool = False,
    update_summary: dict[str, Any] | None = None,
    return_diagnostics: dict[str, Any] | None = None,
    post_update_diagnostics: dict[str, Any] | None = None,
    min_actor_loss_valid_rate: float = 0.25,
    min_actor_loss_valid_count: int | None = None,
    max_advantage_std: float = 50.0,
    max_return_std: float | None = None,
    max_critic_loss_for_actor_update: float = 150.0,
    max_top2_logit_margin_mean: float = 5.0,
    max_mean_abs_logit_delta: float | None = None,
    max_top1_action_change_rate: float | None = None,
    skip_actor_update_on_unsafe_rollout: bool = True,
    critic_update_on_unsafe_rollout: bool = True,
    actor_update_safety_profile: str = DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE,
    current_episode: int | None = None,
    late_margin_soft_start_episode: int = DEFAULT_LATE_MARGIN_SOFT_START_EPISODE,
    late_margin_actor_loss_scale: float = DEFAULT_LATE_MARGIN_ACTOR_LOSS_SCALE,
    late_logit_margin_threshold_multiplier: float = DEFAULT_LATE_LOGIT_MARGIN_THRESHOLD_MULTIPLIER,
) -> dict[str, Any]:
    update_summary = dict(update_summary or {})
    return_diagnostics = dict(return_diagnostics or {})
    post_update_diagnostics = dict(post_update_diagnostics or {})
    profile_diagnostics = resolve_actor_update_safety_profile(
        enable_update_safety=bool(enable_update_safety),
        actor_update_safety_profile=actor_update_safety_profile,
        current_episode=current_episode,
        max_top2_logit_margin_mean=float(max_top2_logit_margin_mean),
        max_mean_abs_logit_delta=max_mean_abs_logit_delta,
        max_top1_action_change_rate=max_top1_action_change_rate,
        late_margin_soft_start_episode=int(late_margin_soft_start_episode),
        late_margin_actor_loss_scale=float(late_margin_actor_loss_scale),
        late_logit_margin_threshold_multiplier=float(late_logit_margin_threshold_multiplier),
    )
    reason_low_valid = 0
    reason_low_valid_count = 0
    reason_high_advantage = 0
    reason_high_return = 0
    reason_high_critic = 0
    reason_high_margin = 0
    reason_high_logit_delta = 0
    reason_high_action_change = 0
    reason_nan_inf = 0

    if bool(enable_update_safety):
        valid_rate = _finite_float(update_summary.get("actor_loss_valid_rate"))
        if valid_rate is not None and valid_rate < float(min_actor_loss_valid_rate):
            reason_low_valid = 1
        if min_actor_loss_valid_count is not None:
            valid_count = _finite_float(update_summary.get("actor_loss_valid_count"))
            if valid_count is not None and valid_count < int(min_actor_loss_valid_count):
                reason_low_valid_count = 1
        advantage_std = _finite_float(
            return_diagnostics.get("advantage_std", update_summary.get("advantage_std"))
        )
        if advantage_std is not None and advantage_std > float(max_advantage_std):
            reason_high_advantage = 1
        return_std = _finite_float(return_diagnostics.get("return_std"))
        if max_return_std is not None and return_std is not None and return_std > float(max_return_std):
            reason_high_return = 1
        critic_loss = _finite_float(update_summary.get("critic_loss"))
        if critic_loss is not None and critic_loss > float(max_critic_loss_for_actor_update):
            reason_high_critic = 1
        margin = _finite_float(update_summary.get("top2_logit_margin_mean"))
        margin_threshold = float(profile_diagnostics["high_logit_margin_threshold_effective"])
        if margin is not None and margin > margin_threshold:
            reason_high_margin = 1
        logit_delta = _finite_float(post_update_diagnostics.get("mean_abs_logit_delta"))
        if (
            max_mean_abs_logit_delta is not None
            and logit_delta is not None
            and logit_delta > float(max_mean_abs_logit_delta)
        ):
            reason_high_logit_delta = 1
        action_change = _finite_float(post_update_diagnostics.get("top1_action_change_rate"))
        if (
            max_top1_action_change_rate is not None
            and action_change is not None
            and action_change > float(max_top1_action_change_rate)
        ):
            reason_high_action_change = 1
        if _has_nan_inf(update_summary) or _has_nan_inf(return_diagnostics) or _has_nan_inf(post_update_diagnostics):
            reason_nan_inf = 1

    unsafe_policy_shift = bool(reason_high_logit_delta or reason_high_action_change)
    unsafe_reason_count = int(
        reason_low_valid
        + reason_low_valid_count
        + reason_high_advantage
        + reason_high_return
        + reason_high_critic
        + reason_high_margin
        + reason_high_logit_delta
        + reason_high_action_change
        + reason_nan_inf
    )
    safe = not bool(enable_update_safety) or unsafe_reason_count == 0
    actor_skip = bool(enable_update_safety and not safe and skip_actor_update_on_unsafe_rollout)
    critic_continue = bool((not actor_skip) or critic_update_on_unsafe_rollout)
    reasons = []
    if reason_low_valid:
        reasons.append("low_valid_rate")
    if reason_low_valid_count:
        reasons.append("low_valid_count")
    if reason_high_advantage:
        reasons.append("high_advantage_std")
    if reason_high_return:
        reasons.append("high_return_std")
    if reason_high_critic:
        reasons.append("high_critic_loss")
    if reason_high_margin:
        reasons.append("high_logit_margin")
    if reason_high_logit_delta:
        reasons.append("high_logit_delta")
    if reason_high_action_change:
        reasons.append("high_action_change")
    if reason_nan_inf:
        reasons.append("nan_inf")
    return {
        "update_safety_enabled": bool(enable_update_safety),
        **profile_diagnostics,
        "rollout_update_safe": bool(safe),
        "actor_update_should_skip": bool(actor_skip),
        "critic_update_should_continue": bool(critic_continue),
        "actor_update_skipped_count": int(1 if actor_skip else 0),
        "actor_update_executed_count": int(0 if actor_skip else 1),
        "actor_update_skip_reason_low_valid_rate": int(reason_low_valid),
        "actor_update_skip_reason_low_valid_count": int(reason_low_valid_count),
        "actor_update_skip_reason_high_advantage_std": int(reason_high_advantage),
        "actor_update_skip_reason_high_return_std": int(reason_high_return),
        "actor_update_skip_reason_high_critic_loss": int(reason_high_critic),
        "actor_update_skip_reason_high_logit_margin": int(reason_high_margin),
        "actor_update_skip_reason_high_logit_delta": int(reason_high_logit_delta),
        "actor_update_skip_reason_high_action_change": int(reason_high_action_change),
        "actor_update_skip_reason_nan_inf": int(reason_nan_inf),
        "actor_update_skip_reasons": ";".join(reasons),
        "critic_update_continued_count": int(1 if actor_skip and critic_continue else 0),
        "unsafe_policy_shift": bool(unsafe_policy_shift),
    }


def restore_rejected_actor_update(
    *,
    actor,
    actor_optimizer,
    parameters_before,
    optimizer_state_before,
) -> None:
    with torch.no_grad():
        for parameter, previous in zip(actor.parameters(), parameters_before):
            parameter.copy_(previous)
    actor_optimizer.load_state_dict(optimizer_state_before)
    actor_optimizer.zero_grad(set_to_none=True)


# ===== original module: dispatch_safety.py =====
from formal_runtime.training.core import phase_state_is_transition_like
DISPATCH_POLICY_DIRECT = "direct"
DISPATCH_POLICY_MIN_HOLD = "min_hold"
DISPATCH_POLICY_TRANSITION_GUARD = "transition_guard"
DISPATCH_POLICY_MIN_HOLD_TRANSITION = "min_hold_transition"
DISPATCH_POLICY_SUMO_NATIVE_TRANSITION = "sumo_native_transition"
DISPATCH_POLICIES = (
    DISPATCH_POLICY_DIRECT,
    DISPATCH_POLICY_MIN_HOLD,
    DISPATCH_POLICY_TRANSITION_GUARD,
    DISPATCH_POLICY_MIN_HOLD_TRANSITION,
    DISPATCH_POLICY_SUMO_NATIVE_TRANSITION,
)
LEARNING_ACTION_SOURCES = (
    "actor_requested",
    "executed_if_mappable",
    "executed_only",
    "guarded_executed_only",
)
MIN_HOLD_DISPATCH_POLICIES = (
    DISPATCH_POLICY_MIN_HOLD,
    DISPATCH_POLICY_MIN_HOLD_TRANSITION,
)
TRANSITION_GUARD_DISPATCH_POLICIES = (
    DISPATCH_POLICY_TRANSITION_GUARD,
    DISPATCH_POLICY_MIN_HOLD_TRANSITION,
)
NATIVE_TRANSITION_STATE_STABLE_GREEN = "stable_green"
NATIVE_TRANSITION_STATE_WAITING_MIN_GREEN = "waiting_min_green"
NATIVE_TRANSITION_STATE_TRANSITIONING = "transitioning"
NATIVE_TRANSITION_STATE_TARGET_GREEN_REACHED = "target_green_reached"
NATIVE_TRANSITION_STATE_FAILED = "failed"
NATIVE_TRANSITION_STATES = (
    NATIVE_TRANSITION_STATE_STABLE_GREEN,
    NATIVE_TRANSITION_STATE_WAITING_MIN_GREEN,
    NATIVE_TRANSITION_STATE_TRANSITIONING,
    NATIVE_TRANSITION_STATE_TARGET_GREEN_REACHED,
    NATIVE_TRANSITION_STATE_FAILED,
)
BASE_MIN_GREEN_SECONDS = 10.0
PAIRWISE_YELLOW_SECONDS = 3.0
ACTOR_STABLE_GREEN_SIGNALS = frozenset({"G", "g"})
YELLOW_SIGNALS = frozenset({"Y", "y"})
ACCEPTED_TARGET_ROUTE_ACTIONS = frozenset(
    {"route_to_transition_phase", "route_to_pairwise_transition"}
)


def build_pairwise_yellow_state(current_state: str, target_state: str) -> str:
    """Build a safe direct transition from one stable green to another.

    A signal that stays green is retained, a signal that loses green becomes
    yellow, and every target-only green remains red until the target phase is
    committed. Phase IDs and the stable candidate set are not changed.
    """

    source = str(current_state or "")
    target = str(target_state or "")
    if not source or not target:
        raise ValueError("Pairwise transition requires non-empty source and target states.")
    if len(source) != len(target):
        raise ValueError(
            "Pairwise transition source/target state lengths differ: "
            f"source={len(source)}, target={len(target)}."
        )
    if phase_state_is_transition_like(source) or phase_state_is_transition_like(target):
        raise ValueError("Pairwise transition endpoints must both be stable-green phases.")

    transition: list[str] = []
    for source_signal, target_signal in zip(source, target):
        if source_signal in ACTOR_STABLE_GREEN_SIGNALS:
            transition.append(
                source_signal
                if target_signal in ACTOR_STABLE_GREEN_SIGNALS
                else "y"
            )
        else:
            transition.append("r")
    return "".join(transition)


def normalize_dispatch_policy(dispatch_policy: str | None) -> str:
    normalized = str(dispatch_policy or DISPATCH_POLICY_DIRECT).strip().lower()
    if normalized not in DISPATCH_POLICIES:
        supported = ", ".join(DISPATCH_POLICIES)
        raise ValueError(f"Unsupported dispatch_policy={dispatch_policy!r}. Supported: {supported}.")
    return normalized


def apply_dispatch_safety_policy(
    mapping_rows: list[dict[str, Any]],
    *,
    dispatch_policy: str = DISPATCH_POLICY_DIRECT,
    current_phase_by_tls: dict[str, int] | None = None,
    phase_hold_steps_by_tls: dict[str, int] | None = None,
    phase_states_by_tls: dict[str, dict[int, str]] | None = None,
    phase_next_by_tls: dict[str, dict[int, list[int]]] | None = None,
    phase_min_durations_by_tls: dict[str, dict[int, float]] | None = None,
    dispatch_state_by_tls: dict[str, dict[str, Any]] | None = None,
    current_sim_time: float | None = None,
    decision_step_seconds: float | None = None,
    min_hold_decisions: int = 0,
) -> list[dict[str, Any]]:
    """Attach effective dispatch phase ids without mutating candidate mapping.

    `selected_phase_id` remains the actor-requested phase. `effective_phase_id`
    is the phase actually sent to TraCI after the optional safety gate.
    """

    policy = normalize_dispatch_policy(dispatch_policy)
    current_phase_by_tls = {str(k): int(v) for k, v in dict(current_phase_by_tls or {}).items()}
    phase_hold_steps_by_tls = {str(k): int(v) for k, v in dict(phase_hold_steps_by_tls or {}).items()}
    phase_states_by_tls = {
        str(tls_id): dict(phase_states or {})
        for tls_id, phase_states in dict(phase_states_by_tls or {}).items()
    }
    phase_next_by_tls = {
        str(tls_id): {
            int(phase_id): [int(value) for value in list(next_values or [])]
            for phase_id, next_values in dict(phase_next or {}).items()
        }
        for tls_id, phase_next in dict(phase_next_by_tls or {}).items()
    }
    phase_min_durations_by_tls = {
        str(tls_id): {
            int(phase_id): float(value or 0.0)
            for phase_id, value in dict(phase_min_durations or {}).items()
        }
        for tls_id, phase_min_durations in dict(phase_min_durations_by_tls or {}).items()
    }
    dispatch_state_by_tls = {
        str(tls_id): dict(state or {})
        for tls_id, state in dict(dispatch_state_by_tls or {}).items()
    }
    min_hold = max(0, int(min_hold_decisions))
    safe_rows: list[dict[str, Any]] = []
    for mapping_row in list(mapping_rows or []):
        row = dict(mapping_row)
        tls_id = str(row.get("tls_id", ""))
        requested_phase_id = row.get("selected_phase_id", "")
        effective_phase_id = requested_phase_id
        safety_action = "not_ready"
        switch_blocked = False
        current_phase_id: int | str = current_phase_by_tls.get(tls_id, "")
        hold_steps = int(phase_hold_steps_by_tls.get(tls_id, 0))
        transition_guard_applied = False
        transition_phase_id: int | str = ""
        transition_phase_available = False
        transition_phase_missing = False
        skip_set_phase = False
        transitioning_to_committed_target = False
        configured_phase_min_dur = 0.0
        effective_min_green_seconds = BASE_MIN_GREEN_SECONDS
        green_start_sim_time = ""
        green_elapsed_seconds = 0.0
        min_green_satisfied = True
        dispatch_state_after = dict(dispatch_state_by_tls.get(tls_id, {}))

        if policy == DISPATCH_POLICY_SUMO_NATIVE_TRANSITION:
            safe_row = _apply_sumo_native_transition_policy(
                row=row,
                tls_id=tls_id,
                requested_phase_id=requested_phase_id,
                current_phase_id=current_phase_id,
                phase_states_by_id=phase_states_by_tls.get(tls_id, {}),
                phase_next_by_id=phase_next_by_tls.get(tls_id, {}),
                phase_min_durations_by_id=phase_min_durations_by_tls.get(tls_id, {}),
                dispatch_state=dict(dispatch_state_by_tls.get(tls_id, {})),
                current_sim_time=current_sim_time,
            )
            safe_rows.append(safe_row)
            continue

        if bool(row.get("dispatch_ready", False)) and requested_phase_id != "":
            safety_action = "direct"
            if policy in MIN_HOLD_DISPATCH_POLICIES:
                if current_phase_id == "":
                    safety_action = "min_hold_current_phase_unavailable"
                elif int(requested_phase_id) == int(current_phase_id):
                    safety_action = "keep_current_phase"
                    effective_phase_id = int(current_phase_id)
                elif hold_steps < min_hold:
                    safety_action = "hold_current_phase"
                    switch_blocked = True
                    effective_phase_id = int(current_phase_id)
                else:
                    safety_action = "switch_allowed"
            if (
                policy in TRANSITION_GUARD_DISPATCH_POLICIES
                and not switch_blocked
                and current_phase_id != ""
                and requested_phase_id != ""
                and int(requested_phase_id) != int(current_phase_id)
            ):
                phase_execution_audit = audit_phase_execution_switch(
                    current_phase_id=int(current_phase_id),
                    target_phase_id=int(requested_phase_id),
                    phase_states_by_id=phase_states_by_tls.get(tls_id, {}),
                )
                transition_phase_available = bool(
                    phase_execution_audit.get("transition_phase_available", False)
                )
                transition_phase_missing = bool(
                    phase_execution_audit.get("transition_phase_missing", False)
                )
                transition_phase_ids = list(
                    phase_execution_audit.get("transition_phase_ids_between", [])
                )
                if bool(
                    phase_execution_audit.get(
                        "transition_phase_available_but_skipped",
                        False,
                    )
                ) and transition_phase_ids:
                    transition_phase_id = int(transition_phase_ids[0])
                    effective_phase_id = int(transition_phase_id)
                    transition_guard_applied = True
                    safety_action = "route_to_transition_phase"
                elif transition_phase_missing and safety_action in {"direct", "switch_allowed"}:
                    safety_action = "transition_phase_missing_switch_allowed"

        row.update(
            {
                "dispatch_policy": policy,
                "min_hold_decisions": int(min_hold),
                "current_phase_id_before_dispatch": current_phase_id,
                "phase_hold_steps_before_dispatch": int(hold_steps),
                "requested_phase_id": requested_phase_id,
                "effective_phase_id": effective_phase_id,
                "switch_blocked_by_min_hold": bool(switch_blocked),
                "transition_guard_applied": bool(transition_guard_applied),
                "transition_phase_id": transition_phase_id,
                "transition_phase_available": bool(transition_phase_available),
                "transition_phase_missing": bool(transition_phase_missing),
                "transitioning_to_committed_target": bool(transitioning_to_committed_target),
                "skip_set_phase": bool(skip_set_phase),
                "dispatch_state_after": dispatch_state_after,
                "configured_phase_minDur": float(configured_phase_min_dur),
                "effective_min_green_seconds": float(effective_min_green_seconds),
                "green_start_sim_time": green_start_sim_time,
                "green_elapsed_seconds": float(green_elapsed_seconds),
                "min_green_satisfied": bool(min_green_satisfied),
                "decision_step_seconds": float(decision_step_seconds or 0.0),
                "safety_action": safety_action,
            }
        )
        safe_rows.append(row)
    return safe_rows


def _apply_sumo_native_transition_policy(
    *,
    row: dict[str, Any],
    tls_id: str,
    requested_phase_id: Any,
    current_phase_id: Any,
    phase_states_by_id: dict[int, str],
    phase_next_by_id: dict[int, list[int]],
    phase_min_durations_by_id: dict[int, float],
    dispatch_state: dict[str, Any],
    current_sim_time: float | None,
) -> dict[str, Any]:
    resolved_current_phase = _coerce_phase_id(current_phase_id)
    sim_time_value = float(current_sim_time or 0.0)
    normalized_state = _normalize_native_transition_state(
        dispatch_state,
        current_phase_id=resolved_current_phase,
        current_phase_state=phase_states_by_id.get(
            resolved_current_phase if resolved_current_phase is not None else -1,
            "",
        ),
        current_sim_time=sim_time_value,
        phase_states_by_id=phase_states_by_id,
    )
    current_stable_green_phase = _coerce_phase_id(
        normalized_state.get("current_stable_green_phase", resolved_current_phase)
    )
    green_start_sim_time = normalized_state.get("green_start_sim_time", "")
    green_start_value = (
        float(green_start_sim_time)
        if green_start_sim_time not in ("", None)
        else sim_time_value
    )
    configured_phase_min_dur = float(
        phase_min_durations_by_id.get(
            current_stable_green_phase if current_stable_green_phase is not None else -1,
            0.0,
        )
        or 0.0
    )
    effective_min_green_seconds = max(BASE_MIN_GREEN_SECONDS, configured_phase_min_dur)
    green_elapsed_seconds = max(0.0, sim_time_value - green_start_value)
    min_green_satisfied = bool(green_elapsed_seconds + 1.0e-6 >= effective_min_green_seconds)
    effective_phase_id = requested_phase_id
    safety_action = "not_ready"
    transition_guard_applied = False
    transition_phase_id: int | str = ""
    transition_phase_available = False
    transition_phase_missing = False
    switch_blocked = False
    skip_set_phase = False
    transitioning_to_committed_target = False
    pairwise_yellow_state = ""
    pairwise_transition_required = False
    requested_phase_value = _coerce_phase_id(requested_phase_id)
    current_phase_value = resolved_current_phase

    if current_phase_value is not None:
        normalized_state["last_observed_phase_id"] = int(current_phase_value)

    if normalized_state.get("transition_state") == NATIVE_TRANSITION_STATE_TARGET_GREEN_REACHED:
        normalized_state["transition_state"] = NATIVE_TRANSITION_STATE_STABLE_GREEN

    if (
        normalized_state.get("transition_state") == NATIVE_TRANSITION_STATE_TRANSITIONING
        and current_phase_value is not None
        and (
            phase_state_is_transition_like(phase_states_by_id.get(current_phase_value, ""))
            or (
                _coerce_phase_id(normalized_state.get("pending_target_green_phase", "")) is not None
                and current_phase_value
                != _coerce_phase_id(normalized_state.get("pending_target_green_phase", ""))
            )
        )
    ):
        effective_phase_id = int(current_phase_value)
        safety_action = "transitioning_to_committed_target"
        skip_set_phase = True
        transitioning_to_committed_target = True
    elif bool(row.get("dispatch_ready", False)) and requested_phase_value is not None:
        if current_stable_green_phase is None:
            current_stable_green_phase = current_phase_value
            normalized_state["current_stable_green_phase"] = current_stable_green_phase
        if current_stable_green_phase is not None and requested_phase_value == int(current_stable_green_phase):
            effective_phase_id = int(current_stable_green_phase)
            normalized_state["target_green_phase"] = int(current_stable_green_phase)
            safety_action = "keep_current_phase"
        elif not min_green_satisfied:
            effective_phase_id = (
                int(current_stable_green_phase)
                if current_stable_green_phase is not None
                else requested_phase_value
            )
            normalized_state["transition_state"] = NATIVE_TRANSITION_STATE_WAITING_MIN_GREEN
            switch_blocked = True
            safety_action = "hold_current_phase"
        else:
            source_phase = int(
                current_stable_green_phase
                if current_stable_green_phase is not None
                else requested_phase_value
            )
            safe_direct_expansion = _safe_direct_stable_green_expansion(
                current_phase_id=source_phase,
                target_phase_id=int(requested_phase_value),
                phase_states_by_id=phase_states_by_id,
            )
            if safe_direct_expansion:
                effective_phase_id = int(requested_phase_value)
                normalized_state["current_stable_green_phase"] = int(requested_phase_value)
                normalized_state["target_green_phase"] = int(requested_phase_value)
                normalized_state["pending_target_green_phase"] = ""
                normalized_state["transition_entry_phase"] = ""
                normalized_state["transition_state"] = NATIVE_TRANSITION_STATE_STABLE_GREEN
                normalized_state["green_start_sim_time"] = float(sim_time_value)
                normalized_state["target_green_start_sim_time"] = float(sim_time_value)
                normalized_state["transition_start_sim_time"] = ""
                safety_action = "safe_direct_green_expansion_missing_transition"
            else:
                try:
                    pairwise_yellow_state = build_pairwise_yellow_state(
                        phase_states_by_id.get(source_phase, ""),
                        phase_states_by_id.get(int(requested_phase_value), ""),
                    )
                except ValueError:
                    pairwise_yellow_state = ""

                if pairwise_yellow_state and any(
                    signal in YELLOW_SIGNALS for signal in pairwise_yellow_state
                ):
                    effective_phase_id = int(requested_phase_value)
                    transition_guard_applied = True
                    transition_phase_available = True
                    transition_phase_id = "pairwise_yellow"
                    pairwise_transition_required = True
                    skip_set_phase = True
                    normalized_state["target_green_phase"] = int(requested_phase_value)
                    normalized_state["pending_target_green_phase"] = int(requested_phase_value)
                    normalized_state["transition_entry_phase"] = "pairwise_yellow"
                    normalized_state["native_phase_route_ids"] = []
                    normalized_state["intermediate_stable_phase_ids_between"] = []
                    normalized_state["pairwise_transition_source_phase"] = int(source_phase)
                    normalized_state["pairwise_yellow_state"] = str(pairwise_yellow_state)
                    normalized_state["pairwise_yellow_seconds"] = float(PAIRWISE_YELLOW_SECONDS)
                    normalized_state["transition_state"] = NATIVE_TRANSITION_STATE_TRANSITIONING
                    normalized_state["transition_start_sim_time"] = float(sim_time_value)
                    safety_action = "route_to_pairwise_transition"
                else:
                    effective_phase_id = int(source_phase)
                    switch_blocked = True
                    transition_phase_missing = True
                    normalized_state["target_green_phase"] = ""
                    normalized_state["pending_target_green_phase"] = ""
                    normalized_state["transition_entry_phase"] = ""
                    normalized_state["transition_state"] = NATIVE_TRANSITION_STATE_STABLE_GREEN
                    safety_action = "unsafe_pairwise_transition_blocked"
    else:
        effective_phase_id = (
            int(current_phase_value)
            if current_phase_value is not None
            else requested_phase_id
        )
        safety_action = "not_ready"

    updated_row = dict(row)
    updated_row.update(
        {
            "dispatch_policy": DISPATCH_POLICY_SUMO_NATIVE_TRANSITION,
            "min_hold_decisions": 0,
            "current_phase_id_before_dispatch": current_phase_id,
            "phase_hold_steps_before_dispatch": int(0),
            "requested_phase_id": requested_phase_id,
            "effective_phase_id": effective_phase_id,
            "switch_blocked_by_min_hold": bool(switch_blocked),
            "transition_guard_applied": bool(transition_guard_applied),
            "transition_phase_id": transition_phase_id,
            "transition_phase_available": bool(transition_phase_available),
            "transition_phase_missing": bool(transition_phase_missing),
            "transitioning_to_committed_target": bool(transitioning_to_committed_target),
            "pairwise_transition_required": bool(pairwise_transition_required),
            "pairwise_yellow_state": str(pairwise_yellow_state),
            "pairwise_yellow_seconds": float(PAIRWISE_YELLOW_SECONDS),
            "skip_set_phase": bool(skip_set_phase),
            "dispatch_state_after": normalized_state,
            "configured_phase_minDur": float(configured_phase_min_dur),
            "effective_min_green_seconds": float(effective_min_green_seconds),
            "green_start_sim_time": float(green_start_value),
            "green_elapsed_seconds": float(green_elapsed_seconds),
            "min_green_satisfied": bool(min_green_satisfied),
            "safety_action": safety_action,
        }
    )
    return updated_row


def _audit_native_transition_switch(
    *,
    current_phase_id: int,
    target_phase_id: int,
    phase_states_by_id: dict[int, str],
    phase_next_by_id: dict[int, list[int]],
) -> dict[str, Any]:
    """Audit the native route without treating intermediate greens as yellow.

    Earlier V143/V142 snapshots used ``route[:-1]`` as if every phase between
    two candidate greens were a transition phase.  On programs such as
    ``green -> yellow -> intermediate green -> yellow -> target green`` that
    allowed the runtime callback to jump directly from the intermediate green
    to the requested target, bypassing its native yellow.  The repaired
    contract distinguishes the *full native route* from transition-like phases
    and never authorizes such a direct intermediate-green jump.
    """
    base_audit = audit_phase_execution_switch(
        current_phase_id=current_phase_id,
        target_phase_id=target_phase_id,
        phase_states_by_id=phase_states_by_id,
    )
    route = []
    if phase_next_by_id:
        route = _follow_phase_next_route(
            current_phase_id=current_phase_id,
            target_phase_id=target_phase_id,
            phase_next_by_id=phase_next_by_id,
        )
    # Explicit next edges can be absent or partial in real SUMO programs.  If
    # they do not provide a route, fall back to the program's ordinary cyclic
    # phase order rather than treating the target as transition-free.
    if not route:
        route = _ordered_native_phase_route(
            current_phase_id=current_phase_id,
            target_phase_id=target_phase_id,
            phase_states_by_id=phase_states_by_id,
        )
    between = [int(value) for value in route[:-1]] if route else []
    transition_phase_ids = [
        phase_id
        for phase_id in between
        if phase_state_is_transition_like(phase_states_by_id.get(int(phase_id), ""))
    ]
    intermediate_stable_phase_ids = [
        phase_id
        for phase_id in between
        if not phase_state_is_transition_like(phase_states_by_id.get(int(phase_id), ""))
    ]
    transition_available = bool(transition_phase_ids)
    direct_green_switch = bool(base_audit.get("direct_green_switch", False))
    base_audit.update(
        {
            "native_phase_route_ids": [int(value) for value in route],
            "transition_phase_available": bool(transition_available),
            "transition_phase_ids_between": transition_phase_ids,
            "intermediate_stable_phase_ids_between": intermediate_stable_phase_ids,
            "transition_phase_available_but_skipped": bool(
                direct_green_switch and transition_available
            ),
            "transition_phase_missing": bool(direct_green_switch and not transition_available),
        }
    )
    return base_audit


def _ordered_native_phase_route(
    *,
    current_phase_id: int,
    target_phase_id: int,
    phase_states_by_id: dict[int, str],
) -> list[int]:
    current_id = int(current_phase_id)
    target_id = int(target_phase_id)
    ordered = sorted(int(value) for value in phase_states_by_id)
    if current_id == target_id:
        return []
    if current_id not in ordered or target_id not in ordered or not ordered:
        return []
    current_index = ordered.index(current_id)
    route: list[int] = []
    cursor = (current_index + 1) % len(ordered)
    while cursor != current_index:
        phase_id = int(ordered[cursor])
        route.append(phase_id)
        if phase_id == target_id:
            return route
        cursor = (cursor + 1) % len(ordered)
    return []



def _safe_direct_stable_green_expansion(
    *,
    current_phase_id: int,
    target_phase_id: int,
    phase_states_by_id: dict[int, str],
) -> bool:
    """Allow a transition-free adjacent stable phase only if no green is lost.

    This covers programs that represent a permissive/expanded green as the next
    stable phase without an intervening yellow.  Any switch that extinguishes a
    currently green signal without a transition is fail-closed.
    """
    current_state = str(phase_states_by_id.get(int(current_phase_id), "") or "")
    target_state = str(phase_states_by_id.get(int(target_phase_id), "") or "")
    if not current_state or not target_state:
        return False
    if phase_state_is_transition_like(current_state) or phase_state_is_transition_like(target_state):
        return False
    max_len = max(len(current_state), len(target_state))
    current_state = current_state.ljust(max_len, "r")
    target_state = target_state.ljust(max_len, "r")
    for current_signal, target_signal in zip(current_state, target_state):
        if current_signal in ACTOR_STABLE_GREEN_SIGNALS and target_signal not in ACTOR_STABLE_GREEN_SIGNALS:
            return False
    return True

def _follow_phase_next_route(
    *,
    current_phase_id: int,
    target_phase_id: int,
    phase_next_by_id: dict[int, list[int]],
) -> list[int]:
    current_id = int(current_phase_id)
    target_id = int(target_phase_id)
    if current_id == target_id:
        return []
    queue: list[tuple[int, list[int]]] = [
        (int(next_phase), [int(next_phase)])
        for next_phase in phase_next_by_id.get(current_id, [])
    ]
    visited = {current_id}
    while queue:
        phase_id, path = queue.pop(0)
        if phase_id in visited:
            continue
        visited.add(phase_id)
        if phase_id == target_id:
            return path
        for next_phase in phase_next_by_id.get(phase_id, []):
            queue.append((int(next_phase), [*path, int(next_phase)]))
    return []


def _normalize_native_transition_state(
    state: dict[str, Any] | None,
    *,
    current_phase_id: int | None,
    current_phase_state: str,
    current_sim_time: float,
    phase_states_by_id: dict[int, str],
) -> dict[str, Any]:
    normalized = {
        "current_stable_green_phase": "",
        "target_green_phase": "",
        "pending_target_green_phase": "",
        "transition_entry_phase": "",
        "transition_state": NATIVE_TRANSITION_STATE_STABLE_GREEN,
        "green_start_sim_time": "",
        "transition_start_sim_time": "",
        "target_green_start_sim_time": "",
        "last_observed_phase_id": "",
    }
    normalized.update(dict(state or {}))
    transition_state = str(
        normalized.get("transition_state", NATIVE_TRANSITION_STATE_STABLE_GREEN) or NATIVE_TRANSITION_STATE_STABLE_GREEN
    )
    if transition_state not in NATIVE_TRANSITION_STATES:
        transition_state = NATIVE_TRANSITION_STATE_STABLE_GREEN
    normalized["transition_state"] = transition_state

    if current_phase_id is None:
        return normalized

    pending_target = _coerce_phase_id(normalized.get("pending_target_green_phase", ""))
    if pending_target is not None and int(current_phase_id) != int(pending_target):
        normalized["transition_state"] = NATIVE_TRANSITION_STATE_TRANSITIONING
        if normalized.get("transition_start_sim_time", "") in ("", None):
            normalized["transition_start_sim_time"] = float(current_sim_time)
        return normalized

    if phase_state_is_transition_like(current_phase_state):
        if pending_target is not None:
            normalized["transition_state"] = NATIVE_TRANSITION_STATE_TRANSITIONING
            if normalized.get("transition_start_sim_time", "") in ("", None):
                normalized["transition_start_sim_time"] = float(current_sim_time)
        else:
            normalized["transition_state"] = NATIVE_TRANSITION_STATE_FAILED
        return normalized

    previous_stable = _coerce_phase_id(normalized.get("current_stable_green_phase", ""))
    normalized["current_stable_green_phase"] = int(current_phase_id)
    normalized["target_green_phase"] = int(current_phase_id)
    if pending_target is not None and int(current_phase_id) == int(pending_target):
        normalized["pending_target_green_phase"] = ""
        normalized["transition_entry_phase"] = ""
        normalized["transition_state"] = NATIVE_TRANSITION_STATE_TARGET_GREEN_REACHED
        normalized["transition_start_sim_time"] = ""
        normalized["target_green_start_sim_time"] = float(current_sim_time)
        normalized["green_start_sim_time"] = float(current_sim_time)
    else:
        if previous_stable is None or int(previous_stable) != int(current_phase_id):
            normalized["green_start_sim_time"] = float(current_sim_time)
        elif normalized.get("green_start_sim_time", "") in ("", None):
            normalized["green_start_sim_time"] = float(current_sim_time)
        normalized["transition_state"] = NATIVE_TRANSITION_STATE_STABLE_GREEN
        normalized["pending_target_green_phase"] = ""
        normalized["transition_entry_phase"] = ""
        if normalized.get("target_green_start_sim_time", "") in ("", None):
            normalized["target_green_start_sim_time"] = float(normalized["green_start_sim_time"])
    return normalized


def update_phase_hold_steps(
    *,
    tls_ids: list[str],
    observed_phase_by_tls: dict[str, int],
    previous_phase_by_tls: dict[str, int] | None = None,
    previous_hold_steps_by_tls: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    previous_phase_by_tls = {str(k): int(v) for k, v in dict(previous_phase_by_tls or {}).items()}
    previous_hold_steps_by_tls = {str(k): int(v) for k, v in dict(previous_hold_steps_by_tls or {}).items()}
    next_phase_by_tls: dict[str, int] = {}
    next_hold_steps_by_tls: dict[str, int] = {}
    for tls_id_value in list(tls_ids or []):
        tls_id = str(tls_id_value)
        phase_id = int(observed_phase_by_tls[tls_id])
        previous_phase = previous_phase_by_tls.get(tls_id)
        if previous_phase is None or int(previous_phase) != phase_id:
            hold_steps = 0
        else:
            hold_steps = int(previous_hold_steps_by_tls.get(tls_id, 0)) + 1
        next_phase_by_tls[tls_id] = phase_id
        next_hold_steps_by_tls[tls_id] = hold_steps
    return next_phase_by_tls, next_hold_steps_by_tls


def refresh_phase_hold_state_from_observations(
    *,
    observations: list[dict[str, Any]],
    previous_phase_by_tls: dict[str, int] | None = None,
    previous_hold_steps_by_tls: dict[str, int] | None = None,
) -> dict[str, Any]:
    tls_ids = [str(observation.get("tls_id", "")) for observation in list(observations or [])]
    current_phase_by_tls = {
        str(observation.get("tls_id", "")): int(observation.get("current_phase_id", 0))
        for observation in list(observations or [])
    }
    observed_phase_by_tls, phase_hold_steps_by_tls = update_phase_hold_steps(
        tls_ids=tls_ids,
        observed_phase_by_tls=current_phase_by_tls,
        previous_phase_by_tls=previous_phase_by_tls,
        previous_hold_steps_by_tls=previous_hold_steps_by_tls,
    )
    return {
        "tls_ids": tls_ids,
        "current_phase_by_tls": current_phase_by_tls,
        "observed_phase_by_tls": observed_phase_by_tls,
        "phase_hold_steps_by_tls": phase_hold_steps_by_tls,
    }


def resolve_learning_action_indices(
    dispatch_rows: list[dict[str, Any]],
    candidate_phase_ids,
    cand_mask,
    actor_action_idx,
    learning_action_source: str = "executed_if_mappable",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Map the actually executed phase back to candidate indices for learning.

    Dispatch safety may hold the current phase or route through a transition
    phase. This helper keeps the critic target on all TLS but lets actor loss
    use the executed action when it maps to a legal candidate.
    """

    source = str(learning_action_source or "executed_if_mappable").strip().lower()
    if source not in LEARNING_ACTION_SOURCES:
        supported = ", ".join(LEARNING_ACTION_SOURCES)
        raise ValueError(
            f"Unsupported learning_action_source={learning_action_source!r}. Supported: {supported}."
        )
    phase_tensor = torch.as_tensor(candidate_phase_ids, dtype=torch.long)
    mask_tensor = torch.as_tensor(cand_mask, dtype=torch.bool, device=phase_tensor.device)
    actor_tensor = torch.as_tensor(actor_action_idx, dtype=torch.long, device=phase_tensor.device).reshape(-1)
    if phase_tensor.dim() != 2 or mask_tensor.shape != phase_tensor.shape:
        raise ValueError(
            "candidate_phase_ids and cand_mask must have matching shape [N, K], "
            f"got {tuple(phase_tensor.shape)} and {tuple(mask_tensor.shape)}."
        )
    if int(actor_tensor.shape[0]) != int(phase_tensor.shape[0]):
        raise ValueError(
            f"actor_action_idx must have shape [N] with N={int(phase_tensor.shape[0])}, got {tuple(actor_tensor.shape)}."
        )

    rows = list(dispatch_rows or [])
    learning_idx = actor_tensor.clone()
    valid_mask = torch.ones_like(actor_tensor, dtype=torch.bool)
    executed_action_idx: list[int | None] = []
    executed_mappable: list[bool] = []
    actor_executed_match: list[bool] = []
    fallback_count = 0
    masked_count = 0
    accepted_target_route_count = 0

    for agent_index in range(int(phase_tensor.shape[0])):
        row = rows[agent_index] if agent_index < len(rows) else {}
        safety_action = str(row.get("safety_action", ""))
        accepted_target_route = bool(
            safety_action in ACCEPTED_TARGET_ROUTE_ACTIONS
            and row.get("dispatch_success", False)
        )
        automatic_continuation = bool(
            row.get("transitioning_to_committed_target", False)
            or safety_action == "transitioning_to_committed_target"
        )
        if accepted_target_route:
            phase_value = _coerce_phase_id(
                row.get(
                    "requested_target_phase_id",
                    row.get("requested_phase_id", row.get("selected_phase_id", "")),
                )
            )
        elif automatic_continuation:
            phase_value = None
        else:
            phase_value = _coerce_phase_id(
                row.get("effective_phase_id", row.get("dispatched_phase_id", ""))
            )
        if phase_value is None:
            phase_value = _coerce_phase_id(row.get("selected_phase_id", ""))
        mappable_index: int | None = None
        if phase_value is not None:
            for candidate_index in range(int(phase_tensor.shape[1])):
                if (
                    bool(mask_tensor[agent_index, candidate_index].item())
                    and int(phase_tensor[agent_index, candidate_index].item()) == int(phase_value)
                ):
                    mappable_index = int(candidate_index)
                    break
        executed_action_idx.append(mappable_index)
        is_mappable = mappable_index is not None
        executed_mappable.append(bool(is_mappable))
        actor_executed_match.append(
            bool(is_mappable and int(mappable_index) == int(actor_tensor[agent_index].item()))
        )
        if source == "actor_requested":
            learning_idx[agent_index] = actor_tensor[agent_index]
            valid_mask[agent_index] = True
        elif is_mappable:
            learning_idx[agent_index] = int(mappable_index)
            valid_mask[agent_index] = True
            if accepted_target_route:
                accepted_target_route_count += 1
        elif source == "executed_if_mappable":
            learning_idx[agent_index] = actor_tensor[agent_index]
            valid_mask[agent_index] = True
            fallback_count += 1
        else:
            learning_idx[agent_index] = actor_tensor[agent_index]
            valid_mask[agent_index] = False
            masked_count += 1

    diagnostics = {
        "learning_action_source": source,
        "guarded_learning_enabled": bool(source == "guarded_executed_only"),
        "actor_requested_action_idx": [int(v) for v in actor_tensor.detach().cpu().tolist()],
        "executed_action_idx": executed_action_idx,
        "learning_action_idx": [int(v) for v in learning_idx.detach().cpu().tolist()],
        "actor_executed_action_match": actor_executed_match,
        "executed_action_mappable": executed_mappable,
        "actor_executed_action_match_rate": (
            float(sum(actor_executed_match)) / max(1, len(actor_executed_match))
        ),
        "executed_action_mappable_rate": (
            float(sum(executed_mappable)) / max(1, len(executed_mappable))
        ),
        "learning_action_fallback_count": int(fallback_count),
        "accepted_target_route_learning_count": int(accepted_target_route_count),
        "actor_loss_masked_by_unmappable_execution_count": int(masked_count),
    }
    return learning_idx.to(dtype=torch.long), valid_mask.to(dtype=torch.bool), diagnostics


def build_actor_loss_dispatch_mask(
    *,
    dispatch_rows: list[dict[str, Any]],
    decision_eligible_mask,
    learning_action_valid_mask,
    agent_mask=None,
    selected_action_legal_mask=None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    decision_mask = torch.as_tensor(decision_eligible_mask, dtype=torch.bool).reshape(-1)
    learning_mask = torch.as_tensor(learning_action_valid_mask, dtype=torch.bool).reshape(-1)
    if decision_mask.shape != learning_mask.shape:
        raise ValueError(
            "decision_eligible_mask and learning_action_valid_mask must have matching shape [N], "
            f"got {tuple(decision_mask.shape)} and {tuple(learning_mask.shape)}."
        )
    if agent_mask is None:
        agent_mask_tensor = torch.ones_like(decision_mask, dtype=torch.bool)
    else:
        agent_mask_tensor = torch.as_tensor(agent_mask, dtype=torch.bool, device=decision_mask.device).reshape(-1)
    if agent_mask_tensor.shape != decision_mask.shape:
        raise ValueError(
            f"agent_mask must have shape [N], got {tuple(agent_mask_tensor.shape)} for N={int(decision_mask.shape[0])}."
        )
    if selected_action_legal_mask is None:
        selected_legal_mask = torch.ones_like(decision_mask, dtype=torch.bool)
    else:
        selected_legal_mask = torch.as_tensor(
            selected_action_legal_mask,
            dtype=torch.bool,
            device=decision_mask.device,
        ).reshape(-1)
    if selected_legal_mask.shape != decision_mask.shape:
        raise ValueError(
            f"selected_action_legal_mask must have shape [N], got {tuple(selected_legal_mask.shape)} for N={int(decision_mask.shape[0])}."
        )
    transition_mask = torch.zeros_like(decision_mask, dtype=torch.bool)
    min_hold_mask = torch.zeros_like(decision_mask, dtype=torch.bool)
    dispatch_safety_mask = torch.zeros_like(decision_mask, dtype=torch.bool)
    override_mask = torch.zeros_like(decision_mask, dtype=torch.bool)
    rows = list(dispatch_rows or [])
    for index in range(int(decision_mask.shape[0])):
        row = rows[index] if index < len(rows) else {}
        transition = bool(
            row.get("transition_guard_applied", False)
            or row.get("transitioning_to_committed_target", False)
            or str(row.get("safety_action", "")) == "transitioning_to_committed_target"
        )
        min_hold = bool(row.get("switch_blocked_by_min_hold", False))
        safety_action = str(row.get("safety_action", ""))
        safety = bool(
            transition
            or min_hold
            or safety_action == "hold_current_phase"
            or safety_action in ACCEPTED_TARGET_ROUTE_ACTIONS
        )
        requested_phase = _coerce_phase_id(
            row.get("selected_phase_id", row.get("requested_phase_id", ""))
        )
        effective_phase = _coerce_phase_id(
            row.get("effective_phase_id", row.get("dispatched_phase_id", ""))
        )
        overridden = bool(
            requested_phase is not None
            and effective_phase is not None
            and int(requested_phase) != int(effective_phase)
        )
        transition_mask[index] = transition
        min_hold_mask[index] = min_hold
        dispatch_safety_mask[index] = safety
        override_mask[index] = overridden

    final_mask = (
        agent_mask_tensor
        & learning_mask
        & decision_mask
        & selected_legal_mask
        & ~transition_mask
        & ~min_hold_mask
        & ~dispatch_safety_mask
        & ~override_mask
    )
    base_actor_mask = agent_mask_tensor & learning_mask
    masked_by_ineligible = base_actor_mask & ~decision_mask
    masked_by_transition = base_actor_mask & transition_mask
    masked_by_min_hold = base_actor_mask & min_hold_mask
    masked_by_dispatch = base_actor_mask & dispatch_safety_mask
    masked_by_override = base_actor_mask & override_mask
    masked_by_safety_guard = base_actor_mask & (dispatch_safety_mask | override_mask | ~selected_legal_mask)
    masked_total = base_actor_mask & ~final_mask
    actor_valid = int(final_mask.sum().item())
    critic_valid = int(agent_mask_tensor.sum().item())
    diagnostics = {
        "actor_loss_valid_count": actor_valid,
        "actor_loss_valid_rate": float(actor_valid / max(1, critic_valid)),
        "actor_loss_masked_by_ineligible_decision_count": int(masked_by_ineligible.sum().item()),
        "actor_loss_masked_by_transition_count": int(masked_by_transition.sum().item()),
        "actor_loss_masked_by_min_hold_count": int(masked_by_min_hold.sum().item()),
        "actor_loss_masked_by_dispatch_safety_count": int(masked_by_dispatch.sum().item()),
        "actor_action_overridden_count": int(override_mask.sum().item()),
        "actor_action_overridden_rate": float(int(override_mask.sum().item()) / max(1, int(decision_mask.shape[0]))),
        "actor_loss_masked_by_override_count": int(masked_by_override.sum().item()),
        "actor_loss_masked_by_safety_guard_count": int(masked_by_safety_guard.sum().item()),
        "actor_loss_masked_total_count": int(masked_total.sum().item()),
        "critic_loss_valid_count": critic_valid,
        "critic_only_transition_count": int((agent_mask_tensor & ~final_mask).sum().item()),
    }
    return final_mask.to(dtype=torch.bool), diagnostics


def build_clean_actor_decision_event_mask(
    *,
    dispatch_rows: list[dict[str, Any]],
    candidate_phase_ids,
    cand_mask,
    actor_action_idx,
    decision_eligible_mask,
    agent_mask=None,
    selected_action_legal_mask=None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    phase_tensor = torch.as_tensor(candidate_phase_ids, dtype=torch.long)
    candidate_mask = torch.as_tensor(
        cand_mask, dtype=torch.bool, device=phase_tensor.device
    )
    action_tensor = torch.as_tensor(
        actor_action_idx, dtype=torch.long, device=phase_tensor.device
    ).reshape(-1)
    decision_mask = torch.as_tensor(
        decision_eligible_mask, dtype=torch.bool, device=phase_tensor.device
    ).reshape(-1)
    if phase_tensor.dim() != 2 or candidate_mask.shape != phase_tensor.shape:
        raise ValueError(
            "candidate_phase_ids and cand_mask must have matching shape [N, K], "
            f"got {tuple(phase_tensor.shape)} and {tuple(candidate_mask.shape)}."
        )
    expected_shape = (int(phase_tensor.shape[0]),)
    if tuple(action_tensor.shape) != expected_shape:
        raise ValueError(
            f"actor_action_idx must have shape [N], got {tuple(action_tensor.shape)}."
        )
    if tuple(decision_mask.shape) != expected_shape:
        raise ValueError(
            "decision_eligible_mask must have shape [N], "
            f"got {tuple(decision_mask.shape)}."
        )
    if agent_mask is None:
        agent_mask_tensor = torch.ones(expected_shape, dtype=torch.bool, device=phase_tensor.device)
    else:
        agent_mask_tensor = torch.as_tensor(
            agent_mask, dtype=torch.bool, device=phase_tensor.device
        ).reshape(-1)
    if tuple(agent_mask_tensor.shape) != expected_shape:
        raise ValueError(
            f"agent_mask must have shape [N], got {tuple(agent_mask_tensor.shape)}."
        )

    action_in_range = (action_tensor >= 0) & (action_tensor < int(phase_tensor.shape[1]))
    clamped_action = torch.clamp(
        action_tensor, min=0, max=max(0, int(phase_tensor.shape[1]) - 1)
    )
    selected_candidate_exists = action_in_range & candidate_mask.gather(
        1, clamped_action[:, None]
    ).squeeze(1)
    requested_phase = phase_tensor.gather(1, clamped_action[:, None]).squeeze(1)
    if selected_action_legal_mask is None:
        selected_legal_mask = selected_candidate_exists.clone()
    else:
        selected_legal_mask = torch.as_tensor(
            selected_action_legal_mask,
            dtype=torch.bool,
            device=phase_tensor.device,
        ).reshape(-1)
    if tuple(selected_legal_mask.shape) != expected_shape:
        raise ValueError(
            "selected_action_legal_mask must have shape [N], "
            f"got {tuple(selected_legal_mask.shape)}."
        )

    continuation_mask = torch.zeros(expected_shape, dtype=torch.bool, device=phase_tensor.device)
    min_hold_mask = torch.zeros_like(continuation_mask)
    dispatch_failure_mask = torch.zeros_like(continuation_mask)
    override_mask = torch.zeros_like(continuation_mask)
    accepted_direct_mask = torch.zeros_like(continuation_mask)
    accepted_route_mask = torch.zeros_like(continuation_mask)
    rows = list(dispatch_rows or [])
    for index in range(int(phase_tensor.shape[0])):
        row = rows[index] if index < len(rows) else {}
        safety_action = str(row.get("safety_action", ""))
        continuation = bool(
            row.get("transitioning_to_committed_target", False)
            or safety_action == "transitioning_to_committed_target"
        )
        min_hold = bool(
            row.get("switch_blocked_by_min_hold", False)
            or safety_action in {
                "hold_current_phase",
                "min_hold_current_phase_unavailable",
            }
        )
        dispatch_success = bool(row.get("dispatch_success", False))
        selected_phase = _coerce_phase_id(
            row.get("selected_phase_id", row.get("requested_phase_id", ""))
        )
        effective_phase = _coerce_phase_id(
            row.get("effective_phase_id", row.get("dispatched_phase_id", ""))
        )
        pending_target = _coerce_phase_id(
            dict(row.get("dispatch_state_after") or {}).get(
                "pending_target_green_phase", ""
            )
        )
        route_target = _coerce_phase_id(
            row.get("requested_target_phase_id", pending_target)
        )
        requested_value = int(requested_phase[index].item())
        selected_matches = bool(
            selected_phase is not None and int(selected_phase) == requested_value
        )
        accepted_direct = bool(
            dispatch_success
            and selected_matches
            and effective_phase is not None
            and int(effective_phase) == requested_value
            and safety_action not in ACCEPTED_TARGET_ROUTE_ACTIONS
            and not continuation
            and not min_hold
        )
        accepted_route = bool(
            dispatch_success
            and selected_matches
            and safety_action in ACCEPTED_TARGET_ROUTE_ACTIONS
            and route_target is not None
            and int(route_target) == requested_value
            and not continuation
            and not min_hold
        )
        override = bool(
            not continuation
            and not min_hold
            and dispatch_success
            and (
                not selected_matches
                or (
                    safety_action in ACCEPTED_TARGET_ROUTE_ACTIONS
                    and (route_target is None or int(route_target) != requested_value)
                )
                or (
                    safety_action not in ACCEPTED_TARGET_ROUTE_ACTIONS
                    and effective_phase is not None
                    and int(effective_phase) != requested_value
                )
            )
        )
        continuation_mask[index] = continuation
        min_hold_mask[index] = min_hold
        dispatch_failure_mask[index] = not dispatch_success
        override_mask[index] = override
        accepted_direct_mask[index] = accepted_direct
        accepted_route_mask[index] = accepted_route

    base_mask = agent_mask_tensor & decision_mask
    final_mask = (
        base_mask
        & selected_candidate_exists
        & selected_legal_mask
        & (accepted_direct_mask | accepted_route_mask)
        & ~continuation_mask
        & ~min_hold_mask
        & ~dispatch_failure_mask
        & ~override_mask
    )
    illegal_mask = base_mask & (~selected_candidate_exists | ~selected_legal_mask)
    actor_valid = int(final_mask.sum().item())
    critic_valid = int(agent_mask_tensor.sum().item())
    diagnostics = {
        "actor_decision_event_accepted_count": actor_valid,
        "actor_decision_route_accepted_count": int((final_mask & accepted_route_mask).sum().item()),
        "actor_decision_continuation_excluded_count": int((base_mask & continuation_mask).sum().item()),
        "actor_decision_min_hold_excluded_count": int((base_mask & min_hold_mask).sum().item()),
        "actor_decision_illegal_excluded_count": int(illegal_mask.sum().item()),
        "actor_decision_dispatch_failure_excluded_count": int((base_mask & dispatch_failure_mask).sum().item()),
        "actor_decision_override_excluded_count": int((base_mask & override_mask).sum().item()),
        "actor_loss_valid_count": actor_valid,
        "actor_loss_valid_rate": float(actor_valid / max(1, critic_valid)),
        "actor_loss_masked_total_count": int((agent_mask_tensor & ~final_mask).sum().item()),
        "critic_loss_valid_count": critic_valid,
        "critic_only_transition_count": int((agent_mask_tensor & ~final_mask).sum().item()),
    }
    return final_mask.to(dtype=torch.bool), diagnostics


def build_native_transition_action_selection_mask(
    *,
    tls_ids: list[str],
    candidate_phase_ids,
    cand_mask,
    dispatch_state_by_tls: dict[str, dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    phase_tensor = torch.as_tensor(candidate_phase_ids, dtype=torch.long)
    mask_tensor = torch.as_tensor(cand_mask, dtype=torch.bool, device=phase_tensor.device)
    if phase_tensor.dim() != 2 or mask_tensor.shape != phase_tensor.shape:
        raise ValueError(
            "candidate_phase_ids and cand_mask must have matching shape [N, K], "
            f"got {tuple(phase_tensor.shape)} and {tuple(mask_tensor.shape)}."
        )
    tls_id_list = [str(tls_id) for tls_id in list(tls_ids or [])]
    if len(tls_id_list) != int(phase_tensor.shape[0]):
        raise ValueError(
            f"tls_ids length must match N={int(phase_tensor.shape[0])}, got {len(tls_id_list)}."
        )

    dispatch_state_by_tls = {
        str(tls_id): dict(state or {})
        for tls_id, state in dict(dispatch_state_by_tls or {}).items()
    }
    override_mask = torch.zeros_like(mask_tensor, dtype=torch.bool)
    override_count = 0
    missing_count = 0
    target_phase_ids: list[int | None] = []

    for row_index, tls_id in enumerate(tls_id_list):
        state = dict(dispatch_state_by_tls.get(tls_id, {}))
        transition_state = str(state.get("transition_state", "") or "")
        pending_target = _coerce_phase_id(state.get("pending_target_green_phase", ""))
        target_phase_ids.append(pending_target)
        if transition_state != NATIVE_TRANSITION_STATE_TRANSITIONING:
            continue
        if pending_target is None:
            missing_count += 1
            continue
        row_mask = torch.zeros_like(mask_tensor[row_index], dtype=torch.bool)
        for candidate_index in range(int(phase_tensor.shape[1])):
            if (
                bool(mask_tensor[row_index, candidate_index].item())
                and int(phase_tensor[row_index, candidate_index].item()) == int(pending_target)
            ):
                row_mask[candidate_index] = True
                override_count += 1
                break
        else:
            missing_count += 1
        override_mask[row_index] = row_mask

    final_mask = torch.where(override_mask.any(dim=1, keepdim=True), override_mask, mask_tensor)
    diagnostics = {
        "transitioning_override_applied_count": int(override_count),
        "transitioning_override_missing_count": int(missing_count),
        "transitioning_override_target_phase_ids": [
            int(value) if value is not None else None for value in target_phase_ids
        ],
    }
    return final_mask.to(dtype=torch.bool), diagnostics


def build_native_transition_actor_eligibility_mask(
    *,
    tls_ids: list[str],
    current_phase_by_tls: dict[str, int] | None = None,
    phase_states_by_tls: dict[str, dict[int, str]] | None = None,
    phase_min_durations_by_tls: dict[str, dict[int, float]] | None = None,
    dispatch_state_by_tls: dict[str, dict[str, Any]] | None = None,
    current_sim_time: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    tls_id_list = [str(tls_id) for tls_id in list(tls_ids or [])]
    current_phase_by_tls = {str(k): int(v) for k, v in dict(current_phase_by_tls or {}).items()}
    phase_states_by_tls = {
        str(tls_id): {int(k): str(v) for k, v in dict(states or {}).items()}
        for tls_id, states in dict(phase_states_by_tls or {}).items()
    }
    phase_min_durations_by_tls = {
        str(tls_id): {
            int(phase_id): float(value or 0.0)
            for phase_id, value in dict(phase_min_durations or {}).items()
        }
        for tls_id, phase_min_durations in dict(phase_min_durations_by_tls or {}).items()
    }
    dispatch_state_by_tls = {
        str(tls_id): dict(state or {})
        for tls_id, state in dict(dispatch_state_by_tls or {}).items()
    }
    sim_time_value = float(current_sim_time or 0.0)
    eligible_values: list[bool] = []
    blocked_not_stable = 0
    blocked_min_green = 0
    blocked_transition = 0
    blocked_pending = 0
    blocked_failed = 0
    green_elapsed_values: list[float] = []
    effective_min_values: list[float] = []

    for tls_id in tls_id_list:
        current_phase = current_phase_by_tls.get(tls_id)
        phase_states = phase_states_by_tls.get(tls_id, {})
        state = dict(dispatch_state_by_tls.get(tls_id, {}))
        transition_state = str(
            state.get("transition_state", NATIVE_TRANSITION_STATE_STABLE_GREEN)
            or NATIVE_TRANSITION_STATE_STABLE_GREEN
        )
        pending_target = _coerce_phase_id(state.get("pending_target_green_phase", ""))
        stable_phase = _coerce_phase_id(state.get("current_stable_green_phase", ""))
        if stable_phase is None:
            stable_phase = current_phase
        stable_phase = int(stable_phase) if stable_phase is not None else None
        current_phase_state = phase_states.get(int(current_phase), "") if current_phase is not None else ""
        stable_phase_state = phase_states.get(int(stable_phase), "") if stable_phase is not None else ""
        configured_min = float(
            phase_min_durations_by_tls.get(tls_id, {}).get(
                int(stable_phase) if stable_phase is not None else -1,
                0.0,
            )
            or 0.0
        )
        effective_min = max(BASE_MIN_GREEN_SECONDS, configured_min)
        green_start = state.get("green_start_sim_time", "")
        green_start_value = (
            float(green_start)
            if green_start not in ("", None)
            else sim_time_value
        )
        green_elapsed = max(0.0, sim_time_value - green_start_value)
        current_is_stable_green = bool(
            current_phase is not None
            and stable_phase is not None
            and int(current_phase) == int(stable_phase)
            and _phase_state_is_actor_stable_green(current_phase_state)
            and _phase_state_is_actor_stable_green(stable_phase_state)
        )
        is_transitioning = bool(
            transition_state == NATIVE_TRANSITION_STATE_TRANSITIONING
            or phase_state_is_transition_like(current_phase_state)
        )
        has_pending_target = bool(pending_target is not None and not is_transitioning)
        failed = transition_state == NATIVE_TRANSITION_STATE_FAILED
        min_green_satisfied = bool(green_elapsed + 1.0e-6 >= effective_min)
        eligible = bool(
            current_is_stable_green
            and not is_transitioning
            and pending_target is None
            and min_green_satisfied
        )
        eligible_values.append(eligible)
        green_elapsed_values.append(float(green_elapsed))
        effective_min_values.append(float(effective_min))
        if not current_is_stable_green:
            blocked_not_stable += 1
        if is_transitioning:
            blocked_transition += 1
        if has_pending_target:
            blocked_pending += 1
        if failed:
            blocked_failed += 1
        if current_is_stable_green and not min_green_satisfied:
            blocked_min_green += 1

    mask = torch.tensor(eligible_values, dtype=torch.bool)
    diagnostics = {
        "actor_eligible_tls_count": int(mask.sum().item()),
        "actor_blocked_tls_count": int((~mask).sum().item()),
        "actor_blocked_not_stable_green_count": int(blocked_not_stable),
        "actor_blocked_min_green_count": int(blocked_min_green),
        "actor_blocked_transition_count": int(blocked_transition),
        "actor_blocked_pending_target_count": int(blocked_pending),
        "actor_blocked_failed_count": int(blocked_failed),
        "green_elapsed_seconds_by_tls": green_elapsed_values,
        "effective_min_green_seconds_by_tls": effective_min_values,
    }
    return mask, diagnostics


def _coerce_phase_id(value: Any) -> int | None:
    try:
        if value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _phase_state_is_actor_stable_green(phase_state: Any) -> bool:
    state = str(phase_state or "")
    return bool(any(signal in ACTOR_STABLE_GREEN_SIGNALS for signal in state)) and not any(
        signal in YELLOW_SIGNALS for signal in state
    )


# ===== original module: training_update.py =====
from collections.abc import Iterable
from typing import Any, Callable

from formal_runtime.training.core import (
    V94_POLICY_ADVANTAGE_SOURCE,
    build_decoupled_actor_value_terms_v94,
    compose_decoupled_actor_value_total_v94,
)
from formal_runtime.training.core import (
    V109_POLICY_ADVANTAGE_SOURCE,
)

V95_POLICY_ADVANTAGE_SOURCE = "state_value_residual_v95_eligibility_event"
DECOUPLED_ACTOR_VALUE_POLICY_ADVANTAGE_SOURCES = frozenset(
    {
        V94_POLICY_ADVANTAGE_SOURCE,
        V95_POLICY_ADVANTAGE_SOURCE,
    }
)


def finite_pearson_correlation(prediction: torch.Tensor, target: torch.Tensor) -> float:
    pred = prediction.detach().float().reshape(-1)
    truth = target.detach().float().reshape(-1)
    if pred.numel() < 2 or pred.shape != truth.shape:
        return 0.0
    if not bool(torch.isfinite(pred).all().item()) or not bool(torch.isfinite(truth).all().item()):
        return 0.0
    pred_centered = pred - pred.mean()
    truth_centered = truth - truth.mean()
    denominator = pred_centered.square().sum().sqrt() * truth_centered.square().sum().sqrt()
    if float(denominator.cpu().item()) <= 1.0e-12:
        return 0.0
    return float((pred_centered * truth_centered).sum().div(denominator).cpu().item())

def summarize_training_update(v):
    r=dict(v); tc=int(r.get("transition_count",0)); ds=int(r.get("dispatch_success_count",0)); no=int(r.get("next_observation_valid_count",0)); nm=int(r.get("non_transition_dispatch_mismatch_count",0))
    ok=bool(tc>0 and ds==tc and no==tc and nm==0 and int(r.get("logits_nan_count",0))==0 and int(r.get("logits_inf_count",0))==0 and int(r.get("values_nan_count",0))==0 and int(r.get("values_inf_count",0))==0 and r.get("actor_loss_finite",False) and r.get("critic_loss_finite",False) and r.get("actor_grad_finite",False) and r.get("critic_grad_finite",False) and r.get("actor_grad_nonzero",False) and r.get("critic_grad_nonzero",False) and r.get("actor_optimizer_step_success",False) and r.get("critic_optimizer_step_success",False) and float(r.get("actor_parameter_delta_abs_sum",0.0))>0.0 and float(r.get("critic_parameter_delta_abs_sum",0.0))>0.0 and r.get("actor_decentralized_input_only",False) and r.get("critic_uses_global_context",False))
    r.update({"transition_count":tc,"dispatch_success_count":ds,"next_observation_valid_count":no,"non_transition_dispatch_mismatch_count":nm,"training_smoke_success":ok}); return r

def _grads(model):
    ss=0.0; finite=True; nonzero=False
    for p in model.parameters():
        if p.grad is None: continue
        g=p.grad.detach(); finite=bool(finite and torch.isfinite(g).all()); ss+=float(g.pow(2).sum()); nonzero=bool(nonzero or float(g.abs().sum())>0.0)
    return math.sqrt(ss),finite,nonzero


def _named_grad_norm(model, name_fragment: str) -> float:
    ss = 0.0
    needle = str(name_fragment)
    for name, param in model.named_parameters():
        if needle not in str(name) or param.grad is None:
            continue
        grad = param.grad.detach()
        if torch.isfinite(grad).all():
            ss += float(grad.pow(2).sum().cpu().item())
    return math.sqrt(ss)

ADVANTAGE_POLICY_TRANSFORMS = ("none", "center", "standardize")
DEFAULT_ADVANTAGE_POLICY_TRANSFORM = "none"
ADVANTAGE_POLICY_TRANSFORM_EPS = 1e-8
V102_RELATIVE_POLICY_UPDATE_MODE = "eligible_selected_vs_rest_logistic_v102"
POLICY_UPDATE_MODES = (
    "vanilla_pg",
    "ppo_clip",
    V102_RELATIVE_POLICY_UPDATE_MODE,
)
DEFAULT_POLICY_UPDATE_MODE = "vanilla_pg"
DEFAULT_PPO_CLIP_COEF = 0.2

CRITIC_TARGET_PROFILES = ("none", "standardize_loss")
DEFAULT_CRITIC_TARGET_PROFILE = "none"
CRITIC_TARGET_PROFILE_EPS = 1e-8


def normalize_critic_target_profile(value) -> str:
    normalized = str(value or DEFAULT_CRITIC_TARGET_PROFILE).strip().lower()
    if normalized not in CRITIC_TARGET_PROFILES:
        supported = ", ".join(CRITIC_TARGET_PROFILES)
        raise ValueError(
            f"Unsupported critic_target_profile={value!r}. Supported: {supported}."
        )
    return normalized


def normalize_advantage_policy_transform(value) -> str:
    normalized = str(value or DEFAULT_ADVANTAGE_POLICY_TRANSFORM).strip().lower()
    if normalized not in ADVANTAGE_POLICY_TRANSFORMS:
        supported = ", ".join(ADVANTAGE_POLICY_TRANSFORMS)
        raise ValueError(
            f"Unsupported advantage_policy_transform={value!r}. Supported: {supported}."
        )
    return normalized


def normalize_policy_update_mode(value) -> str:
    normalized = str(value or DEFAULT_POLICY_UPDATE_MODE).strip().lower()
    if normalized not in POLICY_UPDATE_MODES:
        supported = ", ".join(POLICY_UPDATE_MODES)
        raise ValueError(
            f"Unsupported policy_update_mode={value!r}. Supported: {supported}."
        )
    return normalized


def build_selected_vs_rest_relative_credit_loss(
    *,
    logits: torch.Tensor,
    probabilities: torch.Tensor,
    selected_action_idx: torch.Tensor,
    actor_advantage: torch.Tensor,
    candidate_mask: torch.Tensor,
    actor_row_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, int | float]]:
    if logits.dim() != 2:
        raise ValueError("logits must have shape [N,K].")
    if probabilities.shape != logits.shape or candidate_mask.shape != logits.shape:
        raise ValueError(
            "probabilities and candidate_mask must match logits shape [N,K]."
        )

    row_count, candidate_count = logits.shape
    selected = selected_action_idx.to(logits.device, dtype=torch.long).reshape(-1)
    advantage = actor_advantage.to(logits.device, dtype=logits.dtype).reshape(-1)
    row_mask = actor_row_mask.to(logits.device, dtype=torch.bool).reshape(-1)
    mask = candidate_mask.to(logits.device, dtype=torch.bool)
    probabilities_tensor = probabilities.to(logits.device, dtype=logits.dtype)
    if (
        selected.shape != (row_count,)
        or advantage.shape != (row_count,)
        or row_mask.shape != (row_count,)
    ):
        raise ValueError(
            "selected_action_idx, actor_advantage, and actor_row_mask must have shape [N]."
        )
    if bool(((selected < 0) | (selected >= candidate_count)).any().item()):
        raise ValueError("selected_action_idx contains an out-of-range candidate index.")
    if not bool(torch.isfinite(probabilities_tensor[mask]).all().item()):
        raise ValueError("probabilities must be finite on legal candidates.")
    if not bool(torch.isfinite(advantage[row_mask]).all().item()):
        raise ValueError("actor_advantage must be finite on eligible rows.")

    selected_column = selected[:, None]
    selected_legal = mask.gather(1, selected_column).squeeze(1)
    rest_mask = mask.clone()
    rest_mask.scatter_(1, selected_column, False)
    detached_probabilities = probabilities_tensor.detach()
    rest_probability = torch.where(
        rest_mask,
        detached_probabilities,
        torch.zeros_like(detached_probabilities),
    )
    rest_probability_sum = rest_probability.sum(dim=1)
    detached_advantage = advantage.detach()
    weight = detached_advantage.abs()
    valid_rows = (
        row_mask
        & selected_legal
        & (mask.sum(dim=1) >= 2)
        & (weight > 0.0)
        & (rest_probability_sum > 0.0)
    )
    valid_count = int(valid_rows.sum().detach().cpu().item())
    if valid_count == 0:
        zero_loss = logits.sum() * 0.0
        return zero_loss, {
            "candidate_relative_credit_valid_count": 0,
            "candidate_relative_credit_loss": 0.0,
            "candidate_relative_contrast_mean": 0.0,
            "candidate_relative_wrong_sign_rate": 0.0,
            "candidate_relative_negative_high_confidence_rate": 0.0,
        }

    conditional_rest_weight = rest_probability / rest_probability_sum.clamp_min(
        torch.finfo(logits.dtype).tiny
    )[:, None]
    rest_utility = (
        conditional_rest_weight
        * torch.where(rest_mask, logits, torch.zeros_like(logits))
    ).sum(dim=1)
    selected_utility = logits.gather(1, selected_column).squeeze(1)
    contrast = selected_utility - rest_utility
    valid_contrast = contrast[valid_rows]
    valid_advantage = detached_advantage[valid_rows]
    valid_weight = weight[valid_rows]
    valid_sign = torch.sign(valid_advantage)
    loss = (
        valid_weight * torch.nn.functional.softplus(-valid_sign * valid_contrast)
    ).mean()

    selected_probability = detached_probabilities.gather(
        1, selected_column
    ).squeeze(1)[valid_rows]
    diagnostics = {
        "candidate_relative_credit_valid_count": valid_count,
        "candidate_relative_credit_loss": float(loss.detach().cpu().item()),
        "candidate_relative_contrast_mean": float(
            valid_contrast.detach().mean().cpu().item()
        ),
        "candidate_relative_wrong_sign_rate": float(
            ((valid_sign * valid_contrast.detach()) <= 0.0)
            .to(dtype=torch.float32)
            .mean()
            .cpu()
            .item()
        ),
        "candidate_relative_negative_high_confidence_rate": float(
            ((valid_advantage < 0.0) & (selected_probability >= 0.8))
            .to(dtype=torch.float32)
            .mean()
            .cpu()
            .item()
        ),
    }
    return loss, diagnostics


def assert_finite_update_losses(*, actor_loss, critic_loss) -> None:
    for name, value in (("actor_loss", actor_loss), ("critic_loss", critic_loss)):
        tensor = torch.as_tensor(value)
        if not bool(torch.isfinite(tensor).all().item()):
            raise FloatingPointError(f"Non-finite {name}; optimizer step aborted.")


def assert_finite_update_gradients(
    *,
    actor_will_step: bool,
    critic_will_step: bool,
    actor_grad_finite: bool,
    critic_grad_finite: bool,
) -> None:
    if actor_will_step and not actor_grad_finite:
        raise FloatingPointError(
            "Non-finite actor gradients; optimizer step aborted."
        )
    if critic_will_step and not critic_grad_finite:
        raise FloatingPointError(
            "Non-finite critic gradients; optimizer step aborted."
        )


def normalize_ppo_clip_coef(value) -> float:
    coef = float(DEFAULT_PPO_CLIP_COEF if value is None else value)
    if not math.isfinite(coef) or coef <= 0.0 or coef >= 1.0:
        raise ValueError("ppo_clip_coef must be finite and in (0, 1).")
    return coef


def resolve_standardize_actor_loss_scale(
    advantage_policy_transform: str,
    standardize_actor_loss_scale: float = 1.0,
) -> float:
    normalized = normalize_advantage_policy_transform(advantage_policy_transform)
    scale = float(standardize_actor_loss_scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("standardize_actor_loss_scale must be finite and non-negative.")
    return float(scale if normalized == "standardize" else 1.0)


def _tensor_stat(values: torch.Tensor, stat: str) -> float:
    if values.numel() == 0:
        return 0.0
    detached = values.detach().float()
    if stat == "mean":
        result = detached.mean()
    elif stat == "std":
        result = detached.std(unbiased=False)
    elif stat == "abs_mean":
        result = detached.abs().mean()
    else:
        raise ValueError(f"Unsupported stat={stat!r}.")
    return float(result.cpu().item())



UNAVAILABLE_TRUST_REGION_FIELD = "unavailable"
DEFAULT_LOGIT_DELTA_TRUST_REGION_ENABLED = False
DEFAULT_MAX_LOGIT_DELTA_MEAN = 0.25
DEFAULT_MAX_TOP1_CHANGED_RATE = 0.20
DEFAULT_TRUST_REGION_RETRY_SCALES = "0.5,0.25"
DEFAULT_SOFT_LOGIT_TRUST_REGION_ENABLED = False
DEFAULT_SOFT_TRUST_REGION_MODE = "param_interpolate"
DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN = 0.35
DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE = 0.25
DEFAULT_SOFT_MAX_POLICY_KL_MEAN = 0.008
DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS = "0.75,0.5,0.25,0.1"
DEFAULT_SOFT_TRUST_REGION_MAX_SKIP_RATE = 0.35
TRAFFIC_AWARE_SOFT_TRUST_REGION_MODE = "traffic_aware_param_interpolate"
TRAFFIC_AWARE_BOUNDED_SOFT_TRUST_REGION_MODE = "traffic_aware_bounded_param_interpolate"
DEFAULT_TRAFFIC_AWARE_ACCEPTANCE = False
SOFT_TRUST_REGION_REFERENCE_MODES = ("behavior", "live_pre_update")
DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE = "live_pre_update"
DEFAULT_TRAFFIC_RISK_WORSENED_ALPHAS = "0.5,0.25,0.1"
DEFAULT_TRAFFIC_RISK_NOT_WORSENED_ALPHAS = "1.0,0.75,0.5,0.25"
TRAFFIC_RISK_PROXY_FIELDS = (
    "high_queue_ignored_rate",
    "starvation_risk_action_rate",
    "selected_vs_best_topk_quality_gap",
)
TRAFFIC_AWARE_TRUST_REGION_FIELDS = (
    "traffic_aware_acceptance_enabled",
    "traffic_risk_worsened",
    "traffic_risk_reason",
    "traffic_risk_proxy_available",
    "traffic_risk_proxy_missing_fields",
    "traffic_aware_rescued_count",
    "traffic_aware_rejected_count",
    "traffic_aware_full_accept_count",
    "traffic_aware_interpolated_accept_count",
    "traffic_aware_final_skip_count",
    "logit_delta_before",
    "logit_delta_after",
    "top1_changed_before",
    "top1_changed_after",
    "selected_vs_best_topk_quality_gap_before",
    "selected_vs_best_topk_quality_gap_after",
    "high_queue_ignored_rate_before",
    "high_queue_ignored_rate_after",
    "starvation_risk_action_rate_before",
    "starvation_risk_action_rate_after",
)
LOGIT_TRUST_REGION_MOVEMENT_FIELDS = (
    "policy_kl_mean",
    "policy_kl_max",
    "logit_delta_mean",
    "logit_delta_max",
    "prob_delta_mean",
    "prob_delta_max",
    "top1_changed_rate",
    "top1_top2_margin_before",
    "top1_top2_margin_after",
    "top1_top2_margin_delta",
    "entropy_before",
    "entropy_after",
    "entropy_delta",
    "greedy_prob_before",
    "greedy_prob_after",
    "greedy_prob_delta",
)
SOFT_TRUST_REGION_REFERENCE_FIELDS = (
    "soft_reference_mode",
    "behavior_to_live_pre_policy_kl",
    "behavior_to_live_pre_logit_delta",
    "live_pre_to_proposal_policy_kl",
    "live_pre_to_proposal_logit_delta",
    "live_pre_to_proposal_top1_change",
    "live_pre_to_alpha_policy_kl",
    "live_pre_to_alpha_logit_delta",
    "live_pre_to_alpha_top1_change",
    "pass_logit_delta",
    "pass_top1_change",
    "pass_policy_kl",
    "final_pass",
)


def parse_trust_region_retry_scales(value: str | Iterable[float] | None) -> tuple[float, ...]:
    if value is None:
        return tuple()
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    else:
        parts = list(value)
    scales: list[float] = []
    for part in parts:
        scale = float(part)
        if not math.isfinite(scale) or scale <= 0.0 or scale > 1.0:
            raise ValueError("trust-region retry scales must be finite values in (0, 1].")
        scales.append(float(scale))
    return tuple(scales)


def parse_soft_param_interpolation_alphas(value: str | Iterable[float] | None) -> tuple[float, ...]:
    if value is None:
        value = DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS
    alphas = parse_trust_region_retry_scales(value)
    if not alphas:
        raise ValueError("soft parameter interpolation alphas must not be empty.")
    return alphas


def normalize_soft_trust_region_reference_mode(value: Any) -> str:
    normalized = str(value or DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE).strip().lower()
    if normalized not in SOFT_TRUST_REGION_REFERENCE_MODES:
        supported = ", ".join(SOFT_TRUST_REGION_REFERENCE_MODES)
        raise ValueError(
            f"Unsupported soft_trust_region_reference_mode={value!r}. Supported: {supported}."
        )
    return normalized


def clone_module_parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    return [param.detach().clone() for param in module.parameters()]


def restore_module_parameters(module: torch.nn.Module, snapshots: Iterable[torch.Tensor]) -> None:
    for param, snapshot in zip(module.parameters(), snapshots):
        param.data.copy_(snapshot.to(device=param.device, dtype=param.dtype))


def interpolate_module_parameters(
    module: torch.nn.Module,
    before_snapshots: Iterable[torch.Tensor],
    after_snapshots: Iterable[torch.Tensor],
    *,
    alpha: float,
) -> None:
    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or alpha_value <= 0.0 or alpha_value > 1.0:
        raise ValueError("interpolation alpha must be a finite value in (0, 1].")
    before = list(before_snapshots)
    after = list(after_snapshots)
    params = list(module.parameters())
    if len(params) != len(before) or len(params) != len(after):
        raise ValueError("parameter snapshot lengths must match module parameter count.")
    for param, old, new in zip(params, before, after):
        old_t = old.to(device=param.device, dtype=param.dtype)
        new_t = new.to(device=param.device, dtype=param.dtype)
        param.data.copy_(old_t + alpha_value * (new_t - old_t))


def clone_module_gradients(module: torch.nn.Module) -> list[torch.Tensor | None]:
    return [None if param.grad is None else param.grad.detach().clone() for param in module.parameters()]


def assign_scaled_module_gradients(
    module: torch.nn.Module,
    gradients: Iterable[torch.Tensor | None],
    scale: float,
) -> None:
    params = list(module.parameters())
    grads = list(gradients)
    if len(params) != len(grads):
        raise ValueError("gradient snapshot length must match module parameter count.")
    scale_value = float(scale)
    if not math.isfinite(scale_value):
        raise ValueError("gradient scale must be finite.")
    for param, grad in zip(params, grads):
        if grad is None:
            param.grad = None
        else:
            param.grad = grad.detach().to(device=param.device, dtype=param.dtype).clone()
            param.grad.mul_(scale_value)


def module_parameter_fingerprint(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for param in module.parameters():
        tensor = param.detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _masked_prob_and_logp(logits: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    masked = logits.detach().float().masked_fill(~mask, -1e9)
    return torch.softmax(masked, dim=1), torch.log_softmax(masked, dim=1)


def _top1_top2_margin(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = logits.detach().float().masked_fill(~mask, -1e9)
    sorted_logits = masked.sort(dim=1, descending=True).values
    valid_counts = mask.sum(dim=1)
    if sorted_logits.shape[1] < 2:
        return torch.zeros(masked.shape[0], device=masked.device)
    margin = sorted_logits[:, 0] - sorted_logits[:, 1]
    return torch.where(valid_counts >= 2, margin, torch.zeros_like(margin))


def compute_logit_delta_trust_region_diagnostics(
    *,
    pre_logits: torch.Tensor,
    post_logits: torch.Tensor,
    cand_mask: torch.Tensor,
) -> dict[str, float]:
    mask = cand_mask.to(device=pre_logits.device, dtype=torch.bool)
    pre = pre_logits.detach().float().to(mask.device)
    post = post_logits.detach().float().to(mask.device)
    if pre.shape != post.shape or pre.shape != mask.shape:
        raise ValueError("pre_logits, post_logits, and cand_mask must have matching [N,K] shapes.")
    valid = mask.detach()
    valid_count = max(1, int(valid.sum().cpu().item()))
    abs_delta = (post - pre).abs().masked_select(valid)
    logit_delta_mean = float(abs_delta.sum().cpu().item() / valid_count) if abs_delta.numel() else 0.0
    logit_delta_max = float(abs_delta.max().cpu().item()) if abs_delta.numel() else 0.0

    pre_prob, pre_logp = _masked_prob_and_logp(pre, valid)
    post_prob, post_logp = _masked_prob_and_logp(post, valid)
    prob_delta = (post_prob - pre_prob).abs().masked_select(valid)
    prob_delta_mean = float(prob_delta.sum().cpu().item() / valid_count) if prob_delta.numel() else 0.0
    prob_delta_max = float(prob_delta.max().cpu().item()) if prob_delta.numel() else 0.0
    kl_by_row = (pre_prob * (pre_logp - post_logp)).masked_fill(~valid, 0.0).sum(dim=1)
    pre_entropy_by_row = -(pre_prob * pre_logp).masked_fill(~valid, 0.0).sum(dim=1)
    post_entropy_by_row = -(post_prob * post_logp).masked_fill(~valid, 0.0).sum(dim=1)
    pre_top1 = pre.masked_fill(~valid, -1e9).argmax(dim=1)
    post_top1 = post.masked_fill(~valid, -1e9).argmax(dim=1)
    before_margin = _top1_top2_margin(pre, valid)
    after_margin = _top1_top2_margin(post, valid)
    before_greedy_prob = pre_prob.max(dim=1).values
    after_greedy_prob = post_prob.max(dim=1).values
    return {
        "policy_kl_mean": float(kl_by_row.mean().cpu().item()),
        "policy_kl_max": float(kl_by_row.max().cpu().item()) if kl_by_row.numel() else 0.0,
        "logit_delta_mean": logit_delta_mean,
        "logit_delta_max": logit_delta_max,
        "prob_delta_mean": prob_delta_mean,
        "prob_delta_max": prob_delta_max,
        "top1_changed_rate": float((pre_top1 != post_top1).float().mean().cpu().item()),
        "top1_top2_margin_before": float(before_margin.mean().cpu().item()),
        "top1_top2_margin_after": float(after_margin.mean().cpu().item()),
        "top1_top2_margin_delta": float((after_margin - before_margin).mean().cpu().item()),
        "entropy_before": float(pre_entropy_by_row.mean().cpu().item()),
        "entropy_after": float(post_entropy_by_row.mean().cpu().item()),
        "entropy_delta": float((post_entropy_by_row - pre_entropy_by_row).mean().cpu().item()),
        "greedy_prob_before": float(before_greedy_prob.mean().cpu().item()),
        "greedy_prob_after": float(after_greedy_prob.mean().cpu().item()),
        "greedy_prob_delta": float((after_greedy_prob - before_greedy_prob).mean().cpu().item()),
    }


def _trust_value(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _movement_passes_trust_region(
    diagnostics: dict[str, Any],
    *,
    max_logit_delta_mean: float,
    max_top1_changed_rate: float,
) -> bool:
    logit_delta = _trust_value(diagnostics.get("logit_delta_mean"))
    top1_changed = _trust_value(diagnostics.get("top1_changed_rate"))
    if logit_delta is None or top1_changed is None:
        return False
    return bool(logit_delta <= float(max_logit_delta_mean) and top1_changed <= float(max_top1_changed_rate))


def _soft_trust_region_threshold_pass_flags(
    diagnostics: dict[str, Any],
    *,
    max_logit_delta_mean: float,
    max_top1_changed_rate: float,
    max_policy_kl_mean: float,
) -> dict[str, bool]:
    logit_delta = _trust_value(diagnostics.get("logit_delta_mean"))
    top1_changed = _trust_value(diagnostics.get("top1_changed_rate"))
    policy_kl = _trust_value(diagnostics.get("policy_kl_mean"))
    pass_logit_delta = bool(logit_delta is not None and logit_delta <= float(max_logit_delta_mean))
    pass_top1_change = bool(top1_changed is not None and top1_changed <= float(max_top1_changed_rate))
    pass_policy_kl = bool(policy_kl is not None and policy_kl <= float(max_policy_kl_mean))
    final_pass = bool(logit_delta is not None and top1_changed is not None and policy_kl is not None and pass_logit_delta and pass_top1_change and pass_policy_kl)
    return {
        "pass_logit_delta": pass_logit_delta,
        "pass_top1_change": pass_top1_change,
        "pass_policy_kl": pass_policy_kl,
        "final_pass": final_pass,
    }


def _movement_passes_soft_trust_region(
    diagnostics: dict[str, Any],
    *,
    max_logit_delta_mean: float,
    max_top1_changed_rate: float,
    max_policy_kl_mean: float,
) -> bool:
    return bool(
        _soft_trust_region_threshold_pass_flags(
            diagnostics,
            max_logit_delta_mean=max_logit_delta_mean,
            max_top1_changed_rate=max_top1_changed_rate,
            max_policy_kl_mean=max_policy_kl_mean,
        )["final_pass"]
    )


def compute_soft_trust_region_reference_diagnostics(
    *,
    behavior_logits: torch.Tensor,
    live_pre_update_logits: torch.Tensor,
    proposal_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    reference_mode: str = DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE,
    max_logit_delta_mean: float = DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN,
    max_top1_changed_rate: float = DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE,
    max_policy_kl_mean: float = DEFAULT_SOFT_MAX_POLICY_KL_MEAN,
) -> dict[str, Any]:
    normalized_reference_mode = normalize_soft_trust_region_reference_mode(reference_mode)
    behavior_to_live_pre = compute_logit_delta_trust_region_diagnostics(
        pre_logits=behavior_logits,
        post_logits=live_pre_update_logits,
        cand_mask=cand_mask,
    )
    live_pre_to_proposal = compute_logit_delta_trust_region_diagnostics(
        pre_logits=live_pre_update_logits,
        post_logits=proposal_logits,
        cand_mask=cand_mask,
    )
    live_pre_to_alpha = compute_logit_delta_trust_region_diagnostics(
        pre_logits=live_pre_update_logits,
        post_logits=candidate_logits,
        cand_mask=cand_mask,
    )
    active_pre_logits = behavior_logits if normalized_reference_mode == "behavior" else live_pre_update_logits
    active_reference_diagnostics = compute_logit_delta_trust_region_diagnostics(
        pre_logits=active_pre_logits,
        post_logits=candidate_logits,
        cand_mask=cand_mask,
    )
    threshold_flags = _soft_trust_region_threshold_pass_flags(
        active_reference_diagnostics,
        max_logit_delta_mean=max_logit_delta_mean,
        max_top1_changed_rate=max_top1_changed_rate,
        max_policy_kl_mean=max_policy_kl_mean,
    )
    return {
        **active_reference_diagnostics,
        "soft_reference_mode": normalized_reference_mode,
        "behavior_to_live_pre_policy_kl": float(behavior_to_live_pre.get("policy_kl_mean", 0.0)),
        "behavior_to_live_pre_logit_delta": float(behavior_to_live_pre.get("logit_delta_mean", 0.0)),
        "live_pre_to_proposal_policy_kl": float(live_pre_to_proposal.get("policy_kl_mean", 0.0)),
        "live_pre_to_proposal_logit_delta": float(live_pre_to_proposal.get("logit_delta_mean", 0.0)),
        "live_pre_to_proposal_top1_change": float(live_pre_to_proposal.get("top1_changed_rate", 0.0)),
        "live_pre_to_alpha_policy_kl": float(live_pre_to_alpha.get("policy_kl_mean", 0.0)),
        "live_pre_to_alpha_logit_delta": float(live_pre_to_alpha.get("logit_delta_mean", 0.0)),
        "live_pre_to_alpha_top1_change": float(live_pre_to_alpha.get("top1_changed_rate", 0.0)),
        **threshold_flags,
    }


def _normalise_attempt_row(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for field in (*LOGIT_TRUST_REGION_MOVEMENT_FIELDS, *SOFT_TRUST_REGION_REFERENCE_FIELDS):
        out.setdefault(field, UNAVAILABLE_TRUST_REGION_FIELD)
    return out



def _traffic_proxy_state(proxy_values: dict[str, Any] | None) -> dict[str, Any]:
    values: dict[str, float | None] = {}
    missing: list[str] = []
    proxy_values = dict(proxy_values or {})
    for field in TRAFFIC_RISK_PROXY_FIELDS:
        value = _trust_value(proxy_values.get(field))
        values[field] = value
        if value is None:
            missing.append(field)
    return {
        "available": not missing,
        "missing_fields": tuple(missing),
        "values": values,
    }


def _traffic_risk_state(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    small_eps: float,
) -> dict[str, Any]:
    before_state = _traffic_proxy_state(before)
    after_state = _traffic_proxy_state(after)
    missing_fields = tuple(sorted(set(before_state["missing_fields"]) | set(after_state["missing_fields"])))
    available = bool(before_state["available"] and after_state["available"])
    if not available:
        return {
            "available": False,
            "worsened": False,
            "reason": "traffic_proxy_missing",
            "missing_fields": missing_fields,
            "before_values": before_state["values"],
            "after_values": after_state["values"],
        }
    reasons: list[str] = []
    eps = float(small_eps)
    for field in TRAFFIC_RISK_PROXY_FIELDS:
        before_value = before_state["values"][field]
        after_value = after_state["values"][field]
        if before_value is None or after_value is None:
            continue
        if float(after_value) - float(before_value) > eps:
            reasons.append(f"{field}_worsened")
    return {
        "available": True,
        "worsened": bool(reasons),
        "reason": ";".join(reasons) if reasons else "traffic_risk_not_worsened",
        "missing_fields": tuple(),
        "before_values": before_state["values"],
        "after_values": after_state["values"],
    }


def _traffic_value_or_unavailable(values: dict[str, Any], field: str) -> Any:
    value = values.get(field)
    return UNAVAILABLE_TRUST_REGION_FIELD if value is None else float(value)



def run_soft_logit_trust_region_param_interpolation(
    *,
    initial_diagnostics: dict[str, Any],
    interpolation_alphas: str | Iterable[float] | None = DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS,
    diagnostics_for_alpha: Callable[[float], dict[str, Any]],
    max_logit_delta_mean: float = DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN,
    max_top1_changed_rate: float = DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE,
    max_policy_kl_mean: float = DEFAULT_SOFT_MAX_POLICY_KL_MEAN,
    traffic_aware_acceptance: bool = DEFAULT_TRAFFIC_AWARE_ACCEPTANCE,
    traffic_risk_before: dict[str, Any] | None = None,
    traffic_risk_after: dict[str, Any] | None = None,
    traffic_risk_worsened_alphas: str | Iterable[float] | None = DEFAULT_TRAFFIC_RISK_WORSENED_ALPHAS,
    traffic_risk_not_worsened_alphas: str | Iterable[float] | None = DEFAULT_TRAFFIC_RISK_NOT_WORSENED_ALPHAS,
    traffic_risk_small_eps: float = 1e-8,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    initial = _normalise_attempt_row(dict(initial_diagnostics))
    initial_pass = _movement_passes_soft_trust_region(
        initial,
        max_logit_delta_mean=float(max_logit_delta_mean),
        max_top1_changed_rate=float(max_top1_changed_rate),
        max_policy_kl_mean=float(max_policy_kl_mean),
    )
    traffic_enabled = bool(traffic_aware_acceptance)
    traffic_state = _traffic_risk_state(
        traffic_risk_before,
        traffic_risk_after,
        small_eps=float(traffic_risk_small_eps),
    ) if traffic_enabled else {
        "available": False,
        "worsened": False,
        "reason": "traffic_aware_disabled",
        "missing_fields": tuple(TRAFFIC_RISK_PROXY_FIELDS),
        "before_values": {field: None for field in TRAFFIC_RISK_PROXY_FIELDS},
        "after_values": {field: None for field in TRAFFIC_RISK_PROXY_FIELDS},
    }
    traffic_available = bool(traffic_state["available"])
    traffic_worsened = bool(traffic_state["worsened"])
    traffic_missing_fields = ",".join(str(field) for field in traffic_state["missing_fields"])

    def _traffic_counts(final_action: str) -> dict[str, int]:
        active = int(1 if traffic_enabled and traffic_available else 0)
        bounded_interpolated_actions = {
            "traffic_aware_interpolated_applied",
            "traffic_aware_bounded_interpolated_applied",
        }
        traffic_skip_actions = {"skipped", "traffic_aware_bounded_skip_over_cap"}
        return {
            "traffic_aware_rescued_count": int(active and final_action in bounded_interpolated_actions),
            "traffic_aware_rejected_count": int(active and final_action in traffic_skip_actions),
            "traffic_aware_full_accept_count": int(active and final_action == "traffic_aware_full_accept"),
            "traffic_aware_interpolated_accept_count": int(active and final_action in bounded_interpolated_actions),
            "traffic_aware_final_skip_count": int(active and final_action in traffic_skip_actions),
        }

    def _augment_row(row: dict[str, Any], diagnostics: dict[str, Any], final_action: str = "") -> dict[str, Any]:
        out = dict(row)
        out.update({
            "traffic_aware_acceptance_enabled": bool(traffic_enabled),
            "traffic_risk_worsened": bool(traffic_worsened) if traffic_available else False,
            "traffic_risk_reason": str(traffic_state["reason"]),
            "traffic_risk_proxy_available": bool(traffic_available),
            "traffic_risk_proxy_missing_fields": traffic_missing_fields or UNAVAILABLE_TRUST_REGION_FIELD,
            "logit_delta_before": 0.0,
            "logit_delta_after": diagnostics.get("logit_delta_mean", UNAVAILABLE_TRUST_REGION_FIELD),
            "top1_changed_before": 0.0,
            "top1_changed_after": diagnostics.get("top1_changed_rate", UNAVAILABLE_TRUST_REGION_FIELD),
            "selected_vs_best_topk_quality_gap_before": _traffic_value_or_unavailable(
                traffic_state["before_values"], "selected_vs_best_topk_quality_gap"
            ),
            "selected_vs_best_topk_quality_gap_after": _traffic_value_or_unavailable(
                traffic_state["after_values"], "selected_vs_best_topk_quality_gap"
            ),
            "high_queue_ignored_rate_before": _traffic_value_or_unavailable(
                traffic_state["before_values"], "high_queue_ignored_rate"
            ),
            "high_queue_ignored_rate_after": _traffic_value_or_unavailable(
                traffic_state["after_values"], "high_queue_ignored_rate"
            ),
            "starvation_risk_action_rate_before": _traffic_value_or_unavailable(
                traffic_state["before_values"], "starvation_risk_action_rate"
            ),
            "starvation_risk_action_rate_after": _traffic_value_or_unavailable(
                traffic_state["after_values"], "starvation_risk_action_rate"
            ),
            **_traffic_counts(final_action),
        })
        return out

    def _result(
        *,
        passed: bool,
        final_action: str,
        skip_reason: str,
        final_alpha: float,
        rescued: bool,
        rejected: bool,
        final_diagnostics: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "soft_trust_region_pass": bool(passed),
            "final_action": str(final_action),
            "skip_reason": str(skip_reason),
            "final_alpha": float(final_alpha),
            "rescued_by_interpolation": bool(rescued),
            "soft_trust_region_rejected": bool(rejected),
            "attempt_rows": rows,
            "final_diagnostics": final_diagnostics,
            "traffic_aware_acceptance_enabled": bool(traffic_enabled),
            "traffic_risk_proxy_available": bool(traffic_available),
            "traffic_risk_worsened": bool(traffic_worsened) if traffic_available else False,
            "traffic_risk_reason": str(traffic_state["reason"]),
            "traffic_risk_proxy_missing_fields": traffic_missing_fields or UNAVAILABLE_TRUST_REGION_FIELD,
            **_traffic_counts(final_action),
        }

    initial_row = {
        **initial,
        "attempt_index": 0,
        "attempt_alpha": 1.0,
        "initial_update_pass": bool(initial_pass),
        "interpolation_attempted": False,
        "interpolated_update_pass": UNAVAILABLE_TRUST_REGION_FIELD,
        "rescued_by_interpolation": False,
        "soft_trust_region_rejected": bool(not initial_pass),
    }

    if traffic_enabled and traffic_available and not traffic_worsened:
        if initial_pass:
            final_action = "traffic_aware_cap_checked_applied"
            rows.append(_augment_row({**initial_row, "soft_trust_region_rejected": False}, initial, final_action))
            return _result(
                passed=True,
                final_action=final_action,
                skip_reason="",
                final_alpha=1.0,
                rescued=False,
                rejected=False,
                final_diagnostics=initial,
            )

        rows.append(_augment_row(initial_row, initial, ""))
        bounded_alpha = 0.75
        diagnostics = _normalise_attempt_row(dict(diagnostics_for_alpha(bounded_alpha)))
        bounded_pass = _movement_passes_soft_trust_region(
            diagnostics,
            max_logit_delta_mean=float(max_logit_delta_mean),
            max_top1_changed_rate=float(max_top1_changed_rate),
            max_policy_kl_mean=float(max_policy_kl_mean),
        )
        final_action = (
            "traffic_aware_bounded_interpolated_applied"
            if bounded_pass
            else "traffic_aware_bounded_skip_over_cap"
        )
        row = {
            **diagnostics,
            "attempt_index": 1,
            "attempt_alpha": bounded_alpha,
            "initial_update_pass": False,
            "interpolation_attempted": True,
            "interpolated_update_pass": bool(bounded_pass),
            "rescued_by_interpolation": bool(bounded_pass),
            "soft_trust_region_rejected": bool(not bounded_pass),
        }
        rows.append(_augment_row(row, diagnostics, final_action))
        return _result(
            passed=bool(bounded_pass),
            final_action=final_action,
            skip_reason="" if bounded_pass else "traffic_aware_bounded_skip_over_cap",
            final_alpha=bounded_alpha,
            rescued=bool(bounded_pass),
            rejected=bool(not bounded_pass),
            final_diagnostics=diagnostics,
        )

    if initial_pass:
        final_action = "applied"
        rows.append(_augment_row({**initial_row, "soft_trust_region_rejected": False}, initial, final_action))
        return _result(
            passed=True,
            final_action=final_action,
            skip_reason="",
            final_alpha=1.0,
            rescued=False,
            rejected=False,
            final_diagnostics=initial,
        )

    rows.append(_augment_row(initial_row, initial, ""))
    selected_alphas = parse_soft_param_interpolation_alphas(interpolation_alphas)

    for attempt_index, alpha in enumerate(selected_alphas, start=1):
        diagnostics = _normalise_attempt_row(dict(diagnostics_for_alpha(float(alpha))))
        passed = _movement_passes_soft_trust_region(
            diagnostics,
            max_logit_delta_mean=float(max_logit_delta_mean),
            max_top1_changed_rate=float(max_top1_changed_rate),
            max_policy_kl_mean=float(max_policy_kl_mean),
        )
        final_action = "interpolated_applied" if passed else ""
        row = {
            **diagnostics,
            "attempt_index": int(attempt_index),
            "attempt_alpha": float(alpha),
            "initial_update_pass": False,
            "interpolation_attempted": True,
            "interpolated_update_pass": bool(passed),
            "rescued_by_interpolation": bool(passed),
            "soft_trust_region_rejected": bool(not passed),
        }
        rows.append(_augment_row(row, diagnostics, final_action if passed else ""))
        if passed:
            return _result(
                passed=True,
                final_action=final_action,
                skip_reason="",
                final_alpha=float(alpha),
                rescued=True,
                rejected=False,
                final_diagnostics=diagnostics,
            )

    if rows:
        rows[-1].update(_traffic_counts("skipped"))
    return _result(
        passed=False,
        final_action="skipped",
        skip_reason="soft_trust_region_reject",
        final_alpha=0.0,
        rescued=False,
        rejected=True,
        final_diagnostics=_normalise_attempt_row(dict(rows[-1] if rows else initial)),
    )

def run_logit_delta_trust_region_attempts(
    *,
    attempt_fn: Callable[[float], dict[str, Any]],
    max_logit_delta_mean: float = DEFAULT_MAX_LOGIT_DELTA_MEAN,
    max_top1_changed_rate: float = DEFAULT_MAX_TOP1_CHANGED_RATE,
    retry_scales: str | Iterable[float] | None = DEFAULT_TRUST_REGION_RETRY_SCALES,
) -> dict[str, Any]:
    scales = (1.0, *parse_trust_region_retry_scales(retry_scales))
    rows: list[dict[str, Any]] = []
    final_row: dict[str, Any] | None = None
    for attempt_index, scale in enumerate(scales):
        diagnostics = _normalise_attempt_row(dict(attempt_fn(float(scale))))
        passed = _movement_passes_trust_region(
            diagnostics,
            max_logit_delta_mean=float(max_logit_delta_mean),
            max_top1_changed_rate=float(max_top1_changed_rate),
        )
        row = {
            **diagnostics,
            "attempt_index": int(attempt_index),
            "attempt_scale": float(scale),
            "trust_region_pass": bool(passed),
            "trust_region_rejected": bool(not passed),
        }
        rows.append(row)
        final_row = row
        if passed:
            return {
                "trust_region_pass": True,
                "final_action": "applied",
                "skip_reason": "",
                "retry_count": int(attempt_index),
                "attempt_rows": rows,
                "final_diagnostics": diagnostics,
            }
    return {
        "trust_region_pass": False,
        "final_action": "skipped",
        "skip_reason": "trust_region_reject",
        "retry_count": max(0, len(scales) - 1),
        "attempt_rows": rows,
        "final_diagnostics": _normalise_attempt_row(dict(final_row or {})),
    }


def _build_critic_loss_for_profile(
    *,
    valid_values: torch.Tensor,
    valid_targets: torch.Tensor,
    profile: str,
) -> tuple[torch.Tensor, dict]:
    normalized = normalize_critic_target_profile(profile)
    raw_loss = (valid_values - valid_targets).pow(2).mean()
    diagnostics = {
        "critic_target_profile": normalized,
        "critic_target_center": _tensor_stat(valid_targets, "mean"),
        "critic_target_scale": 1.0,
        "critic_target_fallback": "",
        "critic_loss_raw": float(raw_loss.detach().cpu().item()),
    }
    if normalized == "none":
        return raw_loss, diagnostics

    target_std = valid_targets.detach().float().std(unbiased=False)
    if (not bool(torch.isfinite(target_std).item())) or float(target_std.cpu().item()) <= CRITIC_TARGET_PROFILE_EPS:
        diagnostics["critic_target_fallback"] = (
            "nonfinite_std" if not bool(torch.isfinite(target_std).item()) else "std_too_small"
        )
        return raw_loss, diagnostics

    center = valid_targets.detach().float().mean().to(valid_targets.device, dtype=valid_targets.dtype)
    scale = target_std.to(valid_targets.device, dtype=valid_targets.dtype) + CRITIC_TARGET_PROFILE_EPS
    normalized_values = (valid_values - center) / scale
    normalized_targets = (valid_targets - center) / scale
    diagnostics["critic_target_scale"] = float(scale.detach().cpu().item())
    return (normalized_values - normalized_targets).pow(2).mean(), diagnostics


def _build_advantage_policy_signal(
    *,
    raw_advantage: torch.Tensor,
    actor_mask_tensor: torch.Tensor,
    transform: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    normalized = normalize_advantage_policy_transform(transform)
    raw_actor_advantage = raw_advantage[actor_mask_tensor]
    policy_actor_advantage = raw_actor_advantage
    fallback = ""
    valid_count = int(raw_actor_advantage.numel())

    if valid_count == 0:
        fallback = "zero_valid_count"
        policy_actor_advantage = raw_actor_advantage
    elif normalized == "center":
        policy_actor_advantage = raw_actor_advantage - raw_actor_advantage.mean()
    elif normalized == "standardize":
        centered = raw_actor_advantage - raw_actor_advantage.mean()
        std = raw_actor_advantage.detach().float().std(unbiased=False)
        if (not bool(torch.isfinite(std).item())) or float(std.cpu().item()) <= ADVANTAGE_POLICY_TRANSFORM_EPS:
            fallback = "nonfinite_std" if not bool(torch.isfinite(std).item()) else "std_too_small"
            policy_actor_advantage = centered
        else:
            policy_actor_advantage = centered / (std.to(raw_actor_advantage.device, dtype=raw_actor_advantage.dtype) + ADVANTAGE_POLICY_TRANSFORM_EPS)

    policy_advantage = torch.zeros_like(raw_advantage)
    if valid_count > 0:
        policy_advantage[actor_mask_tensor] = policy_actor_advantage

    diagnostics = {
        "advantage_policy_transform": normalized,
        "raw_actor_advantage_mean": _tensor_stat(raw_actor_advantage, "mean"),
        "raw_actor_advantage_std": _tensor_stat(raw_actor_advantage, "std"),
        "raw_actor_advantage_abs_mean": _tensor_stat(raw_actor_advantage, "abs_mean"),
        "policy_actor_advantage_mean": _tensor_stat(policy_actor_advantage, "mean"),
        "policy_actor_advantage_std": _tensor_stat(policy_actor_advantage, "std"),
        "policy_actor_advantage_abs_mean": _tensor_stat(policy_actor_advantage, "abs_mean"),
        "advantage_transform_fallback": fallback,
        "advantage_transform_valid_count": valid_count,
    }
    return policy_advantage, raw_actor_advantage, policy_actor_advantage, diagnostics


def run_actor_critic_update_step(
    *,
    logits,
    values,
    cand_mask,
    action_idx,
    target_returns,
    agent_mask,
    entropy_coef,
    value_coef,
    actor_loss_mask=None,
    critic_loss_mask=None,
    advantage_policy_transform: str = DEFAULT_ADVANTAGE_POLICY_TRANSFORM,
    actor_loss_scale: float = 1.0,
    policy_update_mode: str = DEFAULT_POLICY_UPDATE_MODE,
    rollout_old_logp=None,
    ppo_clip_coef: float = DEFAULT_PPO_CLIP_COEF,
    selected_action_values=None,
    executed_action_advantages=None,
    executed_action_advantage_loss_mask=None,
    executed_action_advantage_loss_weight: float = 0.0,
    selected_candidate_advantages=None,
    selected_candidate_advantage_loss_mask=None,
    selected_candidate_advantage_loss_weight: float = 0.0,
    selected_candidate_advantage_target_override=None,
    policy_advantage_target_override=None,
    selected_joint_action_values=None,
    selected_joint_action_value_loss_weight: float = 0.0,
    policy_advantage_source: str = "state_value_residual",
    candidate_action_values=None,
    counterfactual_candidate_advantages=None,
    candidate_action_q_loss_weight: float = 0.0,
    candidate_action_q_target_mode: str = "return",
    candidate_action_q_group_ids=None,
    candidate_advantage_actor_loss_weight: float = 0.0,
    candidate_distill_kl_loss_weight: float = 0.0,
    candidate_distill_temperature: float = 1.0,
    candidate_distill_weight=None,
    candidate_distill_calibration_mode: str = "none",
    candidate_distill_calibration_min_scale: float = 1.0e-6,
    execution_match_weight=None,
    selected_action_value_aux_loss_weight: float = 0.0,
    selected_candidate_quality_pred=None,
    selected_candidate_quality_target=None,
    selected_candidate_quality_aux_loss_weight: float = 0.0,
    candidate_quality_rank_targets=None,
    candidate_quality_rank_mask=None,
    candidate_quality_rank_loss_weight: float = 0.0,
    candidate_quality_rank_temperature: float = 0.20,
    critic_target_profile: str = DEFAULT_CRITIC_TARGET_PROFILE,
    candidate_dynamics_pred=None,
    candidate_dynamics_target=None,
    candidate_dynamics_valid_mask=None,
    movement_factual_pred=None,
    movement_factual_target=None,
    movement_factual_baseline=None,
    movement_factual_valid_mask=None,
    movement_factual_scale=None,
    candidate_dynamics_aux_loss_weight: float = 0.0,
    bounded_residual_logits=None,
    residual_saturation_penalty_weight: float = 0.0,
    residual_saturation_threshold: float = 0.95,
    unicomm_arrival_pred=None,
    unicomm_arrival_target=None,
    unicomm_arrival_valid_mask=None,
    unicomm_aux_loss_weight: float = 0.0,
):
    if logits.dim() != 2 or values.dim() != 1:
        raise ValueError("logits must be [N,K] and values must be [N].")
    mask = cand_mask.to(logits.device, dtype=torch.bool)
    action = action_idx.to(logits.device, dtype=torch.long).reshape(-1)
    agent_mask_tensor = agent_mask.to(logits.device, dtype=torch.bool).reshape(-1)
    targets = target_returns.to(logits.device, dtype=logits.dtype).reshape(-1)
    if actor_loss_mask is None:
        actor_mask_tensor = agent_mask_tensor
    else:
        actor_mask_tensor = (
            actor_loss_mask.to(logits.device, dtype=torch.bool).reshape(-1)
            & agent_mask_tensor
        )
    if critic_loss_mask is None:
        critic_mask_tensor = agent_mask_tensor
    else:
        critic_mask_tensor = (
            critic_loss_mask.to(logits.device, dtype=torch.bool).reshape(-1)
            & agent_mask_tensor
        )
    if (
        mask.shape != logits.shape
        or values.shape != targets.shape
        or values.shape != agent_mask_tensor.shape
        or action.shape != values.shape
        or actor_mask_tensor.shape != values.shape
        or critic_mask_tensor.shape != values.shape
    ):
        raise ValueError("actor-critic tensors have incompatible shapes.")

    masked_logits = logits.masked_fill(~mask, -1e9)
    logp = torch.log_softmax(masked_logits, dim=1)
    prob = torch.softmax(masked_logits, dim=1)
    selected = logp.gather(1, action[:, None]).squeeze(1)
    selected_valid = mask.gather(1, action[:, None]).squeeze(1)
    entropy = -(prob * logp).masked_fill(~mask, 0.0).sum(dim=1)

    normalized_actor_advantage_source = str(
        policy_advantage_source or "state_value_residual"
    ).strip().lower()
    if normalized_actor_advantage_source not in {
        "state_value_residual",
        "executed_joint_action_advantage_v83",
        "selected_candidate_advantage_v87",
        "selected_candidate_advantage_v88",
        "selected_coma_advantage_v89",
        "selected_adjacent_baseline_advantage_v90",
        "selected_joint_dueling_advantage_v91",
        "state_value_residual_with_unified_joint_q_v92",
        "state_value_residual_with_unified_joint_q_v93_event",
        V94_POLICY_ADVANTAGE_SOURCE,
        V95_POLICY_ADVANTAGE_SOURCE,
        V109_POLICY_ADVANTAGE_SOURCE,
    }:
        raise ValueError(
            "policy_advantage_source must be 'state_value_residual', "
            "'executed_joint_action_advantage_v83', or "
            "'selected_candidate_advantage_v87', or "
            "'selected_candidate_advantage_v88', or "
            "'selected_coma_advantage_v89', or "
            "'selected_adjacent_baseline_advantage_v90', or "
            "'selected_joint_dueling_advantage_v91', or "
            "'state_value_residual_with_unified_joint_q_v92', or "
            "'state_value_residual_with_unified_joint_q_v93_event', or "
            f"'{V94_POLICY_ADVANTAGE_SOURCE}', or "
            f"'{V95_POLICY_ADVANTAGE_SOURCE}', or "
            f"'{V109_POLICY_ADVANTAGE_SOURCE}'."
        )
    valid_values = values[agent_mask_tensor]
    valid_targets = targets[agent_mask_tensor]
    uses_decoupled_actor_value_objective = (
        normalized_actor_advantage_source
        in DECOUPLED_ACTOR_VALUE_POLICY_ADVANTAGE_SOURCES
    )
    if uses_decoupled_actor_value_objective:
        v94_terms = build_decoupled_actor_value_terms_v94(
            values=values,
            target_returns=targets,
            agent_mask=agent_mask_tensor,
            critic_loss_mask=critic_mask_tensor,
            value_coef=float(value_coef),
            critic_target_profile=critic_target_profile,
            selected_joint_action_value_loss_weight=float(
                selected_joint_action_value_loss_weight
            ),
            auxiliary_loss_weights={
                "executed_action_advantage_loss_weight": executed_action_advantage_loss_weight,
                "selected_candidate_advantage_loss_weight": selected_candidate_advantage_loss_weight,
                "candidate_action_q_loss_weight": candidate_action_q_loss_weight,
                "candidate_advantage_actor_loss_weight": candidate_advantage_actor_loss_weight,
                "candidate_distill_kl_loss_weight": candidate_distill_kl_loss_weight,
                "selected_action_value_aux_loss_weight": selected_action_value_aux_loss_weight,
                "selected_candidate_quality_aux_loss_weight": selected_candidate_quality_aux_loss_weight,
                "candidate_quality_rank_loss_weight": candidate_quality_rank_loss_weight,
                "candidate_dynamics_aux_loss_weight": candidate_dynamics_aux_loss_weight,
                "residual_saturation_penalty_weight": residual_saturation_penalty_weight,
                "unicomm_aux_loss_weight": unicomm_aux_loss_weight,
            },
        )
        critic_loss = v94_terms["value_loss"]
        state_value_residual = v94_terms["raw_policy_advantage"]
        critic_target_diagnostics = {
            "critic_target_profile": "none",
            "critic_target_center": _tensor_stat(
                targets[critic_mask_tensor], "mean"
            ),
            "critic_target_scale": 1.0,
            "critic_target_fallback": "",
            "critic_loss_raw": float(critic_loss.detach().cpu().item()),
        }
    else:
        critic_loss, critic_target_diagnostics = _build_critic_loss_for_profile(
            valid_values=values[critic_mask_tensor],
            valid_targets=targets[critic_mask_tensor],
            profile=critic_target_profile,
        )
        state_value_residual = targets - values.detach()
    executed_action_advantage_loss_weight_value = float(
        executed_action_advantage_loss_weight
    )
    if (
        not math.isfinite(executed_action_advantage_loss_weight_value)
        or executed_action_advantage_loss_weight_value < 0.0
    ):
        raise ValueError(
            "executed_action_advantage_loss_weight must be finite and non-negative."
        )
    executed_action_advantage_target = state_value_residual.detach()
    if executed_action_advantage_loss_mask is None:
        executed_action_advantage_mask_tensor = agent_mask_tensor
    else:
        executed_action_advantage_mask_tensor = (
            executed_action_advantage_loss_mask.to(
                logits.device, dtype=torch.bool
            ).reshape(-1)
            & agent_mask_tensor
        )
        if executed_action_advantage_mask_tensor.shape != values.shape:
            raise ValueError(
                "executed_action_advantage_loss_mask must have shape [N]."
            )
    executed_action_advantage_loss_valid_count = 0
    executed_action_advantage_pred_mean = 0.0
    executed_action_advantage_pred_std = 0.0
    executed_action_advantage_target_mean = 0.0
    executed_action_advantage_target_std = 0.0
    executed_action_advantage_target_correlation = 0.0
    executed_action_advantage_mae = 0.0
    if executed_action_advantages is None:
        if (
            normalized_actor_advantage_source
            == "executed_joint_action_advantage_v83"
            or executed_action_advantage_loss_weight_value > 0.0
        ):
            raise ValueError(
                "executed_action_advantages are required for the V83 advantage path."
            )
        executed_action_advantage_loss = critic_loss * 0.0
        raw_advantage = state_value_residual
    else:
        executed_action_advantage_tensor = executed_action_advantages.to(
            logits.device, dtype=logits.dtype
        ).reshape(-1)
        if executed_action_advantage_tensor.shape != values.shape:
            raise ValueError("executed_action_advantages must have shape [N].")
        valid_prediction = executed_action_advantage_tensor[
            executed_action_advantage_mask_tensor
        ]
        valid_advantage_target = executed_action_advantage_target[
            executed_action_advantage_mask_tensor
        ]
        if not bool(torch.isfinite(valid_prediction).all().detach().cpu().item()):
            raise ValueError("executed_action_advantages must be finite on active TLSs.")
        executed_action_advantage_loss_valid_count = int(valid_prediction.numel())
        if executed_action_advantage_loss_valid_count == 0:
            executed_action_advantage_loss = executed_action_advantage_tensor.sum() * 0.0
        else:
            executed_action_advantage_loss = (
                valid_prediction - valid_advantage_target
            ).pow(2).mean()
        if executed_action_advantage_loss_valid_count > 0:
            detached_prediction = valid_prediction.detach()
            detached_target = valid_advantage_target.detach()
            executed_action_advantage_pred_mean = float(
                detached_prediction.mean().cpu().item()
            )
            executed_action_advantage_pred_std = float(
                detached_prediction.std(unbiased=False).cpu().item()
            )
            executed_action_advantage_target_mean = float(
                detached_target.mean().cpu().item()
            )
            executed_action_advantage_target_std = float(
                detached_target.std(unbiased=False).cpu().item()
            )
            executed_action_advantage_mae = float(
                (detached_prediction - detached_target).abs().mean().cpu().item()
            )
            if (
                executed_action_advantage_loss_valid_count >= 2
                and executed_action_advantage_pred_std > 1.0e-8
                and executed_action_advantage_target_std > 1.0e-8
            ):
                executed_action_advantage_target_correlation = float(
                    torch.corrcoef(
                        torch.stack([detached_prediction, detached_target])
                    )[0, 1].cpu().item()
                )
        raw_advantage = (
            executed_action_advantage_tensor.detach()
            if normalized_actor_advantage_source
            == "executed_joint_action_advantage_v83"
            else state_value_residual
        )
    selected_candidate_advantage_loss_weight_value = float(
        selected_candidate_advantage_loss_weight
    )
    if (
        not math.isfinite(selected_candidate_advantage_loss_weight_value)
        or selected_candidate_advantage_loss_weight_value < 0.0
    ):
        raise ValueError(
            "selected_candidate_advantage_loss_weight must be finite "
            "and non-negative."
        )
    selected_candidate_advantage_target_override_used = False
    if selected_candidate_advantage_target_override is not None:
        override_target = selected_candidate_advantage_target_override.to(
            logits.device, dtype=logits.dtype
        ).reshape(-1)
        if override_target.shape != values.shape:
            raise ValueError(
                "selected_candidate_advantage_target_override must have shape [N]."
            )
        selected_candidate_advantage_target = override_target.detach()
        selected_candidate_advantage_target_override_used = True
    elif (
        normalized_actor_advantage_source
        == "selected_adjacent_baseline_advantage_v90"
        and selected_candidate_advantage_loss_weight_value > 0.0
    ):
        if selected_action_values is None:
            raise ValueError(
                "selected_action_values are required for the V90 adjacent-baseline path."
            )
        adjacent_baseline_target_tensor = selected_action_values.to(
            logits.device, dtype=logits.dtype
        ).reshape(-1)
        if adjacent_baseline_target_tensor.shape != values.shape:
            raise ValueError("selected_action_values must have shape [N].")
        selected_candidate_advantage_target = (
            targets - adjacent_baseline_target_tensor.detach()
        ).detach()
    else:
        selected_candidate_advantage_target = state_value_residual.detach()
    if selected_candidate_advantage_loss_mask is None:
        selected_candidate_advantage_mask_tensor = agent_mask_tensor
    else:
        selected_candidate_advantage_mask_tensor = (
            selected_candidate_advantage_loss_mask.to(
                logits.device, dtype=torch.bool
            ).reshape(-1)
            & agent_mask_tensor
        )
        if selected_candidate_advantage_mask_tensor.shape != values.shape:
            raise ValueError(
                "selected_candidate_advantage_loss_mask must have "
                "shape [N]."
            )
    selected_candidate_advantage_loss_valid_count = 0
    selected_candidate_advantage_pred_mean = 0.0
    selected_candidate_advantage_pred_std = 0.0
    selected_candidate_advantage_target_mean = 0.0
    selected_candidate_advantage_target_std = 0.0
    selected_candidate_advantage_target_correlation = 0.0
    selected_candidate_advantage_mae = 0.0
    if selected_candidate_advantages is None:
        if (
            normalized_actor_advantage_source
            in {
                "selected_candidate_advantage_v87",
                "selected_candidate_advantage_v88",
                "selected_coma_advantage_v89",
                "selected_adjacent_baseline_advantage_v90",
                "selected_joint_dueling_advantage_v91",
            }
            or selected_candidate_advantage_loss_weight_value > 0.0
        ):
            raise ValueError(
                "selected_candidate_advantages are required for the "
                "V87/V88/V89/V90/V91 candidate-credit path."
            )
        selected_candidate_advantage_loss = critic_loss * 0.0
    else:
        selected_candidate_advantage_tensor = (
            selected_candidate_advantages.to(
                logits.device, dtype=logits.dtype
            ).reshape(-1)
        )
        if selected_candidate_advantage_tensor.shape != values.shape:
            raise ValueError(
                "selected_candidate_advantages must have shape [N]."
            )
        valid_prediction = selected_candidate_advantage_tensor[
            selected_candidate_advantage_mask_tensor
        ]
        valid_advantage_target = selected_candidate_advantage_target[
            selected_candidate_advantage_mask_tensor
        ]
        if not bool(
            torch.isfinite(valid_prediction).all().detach().cpu().item()
        ):
            raise ValueError(
                "selected_candidate_advantages must be finite on "
                "supervised TLSs."
            )
        selected_candidate_advantage_loss_valid_count = int(
            valid_prediction.numel()
        )
        if selected_candidate_advantage_loss_valid_count == 0:
            selected_candidate_advantage_loss = (
                selected_candidate_advantage_tensor.sum() * 0.0
            )
        else:
            selected_candidate_advantage_loss = (
                valid_prediction - valid_advantage_target
            ).pow(2).mean()
            detached_prediction = valid_prediction.detach()
            detached_target = valid_advantage_target.detach()
            selected_candidate_advantage_pred_mean = float(
                detached_prediction.mean().cpu().item()
            )
            selected_candidate_advantage_pred_std = float(
                detached_prediction.std(unbiased=False).cpu().item()
            )
            selected_candidate_advantage_target_mean = float(
                detached_target.mean().cpu().item()
            )
            selected_candidate_advantage_target_std = float(
                detached_target.std(unbiased=False).cpu().item()
            )
            selected_candidate_advantage_mae = float(
                (detached_prediction - detached_target)
                .abs()
                .mean()
                .cpu()
                .item()
            )
            if (
                selected_candidate_advantage_loss_valid_count >= 2
                and selected_candidate_advantage_pred_std > 1.0e-8
                and selected_candidate_advantage_target_std > 1.0e-8
            ):
                selected_candidate_advantage_target_correlation = float(
                    torch.corrcoef(
                        torch.stack(
                            [detached_prediction, detached_target]
                        )
                    )[0, 1]
                    .cpu()
                    .item()
                )
        if (
            normalized_actor_advantage_source
            in {
                "selected_candidate_advantage_v87",
                "selected_candidate_advantage_v88",
                "selected_coma_advantage_v89",
                "selected_adjacent_baseline_advantage_v90",
                "selected_joint_dueling_advantage_v91",
            }
        ):
            raw_advantage = selected_candidate_advantage_tensor.detach()
    selected_joint_action_value_loss_weight_value = float(
        selected_joint_action_value_loss_weight
    )
    if (
        not math.isfinite(selected_joint_action_value_loss_weight_value)
        or selected_joint_action_value_loss_weight_value < 0.0
    ):
        raise ValueError(
            "selected_joint_action_value_loss_weight must be finite and non-negative."
        )
    selected_joint_action_value_loss_valid_count = 0
    selected_joint_action_value_pred_mean = 0.0
    selected_joint_action_value_pred_std = 0.0
    selected_joint_action_value_target_mean = 0.0
    selected_joint_action_value_target_std = 0.0
    selected_joint_action_value_target_correlation = 0.0
    selected_joint_action_value_mae = 0.0
    if selected_joint_action_values is None:
        if selected_joint_action_value_loss_weight_value > 0.0:
            raise ValueError(
                "selected_joint_action_values are required when the V91 joint "
                "return-reconstruction loss is enabled."
            )
        selected_joint_action_value_loss = critic_loss * 0.0
    else:
        selected_joint_action_value_tensor = selected_joint_action_values.to(
            logits.device, dtype=logits.dtype
        ).reshape(-1)
        if selected_joint_action_value_tensor.shape != values.shape:
            raise ValueError("selected_joint_action_values must have shape [N].")
        valid_joint_prediction = selected_joint_action_value_tensor[
            selected_candidate_advantage_mask_tensor
        ]
        valid_joint_target = targets[selected_candidate_advantage_mask_tensor]
        if not bool(
            torch.isfinite(valid_joint_prediction).all().detach().cpu().item()
        ):
            raise ValueError(
                "selected_joint_action_values must be finite on supervised TLSs."
            )
        selected_joint_action_value_loss_valid_count = int(
            valid_joint_prediction.numel()
        )
        if selected_joint_action_value_loss_valid_count == 0:
            selected_joint_action_value_loss = (
                selected_joint_action_value_tensor.sum() * 0.0
            )
        else:
            (
                selected_joint_action_value_loss,
                _joint_target_diagnostics,
            ) = _build_critic_loss_for_profile(
                valid_values=valid_joint_prediction,
                valid_targets=valid_joint_target,
                profile=critic_target_profile,
            )
            detached_joint_prediction = valid_joint_prediction.detach()
            detached_joint_target = valid_joint_target.detach()
            selected_joint_action_value_pred_mean = float(
                detached_joint_prediction.mean().cpu().item()
            )
            selected_joint_action_value_pred_std = float(
                detached_joint_prediction.std(unbiased=False).cpu().item()
            )
            selected_joint_action_value_target_mean = float(
                detached_joint_target.mean().cpu().item()
            )
            selected_joint_action_value_target_std = float(
                detached_joint_target.std(unbiased=False).cpu().item()
            )
            selected_joint_action_value_mae = float(
                (detached_joint_prediction - detached_joint_target)
                .abs()
                .mean()
                .cpu()
                .item()
            )
            if (
                selected_joint_action_value_loss_valid_count >= 2
                and selected_joint_action_value_pred_std > 1.0e-8
                and selected_joint_action_value_target_std > 1.0e-8
            ):
                selected_joint_action_value_target_correlation = float(
                    torch.corrcoef(
                        torch.stack(
                            [detached_joint_prediction, detached_joint_target]
                        )
                    )[0, 1]
                    .cpu()
                    .item()
                )
    # V140-compatible policy-credit override.  The default is an exact no-op.
    # When supplied, the override replaces only the detached raw advantage used by
    # the Actor policy objective.  It does not change target_returns, V(s), Critic
    # losses, candidate-Q fields, or any forward tensors.
    native_raw_advantage = raw_advantage
    policy_advantage_target_override_used = False
    if policy_advantage_target_override is not None:
        override_policy_advantage = policy_advantage_target_override.to(
            logits.device, dtype=logits.dtype
        ).reshape(-1)
        if override_policy_advantage.shape != values.shape:
            raise ValueError(
                "policy_advantage_target_override must have shape [N]."
            )
        valid_policy_override = override_policy_advantage[actor_mask_tensor]
        if not bool(torch.isfinite(valid_policy_override).all().detach().cpu().item()):
            raise ValueError(
                "policy_advantage_target_override must be finite on Actor rows."
            )
        raw_advantage = override_policy_advantage.detach()
        policy_advantage_target_override_used = True

    (
        policy_advantage,
        raw_actor_advantage,
        actor_advantage,
        advantage_diagnostics,
    ) = _build_advantage_policy_signal(
        raw_advantage=raw_advantage,
        actor_mask_tensor=actor_mask_tensor,
        transform=advantage_policy_transform,
    )
    actor_selected = selected[actor_mask_tensor]
    actor_entropy = entropy[actor_mask_tensor]
    normalized_policy_update_mode = normalize_policy_update_mode(policy_update_mode)
    normalized_ppo_clip_coef = normalize_ppo_clip_coef(ppo_clip_coef)
    ppo_old_logp_available = rollout_old_logp is not None
    ppo_ratio_mean = 1.0
    ppo_ratio_min = 1.0
    ppo_ratio_max = 1.0
    ppo_clip_fraction = 0.0
    ppo_approx_kl_mean = 0.0
    ppo_surrogate_mean = 0.0
    candidate_relative_credit_diagnostics = {
        "candidate_relative_credit_valid_count": 0,
        "candidate_relative_credit_loss": 0.0,
        "candidate_relative_contrast_mean": 0.0,
        "candidate_relative_wrong_sign_rate": 0.0,
        "candidate_relative_negative_high_confidence_rate": 0.0,
    }
    if actor_selected.numel() == 0:
        unscaled_actor_loss = logits.sum() * 0.0
        entropy_mean = entropy[agent_mask_tensor].mean()
        mean_advantage = torch.tensor(0.0, dtype=logits.dtype, device=logits.device)
    else:
        if normalized_policy_update_mode == "vanilla_pg":
            policy_objective = actor_selected * actor_advantage
        elif normalized_policy_update_mode == "ppo_clip":
            if rollout_old_logp is None:
                raise ValueError("rollout_old_logp is required when policy_update_mode='ppo_clip'.")
            old_logp_tensor = rollout_old_logp.to(logits.device, dtype=logits.dtype).reshape(-1)
            if old_logp_tensor.shape != values.shape:
                raise ValueError("rollout_old_logp must have shape [N].")
            actor_old_logp = old_logp_tensor[actor_mask_tensor].detach()
            ratio = torch.exp(actor_selected - actor_old_logp)
            clipped_ratio = torch.clamp(
                ratio,
                1.0 - normalized_ppo_clip_coef,
                1.0 + normalized_ppo_clip_coef,
            )
            unclipped_objective = ratio * actor_advantage
            clipped_objective = clipped_ratio * actor_advantage
            policy_objective = torch.minimum(unclipped_objective, clipped_objective)
            ratio_detached = ratio.detach()
            ppo_ratio_mean = float(ratio_detached.mean().cpu().item())
            ppo_ratio_min = float(ratio_detached.min().cpu().item())
            ppo_ratio_max = float(ratio_detached.max().cpu().item())
            ppo_clip_fraction = float(
                ((ratio_detached - 1.0).abs() > normalized_ppo_clip_coef).float().mean().cpu().item()
            )
            ppo_approx_kl_mean = float((actor_old_logp - actor_selected.detach()).mean().cpu().item())
            ppo_surrogate_mean = float(policy_objective.detach().mean().cpu().item())
        else:
            (
                relative_policy_loss,
                candidate_relative_credit_diagnostics,
            ) = build_selected_vs_rest_relative_credit_loss(
                logits=logits,
                probabilities=prob,
                selected_action_idx=action,
                actor_advantage=policy_advantage,
                candidate_mask=mask,
                actor_row_mask=actor_mask_tensor,
            )
        if normalized_policy_update_mode == V102_RELATIVE_POLICY_UPDATE_MODE:
            unscaled_actor_loss = (
                relative_policy_loss
                - float(entropy_coef) * actor_entropy.mean()
            )
        else:
            unscaled_actor_loss = (
                -policy_objective.mean()
                - float(entropy_coef) * actor_entropy.mean()
            )
        entropy_mean = actor_entropy.mean()
        mean_advantage = raw_actor_advantage.mean()
    actor_loss_scale_value = float(actor_loss_scale)
    if not math.isfinite(actor_loss_scale_value) or actor_loss_scale_value < 0.0:
        raise ValueError("actor_loss_scale must be finite and non-negative.")
    actor_loss = unscaled_actor_loss * actor_loss_scale_value
    selected_action_value_aux_loss_weight_value = float(selected_action_value_aux_loss_weight)
    if (
        not math.isfinite(selected_action_value_aux_loss_weight_value)
        or selected_action_value_aux_loss_weight_value < 0.0
    ):
        raise ValueError("selected_action_value_aux_loss_weight must be finite and non-negative.")
    selected_action_value_aux_valid_count = 0
    if selected_action_values is None or selected_action_value_aux_loss_weight_value == 0.0:
        selected_action_value_aux_loss = critic_loss * 0.0
    else:
        selected_action_value_tensor = selected_action_values.to(
            logits.device,
            dtype=logits.dtype,
        ).reshape(-1)
        if selected_action_value_tensor.shape != values.shape:
            raise ValueError("selected_action_values must have shape [N].")
        valid_selected_action_values = selected_action_value_tensor[agent_mask_tensor]
        selected_action_value_aux_valid_count = int(valid_selected_action_values.numel())
        selected_action_value_aux_loss = (
            valid_selected_action_values - valid_targets.detach()
        ).pow(2).mean()
    candidate_action_q_loss_weight_value = float(candidate_action_q_loss_weight)
    if (
        not math.isfinite(candidate_action_q_loss_weight_value)
        or candidate_action_q_loss_weight_value < 0.0
    ):
        raise ValueError("candidate_action_q_loss_weight must be finite and non-negative.")
    candidate_advantage_actor_loss_weight_value = float(candidate_advantage_actor_loss_weight)
    if (
        not math.isfinite(candidate_advantage_actor_loss_weight_value)
        or candidate_advantage_actor_loss_weight_value < 0.0
    ):
        raise ValueError("candidate_advantage_actor_loss_weight must be finite and non-negative.")
    candidate_distill_kl_loss_weight_value = float(candidate_distill_kl_loss_weight)
    if (
        not math.isfinite(candidate_distill_kl_loss_weight_value)
        or candidate_distill_kl_loss_weight_value < 0.0
    ):
        raise ValueError("candidate_distill_kl_loss_weight must be finite and non-negative.")
    candidate_distill_temperature_value = float(candidate_distill_temperature)
    if (
        not math.isfinite(candidate_distill_temperature_value)
        or candidate_distill_temperature_value <= 0.0
    ):
        raise ValueError("candidate_distill_temperature must be finite and positive.")
    candidate_distill_calibration_mode_value = str(
        candidate_distill_calibration_mode or "none"
    ).strip().lower()
    if candidate_distill_calibration_mode_value not in {"none", "row_center_scale_v1"}:
        raise ValueError(
            "candidate_distill_calibration_mode must be one of: none, row_center_scale_v1."
        )
    candidate_distill_calibration_min_scale_value = float(
        candidate_distill_calibration_min_scale
    )
    if (
        not math.isfinite(candidate_distill_calibration_min_scale_value)
        or candidate_distill_calibration_min_scale_value <= 0.0
    ):
        raise ValueError("candidate_distill_calibration_min_scale must be finite and positive.")
    candidate_action_q_loss = critic_loss * 0.0
    candidate_action_q_valid_count = 0
    candidate_action_q_selected_mean = 0.0
    candidate_action_q_target_mean = 0.0
    candidate_action_q_target_std = 0.0
    candidate_action_q_target_correlation = 0.0
    candidate_action_q_group_count = 0
    candidate_action_q_td_abs_mean = 0.0
    candidate_action_q_spread_mean = 0.0
    candidate_action_q_invalid_finite_count = 0
    candidate_advantage_actor_loss = actor_loss * 0.0
    candidate_advantage_actor_valid_count = 0
    candidate_advantage_policy_prob_on_q_argmax = 0.0
    candidate_distill_kl_loss = actor_loss * 0.0
    candidate_distill_valid_count = 0
    candidate_distill_effective_weight_mean = 0.0
    candidate_distill_teacher_entropy = 0.0
    candidate_distill_teacher_scale_mean = 0.0
    candidate_distill_teacher_centered_abs_mean = 0.0
    candidate_distill_policy_teacher_kl = 0.0
    candidate_distill_policy_prob_on_teacher_argmax = 0.0
    candidate_advantage_policy_prob_on_positive_advantage = 0.0
    candidate_advantage_expected_q_mean = 0.0
    candidate_advantage_normalized_abs_mean = 0.0
    selected_candidate_advantage_percentile = 0.0
    if candidate_action_values is not None:
        candidate_action_q_tensor = candidate_action_values.to(logits.device, dtype=logits.dtype)
        if candidate_action_q_tensor.shape != logits.shape:
            raise ValueError("candidate_action_values must have shape [N,K].")
        finite_candidate_q_mask = mask & torch.isfinite(candidate_action_q_tensor)
        candidate_action_q_invalid_finite_count = int(
            (
                (~mask)
                & torch.isfinite(candidate_action_q_tensor.detach())
                & (candidate_action_q_tensor.detach() > -1.0e8)
            ).sum().detach().cpu().item()
        )
        selected_candidate_q = candidate_action_q_tensor.gather(1, action[:, None]).squeeze(1)
        candidate_action_q_loss_mask = (
            agent_mask_tensor
            & selected_valid
            & torch.isfinite(selected_candidate_q)
            & torch.isfinite(targets)
        )
        candidate_action_q_valid_count = int(candidate_action_q_loss_mask.sum().detach().cpu().item())
        if candidate_action_q_valid_count > 0:
            valid_selected_candidate_q = selected_candidate_q[candidate_action_q_loss_mask]
            normalized_q_target_mode = str(candidate_action_q_target_mode or "return").strip().lower()
            if normalized_q_target_mode == "standardized_return":
                q_targets = targets
                valid_raw_q_targets = q_targets[candidate_action_q_loss_mask]
                target_mean = valid_raw_q_targets.mean()
                target_std = valid_raw_q_targets.std(unbiased=False).clamp_min(1.0e-6)
                q_targets = (q_targets - target_mean) / target_std
            elif normalized_q_target_mode == "group_centered_standardized_advantage_residual":
                if candidate_action_q_group_ids is None:
                    raise ValueError(
                        "candidate_action_q_group_ids is required for grouped residual targets."
                    )
                group_ids = candidate_action_q_group_ids.to(
                    logits.device, dtype=torch.long
                ).reshape(-1)
                if group_ids.shape != values.shape:
                    raise ValueError("candidate_action_q_group_ids must have shape [N].")
                q_targets = targets - values.detach()
                valid_group_ids = group_ids[candidate_action_q_loss_mask]
                valid_raw_targets = q_targets[candidate_action_q_loss_mask]
                centered_valid_targets = valid_raw_targets.clone()
                unique_groups = torch.unique(valid_group_ids)
                candidate_action_q_group_count = int(unique_groups.numel())
                for group_id in unique_groups:
                    group_mask = valid_group_ids == group_id
                    centered_valid_targets[group_mask] -= valid_raw_targets[group_mask].mean()
                target_std = centered_valid_targets.std(unbiased=False).clamp_min(1.0e-6)
                q_targets = q_targets.clone()
                q_targets[candidate_action_q_loss_mask] = centered_valid_targets / target_std
            elif normalized_q_target_mode == "standardized_advantage_residual":
                q_targets = targets - values.detach()
                valid_raw_q_targets = q_targets[candidate_action_q_loss_mask]
                target_mean = valid_raw_q_targets.mean()
                target_std = valid_raw_q_targets.std(unbiased=False).clamp_min(1.0e-6)
                q_targets = (q_targets - target_mean) / target_std
            elif normalized_q_target_mode == "advantage_residual":
                q_targets = targets - values.detach()
            elif normalized_q_target_mode == "return":
                q_targets = targets
            else:
                raise ValueError(
                    "candidate_action_q_target_mode must be 'return', 'standardized_return', "
                    "'advantage_residual', 'standardized_advantage_residual', or "
                    "'group_centered_standardized_advantage_residual'."
                )
            valid_q_targets = q_targets[candidate_action_q_loss_mask].detach()
            candidate_q_td_error = valid_selected_candidate_q - valid_q_targets
            candidate_action_q_loss = candidate_q_td_error.pow(2).mean()
            candidate_action_q_selected_mean = float(valid_selected_candidate_q.detach().mean().cpu().item())
            candidate_action_q_target_mean = float(valid_q_targets.detach().mean().cpu().item())
            candidate_action_q_target_std = float(
                valid_q_targets.detach().std(unbiased=False).cpu().item()
            )
            if candidate_action_q_valid_count >= 2:
                prediction_centered = (
                    valid_selected_candidate_q.detach()
                    - valid_selected_candidate_q.detach().mean()
                )
                target_centered = valid_q_targets.detach() - valid_q_targets.detach().mean()
                denominator = (
                    prediction_centered.pow(2).sum().sqrt()
                    * target_centered.pow(2).sum().sqrt()
                )
                if float(denominator.cpu().item()) > 1.0e-12:
                    candidate_action_q_target_correlation = float(
                        (prediction_centered * target_centered).sum().div(denominator).cpu().item()
                    )
            candidate_action_q_td_abs_mean = float(candidate_q_td_error.detach().abs().mean().cpu().item())
        finite_counts = finite_candidate_q_mask.sum(dim=1)
        spread_row_mask = finite_counts >= 2
        if bool(spread_row_mask.any().detach().cpu().item()):
            q_detached = candidate_action_q_tensor.detach()
            row_max = q_detached.masked_fill(~finite_candidate_q_mask, -float("inf")).max(dim=1).values
            row_min = q_detached.masked_fill(~finite_candidate_q_mask, float("inf")).min(dim=1).values
            candidate_action_q_spread_mean = float((row_max - row_min)[spread_row_mask].mean().cpu().item())
        candidate_advantage_row_mask = actor_mask_tensor & (finite_counts >= 2)
        candidate_advantage_actor_valid_count = int(candidate_advantage_row_mask.sum().detach().cpu().item())
        selected_percentile_mask = (
            candidate_advantage_row_mask
            & selected_valid
            & torch.isfinite(selected_candidate_q)
        )
        if bool(selected_percentile_mask.any().detach().cpu().item()):
            selected_q_for_percentile = selected_candidate_q[:, None].detach()
            selected_candidate_percentile = (
                (candidate_action_q_tensor.detach() <= selected_q_for_percentile)
                & finite_candidate_q_mask
            ).to(dtype=logits.dtype).sum(dim=1) / finite_counts.clamp_min(1).to(dtype=logits.dtype)
            selected_candidate_advantage_percentile = float(
                selected_candidate_percentile[selected_percentile_mask].mean().detach().cpu().item()
            )
        if candidate_advantage_actor_loss_weight_value > 0.0 and candidate_advantage_actor_valid_count > 0:
            q_detached = candidate_action_q_tensor.detach()
            q_zero = torch.where(
                finite_candidate_q_mask,
                q_detached,
                torch.zeros_like(q_detached),
            )
            expected_q = (prob.detach() * q_zero).masked_fill(~finite_candidate_q_mask, 0.0).sum(dim=1)
            centered_q = (q_zero - expected_q[:, None]).masked_fill(~finite_candidate_q_mask, 0.0)
            row_count = finite_counts.clamp_min(1).to(dtype=logits.dtype)
            row_scale = (centered_q.abs().sum(dim=1) / row_count).clamp_min(1.0e-6)
            normalized_candidate_advantage = (centered_q / row_scale[:, None]).masked_fill(~finite_candidate_q_mask, 0.0)
            candidate_advantage_actor_loss = -(
                prob * normalized_candidate_advantage.detach()
            ).masked_fill(~finite_candidate_q_mask, 0.0).sum(dim=1)[candidate_advantage_row_mask].mean()
            masked_q = q_detached.masked_fill(~finite_candidate_q_mask, -1.0e9)
            q_argmax = masked_q.argmax(dim=1)
            row_indices = torch.arange(logits.shape[0], device=logits.device)
            candidate_advantage_policy_prob_on_q_argmax = float(
                prob[row_indices, q_argmax][candidate_advantage_row_mask].detach().mean().cpu().item()
            )
            positive_advantage_mask = finite_candidate_q_mask & (normalized_candidate_advantage > 0.0)
            candidate_advantage_policy_prob_on_positive_advantage = float(
                (prob * positive_advantage_mask.to(dtype=prob.dtype)).sum(dim=1)[candidate_advantage_row_mask].detach().mean().cpu().item()
            )
            candidate_advantage_expected_q_mean = float(
                expected_q[candidate_advantage_row_mask].detach().mean().cpu().item()
            )
            candidate_advantage_normalized_abs_mean = float(
                normalized_candidate_advantage.masked_select(
                    finite_candidate_q_mask & candidate_advantage_row_mask[:, None]
                ).detach().abs().mean().cpu().item()
            )
    if counterfactual_candidate_advantages is not None:
        teacher_advantage = counterfactual_candidate_advantages.to(logits.device, dtype=logits.dtype)
        if teacher_advantage.shape != logits.shape:
            raise ValueError("counterfactual_candidate_advantages must have shape [N,K].")
        finite_teacher_mask = mask & torch.isfinite(teacher_advantage)
        distill_row_mask = actor_mask_tensor & (finite_teacher_mask.sum(dim=1) >= 1)
        if candidate_distill_weight is None:
            distill_weight_tensor = torch.ones_like(values, dtype=logits.dtype, device=logits.device)
        else:
            distill_weight_tensor = candidate_distill_weight.to(logits.device, dtype=logits.dtype).reshape(-1)
            if distill_weight_tensor.shape != values.shape:
                raise ValueError("candidate_distill_weight must have shape [N].")
        if execution_match_weight is None:
            execution_weight_tensor = torch.ones_like(values, dtype=logits.dtype, device=logits.device)
        else:
            execution_weight_tensor = execution_match_weight.to(logits.device, dtype=logits.dtype).reshape(-1)
            if execution_weight_tensor.shape != values.shape:
                raise ValueError("execution_match_weight must have shape [N].")
        effective_distill_weight = distill_weight_tensor.clamp_min(0.0) * execution_weight_tensor.clamp_min(0.0)
        distill_row_mask = distill_row_mask & (effective_distill_weight > 0.0)
        candidate_distill_valid_count = int(distill_row_mask.sum().detach().cpu().item())
        if candidate_distill_kl_loss_weight_value > 0.0 and candidate_distill_valid_count > 0:
            masked_teacher = teacher_advantage.detach().masked_fill(~finite_teacher_mask, -1.0e9)
            teacher_rows_for_softmax = masked_teacher[distill_row_mask]
            if candidate_distill_calibration_mode_value == "row_center_scale_v1":
                valid_rows = finite_teacher_mask[distill_row_mask]
                raw_teacher_rows = teacher_advantage.detach()[distill_row_mask]
                valid_count = valid_rows.to(dtype=logits.dtype).sum(dim=1).clamp_min(1.0)
                row_mean = (
                    raw_teacher_rows.masked_fill(~valid_rows, 0.0).sum(dim=1)
                    / valid_count
                )
                centered_teacher = raw_teacher_rows - row_mean[:, None]
                centered_teacher = centered_teacher.masked_fill(~valid_rows, 0.0)
                row_scale = (
                    centered_teacher.abs().sum(dim=1)
                    / valid_count
                ).clamp_min(candidate_distill_calibration_min_scale_value)
                teacher_rows_for_softmax = (
                    centered_teacher / row_scale[:, None]
                ).masked_fill(~valid_rows, -1.0e9)
                candidate_distill_teacher_scale_mean = float(
                    row_scale.detach().mean().cpu().item()
                )
                candidate_distill_teacher_centered_abs_mean = float(
                    (
                        centered_teacher.abs().sum(dim=1) / valid_count
                    ).detach().mean().cpu().item()
                )
            teacher_log_prob = torch.log_softmax(
                teacher_rows_for_softmax / candidate_distill_temperature_value,
                dim=1,
            )
            teacher_prob = teacher_log_prob.exp().detach()
            policy_log_prob = torch.log_softmax(masked_logits[distill_row_mask], dim=1)
            row_kl = (teacher_prob * (teacher_log_prob.detach() - policy_log_prob)).sum(dim=1)
            row_weight = effective_distill_weight[distill_row_mask].detach()
            candidate_distill_kl_loss = (row_kl * row_weight).sum() / row_weight.sum().clamp_min(1.0e-8)
            candidate_distill_effective_weight_mean = float(row_weight.mean().detach().cpu().item())
            candidate_distill_teacher_entropy = float((-(teacher_prob * teacher_log_prob.detach()).sum(dim=1)).mean().detach().cpu().item())
            candidate_distill_policy_teacher_kl = float(row_kl.mean().detach().cpu().item())
            teacher_idx = teacher_rows_for_softmax.argmax(dim=1)
            policy_prob_rows = prob[distill_row_mask]
            row_indices = torch.arange(int(teacher_idx.shape[0]), device=logits.device)
            candidate_distill_policy_prob_on_teacher_argmax = float(policy_prob_rows[row_indices, teacher_idx].mean().detach().cpu().item())
    selected_candidate_quality_aux_loss_weight_value = float(selected_candidate_quality_aux_loss_weight)
    if (
        not math.isfinite(selected_candidate_quality_aux_loss_weight_value)
        or selected_candidate_quality_aux_loss_weight_value < 0.0
    ):
        raise ValueError("selected_candidate_quality_aux_loss_weight must be finite and non-negative.")
    selected_candidate_quality_aux_valid_count = 0
    selected_candidate_quality_aux_pred_std = 0.0
    selected_candidate_quality_aux_target_std = 0.0
    selected_candidate_quality_aux_pred_mean = 0.0
    selected_candidate_quality_aux_target_mean = 0.0
    selected_candidate_quality_aux_pred_nan_count = 0
    selected_candidate_quality_aux_target_nan_count = 0
    if (
        selected_candidate_quality_pred is None
        or selected_candidate_quality_target is None
        or selected_candidate_quality_aux_loss_weight_value == 0.0
    ):
        selected_candidate_quality_aux_loss = critic_loss * 0.0
    else:
        quality_pred_tensor = selected_candidate_quality_pred.to(logits.device, dtype=logits.dtype).reshape(-1)
        quality_target_tensor = selected_candidate_quality_target.to(logits.device, dtype=logits.dtype).reshape(-1)
        if quality_pred_tensor.shape != values.shape or quality_target_tensor.shape != values.shape:
            raise ValueError("selected candidate quality tensors must have shape [N].")
        selected_candidate_quality_aux_pred_nan_count = int(torch.isnan(quality_pred_tensor).sum().detach().cpu().item())
        selected_candidate_quality_aux_target_nan_count = int(torch.isnan(quality_target_tensor).sum().detach().cpu().item())
        quality_valid_mask = agent_mask_tensor & torch.isfinite(quality_pred_tensor) & torch.isfinite(quality_target_tensor)
        selected_candidate_quality_aux_valid_count = int(quality_valid_mask.sum().detach().cpu().item())
        if selected_candidate_quality_aux_valid_count <= 0:
            selected_candidate_quality_aux_loss = critic_loss * 0.0
        else:
            valid_pred = quality_pred_tensor[quality_valid_mask]
            valid_target = quality_target_tensor[quality_valid_mask]
            selected_candidate_quality_aux_loss = (valid_pred - valid_target.detach()).pow(2).mean()
            selected_candidate_quality_aux_pred_mean = float(valid_pred.detach().mean().cpu().item())
            selected_candidate_quality_aux_target_mean = float(valid_target.detach().mean().cpu().item())
            selected_candidate_quality_aux_pred_std = float(valid_pred.detach().float().std(unbiased=False).cpu().item()) if valid_pred.numel() > 1 else 0.0
            selected_candidate_quality_aux_target_std = float(valid_target.detach().float().std(unbiased=False).cpu().item()) if valid_target.numel() > 1 else 0.0
    selected_candidate_quality_aux_contribution = selected_candidate_quality_aux_loss_weight_value * selected_candidate_quality_aux_loss
    candidate_dynamics_aux_loss_weight_value = float(candidate_dynamics_aux_loss_weight)
    if (
        not math.isfinite(candidate_dynamics_aux_loss_weight_value)
        or candidate_dynamics_aux_loss_weight_value < 0.0
    ):
        raise ValueError("candidate_dynamics_aux_loss_weight must be finite and non-negative.")
    candidate_dynamics_aux_loss = critic_loss * 0.0
    candidate_dynamics_aux_loss_valid_count = 0
    movement_factual_loss_valid_count = 0
    movement_factual_raw_mse = 0.0
    movement_factual_normalized_mse = 0.0
    movement_factual_baseline_mse = 0.0
    movement_factual_baseline_mse_by_dim = [0.0 for _ in range(6)]
    movement_factual_scale_values = [1.0 for _ in range(6)]
    candidate_dynamics_pred_mean = 0.0
    candidate_dynamics_target_mean = 0.0
    candidate_dynamics_pred_std = 0.0
    candidate_dynamics_target_std = 0.0
    candidate_dynamics_td_abs_mean = 0.0
    candidate_completion_td_abs_mean = 0.0
    candidate_completion_target_correlation = 0.0
    candidate_completion_spread_mean = 0.0
    candidate_dynamics_dim_diagnostics = {
        f"candidate_dynamics_{metric}_dim_{dim}": 0.0
        for metric in (
            "td_abs", "normalized_td_abs", "scale", "pred_mean",
            "target_mean", "candidate_spread", "corr"
        )
        for dim in range(6)
    }
    movement_factual_values = (
        movement_factual_pred,
        movement_factual_target,
        movement_factual_valid_mask,
    )
    movement_factual_present = [value is not None for value in movement_factual_values]
    if any(movement_factual_present) and not all(movement_factual_present):
        raise ValueError(
            "movement_factual_pred, movement_factual_target, and "
            "movement_factual_valid_mask must be provided together."
        )
    if all(movement_factual_present) and candidate_dynamics_pred is not None:
        raise ValueError(
            "candidate-level and movement-level factual predictions are mutually exclusive."
        )
    if (
        all(movement_factual_present)
        and candidate_dynamics_aux_loss_weight_value > 0.0
    ):
        movement_pred_tensor = movement_factual_pred.to(
            logits.device, dtype=logits.dtype
        )
        movement_target_tensor = movement_factual_target.to(
            logits.device, dtype=logits.dtype
        )
        movement_baseline_tensor = (
            torch.zeros_like(movement_target_tensor)
            if movement_factual_baseline is None
            else movement_factual_baseline.to(logits.device, dtype=logits.dtype)
        )
        movement_valid_tensor = movement_factual_valid_mask.to(
            logits.device, dtype=torch.bool
        )
        if movement_pred_tensor.dim() != 4 or movement_pred_tensor.shape[:2] != logits.shape:
            raise ValueError("movement_factual_pred must have shape [N,K,M,D].")
        expected_target_shape = (
            int(logits.shape[0]),
            int(movement_pred_tensor.shape[2]),
            int(movement_pred_tensor.shape[3]),
        )
        if tuple(movement_target_tensor.shape) != expected_target_shape:
            raise ValueError("movement_factual_target must have shape [N,M,D].")
        if tuple(movement_baseline_tensor.shape) != expected_target_shape:
            raise ValueError("movement_factual_baseline must have shape [N,M,D].")
        if tuple(movement_valid_tensor.shape) != expected_target_shape[:2]:
            raise ValueError("movement_factual_valid_mask must have shape [N,M].")
        selected_movement_pred = movement_pred_tensor.gather(
            1,
            action[:, None, None, None].expand(
                -1,
                1,
                int(movement_pred_tensor.shape[2]),
                int(movement_pred_tensor.shape[3]),
            ),
        ).squeeze(1)
        finite_movement_mask = (
            movement_valid_tensor
            & agent_mask_tensor[:, None]
            & selected_valid[:, None]
            & torch.isfinite(selected_movement_pred).all(dim=2)
            & torch.isfinite(movement_target_tensor).all(dim=2)
        )
        movement_factual_loss_valid_count = int(
            finite_movement_mask.sum().detach().cpu().item()
        )
        candidate_dynamics_aux_loss_valid_count = movement_factual_loss_valid_count
        if movement_factual_loss_valid_count > 0:
            valid_pred = selected_movement_pred[finite_movement_mask]
            valid_target = movement_target_tensor[finite_movement_mask]
            valid_baseline = movement_baseline_tensor[finite_movement_mask]
            raw_dynamics_error = valid_pred - valid_target.detach()
            baseline_error = valid_baseline - valid_target.detach()
            if movement_factual_scale is None:
                scale_tensor = torch.ones(
                    int(valid_pred.shape[1]), device=valid_pred.device, dtype=valid_pred.dtype
                )
            else:
                scale_tensor = torch.as_tensor(
                    movement_factual_scale, device=valid_pred.device, dtype=valid_pred.dtype
                ).reshape(-1)
                if int(scale_tensor.numel()) != int(valid_pred.shape[1]):
                    raise ValueError(
                        "movement_factual_scale must contain one positive value per factual dimension."
                    )
                if not bool(torch.isfinite(scale_tensor).all().item()) or bool((scale_tensor <= 0).any().item()):
                    raise ValueError("movement_factual_scale must be finite and positive.")
            dynamics_error = raw_dynamics_error / scale_tensor[None, :]
            candidate_dynamics_aux_loss = dynamics_error.pow(2).mean()
            movement_factual_raw_mse = float(
                raw_dynamics_error.detach().pow(2).mean().cpu().item()
            )
            movement_factual_normalized_mse = float(
                dynamics_error.detach().pow(2).mean().cpu().item()
            )
            movement_factual_baseline_mse = float(
                baseline_error.detach().pow(2).mean().cpu().item()
            )
            movement_factual_baseline_mse_by_dim = [
                float(value)
                for value in baseline_error.detach().pow(2).mean(dim=0).cpu().tolist()
            ]
            movement_factual_scale_values = [
                float(value) for value in scale_tensor.detach().cpu().tolist()
            ]
            candidate_dynamics_pred_mean = float(valid_pred.detach().mean().cpu().item())
            candidate_dynamics_target_mean = float(valid_target.detach().mean().cpu().item())
            candidate_dynamics_pred_std = float(
                valid_pred.detach().float().std(unbiased=False).cpu().item()
            ) if valid_pred.numel() > 1 else 0.0
            candidate_dynamics_target_std = float(
                valid_target.detach().float().std(unbiased=False).cpu().item()
            ) if valid_target.numel() > 1 else 0.0
            candidate_dynamics_td_abs_mean = float(
                raw_dynamics_error.detach().abs().mean().cpu().item()
            )
            candidate_completion_td_abs_mean = float(
                raw_dynamics_error[:, -1].detach().abs().mean().cpu().item()
            )
            candidate_completion_target_correlation = finite_pearson_correlation(
                valid_pred[:, -1], valid_target[:, -1]
            )
            for dim in range(min(6, int(valid_pred.shape[1]))):
                candidate_dynamics_dim_diagnostics[
                    f"candidate_dynamics_td_abs_dim_{dim}"
                ] = float(raw_dynamics_error[:, dim].detach().abs().mean().cpu().item())
                candidate_dynamics_dim_diagnostics[
                    f"candidate_dynamics_normalized_td_abs_dim_{dim}"
                ] = float(dynamics_error[:, dim].detach().abs().mean().cpu().item())
                candidate_dynamics_dim_diagnostics[
                    f"candidate_dynamics_scale_dim_{dim}"
                ] = float(scale_tensor[dim].detach().cpu().item())
                candidate_dynamics_dim_diagnostics[
                    f"candidate_dynamics_pred_mean_dim_{dim}"
                ] = float(valid_pred[:, dim].detach().mean().cpu().item())
                candidate_dynamics_dim_diagnostics[
                    f"candidate_dynamics_target_mean_dim_{dim}"
                ] = float(valid_target[:, dim].detach().mean().cpu().item())
                candidate_dynamics_dim_diagnostics[
                    f"candidate_dynamics_corr_dim_{dim}"
                ] = finite_pearson_correlation(valid_pred[:, dim], valid_target[:, dim])
    elif (
        candidate_dynamics_pred is not None
        and candidate_dynamics_target is not None
        and candidate_dynamics_valid_mask is not None
        and candidate_dynamics_aux_loss_weight_value > 0.0
    ):
        dynamics_pred_tensor = candidate_dynamics_pred.to(logits.device, dtype=logits.dtype)
        dynamics_target_tensor = candidate_dynamics_target.to(logits.device, dtype=logits.dtype)
        dynamics_valid_tensor = candidate_dynamics_valid_mask.to(logits.device, dtype=torch.bool).reshape(-1)
        if dynamics_pred_tensor.dim() != 3 or dynamics_pred_tensor.shape[:2] != logits.shape:
            raise ValueError("candidate_dynamics_pred must have shape [N,K,D].")
        if dynamics_target_tensor.dim() != 2 or dynamics_target_tensor.shape[0] != logits.shape[0]:
            raise ValueError("candidate_dynamics_target must have shape [N,D].")
        if dynamics_target_tensor.shape[1] != dynamics_pred_tensor.shape[2]:
            raise ValueError("candidate_dynamics_target last dim must match candidate_dynamics_pred.")
        if dynamics_valid_tensor.shape != values.shape:
            raise ValueError("candidate_dynamics_valid_mask must have shape [N].")
        spread_rows = mask.sum(dim=1) >= 2
        if bool(spread_rows.any().item()):
            completion_values = dynamics_pred_tensor[..., -1]
            completion_max = completion_values.masked_fill(~mask, -float("inf")).max(dim=1).values
            completion_min = completion_values.masked_fill(~mask, float("inf")).min(dim=1).values
            candidate_completion_spread_mean = float(
                (completion_max - completion_min)[spread_rows].detach().mean().cpu().item()
            )
        for dim in range(min(6, int(dynamics_pred_tensor.shape[2]))):
            if bool(spread_rows.any().item()):
                dim_values = dynamics_pred_tensor[..., dim]
                row_max = dim_values.masked_fill(~mask, -float("inf")).max(dim=1).values
                row_min = dim_values.masked_fill(~mask, float("inf")).min(dim=1).values
                candidate_dynamics_dim_diagnostics[
                    f"candidate_dynamics_candidate_spread_dim_{dim}"
                ] = float((row_max - row_min)[spread_rows].detach().mean().cpu().item())
        selected_dynamics_pred = dynamics_pred_tensor.gather(
            1,
            action[:, None, None].expand(-1, 1, int(dynamics_pred_tensor.shape[2])),
        ).squeeze(1)
        finite_dynamics_mask = (
            agent_mask_tensor
            & selected_valid
            & dynamics_valid_tensor
            & torch.isfinite(selected_dynamics_pred).all(dim=1)
            & torch.isfinite(dynamics_target_tensor).all(dim=1)
        )
        candidate_dynamics_aux_loss_valid_count = int(finite_dynamics_mask.sum().detach().cpu().item())
        if candidate_dynamics_aux_loss_valid_count > 0:
            valid_pred = selected_dynamics_pred[finite_dynamics_mask]
            valid_target = dynamics_target_tensor[finite_dynamics_mask]
            dynamics_error = valid_pred - valid_target.detach()
            candidate_dynamics_aux_loss = dynamics_error.pow(2).mean()
            candidate_dynamics_pred_mean = float(valid_pred.detach().mean().cpu().item())
            candidate_dynamics_target_mean = float(valid_target.detach().mean().cpu().item())
            candidate_dynamics_pred_std = float(valid_pred.detach().float().std(unbiased=False).cpu().item()) if valid_pred.numel() > 1 else 0.0
            candidate_dynamics_target_std = float(valid_target.detach().float().std(unbiased=False).cpu().item()) if valid_target.numel() > 1 else 0.0
            candidate_dynamics_td_abs_mean = float(dynamics_error.detach().abs().mean().cpu().item())
            candidate_completion_td_abs_mean = float(
                dynamics_error[:, -1].detach().abs().mean().cpu().item()
            )
            candidate_completion_target_correlation = finite_pearson_correlation(
                valid_pred[:, -1], valid_target[:, -1]
            )
            for dim in range(min(6, int(valid_pred.shape[1]))):
                candidate_dynamics_dim_diagnostics[f"candidate_dynamics_td_abs_dim_{dim}"] = float(
                    dynamics_error[:, dim].detach().abs().mean().cpu().item()
                )
                candidate_dynamics_dim_diagnostics[f"candidate_dynamics_pred_mean_dim_{dim}"] = float(
                    valid_pred[:, dim].detach().mean().cpu().item()
                )
                candidate_dynamics_dim_diagnostics[f"candidate_dynamics_target_mean_dim_{dim}"] = float(
                    valid_target[:, dim].detach().mean().cpu().item()
                )
                candidate_dynamics_dim_diagnostics[f"candidate_dynamics_corr_dim_{dim}"] = (
                    finite_pearson_correlation(valid_pred[:, dim], valid_target[:, dim])
                )
    candidate_dynamics_aux_contribution = (
        candidate_dynamics_aux_loss_weight_value * candidate_dynamics_aux_loss
    )
    unicomm_aux_loss_weight_value = float(unicomm_aux_loss_weight)
    if (
        not math.isfinite(unicomm_aux_loss_weight_value)
        or unicomm_aux_loss_weight_value < 0.0
    ):
        raise ValueError("unicomm_aux_loss_weight must be finite and non-negative.")
    unicomm_arrival_pred_loss = critic_loss * 0.0
    unicomm_aux_loss_valid_count = 0
    unicomm_arrival_pred_mean = 0.0
    unicomm_arrival_target_mean = 0.0
    unicomm_arrival_pred_std = 0.0
    unicomm_arrival_target_std = 0.0
    if (
        unicomm_arrival_pred is not None
        and unicomm_arrival_target is not None
        and unicomm_arrival_valid_mask is not None
        and unicomm_aux_loss_weight_value > 0.0
    ):
        pred_tensor = unicomm_arrival_pred.to(logits.device, dtype=logits.dtype).reshape(-1)
        target_tensor = unicomm_arrival_target.to(logits.device, dtype=logits.dtype).reshape(-1)
        valid_tensor = unicomm_arrival_valid_mask.to(logits.device, dtype=torch.bool).reshape(-1)
        if pred_tensor.shape != target_tensor.shape or pred_tensor.shape != valid_tensor.shape:
            raise ValueError("UniComm arrival aux tensors must have matching [E] shapes.")
        aux_valid = valid_tensor & torch.isfinite(pred_tensor) & torch.isfinite(target_tensor)
        unicomm_aux_loss_valid_count = int(aux_valid.sum().detach().cpu().item())
        if unicomm_aux_loss_valid_count > 0:
            valid_pred = pred_tensor[aux_valid]
            valid_target = target_tensor[aux_valid]
            unicomm_arrival_pred_loss = (valid_pred - valid_target.detach()).pow(2).mean()
            unicomm_arrival_pred_mean = float(valid_pred.detach().mean().cpu().item())
            unicomm_arrival_target_mean = float(valid_target.detach().mean().cpu().item())
            unicomm_arrival_pred_std = float(valid_pred.detach().float().std(unbiased=False).cpu().item()) if valid_pred.numel() > 1 else 0.0
            unicomm_arrival_target_std = float(valid_target.detach().float().std(unbiased=False).cpu().item()) if valid_target.numel() > 1 else 0.0
    unicomm_aux_contribution = unicomm_aux_loss_weight_value * unicomm_arrival_pred_loss
    candidate_quality_rank_loss_weight_value = float(candidate_quality_rank_loss_weight)
    if (
        not math.isfinite(candidate_quality_rank_loss_weight_value)
        or candidate_quality_rank_loss_weight_value < 0.0
    ):
        raise ValueError("candidate_quality_rank_loss_weight must be finite and non-negative.")
    candidate_quality_rank_temperature_value = float(candidate_quality_rank_temperature)
    if (
        not math.isfinite(candidate_quality_rank_temperature_value)
        or candidate_quality_rank_temperature_value <= 0.0
    ):
        raise ValueError("candidate_quality_rank_temperature must be finite and positive.")
    candidate_quality_rank_valid_count = 0
    candidate_quality_rank_teacher_match_rate = 0.0
    candidate_quality_rank_policy_prob_on_teacher = 0.0
    candidate_quality_rank_gap_mean = 0.0
    if (
        candidate_quality_rank_targets is None
        or candidate_quality_rank_mask is None
        or candidate_quality_rank_loss_weight_value == 0.0
    ):
        candidate_quality_rank_loss = actor_loss * 0.0
    else:
        quality_targets = candidate_quality_rank_targets.to(logits.device, dtype=logits.dtype)
        if quality_targets.shape != logits.shape:
            raise ValueError("candidate_quality_rank_targets must have shape [N,K].")
        quality_row_mask = candidate_quality_rank_mask.to(logits.device, dtype=torch.bool).reshape(-1)
        if quality_row_mask.shape != values.shape:
            raise ValueError("candidate_quality_rank_mask must have shape [N].")
        rank_row_mask = quality_row_mask & actor_mask_tensor & (mask.sum(dim=1) >= 2)
        finite_quality = torch.isfinite(quality_targets)
        rank_valid_candidates = mask & finite_quality
        rank_row_mask = rank_row_mask & (rank_valid_candidates.sum(dim=1) >= 2)
        candidate_quality_rank_valid_count = int(rank_row_mask.sum().detach().cpu().item())
        if candidate_quality_rank_valid_count <= 0:
            candidate_quality_rank_loss = actor_loss * 0.0
        else:
            masked_quality = quality_targets.masked_fill(~rank_valid_candidates, -1.0e9)
            target_log_prob = torch.log_softmax(
                masked_quality[rank_row_mask] / candidate_quality_rank_temperature_value,
                dim=1,
            )
            target_prob = target_log_prob.exp().detach()
            policy_log_prob = torch.log_softmax(masked_logits[rank_row_mask], dim=1)
            candidate_quality_rank_loss = (target_prob * (target_log_prob.detach() - policy_log_prob)).sum(dim=1).mean()
            teacher_idx = masked_quality[rank_row_mask].argmax(dim=1)
            actor_idx = masked_logits[rank_row_mask].argmax(dim=1)
            candidate_quality_rank_teacher_match_rate = float((teacher_idx == actor_idx).float().mean().detach().cpu().item())
            row_index = torch.arange(int(teacher_idx.shape[0]), device=logits.device)
            policy_prob = torch.softmax(masked_logits[rank_row_mask], dim=1)
            candidate_quality_rank_policy_prob_on_teacher = float(policy_prob[row_index, teacher_idx].mean().detach().cpu().item())
            actor_quality = masked_quality[rank_row_mask][row_index, actor_idx]
            teacher_quality = masked_quality[rank_row_mask][row_index, teacher_idx]
            candidate_quality_rank_gap_mean = float((actor_quality - teacher_quality).mean().detach().cpu().item())
    candidate_quality_rank_contribution = candidate_quality_rank_loss_weight_value * candidate_quality_rank_loss
    residual_saturation_penalty_weight_value = float(residual_saturation_penalty_weight)
    if (
        not math.isfinite(residual_saturation_penalty_weight_value)
        or residual_saturation_penalty_weight_value < 0.0
    ):
        raise ValueError("residual_saturation_penalty_weight must be finite and non-negative.")
    residual_saturation_threshold_value = float(residual_saturation_threshold)
    if (
        not math.isfinite(residual_saturation_threshold_value)
        or residual_saturation_threshold_value < 0.0
    ):
        raise ValueError("residual_saturation_threshold must be finite and non-negative.")
    residual_saturation_penalty_loss = actor_loss * 0.0
    residual_saturation_rate = 0.0
    bounded_residual_abs_mean = 0.0
    if bounded_residual_logits is not None:
        bounded_residual_tensor = bounded_residual_logits.to(logits.device, dtype=logits.dtype)
        if bounded_residual_tensor.shape != logits.shape:
            raise ValueError("bounded_residual_logits must have shape [N,K].")
        valid_residual_values = bounded_residual_tensor.masked_select(mask)
        if int(valid_residual_values.numel()) > 0:
            valid_residual_abs = valid_residual_values.abs()
            bounded_residual_abs_mean = float(valid_residual_abs.detach().mean().cpu().item())
            saturated = valid_residual_abs > residual_saturation_threshold_value
            residual_saturation_rate = float(int(saturated.detach().sum().cpu().item()) / int(valid_residual_abs.numel()))
            residual_saturation_penalty_loss = (
                valid_residual_abs - residual_saturation_threshold_value
            ).clamp_min(0.0).pow(2).mean()
    residual_saturation_penalty_contribution = (
        residual_saturation_penalty_weight_value * residual_saturation_penalty_loss
    )
    candidate_advantage_actor_contribution = candidate_advantage_actor_loss_weight_value * candidate_advantage_actor_loss
    candidate_distill_contribution = candidate_distill_kl_loss_weight_value * candidate_distill_kl_loss
    candidate_action_q_contribution = candidate_action_q_loss_weight_value * candidate_action_q_loss
    policy_actor_loss = actor_loss
    actor_loss = (
        actor_loss
        + candidate_quality_rank_contribution
        + candidate_advantage_actor_contribution
        + candidate_distill_contribution
        + residual_saturation_penalty_contribution
    )
    effective_state_value_loss_weight = (
        0.0
        if normalized_actor_advantage_source
        in {
            "selected_joint_dueling_advantage_v91",
            "state_value_residual_with_unified_joint_q_v92",
            "state_value_residual_with_unified_joint_q_v93_event",
        }
        else float(value_coef)
    )
    total = (
        actor_loss
        + effective_state_value_loss_weight * critic_loss
        + executed_action_advantage_loss_weight_value
        * executed_action_advantage_loss
        + selected_candidate_advantage_loss_weight_value
        * selected_candidate_advantage_loss
        + selected_joint_action_value_loss_weight_value
        * selected_joint_action_value_loss
        + selected_action_value_aux_loss_weight_value * selected_action_value_aux_loss
        + selected_candidate_quality_aux_contribution
        + candidate_dynamics_aux_contribution
        + unicomm_aux_contribution
        + candidate_action_q_contribution
    )
    if uses_decoupled_actor_value_objective:
        effective_state_value_loss_weight = 1.0
        total = compose_decoupled_actor_value_total_v94(
            policy_loss=actor_loss,
            value_loss=critic_loss,
            value_coef=float(value_coef),
        )
    candidate_dynamics_aux_total_ratio = float(
        candidate_dynamics_aux_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    unicomm_aux_total_ratio = float(
        unicomm_aux_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    selected_candidate_quality_aux_total_ratio = float(
        selected_candidate_quality_aux_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    candidate_quality_rank_total_ratio = float(
        candidate_quality_rank_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    candidate_action_q_total_ratio = float(
        candidate_action_q_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    candidate_advantage_actor_total_ratio = float(
        candidate_advantage_actor_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    candidate_distill_total_ratio = float(
        candidate_distill_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    residual_saturation_penalty_total_ratio = float(
        residual_saturation_penalty_contribution.detach().abs().cpu().item()
        / max(1.0e-8, abs(float(total.detach().cpu().item())))
    )
    invalid = logp.masked_select(~mask)
    selected_valid = mask.gather(1, action[:, None]).squeeze(1)
    actor_loss_valid_count = int(actor_mask_tensor.sum().detach().cpu().item())
    critic_loss_valid_count = int(critic_mask_tensor.sum().detach().cpu().item())
    if actor_loss_valid_count == 0:
        raw_actor_advantage_matches_state_value_residual = True
        native_raw_actor_advantage_matches_state_value_residual = True
    else:
        raw_actor_advantage_matches_state_value_residual = bool(
            torch.allclose(
                raw_advantage[actor_mask_tensor].detach(),
                state_value_residual[actor_mask_tensor].detach(),
                atol=1.0e-7,
                rtol=1.0e-6,
            )
        )
        native_raw_actor_advantage_matches_state_value_residual = bool(
            torch.allclose(
                native_raw_advantage[actor_mask_tensor].detach(),
                state_value_residual[actor_mask_tensor].detach(),
                atol=1.0e-7,
                rtol=1.0e-6,
            )
        )
    return {
        "total_loss": total,
        "actor_loss": actor_loss,
        "policy_actor_loss": policy_actor_loss,
        "unscaled_actor_loss": unscaled_actor_loss,
        "actor_loss_before_scale": unscaled_actor_loss,
        "actor_loss_after_scale": actor_loss,
        "actor_loss_scale_applied": float(actor_loss_scale_value),
        "critic_loss": critic_loss,
        "raw_advantage": raw_advantage,
        "raw_actor_advantage_tensor": raw_advantage,
        "native_raw_actor_advantage_tensor": native_raw_advantage,
        "policy_advantage_target_override_used": bool(
            policy_advantage_target_override_used
        ),
        "raw_actor_advantage_matches_state_value_residual": (
            raw_actor_advantage_matches_state_value_residual
        ),
        "native_raw_actor_advantage_matches_state_value_residual": (
            native_raw_actor_advantage_matches_state_value_residual
        ),
        "actor_advantage_source": normalized_actor_advantage_source,
        "policy_advantage_source": normalized_actor_advantage_source,
        "executed_action_advantage_target": executed_action_advantage_target,
        "executed_action_advantage_loss": executed_action_advantage_loss,
        "executed_action_advantage_loss_weight": float(
            executed_action_advantage_loss_weight_value
        ),
        "executed_action_advantage_loss_valid_count": int(
            executed_action_advantage_loss_valid_count
        ),
        "executed_action_advantage_pred_mean": executed_action_advantage_pred_mean,
        "executed_action_advantage_pred_std": executed_action_advantage_pred_std,
        "executed_action_advantage_target_mean": executed_action_advantage_target_mean,
        "executed_action_advantage_target_std": executed_action_advantage_target_std,
        "executed_action_advantage_target_correlation": (
            executed_action_advantage_target_correlation
        ),
        "executed_action_advantage_mae": executed_action_advantage_mae,
        "selected_candidate_advantage_target": (
            selected_candidate_advantage_target
        ),
        "selected_candidate_advantage_target_override_used": bool(
            selected_candidate_advantage_target_override_used
        ),
        "selected_candidate_advantage_loss": (
            selected_candidate_advantage_loss
        ),
        "selected_candidate_advantage_loss_weight": float(
            selected_candidate_advantage_loss_weight_value
        ),
        "selected_candidate_advantage_loss_valid_count": int(
            selected_candidate_advantage_loss_valid_count
        ),
        "selected_candidate_advantage_pred_mean": (
            selected_candidate_advantage_pred_mean
        ),
        "selected_candidate_advantage_pred_std": (
            selected_candidate_advantage_pred_std
        ),
        "selected_candidate_advantage_target_mean": (
            selected_candidate_advantage_target_mean
        ),
        "selected_candidate_advantage_target_std": (
            selected_candidate_advantage_target_std
        ),
        "selected_candidate_advantage_target_correlation": (
            selected_candidate_advantage_target_correlation
        ),
        "selected_candidate_advantage_mae": (
            selected_candidate_advantage_mae
        ),
        "selected_joint_action_value_loss": selected_joint_action_value_loss,
        "selected_joint_action_value_loss_weight": float(
            selected_joint_action_value_loss_weight_value
        ),
        "selected_joint_action_value_loss_valid_count": int(
            selected_joint_action_value_loss_valid_count
        ),
        "selected_joint_action_value_pred_mean": (
            selected_joint_action_value_pred_mean
        ),
        "selected_joint_action_value_pred_std": (
            selected_joint_action_value_pred_std
        ),
        "selected_joint_action_value_target_mean": (
            selected_joint_action_value_target_mean
        ),
        "selected_joint_action_value_target_std": (
            selected_joint_action_value_target_std
        ),
        "selected_joint_action_value_target_correlation": (
            selected_joint_action_value_target_correlation
        ),
        "selected_joint_action_value_mae": selected_joint_action_value_mae,
        "effective_state_value_loss_weight": float(
            effective_state_value_loss_weight
        ),
        "policy_update_mode": normalized_policy_update_mode,
        "ppo_clip_coef": float(normalized_ppo_clip_coef),
        "ppo_old_logp_available": bool(ppo_old_logp_available),
        "ppo_ratio_mean": float(ppo_ratio_mean),
        "ppo_ratio_min": float(ppo_ratio_min),
        "ppo_ratio_max": float(ppo_ratio_max),
        "ppo_clip_fraction": float(ppo_clip_fraction),
        "ppo_approx_kl_mean": float(ppo_approx_kl_mean),
        "ppo_surrogate_mean": float(ppo_surrogate_mean),
        **candidate_relative_credit_diagnostics,
        **critic_target_diagnostics,
        "selected_action_value_aux_loss": selected_action_value_aux_loss,
        "selected_action_value_aux_loss_weight": float(selected_action_value_aux_loss_weight_value),
        "selected_action_value_aux_loss_valid_count": selected_action_value_aux_valid_count,
        "candidate_action_q_loss": candidate_action_q_loss,
        "candidate_action_q_loss_weight": float(candidate_action_q_loss_weight_value),
        "candidate_action_q_target_mode": str(candidate_action_q_target_mode),
        "candidate_action_q_loss_valid_count": candidate_action_q_valid_count,
        "candidate_action_q_selected_mean": candidate_action_q_selected_mean,
        "candidate_action_q_target_mean": candidate_action_q_target_mean,
        "candidate_action_q_target_std": candidate_action_q_target_std,
        "candidate_action_q_target_correlation": candidate_action_q_target_correlation,
        "candidate_action_q_group_count": candidate_action_q_group_count,
        "candidate_action_q_td_abs_mean": candidate_action_q_td_abs_mean,
        "candidate_action_q_spread_mean": candidate_action_q_spread_mean,
        "candidate_advantage_spread_mean": candidate_action_q_spread_mean,
        "candidate_action_q_invalid_finite_count": candidate_action_q_invalid_finite_count,
        "candidate_action_q_total_loss_ratio": candidate_action_q_total_ratio,
        "selected_candidate_quality_aux_loss": selected_candidate_quality_aux_loss,
        "selected_candidate_quality_aux_loss_weight": float(selected_candidate_quality_aux_loss_weight_value),
        "selected_candidate_quality_aux_loss_valid_count": selected_candidate_quality_aux_valid_count,
        "selected_candidate_quality_aux_pred_mean": selected_candidate_quality_aux_pred_mean,
        "selected_candidate_quality_aux_target_mean": selected_candidate_quality_aux_target_mean,
        "selected_candidate_quality_aux_pred_std": selected_candidate_quality_aux_pred_std,
        "selected_candidate_quality_aux_target_std": selected_candidate_quality_aux_target_std,
        "selected_candidate_quality_aux_pred_nan_count": selected_candidate_quality_aux_pred_nan_count,
        "selected_candidate_quality_aux_target_nan_count": selected_candidate_quality_aux_target_nan_count,
        "selected_candidate_quality_aux_total_loss_ratio": selected_candidate_quality_aux_total_ratio,
        "selected_candidate_quality_aux_collapsed": bool(selected_candidate_quality_aux_valid_count > 1 and selected_candidate_quality_aux_pred_std <= 1.0e-8),
        "candidate_dynamics_aux_loss": candidate_dynamics_aux_loss,
        "candidate_dynamics_aux_loss_weight": float(candidate_dynamics_aux_loss_weight_value),
        "candidate_dynamics_aux_loss_valid_count": int(candidate_dynamics_aux_loss_valid_count),
        "movement_factual_loss_valid_count": int(movement_factual_loss_valid_count),
        "movement_factual_raw_mse": float(movement_factual_raw_mse),
        "movement_factual_normalized_mse": float(movement_factual_normalized_mse),
        "movement_factual_baseline_mse": float(movement_factual_baseline_mse),
        "movement_factual_baseline_mse_by_dim": list(movement_factual_baseline_mse_by_dim),
        "movement_factual_scale_values": list(movement_factual_scale_values),
        "candidate_dynamics_aux_total_loss_ratio": candidate_dynamics_aux_total_ratio,
        "candidate_dynamics_pred_mean": candidate_dynamics_pred_mean,
        "candidate_dynamics_target_mean": candidate_dynamics_target_mean,
        "candidate_dynamics_pred_std": candidate_dynamics_pred_std,
        "candidate_dynamics_target_std": candidate_dynamics_target_std,
        "candidate_dynamics_td_abs_mean": candidate_dynamics_td_abs_mean,
        "candidate_completion_td_abs_mean": candidate_completion_td_abs_mean,
        "candidate_completion_target_correlation": candidate_completion_target_correlation,
        "candidate_completion_spread_mean": candidate_completion_spread_mean,
        **candidate_dynamics_dim_diagnostics,
        "unicomm_arrival_pred_loss": unicomm_arrival_pred_loss,
        "unicomm_aux_loss_weight": float(unicomm_aux_loss_weight_value),
        "unicomm_aux_loss_valid_count": int(unicomm_aux_loss_valid_count),
        "unicomm_aux_total_loss_ratio": unicomm_aux_total_ratio,
        "unicomm_arrival_pred_mean": unicomm_arrival_pred_mean,
        "unicomm_arrival_target_mean": unicomm_arrival_target_mean,
        "unicomm_arrival_pred_std": unicomm_arrival_pred_std,
        "unicomm_arrival_target_std": unicomm_arrival_target_std,
        "candidate_quality_rank_loss": candidate_quality_rank_loss,
        "candidate_quality_rank_loss_weight": float(candidate_quality_rank_loss_weight_value),
        "candidate_quality_rank_temperature": float(candidate_quality_rank_temperature_value),
        "candidate_quality_rank_valid_count": candidate_quality_rank_valid_count,
        "candidate_quality_rank_teacher_match_rate": candidate_quality_rank_teacher_match_rate,
        "candidate_quality_rank_policy_prob_on_teacher": candidate_quality_rank_policy_prob_on_teacher,
        "candidate_quality_rank_gap_mean": candidate_quality_rank_gap_mean,
        "candidate_quality_rank_total_loss_ratio": candidate_quality_rank_total_ratio,
        "candidate_advantage_actor_loss": candidate_advantage_actor_loss,
        "candidate_advantage_actor_loss_weight": float(candidate_advantage_actor_loss_weight_value),
        "candidate_advantage_actor_valid_count": candidate_advantage_actor_valid_count,
        "candidate_advantage_policy_prob_on_q_argmax": candidate_advantage_policy_prob_on_q_argmax,
        "policy_prob_on_advantage_argmax": candidate_advantage_policy_prob_on_q_argmax,
        "candidate_advantage_policy_prob_on_positive_advantage": candidate_advantage_policy_prob_on_positive_advantage,
        "candidate_advantage_expected_q_mean": candidate_advantage_expected_q_mean,
        "candidate_advantage_normalized_abs_mean": candidate_advantage_normalized_abs_mean,
        "selected_candidate_advantage_percentile": selected_candidate_advantage_percentile,
        "candidate_advantage_actor_total_loss_ratio": candidate_advantage_actor_total_ratio,
        "residual_saturation_penalty_loss": residual_saturation_penalty_loss,
        "residual_saturation_penalty_weight": float(residual_saturation_penalty_weight_value),
        "residual_saturation_penalty_total_loss_ratio": residual_saturation_penalty_total_ratio,
        "residual_saturation_threshold": float(residual_saturation_threshold_value),
        "residual_saturation_rate": residual_saturation_rate,
        "bounded_residual_abs_mean": bounded_residual_abs_mean,
        "candidate_distill_kl_loss": candidate_distill_kl_loss,
        "candidate_distill_kl_loss_weight": float(candidate_distill_kl_loss_weight_value),
        "candidate_distill_temperature": float(candidate_distill_temperature_value),
        "candidate_distill_calibration_mode": candidate_distill_calibration_mode_value,
        "candidate_distill_teacher_scale_mean": candidate_distill_teacher_scale_mean,
        "candidate_distill_teacher_centered_abs_mean": candidate_distill_teacher_centered_abs_mean,
        "candidate_distill_valid_count": candidate_distill_valid_count,
        "candidate_distill_effective_weight_mean": candidate_distill_effective_weight_mean,
        "candidate_distill_teacher_entropy": candidate_distill_teacher_entropy,
        "candidate_distill_policy_teacher_kl": candidate_distill_policy_teacher_kl,
        "candidate_distill_policy_prob_on_teacher_argmax": candidate_distill_policy_prob_on_teacher_argmax,
        "candidate_distill_total_loss_ratio": candidate_distill_total_ratio,
        "execution_match_weight_mean": candidate_distill_effective_weight_mean,
        "selected_logprob": selected,
        "entropy": entropy,
        "advantage": raw_advantage,
        "policy_advantage": policy_advantage,
        "entropy_mean": entropy_mean,
        "selected_action_valid_count": int(selected_valid[agent_mask_tensor].sum()),
        "invalid_logprob_finite_count": int(
            (torch.isfinite(invalid) & (invalid > -1e8)).sum()
        ),
        "mean_reward": float(valid_targets.detach().mean()),
        "mean_advantage": float(mean_advantage.detach()),
        "actor_loss_valid_count": actor_loss_valid_count,
        "actor_loss_valid_rate": float(actor_loss_valid_count / max(1, critic_loss_valid_count)),
        "critic_loss_valid_count": critic_loss_valid_count,
        **advantage_diagnostics,
    }


__all__ = [
    "ADVANTAGE_POLICY_TRANSFORMS",
    "ADVANTAGE_POLICY_TRANSFORM_EPS",
    "DEFAULT_ADVANTAGE_POLICY_TRANSFORM",
    "POLICY_UPDATE_MODES",
    "V102_RELATIVE_POLICY_UPDATE_MODE",
    "DEFAULT_POLICY_UPDATE_MODE",
    "DEFAULT_PPO_CLIP_COEF",
    "CRITIC_TARGET_PROFILES",
    "CRITIC_TARGET_PROFILE_EPS",
    "DEFAULT_CRITIC_TARGET_PROFILE",
    "DEFAULT_LOGIT_DELTA_TRUST_REGION_ENABLED",
    "_named_grad_norm",
    "DEFAULT_MAX_LOGIT_DELTA_MEAN",
    "DEFAULT_MAX_TOP1_CHANGED_RATE",
    "DEFAULT_TRUST_REGION_RETRY_SCALES",
    "DEFAULT_SOFT_LOGIT_TRUST_REGION_ENABLED",
    "DEFAULT_SOFT_TRUST_REGION_MODE",
    "DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE",
    "DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN",
    "DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE",
    "DEFAULT_SOFT_MAX_POLICY_KL_MEAN",
    "DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS",
    "DEFAULT_SOFT_TRUST_REGION_MAX_SKIP_RATE",
    "TRAFFIC_AWARE_SOFT_TRUST_REGION_MODE",
    "TRAFFIC_AWARE_BOUNDED_SOFT_TRUST_REGION_MODE",
    "DEFAULT_TRAFFIC_AWARE_ACCEPTANCE",
    "SOFT_TRUST_REGION_REFERENCE_MODES",
    "DEFAULT_TRAFFIC_RISK_WORSENED_ALPHAS",
    "DEFAULT_TRAFFIC_RISK_NOT_WORSENED_ALPHAS",
    "TRAFFIC_RISK_PROXY_FIELDS",
    "TRAFFIC_AWARE_TRUST_REGION_FIELDS",
    "LOGIT_TRUST_REGION_MOVEMENT_FIELDS",
    "SOFT_TRUST_REGION_REFERENCE_FIELDS",
    "UNAVAILABLE_TRUST_REGION_FIELD",
    "_grads",
    "assign_scaled_module_gradients",
    "clone_module_gradients",
    "clone_module_parameters",
    "compute_logit_delta_trust_region_diagnostics",
    "compute_soft_trust_region_reference_diagnostics",
    "interpolate_module_parameters",
    "module_parameter_fingerprint",
    "normalize_advantage_policy_transform",
    "normalize_policy_update_mode",
    "build_selected_vs_rest_relative_credit_loss",
    "assert_finite_update_losses",
    "assert_finite_update_gradients",
    "normalize_ppo_clip_coef",
    "normalize_critic_target_profile",
    "normalize_soft_trust_region_reference_mode",
    "parse_soft_param_interpolation_alphas",
    "parse_trust_region_retry_scales",
    "resolve_standardize_actor_loss_scale",
    "restore_module_parameters",
    "run_actor_critic_update_step",
    "run_logit_delta_trust_region_attempts",
    "run_soft_logit_trust_region_param_interpolation",
    "summarize_training_update",
]


