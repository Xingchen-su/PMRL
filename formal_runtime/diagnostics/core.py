from __future__ import annotations
"""Merged diagnostics implementation: readable source sections."""

# ===== original module: accepted_update_direction_audit.py =====
import hashlib
import itertools
import json
import math
from typing import Any, Iterable, Mapping, Sequence


UNAVAILABLE = "unavailable"

_EXACT_OFFLINE_FIELDS = (
    "update_index_available",
    "per_sample_available",
    "pre_actor_available",
    "post_actor_available",
    "optimizer_state_available",
    "raw_advantage_available",
    "transformed_advantage_available",
    "selected_action_available",
    "old_logp_available",
    "new_logp_before_step_available",
    "interpolation_alpha_available",
    "accepted_skipped_available",
    "committed_delta_available",
)


def _to_float(value: Any) -> float | None:
    if value in {None, UNAVAILABLE, ""}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _vector_sub(left: Sequence[float], right: Sequence[float]) -> list[float]:
    if len(left) != len(right):
        raise ValueError("vector lengths must match")
    return [float(a) - float(b) for a, b in zip(left, right)]


def _vector_l2(values: Sequence[float]) -> float:
    return float(math.sqrt(sum(float(v) * float(v) for v in values)))


def _bool_label(value: bool) -> str:
    return "yes" if bool(value) else "no"


def _fingerprint_sequence(values: Sequence[Any]) -> str:
    payload = json.dumps(list(values), sort_keys=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fingerprint_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        return _fingerprint_sequence(value)
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()


def _mean_or_unavailable(values: Sequence[Any]) -> float | str:
    parsed = [_to_float(value) for value in values]
    numeric = [float(value) for value in parsed if value is not None]
    if not numeric:
        return UNAVAILABLE
    return round(float(sum(numeric) / len(numeric)), 12)


def classify_accepted_update_lifecycle(
    *,
    final_action: Any,
    actor_update_executed: Any,
    actor_update_skipped: Any,
    actor_param_interpolation_alpha: Any,
) -> str:
    outcome = classify_committed_update_outcome(
        final_action=final_action,
        actor_update_executed=actor_update_executed,
        actor_update_skipped=actor_update_skipped,
        actor_param_interpolation_alpha=actor_param_interpolation_alpha,
    )
    commit_kind = str(outcome.get("commit_kind", "skipped"))
    mapping = {
        "full_commit": "normal_accepted",
        "under_cap_full_commit": "under_cap_full_commit",
        "alpha075_interpolated_commit": "alpha075_interpolated_commit",
        "interpolated_commit": "alpha075_interpolated_commit",
        "over_cap_skipped": "over_cap_skipped",
        "skipped": "other_safety_skipped",
    }
    return mapping.get(commit_kind, "other_safety_skipped")


def classify_committed_update_outcome(
    *,
    final_action: Any,
    actor_update_executed: Any,
    actor_update_skipped: Any,
    actor_param_interpolation_alpha: Any,
) -> dict[str, Any]:
    action = str(final_action or "")
    executed = int(bool(int(actor_update_executed))) if str(actor_update_executed).strip() not in {"", UNAVAILABLE} else 0
    skipped = int(bool(int(actor_update_skipped))) if str(actor_update_skipped).strip() not in {"", UNAVAILABLE} else 0
    alpha = _to_float(actor_param_interpolation_alpha)
    commit_kind = "skipped"
    committed = False
    if action == "traffic_aware_bounded_skip_over_cap":
        commit_kind = "over_cap_skipped"
    elif executed and not skipped:
        committed = True
        if action == "applied":
            commit_kind = "full_commit"
        elif action == "traffic_aware_cap_checked_applied" and (alpha is None or abs(alpha - 1.0) < 1.0e-9):
            commit_kind = "under_cap_full_commit"
        elif alpha is not None and abs(alpha - 0.75) < 1.0e-9:
            commit_kind = "alpha075_interpolated_commit"
        elif alpha is not None and alpha < 1.0:
            commit_kind = "interpolated_commit"
        else:
            commit_kind = "full_commit"
    return {
        "final_action": action,
        "commit_kind": commit_kind,
        "committed_update_available": "yes" if committed else "no",
        "actor_param_interpolation_alpha": alpha if alpha is not None else UNAVAILABLE,
    }


def build_accepted_update_batch_sample_rows(
    *,
    episode: int,
    rollout_index: int,
    update_index: int,
    attempt_index: int,
    tls_ids: Sequence[Any],
    current_phase_ids: Sequence[Any],
    selected_candidate_idx: Sequence[Any],
    selected_phase_ids: Sequence[Any],
    valid_sample_mask: Sequence[Any],
    raw_advantage: Sequence[Any],
    transformed_advantage: Sequence[Any],
    rollout_old_logp: Sequence[Any],
    current_logp_pre_step: Sequence[Any],
    post_proposal_logp: Sequence[Any],
    post_commit_logp: Sequence[Any],
) -> list[dict[str, Any]]:
    lengths = {
        len(tls_ids),
        len(current_phase_ids),
        len(selected_candidate_idx),
        len(selected_phase_ids),
        len(valid_sample_mask),
        len(raw_advantage),
        len(transformed_advantage),
        len(rollout_old_logp),
        len(current_logp_pre_step),
        len(post_proposal_logp),
        len(post_commit_logp),
    }
    if len(lengths) != 1:
        raise ValueError("sample-aligned sequences must share the same length")
    rows: list[dict[str, Any]] = []
    for sample_index in range(len(tls_ids)):
        current_phase = current_phase_ids[sample_index]
        selected_phase = selected_phase_ids[sample_index]
        raw_value = _to_float(raw_advantage[sample_index])
        transformed_value = _to_float(transformed_advantage[sample_index])
        rows.append(
            {
                "episode": int(episode),
                "rollout_index": int(rollout_index),
                "update_index": int(update_index),
                "attempt_index": int(attempt_index),
                "sample_index": int(sample_index),
                "intersection_id": str(tls_ids[sample_index]),
                "TLS index": str(tls_ids[sample_index]),
                "current_phase": int(current_phase),
                "selected_candidate_idx": int(selected_candidate_idx[sample_index]),
                "selected_candidate": int(selected_candidate_idx[sample_index]),
                "selected_phase_id": int(selected_phase),
                "executed_candidate": int(selected_phase),
                "selected_is_current_phase": _bool_label(int(selected_phase) == int(current_phase)),
                "selected_requires_switch": _bool_label(int(selected_phase) != int(current_phase)),
                "raw_advantage": raw_value if raw_value is not None else UNAVAILABLE,
                "transformed_advantage": transformed_value if transformed_value is not None else UNAVAILABLE,
                "advantage_sign": (
                    "positive"
                    if transformed_value is not None and transformed_value > 0.0
                    else "negative"
                    if transformed_value is not None and transformed_value < 0.0
                    else "zero"
                    if transformed_value is not None
                    else UNAVAILABLE
                ),
                "rollout_old_logp": _to_float(rollout_old_logp[sample_index]),
                "current_logp_pre_step": _to_float(current_logp_pre_step[sample_index]),
                "post_proposal_logp": _to_float(post_proposal_logp[sample_index]),
                "post_commit_logp": _to_float(post_commit_logp[sample_index]),
                "current_logp_post_proposal": _to_float(post_proposal_logp[sample_index]),
                "current_logp_post_commit": _to_float(post_commit_logp[sample_index]),
                "sample_weight": 1.0 if bool(valid_sample_mask[sample_index]) else 0.0,
                "valid_sample": _bool_label(bool(valid_sample_mask[sample_index])),
            }
        )
    return rows


def summarize_parameter_stage_deltas(
    *,
    theta_before: Sequence[float],
    adam_full_proposal: Sequence[float],
    bounded_committed: Sequence[float],
    final_runtime: Sequence[float],
) -> dict[str, Any]:
    proposal_delta = _vector_sub(adam_full_proposal, theta_before)
    committed_delta = _vector_sub(bounded_committed, theta_before)
    runtime_delta = _vector_sub(final_runtime, theta_before)
    return {
        "proposal_delta_l2": _vector_l2(proposal_delta),
        "committed_delta_l2": _vector_l2(committed_delta),
        "final_runtime_delta_l2": _vector_l2(runtime_delta),
        "proposal_equals_runtime": _bool_label(all(abs(a - b) <= 1.0e-12 for a, b in zip(adam_full_proposal, final_runtime))),
        "committed_equals_runtime": _bool_label(all(abs(a - b) <= 1.0e-12 for a, b in zip(bounded_committed, final_runtime))),
    }


def build_accepted_update_runtime_trace_row(
    *,
    episode: int,
    rollout_index: int,
    update_index: int,
    attempt_index: int,
    final_action: Any,
    actor_update_executed: Any,
    actor_update_skipped: Any,
    actor_param_interpolation_alpha: Any,
    skip_reason: Any,
    valid_sample_count: int,
    selected_candidate_idx: Sequence[Any],
    theta_before: Sequence[float],
    theta_after_adam_full_proposal: Sequence[float],
    theta_after_bounded_commit: Sequence[float],
    theta_final_runtime: Sequence[float],
    rollout_old_logp: Sequence[Any],
    current_logp_pre_step: Sequence[Any],
    current_logp_post_proposal: Sequence[Any],
    current_logp_post_commit: Sequence[Any],
    candidate0_candidate4_gap_before: Any = UNAVAILABLE,
    candidate0_candidate4_gap_post_proposal: Any = UNAVAILABLE,
    candidate0_candidate4_gap_post_commit: Any = UNAVAILABLE,
    candidate0_candidate4_gap_final_runtime: Any = UNAVAILABLE,
    candidate_query_gap_contribution: Any = UNAVAILABLE,
    movement_key_gap_contribution: Any = UNAVAILABLE,
    movement_value_gap_contribution: Any = UNAVAILABLE,
    logit_head_gap_contribution: Any = UNAVAILABLE,
) -> dict[str, Any]:
    stage_summary = summarize_parameter_stage_deltas(
        theta_before=theta_before,
        adam_full_proposal=theta_after_adam_full_proposal,
        bounded_committed=theta_after_bounded_commit,
        final_runtime=theta_final_runtime,
    )
    lifecycle = classify_accepted_update_lifecycle(
        final_action=final_action,
        actor_update_executed=actor_update_executed,
        actor_update_skipped=actor_update_skipped,
        actor_param_interpolation_alpha=actor_param_interpolation_alpha,
    )
    committed_zero = stage_summary["committed_delta_l2"] <= 1.0e-12
    runtime_zero = stage_summary["final_runtime_delta_l2"] <= 1.0e-12
    gap_before = _to_float(candidate0_candidate4_gap_before)
    gap_proposal = _to_float(candidate0_candidate4_gap_post_proposal)
    gap_commit = _to_float(candidate0_candidate4_gap_post_commit)
    gap_runtime = _to_float(candidate0_candidate4_gap_final_runtime)
    proposal_gap_delta = (
        float(gap_proposal - gap_before)
        if gap_before is not None and gap_proposal is not None
        else UNAVAILABLE
    )
    committed_gap_delta = (
        float(gap_commit - gap_before)
        if gap_before is not None and gap_commit is not None
        else UNAVAILABLE
    )
    final_runtime_gap_delta = (
        float(gap_runtime - gap_before)
        if gap_before is not None and gap_runtime is not None
        else UNAVAILABLE
    )
    return {
        "episode": int(episode),
        "rollout_index": int(rollout_index),
        "update_index": int(update_index),
        "attempt_index": int(attempt_index),
        "update_lifecycle": lifecycle,
        "bounded_alpha": _to_float(actor_param_interpolation_alpha) if _to_float(actor_param_interpolation_alpha) is not None else UNAVAILABLE,
        "accepted": _bool_label(lifecycle in {"normal_accepted", "under_cap_full_commit", "alpha075_interpolated_commit"}),
        "skipped_reason": str(skip_reason or ""),
        "final_action": str(final_action or ""),
        "skip_reason": str(skip_reason or ""),
        "actor_update_executed": int(bool(int(actor_update_executed))) if str(actor_update_executed).strip() not in {"", UNAVAILABLE} else 0,
        "actor_update_skipped": int(bool(int(actor_update_skipped))) if str(actor_update_skipped).strip() not in {"", UNAVAILABLE} else 0,
        "actor_param_interpolation_alpha": _to_float(actor_param_interpolation_alpha) if _to_float(actor_param_interpolation_alpha) is not None else UNAVAILABLE,
        "valid_sample_count": int(valid_sample_count),
        "selected_candidate_idx_sequence": "|".join(str(int(value)) for value in selected_candidate_idx),
        "selected_candidate_idx_fingerprint": _fingerprint_sequence([int(value) for value in selected_candidate_idx]),
        "theta_before_fingerprint": _fingerprint_value(theta_before),
        "theta_after_Adam_full_proposal_fingerprint": _fingerprint_value(theta_after_adam_full_proposal),
        "theta_after_bounded_commit_fingerprint": _fingerprint_value(theta_after_bounded_commit),
        "theta_final_runtime_fingerprint": _fingerprint_value(theta_final_runtime),
        "theta_before_hash": _fingerprint_value(theta_before),
        "theta_after_adam_proposal_hash": _fingerprint_value(theta_after_adam_full_proposal),
        "theta_after_bounded_commit_hash": _fingerprint_value(theta_after_bounded_commit),
        "theta_final_runtime_hash": _fingerprint_value(theta_final_runtime),
        "proposal_parameter_delta_l2": stage_summary["proposal_delta_l2"],
        "committed_parameter_delta_l2": 0.0 if lifecycle in {"over_cap_skipped", "other_safety_skipped"} else stage_summary["committed_delta_l2"],
        "final_runtime_parameter_delta_l2": 0.0 if lifecycle in {"over_cap_skipped", "other_safety_skipped"} else stage_summary["final_runtime_delta_l2"],
        "proposal_parameter_delta_norm": stage_summary["proposal_delta_l2"],
        "committed_parameter_delta_norm": 0.0 if lifecycle in {"over_cap_skipped", "other_safety_skipped"} else stage_summary["committed_delta_l2"],
        "final_runtime_parameter_delta_norm": 0.0 if lifecycle in {"over_cap_skipped", "other_safety_skipped"} else stage_summary["final_runtime_delta_l2"],
        "committed_parameter_delta_is_zero": _bool_label(committed_zero or lifecycle in {"over_cap_skipped", "other_safety_skipped"}),
        "final_runtime_parameter_delta_is_zero": _bool_label(runtime_zero or lifecycle in {"over_cap_skipped", "other_safety_skipped"}),
        "candidate0_candidate4_gap_before": gap_before if gap_before is not None else UNAVAILABLE,
        "candidate0_candidate4_gap_post_proposal": gap_proposal if gap_proposal is not None else UNAVAILABLE,
        "candidate0_candidate4_gap_post_commit": gap_commit if gap_commit is not None else UNAVAILABLE,
        "candidate0_candidate4_gap_final_runtime": gap_runtime if gap_runtime is not None else UNAVAILABLE,
        "proposal_gap_delta": proposal_gap_delta,
        "committed_gap_delta": committed_gap_delta,
        "final_runtime_gap_delta": final_runtime_gap_delta,
        "candidate_query_gap_contribution": candidate_query_gap_contribution,
        "movement_key_gap_contribution": movement_key_gap_contribution,
        "movement_value_gap_contribution": movement_value_gap_contribution,
        "logit_head_gap_contribution": logit_head_gap_contribution,
        "rollout_old_logp_mean": _mean_or_unavailable(rollout_old_logp),
        "current_logp_pre_step_mean": _mean_or_unavailable(current_logp_pre_step),
        "current_logp_post_proposal_mean": _mean_or_unavailable(current_logp_post_proposal),
        "current_logp_post_commit_mean": _mean_or_unavailable(current_logp_post_commit),
        "rollout_old_logp_fingerprint": _fingerprint_sequence(list(rollout_old_logp)),
        "current_logp_pre_step_fingerprint": _fingerprint_sequence(list(current_logp_pre_step)),
        "current_logp_post_proposal_fingerprint": _fingerprint_sequence(list(current_logp_post_proposal)),
        "current_logp_post_commit_fingerprint": _fingerprint_sequence(list(current_logp_post_commit)),
    }


def _gap_from_candidate_logits(candidate0_logit: Any, candidate4_logit: Any) -> float | str:
    candidate0 = _to_float(candidate0_logit)
    candidate4 = _to_float(candidate4_logit)
    if candidate0 is None or candidate4 is None:
        return UNAVAILABLE
    return float(candidate0 - candidate4)


def _delta_from_baseline(value: Any, baseline: Any) -> float | str:
    parsed_value = _to_float(value)
    parsed_baseline = _to_float(baseline)
    if parsed_value is None or parsed_baseline is None:
        return UNAVAILABLE
    return float(parsed_value - parsed_baseline)


def build_localized_target_gap_trace_row(
    *,
    episode: int,
    update_index: int,
    panel_id: str,
    seed: int,
    decision: int,
    tls_index: int,
    current_phase: int,
    update_lifecycle: str,
    bounded_alpha: Any,
    candidate0_logit_before: Any,
    candidate4_logit_before: Any,
    candidate0_logit_post_proposal: Any,
    candidate4_logit_post_proposal: Any,
    candidate0_logit_post_commit: Any,
    candidate4_logit_post_commit: Any,
    candidate0_logit_final_runtime: Any,
    candidate4_logit_final_runtime: Any,
    top1_before: Any,
    top1_post_proposal: Any,
    top1_post_commit: Any,
    top1_final_runtime: Any,
    rng_before_hash: Any,
    rng_after_hash: Any,
    actor_state_before_hash: Any,
    actor_state_after_hash: Any,
) -> dict[str, Any]:
    gap_before = _gap_from_candidate_logits(candidate0_logit_before, candidate4_logit_before)
    gap_post_proposal = _gap_from_candidate_logits(candidate0_logit_post_proposal, candidate4_logit_post_proposal)
    gap_post_commit = _gap_from_candidate_logits(candidate0_logit_post_commit, candidate4_logit_post_commit)
    gap_final_runtime = _gap_from_candidate_logits(candidate0_logit_final_runtime, candidate4_logit_final_runtime)
    return {
        "episode": int(episode),
        "update_index": int(update_index),
        "panel_id": str(panel_id),
        "seed": int(seed),
        "decision": int(decision),
        "tls_index": int(tls_index),
        "current_phase": int(current_phase),
        "update_lifecycle": str(update_lifecycle),
        "bounded_alpha": _to_float(bounded_alpha) if _to_float(bounded_alpha) is not None else UNAVAILABLE,
        "candidate0_logit_before": _to_float(candidate0_logit_before),
        "candidate4_logit_before": _to_float(candidate4_logit_before),
        "gap_before": gap_before,
        "candidate0_logit_post_proposal": _to_float(candidate0_logit_post_proposal),
        "candidate4_logit_post_proposal": _to_float(candidate4_logit_post_proposal),
        "gap_post_proposal": gap_post_proposal,
        "candidate0_logit_post_commit": _to_float(candidate0_logit_post_commit),
        "candidate4_logit_post_commit": _to_float(candidate4_logit_post_commit),
        "gap_post_commit": gap_post_commit,
        "candidate0_logit_final_runtime": _to_float(candidate0_logit_final_runtime),
        "candidate4_logit_final_runtime": _to_float(candidate4_logit_final_runtime),
        "gap_final_runtime": gap_final_runtime,
        "proposal_gap_delta": _delta_from_baseline(gap_post_proposal, gap_before),
        "committed_gap_delta": _delta_from_baseline(gap_post_commit, gap_before),
        "final_runtime_gap_delta": _delta_from_baseline(gap_final_runtime, gap_before),
        "top1_before": top1_before,
        "top1_post_proposal": top1_post_proposal,
        "top1_post_commit": top1_post_commit,
        "top1_final_runtime": top1_final_runtime,
        "rng_before_hash": str(rng_before_hash),
        "rng_after_hash": str(rng_after_hash),
        "rng_unchanged": _bool_label(str(rng_before_hash) == str(rng_after_hash)),
        "actor_state_before_hash": str(actor_state_before_hash),
        "actor_state_after_hash": str(actor_state_after_hash),
        "actor_state_unchanged_by_diagnostic": _bool_label(
            str(actor_state_before_hash) == str(actor_state_after_hash)
        ),
    }


def _subset_key(modules: Sequence[str]) -> frozenset[str]:
    return frozenset(str(module) for module in modules)


def build_localized_module_gap_shapley_rows(
    *,
    episode: int,
    update_index: int,
    panel_id: str,
    stage: str,
    modules: Sequence[str],
    subset_gap_values: Mapping[frozenset[str], Any],
    parameter_coverage: str,
) -> list[dict[str, Any]]:
    names = [str(module) for module in modules]
    subset_values = {frozenset(str(module) for module in key): float(value) for key, value in subset_gap_values.items()}
    expected_subsets = {
        _subset_key(subset)
        for size in range(len(names) + 1)
        for subset in itertools.combinations(names, size)
    }
    missing = expected_subsets.difference(subset_values)
    if missing:
        raise ValueError("subset_gap_values must include all module coalitions")
    factorial = math.factorial(len(names))
    shapley = {module: 0.0 for module in names}
    for module in names:
        others = [candidate for candidate in names if candidate != module]
        for size in range(len(others) + 1):
            for subset in itertools.combinations(others, size):
                subset_key = _subset_key(subset)
                with_module = _subset_key(tuple(subset) + (module,))
                weight = math.factorial(size) * math.factorial(len(names) - size - 1) / factorial
                shapley[module] += weight * (subset_values[with_module] - subset_values[subset_key])
    endpoint_gap_delta = subset_values[_subset_key(names)] - subset_values[_subset_key(())]
    shapley_sum = float(sum(shapley.values()))
    efficiency_error = float(shapley_sum - endpoint_gap_delta)
    return [
        {
            "episode": int(episode),
            "update_index": int(update_index),
            "panel_id": str(panel_id),
            "stage": str(stage),
            "module": module,
            "shapley_gap_contribution": float(shapley[module]),
            "endpoint_gap_delta": float(endpoint_gap_delta),
            "shapley_sum": shapley_sum,
            "efficiency_error": efficiency_error,
            "parameter_coverage": str(parameter_coverage),
        }
        for module in names
    ]


def build_decision_action_trace_rows(
    *,
    episode: int,
    decision_step: int,
    tls_ids: Sequence[Any],
    requested_action_idx: Sequence[Any],
    requested_phase_ids: Sequence[Any],
    executed_phase_ids: Sequence[Any],
    executed_action_idx: Sequence[Any],
) -> list[dict[str, Any]]:
    lengths = {
        len(tls_ids),
        len(requested_action_idx),
        len(requested_phase_ids),
        len(executed_phase_ids),
        len(executed_action_idx),
    }
    if len(lengths) != 1:
        raise ValueError("decision-action trace sequences must share the same length")
    rows: list[dict[str, Any]] = []
    for index, tls_id in enumerate(tls_ids):
        requested_idx = int(requested_action_idx[index])
        requested_phase = int(requested_phase_ids[index])
        executed_phase = int(executed_phase_ids[index])
        executed_idx = int(executed_action_idx[index])
        rows.append(
            {
                "episode": int(episode),
                "decision_step": int(decision_step),
                "intersection_id": str(tls_id),
                "requested_action_idx": requested_idx,
                "requested_phase_id": requested_phase,
                "executed_phase_id": executed_phase,
                "executed_action_idx": executed_idx,
                "actor_executed_action_match": _bool_label(requested_idx == executed_idx),
                "requested_executed_phase_match": _bool_label(requested_phase == executed_phase),
            }
        )
    return rows


__all__ = [
    "UNAVAILABLE",
    "build_accepted_update_batch_sample_rows",
    "build_decision_action_trace_rows",
    "build_accepted_update_runtime_trace_row",
    "build_runtime_fingerprint",
    "build_localized_module_gap_shapley_rows",
    "build_localized_target_gap_trace_row",
    "build_target_gap_trace_row",
    "classify_accepted_update_lifecycle",
    "classify_accepted_update_asset_recoverability",
    "classify_committed_update_outcome",
    "compute_gradient_optimizer_commit_alignment",
    "evaluate_update_replay_parity_gate",
    "summarize_localized_target_gap_trace",
    "summarize_parameter_stage_deltas",
    "validate_localized_panel_asset_manifest",
]


# ===== original module: actor_module_decomposition.py =====
import copy
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import torch


PRIMARY_GROUPS = (
    "candidate_query",
    "movement_key",
    "movement_value",
    "logit_head",
)
ALL_GROUPS = PRIMARY_GROUPS + ("shared_other",)


# ===== original module: audit_tools.py =====
# ---- reset_audit.py ----

from pathlib import Path
RESET_AUDIT_FIELDS = [
    "episode",
    "seed",
    "episode_seed",
    "sumo_seed",
    "episode_seed_mode",
    "sim_start_time",
    "route_file",
    "route_file_hash",
    "net_file",
    "net_file_hash",
    "initial_loaded_vehicle_count",
    "initial_departed_vehicle_count",
    "initial_running_vehicle_count",
    "initial_arrived_vehicle_count",
    "tls_id",
    "initial_phase_id",
    "initial_phase_state",
    "initial_phase_elapsed_time",
    "initial_min_hold_counter",
    "dispatch_state_reset_status",
    "last_served_state_reset_status",
    "movement_service_age_reset_status",
    "exploration_rng_state_hash",
    "action_rng_state_hash",
    "numpy_rng_state_hash",
    "torch_rng_state_hash",
]


def hash_file(path: str | Path | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return "missing"
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    data = repr(value).encode("utf-8", errors="replace")
    return hashlib.sha256(data).hexdigest()[:16]


def _status(ok: bool) -> str:
    return "reset" if bool(ok) else "not_reset"


def build_reset_audit_rows(
    *,
    episode: int,
    seed: int,
    episode_seed: int,
    sumo_seed: int,
    episode_seed_mode: str,
    sim_start_time: float,
    route_file: str,
    route_file_hash: str,
    net_file: str,
    net_file_hash: str,
    tls_snapshots: list[dict[str, Any]],
    initial_counts: dict[str, Any] | None = None,
    dispatch_state_reset: bool = True,
    last_served_state_reset: bool = True,
    movement_service_age_reset: bool = True,
    rng_hashes: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    initial_counts = dict(initial_counts or {})
    rng_hashes = dict(rng_hashes or {})
    rows: list[dict[str, Any]] = []
    for snapshot in list(tls_snapshots or []):
        row = {
            "episode": int(episode),
            "seed": int(seed),
            "episode_seed": int(episode_seed),
            "sumo_seed": int(sumo_seed),
            "episode_seed_mode": str(episode_seed_mode),
            "sim_start_time": float(sim_start_time),
            "route_file": str(route_file or ""),
            "route_file_hash": str(route_file_hash or ""),
            "net_file": str(net_file or ""),
            "net_file_hash": str(net_file_hash or ""),
            "initial_loaded_vehicle_count": int(initial_counts.get("loaded", initial_counts.get("loaded_vehicle_count", 0)) or 0),
            "initial_departed_vehicle_count": int(initial_counts.get("departed", initial_counts.get("departed_vehicle_count", 0)) or 0),
            "initial_running_vehicle_count": int(initial_counts.get("running", initial_counts.get("running_vehicle_count", 0)) or 0),
            "initial_arrived_vehicle_count": int(initial_counts.get("arrived", initial_counts.get("arrived_vehicle_count", 0)) or 0),
            "tls_id": str(snapshot.get("tls_id", "")),
            "initial_phase_id": int(snapshot.get("initial_phase_id", snapshot.get("phase_id", 0)) or 0),
            "initial_phase_state": str(snapshot.get("initial_phase_state", snapshot.get("phase_state", "")) or ""),
            "initial_phase_elapsed_time": float(snapshot.get("initial_phase_elapsed_time", snapshot.get("phase_elapsed_time", 0.0)) or 0.0),
            "initial_min_hold_counter": int(snapshot.get("initial_min_hold_counter", 0) or 0),
            "dispatch_state_reset_status": _status(dispatch_state_reset),
            "last_served_state_reset_status": _status(last_served_state_reset),
            "movement_service_age_reset_status": _status(movement_service_age_reset),
            "exploration_rng_state_hash": str(rng_hashes.get("exploration", rng_hashes.get("exploration_rng_state_hash", ""))),
            "action_rng_state_hash": str(rng_hashes.get("action", rng_hashes.get("action_rng_state_hash", ""))),
            "numpy_rng_state_hash": str(rng_hashes.get("numpy", rng_hashes.get("numpy_rng_state_hash", ""))),
            "torch_rng_state_hash": str(rng_hashes.get("torch", rng_hashes.get("torch_rng_state_hash", ""))),
        }
        rows.append({field: row.get(field, "") for field in RESET_AUDIT_FIELDS})
    return rows


def summarize_reset_determinism(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reasons: list[str] = []
    if not rows:
        return {"reset_consistent": False, "reset_inconsistent": True, "reasons": "no_rows", "row_count": 0}
    for status_field, reason in (
        ("dispatch_state_reset_status", "dispatch_state_not_reset"),
        ("last_served_state_reset_status", "last_served_state_not_reset"),
        ("movement_service_age_reset_status", "movement_service_age_not_reset"),
    ):
        if any(str(row.get(status_field, "")) != "reset" for row in rows):
            reasons.append(reason)
    reference_keys = [
        "sim_start_time",
        "route_file_hash",
        "net_file_hash",
        "tls_id",
        "initial_phase_id",
        "initial_phase_state",
        "initial_min_hold_counter",
    ]
    by_tls: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_tls.setdefault(str(row.get("tls_id", "")), []).append(row)
    for tls_rows in by_tls.values():
        first = tls_rows[0]
        for key in reference_keys:
            values = {str(row.get(key, "")) for row in tls_rows}
            if len(values) > 1:
                reasons.append(f"{key}_inconsistent")
    reasons = list(dict.fromkeys(reasons))
    return {
        "reset_consistent": not reasons,
        "reset_inconsistent": bool(reasons),
        "reasons": ";".join(reasons),
        "row_count": len(rows),
        "tls_count": len(by_tls),
    }


# ---- movement_audit.py ----

from dataclasses import dataclass, field

MOVEMENT_INVENTORY_FIELDS = [
    "tls_id",
    "link_index",
    "incoming_lane",
    "outgoing_lane",
    "via_lane",
    "movement_id",
    "controlled_by_phase_id",
    "served_phase_ids",
]

MOVEMENT_STEP_FIELDS = [
    "episode",
    "decision_step",
    "sim_time",
    "tls_id",
    "movement_id",
    "incoming_lane",
    "outgoing_lane",
    "is_served_by_current_phase",
    "is_served_by_selected_phase",
    "is_served_by_executed_phase",
    "movement_queue",
    "movement_wait",
    "movement_halting_count",
    "movement_speed_mean",
    "movement_occupancy",
    "last_served_decision",
    "service_age_decisions",
    "service_age_seconds",
]

MOVEMENT_STEP_SUMMARY_FIELDS = [
    "episode",
    "decision_step",
    "sim_time",
    "tls_id",
    "movement_count",
    "served_movement_count",
    "unserved_movement_count",
    "served_queue_sum",
    "unserved_queue_sum",
    "served_wait_sum",
    "unserved_wait_sum",
    "max_service_age_decisions",
    "max_service_age_seconds",
]


def build_movement_id(tls_id: str, incoming_lane: str, outgoing_lane: str) -> str:
    return f"{tls_id}|{incoming_lane}->{outgoing_lane}"


def _phase_serves_link(phase_state: str, link_index: int) -> bool:
    if link_index < 0 or link_index >= len(str(phase_state)):
        return False
    return str(phase_state)[link_index].lower() == "g"


def build_movement_inventory(
    *,
    tls_id: str,
    controlled_links: list[Any],
    phase_states: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    phase_states = {int(k): str(v) for k, v in dict(phase_states or {}).items()}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for link_index, link_group in enumerate(list(controlled_links or [])):
        for link in list(link_group or []):
            incoming = str(link[0]) if len(link) > 0 else ""
            outgoing = str(link[1]) if len(link) > 1 else ""
            via = str(link[2]) if len(link) > 2 else ""
            key = (incoming, outgoing, int(link_index))
            if key in seen:
                continue
            seen.add(key)
            served_phase_ids = [pid for pid, state in phase_states.items() if _phase_serves_link(state, int(link_index))]
            movement_id = build_movement_id(str(tls_id), incoming, outgoing)
            row = {
                "tls_id": str(tls_id),
                "link_index": int(link_index),
                "incoming_lane": incoming,
                "outgoing_lane": outgoing,
                "via_lane": via,
                "movement_id": movement_id,
                "controlled_by_phase_id": int(served_phase_ids[0]) if served_phase_ids else "",
                "served_phase_ids": ";".join(str(v) for v in served_phase_ids),
            }
            rows.append(row)
    return rows


@dataclass
class MovementServiceAgeTracker:
    last_served_decision: dict[str, int] = field(default_factory=dict)
    age_decisions: dict[str, int] = field(default_factory=dict)

    def reset(self) -> None:
        self.last_served_decision.clear()
        self.age_decisions.clear()

    def observe(self, movement_id: str, *, decision_step: int, served: bool) -> dict[str, int]:
        current_age = int(self.age_decisions.get(movement_id, 0))
        last_served = int(self.last_served_decision.get(movement_id, -1))
        if served:
            self.age_decisions[movement_id] = 0
            self.last_served_decision[movement_id] = int(decision_step)
        else:
            self.age_decisions[movement_id] = current_age + 1
        return {"service_age_decisions": current_age, "last_served_decision": last_served}


def _lane_metric(lane_metric_snapshot: dict[str, Any], lane_id: str, *names: str) -> float:
    metrics = dict(lane_metric_snapshot.get(str(lane_id), {}) or {})
    for name in names:
        if name in metrics and metrics[name] not in (None, ""):
            try:
                return float(metrics[name])
            except (TypeError, ValueError):
                pass
    return 0.0


def _served_phase_ids(row: dict[str, Any]) -> set[int]:
    values = str(row.get("served_phase_ids", ""))
    result = set()
    for item in values.split(";"):
        if item == "":
            continue
        try:
            result.add(int(item))
        except ValueError:
            pass
    if row.get("controlled_by_phase_id", "") != "":
        try:
            result.add(int(row.get("controlled_by_phase_id")))
        except (TypeError, ValueError):
            pass
    return result


def build_movement_step_rows(
    *,
    episode: int,
    decision_step: int,
    sim_time: float,
    tls_id: str,
    inventory_rows: list[dict[str, Any]],
    current_phase_id: int | str,
    selected_phase_id: int | str,
    executed_phase_id: int | str,
    lane_metric_snapshot: dict[str, Any],
    service_tracker: MovementServiceAgeTracker,
    decision_seconds: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for movement in list(inventory_rows or []):
        if str(movement.get("tls_id", "")) != str(tls_id):
            continue
        served_ids = _served_phase_ids(movement)
        current_served = _phase_in_set(current_phase_id, served_ids)
        selected_served = _phase_in_set(selected_phase_id, served_ids)
        executed_served = _phase_in_set(executed_phase_id, served_ids)
        age = service_tracker.observe(str(movement["movement_id"]), decision_step=int(decision_step), served=executed_served)
        incoming_lane = str(movement.get("incoming_lane", ""))
        queue = _lane_metric(lane_metric_snapshot, incoming_lane, "queue", "queue_length", "vehicle_count", "halt_count")
        halt = _lane_metric(lane_metric_snapshot, incoming_lane, "halt_count", "halting_count", "halt")
        wait = _lane_metric(lane_metric_snapshot, incoming_lane, "waiting_time", "wait", "accumulated_waiting_time")
        speed = _lane_metric(lane_metric_snapshot, incoming_lane, "speed", "mean_speed")
        occupancy = _lane_metric(lane_metric_snapshot, incoming_lane, "occupancy")
        row = {
            "episode": int(episode),
            "decision_step": int(decision_step),
            "sim_time": float(sim_time),
            "tls_id": str(tls_id),
            "movement_id": str(movement["movement_id"]),
            "incoming_lane": incoming_lane,
            "outgoing_lane": str(movement.get("outgoing_lane", "")),
            "is_served_by_current_phase": bool(current_served),
            "is_served_by_selected_phase": bool(selected_served),
            "is_served_by_executed_phase": bool(executed_served),
            "movement_queue": float(queue),
            "movement_wait": float(wait),
            "movement_halting_count": float(halt),
            "movement_speed_mean": float(speed),
            "movement_occupancy": float(occupancy),
            "last_served_decision": int(age["last_served_decision"]),
            "service_age_decisions": int(age["service_age_decisions"]),
            "service_age_seconds": float(age["service_age_decisions"]) * float(decision_seconds),
        }
        rows.append(row)
    return rows


def _phase_in_set(phase_id: int | str, served_ids: set[int]) -> bool:
    try:
        return int(phase_id) in served_ids
    except (TypeError, ValueError):
        return False


def summarize_movement_steps(rows: list[dict[str, Any]]) -> dict[str, Any]:
    movement_count = len(rows)
    served_rows = [r for r in rows if bool(r.get("is_served_by_executed_phase", False))]
    unserved_rows = [r for r in rows if not bool(r.get("is_served_by_executed_phase", False))]
    return {
        "movement_count": int(movement_count),
        "served_movement_count": len(served_rows),
        "unserved_movement_count": len(unserved_rows),
        "served_queue_sum": sum(float(r.get("movement_queue", 0.0) or 0.0) for r in served_rows),
        "unserved_queue_sum": sum(float(r.get("movement_queue", 0.0) or 0.0) for r in unserved_rows),
        "served_wait_sum": sum(float(r.get("movement_wait", 0.0) or 0.0) for r in served_rows),
        "unserved_wait_sum": sum(float(r.get("movement_wait", 0.0) or 0.0) for r in unserved_rows),
        "max_service_age_decisions": max([int(r.get("service_age_decisions", 0) or 0) for r in rows], default=0),
        "max_service_age_seconds": max([float(r.get("service_age_seconds", 0.0) or 0.0) for r in rows], default=0.0),
    }


def build_movement_step_summary_row(*, episode: int, decision_step: int, sim_time: float, tls_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_movement_steps(rows)
    return {
        "episode": int(episode),
        "decision_step": int(decision_step),
        "sim_time": float(sim_time),
        "tls_id": str(tls_id),
        **summary,
    }


# ---- action_quality_audit.py ----

from collections import defaultdict

ACTION_QUALITY_STEP_FIELDS = [
    "episode",
    "decision_step",
    "sim_time",
    "tls_id",
    "selected_phase_id",
    "executed_phase_id",
    "actor_requested_action_idx",
    "executed_action_idx",
    "learning_action_idx",
    "train_action_mode",
    "is_epsilon_random_action",
    "is_greedy_action",
    "actor_executed_action_match",
    "decision_eligible",
    "legal_candidate_count",
    "served_movement_count",
    "selected_served_queue_sum",
    "selected_served_wait_sum",
    "selected_unserved_queue_sum",
    "selected_unserved_wait_sum",
    "served_unserved_queue_ratio",
    "served_unserved_wait_ratio",
    "max_unserved_service_age_decisions",
    "max_unserved_service_age_seconds",
    "active_movement_count",
    "inactive_movement_count",
    "active_movement_rate",
    "active_max_unserved_service_age",
    "active_mean_unserved_service_age",
    "active_unserved_queue_sum",
    "active_unserved_wait_sum",
    "active_starvation_pressure",
    "active_high_starvation_flag",
    "active_feature_zero_rate",
    "active_feature_missing_rate",
    "high_queue_ignored",
    "high_wait_ignored",
    "starvation_risk_action",
    "low_served_high_unserved_action",
    "phase_sequence_repeat_count",
    "phase_switch_count_recent",
    "post_action_queue_delta",
    "post_action_wait_delta",
    "post_action_throughput_delta",
]

ACTION_QUALITY_EPISODE_FIELDS = [
    "run_label",
    "episode",
    "tls_id",
    "decision_count",
    "epsilon_action_rate",
    "starvation_risk_action_rate",
    "low_served_high_unserved_action_rate",
    "high_queue_ignored_rate",
    "high_wait_ignored_rate",
    "mean_selected_served_queue_sum",
    "mean_selected_unserved_queue_sum",
    "max_unserved_service_age_decisions",
    "active_movement_count",
    "inactive_movement_count",
    "active_movement_rate",
    "active_max_unserved_service_age",
    "active_mean_unserved_service_age",
    "active_unserved_queue_sum",
    "active_unserved_wait_sum",
    "active_starvation_pressure",
    "active_high_starvation_flag",
    "active_feature_zero_rate",
    "active_feature_missing_rate",
]


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _as_optional_float(value: Any) -> float | None:
    if value in (None, "", "unavailable"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bounded_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, numerator / denominator)))


def _is_active_movement(row: dict[str, Any]) -> bool:
    if "active_movement" in row:
        value = row.get("active_movement")
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return bool(value)
    return bool(
        _as_float(row.get("movement_queue")) > 0.0
        or _as_float(row.get("movement_halting_count")) > 0.0
        or _as_float(row.get("movement_wait")) > 0.0
        or row.get("recently_active_movement") is True
        or row.get("recently_active") is True
    )


def _percentile_threshold(values: list[float], fraction: float = 0.75) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(index, len(ordered) - 1))]


def build_action_quality_row(
    *,
    episode: int,
    decision_step: int,
    sim_time: float,
    tls_id: str,
    selected_phase_id: int | str,
    executed_phase_id: int | str,
    actor_requested_action_idx: int | str,
    executed_action_idx: int | str,
    learning_action_idx: int | str,
    train_action_mode: str,
    is_epsilon_random_action: bool,
    is_greedy_action: bool,
    actor_executed_action_match: bool,
    decision_eligible: bool,
    legal_candidate_count: int,
    movement_rows: list[dict[str, Any]],
    phase_sequence_repeat_count: int,
    phase_switch_count_recent: int,
    post_action_queue_delta: float,
    post_action_wait_delta: float,
    post_action_throughput_delta: float | int | str = "",
    active_feature_zero_rate: float | int | str = "unavailable",
    active_feature_missing_rate: float | int | str = "unavailable",
) -> dict[str, Any]:
    served = [r for r in movement_rows if bool(r.get("is_served_by_selected_phase", False))]
    unserved = [r for r in movement_rows if not bool(r.get("is_served_by_selected_phase", False))]
    served_queue = sum(_as_float(r.get("movement_queue")) for r in served)
    unserved_queue = sum(_as_float(r.get("movement_queue")) for r in unserved)
    served_wait = sum(_as_float(r.get("movement_wait")) for r in served)
    unserved_wait = sum(_as_float(r.get("movement_wait")) for r in unserved)
    queue_threshold = _percentile_threshold([_as_float(r.get("movement_queue")) for r in movement_rows])
    wait_threshold = _percentile_threshold([_as_float(r.get("movement_wait")) for r in movement_rows])
    high_queue_ignored = any(_as_float(r.get("movement_queue")) >= queue_threshold and _as_float(r.get("movement_queue")) > 0 for r in unserved)
    high_wait_ignored = any(_as_float(r.get("movement_wait")) >= wait_threshold and _as_float(r.get("movement_wait")) > 0 for r in unserved)
    max_unserved_age = max([int(r.get("service_age_decisions", 0) or 0) for r in unserved], default=0)
    max_unserved_age_sec = max([_as_float(r.get("service_age_seconds")) for r in unserved], default=0.0)
    starvation = bool(max_unserved_age >= 6 and unserved_queue > served_queue)
    low_served_high_unserved = bool(served_queue < unserved_queue * 0.5) if unserved_queue > 0 else False
    active_rows = [row for row in movement_rows if _is_active_movement(row)]
    active_set = {id(row) for row in active_rows}
    inactive_rows = [row for row in movement_rows if id(row) not in active_set]
    active_unserved = [
        row for row in active_rows if not bool(row.get("is_served_by_selected_phase", False))
    ]
    active_unserved_ages = [int(row.get("service_age_decisions", 0) or 0) for row in active_unserved]
    active_max_unserved_age = max(active_unserved_ages, default=0)
    active_mean_unserved_age = (
        float(sum(active_unserved_ages) / len(active_unserved_ages))
        if active_unserved_ages
        else 0.0
    )
    active_unserved_queue = sum(_as_float(row.get("movement_queue")) for row in active_unserved)
    active_unserved_wait = sum(_as_float(row.get("movement_wait")) for row in active_unserved)
    active_total_demand = sum(
        _as_float(row.get("movement_queue"))
        + _as_float(row.get("movement_wait"))
        + _as_float(row.get("movement_halting_count"))
        for row in active_rows
    )
    active_service_age_scale = max(
        1.0,
        max([float(row.get("service_age_decisions", 0) or 0) for row in active_rows], default=0.0),
    )
    active_starvation_pressure = (
        _bounded_ratio(
            _bounded_ratio(float(active_max_unserved_age), active_service_age_scale)
            + _bounded_ratio(float(active_mean_unserved_age), active_service_age_scale)
            + _bounded_ratio(active_unserved_queue + active_unserved_wait, max(1.0, active_total_demand)),
            3.0,
        )
        if active_rows
        else 0.0
    )
    active_zero_value = _as_optional_float(active_feature_zero_rate)
    active_missing_value = _as_optional_float(active_feature_missing_rate)
    row = {
        "episode": int(episode),
        "decision_step": int(decision_step),
        "sim_time": float(sim_time),
        "tls_id": str(tls_id),
        "selected_phase_id": selected_phase_id,
        "executed_phase_id": executed_phase_id,
        "actor_requested_action_idx": actor_requested_action_idx,
        "executed_action_idx": executed_action_idx,
        "learning_action_idx": learning_action_idx,
        "train_action_mode": str(train_action_mode),
        "is_epsilon_random_action": bool(is_epsilon_random_action),
        "is_greedy_action": bool(is_greedy_action),
        "actor_executed_action_match": bool(actor_executed_action_match),
        "decision_eligible": bool(decision_eligible),
        "legal_candidate_count": int(legal_candidate_count),
        "served_movement_count": len(served),
        "selected_served_queue_sum": float(served_queue),
        "selected_served_wait_sum": float(served_wait),
        "selected_unserved_queue_sum": float(unserved_queue),
        "selected_unserved_wait_sum": float(unserved_wait),
        "served_unserved_queue_ratio": float(served_queue / unserved_queue) if unserved_queue > 0 else "",
        "served_unserved_wait_ratio": float(served_wait / unserved_wait) if unserved_wait > 0 else "",
        "max_unserved_service_age_decisions": int(max_unserved_age),
        "max_unserved_service_age_seconds": float(max_unserved_age_sec),
        "active_movement_count": int(len(active_rows)),
        "inactive_movement_count": int(len(inactive_rows)),
        "active_movement_rate": (
            float(len(active_rows) / len(movement_rows)) if movement_rows else 0.0
        ),
        "active_max_unserved_service_age": int(active_max_unserved_age),
        "active_mean_unserved_service_age": float(active_mean_unserved_age),
        "active_unserved_queue_sum": float(active_unserved_queue),
        "active_unserved_wait_sum": float(active_unserved_wait),
        "active_starvation_pressure": float(active_starvation_pressure),
        "active_high_starvation_flag": bool(active_starvation_pressure >= 0.5),
        "active_feature_zero_rate": (
            float(active_zero_value) if active_zero_value is not None else "unavailable"
        ),
        "active_feature_missing_rate": (
            float(active_missing_value) if active_missing_value is not None else "unavailable"
        ),
        "high_queue_ignored": bool(high_queue_ignored),
        "high_wait_ignored": bool(high_wait_ignored),
        "starvation_risk_action": bool(starvation),
        "low_served_high_unserved_action": bool(low_served_high_unserved),
        "phase_sequence_repeat_count": int(phase_sequence_repeat_count),
        "phase_switch_count_recent": int(phase_switch_count_recent),
        "post_action_queue_delta": float(post_action_queue_delta),
        "post_action_wait_delta": float(post_action_wait_delta),
        "post_action_throughput_delta": post_action_throughput_delta,
    }
    return {field: row.get(field, "") for field in ACTION_QUALITY_STEP_FIELDS}


def summarize_action_quality_episode(rows: list[dict[str, Any]], *, run_label: str = "") -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row.get("episode", 0) or 0), str(row.get("tls_id", "")))].append(row)
    summaries = []
    for (episode, tls_id), group in sorted(grouped.items()):
        count = len(group)
        def rate(field: str) -> float:
            return sum(1 for row in group if bool(row.get(field, False))) / count if count else 0.0
        def mean(field: str) -> float:
            return sum(_as_float(row.get(field)) for row in group) / count if count else 0.0
        def mean_optional(field: str) -> float | str:
            values = [
                value
                for value in (_as_optional_float(row.get(field)) for row in group)
                if value is not None
            ]
            return float(sum(values) / len(values)) if values else "unavailable"
        summaries.append({
            "run_label": str(run_label),
            "episode": int(episode),
            "tls_id": str(tls_id),
            "decision_count": int(count),
            "epsilon_action_rate": rate("is_epsilon_random_action"),
            "starvation_risk_action_rate": rate("starvation_risk_action"),
            "low_served_high_unserved_action_rate": rate("low_served_high_unserved_action"),
            "high_queue_ignored_rate": rate("high_queue_ignored"),
            "high_wait_ignored_rate": rate("high_wait_ignored"),
            "mean_selected_served_queue_sum": sum(_as_float(r.get("selected_served_queue_sum")) for r in group) / count if count else 0.0,
            "mean_selected_unserved_queue_sum": sum(_as_float(r.get("selected_unserved_queue_sum")) for r in group) / count if count else 0.0,
            "max_unserved_service_age_decisions": max([int(r.get("max_unserved_service_age_decisions", 0) or 0) for r in group], default=0),
            "active_movement_count": mean("active_movement_count"),
            "inactive_movement_count": mean("inactive_movement_count"),
            "active_movement_rate": mean("active_movement_rate"),
            "active_max_unserved_service_age": max([int(r.get("active_max_unserved_service_age", 0) or 0) for r in group], default=0),
            "active_mean_unserved_service_age": mean("active_mean_unserved_service_age"),
            "active_unserved_queue_sum": mean("active_unserved_queue_sum"),
            "active_unserved_wait_sum": mean("active_unserved_wait_sum"),
            "active_starvation_pressure": mean("active_starvation_pressure"),
            "active_high_starvation_flag": rate("active_high_starvation_flag"),
            "active_feature_zero_rate": mean_optional("active_feature_zero_rate"),
            "active_feature_missing_rate": mean_optional("active_feature_missing_rate"),
        })
    return summaries


# ---- semantic_mapping_audit.py ----

SEMANTIC_MOVEMENT_MAPPING_FIELDS = [
    "tls_id",
    "movement_id",
    "incoming_lane",
    "outgoing_lane",
    "approach_direction",
    "turn_type",
    "semantic_id",
    "mapping_confidence",
    "mapping_status",
    "turn_angle",
]

SEMANTIC_PHASE_COVERAGE_FIELDS = [
    "tls_id",
    "phase_id",
    "movement_count",
    "semantic_success_count",
    "unknown_count",
    "ambiguous_count",
    "right_turn_count",
    "semantic_ids",
    "semantic_coverage_rate",
]


def _heading_from_points(points: list[Any]) -> float | None:
    if len(points) < 2:
        return None
    x0, y0 = points[-2]
    x1, y1 = points[-1]
    if x0 == x1 and y0 == y1:
        return None
    return math.degrees(math.atan2(float(y1) - float(y0), float(x1) - float(x0)))


def _heading_from_start(points: list[Any]) -> float | None:
    if len(points) < 2:
        return None
    x0, y0 = points[0]
    x1, y1 = points[1]
    if x0 == x1 and y0 == y1:
        return None
    return math.degrees(math.atan2(float(y1) - float(y0), float(x1) - float(x0)))


def _normalize_angle(angle: float) -> float:
    while angle <= -180:
        angle += 360
    while angle > 180:
        angle -= 360
    return angle


def _cardinal_from_heading(heading: float | None) -> str:
    if heading is None:
        return "unknown"
    normalized = heading % 360
    labels = [(0, "E"), (90, "N"), (180, "W"), (270, "S"), (360, "E")]
    best = min(labels, key=lambda item: abs(normalized - item[0]))
    return best[1]


def classify_movement_geometry(
    *,
    tls_id: str,
    movement_id: str,
    incoming_lane: str,
    outgoing_lane: str,
    incoming_shape: list[Any],
    outgoing_shape: list[Any],
    straight_angle_threshold: float = 35.0,
    turn_angle_threshold_min: float = 35.0,
    turn_angle_threshold_max: float = 145.0,
) -> dict[str, Any]:
    incoming_heading = _heading_from_points(list(incoming_shape or []))
    outgoing_heading = _heading_from_start(list(outgoing_shape or []))
    if incoming_heading is None or outgoing_heading is None:
        return {
            "tls_id": str(tls_id),
            "movement_id": str(movement_id),
            "incoming_lane": str(incoming_lane),
            "outgoing_lane": str(outgoing_lane),
            "approach_direction": "unknown",
            "turn_type": "unknown",
            "semantic_id": "unknown",
            "mapping_confidence": 0.0,
            "mapping_status": "unknown",
            "turn_angle": "",
        }
    turn_angle = _normalize_angle(outgoing_heading - incoming_heading)
    abs_angle = abs(turn_angle)
    approach = _cardinal_from_heading(incoming_heading)
    if abs_angle <= float(straight_angle_threshold):
        turn_type = "straight"
        suffix = "S"
        status = "success"
        confidence = 1.0 - abs_angle / max(float(straight_angle_threshold), 1.0) * 0.25
    elif float(turn_angle_threshold_min) <= abs_angle <= float(turn_angle_threshold_max):
        if turn_angle > 0:
            turn_type = "left"
            suffix = "L"
            status = "success"
        else:
            turn_type = "right"
            suffix = "right"
            status = "right_turn_excluded"
        confidence = 0.75
    else:
        turn_type = "unknown"
        suffix = "unknown"
        status = "ambiguous"
        confidence = 0.25
    semantic_id = "right" if turn_type == "right" else (f"{approach}_{suffix}" if suffix in {"L", "S"} and approach != "unknown" else "unknown")
    return {
        "tls_id": str(tls_id),
        "movement_id": str(movement_id),
        "incoming_lane": str(incoming_lane),
        "outgoing_lane": str(outgoing_lane),
        "approach_direction": approach,
        "turn_type": turn_type,
        "semantic_id": semantic_id,
        "mapping_confidence": float(max(0.0, min(1.0, confidence))),
        "mapping_status": status,
        "turn_angle": float(turn_angle),
    }


def summarize_semantic_feasibility(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"semantic_8d_feasible": False, "mapping_success_rate": 0.0, "unknown_ambiguous_rate": 1.0, "right_turn_rate": 0.0, "movement_count": 0}
    success = [r for r in rows if str(r.get("mapping_status", "")) == "success"]
    unknown_ambiguous = [r for r in rows if str(r.get("mapping_status", "")) in {"unknown", "ambiguous"}]
    right = [r for r in rows if str(r.get("turn_type", "")) == "right" or str(r.get("mapping_status", "")) == "right_turn_excluded"]
    left_straight_domain = [r for r in rows if str(r.get("turn_type", "")) in {"left", "straight", "unknown"}]
    left_straight_success = [r for r in left_straight_domain if str(r.get("mapping_status", "")) == "success"]
    left_straight_rate = len(left_straight_success) / len(left_straight_domain) if left_straight_domain else 0.0
    unknown_ambiguous_rate = len(unknown_ambiguous) / total
    return {
        "semantic_8d_feasible": bool(left_straight_rate >= 0.90 and unknown_ambiguous_rate <= 0.10),
        "mapping_success_rate": len(success) / total,
        "left_straight_success_rate": left_straight_rate,
        "unknown_ambiguous_rate": unknown_ambiguous_rate,
        "right_turn_rate": len(right) / total,
        "movement_count": total,
        "success_count": len(success),
        "unknown_ambiguous_count": len(unknown_ambiguous),
        "right_turn_count": len(right),
    }


def build_phase_semantic_coverage_rows(
    *,
    semantic_rows: list[dict[str, Any]],
    movement_inventory_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    semantic_by_movement = {str(r.get("movement_id", "")): r for r in semantic_rows}
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for movement in movement_inventory_rows:
        raw_phase = movement.get("controlled_by_phase_id", "")
        if raw_phase == "":
            continue
        try:
            phase_id = int(raw_phase)
        except (TypeError, ValueError):
            continue
        semantic = semantic_by_movement.get(str(movement.get("movement_id", "")), {})
        grouped[(str(movement.get("tls_id", "")), phase_id)].append(semantic)
    rows = []
    for (tls_id, phase_id), group in sorted(grouped.items()):
        movement_count = len(group)
        success = [r for r in group if str(r.get("mapping_status", "")) == "success"]
        unknown = [r for r in group if str(r.get("mapping_status", "")) == "unknown"]
        ambiguous = [r for r in group if str(r.get("mapping_status", "")) == "ambiguous"]
        right = [r for r in group if str(r.get("mapping_status", "")) == "right_turn_excluded"]
        semantic_ids = sorted({str(r.get("semantic_id", "")) for r in success if r.get("semantic_id", "")})
        rows.append({
            "tls_id": tls_id,
            "phase_id": int(phase_id),
            "movement_count": movement_count,
            "semantic_success_count": len(success),
            "unknown_count": len(unknown),
            "ambiguous_count": len(ambiguous),
            "right_turn_count": len(right),
            "semantic_ids": ";".join(semantic_ids),
            "semantic_coverage_rate": len(success) / movement_count if movement_count else 0.0,
        })
    return rows


def build_semantic_mapping_rows(
    *,
    movement_inventory_rows: list[dict[str, Any]],
    lane_shapes: dict[str, list[Any]],
    straight_angle_threshold: float = 35.0,
    turn_angle_threshold_min: float = 35.0,
    turn_angle_threshold_max: float = 145.0,
) -> list[dict[str, Any]]:
    rows = []
    seen: set[str] = set()
    for movement in movement_inventory_rows:
        movement_id = str(movement.get("movement_id", ""))
        if not movement_id or movement_id in seen:
            continue
        seen.add(movement_id)
        incoming_lane = str(movement.get("incoming_lane", ""))
        outgoing_lane = str(movement.get("outgoing_lane", ""))
        rows.append(
            classify_movement_geometry(
                tls_id=str(movement.get("tls_id", "")),
                movement_id=movement_id,
                incoming_lane=incoming_lane,
                outgoing_lane=outgoing_lane,
                incoming_shape=list(lane_shapes.get(incoming_lane, []) or []),
                outgoing_shape=list(lane_shapes.get(outgoing_lane, []) or []),
                straight_angle_threshold=float(straight_angle_threshold),
                turn_angle_threshold_min=float(turn_angle_threshold_min),
                turn_angle_threshold_max=float(turn_angle_threshold_max),
            )
        )
    return rows


# ===== original module: candidate_logit_attribution.py =====
from typing import Any, Mapping, Sequence

import numpy as np
POLICY_INPUT_FIELDS = (
    "state_feat",
    "movement_tokens",
    "movement_token_mask",
    "cand_feat",
    "cand_mask",
    "candidate_movement_mask",
    "candidate_phase_ids",
)
PARAMETER_GROUPS = ("movement_key", "movement_value", "candidate_query", "logit_head")
DEFAULT_CANDIDATE0_INDEX = 0
DEFAULT_CANDIDATE4_INDEX = 4


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def stable_json_hash(value: Any) -> str:
    return hashlib.sha256(json_compact(value).encode("utf-8")).hexdigest()


def tensor_sha256(value: torch.Tensor | np.ndarray | Sequence[Any]) -> str:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().contiguous().numpy()
        dtype = str(value.detach().cpu().dtype)
    else:
        arr = np.ascontiguousarray(np.asarray(value))
        dtype = str(arr.dtype)
    h = hashlib.sha256()
    h.update(json.dumps({"shape": list(arr.shape), "dtype": dtype}, sort_keys=True).encode("utf-8"))
    h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
    return h.hexdigest()


def load_policy_npz(path: str) -> dict[str, torch.Tensor]:
    data = np.load(path, allow_pickle=False)
    missing = [field for field in POLICY_INPUT_FIELDS if field not in data.files]
    if missing:
        raise ValueError("policy_inputs.npz missing fields: " + ",".join(missing))
    return {field: torch.as_tensor(data[field]).detach().cpu().clone() for field in POLICY_INPUT_FIELDS}


def policy_tensor_hashes(tensors: Mapping[str, Any]) -> dict[str, str]:
    return {field: tensor_sha256(tensors[field]) for field in POLICY_INPUT_FIELDS}


def policy_input_tensor_hash(tensors: Mapping[str, Any]) -> str:
    return stable_json_hash(policy_tensor_hashes(tensors))


def extract_logits(actor_output: Any) -> torch.Tensor:
    if isinstance(actor_output, Mapping):
        if "attention_logits" in actor_output:
            return torch.as_tensor(actor_output["attention_logits"])
        if "logits" in actor_output:
            return torch.as_tensor(actor_output["logits"])
    return torch.as_tensor(actor_output)


# ===== original module: collapse_diagnostics.py =====
COLLAPSE_ROLLOUT_DIAGNOSTIC_FIELDS = [
    "episode",
    "rollout_index",
    "rollout_start_decision",
    "rollout_end_decision",
    "pre_update_eval_like_policy_entropy",
    "post_update_eval_like_policy_entropy",
    "pre_update_top2_logit_margin_mean",
    "post_update_top2_logit_margin_mean",
    "policy_entropy_delta",
    "top2_margin_delta",
    "actor_loss_valid_count",
    "actor_loss_valid_rate",
    "actor_update_applied",
    "actor_update_skipped",
    "critic_update_applied",
    "critic_loss",
    "actor_loss",
    "advantage_mean",
    "advantage_std",
    "return_mean",
    "return_std",
    "reward_mean",
    "reward_std",
    "value_mean",
    "value_std",
    "grad_norm_actor",
    "grad_norm_critic",
    "param_update_norm_actor",
    "param_update_norm_critic",
    "mean_abs_logit_delta",
    "mean_abs_value_delta",
    "top1_action_change_rate_on_cached_batch",
    "top1_action_change_rate",
    "has_nan",
    "has_inf",
    "unsafe_policy_shift",
]


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def build_policy_snapshot(*, logits: torch.Tensor, cand_mask: torch.Tensor, prefix: str) -> dict[str, float]:
    mask = cand_mask.to(device=logits.device, dtype=torch.bool)
    masked_logits = logits.detach().float().masked_fill(~mask, -1e9)
    prob = torch.softmax(masked_logits, dim=1)
    logp = torch.log_softmax(masked_logits, dim=1)
    entropy = -(prob * logp).masked_fill(~mask, 0.0).sum(dim=1)
    sorted_logits = masked_logits.sort(dim=1, descending=True).values
    if sorted_logits.shape[1] >= 2:
        top2_margin = sorted_logits[:, 0] - sorted_logits[:, 1]
    else:
        top2_margin = torch.zeros(masked_logits.shape[0], device=masked_logits.device)
    return {
        f"{prefix}_eval_like_policy_entropy": float(entropy.mean().detach().cpu().item()),
        f"{prefix}_top2_logit_margin_mean": float(top2_margin.mean().detach().cpu().item()),
    }


def build_policy_shift_diagnostics(
    *,
    pre_logits: torch.Tensor,
    post_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    pre_values: torch.Tensor | None = None,
    post_values: torch.Tensor | None = None,
) -> dict[str, float]:
    mask = cand_mask.to(device=pre_logits.device, dtype=torch.bool)
    pre = pre_logits.detach().float().masked_fill(~mask, 0.0)
    post = post_logits.detach().float().to(pre.device).masked_fill(~mask, 0.0)
    valid_count = max(1, int(mask.detach().sum().cpu().item()))
    pre_top1 = pre_logits.detach().float().masked_fill(~mask, -1e9).argmax(dim=1)
    post_top1 = post_logits.detach().float().to(pre.device).masked_fill(~mask, -1e9).argmax(dim=1)
    value_delta = 0.0
    if pre_values is not None and post_values is not None:
        value_delta = float((post_values.detach().float() - pre_values.detach().float()).abs().mean().cpu().item())
    result = {
        "mean_abs_logit_delta": float((post - pre).abs().sum().cpu().item() / valid_count),
        "mean_abs_value_delta": float(value_delta),
        "top1_action_change_rate_on_cached_batch": float((pre_top1 != post_top1).float().mean().cpu().item()),
        "top1_action_change_rate": float((pre_top1 != post_top1).float().mean().cpu().item()),
    }
    result.update(build_policy_snapshot(logits=post_logits.detach(), cand_mask=mask, prefix="post_update"))
    return result


def build_collapse_rollout_row(
    *,
    episode: int,
    rollout_index: int,
    rollout_start_decision: int,
    rollout_end_decision: int,
    pre_policy: dict[str, Any],
    post_policy: dict[str, Any],
    update_summary: dict[str, Any],
    return_diagnostics: dict[str, Any],
    safety_diagnostics: dict[str, Any],
    shift_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    pre_entropy = _finite_float(pre_policy.get("pre_update_eval_like_policy_entropy"))
    post_entropy = _finite_float(post_policy.get("post_update_eval_like_policy_entropy"))
    pre_margin = _finite_float(pre_policy.get("pre_update_top2_logit_margin_mean"))
    post_margin = _finite_float(post_policy.get("post_update_top2_logit_margin_mean"))
    actor_skipped = bool(safety_diagnostics.get("actor_update_should_skip", False))
    row = {
        "episode": int(episode),
        "rollout_index": int(rollout_index),
        "rollout_start_decision": int(rollout_start_decision),
        "rollout_end_decision": int(rollout_end_decision),
        "pre_update_eval_like_policy_entropy": pre_entropy,
        "post_update_eval_like_policy_entropy": post_entropy,
        "pre_update_top2_logit_margin_mean": pre_margin,
        "post_update_top2_logit_margin_mean": post_margin,
        "policy_entropy_delta": round(float(post_entropy - pre_entropy), 8),
        "top2_margin_delta": round(float(post_margin - pre_margin), 8),
        "actor_loss_valid_count": int(update_summary.get("actor_loss_valid_count", 0) or 0),
        "actor_loss_valid_rate": _finite_float(update_summary.get("actor_loss_valid_rate")),
        "actor_update_applied": bool(not actor_skipped),
        "actor_update_skipped": bool(actor_skipped),
        "critic_update_applied": bool(_finite_float(update_summary.get("critic_parameter_delta_abs_sum")) > 0.0),
        "critic_loss": _finite_float(update_summary.get("critic_loss")),
        "actor_loss": _finite_float(update_summary.get("actor_loss")),
        "advantage_mean": _finite_float(return_diagnostics.get("advantage_mean", update_summary.get("mean_advantage"))),
        "advantage_std": _finite_float(return_diagnostics.get("advantage_std", update_summary.get("advantage_std"))),
        "return_mean": _finite_float(return_diagnostics.get("return_mean")),
        "return_std": _finite_float(return_diagnostics.get("return_std")),
        "reward_mean": _finite_float(update_summary.get("mean_reward")),
        "reward_std": _finite_float(return_diagnostics.get("reward_std")),
        "value_mean": _finite_float(return_diagnostics.get("value_mean")),
        "value_std": _finite_float(return_diagnostics.get("value_std")),
        "grad_norm_actor": _finite_float(update_summary.get("actor_grad_norm")),
        "grad_norm_critic": _finite_float(update_summary.get("critic_grad_norm")),
        "param_update_norm_actor": _finite_float(update_summary.get("actor_parameter_delta_abs_sum")),
        "param_update_norm_critic": _finite_float(update_summary.get("critic_parameter_delta_abs_sum")),
        "mean_abs_logit_delta": _finite_float(shift_diagnostics.get("mean_abs_logit_delta")),
        "mean_abs_value_delta": _finite_float(shift_diagnostics.get("mean_abs_value_delta")),
        "top1_action_change_rate_on_cached_batch": _finite_float(shift_diagnostics.get("top1_action_change_rate_on_cached_batch")),
        "top1_action_change_rate": _finite_float(shift_diagnostics.get("top1_action_change_rate")),
        "has_nan": bool(safety_diagnostics.get("actor_update_skip_reason_nan_inf", 0)),
        "has_inf": bool(safety_diagnostics.get("actor_update_skip_reason_nan_inf", 0)),
        "unsafe_policy_shift": bool(safety_diagnostics.get("unsafe_policy_shift", False)),
    }
    return {field: row.get(field, "") for field in COLLAPSE_ROLLOUT_DIAGNOSTIC_FIELDS}


__all__ = [
    "COLLAPSE_ROLLOUT_DIAGNOSTIC_FIELDS",
    "build_policy_snapshot",
    "build_policy_shift_diagnostics",
    "build_collapse_rollout_row",
]


# ===== original module: phase_execution_audit.py =====
GREEN_SIGNALS = frozenset({"G", "g", "s"})
YELLOW_SIGNALS = frozenset({"Y", "y"})


def audit_phase_execution_switch(
    *,
    current_phase_id: int | str,
    target_phase_id: int | str,
    phase_states_by_id: dict[int, str] | dict[str, str] | None,
) -> dict[str, Any]:
    phase_states = _normalize_phase_states(phase_states_by_id)
    current_id = _safe_int(current_phase_id, default=-1)
    target_id = _safe_int(target_phase_id, default=-1)
    current_state = str(phase_states.get(current_id, ""))
    target_state = str(phase_states.get(target_id, ""))
    is_phase_switch = bool(current_id >= 0 and target_id >= 0 and current_id != target_id)
    direct_green_switch = bool(
        is_phase_switch
        and _is_steady_green_phase(current_state)
        and _is_steady_green_phase(target_state)
    )
    transition_phase_ids = _transition_phase_ids_between(
        current_phase_id=current_id,
        target_phase_id=target_id,
        phase_states_by_id=phase_states,
    )
    transition_available = bool(transition_phase_ids)
    return {
        "current_phase_id": int(current_id),
        "target_phase_id": int(target_id),
        "current_phase_state": current_state,
        "target_phase_state": target_state,
        "is_phase_switch": bool(is_phase_switch),
        "current_phase_is_steady_green": bool(_is_steady_green_phase(current_state)),
        "target_phase_is_steady_green": bool(_is_steady_green_phase(target_state)),
        "direct_green_switch": bool(direct_green_switch),
        "transition_phase_available": bool(transition_available),
        "transition_phase_ids_between": transition_phase_ids,
        "transition_phase_available_but_skipped": bool(
            direct_green_switch and transition_available
        ),
        "transition_phase_missing": bool(direct_green_switch and not transition_available),
    }


def summarize_phase_execution_audits(audits: list[dict[str, Any]]) -> dict[str, int]:
    rows = [dict(row) for row in list(audits or [])]
    return {
        "direct_green_switch_count": _count_true(rows, "direct_green_switch"),
        "transition_phase_available_but_skipped_count": _count_true(
            rows,
            "transition_phase_available_but_skipped",
        ),
        "transition_phase_missing_count": _count_true(rows, "transition_phase_missing"),
    }


def _transition_phase_ids_between(
    *,
    current_phase_id: int,
    target_phase_id: int,
    phase_states_by_id: dict[int, str],
) -> list[int]:
    if current_phase_id < 0 or target_phase_id < 0 or current_phase_id == target_phase_id:
        return []
    ordered_phase_ids = sorted(int(phase_id) for phase_id in phase_states_by_id)
    if current_phase_id not in ordered_phase_ids or target_phase_id not in ordered_phase_ids:
        return []
    current_index = ordered_phase_ids.index(current_phase_id)
    candidate_ids: list[int] = []
    cursor = (current_index + 1) % len(ordered_phase_ids)
    while ordered_phase_ids[cursor] != target_phase_id:
        phase_id = int(ordered_phase_ids[cursor])
        phase_state = str(phase_states_by_id.get(phase_id, ""))
        if _is_transition_phase(phase_state):
            candidate_ids.append(phase_id)
        cursor = (cursor + 1) % len(ordered_phase_ids)
        if cursor == current_index:
            break
    return candidate_ids


def _is_steady_green_phase(phase_state: str) -> bool:
    state = str(phase_state or "")
    return bool(any(signal in GREEN_SIGNALS for signal in state)) and not any(
        signal in YELLOW_SIGNALS for signal in state
    )


def _is_transition_phase(phase_state: str) -> bool:
    state = str(phase_state or "")
    if any(signal in YELLOW_SIGNALS for signal in state):
        return True
    return bool(state) and not any(signal in GREEN_SIGNALS for signal in state)


def _normalize_phase_states(
    phase_states_by_id: dict[int, str] | dict[str, str] | None,
) -> dict[int, str]:
    phase_states: dict[int, str] = {}
    for phase_id, phase_state in dict(phase_states_by_id or {}).items():
        phase_states[_safe_int(phase_id, default=-1)] = str(phase_state or "")
    return {phase_id: state for phase_id, state in phase_states.items() if phase_id >= 0}


def _safe_int(value, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _count_true(rows: list[dict[str, Any]], key: str) -> int:
    return int(sum(1 for row in rows if bool(row.get(key, False))))


# ===== original module: pregate_diagnostics.py =====

import csv
import random
from typing import Any, Callable, Iterable

UNAVAILABLE = "unavailable"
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
_NON_MARGIN_SKIP_FIELDS = tuple(field for field in _SKIP_REASON_FIELDS if field != "actor_update_skip_reason_high_logit_margin")


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        if str(value).strip().lower() in {UNAVAILABLE, "nan", "none"}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


PREGATE_SHADOW_EVENT_FIELDS = [
    "run_id", "group", "seed", "episode", "update_index", "rollout_start_decision", "rollout_end_decision",
    "source_skip_reason", "pure_high_logit_margin_skip", "shadow_event_attempted", "shadow_optimizer_state_loaded",
    "proposed_logit_delta_mean", "proposed_top1_changed_rate", "proposed_policy_kl_mean",
    "shadow_final_logit_delta_mean", "shadow_final_top1_changed_rate", "shadow_final_policy_kl_mean",
    "shadow_final_alpha", "bounded_result", "live_actor_unchanged", "live_critic_unchanged",
    "live_actor_optimizer_unchanged", "live_critic_optimizer_unchanged", "rng_unchanged",
    "fingerprint_restoration_passed", "shadow_error",
]

PREGATE_ALL_CANDIDATE_FIELDS = [
    "run_id", "group", "seed", "episode", "update_index", "decision_step", "intersection_id",
    "candidate_idx", "phase_id", "valid_candidate", "selected_flag", "pre_top1_flag", "shadow_post_top1_flag",
    "pre_logit", "shadow_post_logit", "pre_probability", "shadow_post_probability", "quality_proxy",
    "serves_high_queue_count", "ignores_high_queue_count", "starvation_risk_count", "served_queue_proxy",
    "served_wait_proxy", "served_movement_ids", "valid_candidate_count",
]

PREGATE_ALL_CANDIDATE_COVERAGE_FIELDS = [
    "run_id", "group", "seed", "episode", "update_index", "decision_step", "intersection_id",
    "valid_candidate_count", "output_candidate_row_count", "cand_mask_row_count_match",
]

PREGATE_QUALITY_VECTOR_FIELDS = [
    "run_id", "group", "seed", "episode", "update_index", "decision_step", "intersection_id",
    "pre_top1_candidate_idx", "shadow_post_top1_candidate_idx", "pre_top1_quality", "shadow_post_top1_quality",
    "shadow_top1_quality_delta", "shadow_top1_changed_to_better", "shadow_top1_changed_to_equal",
    "shadow_top1_changed_to_worse",
]

PREGATE_FEATURE_VECTOR_FIELDS = [
    "run_id", "group", "seed", "episode", "update_index", "decision_step", "intersection_id", "candidate_idx",
    "candidate_feature_version", "feature_schema", "feature_dim", "candidate_feature_vector", "feature_available",
    "feature_unavailable_reason",
]

PREGATE_CRITIC_TRACE_FIELDS = [
    "run_id", "group", "seed", "episode", "update_index", "sample_index", "decision_step", "intersection_id",
    "value_prediction", "return_target", "td_error", "advantage_raw", "advantage_policy", "selected_candidate_quality",
    "next_state_queue_change_1step", "next_state_wait_change_1step", "queue_change_3decision", "wait_change_3decision",
    "critic_parameter_delta", "actor_parameter_delta", "critic_only_update",
]

FEATURE_VERSIONS_FOR_PROBE = [
    "v3_fixed_scalar",
    "movement_additive_v1_1",
    "movement_additive_active_p_v1_2",
    "movement_additive_active_p_v1_2_1",
    "movement_additive_active_p_v1_2_2",
]


# ===== original module: training_reward_factor_trace.py =====
TRAINING_REWARD_FACTOR_FIELDS = [
    "train_episode",
    "episode_cycle",
    "scenario",
    "seed",
    "sumo_seed",
    "reward_mode",
    "reward_profile",
    "reward_scale",
    "factor_name",
    "factor_value",
    "factor_mean",
    "factor_std",
    "factor_available",
    "source_field",
    "raw_payload",
]

REWARD_COMPONENT_PAYLOAD_FIELDS = (
    "raw_local_wait_delta_reward",
    "scaled_local_wait_reward",
    "sumo_default_diff_wait_component",
    "local_wait_component",
    "scaled_local_wait_component",
    "r2_local_component",
    "r2_network_progress_component",
    "r2_completion_component",
    "r2_unfinished_component",
    "r2_total_reward",
    "pressure_abs_component",
    "pressure_delta_component",
    "pressure_enhanced_pressure_component",
    "pressure_enhanced_wait_component",
    "pressure_enhanced_completion_component",
    "pressure_enhanced_spillback_component",
    "unicorn_in_queue_component",
    "unicorn_out_queue_component",
    "unicorn_total_queue_component",
    "downstream_efficiency_local_signal_component",
    "downstream_efficiency_network_improvement_component",
    "downstream_efficiency_completion_component",
    "downstream_efficiency_total_reward",
    "downstream_efficiency_local_cost_before",
    "downstream_efficiency_local_cost_after",
    "downstream_efficiency_local_improvement",
    "downstream_efficiency_network_cost_before",
    "downstream_efficiency_network_cost_after",
    "downstream_efficiency_network_improvement",
    "downstream_efficiency_completion_delta",
    "downstream_efficiency_unfinished_delta",
    "efficiency_residual_time_loss_component",
    "efficiency_residual_release_component",
    "efficiency_residual_switch_component",
    "efficiency_residual_total_component",
    "regional_pressure_efficiency_delta_component",
    "regional_pressure_efficiency_total_component",
)

def _num(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result

def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if value in (None, ""):
        return {}
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}

def _compact_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))

def _base(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "train_episode": row.get("train_episode", ""),
        "episode_cycle": row.get("episode_cycle", ""),
        "scenario": row.get("scenario", ""),
        "seed": row.get("seed", ""),
        "sumo_seed": row.get("sumo_seed", ""),
        "reward_mode": row.get("reward_mode", ""),
        "reward_profile": row.get("reward_profile", ""),
        "reward_scale": row.get("reward_scale", ""),
    }

def _scalar_row(base: dict[str, Any], *, name: str, value: float, source: str) -> dict[str, Any]:
    return {
        **base,
        "factor_name": str(name),
        "factor_value": float(value),
        "factor_mean": "",
        "factor_std": "",
        "factor_available": True,
        "source_field": str(source),
        "raw_payload": "",
    }

def build_training_reward_factor_rows(train_metric_row: dict[str, Any]) -> list[dict[str, Any]]:
    row = dict(train_metric_row or {})
    base = _base(row)
    rows: list[dict[str, Any]] = []
    for field_name in ("total_reward", "reward_mean", "reward_std", "reward_min", "reward_max", "reward_base_component", "reward_final"):
        value = _num(row.get(field_name))
        if value is not None:
            rows.append(_scalar_row(base, name=field_name, value=value, source=field_name))

    for name, value in sorted(_json_object(row.get("reward_components")).items()):
        number = _num(value)
        if number is not None:
            rows.append(_scalar_row(base, name=str(name), value=number, source="reward_components"))

    seen = {(str(item["factor_name"]), str(item["source_field"])) for item in rows}
    for field_name in REWARD_COMPONENT_PAYLOAD_FIELDS:
        payload = _json_object(row.get(field_name))
        if not payload or payload.get("available") is False:
            continue
        mean_value = _num(payload.get("mean", payload.get("factor_mean")))
        value = _num(payload.get("value", payload.get("factor_value", mean_value)))
        std_value = _num(payload.get("std", payload.get("factor_std")))
        if value is None and mean_value is None:
            continue
        key = (field_name, field_name)
        if key in seen:
            continue
        rows.append(
            {
                **base,
                "factor_name": field_name,
                "factor_value": float(value if value is not None else mean_value),
                "factor_mean": float(mean_value) if mean_value is not None else "",
                "factor_std": float(std_value) if std_value is not None else "",
                "factor_available": True,
                "source_field": field_name,
                "raw_payload": _compact_json(payload),
            }
        )
    return [{field: item.get(field, "") for field in TRAINING_REWARD_FACTOR_FIELDS} for item in rows]

def append_training_reward_factor_trace_for_episode(path: str | Path, train_metric_row: dict[str, Any]) -> int:
    rows = build_training_reward_factor_rows(train_metric_row)
    if not rows:
        return 0
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    exists = target.is_file() and target.stat().st_size > 0
    with target.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAINING_REWARD_FACTOR_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# ===== original module: unicorn_reward_trace.py =====
import csv, math
from typing import Any, Iterable, Sequence
PROBE_VERSION="v50_unicorn_reward_trace_v1"
V50_UNICORN_REWARD_SAMPLE_FIELDS=("probe_version","scenario","variant","train_episode","decision_step","sample_index","tls_id","reward_mode","reward_profile","reward_scale","reward_value","unicorn_in_queue","unicorn_out_queue","unicorn_total_queue","missing_outgoing_lane_count","unicorn_formula_residual")
def _f(v:Any,d:float=0.0)->float:
    try: x=float(v)
    except (TypeError,ValueError): return float(d)
    return float(x) if math.isfinite(x) else float(d)
def _lst(v:Any)->list[float]:
    if v is None: return []
    try: raw=v.reshape(-1).tolist()
    except AttributeError:
        try: raw=list(v)
        except TypeError: raw=[v]
    return [_f(x) for x in raw]
def _at(v:Sequence[float],i:int,d:float=0.0)->float:
    return _f(v[i],d) if i < len(v) else float(d)
def _fmt(v:Any)->Any:
    if isinstance(v,float): return "" if not math.isfinite(v) else f"{v:.12g}"
    return v
def build_v50_unicorn_reward_sample_rows(*,train_episode:int,decision_step:int,tls_ids:Iterable[str],reward_values:Any,unicorn_in_queue_values:Any,unicorn_out_queue_values:Any,unicorn_total_queue_values:Any,missing_outgoing_lane_counts:Any,reward_mode:str,reward_profile:str,reward_scale:float,scenario:str,variant:str)->list[dict[str,Any]]:
    rewards=_lst(reward_values); ins=_lst(unicorn_in_queue_values); outs=_lst(unicorn_out_queue_values); totals=_lst(unicorn_total_queue_values); miss=_lst(missing_outgoing_lane_counts); tls=[str(x) for x in tls_ids]
    n=max(len(rewards),len(totals),len(tls)); rows=[]
    for i in range(n):
        total=_at(totals,i); reward=_at(rewards,i)
        rows.append({"probe_version":PROBE_VERSION,"scenario":str(scenario),"variant":str(variant),"train_episode":int(train_episode),"decision_step":int(decision_step),"sample_index":int(i),"tls_id":tls[i] if i < len(tls) else "","reward_mode":str(reward_mode),"reward_profile":str(reward_profile),"reward_scale":float(reward_scale),"reward_value":reward,"unicorn_in_queue":_at(ins,i),"unicorn_out_queue":_at(outs,i),"unicorn_total_queue":total,"missing_outgoing_lane_count":_at(miss,i),"unicorn_formula_residual":reward+total})
    return rows
def append_v50_unicorn_reward_sample_rows(path:str|Path, rows:list[dict[str,Any]])->None:
    if not rows: return
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); header=not p.exists() or p.stat().st_size<=0
    with p.open("a",newline="",encoding="utf-8") as h:
        w=csv.DictWriter(h,fieldnames=list(V50_UNICORN_REWARD_SAMPLE_FIELDS),extrasaction="ignore")
        if header: w.writeheader()
        for r in rows: w.writerow({k:_fmt(r.get(k,"")) for k in V50_UNICORN_REWARD_SAMPLE_FIELDS})

def choose_shadow_actor_batch(actor_batch: dict[str, Any] | None, current_actor_sample: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the pre-gate actor batch when available, otherwise the current sample."""
    return actor_batch if actor_batch is not None else current_actor_sample
