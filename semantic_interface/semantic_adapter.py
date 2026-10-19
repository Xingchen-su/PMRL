from __future__ import annotations

from typing import Any

import numpy as np
from formal_runtime.env.sumo_backend import BACKEND_TRACI_PROXY as traci

from formal_runtime.features.core import (
    DEFAULT_CANDIDATE_FEATURE_VERSION,
    FEATURE_MOVEMENT_ADDITIVE_V1_1,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    FEATURE_DOWNSTREAM_COMPACT_V1,
    FEATURE_QKV8_CANDIDATE_V1,
    FEATURE_QKV8_CANDIDATE_V2_1,
    FEATURE_QKV8_CANDIDATE_V2_2,
    FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1,
    FEATURE_MASK_ONLY_PHASE_RELATION_V1,
    FEATURE_V82_CURRENT_PHASE_ONLY_V1,
    FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
    FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
    FEATURE_RELEASE_BLOCKAGE_V1,
    FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
    FEATURE_V23_DOWNSTREAM_ONLY_V1,
    FEATURE_V23_QUEUE_WAIT_ONLY_V1,
    FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
    FEATURE_V3_FIXED_SCALAR,
    GREEN_SIGNALS,
    build_active_demand_starvation_candidate_features,
    build_downstream_compact_candidate_features,
    build_generic_movement_token_candidate_features,
    build_green_mask,
    build_movement_additive_candidate_features,
    build_phase_movement_structural_candidate_features,
    build_qkv8_candidate_features,
    build_weighted_active_demand_starvation_candidate_features,
    build_phase_demand_features,
    build_release_blockage_candidate_features,
    build_v23_compact_queue_wait_downstream_candidate_features,
    build_v23_downstream_only_candidate_features,
    build_v23_queue_wait_only_candidate_features,
    build_v79_queue_wait_downstream_candidate_features,
    candidate_feature_includes_demand,
    candidate_feature_includes_generic_movement_token,
    candidate_feature_includes_movement_additive,
    candidate_feature_uses_green_mask,
    build_tls_demand_context,
    candidate_feature_is_downstream_compact,
    candidate_feature_is_release_blockage,
    candidate_feature_profile_for_version,
    get_candidate_feature_schema,
    validate_candidate_feature_version,
)

DEFAULT_SEMANTIC_MASK_MODE = "strict"
DEFAULT_CANDIDATE_SET_MODE = "all_phases"
SEMANTIC_MASK_MODES = (
    "strict",
    "relaxed_green_yellow",
    "green_serving",
    "raw_mask",
)
CANDIDATE_SET_MODES = (
    "all_phases",
    "stable_green_only",
)
YELLOW_SIGNALS = frozenset({"y", "Y"})
ACTOR_GREEN_SIGNALS = frozenset({"G", "g"})


def _validate_semantic_mask_mode(semantic_mask_mode: str) -> str:
    normalized_mode = str(semantic_mask_mode or DEFAULT_SEMANTIC_MASK_MODE)
    if normalized_mode not in SEMANTIC_MASK_MODES:
        supported = ", ".join(SEMANTIC_MASK_MODES)
        raise ValueError(
            f"Unsupported semantic_mask_mode '{normalized_mode}'. Supported modes: {supported}."
        )
    return normalized_mode


def _validate_candidate_set_mode(candidate_set_mode: str) -> str:
    normalized_mode = str(candidate_set_mode or DEFAULT_CANDIDATE_SET_MODE)
    if normalized_mode not in CANDIDATE_SET_MODES:
        supported = ", ".join(CANDIDATE_SET_MODES)
        raise ValueError(
            f"Unsupported candidate_set_mode '{normalized_mode}'. Supported modes: {supported}."
        )
    return normalized_mode


def summarize_phase_state(phase_state: str) -> dict:
    normalized_state = str(phase_state)
    num_green = int(sum(signal in GREEN_SIGNALS for signal in normalized_state))
    num_yellow = int(sum(signal in YELLOW_SIGNALS for signal in normalized_state))
    has_yellow = bool(num_yellow > 0)
    green_yellow_total = num_green + num_yellow
    green_yellow_ratio = (
        float(num_green) / float(green_yellow_total)
        if green_yellow_total > 0
        else 0.0
    )
    is_steady_green = bool(num_green > 0 and not has_yellow)
    is_transition = bool(num_green > 0 and has_yellow)
    return {
        "state": normalized_state,
        "num_green": num_green,
        "num_yellow": num_yellow,
        "has_yellow": has_yellow,
        "green_yellow_ratio": green_yellow_ratio,
        "is_steady_green": is_steady_green,
        "is_transition": is_transition,
    }


def phase_is_actor_stable_green_candidate(phase_state: str, phase_summary: dict | None = None) -> bool:
    state = str(phase_state or "")
    summary = dict(phase_summary or summarize_phase_state(state))
    return bool(summary.get("is_steady_green", False)) and any(
        signal in ACTOR_GREEN_SIGNALS for signal in state
    )


def is_phase_valid_for_mode(phase_summary: dict, semantic_mask_mode: str) -> bool:
    semantic_mask_mode = _validate_semantic_mask_mode(semantic_mask_mode)
    num_green = int(phase_summary["num_green"])
    has_yellow = bool(phase_summary["has_yellow"])

    if semantic_mask_mode == "strict":
        return bool(num_green > 0 and not has_yellow)
    if semantic_mask_mode == "relaxed_green_yellow":
        return bool(num_green > 0)
    if semantic_mask_mode == "green_serving":
        return bool(num_green > 0)
    if semantic_mask_mode == "raw_mask":
        return True

    raise ValueError(f"Unhandled semantic_mask_mode: {semantic_mask_mode}")


def build_semantic_candidate_features_from_context(
    *,
    static_context,
    semantic_mask_mode: str = DEFAULT_SEMANTIC_MASK_MODE,
    candidate_set_mode: str = DEFAULT_CANDIDATE_SET_MODE,
    candidate_feature_version: str = DEFAULT_CANDIDATE_FEATURE_VERSION,
    current_phase_id: int,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
    movement_service_age_by_id: dict[str, float] | None = None,
    recently_active_movement_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    recent_activity_age_by_movement_id: dict[str, float] | None = None,
    recent_activity_window: int | None = None,
    movement_feature_group: str | None = None,
    movement_tokens_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    semantic_mask_mode = _validate_semantic_mask_mode(semantic_mask_mode)
    candidate_set_mode = _validate_candidate_set_mode(candidate_set_mode)
    candidate_feature_version = validate_candidate_feature_version(candidate_feature_version)
    feature_schema = get_candidate_feature_schema(
        candidate_feature_version=candidate_feature_version,
        max_state_len=int(static_context.max_state_len),
        mode="semantic",
        movement_feature_group=movement_feature_group,
    )
    if (
        candidate_feature_version == FEATURE_V82_CURRENT_PHASE_ONLY_V1
        and candidate_set_mode == "stable_green_only"
        and semantic_mask_mode == "strict"
    ):
        # V160's Actor receives only one candidate scalar: whether this stable
        # green is the currently executed phase.  All phase summaries, legal
        # registry entries and movement relations are static.  The old generic
        # path rebuilt demand/debug structures for every phase at every 5-second
        # decision even though they cannot affect this one-bit feature.
        all_phase_ids = np.asarray(static_context.candidate_phase_ids, dtype=np.int32)
        registry_phase_ids = np.asarray(
            getattr(static_context, "legal_candidate_phase_ids", all_phase_ids),
            dtype=np.int32,
        )
        registry = {int(value) for value in registry_phase_ids.tolist()}
        stable_filter = np.asarray(
            [
                bool(
                    int(phase_id) in registry
                    and phase_is_actor_stable_green_candidate(
                        str(static_context.phase_states_by_id.get(int(phase_id), "")),
                        static_context.phase_summary_by_id.get(int(phase_id), {}),
                    )
                )
                for phase_id in all_phase_ids.tolist()
            ],
            dtype=np.bool_,
        )
        if not bool(stable_filter.any()):
            raise RuntimeError(
                f"{static_context.tls_id}: stable_green_only candidate set is empty."
            )
        candidate_phase_ids = all_phase_ids[stable_filter]
        cand_mask = np.ones(candidate_phase_ids.shape[0], dtype=np.bool_)
        cand_feat = (candidate_phase_ids == int(current_phase_id)).astype(
            np.float32
        )[:, None]
        original_indices = np.nonzero(stable_filter)[0].tolist()
        phase_debug = []
        for candidate_index, original_index in enumerate(original_indices):
            phase_id = int(all_phase_ids[original_index])
            phase_state = str(static_context.phase_states_by_id.get(phase_id, ""))
            summary = dict(static_context.phase_summary_by_id.get(phase_id, {}))
            relation_row = np.asarray(
                static_context.candidate_movement_mask_template[original_index],
                dtype=np.bool_,
            )
            current_value = float(phase_id == int(current_phase_id))
            phase_debug.append(
                {
                    "phase_id": phase_id,
                    "state": phase_state,
                    "num_green": int(summary.get("num_green", 0)),
                    "num_yellow": int(summary.get("num_yellow", 0)),
                    "has_yellow": bool(summary.get("has_yellow", False)),
                    "green_yellow_ratio": float(summary.get("green_yellow_ratio", 0.0)),
                    "is_steady_green": bool(summary.get("is_steady_green", False)),
                    "is_transition": bool(summary.get("is_transition", False)),
                    "served_movement_share": float(summary.get("num_green", 0))
                    / float(max(1, int(static_context.max_state_len))),
                    "mask": True,
                    "semantic_valid": True,
                    "semantic_mask_mode": semantic_mask_mode,
                    "qkv8_candidate_feature_debug": {
                        "candidate_index": int(original_index),
                        "phase_id": phase_id,
                        "served_movement_indices": np.nonzero(relation_row)[0]
                        .astype(int)
                        .tolist(),
                        "fast_path": "fp1_static_relation_v160",
                        "is_current_phase": current_value,
                    },
                }
            )
        excluded_s_only_phase_ids = [
            int(phase_id)
            for phase_id in all_phase_ids.tolist()
            if not phase_is_actor_stable_green_candidate(
                str(static_context.phase_states_by_id.get(int(phase_id), "")),
                static_context.phase_summary_by_id.get(int(phase_id), {}),
            )
            and bool(
                static_context.phase_summary_by_id.get(int(phase_id), {}).get(
                    "is_steady_green", False
                )
            )
        ]
        excluded_transition_phase_ids = [
            int(phase_id)
            for phase_id in all_phase_ids.tolist()
            if int(phase_id) not in registry
            or not phase_is_actor_stable_green_candidate(
                str(static_context.phase_states_by_id.get(int(phase_id), "")),
                static_context.phase_summary_by_id.get(int(phase_id), {}),
            )
        ]
        debug_info = {
            "tls_id": str(static_context.tls_id),
            "program_id": str(static_context.program_id),
            "current_phase_id": int(current_phase_id),
            "num_phases": int(len(all_phase_ids)),
            "max_state_len": int(static_context.max_state_len),
            "semantic_mask_mode": semantic_mask_mode,
            "candidate_set_mode": candidate_set_mode,
            "candidate_feature_version": candidate_feature_version,
            "candidate_feature_profile": candidate_feature_profile_for_version(
                candidate_feature_version
            ),
            "feature_schema_version": candidate_feature_version,
            "feature_schema": feature_schema,
            "movement_feature_group": str(movement_feature_group or "all"),
            "movement_additive_feature_group": str(movement_feature_group or "all"),
            "base_candidate_feature_dim": int(len(feature_schema)),
            "added_feature_dim": int(len(feature_schema)),
            "final_candidate_feature_dim": int(len(feature_schema)),
            "generic_movement_token_feature_diagnostics": {},
            "movement_additive_feature_diagnostics": {},
            "release_blockage_feature_diagnostics": {},
            "qkv8_candidate_feature_diagnostics": {
                "candidate_count": int(len(all_phase_ids)),
                "movement_count": int(
                    static_context.candidate_movement_mask_template.shape[1]
                ),
                "total_queue_raw": 0.0,
                "total_wait_raw": 0.0,
                "fast_path": "fp1_static_relation_v160",
            },
            "downstream_compact_feature_diagnostics": {},
            "candidate_query_feature_names": [],
            "candidate_post_attention_feature_names": [],
            "semantic_scalar_feature_source": "served_movement_share",
            "feasible_flag_source": "is_steady_green",
            "fallback_all_phases": False,
            "candidate_count_before_filter": int(len(all_phase_ids)),
            "candidate_count_after_filter": int(len(candidate_phase_ids)),
            "candidate_registry_count": int(len(registry)),
            "candidate_registry_phase_ids": sorted(registry),
            "excluded_s_only_phase_ids": excluded_s_only_phase_ids,
            "excluded_transition_phase_ids": excluded_transition_phase_ids,
            "num_valid_candidates_before_fallback": int(len(candidate_phase_ids)),
            "num_valid_candidates_after_fallback": int(len(candidate_phase_ids)),
            "phase_debug": phase_debug,
            "fast_path": "v160_v82_static_stable_green",
        }
        return {
            "cand_feat": cand_feat,
            "cand_mask": cand_mask,
            "candidate_phase_ids": candidate_phase_ids,
            "debug_info": debug_info,
        }
    demand_context = (
        build_tls_demand_context(
            str(static_context.tls_id),
            controlled_lanes_by_signal=static_context.controlled_lanes_by_signal,
            controlled_links=static_context.controlled_links,
            unique_controlled_lanes=static_context.unique_controlled_lanes,
            lane_metrics_by_id=lane_metric_snapshot,
        )
        if candidate_feature_includes_demand(candidate_feature_version)
        else None
    )
    generic_feature_result = (
        build_generic_movement_token_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_ids=list(static_context.movement_ids),
            movement_lane_ids=list(static_context.movement_lane_ids),
            lane_metrics_by_id=lane_metric_snapshot,
            movement_service_age_by_id=movement_service_age_by_id,
        )
        if candidate_feature_includes_generic_movement_token(candidate_feature_version)
        else None
    )
    generic_feature_rows = (
        list(generic_feature_result.get("features", []))
        if generic_feature_result is not None
        else []
    )
    generic_phase_debug = (
        list(generic_feature_result.get("phase_debug", []))
        if generic_feature_result is not None
        else []
    )
    compact_feature_result = None
    compact_feature_rows: list[list[float]] = []
    compact_phase_debug: list[dict[str, Any]] = []
    v23_feature_result = None
    v23_feature_rows: list[list[float]] = []
    v23_feature_schema: list[str] = []
    v23_phase_debug: list[dict[str, Any]] = []
    structural_feature_result = None
    structural_feature_rows: list[list[float]] = []
    structural_phase_debug: list[dict[str, Any]] = []
    if candidate_feature_version == FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1:
        structural_feature_result = build_phase_movement_structural_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_lane_ids=list(static_context.movement_lane_ids),
            movement_receiving_lane_ids=list(
                getattr(static_context, "movement_receiving_lane_ids", []) or []
            ),
        )
        structural_feature_rows = list(structural_feature_result.get("features", []))
        structural_phase_debug = list(structural_feature_result.get("phase_debug", []))
    qkv8_feature_result = None
    qkv8_feature_rows: list[list[float]] = []
    qkv8_phase_debug: list[dict[str, Any]] = []
    if candidate_feature_version in {
        FEATURE_QKV8_CANDIDATE_V1,
        FEATURE_QKV8_CANDIDATE_V2_1,
        FEATURE_QKV8_CANDIDATE_V2_2,
        FEATURE_MASK_ONLY_PHASE_RELATION_V1,
        FEATURE_V82_CURRENT_PHASE_ONLY_V1,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
        FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
    }:
        qkv8_feature_result = build_qkv8_candidate_features(
            candidate_feature_version=candidate_feature_version,
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            candidate_phase_ids=list(static_context.candidate_phase_ids),
            current_phase_id=int(current_phase_id),
            phase_states_by_id=dict(static_context.phase_states_by_id),
            phase_summary_by_id=dict(static_context.phase_summary_by_id),
            phase_durations_by_id=dict(static_context.phase_durations_by_id),
            max_state_len=int(static_context.max_state_len),
            movement_lane_ids=list(static_context.movement_lane_ids),
            lane_metrics_by_id=lane_metric_snapshot,
            movement_downstream_blockage_values=(
                list((movement_tokens_result or {}).get("movement_downstream_blockage_values", []))
                if movement_tokens_result is not None
                else None
            ),
        )
        qkv8_feature_rows = list(qkv8_feature_result.get("features", []))
        qkv8_phase_debug = list(qkv8_feature_result.get("phase_debug", []))
    if candidate_feature_is_downstream_compact(candidate_feature_version):
        resolved_movement_tokens_result = movement_tokens_result
        if resolved_movement_tokens_result is None:
            from formal_runtime.features.core import build_movement_tokens_from_snapshot

            resolved_movement_tokens_result = build_movement_tokens_from_snapshot(
                phase_states_by_id=dict(static_context.phase_states_by_id),
                current_phase_id=int(current_phase_id),
                controlled_lanes_by_signal=list(static_context.controlled_lanes_by_signal),
                controlled_links=list(static_context.controlled_links),
                lane_metrics_by_id=dict(lane_metric_snapshot or {}),
                movement_ids=list(static_context.movement_ids),
                movement_names=list(getattr(static_context, "movement_names", []) or []),
                movement_lane_ids=list(static_context.movement_lane_ids),
                movement_link_counts=list(getattr(static_context, "movement_link_counts", []) or []),
                movement_receiving_lane_ids=list(
                    getattr(static_context, "movement_receiving_lane_ids", []) or []
                ),
            )
        compact_feature_result = build_downstream_compact_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_tokens=resolved_movement_tokens_result.get("movement_tokens", []),
            movement_token_mask=resolved_movement_tokens_result.get("movement_token_mask", []),
            current_phase_id=int(current_phase_id),
            candidate_phase_ids=list(static_context.candidate_phase_ids),
            phase_states_by_id=dict(static_context.phase_states_by_id),
            phase_durations_by_id=dict(static_context.phase_durations_by_id),
            phase_min_durations_by_id=dict(
                getattr(static_context, "phase_min_durations_by_id", {}) or {}
            ),
        )
        compact_feature_rows = list(compact_feature_result.get("features", []))
        compact_phase_debug = list(compact_feature_result.get("phase_debug", []))
    if candidate_feature_version == FEATURE_V23_QUEUE_WAIT_ONLY_V1:
        v23_feature_result = build_v23_queue_wait_only_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_lane_ids=list(static_context.movement_lane_ids),
            lane_metrics_by_id=lane_metric_snapshot,
        )
    elif candidate_feature_version == FEATURE_V23_DOWNSTREAM_ONLY_V1:
        resolved_movement_tokens_result = movement_tokens_result
        if resolved_movement_tokens_result is None:
            from formal_runtime.features.core import build_movement_tokens_from_snapshot

            resolved_movement_tokens_result = build_movement_tokens_from_snapshot(
                phase_states_by_id=dict(static_context.phase_states_by_id),
                current_phase_id=int(current_phase_id),
                controlled_lanes_by_signal=list(static_context.controlled_lanes_by_signal),
                controlled_links=list(static_context.controlled_links),
                lane_metrics_by_id=dict(lane_metric_snapshot or {}),
                movement_ids=list(static_context.movement_ids),
                movement_names=list(getattr(static_context, "movement_names", []) or []),
                movement_lane_ids=list(static_context.movement_lane_ids),
                movement_link_counts=list(getattr(static_context, "movement_link_counts", []) or []),
                movement_receiving_lane_ids=list(
                    getattr(static_context, "movement_receiving_lane_ids", []) or []
                ),
            )
        v23_feature_result = build_v23_downstream_only_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_tokens=resolved_movement_tokens_result.get("movement_tokens", []),
            movement_token_mask=resolved_movement_tokens_result.get("movement_token_mask", []),
        )
    elif candidate_feature_version in {
        FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
    }:
        resolved_movement_tokens_result = movement_tokens_result
        if resolved_movement_tokens_result is None:
            from formal_runtime.features.core import (
                UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION,
                build_movement_tokens_from_snapshot,
            )

            resolved_movement_tokens_result = build_movement_tokens_from_snapshot(
                phase_states_by_id=dict(static_context.phase_states_by_id),
                current_phase_id=int(current_phase_id),
                controlled_lanes_by_signal=list(static_context.controlled_lanes_by_signal),
                controlled_links=list(static_context.controlled_links),
                lane_metrics_by_id=dict(lane_metric_snapshot or {}),
                movement_ids=list(static_context.movement_ids),
                movement_names=list(getattr(static_context, "movement_names", []) or []),
                movement_lane_ids=list(static_context.movement_lane_ids),
                movement_link_counts=list(getattr(static_context, "movement_link_counts", []) or []),
                movement_receiving_lane_ids=list(
                    getattr(static_context, "movement_receiving_lane_ids", []) or []
                ),
                movement_token_version=(
                    UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_VERSION
                    if candidate_feature_version == FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1
                    else "current5"
                ),
            )
        if candidate_feature_version == FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1:
            v23_feature_result = build_v79_queue_wait_downstream_candidate_features(
                candidate_movement_mask=static_context.candidate_movement_mask_template,
                movement_lane_ids=list(static_context.movement_lane_ids),
                lane_metrics_by_id=lane_metric_snapshot,
                movement_tokens=resolved_movement_tokens_result.get("movement_tokens", []),
                movement_token_mask=resolved_movement_tokens_result.get("movement_token_mask", []),
                movement_token_field_names=resolved_movement_tokens_result.get(
                    "movement_token_field_names", []
                ),
            )
        else:
            v23_feature_result = build_v23_compact_queue_wait_downstream_candidate_features(
                candidate_movement_mask=static_context.candidate_movement_mask_template,
                movement_lane_ids=list(static_context.movement_lane_ids),
                lane_metrics_by_id=lane_metric_snapshot,
                movement_tokens=resolved_movement_tokens_result.get("movement_tokens", []),
                movement_token_mask=resolved_movement_tokens_result.get("movement_token_mask", []),
            )
    if v23_feature_result is not None:
        v23_feature_schema = list(v23_feature_result.get("feature_schema", []))
        v23_feature_rows = list(v23_feature_result.get("features", []))
        v23_phase_debug = list(v23_feature_result.get("phase_debug", []))
    release_feature_result = None
    release_feature_rows: list[list[float]] = []
    release_phase_debug: list[dict[str, Any]] = []
    if candidate_feature_is_release_blockage(candidate_feature_version):
        release_feature_result = build_release_blockage_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_lane_ids=list(static_context.movement_lane_ids),
            movement_receiving_lane_ids=list(
                getattr(static_context, "movement_receiving_lane_ids", []) or []
            ),
            lane_metrics_by_id=lane_metric_snapshot,
            movement_downstream_blockage_values=list(
                (movement_tokens_result or {}).get(
                    "movement_downstream_blockage_values",
                    [],
                )
            ),
        )
        release_feature_rows = list(release_feature_result.get("features", []))
        release_phase_debug = list(release_feature_result.get("phase_debug", []))
    if candidate_feature_version in {
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
    }:
        additive_feature_result = build_active_demand_starvation_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_ids=list(static_context.movement_ids),
            movement_lane_ids=list(static_context.movement_lane_ids),
            lane_metrics_by_id=lane_metric_snapshot,
            movement_service_age_by_id=movement_service_age_by_id,
            recently_active_movement_ids=recently_active_movement_ids,
            recent_activity_window=recent_activity_window,
        )
    elif candidate_feature_version == FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2:
        additive_feature_result = build_weighted_active_demand_starvation_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_ids=list(static_context.movement_ids),
            movement_lane_ids=list(static_context.movement_lane_ids),
            lane_metrics_by_id=lane_metric_snapshot,
            movement_service_age_by_id=movement_service_age_by_id,
            recently_active_movement_ids=recently_active_movement_ids,
            recent_activity_age_by_movement_id=recent_activity_age_by_movement_id,
            recent_activity_window=recent_activity_window,
        )
    elif candidate_feature_includes_movement_additive(candidate_feature_version):
        additive_feature_result = build_movement_additive_candidate_features(
            candidate_movement_mask=static_context.candidate_movement_mask_template,
            movement_ids=list(static_context.movement_ids),
            movement_lane_ids=list(static_context.movement_lane_ids),
            lane_metrics_by_id=lane_metric_snapshot,
            movement_service_age_by_id=movement_service_age_by_id,
            movement_feature_group=movement_feature_group,
        )
    else:
        additive_feature_result = None
    additive_feature_rows = (
        list(additive_feature_result.get("features", []))
        if additive_feature_result is not None
        else []
    )
    additive_phase_debug = (
        list(additive_feature_result.get("phase_debug", []))
        if additive_feature_result is not None
        else []
    )
    candidate_features: list[list[float]] = []
    candidate_masks: list[bool] = []
    phase_debug: list[dict[str, Any]] = []
    for phase_index, phase_id in enumerate(static_context.candidate_phase_ids.tolist()):
        phase_state = str(static_context.phase_states_by_id.get(int(phase_id), ""))
        phase_summary = dict(static_context.phase_summary_by_id.get(int(phase_id), {}))
        green_mask = (
            list(static_context.phase_green_mask_by_id.get(int(phase_id), []))
            if candidate_feature_uses_green_mask(candidate_feature_version)
            else []
        )
        num_green = float(phase_summary.get("num_green", 0))
        is_current_phase = 1.0 if int(phase_id) == int(current_phase_id) else 0.0
        need_switch = 1.0 if int(phase_id) != int(current_phase_id) else 0.0
        duration_norm = float(
            static_context.phase_durations_by_id.get(int(phase_id), 0.0)
        ) / 100.0
        is_steady_green = 1.0 if bool(phase_summary.get("is_steady_green", False)) else 0.0
        served_movement_share = (
            float(num_green) / float(max(1, int(static_context.max_state_len)))
        )
        feasible_flag = is_steady_green
        mask = is_phase_valid_for_mode(phase_summary, semantic_mask_mode)
        demand_features: list[float] = []
        demand_debug: dict[str, Any] = {}
        if candidate_feature_includes_demand(candidate_feature_version):
            demand_features, demand_debug = build_phase_demand_features(
                phase_state=phase_state,
                demand_context=demand_context,
                candidate_feature_version=candidate_feature_version,
            )
        generic_features = (
            list(generic_feature_rows[phase_index])
            if phase_index < len(generic_feature_rows)
            else []
        )
        additive_features = (
            list(additive_feature_rows[phase_index])
            if phase_index < len(additive_feature_rows)
            else []
        )
        release_features = (
            list(release_feature_rows[phase_index])
            if phase_index < len(release_feature_rows)
            else []
        )
        v23_features = (
            list(v23_feature_rows[phase_index])
            if phase_index < len(v23_feature_rows)
            else [0.0] * len(v23_feature_schema)
        )
        if candidate_feature_version == FEATURE_DOWNSTREAM_COMPACT_V1:
            candidate_features.append(
                list(compact_feature_rows[phase_index])
                if phase_index < len(compact_feature_rows)
                else [0.0] * len(feature_schema)
            )
        elif candidate_feature_version == FEATURE_PHASE_MOVEMENT_STRUCTURAL_V1:
            candidate_features.append(
                list(structural_feature_rows[phase_index])
                if phase_index < len(structural_feature_rows)
                else [0.0] * len(feature_schema)
            )
        elif candidate_feature_version in {
            FEATURE_QKV8_CANDIDATE_V1,
            FEATURE_QKV8_CANDIDATE_V2_1,
            FEATURE_QKV8_CANDIDATE_V2_2,
            FEATURE_MASK_ONLY_PHASE_RELATION_V1,
            FEATURE_V82_CURRENT_PHASE_ONLY_V1,
            FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
            FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
        }:
            candidate_features.append(
                list(qkv8_feature_rows[phase_index])
                if phase_index < len(qkv8_feature_rows)
                else [0.0] * len(feature_schema)
            )
        elif candidate_feature_version in {
            FEATURE_V23_QUEUE_WAIT_ONLY_V1,
            FEATURE_V23_DOWNSTREAM_ONLY_V1,
            FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
            FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
        }:
            candidate_features.append(
                green_mask
                + [
                    is_current_phase,
                    need_switch,
                    num_green,
                    duration_norm,
                    is_steady_green,
                    served_movement_share,
                    feasible_flag,
                ]
                + demand_features
                + v23_features
            )
        else:
            candidate_features.append(
                green_mask
                + [
                    is_current_phase,
                    need_switch,
                    num_green,
                    duration_norm,
                    is_steady_green,
                    served_movement_share,
                    feasible_flag,
                ]
                + demand_features
                + generic_features
                + additive_features
                + release_features
            )
        # `is_current_phase` is a candidate-set semantic, not a raw SUMO-phase
        # semantic.  During a native yellow/all-red transition the physical
        # current phase is deliberately masked out by the strict candidate
        # mask.  Never leave its current-candidate flag set on an inactive row;
        # V126/V129 correctly treat that as a padded/illegal current candidate.
        if (
            feature_schema
            and str(feature_schema[0]) == "is_current_phase"
            and candidate_features
            and not bool(mask)
        ):
            candidate_features[-1][0] = 0.0
        candidate_masks.append(mask)
        phase_debug.append(
            {
                "phase_id": int(phase_id),
                "state": phase_state,
                "num_green": int(num_green),
                "num_yellow": int(phase_summary.get("num_yellow", 0)),
                "has_yellow": bool(phase_summary.get("has_yellow", False)),
                "green_yellow_ratio": float(phase_summary.get("green_yellow_ratio", 0.0)),
                "is_steady_green": bool(is_steady_green),
                "is_transition": bool(phase_summary.get("is_transition", False)),
                "served_movement_share": float(served_movement_share),
                "mask": bool(mask),
                "semantic_valid": bool(mask),
                "semantic_mask_mode": semantic_mask_mode,
                **demand_debug,
                **(
                    {
                        "generic_movement_token_debug": dict(generic_phase_debug[phase_index])
                    }
                    if phase_index < len(generic_phase_debug)
                    else {}
                ),
                **(
                    {
                        "movement_additive_feature_debug": dict(additive_phase_debug[phase_index])
                    }
                    if phase_index < len(additive_phase_debug)
                    else {}
                ),
                **(
                    {
                        "release_blockage_feature_debug": dict(release_phase_debug[phase_index])
                    }
                    if phase_index < len(release_phase_debug)
                    else {}
                ),
                **(
                    {
                        "v23_candidate_metric_feature_debug": dict(v23_phase_debug[phase_index])
                    }
                    if phase_index < len(v23_phase_debug)
                    else {}
                ),
                **(
                    {
                        "phase_movement_structural_feature_debug": dict(structural_phase_debug[phase_index])
                    }
                    if phase_index < len(structural_phase_debug)
                    else {}
                ),
                **(
                    {
                        "qkv8_candidate_feature_debug": dict(qkv8_phase_debug[phase_index])
                    }
                    if phase_index < len(qkv8_phase_debug)
                    else {}
                ),
                **(
                    {
                        "downstream_compact_feature_debug": dict(compact_phase_debug[phase_index])
                    }
                    if phase_index < len(compact_phase_debug)
                    else {}
                ),
            }
        )
    candidate_phase_ids = np.asarray(static_context.candidate_phase_ids, dtype=np.int32)
    candidate_set_filter = np.ones(len(candidate_features), dtype=np.bool_)
    registry_phase_ids = np.asarray(
        getattr(static_context, "legal_candidate_phase_ids", candidate_phase_ids),
        dtype=np.int32,
    )
    registry_phase_id_set = {int(phase_id) for phase_id in registry_phase_ids.tolist()}
    excluded_s_only_phase_ids = [
        int(phase_id)
        for phase_id in candidate_phase_ids.tolist()
        if not phase_is_actor_stable_green_candidate(
            str(static_context.phase_states_by_id.get(int(phase_id), "")),
            static_context.phase_summary_by_id.get(int(phase_id), {}),
        )
        and bool(
            static_context.phase_summary_by_id.get(int(phase_id), {}).get(
                "is_steady_green",
                False,
            )
        )
    ]
    excluded_transition_phase_ids = [
        int(phase_id)
        for phase_id in candidate_phase_ids.tolist()
        if int(phase_id) not in registry_phase_id_set
        or not phase_is_actor_stable_green_candidate(
            str(static_context.phase_states_by_id.get(int(phase_id), "")),
            static_context.phase_summary_by_id.get(int(phase_id), {}),
        )
    ]
    if candidate_set_mode == "stable_green_only":
        candidate_set_filter = np.asarray(
            [
                bool(
                    int(phase_id) in registry_phase_id_set
                    and phase_is_actor_stable_green_candidate(
                        str(static_context.phase_states_by_id.get(int(phase_id), "")),
                        static_context.phase_summary_by_id.get(int(phase_id), {}),
                    )
                )
                for phase_id in candidate_phase_ids.tolist()
            ],
            dtype=np.bool_,
        )
        if not bool(candidate_set_filter.any()):
            raise RuntimeError(
                f"{static_context.tls_id}: stable_green_only candidate set is empty."
            )
        candidate_features = [
            feature_row
            for feature_row, keep in zip(candidate_features, candidate_set_filter.tolist())
            if keep
        ]
        candidate_masks = [
            mask_value
            for mask_value, keep in zip(candidate_masks, candidate_set_filter.tolist())
            if keep
        ]
        phase_debug = [
            phase_row
            for phase_row, keep in zip(phase_debug, candidate_set_filter.tolist())
            if keep
        ]
        candidate_phase_ids = candidate_phase_ids[candidate_set_filter]
    cand_feat = np.asarray(candidate_features, dtype=np.float32)
    cand_mask = np.asarray(candidate_masks, dtype=np.bool_)
    if not cand_mask.any():
        cand_mask = np.ones(len(candidate_masks), dtype=np.bool_)
        fallback_all_phases = True
    else:
        fallback_all_phases = False
    base_candidate_feature_dim = (
        len(
            get_candidate_feature_schema(
                candidate_feature_version=FEATURE_V3_FIXED_SCALAR,
                max_state_len=int(static_context.max_state_len),
                mode="semantic",
            )
        )
        if candidate_feature_version in {
            FEATURE_RELEASE_BLOCKAGE_V1,
            FEATURE_V23_QUEUE_WAIT_ONLY_V1,
            FEATURE_V23_DOWNSTREAM_ONLY_V1,
            FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
            FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
            FEATURE_QKV8_CANDIDATE_V1,
            FEATURE_QKV8_CANDIDATE_V2_1,
            FEATURE_QKV8_CANDIDATE_V2_2,
            FEATURE_MASK_ONLY_PHASE_RELATION_V1,
            FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT,
            FEATURE_QKV8_CANDIDATE_V2_3_RELEASE_SWITCH_COMPACT_DOWNSTREAM,
            FEATURE_MOVEMENT_ADDITIVE_V1_1,
            FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
            FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
            FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
        }
        else len(feature_schema)
    )
    added_feature_dim = (
        len(release_feature_rows[0])
        if release_feature_rows
        else len(v23_feature_rows[0])
        if v23_feature_rows
        else len(additive_feature_rows[0])
        if additive_feature_rows
        else len(qkv8_feature_rows[0])
        if qkv8_feature_rows
        else 0
    )
    debug_info = {
        "tls_id": str(static_context.tls_id),
        "program_id": str(static_context.program_id),
        "current_phase_id": int(current_phase_id),
        "num_phases": int(len(static_context.candidate_phase_ids)),
        "max_state_len": int(static_context.max_state_len),
        "semantic_mask_mode": semantic_mask_mode,
        "candidate_set_mode": candidate_set_mode,
        "candidate_feature_version": candidate_feature_version,
        "candidate_feature_profile": candidate_feature_profile_for_version(
            candidate_feature_version
        ),
        "feature_schema_version": candidate_feature_version,
        "feature_schema": feature_schema,
        "movement_feature_group": (
            "weighted_active_p"
            if candidate_feature_version == FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2
            else
            "active_p"
            if candidate_feature_version
            in {FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2, FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1}
            else str(movement_feature_group or "all")
        ),
        "movement_additive_feature_group": (
            "weighted_active_p"
            if candidate_feature_version == FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2
            else "active_p"
            if candidate_feature_version
            in {FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2, FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1}
            else str(movement_feature_group or "all")
        ),
        "base_candidate_feature_dim": int(base_candidate_feature_dim),
        "added_feature_dim": int(added_feature_dim),
        "final_candidate_feature_dim": int(len(feature_schema)),
        "generic_movement_token_feature_diagnostics": (
            dict(generic_feature_result.get("diagnostics", {}))
            if generic_feature_result is not None
            else {}
        ),
        "movement_additive_feature_diagnostics": (
            dict(additive_feature_result.get("diagnostics", {}))
            if additive_feature_result is not None
            else {}
        ),
        "release_blockage_feature_diagnostics": (
            dict(release_feature_result.get("diagnostics", {}))
            if release_feature_result is not None
            else {}
        ),
        "qkv8_candidate_feature_diagnostics": (
            dict(qkv8_feature_result.get("diagnostics", {}))
            if qkv8_feature_result is not None
            else {}
        ),
        "downstream_compact_feature_diagnostics": (
            dict(compact_feature_result.get("diagnostics", {}))
            if compact_feature_result is not None
            else {}
        ),
        "candidate_query_feature_names": (
            list(compact_feature_result.get("query_feature_names", []))
            if compact_feature_result is not None
            else []
        ),
        "candidate_post_attention_feature_names": (
            list(compact_feature_result.get("post_attention_feature_names", []))
            if compact_feature_result is not None
            else []
        ),
        "semantic_scalar_feature_source": "served_movement_share",
        "feasible_flag_source": "is_steady_green",
        "fallback_all_phases": bool(fallback_all_phases),
        "candidate_count_before_filter": int(len(static_context.candidate_phase_ids)),
        "candidate_count_after_filter": int(candidate_phase_ids.shape[0]),
        "candidate_registry_count": int(len(registry_phase_id_set)),
        "candidate_registry_phase_ids": [int(value) for value in sorted(registry_phase_id_set)],
        "excluded_s_only_phase_ids": excluded_s_only_phase_ids,
        "excluded_transition_phase_ids": excluded_transition_phase_ids,
        "num_valid_candidates_before_fallback": int(np.count_nonzero(candidate_masks)),
        "num_valid_candidates_after_fallback": int(cand_mask.sum()),
        "phase_debug": phase_debug,
    }
    if cand_feat.shape[0] != int(candidate_phase_ids.shape[0]):
        raise RuntimeError(
            f"cand_feat first dimension must match phase count {int(candidate_phase_ids.shape[0])}, got {cand_feat.shape}."
        )
    if cand_feat.shape[1] != len(feature_schema):
        raise RuntimeError(
            "cand_feat second dimension must match the feature schema length, "
            f"got cand_feat={cand_feat.shape}, schema_len={len(feature_schema)}."
        )
    if not np.isfinite(cand_feat).all():
        raise RuntimeError("cand_feat contains non-finite values.")
    return {
        "cand_feat": cand_feat,
        "cand_mask": cand_mask,
        "candidate_phase_ids": np.asarray(candidate_phase_ids, dtype=np.int32),
        "debug_info": debug_info,
    }


def build_semantic_candidate_phases(
    env,
    semantic_mask_mode: str = DEFAULT_SEMANTIC_MASK_MODE,
    candidate_set_mode: str = DEFAULT_CANDIDATE_SET_MODE,
    candidate_feature_version: str = DEFAULT_CANDIDATE_FEATURE_VERSION,
    static_context=None,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
    current_phase_id: int | None = None,
    movement_service_age_by_id: dict[str, float] | None = None,
    recently_active_movement_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    recent_activity_age_by_movement_id: dict[str, float] | None = None,
    recent_activity_window: int | None = None,
    movement_feature_group: str | None = None,
    movement_tokens_result: dict[str, Any] | None = None,
) -> dict:
    tls_id = env.get_tls_id()
    from formal_runtime.features.core import get_tls_static_context

    resolved_current_phase_id = (
        int(traci.trafficlight.getPhase(tls_id))
        if current_phase_id is None
        else int(current_phase_id)
    )
    resolved_static_context = static_context or get_tls_static_context(env, tls_id)
    return build_semantic_candidate_features_from_context(
        static_context=resolved_static_context,
        semantic_mask_mode=semantic_mask_mode,
        candidate_set_mode=candidate_set_mode,
        candidate_feature_version=candidate_feature_version,
        current_phase_id=resolved_current_phase_id,
        lane_metric_snapshot=lane_metric_snapshot,
        movement_service_age_by_id=movement_service_age_by_id,
        recently_active_movement_ids=recently_active_movement_ids,
        recent_activity_age_by_movement_id=recent_activity_age_by_movement_id,
        recent_activity_window=recent_activity_window,
        movement_feature_group=movement_feature_group,
        movement_tokens_result=movement_tokens_result,
    )


def _get_active_logic(tls_id: str):
    current_program_id = traci.trafficlight.getProgram(tls_id)
    all_logics = list(traci.trafficlight.getAllProgramLogics(tls_id))

    for logic in all_logics:
        if str(logic.programID) == str(current_program_id):
            return logic

    if not all_logics:
        raise RuntimeError("No traffic light program logic was returned by SUMO.")
    return all_logics[0]
