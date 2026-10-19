from __future__ import annotations
"""Merged episode training implementation."""

import argparse
import copy
import csv
from importlib import import_module
import inspect
import json
import hashlib
import math
import random
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import torch

from formal_runtime.training.core import (
    DECISION_ELIGIBILITY_MODES,
    DECISION_ELIGIBILITY_MODE_OFF,
    PRE_DISPATCH_LEGAL_MASK_MODES,
    PRE_DISPATCH_LEGAL_MASK_MODE_OFF,
    build_action_legality_masks,
    normalize_decision_eligibility_mode,
    normalize_pre_dispatch_legal_mask_mode,
)
from formal_runtime.training.core import atomic_write_csv, upsert_csv_row_atomic
from formal_runtime.training.core import (
    epsilon_for_episode,
    select_candidate_actions,
    select_candidate_actions_with_actor_eligibility,
    validate_action_modes,
)
from formal_runtime.env.sumo_backend import (
    BACKEND_TRACI_PROXY,
    DEFAULT_SUMO_BACKEND,
    SUMO_BACKENDS,
    get_traci_module,
    normalize_sumo_backend,
)
from formal_runtime.models.core import (
    CANDIDATE_QUALITY_RANK_TARGET_PROFILES,
    DEFAULT_CANDIDATE_QUALITY_RANK_TARGET_PROFILE,
    GLOBAL_CANDIDATE_Q_RANK_TARGET_PROFILE,
    build_candidate_quality_feature_tensors_if_needed,
    build_candidate_quality_rank_targets_for_profile,
    build_selected_candidate_quality_aux_target,
    normalize_candidate_quality_rank_target_profile,
)
from formal_runtime.models.core import (
    CANDIDATE_SCORING_PROFILES,
    DEFAULT_CANDIDATE_SCORING_PROFILE,
    apply_candidate_scoring_adapter,
    validate_candidate_scoring_profile,
)
from formal_runtime.features.core import (
    FEATURE_GENERIC_MOVEMENT_TOKEN_V1,
    FEATURE_MOVEMENT_ADDITIVE_V1_1,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
    FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
    FEATURE_V23_DOWNSTREAM_ONLY_V1,
    FEATURE_V23_QUEUE_WAIT_ONLY_V1,
    FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
    FEATURE_MASK_ONLY_PHASE_RELATION_V1,
    CANDIDATE_FEATURE_PROFILES,
    CANDIDATE_FEATURE_PROFILE_DEFAULT,
    FEATURE_V3_FIXED_SCALAR,
    MOVEMENT_ADDITIVE_ACTIVE_P_FEATURE_NAMES,
    build_release_blockage_candidate_features,
    build_v23_queue_wait_only_candidate_features,
    candidate_feature_profile_for_version,
    MOVEMENT_ADDITIVE_WEIGHTED_ACTIVE_P_FEATURE_NAMES,
    MOVEMENT_ADDITIVE_FEATURE_GROUP_CHOICES,
    build_movement_additive_candidate_features,
    normalize_movement_feature_group,
    resolve_candidate_feature_profile,
    resolve_candidate_feature_version,
)
from formal_runtime.models.core import (
    CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1,
    CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48,
    CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT,
    CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1,
    CRITIC_CONTEXT_MODES,
    DEFAULT_CRITIC_CONTEXT_MODE,
    build_critic_candidate_context,
    build_neighbor_global_summary_context,
    critic_context_dim_for_mode,
    normalize_critic_context_mode,
)
from formal_runtime.training.core import (
    V94_POLICY_ADVANTAGE_SOURCE,
)
V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS = "v112_closed_actor_event_movement_delta_per_duration_v1"
V125_MOVEMENT_FACTUAL_TARGET_SEMANTICS = "v125_hybrid_upstream_delta_downstream_tail_state_v2"
V126_MOVEMENT_FACTUAL_TARGET_SEMANTICS = "v126_upstream_delta_treatment_effect_decomposition_v1"
V115_EVENT_VALUE_TARGET_SEMANTICS = "v115_closed_actor_event_endpoint_candidate_value_v1"

def route_candidate_dynamics_auxiliary(*, candidate_dynamics_target_semantics, critic_objective, candidate_dynamics_aux_loss, candidate_dynamics_aux_loss_weight):
    weight = float(candidate_dynamics_aux_loss_weight)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("candidate dynamics auxiliary weight must be finite and non-negative")
    actor_owned = str(candidate_dynamics_target_semantics or "").strip().lower() in {
        "v108_selected_event_response_v1", "v109_v107_event_response_actor_owned_v1",
        "v110_closed_actor_event_duration_aggregated_response_v1",
        V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS, V125_MOVEMENT_FACTUAL_TARGET_SEMANTICS,
        V126_MOVEMENT_FACTUAL_TARGET_SEMANTICS, V115_EVENT_VALUE_TARGET_SEMANTICS,
    }
    contribution = candidate_dynamics_aux_loss * weight
    return {
        "critic_objective": critic_objective if actor_owned else critic_objective + contribution,
        "actor_auxiliary_objective": contribution if actor_owned else critic_objective * 0.0,
        "gradient_owner": "actor" if actor_owned else "critic",
    }

from formal_runtime.training.core import V107_VARIANT
from formal_runtime.training.core import V108_VARIANT
from formal_runtime.training.core import (
    V109_RESPONSE_ROUTE_SEMANTICS,
    V109_VARIANT,
)
V115_VARIANT = "v115_candidate_event_value_joint_scorer"
V115_EVENT_VALUE_ROUTE_SEMANTICS = V115_EVENT_VALUE_TARGET_SEMANTICS
from formal_runtime.training.core import (
    V110_RESPONSE_ROUTE_SEMANTICS,
    V110_VARIANT,
)
from formal_runtime.training.core import (
    V111_RESPONSE_ROUTE_SEMANTICS,
    V111_VARIANT,
)
from formal_runtime.training.core import (
    V112_FACTUAL_ROUTE_SEMANTICS,
    V112_VARIANT,
)
from formal_runtime.training.core import (
    V113_FACTUAL_ROUTE_SEMANTICS,
    V113_VARIANT,
)
from formal_runtime.rewards.downstream_reward import (
    compute_downstream_network_efficiency_reward,
    compute_v96_explicit_nonduplicated_reward,
)
from formal_runtime.rewards.regional_reward import (
    compute_regional_pressure_efficiency_reward,
    compute_regional_pressure_efficiency_v2_reward,
)
from formal_runtime.training.core import (
    DISPATCH_POLICIES,
    DISPATCH_POLICY_DIRECT,
    DISPATCH_POLICY_SUMO_NATIVE_TRANSITION,
    LEARNING_ACTION_SOURCES,
    build_actor_loss_dispatch_mask,
    build_clean_actor_decision_event_mask,
    build_native_transition_actor_eligibility_mask,
    build_native_transition_action_selection_mask,
    refresh_phase_hold_state_from_observations,
    resolve_learning_action_indices,
)
from formal_runtime.training.core import (
    V83_CLEAN_SUMMARY_FIELDS,
    V83_CLEAN_TRAIN_METRIC_FIELDS,
    V84_CLEAN_SUMMARY_FIELDS,
    V84_CLEAN_TRAIN_METRIC_FIELDS,
    V85_CLEAN_SUMMARY_FIELDS,
    V85_CLEAN_TRAIN_METRIC_FIELDS,
    V86_CLEAN_SUMMARY_FIELDS,
    V86_CLEAN_TRAIN_METRIC_FIELDS,
    V87_CLEAN_SUMMARY_FIELDS,
    V87_CLEAN_TRAIN_METRIC_FIELDS,
    V89_CLEAN_SUMMARY_FIELDS,
    V89_CLEAN_TRAIN_METRIC_FIELDS,
    V90_CLEAN_SUMMARY_FIELDS,
    V90_CLEAN_TRAIN_METRIC_FIELDS,
    V91_CLEAN_SUMMARY_FIELDS,
    V91_CLEAN_TRAIN_METRIC_FIELDS,
    V92_CLEAN_SUMMARY_FIELDS,
    V92_CLEAN_TRAIN_METRIC_FIELDS,
    V93_CLEAN_SUMMARY_FIELDS,
    V93_CLEAN_TRAIN_METRIC_FIELDS,
    V93_ACTOR_EVENT_FIELDS,
    V97R_CLEAN_SUMMARY_FIELDS,
    V97R_CLEAN_TRAIN_METRIC_FIELDS,
    V98_CLEAN_SUMMARY_FIELDS,
    V98_CLEAN_TRAIN_METRIC_FIELDS,
    V99_CLEAN_SUMMARY_FIELDS,
    V99_CLEAN_TRAIN_METRIC_FIELDS,
    V100_CLEAN_SUMMARY_FIELDS,
    V100_CLEAN_TRAIN_METRIC_FIELDS,
    V102_CLEAN_SUMMARY_FIELDS,
    V102_CLEAN_TRAIN_METRIC_FIELDS,
    V102_RELATIVE_CREDIT_FIELDS,
)
from formal_runtime.training.core import (
    V100_CANDIDATE_ATTENTION_FIELDS,
)
from formal_runtime.features.core import (
    build_controlled_tls_adjacency,
)
from formal_runtime.env.phase_dispatch import TRANSITION_MISMATCH, dispatch_multi_control_actions
from formal_runtime.diagnostics.core import audit_phase_execution_switch
from formal_runtime.diagnostics.core import append_training_reward_factor_trace_for_episode
from formal_runtime.diagnostics.core import (
    append_v50_unicorn_reward_sample_rows,
    build_v50_unicorn_reward_sample_rows,
)
from formal_runtime.features.core import (
    collect_multi_tls_observation_batch,
    compute_local_wait_norm,
)
from formal_runtime.features.core import (
    CURRENT5_MOVEMENT_TOKEN_VERSION,
    MOVEMENT_TOKEN_VERSION_CHOICES,
    NEIGHBOR_CONTEXT_MODE_OFF,
    NEIGHBOR_CONTEXT_MODES,
)
from formal_runtime.env.scenario_registry import get_scenario_config, list_scenarios
from formal_runtime.training.episode import (
    DEFAULT_M12_EVAL_SCENARIOS,
    DEFAULT_M12_TRAIN_SCENARIOS,
    _batch_to_tensors,
    _ensure_reference_dims,
    _ensure_shared_models,
    _policy_diagnostics,
    build_trace_rows,
    load_m13_resume_state,
    load_m13_warm_start_state,
    save_base_checkpoint,
    summarize_trace_rows,
    append_candidate_decision_sample_rows,
    build_candidate_decision_sample_rows,
)
from formal_runtime.training.core import (
    ADVANTAGE_POLICY_TRANSFORMS,
    DEFAULT_ADVANTAGE_POLICY_TRANSFORM,
    CRITIC_TARGET_PROFILES,
    DEFAULT_CRITIC_TARGET_PROFILE,
    DEFAULT_POLICY_UPDATE_MODE,
    DEFAULT_PPO_CLIP_COEF,
    DEFAULT_LOGIT_DELTA_TRUST_REGION_ENABLED,
    DEFAULT_MAX_LOGIT_DELTA_MEAN,
    DEFAULT_MAX_TOP1_CHANGED_RATE,
    DEFAULT_SOFT_LOGIT_TRUST_REGION_ENABLED,
    DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN,
    DEFAULT_SOFT_MAX_POLICY_KL_MEAN,
    DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE,
    DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS,
    DEFAULT_SOFT_TRUST_REGION_MAX_SKIP_RATE,
    DEFAULT_SOFT_TRUST_REGION_MODE,
    DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE,
    DEFAULT_TRAFFIC_AWARE_ACCEPTANCE,
    TRAFFIC_AWARE_SOFT_TRUST_REGION_MODE,
    TRAFFIC_AWARE_BOUNDED_SOFT_TRUST_REGION_MODE,
    TRAFFIC_AWARE_TRUST_REGION_FIELDS,
    TRAFFIC_RISK_PROXY_FIELDS,
    SOFT_TRUST_REGION_REFERENCE_FIELDS,
    SOFT_TRUST_REGION_REFERENCE_MODES,
    DEFAULT_TRUST_REGION_RETRY_SCALES,
    LOGIT_TRUST_REGION_MOVEMENT_FIELDS,
    POLICY_UPDATE_MODES,
    UNAVAILABLE_TRUST_REGION_FIELD,
    V95_POLICY_ADVANTAGE_SOURCE,
    _grads,
    _named_grad_norm,
    assert_finite_update_gradients,
    assert_finite_update_losses,
    assign_scaled_module_gradients,
    clone_module_gradients,
    clone_module_parameters,
    compute_logit_delta_trust_region_diagnostics,
    compute_soft_trust_region_reference_diagnostics,
    interpolate_module_parameters,
    normalize_advantage_policy_transform,
    normalize_critic_target_profile,
    normalize_policy_update_mode,
    normalize_ppo_clip_coef,
    normalize_soft_trust_region_reference_mode,
    parse_soft_param_interpolation_alphas,
    parse_trust_region_retry_scales,
    resolve_standardize_actor_loss_scale,
    restore_module_parameters,
    run_actor_critic_update_step,
    run_logit_delta_trust_region_attempts,
    run_soft_logit_trust_region_param_interpolation,
    summarize_training_update,
)
from formal_runtime.training.core import (
    resolve_v105_training_semantics,
)
from semantic_interface.semantic_adapter import (
    DEFAULT_SEMANTIC_MASK_MODE,
    SEMANTIC_MASK_MODES,
)
from formal_runtime.features.core import (
    STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY,
    STATE_FEATURE_VERSIONS,
)
from formal_runtime.env.sumo_env import SumoEnv
from formal_runtime.metrics.official_episode_metrics import (
    append_episode_metric_row as append_unified_episode_metric_row,
    build_episode_metric_row as build_unified_episode_metric_row,
)
from formal_runtime.metrics.sumo_episode_metrics import (
    BASELINE_PORTABLE_SUMO_FOUR_METRIC_PROFILE,
    LEGACY_SUMO_METRIC_PROFILE,
    UnifiedEpisodeMetricTracker,
    collect_sumo_tripinfo_metrics,
    collect_sumo_lanearea_metrics,
    compose_sumo_four_metrics,
    controlled_incoming_lane_ids,
    merge_metric_dicts,
    normalize_sumo_metric_profile,
    observe_baseline_portable_queue_decision,
    phase_switch_frequency_from_count,
    resolve_sumo_lanearea_output_paths,
    observe_sumo_connection_step,
)
from metrics.libsignal_auxiliary_metrics import (
    LibSignalAuxiliaryMetricAccumulator,
    attach_libsignal_auxiliary_metrics,
)
from formal_runtime.metrics.official_episode_metrics import normalize_completion_rate_fields
from formal_runtime.training.core import ActorUpdateAccumulator
from formal_runtime.models.core import (
    apply_hold_commitment,
    attach_hold_policy_objective,
    commit_hold_options,
    reset_hold_runtime_state,
    sample_hold_actions,
)
import formal_runtime.diagnostics.core as v65_pregate_diag
from formal_runtime.diagnostics.core import (
    COLLAPSE_ROLLOUT_DIAGNOSTIC_FIELDS,
    build_collapse_rollout_row,
    build_policy_shift_diagnostics,
    build_policy_snapshot,
)
from formal_runtime.training.core import (
    ACTOR_UPDATE_SAFETY_PROFILES,
    DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE,
    DEFAULT_LATE_LOGIT_MARGIN_THRESHOLD_MULTIPLIER,
    DEFAULT_LATE_MARGIN_ACTOR_LOSS_SCALE,
    DEFAULT_LATE_MARGIN_SOFT_START_EPISODE,
    evaluate_update_safety,
    normalize_actor_update_safety_profile,
    resolve_actor_update_safety_profile,
    restore_rejected_actor_update,
)
from formal_runtime.training.core import (
    SEMANTIC_UPDATE_GUARD_CSV_FIELDS,
    SEMANTIC_UPDATE_GUARD_MODE_OFF,
    SEMANTIC_UPDATE_GUARD_MODES,
    SEMANTIC_UPDATE_GUARD_SCALE_DOWN_ALPHAS,
    SEMANTIC_UPDATE_GUARD_VERSION_OFF,
    SEMANTIC_UPDATE_GUARD_VERSIONS,
    evaluate_semantic_update_guard,
    normalize_semantic_update_guard_mode,
    normalize_semantic_update_guard_version,
    semantic_guard_csv_diagnostics,
    with_semantic_guard_outcome,
)
from formal_runtime.training.core import (
    DEFAULT_ENABLE_PURE_MARGIN_BOUNDED_ROUTE,
    PURE_MARGIN_ROUTE_SAFETY_FIELDS,
    PURE_MARGIN_ROUTE_TRACE_FIELDS,
    build_pure_margin_route_decision,
    classify_pure_margin_bounded_result,
    committed_unsafe_count_for_route,
    pure_margin_route_interpolation_alphas,
)
from formal_runtime.training.core import (
    derive_execution_status,
    derive_training_quality_status,
    derive_training_update_status,
    summarize_episode_contract_rows,
)
from formal_runtime.training.core import capture_rng_state
from formal_runtime.training.core import (
    ResumeContractError,
    checkpoint_next_eval_round,
    checkpoint_next_train_episode,
    reconcile_csv_rows,
    reconcile_resume_state,
)
from formal_runtime.training.core import (
    build_model_init_fingerprint_row,
    build_optimizer_init_fingerprint_row,
    build_seed_trace,
    set_global_determinism,
    write_model_init_fingerprint_row,
    write_optimizer_init_fingerprint_row,
    write_seed_trace_row,
)
from formal_runtime.training.core import (
    DECISION_STEP_RETURN_MODES,
    RETURN_MODES,
    ROLLOUT_RETURN_MODES,
    compute_decision_step_return_targets,
    compute_rollout_return_targets,
)
from formal_runtime.training.core import (
    compute_actor_decision_event_returns_v93,
)
from formal_runtime.models.core import (
    CRITIC_STATE_SCALE_PROFILES,
    compute_compact_candidate_traffic_summary,
    CRITIC_TIME_FEATURE_PROFILES,
    CRITIC_TOTAL_FEATURE_PROFILE_BOUNDED_LOG,
    CRITIC_TOTAL_FEATURE_PROFILES,
    DEFAULT_CRITIC_STATE_SCALE_PROFILE,
    DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
    DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
)
from formal_runtime.diagnostics.core import (
    RESET_AUDIT_FIELDS,
    build_reset_audit_rows,
    hash_file as audit_hash_file,
    stable_hash as audit_stable_hash,
    summarize_reset_determinism,
)
from formal_runtime.diagnostics.core import (
    MOVEMENT_INVENTORY_FIELDS,
    MOVEMENT_STEP_FIELDS,
    MOVEMENT_STEP_SUMMARY_FIELDS,
    MovementServiceAgeTracker,
    build_movement_inventory,
    build_movement_step_rows,
    build_movement_step_summary_row,
)
from formal_runtime.diagnostics.core import (
    ACTION_QUALITY_EPISODE_FIELDS,
    ACTION_QUALITY_STEP_FIELDS,
    build_action_quality_row,
    summarize_action_quality_episode,
)
from formal_runtime.diagnostics.core import (
    SEMANTIC_MOVEMENT_MAPPING_FIELDS,
    SEMANTIC_PHASE_COVERAGE_FIELDS,
    build_phase_semantic_coverage_rows,
    build_semantic_mapping_rows,
    summarize_semantic_feasibility,
)
from formal_runtime.diagnostics.core import (
    build_accepted_update_batch_sample_rows,
    build_decision_action_trace_rows,
    build_accepted_update_runtime_trace_row,
    build_localized_module_gap_shapley_rows,
    build_localized_target_gap_trace_row,
)
from formal_runtime.diagnostics.core import PRIMARY_GROUPS
from formal_runtime.diagnostics.core import (
    extract_logits,
    load_policy_npz,
    policy_input_tensor_hash,
)

def _call_optional_experimental(
    module_name: str,
    function_name: str,
    *args: Any,
    **kwargs: Any,
):
    function = getattr(import_module(module_name), function_name)
    return function(*args, **kwargs)


def build_directed_comm_graph_from_static_contexts(*args: Any, **kwargs: Any):
    return _call_optional_experimental(
        "formal_runtime.experimental.unicomm_predicted_arrival_v1",
        "build_directed_comm_graph_from_static_contexts",
        *args,
        **kwargs,
    )


def build_unicomm_arrival_aux_targets(*args: Any, **kwargs: Any):
    return _call_optional_experimental(
        "formal_runtime.experimental.unicomm_predicted_arrival_v1",
        "build_unicomm_arrival_aux_targets",
        *args,
        **kwargs,
    )


def compute_unicomm_messages_and_context(*args: Any, **kwargs: Any):
    return _call_optional_experimental(
        "formal_runtime.experimental.unicomm_predicted_arrival_v1",
        "compute_unicomm_messages_and_context",
        *args,
        **kwargs,
    )


def compose_unified_local_candidate_values_v92(*args: Any, **kwargs: Any):
    return _call_optional_experimental(
        "formal_runtime.experimental.unified_local_candidate_utility_dueling_v92",
        "compose_unified_local_candidate_values_v92",
        *args,
        **kwargs,
    )


def _resolve_legacy_training_semantics(
    version: str,
    candidate_structure_variant: str | None,
):
    if str(candidate_structure_variant or "").strip().lower() in {
        "control",
        "wo_effective_event",
        V107_VARIANT,
        V108_VARIANT,
        V109_VARIANT,
        V110_VARIANT,
        V111_VARIANT,
        V112_VARIANT,
        V113_VARIANT,
        V115_VARIANT,
    }:
        return None
    module = import_module(f"formal_runtime.training.{version}_training_semantics")
    resolver = getattr(module, f"resolve_{version}_training_semantics")
    return resolver(candidate_structure_variant)


def resolve_v98_training_semantics(candidate_structure_variant: str | None):
    return _resolve_legacy_training_semantics("v98", candidate_structure_variant)


def resolve_v99_training_semantics(candidate_structure_variant: str | None):
    return _resolve_legacy_training_semantics("v99", candidate_structure_variant)


def resolve_v100_training_semantics(candidate_structure_variant: str | None):
    return _resolve_legacy_training_semantics("v100", candidate_structure_variant)


def resolve_v102_training_semantics(candidate_structure_variant: str | None):
    return _resolve_legacy_training_semantics("v102", candidate_structure_variant)


def resolve_v103_training_semantics(candidate_structure_variant: str | None):
    return _resolve_legacy_training_semantics("v103", candidate_structure_variant)


def resolve_v104_training_semantics(candidate_structure_variant: str | None):
    return _resolve_legacy_training_semantics("v104", candidate_structure_variant)


DEFAULT_M17_TRAIN_SCENARIOS = list(DEFAULT_M12_TRAIN_SCENARIOS)
DEFAULT_M17_EVAL_SCENARIOS = list(DEFAULT_M12_EVAL_SCENARIOS)
DEFAULT_M17_TRAIN_EPISODES = 3
DEFAULT_M17_EVAL_INTERVAL_EPISODES = 10
DEFAULT_CANDIDATE_MODEL_NAME = "candidate_attention_ctde"
EPISODE_SEED_MODES = ("offset", "fixed")
RAW_ARTIFACT_POLICIES = ("none", "manifest_only", "selected", "all")
DEFAULT_RAW_ARTIFACT_POLICY = "none"
DEFAULT_PERIODIC_CHECKPOINT_INTERVAL = 20
CHECKPOINT_POLICIES = ("last", "last_periodic")
DEFAULT_CHECKPOINT_POLICY = "last_periodic"
CRITIC_WAIT_TOTAL_TRANSFORMS = ("none", "log1p", "clip_scale")
DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM = "none"
DEFAULT_CRITIC_WAIT_TOTAL_CLIP_VALUE = 50000.0
DEFAULT_CRITIC_WAIT_TOTAL_SCALE_VALUE = 10000.0
DEFAULT_ROLLOUT_UPDATE_STEPS = 60
FORMAL_LOW_ROLLOUT_UPDATE_STEPS_ERROR = (
    "rollout_update_steps < 30 is debug-only and not allowed for formal performance training. "
    "Use --debug-per-decision-update to override for short debugging only."
)
DEFAULT_LEARNING_ACTION_SOURCE = "executed_if_mappable"
DEFAULT_DECISION_ELIGIBILITY_MODE = DECISION_ELIGIBILITY_MODE_OFF
DEFAULT_PRE_DISPATCH_LEGAL_MASK_MODE = PRE_DISPATCH_LEGAL_MASK_MODE_OFF
ACTION_DIAGNOSTICS_DETAIL_MODES = ("summary", "detailed")
DEFAULT_ACTION_DIAGNOSTICS_DETAIL = "summary"
DEFAULT_ENABLE_UPDATE_SAFETY = False
ACTIVE_P_RECENT_ACTIVITY_WINDOW = 3
DEFAULT_MIN_ACTOR_LOSS_VALID_RATE = 0.30
DEFAULT_MAX_ADVANTAGE_STD = 30.0
DEFAULT_MAX_CRITIC_LOSS_FOR_ACTOR_UPDATE = 100.0
DEFAULT_MAX_TOP2_LOGIT_MARGIN_MEAN = 5.0
DEFAULT_MAX_RETURN_STD = 50.0
DEFAULT_MAX_MEAN_ABS_LOGIT_DELTA = 2.0
DEFAULT_MAX_TOP1_ACTION_CHANGE_RATE = 0.35
DEFAULT_ACTOR_GRAD_CLIP_NORM = 0.5
DEFAULT_CRITIC_GRAD_CLIP_NORM = 1.0
DEFAULT_ENABLE_ACTOR_UPDATE_ACCUMULATOR = False
DEFAULT_MIN_ACTOR_VALID_SAMPLES_PER_UPDATE = 512
DEFAULT_MAX_ACTOR_ACCUMULATED_ROLLOUTS = 4
DEFAULT_FREEZE_ACTOR_UPDATES = False


def _step_direct_update_optimizers(
    *, actor_optimizer, critic_optimizer, freeze_actor_updates: bool
) -> None:
    """Apply a direct-step update while preserving critic-only training semantics."""
    if not bool(freeze_actor_updates):
        actor_optimizer.step()
    critic_optimizer.step()
DEFAULT_ENABLE_COLLAPSE_DIAGNOSTICS = False
DEFAULT_ENABLE_RESET_AUDIT = False
DEFAULT_ENABLE_MOVEMENT_AUDIT = False
DEFAULT_ENABLE_ACTION_QUALITY_AUDIT = False
DEFAULT_ENABLE_SEMANTIC_MAPPING_AUDIT = False
DEFAULT_ACCEPTED_UPDATE_DIRECTION_AUDIT = False
MOVEMENT_AUDIT_DETAIL_MODES = ("summary", "collapse_window")
DEFAULT_MOVEMENT_AUDIT_DETAIL = "summary"
DEFAULT_SEMANTIC_STRAIGHT_ANGLE_THRESHOLD = 35.0
DEFAULT_SEMANTIC_TURN_ANGLE_THRESHOLD_MIN = 35.0
DEFAULT_SEMANTIC_TURN_ANGLE_THRESHOLD_MAX = 145.0
AUDIT_OUTPUT_DIR = Path("reports/movement_action_quality_audit_0606")
DEFAULT_SKIP_ACTOR_UPDATE_ON_UNSAFE_ROLLOUT = True
DEFAULT_CRITIC_UPDATE_ON_UNSAFE_ROLLOUT = True
REWARD_DIAGNOSTICS_MODES = ("active_only", "all")
DEFAULT_REWARD_DIAGNOSTICS_MODE = "active_only"
DIAGNOSTICS_ACCUMULATOR_MODES = ("streaming", "full_trace")
DEFAULT_DIAGNOSTICS_ACCUMULATOR_MODE = "streaming"
TRAFFIC_BEST_SELECTION_BASIS = "traffic_core3_lexicographic"
REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT = "sumo_default_diff_wait"
REWARD_MODE_LOCAL_WAIT = "local_wait"
REWARD_MODE_NETWORK_SHAPING = "network_shaping"
REWARD_MODE_PRESSURE_ABS = "pressure_abs"
REWARD_MODE_PRESSURE_DELTA = "pressure_delta"
REWARD_MODE_PRESSURE_ENHANCED = "pressure_enhanced"
REWARD_MODE_UNICORN_QUEUE = "unicorn_queue"
REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1 = "downstream_network_efficiency_v1"
REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA = "regional_pressure_efficiency_delta"
REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2 = "regional_pressure_efficiency_v2"
# Backward-compatible aliases for older reward-scaffold names.
REWARD_MODE_R0_LOCAL_WAIT = REWARD_MODE_LOCAL_WAIT
REWARD_MODE_R2_NETWORK_SHAPING = REWARD_MODE_NETWORK_SHAPING
REWARD_MODES = (
    REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT,
    REWARD_MODE_LOCAL_WAIT,
    REWARD_MODE_NETWORK_SHAPING,
    REWARD_MODE_PRESSURE_ABS,
    REWARD_MODE_PRESSURE_DELTA,
    REWARD_MODE_PRESSURE_ENHANCED,
    REWARD_MODE_UNICORN_QUEUE,
    REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1,
    REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA,
    REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2,
)
DEFAULT_REWARD_PROFILE = "default"
REWARD_PROFILE_EFFICIENCY_RESIDUAL_V1 = "efficiency_residual_v1"
REWARD_PROFILE_DOWNSTREAM_RELEASE_PRESSURE_V2 = "downstream_network_efficiency_v2_release_pressure"
REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD = "downstream_network_efficiency_v46_highq_keep_guard"
REWARD_PROFILE_V48_HIGHQ_RELEASE_ALIGNMENT = "downstream_network_efficiency_v48_highq_release_alignment"
REWARD_PROFILE_V59_COMPLETION_BALANCED = "downstream_network_efficiency_v59_completion_balanced"
REWARD_PROFILE_V61_COMPLETION_DENSE = "downstream_network_efficiency_v61_completion_dense"
REWARD_PROFILE_V77_TAIL_FAIRNESS = "downstream_network_efficiency_v77_tail_fairness"
REWARD_PROFILE_V96_EXPLICIT_NONDUPLICATED = (
    "downstream_network_efficiency_v96_explicit_nonduplicated"
)
REWARD_PROFILES = (
    DEFAULT_REWARD_PROFILE,
    REWARD_PROFILE_EFFICIENCY_RESIDUAL_V1,
    REWARD_PROFILE_DOWNSTREAM_RELEASE_PRESSURE_V2,
    REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD,
    REWARD_PROFILE_V48_HIGHQ_RELEASE_ALIGNMENT,
    REWARD_PROFILE_V59_COMPLETION_BALANCED,
    REWARD_PROFILE_V61_COMPLETION_DENSE,
    REWARD_PROFILE_V77_TAIL_FAIRNESS,
    REWARD_PROFILE_V96_EXPLICIT_NONDUPLICATED,
)
EFFICIENCY_RESIDUAL_TIME_LOSS_WEIGHT = 0.05
EFFICIENCY_RESIDUAL_RELEASE_WEIGHT = 0.05
RELEASE_PRESSURE_V2_TIME_LOSS_WEIGHT = 0.08
RELEASE_PRESSURE_V2_RELEASE_WEIGHT = 0.12
RELEASE_PRESSURE_V2_TOTAL_CLIP = 0.15
V46_HIGHQ_KEEP_GUARD_QUEUE_THRESHOLD = 3.0
V46_HIGHQ_KEEP_GUARD_MIN_HOLD_DECISIONS = 2
V46_HIGHQ_KEEP_GUARD_PENALTY = -0.03
V48_HIGHQ_RELEASE_ALIGNMENT_QUEUE_THRESHOLD = 3.0
V48_HIGHQ_RELEASE_ALIGNMENT_GAP_THRESHOLD = 0.05
V48_HIGHQ_RELEASE_ALIGNMENT_UNSERVED_THRESHOLD = 0.40
V48_HIGHQ_RELEASE_ALIGNMENT_PENALTY_SCALE = 0.02
V48_HIGHQ_RELEASE_ALIGNMENT_MAX_PENALTY = 0.06


def _downstream_efficiency_reward_weight_kwargs(reward_profile: str) -> dict[str, float]:
    if str(reward_profile) == REWARD_PROFILE_V77_TAIL_FAIRNESS:
        return {
            "local_weight": 0.75,
            "network_weight": 0.15,
            "completion_weight": 0.10,
            "completion_scale": 20.0,
            "fairness_weight": 0.05,
        }
    if str(reward_profile) == REWARD_PROFILE_V61_COMPLETION_DENSE:
        return {
            "local_weight": 0.75,
            "network_weight": 0.15,
            "completion_weight": 0.10,
            "completion_scale": 20.0,
        }
    if str(reward_profile) == REWARD_PROFILE_V59_COMPLETION_BALANCED:
        return {
            "local_weight": 0.75,
            "network_weight": 0.15,
            "completion_weight": 0.10,
        }
    return {}


def _compute_downstream_reward_payload(
    *,
    reward_profile: str,
    before_observations: list[dict[str, Any]],
    after_observations: list[dict[str, Any]],
    episode_counter_before: dict[str, Any] | None,
    episode_counter_after: dict[str, Any] | None,
) -> dict[str, Any]:
    if str(reward_profile) == REWARD_PROFILE_V96_EXPLICIT_NONDUPLICATED:
        return compute_v96_explicit_nonduplicated_reward(
            before_observations=before_observations,
            after_observations=after_observations,
            episode_counter_before=episode_counter_before,
            episode_counter_after=episode_counter_after,
        )
    return compute_downstream_network_efficiency_reward(
        before_observations=before_observations,
        after_observations=after_observations,
        episode_counter_before=episode_counter_before,
        episode_counter_after=episode_counter_after,
        **_downstream_efficiency_reward_weight_kwargs(str(reward_profile)),
    )

traci = BACKEND_TRACI_PROXY
CURRENT_SUMO_BACKEND = DEFAULT_SUMO_BACKEND


def _summary_scalar(value: Any, default: float = 0.0) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return float(default)
        return float(value.detach().float().reshape(-1).mean().cpu().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def build_candidate_quality_rank_update_summary_fields(
    *,
    update_result: dict[str, Any],
    rank_target_sources: set[str] | list[str] | tuple[str, ...] | None = None,
    global_candidate_q_valid_candidate_count: int = 0,
    global_candidate_q_spread_mean: float = 0.0,
) -> dict[str, Any]:
    sources = sorted(str(source) for source in (rank_target_sources or ()) if str(source).strip())
    return {
        "candidate_quality_rank_loss": _summary_scalar(update_result.get("candidate_quality_rank_loss", 0.0)),
        "candidate_quality_rank_loss_weight": _summary_scalar(
            update_result.get("candidate_quality_rank_loss_weight", 0.0)
        ),
        "candidate_quality_rank_valid_count": int(
            _summary_scalar(update_result.get("candidate_quality_rank_valid_count", 0), 0.0)
        ),
        "candidate_quality_rank_teacher_match_rate": _summary_scalar(
            update_result.get("candidate_quality_rank_teacher_match_rate", 0.0)
        ),
        "candidate_quality_rank_policy_prob_on_teacher": _summary_scalar(
            update_result.get("candidate_quality_rank_policy_prob_on_teacher", 0.0)
        ),
        "candidate_quality_rank_gap_mean": _summary_scalar(
            update_result.get("candidate_quality_rank_gap_mean", 0.0)
        ),
        "candidate_quality_rank_target_source": ";".join(sources),
        "global_candidate_q_valid_candidate_count": int(global_candidate_q_valid_candidate_count),
        "global_candidate_q_spread_mean": float(global_candidate_q_spread_mean),
    }


def build_global_candidate_q_rank_targets_from_critic_result(
    *,
    critic_result: dict[str, Any],
    cand_mask: Any,
    min_quality_spread: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Use the global candidate critic's Q_i,k values as actor rank targets."""

    if not isinstance(critic_result, dict) or "candidate_action_values" not in critic_result:
        raise ValueError("global_candidate_q_v1 requires critic_result['candidate_action_values'].")
    q_values = torch.as_tensor(critic_result["candidate_action_values"]).detach().float()
    mask = torch.as_tensor(cand_mask, device=q_values.device, dtype=torch.bool)
    if q_values.dim() != 2 or mask.shape != q_values.shape:
        raise ValueError(
            "candidate_action_values and cand_mask must have matching [N,K] shapes; "
            f"got {tuple(q_values.shape)} and {tuple(mask.shape)}."
        )

    finite_mask = mask & torch.isfinite(q_values)
    valid_counts = finite_mask.sum(dim=1)
    q_min = q_values.masked_fill(~finite_mask, float("inf")).amin(dim=1)
    q_max = q_values.masked_fill(~finite_mask, float("-inf")).amax(dim=1)
    q_spread = q_max - q_min
    row_mask = (valid_counts >= 2) & torch.isfinite(q_spread)
    min_spread = max(0.0, float(min_quality_spread or 0.0))
    if min_spread > 0.0:
        row_mask = row_mask & (q_spread >= min_spread)

    rank_targets = q_values.masked_fill(~finite_mask, -1.0e9)
    valid_spread = q_spread[row_mask]
    diagnostics = {
        "candidate_quality_rank_target_profile": GLOBAL_CANDIDATE_Q_RANK_TARGET_PROFILE,
        "candidate_quality_rank_target_source": "critic_candidate_action_values",
        "candidate_quality_rank_valid_count": int(row_mask.sum().detach().cpu().item()),
        "global_candidate_q_row_count": int(q_values.shape[0]),
        "global_candidate_q_candidate_count": int(q_values.numel()),
        "global_candidate_q_valid_candidate_count": int(finite_mask.sum().detach().cpu().item()),
        "global_candidate_q_invalid_candidate_count": int((mask & ~finite_mask).sum().detach().cpu().item()),
        "global_candidate_q_min_spread": float(min_spread),
        "global_candidate_q_spread_mean": (
            float(valid_spread.mean().detach().cpu().item()) if valid_spread.numel() else 0.0
        ),
        "global_candidate_q_spread_max": (
            float(valid_spread.max().detach().cpu().item()) if valid_spread.numel() else 0.0
        ),
    }
    return rank_targets, row_mask, diagnostics


def configure_sumo_backend(sumo_backend: str) -> str:
    global CURRENT_SUMO_BACKEND, traci
    normalized = normalize_sumo_backend(sumo_backend)
    if normalized != CURRENT_SUMO_BACKEND:
        traci = get_traci_module(normalized)
        CURRENT_SUMO_BACKEND = normalized
    return CURRENT_SUMO_BACKEND


def get_reward_runtime_requirements(
    reward_mode: str,
    reward_diagnostics_mode: str = DEFAULT_REWARD_DIAGNOSTICS_MODE,
) -> dict[str, bool]:
    normalized_mode = _normalize_reward_mode(reward_mode)
    normalized_diag_mode = _normalize_reward_diagnostics_mode(reward_diagnostics_mode)
    if normalized_diag_mode != "active_only":
        return {
            "needs_sumo_default": True,
            "needs_network_state": True,
            "needs_pressure": True,
            "needs_unicorn": True,
            "needs_downstream_efficiency": True,
            "needs_regional_reward": True,
        }
    return {
        "needs_sumo_default": normalized_mode == REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT,
        "needs_network_state": normalized_mode in {
            REWARD_MODE_NETWORK_SHAPING,
            REWARD_MODE_PRESSURE_ENHANCED,
        },
        "needs_pressure": normalized_mode in {
            REWARD_MODE_PRESSURE_ABS,
            REWARD_MODE_PRESSURE_DELTA,
            REWARD_MODE_PRESSURE_ENHANCED,
        },
        "needs_unicorn": normalized_mode == REWARD_MODE_UNICORN_QUEUE,
        "needs_downstream_efficiency": normalized_mode == REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1,
        "needs_regional_reward": normalized_mode
        in {
            REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA,
            REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2,
        },
    }
LOCAL_WAIT_DIAGNOSTIC_FIELDS = (
    "raw_local_wait_delta_reward",
    "scaled_local_wait_reward",
)
REWARD_COMPONENT_FIELDS = (
    "sumo_default_diff_wait_component",
    "local_wait_component",
    "scaled_local_wait_component",
)
R2_COMPONENT_FIELDS = (
    "r2_local_component",
    "r2_network_progress_component",
    "r2_completion_component",
    "r2_unfinished_component",
    "r2_total_reward",
)
PRESSURE_COMPONENT_FIELDS = (
    "pressure_abs_component",
    "pressure_delta_component",
    "pressure_enhanced_pressure_component",
    "pressure_enhanced_wait_component",
    "pressure_enhanced_completion_component",
    "pressure_enhanced_spillback_component",
)
UNICORN_COMPONENT_FIELDS = (
    "unicorn_in_queue_component",
    "unicorn_out_queue_component",
    "unicorn_total_queue_component",
    "missing_outgoing_lane_count",
)
DOWNSTREAM_EFFICIENCY_COMPONENT_FIELDS = (
    "downstream_efficiency_local_signal_component",
    "downstream_efficiency_network_improvement_component",
    "downstream_efficiency_completion_component",
    "downstream_efficiency_total_reward",
    "downstream_efficiency_local_cost_before",
    "downstream_efficiency_local_cost_after",
    "downstream_efficiency_local_improvement",
)
EFFICIENCY_RESIDUAL_COMPONENT_FIELDS = (
    "efficiency_residual_time_loss_component",
    "efficiency_residual_release_component",
    "efficiency_residual_switch_component",
    "efficiency_residual_total_component",
)
HIGHQ_KEEP_GUARD_COMPONENT_FIELDS = (
    "highq_keep_guard_component",
    "highq_keep_guard_trigger_rate",
    "highq_keep_guard_queue_mean",
)
HIGHQ_RELEASE_ALIGNMENT_COMPONENT_FIELDS = (
    "highq_release_alignment_component",
    "highq_release_alignment_trigger_rate",
    "highq_release_alignment_queue_mean",
    "highq_release_alignment_gap_mean",
)
REGIONAL_PRESSURE_EFFICIENCY_COMPONENT_FIELDS = (
    "regional_reward",
    "regional_cost_before",
    "regional_cost_after",
    "regional_cost_delta",
    "local_cost_before",
    "local_cost_after",
    "neighbor_cost_before",
    "neighbor_cost_after",
    "local_pressure_before",
    "local_pressure_after",
    "local_efficiency_before",
    "local_efficiency_after",
    "downstream_pressure_before",
    "downstream_pressure_after",
    "missing_downstream_relation_count",
    "reward_delta_scale",
    "delta_improvement",
    "excess_post_cost_penalty",
    "effective_release_guard",
    "served_demand_share",
    "served_blocked_demand_ratio",
    "demand_gate",
    "pressure_gate",
    "delta_scale",
    "cost_scale",
    "safe_cost_threshold",
    "reward_nan_count",
    "reward_inf_count",
)
ALL_REWARD_COMPONENT_FIELDS = (
    *REWARD_COMPONENT_FIELDS,
    *R2_COMPONENT_FIELDS,
    *PRESSURE_COMPONENT_FIELDS,
    *UNICORN_COMPONENT_FIELDS,
    *DOWNSTREAM_EFFICIENCY_COMPONENT_FIELDS,
    *EFFICIENCY_RESIDUAL_COMPONENT_FIELDS,
    *HIGHQ_KEEP_GUARD_COMPONENT_FIELDS,
    *HIGHQ_RELEASE_ALIGNMENT_COMPONENT_FIELDS,
    *REGIONAL_PRESSURE_EFFICIENCY_COMPONENT_FIELDS,
)
R2_COMPONENT_STATUS_KEYS = {
    "r2_local_component": "local",
    "r2_network_progress_component": "network_progress",
    "r2_completion_component": "completion",
    "r2_unfinished_component": "unfinished",
    "r2_total_reward": "total_reward",
}
CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS = [
    f"candidate_dynamics_{metric}_dim_{dim}"
    for metric in ("td_abs", "pred_mean", "target_mean", "candidate_spread", "corr")
    for dim in range(4)
]
RAW_ARTIFACT_MANIFEST_FIELDS = [
    "project",
    "model",
    "simulator",
    "run_name",
    "scenario",
    "seed",
    "split",
    "episode",
    "episode_seed",
    "episode_seed_mode",
    "episode_duration",
    "raw_artifact_policy",
    "artifact_copy_status",
    "tripinfo_temp_path",
    "lanearea_temp_paths",
    "tripinfo_parse_status",
    "lanearea_parse_status",
    "tripinfo_delete_status",
    "lanearea_delete_statuses",
    "metric_source",
    "tripinfo_xml_path",
    "tripinfo_xml_hash",
    "lanearea_xml_paths",
    "lanearea_xml_hashes",
    "sumocfg_path",
    "sumocfg_hash",
    "net_file_path",
    "net_file_hash",
    "route_file_paths",
    "route_file_hashes",
    "raw_artifact_status",
    "notes",
]

BASELINE_SUMO_EPISODE_FIELDS = [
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
]

SUMMARY_FIELDS = [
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
    "mean_critic_loss_raw",
    "critic_target_profile",
    "critic_target_center",
    "critic_target_scale",
    "critic_target_fallback",
    "critic_target_fallback_count",
    "mean_total_loss",
    "selected_action_value_aux_loss",
    "selected_action_value_aux_loss_weight",
    "selected_action_value_aux_loss_valid_count",
    "executed_action_advantage_loss",
    "executed_action_advantage_loss_weight",
    "executed_action_advantage_loss_valid_count",
    "executed_action_advantage_pred_mean",
    "executed_action_advantage_pred_std",
    "executed_action_advantage_target_mean",
    "executed_action_advantage_target_std",
    "executed_action_advantage_target_correlation",
    "executed_action_advantage_mae",
    "actor_advantage_source",
    "candidate_action_q_loss",
    "candidate_action_q_loss_weight",
    "candidate_action_q_loss_valid_count",
    "candidate_action_q_td_abs_mean",
    "candidate_action_q_target_std",
    "candidate_action_q_target_correlation",
    "candidate_action_q_spread_mean",
    "candidate_advantage_spread_mean",
    "candidate_dynamics_aux_loss",
    "candidate_dynamics_aux_loss_weight",
    "candidate_dynamics_aux_loss_valid_count",
    "candidate_dynamics_aux_total_loss_ratio",
    "candidate_dynamics_td_abs_mean",
    "candidate_completion_td_abs_mean",
    "candidate_completion_target_correlation",
    "candidate_completion_spread_mean",
    *CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS,
    "residual_saturation_penalty_loss",
    "residual_saturation_penalty_weight",
    "residual_saturation_penalty_total_loss_ratio",
    "residual_saturation_threshold",
    "residual_saturation_rate",
    "bounded_residual_abs_mean",
    "candidate_q_context_scope",
    "unicomm_topology_coverage_rate",
    "unicomm_context_zero_ratio",
    "unicomm_mean_message_coverage",
    "unicomm_active_edge_count_mean",
    "unicomm_edge_count",
    "unicomm_aux_loss_weight",
    "unicomm_arrival_pred_loss",
    "unicomm_aux_loss_valid_count",
    "unicomm_aux_total_loss_ratio",
    "candidate_advantage_actor_loss",
    "candidate_advantage_actor_loss_weight",
    "candidate_advantage_actor_valid_count",
    "candidate_advantage_policy_prob_on_q_argmax",
    "policy_prob_on_advantage_argmax",
    "selected_candidate_advantage_percentile",
    "candidate_advantage_policy_prob_on_positive_advantage",
    "candidate_distill_kl_loss",
    "candidate_distill_kl_loss_weight",
    "candidate_distill_valid_count",
    "candidate_distill_effective_weight_mean",
    "candidate_distill_teacher_entropy",
    "candidate_distill_teacher_scale_mean",
    "candidate_distill_teacher_centered_abs_mean",
    "candidate_distill_policy_teacher_kl",
    "candidate_distill_policy_prob_on_teacher_argmax",
    "execution_match_weight_mean",
    "selected_candidate_quality_aux_loss",
    "selected_candidate_quality_aux_loss_weight",
    "selected_candidate_quality_aux_loss_valid_count",
    "selected_candidate_quality_aux_pred_std",
    "selected_candidate_quality_aux_target_std",
    "candidate_quality_rank_loss",
    "candidate_quality_rank_loss_weight",
    "candidate_quality_rank_valid_count",
    "candidate_quality_rank_teacher_match_rate",
    "candidate_quality_rank_policy_prob_on_teacher",
    "candidate_quality_rank_gap_mean",
    "candidate_quality_rank_target_source",
    "global_candidate_q_valid_candidate_count",
    "global_candidate_q_spread_mean",
    "mean_train_queue_vehicle_count",
    "mean_eval_queue_vehicle_count",
    "mean_train_total_waiting_time_sec",
    "mean_eval_total_waiting_time_sec",
    "mean_train_vehicle_time_loss_sec",
    "mean_eval_vehicle_time_loss_sec",
    "mean_scenario_reward_delta",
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
    "dynamic_N_observed",
    "dynamic_K_observed",
    "dynamic_T_observed",
    "train_total_decision_count",
    "eval_total_decision_count",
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
    "train_total_direct_green_switch_count",
    "eval_total_direct_green_switch_count",
    "train_total_transition_phase_available_but_skipped_count",
    "eval_total_transition_phase_available_but_skipped_count",
    "train_total_transition_phase_missing_count",
    "eval_total_transition_phase_missing_count",
    "train_total_transition_guard_applied_count",
    "eval_total_transition_guard_applied_count",
    "train_total_transition_guard_missing_count",
    "eval_total_transition_guard_missing_count",
    "train_total_wall_time_sec",
    "eval_total_wall_time_sec",
    "total_wall_time_sec",
    "shared_actor_training_success",
    "scenario_trend_success",
    "stage_m17_success",
    "failed_execution_episode_count",
    "safely_skipped_update_count",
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
]
TRAIN_METRIC_FIELDS = [
    "train_episode",
    "episode_cycle",
    "scenario",
    "experiment_label",
    "base_seed",
    "seed",
    "episode_seed",
    "episode_seed_mode",
    "sumo_metric_profile",
    "sumo_seed",
    "sumo_steps_per_decision",
    "dispatch_policy",
    "dispatch_min_hold_decisions",
    "dispatch_safety_block_count",
    "switch_blocked_by_min_hold_count",
    "status",
    "execution_status",
    "training_update_status",
    "training_quality_status",
    "stage_m17_train_episode_success",
    "N",
    "Fs",
    "Fm",
    "Fp",
    "Fc",
    "max_K",
    "max_T",
    "critic_context_mode",
    "critic_state_scale_profile",
    "critic_time_feature_profile",
    "critic_total_feature_profile",
    "critic_total_stop_reference",
    "critic_total_wait_reference",
    "candidate_context_margin_reference",
    "critic_wait_total_transform",
    "critic_wait_total_clip_value",
    "critic_wait_total_scale_value",
    "critic_context_dim",
    "critic_input_dim",
    "actor_input_dim",
    "actor_input_changed",
    "candidate_set_summary_enabled",
    "candidate_set_summary_profile",
    "candidate_set_summary_field_names",
    "candidate_set_summary_static_fields",
    "candidate_set_summary_policy_derived_fields",
    "candidate_set_summary_dim",
    "candidate_set_summary_mean",
    "candidate_set_summary_std",
    "candidate_set_summary_min",
    "candidate_set_summary_max",
    "candidate_set_summary_l1_norm_mean",
    "candidate_set_summary_l2_norm_mean",
    "candidate_set_summary_absmax",
    "candidate_set_summary_nan_count",
    "candidate_set_summary_inf_count",
    "candidate_set_summary_zero_ratio",
    "critic_input_mean",
    "critic_input_std",
    "critic_input_min",
    "critic_input_max",
    "critic_input_l1_norm_mean",
    "critic_input_l2_norm_mean",
    "critic_input_absmax",
    "critic_input_nan_count",
    "critic_input_inf_count",
    "actor_input_mean",
    "actor_input_std",
    "actor_input_min",
    "actor_input_max",
    "critic_input_source_stats_json",
    "critic_input_topk_features_json",
    "raw_state_stats_json",
    "raw_state_topk_features_json",
    "state_encoder_layer_stats_json",
    "hidden45_raw_contribution_json",
    "wait_total_scale_stats_json",
    "critic_context_missing_rate",
    "critic_context_zero_rate",
    "critic_context_nan_count",
    "critic_context_inf_count",
    "episode_decision_count",
    "transition_count",
    "direct_green_switch_count",
    "transition_phase_available_but_skipped_count",
    "transition_phase_missing_count",
    "transition_guard_applied_count",
    "transition_guard_missing_count",
    "dispatch_success_count",
    "next_observation_valid_count",
    "logits_nan_count",
    "logits_inf_count",
    "train_action_mode",
    "eval_action_mode",
    "sampling_temperature",
    "epsilon_value",
    "greedy_sample_match_rate",
    "sampled_action_entropy",
    "greedy_action_entropy",
    "top1_action_share",
    "top2_logit_margin_mean",
    "top2_logit_margin_std",
    "invalid_candidate_sampled_count",
    "valid_candidate_count_mean",
    "no_valid_candidate_fallback_count",
    "candidate_logits_mean",
    "candidate_logits_std",
    "candidate_logits_top2_margin_mean",
    "candidate_logits_top2_margin_std",
    "candidate_mask_valid_ratio",
    "raw_top2_margin",
    "policy_top2_margin",
    "raw_logit_abs_max",
    "policy_logit_abs_max",
    "ranking_preserved_rate",
    "greedy_action_preserved_rate",
    "candidate_scoring_profile",
    "lambda_quality",
    "candidate_scoring_enabled_rate",
    "candidate_scoring_available_rate",
    "candidate_scoring_ranking_changed_rate",
    "candidate_scoring_quality_score_mean",
    "candidate_scoring_quality_score_nonzero_count_mean",
    "candidate_scoring_selected_current_phase_mean",
    "candidate_scoring_selected_served_pressure_mean",
    "candidate_scoring_selected_unserved_pressure_mean",
    "candidate_scoring_selected_switch_pressure_gain_mean",
    "mean_actor_loss",
    "mean_critic_loss",
    "mean_critic_loss_raw",
    "critic_target_profile",
    "critic_target_center",
    "critic_target_scale",
    "critic_target_fallback",
    "critic_target_fallback_count",
    "mean_total_loss",
    "selected_action_value_aux_loss",
    "selected_action_value_aux_loss_weight",
    "selected_action_value_aux_loss_valid_count",
    "executed_action_advantage_loss",
    "executed_action_advantage_loss_weight",
    "executed_action_advantage_loss_valid_count",
    "executed_action_advantage_pred_mean",
    "executed_action_advantage_pred_std",
    "executed_action_advantage_target_mean",
    "executed_action_advantage_target_std",
    "executed_action_advantage_target_correlation",
    "executed_action_advantage_mae",
    "actor_advantage_source",
    "candidate_action_q_loss",
    "candidate_action_q_loss_weight",
    "candidate_action_q_loss_valid_count",
    "candidate_action_q_td_abs_mean",
    "candidate_action_q_target_std",
    "candidate_action_q_target_correlation",
    "candidate_action_q_spread_mean",
    "candidate_advantage_spread_mean",
    "candidate_dynamics_aux_loss",
    "candidate_dynamics_aux_loss_weight",
    "candidate_dynamics_aux_loss_valid_count",
    "candidate_dynamics_aux_total_loss_ratio",
    "candidate_dynamics_gradient_owner",
    "response_head_grad_norm",
    "response_head_parameter_delta_abs_sum",
    "candidate_dynamics_td_abs_mean",
    "candidate_completion_td_abs_mean",
    "candidate_completion_target_correlation",
    "candidate_completion_spread_mean",
    *CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS,
    "residual_saturation_penalty_loss",
    "residual_saturation_penalty_weight",
    "residual_saturation_penalty_total_loss_ratio",
    "residual_saturation_threshold",
    "residual_saturation_rate",
    "bounded_residual_abs_mean",
    "candidate_q_context_scope",
    "unicomm_topology_coverage_rate",
    "unicomm_context_zero_ratio",
    "unicomm_mean_message_coverage",
    "unicomm_active_edge_count_mean",
    "unicomm_edge_count",
    "unicomm_aux_loss_weight",
    "unicomm_arrival_pred_loss",
    "unicomm_aux_loss_valid_count",
    "unicomm_aux_total_loss_ratio",
    "candidate_advantage_actor_loss",
    "candidate_advantage_actor_loss_weight",
    "candidate_advantage_actor_valid_count",
    "candidate_advantage_policy_prob_on_q_argmax",
    "policy_prob_on_advantage_argmax",
    "selected_candidate_advantage_percentile",
    "candidate_advantage_policy_prob_on_positive_advantage",
    "candidate_distill_kl_loss",
    "candidate_distill_kl_loss_weight",
    "candidate_distill_valid_count",
    "candidate_distill_effective_weight_mean",
    "candidate_distill_teacher_entropy",
    "candidate_distill_teacher_scale_mean",
    "candidate_distill_teacher_centered_abs_mean",
    "candidate_distill_policy_teacher_kl",
    "candidate_distill_policy_prob_on_teacher_argmax",
    "execution_match_weight_mean",
    "selected_candidate_quality_aux_loss",
    "selected_candidate_quality_aux_loss_weight",
    "selected_candidate_quality_aux_loss_valid_count",
    "selected_candidate_quality_aux_pred_std",
    "selected_candidate_quality_aux_target_std",
    "candidate_quality_rank_loss",
    "candidate_quality_rank_loss_weight",
    "candidate_quality_rank_valid_count",
    "candidate_quality_rank_teacher_match_rate",
    "candidate_quality_rank_policy_prob_on_teacher",
    "candidate_quality_rank_gap_mean",
    "candidate_quality_rank_target_source",
    "global_candidate_q_valid_candidate_count",
    "global_candidate_q_spread_mean",
    "mean_reward",
    "total_reward",
    "reward_mean",
    "reward_std",
    "reward_min",
    "reward_max",
    "reward_base_component",
    "reward_final",
    "reward_profile",
    "efficiency_residual_time_loss_component",
    "efficiency_residual_release_component",
    "efficiency_residual_switch_component",
    "efficiency_residual_total_component",
    "efficiency_residual_total_abs_mean",
    "highq_keep_guard_component",
    "highq_keep_guard_trigger_rate",
    "highq_keep_guard_queue_mean",
    "highq_release_alignment_component",
    "highq_release_alignment_trigger_rate",
    "highq_release_alignment_queue_mean",
    "highq_release_alignment_gap_mean",
    "reward_mode",
    "reward_scale",
    "reward_experiment_label",
    "return_mode",
    "policy_update_mode",
    "ppo_clip_coef",
    "ppo_epochs",
    "ppo_ratio_mean",
    "ppo_clip_fraction",
    "ppo_approx_kl_mean",
    "gamma",
    "n_step",
    "gae_lambda",
    "rollout_update_steps",
    "rollout_update_count",
    "rollout_update_count_per_episode",
    "optimizer_update_count",
    "actor_update_attempts_per_episode",
    "debug_per_decision_update",
    "actor_update_safety_profile",
    "late_margin_soft_active",
    "actor_loss_scale_applied",
    "standardize_actor_loss_scale",
    "actor_loss_before_scale",
    "actor_loss_after_scale",
    "high_logit_margin_threshold_effective",
    "unsafe_policy_shift_threshold_effective",
    "rollout_update_safe",
    "actor_update_skipped_count",
    "actor_update_executed_count",
    "actor_update_skip_reason_low_valid_rate",
    "actor_update_skip_reason_high_advantage_std",
    "actor_update_skip_reason_high_return_std",
    "actor_update_skip_reason_high_critic_loss",
    "actor_update_skip_reason_low_valid_count",
    "actor_update_skip_reason_high_logit_delta",
    "actor_update_skip_reason_high_action_change",
    "actor_update_skip_reason_high_logit_margin",
    "actor_update_skip_reason_nan_inf",
    "actor_update_skip_reasons",
    *SEMANTIC_UPDATE_GUARD_CSV_FIELDS,
    "critic_update_continued_count",
    "freeze_actor_updates",
    "mean_abs_logit_delta",
    "mean_abs_value_delta",
    "top1_action_change_rate",
    "unsafe_policy_shift",
    "actor_accumulator_enabled",
    "actor_accumulated_rollouts",
    "actor_accumulated_valid_samples",
    "actor_update_from_accumulator",
    "actor_update_low_sample",
    "actor_update_skipped_due_to_zero_valid_samples",
    "actor_updates_per_episode",
    "critic_updates_per_episode",
    "mean_rollout_length",
    "rollout_transition_count",
    "updates_per_episode",
    "learning_action_source",
    "guarded_learning_enabled",
    "actor_executed_action_match_rate",
    "executed_action_mappable_rate",
    "learning_action_fallback_count",
    "learning_action_fallback_rate",
    "actor_loss_masked_by_unmappable_execution_count",
    "actor_loss_valid_count",
    "actor_loss_valid_rate",
    "actor_loss_masked_by_ineligible_decision_count",
    "actor_loss_masked_by_transition_count",
    "actor_loss_masked_by_min_hold_count",
    "actor_loss_masked_by_dispatch_safety_count",
    "actor_action_overridden_count",
    "actor_action_overridden_rate",
    "actor_loss_masked_by_override_count",
    "actor_loss_masked_by_safety_guard_count",
    "actor_loss_masked_total_count",
    "critic_loss_valid_count",
    "critic_only_transition_count",
    "actor_eligible_tls_count",
    "actor_sampled_tls_count",
    "actor_forward_tls_count",
    "actor_forward_blocked_tls_count",
    "actor_blocked_min_green_count",
    "actor_blocked_transition_count",
    "actor_blocked_pending_target_count",
    "decision_eligibility_mode",
    "pre_dispatch_legal_mask_mode",
    "enable_decision_eligibility_mask",
    "enable_pre_dispatch_legal_mask",
    "decision_eligible_count",
    "decision_ineligible_count",
    "decision_eligible_rate",
    "ineligible_reason_min_hold",
    "ineligible_reason_transition",
    "ineligible_reason_forced_hold",
    "ineligible_reason_no_legal_candidate",
    "legal_candidate_count_mean",
    "legal_candidate_count_min",
    "legal_candidate_count_max",
    "no_legal_candidate_count",
    "pre_dispatch_mask_applied_count",
    "candidate_mask_before_legal_count",
    "candidate_mask_after_legal_count",
    "return_mean",
    "return_std",
    "return_min",
    "return_max",
    "bootstrap_value_mean",
    "bootstrap_used_rate",
    "raw_local_wait_delta_reward",
    "scaled_local_wait_reward",
    "sumo_default_diff_wait_component",
    "local_wait_component",
    "scaled_local_wait_component",
    "reward_components",
    "r2_component_weights",
    "pressure_component_weights",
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
    "missing_outgoing_lane_count",
    "downstream_efficiency_local_signal_component",
    "downstream_efficiency_network_improvement_component",
    "downstream_efficiency_completion_component",
    "downstream_efficiency_total_reward",
    "downstream_efficiency_local_cost_before",
    "downstream_efficiency_local_cost_after",
    "downstream_efficiency_local_improvement",
    "regional_reward",
    "regional_cost_before",
    "regional_cost_after",
    "regional_cost_delta",
    "local_cost_before",
    "local_cost_after",
    "neighbor_cost_before",
    "neighbor_cost_after",
    "local_pressure_before",
    "local_pressure_after",
    "local_efficiency_before",
    "local_efficiency_after",
    "downstream_pressure_before",
    "downstream_pressure_after",
    "missing_downstream_relation_count",
    "reward_delta_scale",
    "delta_improvement",
    "excess_post_cost_penalty",
    "effective_release_guard",
    "served_demand_share",
    "served_blocked_demand_ratio",
    "demand_gate",
    "pressure_gate",
    "delta_scale",
    "cost_scale",
    "safe_cost_threshold",
    "reward_nan_count",
    "reward_inf_count",
    "mean_advantage",
    "advantage_mean",
    "advantage_std",
    "advantage_abs_mean",
    "advantage_policy_transform",
    "raw_actor_advantage_mean",
    "raw_actor_advantage_std",
    "raw_actor_advantage_abs_mean",
    "policy_actor_advantage_mean",
    "policy_actor_advantage_std",
    "policy_actor_advantage_abs_mean",
    "advantage_transform_fallback",
    "advantage_transform_fallback_count",
    "advantage_transform_valid_count",
    "value_mean",
    "value_std",
    "mean_entropy",
    "action_distribution",
    "tls_phase_distribution",
    "phase_switch_count",
    "mean_actor_grad_norm",
    "mean_critic_grad_norm",
    "actor_parameter_delta_abs_sum",
    "critic_parameter_delta_abs_sum",
    "mean_queue_vehicle_count",
    "mean_total_waiting_time_sec",
    "mean_vehicle_time_loss_sec",
    "throughput_vehicle_count",
    *BASELINE_SUMO_EPISODE_FIELDS,
    "arrived_vehicle_count",
    "departed_vehicle_count",
    "starting_teleport_count",
    "ending_teleport_count",
    "collision_vehicle_count",
    "emergency_brake_vehicle_count",
    "sim_begin",
    "sim_end",
    "episode_setup_seconds",
    "rollout_loop_seconds",
    "observation_seconds",
    "model_forward_seconds",
    "action_selection_seconds",
    "action_legality_seconds",
    "dispatch_alignment_diagnostics_seconds",
    "dispatch_seconds",
    "reward_return_seconds",
    "post_update_accounting_seconds",
    "env_close_seconds",
    "metric_parse_seconds",
    "env_seconds",
    "training_update_seconds",
    "episode_wall_time_sec",
    "total_wall_time_sec",
    *PURE_MARGIN_ROUTE_SAFETY_FIELDS,
]

V108_RESPONSE_TRAIN_METRIC_FIELDS = tuple(
    dict.fromkeys(
        [
            *V93_CLEAN_TRAIN_METRIC_FIELDS,
            "candidate_dynamics_aux_loss",
            "candidate_dynamics_aux_loss_weight",
            "candidate_dynamics_aux_loss_valid_count",
            "candidate_dynamics_aux_total_loss_ratio",
            "candidate_dynamics_gradient_owner",
            "response_head_grad_norm",
            "response_head_parameter_delta_abs_sum",
            "candidate_dynamics_td_abs_mean",
            "candidate_completion_td_abs_mean",
            "candidate_completion_target_correlation",
            "candidate_completion_spread_mean",
            *CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS,
        ]
    )
)

V83_EXECUTED_JOINT_ACTION_ADVANTAGE_VARIANT = (
    "v83_executed_joint_action_advantage"
)
V84_ROLE_DECOMPOSED_ACTOR_VARIANT = "v84_role_decomposed_candidate_actor"
V85_ANTISYMMETRIC_PAIRWISE_ACTOR_VARIANT = (
    "v85_antisymmetric_pairwise_candidate_actor"
)
V86_CONTEXTUAL_ABSOLUTE_CANDIDATE_UTILITY_VARIANT = (
    "v86_contextual_absolute_candidate_utility_actor"
)
V87_IDENTIFIABLE_CANDIDATE_ADVANTAGE_VARIANT = (
    "v87_identifiable_candidate_advantage_critic"
)
V88_POLICY_CONSISTENT_CANDIDATE_ADVANTAGE_VARIANT = (
    "v88_policy_consistent_candidate_advantage_critic"
)
V89_ADJACENT_COMA_CANDIDATE_Q_VARIANT = (
    "v89_adjacent_coma_candidate_q_critic"
)
V90_ADJACENT_BASELINE_CANDIDATE_ADVANTAGE_VARIANT = (
    "v90_adjacent_baseline_candidate_advantage_critic"
)
V91_MINIMAL_JOINT_DUELING_VARIANT = (
    "v91_minimal_joint_dueling_candidate_critic"
)
V92_UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANT = (
    "v92_unified_local_candidate_utility_dueling"
)
V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT = (
    "v93_actor_decision_event_aligned_unified_utility_dueling"
)
V94_EVENT_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT = (
    "v94_event_aligned_decoupled_actor_value"
)
V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT = (
    "v95_eligibility_aligned_decoupled_actor_value"
)
V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT = (
    "v96_explicit_nonduplicated_reward_composition"
)
V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT = (
    "v97_context_conditioned_hold_interaction"
)
V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT = (
    "v97r_paired_init_context_conditioned_hold"
)
ACTOR_DECISION_EVENT_VARIANTS = frozenset(
    {
        V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT,
        V94_EVENT_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
        V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
        V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
        V107_VARIANT,
        V108_VARIANT,
        V109_VARIANT,
        V110_VARIANT,
        V111_VARIANT,
        V112_VARIANT,
        V113_VARIANT,
        V115_VARIANT,
    }
)
UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANTS = frozenset(
    {
        V92_UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANT,
        V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT,
        V94_EVENT_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
        V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
        V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
        V107_VARIANT,
        V108_VARIANT,
        V109_VARIANT,
        V110_VARIANT,
        V111_VARIANT,
        V112_VARIANT,
        V113_VARIANT,
        V115_VARIANT,
    }
)
UNIFIED_ACTOR_ELIGIBILITY_MASK_VARIANTS = frozenset(
    {
        V92_UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANT,
        V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT,
        V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
        V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
        V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
        V107_VARIANT,
        V108_VARIANT,
        V109_VARIANT,
        V110_VARIANT,
        V111_VARIANT,
    }
)
DECOUPLED_ACTOR_VALUE_UPDATE_VARIANTS = frozenset(
    {
        V94_EVENT_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
        V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
        V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
    }
)


def _resolve_v102_policy_update_mode(
    candidate_structure_variant: str,
    policy_update_mode: str,
) -> str:
    normalized_mode = normalize_policy_update_mode(policy_update_mode)
    if str(candidate_structure_variant).strip().lower() in {
        V107_VARIANT, V108_VARIANT, V109_VARIANT, V110_VARIANT, V111_VARIANT,
        V112_VARIANT, V113_VARIANT, V115_VARIANT,
    }:
        if normalized_mode != "ppo_clip":
            raise ValueError(
                "V107/V108/V109/V110 policy_update_mode conflict: expected 'ppo_clip', "
                f"got {normalized_mode!r}."
            )
        return normalized_mode
    v105_semantics = resolve_v105_training_semantics(candidate_structure_variant)
    if (
        v105_semantics is not None
        and normalized_mode != v105_semantics.policy_update_mode
    ):
        raise ValueError(
            "V105 policy_update_mode conflict: "
            f"variant={v105_semantics.variant!r} requires "
            f"{v105_semantics.policy_update_mode!r}, got {normalized_mode!r}."
        )
    if v105_semantics is not None:
        return normalized_mode
    v104_semantics = resolve_v104_training_semantics(candidate_structure_variant)
    if (
        v104_semantics is not None
        and normalized_mode != v104_semantics.policy_update_mode
    ):
        raise ValueError(
            "V104 policy_update_mode conflict: "
            f"variant={v104_semantics.variant!r} requires "
            f"{v104_semantics.policy_update_mode!r}, got {normalized_mode!r}."
        )
    v103_semantics = resolve_v103_training_semantics(candidate_structure_variant)
    if (
        v103_semantics is not None
        and normalized_mode != v103_semantics.policy_update_mode
    ):
        raise ValueError(
            "V103 policy_update_mode conflict: "
            f"variant={v103_semantics.variant!r} requires "
            f"{v103_semantics.policy_update_mode!r}, got {normalized_mode!r}."
        )
    semantics = resolve_v102_training_semantics(candidate_structure_variant)
    if semantics is not None and normalized_mode != semantics.policy_update_mode:
        raise ValueError(
            "V102 policy_update_mode conflict: "
            f"variant={semantics.variant!r} requires "
            f"{semantics.policy_update_mode!r}, got {normalized_mode!r}."
        )
    return normalized_mode


def _uses_unified_actor_eligibility_mask(
    candidate_structure_variant: str,
) -> bool:
    if str(candidate_structure_variant).strip().lower() in {
        V107_VARIANT, V108_VARIANT, V109_VARIANT, V110_VARIANT, V111_VARIANT,
        V112_VARIANT, V113_VARIANT, V115_VARIANT,
    }:
        return True
    semantics = resolve_v105_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.unified_actor_eligibility
    semantics = resolve_v104_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.unified_actor_eligibility
    semantics = resolve_v103_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.unified_actor_eligibility
    semantics = resolve_v102_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.unified_actor_eligibility
    semantics = resolve_v100_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.unified_actor_eligibility
    semantics = resolve_v99_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.unified_actor_eligibility
    semantics = resolve_v98_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.unified_actor_eligibility
    return (
        str(candidate_structure_variant).strip().lower()
        in UNIFIED_ACTOR_ELIGIBILITY_MASK_VARIANTS
    )


def _uses_decoupled_actor_value_update_route(
    candidate_structure_variant: str,
) -> bool:
    if str(candidate_structure_variant).strip().lower() in {
        V107_VARIANT, V108_VARIANT, V109_VARIANT, V110_VARIANT, V111_VARIANT,
        V112_VARIANT, V113_VARIANT, V115_VARIANT,
    }:
        return False
    semantics = resolve_v105_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.decoupled_actor_value_update
    semantics = resolve_v104_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.decoupled_actor_value_update
    semantics = resolve_v103_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.decoupled_actor_value_update
    semantics = resolve_v102_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.decoupled_actor_value_update
    semantics = resolve_v100_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.decoupled_actor_value_update
    semantics = resolve_v99_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.decoupled_actor_value_update
    semantics = resolve_v98_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.decoupled_actor_value_update
    return (
        str(candidate_structure_variant).strip().lower()
        in DECOUPLED_ACTOR_VALUE_UPDATE_VARIANTS
    )


def _uses_actor_decision_event(candidate_structure_variant: str) -> bool:
    if str(candidate_structure_variant).strip().lower() in {
        V107_VARIANT, V108_VARIANT, V109_VARIANT, V110_VARIANT, V111_VARIANT,
        V112_VARIANT, V113_VARIANT, V115_VARIANT,
    }:
        return True
    semantics = resolve_v105_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event
    semantics = resolve_v104_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event
    semantics = resolve_v103_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event
    semantics = resolve_v102_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event
    semantics = resolve_v100_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event
    semantics = resolve_v99_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event
    semantics = resolve_v98_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event
    return (
        str(candidate_structure_variant).strip().lower()
        in ACTOR_DECISION_EVENT_VARIANTS
    )


def _uses_closed_event_loss_counts(candidate_structure_variant: str) -> bool:
    if str(candidate_structure_variant).strip().lower() in {
        V107_VARIANT, V108_VARIANT, V109_VARIANT, V110_VARIANT, V111_VARIANT,
        V112_VARIANT, V113_VARIANT, V115_VARIANT,
    }:
        return True
    semantics = resolve_v105_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event and semantics.unified_actor_eligibility
    semantics = resolve_v104_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event and semantics.unified_actor_eligibility
    semantics = resolve_v103_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event and semantics.unified_actor_eligibility
    semantics = resolve_v102_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event and semantics.unified_actor_eligibility
    semantics = resolve_v100_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event and semantics.unified_actor_eligibility
    semantics = resolve_v99_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event and semantics.unified_actor_eligibility
    semantics = resolve_v98_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.actor_decision_event and semantics.unified_actor_eligibility
    return str(candidate_structure_variant).strip().lower() in {
        V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
        V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
        V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
    }


def _resolve_episode_loss_valid_counts(
    *,
    candidate_structure_variant: str,
    actor_loss_valid_count: int,
    critic_loss_valid_count: int,
    actor_event_closed_count: int,
    transition_count: int,
) -> dict[str, Any]:
    actor_count = max(0, int(actor_loss_valid_count))
    critic_count = max(0, int(critic_loss_valid_count))
    if _uses_closed_event_loss_counts(candidate_structure_variant):
        closed_count = max(0, int(actor_event_closed_count))
        actor_count = closed_count
        critic_count = closed_count
    return {
        "actor_loss_valid_count": actor_count,
        "critic_loss_valid_count": critic_count,
        "actor_loss_valid_rate": (
            float(actor_count) / max(1, int(transition_count))
        ),
    }


def _validate_v92_unified_update_route(
    *,
    candidate_structure_variant: str,
    enable_logit_delta_trust_region: bool,
    enable_soft_logit_trust_region: bool,
) -> None:
    normalized = str(candidate_structure_variant).strip().lower()
    if normalized not in UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANTS:
        return
    if normalized == V108_VARIANT:
        # V108 deliberately separates utility/critic gradients, so the
        # existing trust-region gate is safe and required for this branch.
        return
    if bool(enable_logit_delta_trust_region) or bool(
        enable_soft_logit_trust_region
    ):
        raise ValueError(
            "V92/V93 unified utility requires both logit trust-region routes "
            "to remain disabled so "
            "the joint-Q gradient reaches Actor utility parameters."
        )


def _resolve_v92_candidate_credit_valid_mask(
    *,
    candidate_structure_variant: str,
    learning_action_valid_mask: torch.Tensor,
    selected_candidate_advantage_loss_mask: torch.Tensor,
    actor_forward_eligibility_mask: torch.Tensor,
) -> torch.Tensor:
    learning_valid = torch.as_tensor(
        learning_action_valid_mask, dtype=torch.bool
    ).reshape(-1)
    candidate_decision_valid = torch.as_tensor(
        selected_candidate_advantage_loss_mask,
        device=learning_valid.device,
        dtype=torch.bool,
    ).reshape(-1)
    actor_forward_valid = torch.as_tensor(
        actor_forward_eligibility_mask,
        device=learning_valid.device,
        dtype=torch.bool,
    ).reshape(-1)
    if not (
        learning_valid.shape
        == candidate_decision_valid.shape
        == actor_forward_valid.shape
    ):
        raise ValueError("V92 candidate-credit masks must have matching shapes.")
    normalized = str(candidate_structure_variant).strip().lower()
    if _uses_unified_actor_eligibility_mask(normalized):
        return candidate_decision_valid & actor_forward_valid
    return learning_valid


def _compose_v92_transition_values(
    *,
    candidate_structure_variant: str,
    actor_forward_outputs: dict[str, Any],
    critic_result: dict[str, Any],
    behavior_policy_probabilities: torch.Tensor | None,
    candidate_mask: torch.Tensor,
    agent_mask: torch.Tensor,
    selected_action_idx: torch.Tensor,
    selected_action_valid_mask: torch.Tensor,
) -> dict[str, Any]:
    normalized = str(candidate_structure_variant).strip().lower()
    if normalized == V107_VARIANT:
        return compose_v107_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    if normalized == V108_VARIANT:
        return compose_v108_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    if normalized == V109_VARIANT:
        return compose_v109_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    if normalized == V110_VARIANT:
        return compose_v110_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    if normalized == V111_VARIANT:
        return compose_v111_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    if normalized == V112_VARIANT:
        return compose_v112_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    if normalized == V113_VARIANT:
        return compose_v113_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    if normalized == V115_VARIANT:
        return compose_v115_transition_values(
            actor_forward_outputs=actor_forward_outputs,
            critic_result=critic_result,
            behavior_policy_probabilities=behavior_policy_probabilities,
            candidate_mask=candidate_mask,
            agent_mask=agent_mask,
            selected_action_idx=selected_action_idx,
            selected_action_valid_mask=selected_action_valid_mask,
        )
    v105_semantics = resolve_v105_training_semantics(normalized)
    if v105_semantics is not None:
        if not v105_semantics.bypass_joint_q_diagnostic:
            raise RuntimeError("V105 pair requires the joint-Q diagnostic bypass.")
        return {
            **critic_result,
            "policy_advantage_source": v105_semantics.policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": False,
            "joint_q_diagnostic_bypassed": True,
        }
    v104_semantics = resolve_v104_training_semantics(normalized)
    if v104_semantics is not None:
        if not v104_semantics.bypass_joint_q_diagnostic:
            raise RuntimeError("V104 pair requires the joint-Q diagnostic bypass.")
        return {
            **critic_result,
            "policy_advantage_source": v104_semantics.policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": False,
            "joint_q_diagnostic_bypassed": True,
        }
    v103_semantics = resolve_v103_training_semantics(normalized)
    if v103_semantics is not None:
        if not v103_semantics.bypass_joint_q_diagnostic:
            raise RuntimeError("V103 pair requires the joint-Q diagnostic bypass.")
        return {
            **critic_result,
            "policy_advantage_source": v103_semantics.policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": False,
            "joint_q_diagnostic_bypassed": True,
        }
    v102_semantics = resolve_v102_training_semantics(normalized)
    if v102_semantics is not None:
        if not v102_semantics.bypass_joint_q_diagnostic:
            raise RuntimeError("V102 pair requires the joint-Q diagnostic bypass.")
        return {
            **critic_result,
            "policy_advantage_source": v102_semantics.policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": False,
            "joint_q_diagnostic_bypassed": True,
        }
    v100_semantics = resolve_v100_training_semantics(normalized)
    if v100_semantics is not None:
        if not v100_semantics.bypass_joint_q_diagnostic:
            raise RuntimeError("V100 pair requires the joint-Q diagnostic bypass.")
        return {
            **critic_result,
            "policy_advantage_source": v100_semantics.policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": False,
            "joint_q_diagnostic_bypassed": True,
        }
    v99_semantics = resolve_v99_training_semantics(normalized)
    if v99_semantics is not None:
        if not v99_semantics.bypass_joint_q_diagnostic:
            raise RuntimeError("V99 pair requires the joint-Q diagnostic bypass.")
        return {
            **critic_result,
            "policy_advantage_source": v99_semantics.policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": False,
            "joint_q_diagnostic_bypassed": True,
        }
    v98_semantics = resolve_v98_training_semantics(normalized)
    if v98_semantics is not None:
        if not v98_semantics.bypass_joint_q_diagnostic:
            raise RuntimeError("V98 pair requires the joint-Q diagnostic bypass.")
        return {
            **critic_result,
            "policy_advantage_source": v98_semantics.policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": False,
            "joint_q_diagnostic_bypassed": True,
        }
    if normalized not in UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANTS:
        return critic_result
    raw_utilities = actor_forward_outputs.get("raw_candidate_utilities")
    if raw_utilities is None:
        active = torch.as_tensor(agent_mask, dtype=torch.bool) & torch.as_tensor(
            selected_action_valid_mask, dtype=torch.bool
        )
        if bool(active.any().detach().cpu().item()):
            raise RuntimeError("V92 Actor output is missing raw_candidate_utilities.")
        values_for_shape = critic_result.get("values")
        if values_for_shape is None:
            raise RuntimeError("V92 Critic output is missing centralized state values.")
        raw_utilities = torch.zeros_like(
            candidate_mask,
            device=values_for_shape.device,
            dtype=values_for_shape.dtype,
        )
    if behavior_policy_probabilities is None:
        raise RuntimeError("V92 rollout is missing detached behavior probabilities.")
    values = critic_result.get("values")
    if values is None:
        raise RuntimeError("V92 Critic output is missing centralized state values.")
    is_decoupled_actor_value = _uses_decoupled_actor_value_update_route(normalized)
    composer_utilities = (
        raw_utilities.detach() if is_decoupled_actor_value else raw_utilities
    )
    composer_values = values.detach() if is_decoupled_actor_value else values
    composed = compose_unified_local_candidate_values_v92(
        raw_candidate_utilities=composer_utilities,
        behavior_policy_probabilities=behavior_policy_probabilities,
        cand_mask=candidate_mask,
        agent_mask=agent_mask,
        selected_action_idx=selected_action_idx,
        selected_action_valid_mask=selected_action_valid_mask,
        values=composer_values,
    )
    if is_decoupled_actor_value:
        policy_advantage_source = (
            V95_POLICY_ADVANTAGE_SOURCE
            if normalized
            in {
                V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
                V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
                V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
                V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
            }
            else V94_POLICY_ADVANTAGE_SOURCE
        )
        composed = {
            **composed,
            "policy_advantage_source": policy_advantage_source,
            "selected_joint_action_value_loss_weight": 0.0,
            "joint_return_reconstruction_only": False,
            "joint_q_diagnostic_only": True,
        }
    if normalized == V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT:
        composed = {
            **composed,
            "policy_advantage_source": (
                "state_value_residual_with_unified_joint_q_v93_event"
            ),
        }
    return {**critic_result, **composed}


def _strip_v160_frozen_factual_auxiliary(
    *, actor_forward_outputs: dict[str, Any], critic_result: dict[str, Any]
) -> dict[str, Any]:
    """Remove the V129 frozen factual diagnostic at the update boundary.

    V160 policy_only_base has no trainable factual owner. Keeping a placeholder
    past composition would incorrectly activate V112 target construction and
    its three-tensor update contract despite an identically zero gradient.
    """
    semantics = str(
        actor_forward_outputs.get(
            "candidate_dynamics_target_semantics",
            critic_result.get("candidate_dynamics_target_semantics", ""),
        )
        or ""
    )
    is_v160_frozen_aux = (
        actor_forward_outputs.get("v160_frozen_factual_aux_executed") is False
        or semantics == "v160_policy_only_no_factual_aux"
    )
    if not is_v160_frozen_aux:
        return critic_result
    result = dict(critic_result)
    result["movement_factual_pred"] = None
    result["candidate_dynamics_pred"] = None
    result["candidate_dynamics_target_semantics"] = (
        "v160_policy_only_no_factual_aux"
    )
    result["diagnostics"] = {
        **dict(result.get("diagnostics", {}) or {}),
        "v160_frozen_factual_aux_stripped": True,
        "v160_frozen_factual_gradient_owner": "none",
    }
    return result


V83_CLOSED_METRIC_TOKENS = (
    "counterfactual",
    "candidate_action_value",
    "candidate_action_q",
    "candidate_advantage_",
    "candidate_dynamics",
    "candidate_distill",
    "candidate_quality_rank",
    "selected_candidate_quality",
    "candidate_scoring",
    "global_candidate_q",
    "candidate_q_context_scope",
    "candidate_set_summary",
    "selected_action_value_aux",
    "candidate_completion",
    "residual_saturation",
    "bounded_residual",
    "policy_prob_on_advantage",
    "execution_match_weight",
    "critic_input_source_",
    "critic_input_topk_",
    "raw_state_",
    "state_encoder_layer_",
    "hidden45_",
    "wait_total_scale_",
    "unicomm",
    "neighbor_cost",
    "graph_",
    "actor_accumulator",
    "semantic_guard",
    "semantic_update_guard",
    "lambda_quality",
    "highq_",
    "corr_before",
    "corr_after",
    "corr_logit",
    "selected_vs_best",
    "actor_accumulated",
    "actor_update_from_accumulator",
    "actor_update_low_sample",
    "actor_update_skipped_due_to_zero",
    "r2_",
    "pressure_abs_",
    "pressure_delta_",
    "pressure_enhanced_",
    "unicorn_",
    "raw_local_wait_",
    "scaled_local_wait_",
    "sumo_default_diff_wait_",
    "local_wait_component",
    "action_distribution",
    "tls_phase_distribution",
    "pure_margin_",
    "mixed_reason_",
    "unchecked_traffic_",
)


def train_metric_fields_for_candidate_structure_variant(
    candidate_structure_variant: str,
) -> list[str]:
    normalized = str(candidate_structure_variant).strip().lower()
    if normalized == V108_VARIANT:
        return list(V108_RESPONSE_TRAIN_METRIC_FIELDS)
    if normalized == V109_VARIANT:
        return list(V108_RESPONSE_TRAIN_METRIC_FIELDS)
    if normalized in {V110_VARIANT, V111_VARIANT, V112_VARIANT, V113_VARIANT, V115_VARIANT}:
        return list(V108_RESPONSE_TRAIN_METRIC_FIELDS)
    if normalized == V107_VARIANT:
        return list(V93_CLEAN_TRAIN_METRIC_FIELDS)
    if resolve_v105_training_semantics(normalized) is not None:
        return list(V93_CLEAN_TRAIN_METRIC_FIELDS)
    if resolve_v104_training_semantics(normalized) is not None:
        return list(V93_CLEAN_TRAIN_METRIC_FIELDS)
    if resolve_v103_training_semantics(normalized) is not None:
        return list(V93_CLEAN_TRAIN_METRIC_FIELDS)
    if resolve_v102_training_semantics(normalized) is not None:
        return list(V102_CLEAN_TRAIN_METRIC_FIELDS)
    if resolve_v100_training_semantics(normalized) is not None:
        return list(V100_CLEAN_TRAIN_METRIC_FIELDS)
    if resolve_v99_training_semantics(normalized) is not None:
        return list(V99_CLEAN_TRAIN_METRIC_FIELDS)
    if resolve_v98_training_semantics(normalized) is not None:
        return list(V98_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V83_EXECUTED_JOINT_ACTION_ADVANTAGE_VARIANT:
        return list(V83_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V84_ROLE_DECOMPOSED_ACTOR_VARIANT:
        return list(V84_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V85_ANTISYMMETRIC_PAIRWISE_ACTOR_VARIANT:
        return list(V85_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V86_CONTEXTUAL_ABSOLUTE_CANDIDATE_UTILITY_VARIANT:
        return list(V86_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized in {
        V87_IDENTIFIABLE_CANDIDATE_ADVANTAGE_VARIANT,
        V88_POLICY_CONSISTENT_CANDIDATE_ADVANTAGE_VARIANT,
    }:
        return list(V87_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V89_ADJACENT_COMA_CANDIDATE_Q_VARIANT:
        return list(V89_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V90_ADJACENT_BASELINE_CANDIDATE_ADVANTAGE_VARIANT:
        return list(V90_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V91_MINIMAL_JOINT_DUELING_VARIANT:
        return list(V91_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V92_UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANT:
        return list(V92_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized == V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT:
        return list(V97R_CLEAN_TRAIN_METRIC_FIELDS)
    if normalized in ACTOR_DECISION_EVENT_VARIANTS:
        return list(V93_CLEAN_TRAIN_METRIC_FIELDS)
    return list(TRAIN_METRIC_FIELDS)


def _uses_clean_actor_decision_event_mask(
    candidate_structure_variant: str,
) -> bool:
    if str(candidate_structure_variant).strip().lower() in {
        V107_VARIANT, V108_VARIANT, V109_VARIANT, V110_VARIANT, V111_VARIANT,
        V112_VARIANT, V113_VARIANT, V115_VARIANT,
    }:
        return True
    semantics = resolve_v105_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.clean_actor_decision_event_mask
    semantics = resolve_v104_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.clean_actor_decision_event_mask
    semantics = resolve_v103_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.clean_actor_decision_event_mask
    semantics = resolve_v102_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.clean_actor_decision_event_mask
    semantics = resolve_v100_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.clean_actor_decision_event_mask
    semantics = resolve_v99_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.clean_actor_decision_event_mask
    semantics = resolve_v98_training_semantics(candidate_structure_variant)
    if semantics is not None:
        return semantics.clean_actor_decision_event_mask
    return str(candidate_structure_variant).strip().lower() in {
        V83_EXECUTED_JOINT_ACTION_ADVANTAGE_VARIANT,
        V84_ROLE_DECOMPOSED_ACTOR_VARIANT,
        V85_ANTISYMMETRIC_PAIRWISE_ACTOR_VARIANT,
        V86_CONTEXTUAL_ABSOLUTE_CANDIDATE_UTILITY_VARIANT,
        V87_IDENTIFIABLE_CANDIDATE_ADVANTAGE_VARIANT,
        V88_POLICY_CONSISTENT_CANDIDATE_ADVANTAGE_VARIANT,
        V89_ADJACENT_COMA_CANDIDATE_Q_VARIANT,
        V90_ADJACENT_BASELINE_CANDIDATE_ADVANTAGE_VARIANT,
        V91_MINIMAL_JOINT_DUELING_VARIANT,
        V92_UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANT,
        V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT,
        V94_EVENT_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
        V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
        V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
        V107_VARIANT,
        V108_VARIANT,
        V109_VARIANT,
        V110_VARIANT,
        V111_VARIANT,
        V112_VARIANT, V113_VARIANT, V115_VARIANT,
    }

CANDIDATE_SET_SUMMARY_SCALE_FLOAT_FIELDS = [
    "candidate_set_summary_mean",
    "candidate_set_summary_std",
    "candidate_set_summary_min",
    "candidate_set_summary_max",
    "candidate_set_summary_l1_norm_mean",
    "candidate_set_summary_l2_norm_mean",
    "candidate_set_summary_absmax",
    "candidate_set_summary_zero_ratio",
]
CANDIDATE_SET_SUMMARY_SCALE_COUNT_FIELDS = [
    "candidate_set_summary_nan_count",
    "candidate_set_summary_inf_count",
]
CRITIC_INPUT_SCALE_FLOAT_FIELDS = [
    "critic_input_mean",
    "critic_input_std",
    "critic_input_min",
    "critic_input_max",
    "critic_input_l1_norm_mean",
    "critic_input_l2_norm_mean",
    "critic_input_absmax",
]
CRITIC_INPUT_SCALE_COUNT_FIELDS = [
    "critic_input_nan_count",
    "critic_input_inf_count",
]
WAIT_TOTAL_SCALE_FLOAT_FIELDS = [
    "critic_wait_total_clip_value",
    "critic_wait_total_scale_value",
    "wait_total_raw_max",
    "wait_total_raw_mean",
    "wait_total_raw_std",
    "wait_total_raw_l2_norm",
    "wait_total_raw_absmax",
    "wait_total_critic_scaled_max",
    "wait_total_critic_scaled_mean",
    "wait_total_critic_scaled_std",
    "wait_total_critic_scaled_l2_norm",
    "wait_total_critic_scaled_absmax",
    "clip_hit_ratio",
]
WAIT_TOTAL_SCALE_COUNT_FIELDS = [
    "clip_hit_count",
    "wait_total_nan_count",
    "wait_total_inf_count",
    "critic_wait_total_transform_warning_count",
]
CRITIC_STATE_SCALE_FLOAT_FIELDS = [
    "critic_state_scale_sim_time_raw_min",
    "critic_state_scale_sim_time_raw_max",
    "critic_state_scale_sim_time_raw_mean",
    "critic_state_scale_sim_time_raw_std",
    "critic_state_scale_sim_time_raw_l2_norm",
    "critic_state_scale_sim_time_raw_absmax",
    "critic_state_scale_sim_time_scaled_min",
    "critic_state_scale_sim_time_scaled_max",
    "critic_state_scale_sim_time_scaled_mean",
    "critic_state_scale_sim_time_scaled_std",
    "critic_state_scale_sim_time_scaled_l2_norm",
    "critic_state_scale_sim_time_scaled_absmax",
    "critic_state_scale_stop_total_raw_min",
    "critic_state_scale_stop_total_raw_max",
    "critic_state_scale_stop_total_raw_mean",
    "critic_state_scale_stop_total_raw_std",
    "critic_state_scale_stop_total_raw_l2_norm",
    "critic_state_scale_stop_total_raw_absmax",
    "critic_state_scale_stop_total_scaled_min",
    "critic_state_scale_stop_total_scaled_max",
    "critic_state_scale_stop_total_scaled_mean",
    "critic_state_scale_stop_total_scaled_std",
    "critic_state_scale_stop_total_scaled_l2_norm",
    "critic_state_scale_stop_total_scaled_absmax",
    "critic_state_scale_wait_total_raw_min",
    "critic_state_scale_wait_total_raw_max",
    "critic_state_scale_wait_total_raw_mean",
    "critic_state_scale_wait_total_raw_std",
    "critic_state_scale_wait_total_raw_l2_norm",
    "critic_state_scale_wait_total_raw_absmax",
    "critic_state_scale_wait_total_scaled_min",
    "critic_state_scale_wait_total_scaled_max",
    "critic_state_scale_wait_total_scaled_mean",
    "critic_state_scale_wait_total_scaled_std",
    "critic_state_scale_wait_total_scaled_l2_norm",
    "critic_state_scale_wait_total_scaled_absmax",
    "critic_state_scale_stop_total_clip_ratio",
    "critic_state_scale_wait_total_clip_ratio",
]
CRITIC_STATE_SCALE_COUNT_FIELDS = [
    "critic_state_scale_clip_hit_count",
]
ACTOR_INPUT_SCALE_FLOAT_FIELDS = [
    "actor_input_mean",
    "actor_input_std",
    "actor_input_min",
    "actor_input_max",
]

ACTOR_UPDATE_SAFETY_FIELDS = [
    "episode",
    "rollout_index",
    "actor_update_safety_profile",
    "late_margin_soft_active",
    "actor_loss_scale_applied",
    "standardize_actor_loss_scale",
    "actor_loss_before_scale",
    "actor_loss_after_scale",
    "high_logit_margin_threshold_effective",
    "unsafe_policy_shift_threshold_effective",
    "rollout_update_safe",
    "actor_update_applied",
    "actor_update_skipped_count",
    "actor_update_executed_count",
    "actor_update_skip_reason_low_valid_rate",
    "actor_update_skip_reason_low_valid_count",
    "actor_update_skip_reason_high_advantage_std",
    "actor_update_skip_reason_high_return_std",
    "actor_update_skip_reason_high_critic_loss",
    "actor_update_skip_reason_high_logit_margin",
    "actor_update_skip_reason_high_logit_delta",
    "actor_update_skip_reason_high_action_change",
    "actor_update_skip_reason_nan_inf",
    "actor_update_skip_reasons",
    *SEMANTIC_UPDATE_GUARD_CSV_FIELDS,
    "critic_update_continued_count",
    "unsafe_policy_shift",
    "mean_abs_logit_delta",
    "top1_action_change_rate",
    "critic_loss",
    "advantage_std",
    "return_std",
    *PURE_MARGIN_ROUTE_SAFETY_FIELDS,
]

LOGIT_TRUST_REGION_UPDATE_TRACE_FIELDS = [
    "run_id",
    "group",
    "seed",
    "episode",
    "update_index",
    "attempt_index",
    "attempt_scale",
    "trust_region_enabled",
    "trust_region_pass",
    "trust_region_rejected",
    "trust_region_retry_count",
    "trust_region_final_action",
    "skip_reason",
    "actor_update_executed",
    "actor_update_skipped",
    "unsafe_policy_shift",
    *LOGIT_TRUST_REGION_MOVEMENT_FIELDS,
    "actor_loss_before_scale",
    "actor_loss_after_scale",
    "actor_grad_norm",
    "actor_param_delta_norm",
    "actor_param_rollback_count",
    "advantage_mean",
    "advantage_std",
    "advantage_abs_mean",
    "advantage_abs_p95",
    "advantage_abs_p99",
    "critic_loss",
    "td_error_abs_p95",
    "td_error_abs_p99",
    "mean_selected_candidate_prob",
    "mean_top1_top2_margin",
    "mean_selected_vs_best_topk_quality_gap",
    "selected_is_topk_quality_best_rate",
    "top1_is_topk_quality_best_rate",
    "high_queue_ignored_rate",
    "starvation_risk_action_rate",
]

SOFT_TRUST_REGION_MODES = (
    DEFAULT_SOFT_TRUST_REGION_MODE,
    TRAFFIC_AWARE_SOFT_TRUST_REGION_MODE,
    TRAFFIC_AWARE_BOUNDED_SOFT_TRUST_REGION_MODE,
)
DEFAULT_SOFT_THRESHOLD_PROFILE = "custom"

SOFT_TRUST_REGION_UPDATE_TRACE_FIELDS = [
    "run_id",
    "group",
    "seed",
    "episode",
    "update_index",
    "soft_trust_region_enabled",
    "soft_trust_region_mode",
    "threshold_profile",
    "attempt_index",
    "attempt_alpha",
    "initial_update_pass",
    "interpolation_attempted",
    "interpolated_update_pass",
    "rescued_by_interpolation",
    "soft_trust_region_rejected",
    "final_action",
    "skip_reason",
    "actor_update_executed",
    "actor_update_skipped",
    "committed_unsafe_policy_shift",
    "would_be_unsafe_rejected",
    *TRAFFIC_AWARE_TRUST_REGION_FIELDS,
    *LOGIT_TRUST_REGION_MOVEMENT_FIELDS,
    *SOFT_TRUST_REGION_REFERENCE_FIELDS,
    "actor_loss_before_scale",
    "actor_loss_after_scale",
    "actor_grad_norm",
    "actor_param_delta_norm",
    "actor_param_interpolation_alpha",
    "actor_param_rollback_count",
    "optimizer_state_restored",
    "optimizer_state_policy_on_interpolation",
    "advantage_mean",
    "advantage_std",
    "advantage_abs_mean",
    "advantage_abs_p95",
    "advantage_abs_p99",
    "critic_loss",
    "td_error_abs_p95",
    "td_error_abs_p99",
    "mean_selected_candidate_prob",
    "mean_top1_top2_margin",
    "mean_selected_vs_best_topk_quality_gap",
    "selected_is_topk_quality_best_rate",
    "top1_is_topk_quality_best_rate",
    "high_queue_ignored_rate",
    "starvation_risk_action_rate",
    *PURE_MARGIN_ROUTE_TRACE_FIELDS,
]


ACTOR_UPDATE_ACCUMULATOR_FIELDS = [
    "episode",
    "rollout_index",
    "actor_accumulator_enabled",
    "actor_accumulated_rollouts",
    "actor_accumulated_valid_samples",
    "actor_update_from_accumulator",
    "actor_update_low_sample",
    "actor_update_skipped_due_to_zero_valid_samples",
    "actor_updates_per_episode_increment",
    "critic_updates_per_episode_increment",
]

ACCEPTED_UPDATE_BATCH_SAMPLE_FIELDS = [
    "episode",
    "rollout_index",
    "update_index",
    "attempt_index",
    "sample_index",
    "intersection_id",
    "TLS index",
    "current_phase",
    "selected_candidate_idx",
    "selected_candidate",
    "selected_phase_id",
    "executed_candidate",
    "selected_is_current_phase",
    "selected_requires_switch",
    "raw_advantage",
    "transformed_advantage",
    "advantage_sign",
    "rollout_old_logp",
    "current_logp_pre_step",
    "post_proposal_logp",
    "post_commit_logp",
    "current_logp_post_proposal",
    "current_logp_post_commit",
    "sample_weight",
    "valid_sample",
]

ACCEPTED_UPDATE_RUNTIME_TRACE_FIELDS = [
    "episode",
    "rollout_index",
    "update_index",
    "attempt_index",
    "update_lifecycle",
    "bounded_alpha",
    "accepted",
    "skipped_reason",
    "final_action",
    "skip_reason",
    "actor_update_executed",
    "actor_update_skipped",
    "actor_param_interpolation_alpha",
    "valid_sample_count",
    "selected_candidate_idx_sequence",
    "selected_candidate_idx_fingerprint",
    "theta_before_fingerprint",
    "theta_after_Adam_full_proposal_fingerprint",
    "theta_after_bounded_commit_fingerprint",
    "theta_final_runtime_fingerprint",
    "theta_before_hash",
    "theta_after_adam_proposal_hash",
    "theta_after_bounded_commit_hash",
    "theta_final_runtime_hash",
    "proposal_parameter_delta_l2",
    "committed_parameter_delta_l2",
    "final_runtime_parameter_delta_l2",
    "proposal_parameter_delta_norm",
    "committed_parameter_delta_norm",
    "final_runtime_parameter_delta_norm",
    "committed_parameter_delta_is_zero",
    "final_runtime_parameter_delta_is_zero",
    "candidate0_candidate4_gap_before",
    "candidate0_candidate4_gap_post_proposal",
    "candidate0_candidate4_gap_post_commit",
    "candidate0_candidate4_gap_final_runtime",
    "proposal_gap_delta",
    "committed_gap_delta",
    "final_runtime_gap_delta",
    "candidate_query_gap_contribution",
    "movement_key_gap_contribution",
    "movement_value_gap_contribution",
    "logit_head_gap_contribution",
    "rollout_old_logp_mean",
    "current_logp_pre_step_mean",
    "current_logp_post_proposal_mean",
    "current_logp_post_commit_mean",
    "rollout_old_logp_fingerprint",
    "current_logp_pre_step_fingerprint",
    "current_logp_post_proposal_fingerprint",
    "current_logp_post_commit_fingerprint",
]

LOCALIZED_TARGET_GAP_TRACE_FIELDS = [
    "episode",
    "update_index",
    "panel_id",
    "seed",
    "decision",
    "tls_index",
    "current_phase",
    "update_lifecycle",
    "bounded_alpha",
    "candidate0_logit_before",
    "candidate4_logit_before",
    "gap_before",
    "candidate0_logit_post_proposal",
    "candidate4_logit_post_proposal",
    "gap_post_proposal",
    "candidate0_logit_post_commit",
    "candidate4_logit_post_commit",
    "gap_post_commit",
    "candidate0_logit_final_runtime",
    "candidate4_logit_final_runtime",
    "gap_final_runtime",
    "proposal_gap_delta",
    "committed_gap_delta",
    "final_runtime_gap_delta",
    "top1_before",
    "top1_post_proposal",
    "top1_post_commit",
    "top1_final_runtime",
    "rng_before_hash",
    "rng_after_hash",
    "rng_unchanged",
    "actor_state_before_hash",
    "actor_state_after_hash",
    "actor_state_unchanged_by_diagnostic",
]

LOCALIZED_MODULE_GAP_SHAPLEY_FIELDS = [
    "episode",
    "update_index",
    "panel_id",
    "stage",
    "module",
    "shapley_gap_contribution",
    "endpoint_gap_delta",
    "shapley_sum",
    "efficiency_error",
    "parameter_coverage",
]

ACCEPTED_UPDATE_RUNTIME_COUNTER_FIELDS = [
    "episode",
    "diagnostic_flag_seen",
    "actor_update_hook_enter_count",
    "runtime_accepted_update_count",
    "runtime_trace_row_append_count",
    "batch_sample_row_append_count",
    "localized_target_gap_row_count",
    "localized_module_gap_shapley_row_count",
    "runtime_export_call_count",
    "runtime_export_success",
    "runtime_export_failure_reason",
    "runtime_trace_output_path",
    "batch_sample_output_path",
    "localized_target_gap_output_path",
    "localized_module_gap_shapley_output_path",
    "trace_output_contract",
]

LOCALIZED_TARGET_GAP_PANEL_SPECS = [
    {
        "panel_id": "seed21_dec668",
        "seed": 21,
        "decision": 668,
        "tls_index": 7,
        "current_phase": 0,
        "policy_inputs_path": PROJECT_DIR
        / "_exports/6_14/v69_fresh_same_state_ranking_reproduction_gate_0614/runtime_assets/first_ranking_event/policy_inputs.npz",
        "manifest_path": PROJECT_DIR
        / "_exports/6_14/v69_fresh_same_state_ranking_reproduction_gate_0614/runtime_assets/first_ranking_event/event_manifest.json",
        "environment_fingerprint_path": PROJECT_DIR
        / "_exports/6_14/v69_fresh_same_state_ranking_reproduction_gate_0614/runtime_assets/first_ranking_event/environment_fingerprint.json",
    },
    {
        "panel_id": "seed4_dec488",
        "seed": 4,
        "decision": 488,
        "tls_index": 7,
        "current_phase": 0,
        "policy_inputs_path": PROJECT_DIR
        / "_exports/6_14/v73_unique_state_ranking_divergence_expansion_gate_0614/prefix_contracts/seed4_dec488_c53173b582e991439609/policy_inputs.npz",
        "manifest_path": PROJECT_DIR
        / "_exports/6_14/v73_unique_state_ranking_divergence_expansion_gate_0614/prefix_contracts/seed4_dec488_c53173b582e991439609/manifest.json",
        "environment_fingerprint_path": "",
    },
    {
        "panel_id": "seed7_dec198",
        "seed": 7,
        "decision": 198,
        "tls_index": 7,
        "current_phase": 0,
        "policy_inputs_path": PROJECT_DIR
        / "_exports/6_14/v73_unique_state_ranking_divergence_expansion_gate_0614/prefix_contracts/seed7_dec198_13063bf21cf129b4fc9d/policy_inputs.npz",
        "manifest_path": PROJECT_DIR
        / "_exports/6_14/v73_unique_state_ranking_divergence_expansion_gate_0614/prefix_contracts/seed7_dec198_13063bf21cf129b4fc9d/manifest.json",
        "environment_fingerprint_path": "",
    },
]

DECISION_ACTION_TRACE_FIELDS = [
    "episode",
    "decision_step",
    "intersection_id",
    "requested_action_idx",
    "requested_phase_id",
    "executed_phase_id",
    "executed_action_idx",
    "actor_executed_action_match",
    "requested_executed_phase_match",
]

EVAL_FIELDS = [
    "eval_round",
    "at_train_episode",
    "eval_index",
    "scenario",
    "experiment_label",
    "base_seed",
    "seed",
    "episode_seed",
    "episode_seed_mode",
    "sumo_metric_profile",
    "sumo_seed",
    "sumo_steps_per_decision",
    "dispatch_policy",
    "dispatch_min_hold_decisions",
    "dispatch_safety_block_count",
    "status",
    "stage_m17_eval_success",
    "N",
    "Fs",
    "Fm",
    "Fp",
    "Fc",
    "max_K",
    "max_T",
    "episode_decision_count",
    "transition_count",
    "direct_green_switch_count",
    "transition_phase_available_but_skipped_count",
    "transition_phase_missing_count",
    "transition_guard_applied_count",
    "transition_guard_missing_count",
    "dispatch_success_count",
    "next_observation_valid_count",
    "logits_nan_count",
    "logits_inf_count",
    "mean_reward",
    "reward_profile",
    "mean_logprob",
    "mean_entropy",
    "mean_queue_vehicle_count",
    "libsignal_queue",
    "mean_total_waiting_time_sec",
    "mean_vehicle_time_loss_sec",
    "throughput_vehicle_count",
    *BASELINE_SUMO_EPISODE_FIELDS,
    "arrived_vehicle_count",
    "departed_vehicle_count",
    "starting_teleport_count",
    "ending_teleport_count",
    "collision_vehicle_count",
    "emergency_brake_vehicle_count",
    "sim_begin",
    "sim_end",
    "episode_setup_seconds",
    "rollout_loop_seconds",
    "observation_seconds",
    "model_forward_seconds",
    "action_selection_seconds",
    "action_legality_seconds",
    "dispatch_alignment_diagnostics_seconds",
    "dispatch_seconds",
    "reward_return_seconds",
    "post_update_accounting_seconds",
    "env_close_seconds",
    "metric_parse_seconds",
    "env_seconds",
    "training_update_seconds",
    "total_wall_time_sec",
]
EVAL_ROUND_SUMMARY_FIELDS = [
    "eval_round",
    "at_train_episode",
    "scenario_count",
    "passed_eval_count",
    "failed_eval_count",
    "Fs_values",
    "Fm_values",
    "Fp_values",
    "Fc_values",
    "N_values",
    "max_K_values",
    "max_T_values",
    "mean_reward",
    "min_reward",
    "max_reward",
    "average_travel_time",
    "average_speed",
    "throughput",
    "completion_rate",
    "unfinished_vehicle_count",
    "total_waiting_time",
    "libsignal_queue",
    "mean_queue_vehicle_count",
    "mean_total_waiting_time_sec",
    "mean_vehicle_time_loss_sec",
    "total_decision_count",
    "total_throughput_vehicle_count",
    "total_arrived_vehicle_count",
    "total_departed_vehicle_count",
    "total_starting_teleport_count",
    "total_ending_teleport_count",
    "total_collision_vehicle_count",
    "total_emergency_brake_vehicle_count",
    "total_transition_count",
    "total_direct_green_switch_count",
    "total_transition_phase_available_but_skipped_count",
    "total_transition_phase_missing_count",
    "total_transition_guard_applied_count",
    "total_transition_guard_missing_count",
    "total_wall_time_sec",
    "round_success",
    "best_so_far_mean_reward",
    "is_best_round",
    "is_reward_best",
    "is_traffic_best",
    "traffic_score",
    "traffic_score_valid",
    "traffic_score_invalid_reason",
    "joint_traffic_eligible",
    "joint_traffic_promote",
    "joint_traffic_missing_metrics",
    "joint_traffic_regressed_metrics",
    "joint_traffic_improved_metrics",
    "joint_traffic_selection_basis",
    "traffic_best_checkpoint_saved",
    "reward_best_checkpoint_path",
    "traffic_best_checkpoint_path",
]
SCENARIO_TREND_FIELDS = [
    "scenario",
    "eval_count",
    "passed_eval_count",
    "failed_eval_count",
    "N_values",
    "max_K_values",
    "max_T_values",
    "first_eval_round",
    "latest_eval_round",
    "best_eval_round",
    "first_at_train_episode",
    "latest_at_train_episode",
    "best_at_train_episode",
    "first_mean_reward",
    "latest_mean_reward",
    "best_mean_reward",
    "eval_reward_delta_latest_vs_first",
    "first_mean_queue_vehicle_count",
    "latest_mean_queue_vehicle_count",
    "best_mean_queue_vehicle_count",
    "queue_delta_latest_vs_first",
    "first_mean_total_waiting_time_sec",
    "latest_mean_total_waiting_time_sec",
    "best_mean_total_waiting_time_sec",
    "waiting_time_delta_latest_vs_first",
    "first_mean_vehicle_time_loss_sec",
    "latest_mean_vehicle_time_loss_sec",
    "best_mean_vehicle_time_loss_sec",
    "time_loss_delta_latest_vs_first",
    "total_decision_count",
    "total_throughput_vehicle_count",
    "total_arrived_vehicle_count",
    "total_departed_vehicle_count",
    "total_starting_teleport_count",
    "total_ending_teleport_count",
    "total_collision_vehicle_count",
    "total_emergency_brake_vehicle_count",
    "total_transition_count",
    "total_wall_time_sec",
    "trend_success",
]


def normalize_critic_state_scale_profile(value: str) -> str:
    normalized = str(value or DEFAULT_CRITIC_STATE_SCALE_PROFILE).strip().lower()
    if normalized not in CRITIC_STATE_SCALE_PROFILES:
        supported = ", ".join(CRITIC_STATE_SCALE_PROFILES)
        raise ValueError(
            f"Unsupported critic_state_scale_profile={value!r}. Supported: {supported}."
        )
    return normalized


def normalize_critic_time_feature_profile(value: str) -> str:
    normalized = str(value or DEFAULT_CRITIC_TIME_FEATURE_PROFILE).strip().lower()
    if normalized not in CRITIC_TIME_FEATURE_PROFILES:
        supported = ", ".join(CRITIC_TIME_FEATURE_PROFILES)
        raise ValueError(
            f"Unsupported critic_time_feature_profile={value!r}. Supported: {supported}."
        )
    return normalized


def normalize_critic_total_feature_profile(value: str) -> str:
    normalized = str(value or DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE).strip().lower()
    if normalized not in CRITIC_TOTAL_FEATURE_PROFILES:
        supported = ", ".join(CRITIC_TOTAL_FEATURE_PROFILES)
        raise ValueError(
            f"Unsupported critic_total_feature_profile={value!r}. Supported: {supported}."
        )
    return normalized


def normalize_critic_total_reference(value: Any, *, field_name: str, required: bool) -> float | None:
    parsed = _float_or_none(value)
    if parsed is None:
        if required:
            raise ValueError(f"{field_name} must be positive when critic_total_feature_profile=bounded_log.")
        return None
    if float(parsed) <= 0.0:
        raise ValueError(f"{field_name} must be positive, got {value!r}.")
    return float(parsed)


def normalize_critic_wait_total_transform(value: str) -> str:
    normalized = str(value or DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM).strip().lower()
    if normalized not in CRITIC_WAIT_TOTAL_TRANSFORMS:
        supported = ", ".join(CRITIC_WAIT_TOTAL_TRANSFORMS)
        raise ValueError(
            f"Unsupported critic_wait_total_transform={value!r}. Supported: {supported}."
        )
    return normalized


def normalize_critic_wait_total_clip_value(value: Any) -> float:
    parsed = _float_or_none(value)
    if parsed is None or float(parsed) <= 0.0:
        raise ValueError(
            f"critic_wait_total_clip_value must be positive, got {value!r}."
        )
    return float(parsed)


def normalize_critic_wait_total_scale_value(value: Any) -> float:
    parsed = _float_or_none(value)
    if parsed is None or float(parsed) <= 0.0:
        raise ValueError(
            f"critic_wait_total_scale_value must be positive, got {value!r}."
        )
    return float(parsed)


def validate_formal_rollout_update_contract(
    *,
    train_episodes: int,
    rollout_update_steps: int,
    debug_per_decision_update: bool = False,
) -> int:
    normalized_steps = max(1, int(rollout_update_steps))
    if int(train_episodes) > 5 and normalized_steps < 30 and not bool(debug_per_decision_update):
        raise ValueError(FORMAL_LOW_ROLLOUT_UPDATE_STEPS_ERROR)
    return normalized_steps


def default_r2_component_weights() -> dict[str, float]:
    return {
        "w_local": 1.0,
        "w_progress": 0.2,
        "w_completion": 0.2,
        "w_unfinished": 0.1,
    }


def default_pressure_component_weights() -> dict[str, float]:
    return {
        "w_pressure": 1.0,
        "w_wait": 0.2,
        "w_completion": 0.1,
        "w_spillback": 0.1,
    }


def _normalize_reward_mode(reward_mode: str) -> str:
    normalized_mode = str(reward_mode).strip().lower()
    if normalized_mode not in REWARD_MODES:
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")
    return normalized_mode


def _normalize_reward_profile(reward_profile: str | None) -> str:
    normalized_profile = str(reward_profile or DEFAULT_REWARD_PROFILE).strip().lower()
    if normalized_profile not in REWARD_PROFILES:
        raise ValueError(f"Unsupported reward_profile: {reward_profile!r}")
    return normalized_profile


def _normalize_reward_scale(reward_scale: Any) -> float:
    parsed_scale = _float_or_none(reward_scale)
    if parsed_scale is None:
        raise ValueError(f"Unsupported reward_scale: {reward_scale!r}")
    return float(parsed_scale)


def _normalize_reward_diagnostics_mode(reward_diagnostics_mode: str) -> str:
    normalized_mode = str(reward_diagnostics_mode or DEFAULT_REWARD_DIAGNOSTICS_MODE).strip().lower()
    if normalized_mode not in REWARD_DIAGNOSTICS_MODES:
        raise ValueError(
            f"Unsupported reward_diagnostics_mode: {reward_diagnostics_mode!r}"
        )
    return normalized_mode


def _normalize_diagnostics_accumulator_mode(diagnostics_accumulator_mode: str) -> str:
    normalized_mode = str(
        diagnostics_accumulator_mode or DEFAULT_DIAGNOSTICS_ACCUMULATOR_MODE
    ).strip().lower()
    if normalized_mode not in DIAGNOSTICS_ACCUMULATOR_MODES:
        raise ValueError(
            "Unsupported diagnostics_accumulator_mode: "
            f"{diagnostics_accumulator_mode!r}"
        )
    return normalized_mode


def resolve_reward_experiment_label(*, reward_mode: str, reward_scale: Any) -> str:
    normalized_reward_mode = _normalize_reward_mode(reward_mode)
    normalized_reward_scale = _normalize_reward_scale(reward_scale)
    if normalized_reward_mode == REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT:
        return REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT
    if normalized_reward_mode == REWARD_MODE_LOCAL_WAIT:
        if math.isclose(normalized_reward_scale, 1.0, rel_tol=0.0, abs_tol=1e-9):
            return "R0_local_wait"
        if math.isclose(normalized_reward_scale, 10.0, rel_tol=0.0, abs_tol=1e-9):
            return "R1_scaled_local_wait"
        return f"local_wait_scale_{normalized_reward_scale:g}"
    if normalized_reward_mode == REWARD_MODE_NETWORK_SHAPING:
        return "R2_network_shaping"
    if normalized_reward_mode == REWARD_MODE_UNICORN_QUEUE:
        return REWARD_MODE_UNICORN_QUEUE
    if normalized_reward_mode == REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1:
        return REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1
    if normalized_reward_mode == REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA:
        return REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA
    if normalized_reward_mode == REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2:
        return REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2
    return normalized_reward_mode


def _with_regional_reward_runtime(
    observations: list[dict[str, Any]],
    *,
    lane_metric_snapshot: dict[str, dict[str, Any]] | None = None,
    action_indices: Any | None = None,
) -> list[dict[str, Any]]:
    if action_indices is None:
        action_values = []
    elif hasattr(action_indices, "detach"):
        action_values = np.asarray(action_indices.detach().cpu().numpy()).reshape(-1).tolist()
    else:
        action_values = np.asarray(action_indices).reshape(-1).tolist()
    enriched: list[dict[str, Any]] = []
    for index, observation in enumerate(list(observations or [])):
        row = dict(observation or {})
        if lane_metric_snapshot is not None:
            row["lane_metric_snapshot"] = lane_metric_snapshot
        if index < len(action_values):
            row["selected_action_idx"] = int(action_values[index])
        enriched.append(row)
    return enriched


def _compute_regional_reward_payload(
    *,
    reward_mode: str,
    before_observations: list[dict[str, Any]],
    after_observations: list[dict[str, Any]],
) -> dict[str, Any]:
    normalized_reward_mode = _normalize_reward_mode(reward_mode)
    if normalized_reward_mode == REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2:
        return compute_regional_pressure_efficiency_v2_reward(
            before_observations=before_observations,
            after_observations=after_observations,
        )
    return compute_regional_pressure_efficiency_reward(
        before_observations=before_observations,
        after_observations=after_observations,
    )


def _normalize_r2_component_weights(
    r2_component_weights: dict[str, Any] | None,
) -> dict[str, float]:
    defaults = default_r2_component_weights()
    if not r2_component_weights:
        return defaults
    normalized_weights: dict[str, float] = {}
    for key, default_value in defaults.items():
        parsed_value = _float_or_none(r2_component_weights.get(key, default_value))
        normalized_weights[key] = (
            float(default_value) if parsed_value is None else float(parsed_value)
        )
    return normalized_weights


def _normalize_pressure_component_weights(
    pressure_component_weights: dict[str, Any] | None,
) -> dict[str, float]:
    defaults = default_pressure_component_weights()
    if not pressure_component_weights:
        return defaults
    normalized_weights: dict[str, float] = {}
    for key, default_value in defaults.items():
        parsed_value = _float_or_none(pressure_component_weights.get(key, default_value))
        normalized_weights[key] = (
            float(default_value) if parsed_value is None else float(parsed_value)
        )
    return normalized_weights


def _build_reward_component_status(*, available: bool, reason: str = "") -> dict[str, Any]:
    if available:
        return {"available": True}
    return {"available": False, "reason": str(reason)}


def compute_step_reward_signal(
    *,
    reward_mode: str,
    reward_scale: Any,
    local_wait_deltas: Any,
    network_state_before: dict[str, Any] | None,
    network_state_after: dict[str, Any] | None,
    decision_step_counter: dict[str, Any] | None,
    episode_counter_before: dict[str, Any] | None,
    episode_counter_after: dict[str, Any] | None,
    r2_component_weights: dict[str, Any] | None,
    sumo_default_diff_wait_deltas: Any | None = None,
    pressure_before_values: Any | None = None,
    pressure_after_values: Any | None = None,
    pressure_component_weights: dict[str, Any] | None = None,
    unicorn_in_queue_values: Any | None = None,
    unicorn_out_queue_values: Any | None = None,
    unicorn_total_queue_values: Any | None = None,
    missing_outgoing_lane_counts: Any | None = None,
    downstream_efficiency_reward: dict[str, Any] | None = None,
    regional_reward: dict[str, Any] | None = None,
    highq_keep_guard: dict[str, Any] | None = None,
    highq_release_alignment: dict[str, Any] | None = None,
    reward_profile: str = DEFAULT_REWARD_PROFILE,
    reward_diagnostics_mode: str = DEFAULT_REWARD_DIAGNOSTICS_MODE,
) -> dict[str, Any]:
    normalized_reward_mode = _normalize_reward_mode(reward_mode)
    normalized_reward_profile = _normalize_reward_profile(reward_profile)
    normalized_reward_scale = _normalize_reward_scale(reward_scale)
    normalized_reward_diagnostics_mode = _normalize_reward_diagnostics_mode(
        reward_diagnostics_mode
    )
    normalized_weights = _normalize_r2_component_weights(r2_component_weights)
    normalized_pressure_weights = _normalize_pressure_component_weights(
        pressure_component_weights
    )
    reward_experiment_label = resolve_reward_experiment_label(
        reward_mode=normalized_reward_mode,
        reward_scale=normalized_reward_scale,
    )
    raw_local_wait_array = np.asarray(local_wait_deltas, dtype=np.float32).reshape(-1)
    scaled_local_wait_array = np.asarray(
        raw_local_wait_array * normalized_reward_scale,
        dtype=np.float32,
    )
    sumo_default_wait_array = np.asarray(
        [] if sumo_default_diff_wait_deltas is None else sumo_default_diff_wait_deltas,
        dtype=np.float32,
    ).reshape(-1)
    pressure_before_array = np.asarray(
        [] if pressure_before_values is None else pressure_before_values,
        dtype=np.float32,
    ).reshape(-1)
    pressure_after_array = np.asarray(
        [] if pressure_after_values is None else pressure_after_values,
        dtype=np.float32,
    ).reshape(-1)
    unicorn_in_queue_array = np.asarray(
        [] if unicorn_in_queue_values is None else unicorn_in_queue_values,
        dtype=np.float32,
    ).reshape(-1)
    unicorn_out_queue_array = np.asarray(
        [] if unicorn_out_queue_values is None else unicorn_out_queue_values,
        dtype=np.float32,
    ).reshape(-1)
    unicorn_total_queue_array = np.asarray(
        [] if unicorn_total_queue_values is None else unicorn_total_queue_values,
        dtype=np.float32,
    ).reshape(-1)
    missing_outgoing_lane_count_array = np.asarray(
        [] if missing_outgoing_lane_counts is None else missing_outgoing_lane_counts,
        dtype=np.float32,
    ).reshape(-1)
    downstream_efficiency_payload = dict(downstream_efficiency_reward or {})
    downstream_efficiency_reward_array = np.asarray(
        downstream_efficiency_payload.get("reward_values", []),
        dtype=np.float32,
    ).reshape(-1)
    downstream_efficiency_local_signal_array = np.asarray(
        downstream_efficiency_payload.get("local_signal_values", []),
        dtype=np.float32,
    ).reshape(-1)
    downstream_efficiency_network_array = np.asarray(
        downstream_efficiency_payload.get("network_improvement_values", []),
        dtype=np.float32,
    ).reshape(-1)
    downstream_efficiency_completion_array = np.asarray(
        downstream_efficiency_payload.get("completion_signal_values", []),
        dtype=np.float32,
    ).reshape(-1)
    downstream_efficiency_cost_before_array = np.asarray(
        downstream_efficiency_payload.get("local_cost_before_values", []),
        dtype=np.float32,
    ).reshape(-1)
    downstream_efficiency_cost_after_array = np.asarray(
        downstream_efficiency_payload.get("local_cost_after_values", []),
        dtype=np.float32,
    ).reshape(-1)
    downstream_efficiency_improvement_array = np.asarray(
        downstream_efficiency_payload.get("local_improvement_values", []),
        dtype=np.float32,
    ).reshape(-1)
    regional_payload = dict(regional_reward or {})
    regional_reward_array = np.asarray(regional_payload.get("reward_values", []), dtype=np.float32).reshape(-1)
    regional_cost_before_array = np.asarray(regional_payload.get("regional_cost_before_values", []), dtype=np.float32).reshape(-1)
    regional_cost_after_array = np.asarray(regional_payload.get("regional_cost_after_values", []), dtype=np.float32).reshape(-1)
    regional_cost_delta_array = np.asarray(regional_payload.get("regional_cost_delta_values", []), dtype=np.float32).reshape(-1)
    regional_local_cost_before_array = np.asarray(regional_payload.get("local_cost_before_values", []), dtype=np.float32).reshape(-1)
    regional_local_cost_after_array = np.asarray(regional_payload.get("local_cost_after_values", []), dtype=np.float32).reshape(-1)
    regional_neighbor_cost_before_array = np.asarray(regional_payload.get("neighbor_cost_before_values", []), dtype=np.float32).reshape(-1)
    regional_neighbor_cost_after_array = np.asarray(regional_payload.get("neighbor_cost_after_values", []), dtype=np.float32).reshape(-1)
    regional_local_pressure_before_array = np.asarray(regional_payload.get("local_pressure_before_values", []), dtype=np.float32).reshape(-1)
    regional_local_pressure_after_array = np.asarray(regional_payload.get("local_pressure_after_values", []), dtype=np.float32).reshape(-1)
    regional_local_efficiency_before_array = np.asarray(regional_payload.get("local_efficiency_before_values", []), dtype=np.float32).reshape(-1)
    regional_local_efficiency_after_array = np.asarray(regional_payload.get("local_efficiency_after_values", []), dtype=np.float32).reshape(-1)
    regional_downstream_pressure_before_array = np.asarray(regional_payload.get("downstream_pressure_before_values", []), dtype=np.float32).reshape(-1)
    regional_downstream_pressure_after_array = np.asarray(regional_payload.get("downstream_pressure_after_values", []), dtype=np.float32).reshape(-1)
    regional_missing_downstream_array = np.asarray(regional_payload.get("missing_downstream_relation_count_values", []), dtype=np.float32).reshape(-1)
    regional_reward_delta_scale_array = np.asarray(regional_payload.get("reward_delta_scale_values", []), dtype=np.float32).reshape(-1)
    regional_delta_improvement_array = np.asarray(regional_payload.get("delta_improvement_values", []), dtype=np.float32).reshape(-1)
    regional_excess_post_cost_penalty_array = np.asarray(regional_payload.get("excess_post_cost_penalty_values", []), dtype=np.float32).reshape(-1)
    regional_effective_release_guard_array = np.asarray(regional_payload.get("effective_release_guard_values", []), dtype=np.float32).reshape(-1)
    regional_served_demand_share_array = np.asarray(regional_payload.get("served_demand_share_values", []), dtype=np.float32).reshape(-1)
    regional_served_blocked_demand_ratio_array = np.asarray(regional_payload.get("served_blocked_demand_ratio_values", []), dtype=np.float32).reshape(-1)
    regional_demand_gate_array = np.asarray(regional_payload.get("demand_gate_values", []), dtype=np.float32).reshape(-1)
    regional_pressure_gate_array = np.asarray(regional_payload.get("pressure_gate_values", []), dtype=np.float32).reshape(-1)
    regional_delta_scale_array = np.asarray(regional_payload.get("delta_scale_values", []), dtype=np.float32).reshape(-1)
    regional_cost_scale_array = np.asarray(regional_payload.get("cost_scale_values", []), dtype=np.float32).reshape(-1)
    regional_safe_cost_threshold_array = np.asarray(regional_payload.get("safe_cost_threshold_values", []), dtype=np.float32).reshape(-1)
    regional_reward_nan_count_array = np.asarray(regional_payload.get("reward_nan_count_values", []), dtype=np.float32).reshape(-1)
    regional_reward_inf_count_array = np.asarray(regional_payload.get("reward_inf_count_values", []), dtype=np.float32).reshape(-1)
    highq_keep_guard_payload = dict(highq_keep_guard or {})
    highq_keep_guard_array = np.asarray(
        highq_keep_guard_payload.get("guard_values", []),
        dtype=np.float32,
    ).reshape(-1)
    highq_keep_guard_trigger_array = np.asarray(
        highq_keep_guard_payload.get("trigger_flags", []),
        dtype=np.float32,
    ).reshape(-1)
    highq_keep_guard_queue_array = np.asarray(
        highq_keep_guard_payload.get("queue_values", []),
        dtype=np.float32,
    ).reshape(-1)
    highq_release_alignment_payload = dict(highq_release_alignment or {})
    highq_release_alignment_array = np.asarray(highq_release_alignment_payload.get("guard_values", []), dtype=np.float32).reshape(-1)
    highq_release_alignment_trigger_array = np.asarray(highq_release_alignment_payload.get("trigger_flags", []), dtype=np.float32).reshape(-1)
    highq_release_alignment_queue_array = np.asarray(highq_release_alignment_payload.get("queue_values", []), dtype=np.float32).reshape(-1)
    highq_release_alignment_gap_array = np.asarray(highq_release_alignment_payload.get("gap_values", []), dtype=np.float32).reshape(-1)
    component_samples: dict[str, np.ndarray] = {
        field: np.asarray([], dtype=np.float32) for field in ALL_REWARD_COMPONENT_FIELDS
    }
    component_availability = {
        field: False for field in ALL_REWARD_COMPONENT_FIELDS
    }
    component_reasons: dict[str, str] = {}
    component_status: dict[str, dict[str, Any]] = {}

    def _mark_component(
        field_name: str,
        *,
        available: bool,
        samples: Any | None = None,
        reason: str = "",
    ) -> None:
        component_availability[field_name] = bool(available)
        if available and samples is not None:
            component_samples[field_name] = np.asarray(
                samples, dtype=np.float32
            ).reshape(-1)
            component_reasons.pop(field_name, None)
        else:
            component_samples[field_name] = np.asarray([], dtype=np.float32)
            component_reasons[field_name] = str(reason)
        status_key = R2_COMPONENT_STATUS_KEYS.get(field_name, field_name)
        component_status[status_key] = _build_reward_component_status(
            available=available,
            reason=reason,
        )

    def _validate_component_array(
        array: np.ndarray,
        *,
        name: str,
    ) -> tuple[bool, str]:
        if array.size == 0:
            return False, f"{name}_unavailable"
        if array.shape != raw_local_wait_array.shape:
            return False, f"{name}_shape_mismatch"
        if not np.all(np.isfinite(array)):
            return False, f"{name}_nonfinite"
        return True, ""

    local_wait_available, local_wait_reason = _validate_component_array(
        raw_local_wait_array,
        name="local_wait_delta",
    )
    if local_wait_available:
        _mark_component(
            "local_wait_component",
            available=True,
            samples=raw_local_wait_array,
        )
    else:
        _mark_component(
            "local_wait_component",
            available=False,
            reason=local_wait_reason,
        )

    scaled_local_wait_available, scaled_local_wait_reason = _validate_component_array(
        scaled_local_wait_array,
        name="scaled_local_wait",
    )
    if scaled_local_wait_available:
        _mark_component(
            "scaled_local_wait_component",
            available=True,
            samples=scaled_local_wait_array,
        )
    else:
        _mark_component(
            "scaled_local_wait_component",
            available=False,
            reason=scaled_local_wait_reason,
        )

    sumo_default_available, sumo_default_reason = _validate_component_array(
        sumo_default_wait_array,
        name="sumo_default_diff_wait",
    )
    if sumo_default_available:
        _mark_component(
            "sumo_default_diff_wait_component",
            available=True,
            samples=sumo_default_wait_array,
        )
    else:
        _mark_component(
            "sumo_default_diff_wait_component",
            available=False,
            reason=sumo_default_reason,
        )

    local_component_values = np.asarray(
        normalized_weights["w_local"] * raw_local_wait_array,
        dtype=np.float32,
    )
    local_component_available = bool(
        local_component_values.size > 0 and np.all(np.isfinite(local_component_values))
    )
    if local_component_available:
        r2_reward_values = local_component_values.copy()
        _mark_component(
            "r2_local_component",
            available=True,
            samples=local_component_values,
        )
    else:
        r2_reward_values = np.zeros_like(raw_local_wait_array, dtype=np.float32)
        _mark_component(
            "r2_local_component",
            available=False,
            reason="local_wait_delta_unavailable",
        )

    before_active = _float_or_none((network_state_before or {}).get("active_vehicle_count"))
    before_halting = _float_or_none(
        (network_state_before or {}).get("halting_vehicle_count")
    )
    after_active = _float_or_none((network_state_after or {}).get("active_vehicle_count"))
    after_halting = _float_or_none((network_state_after or {}).get("halting_vehicle_count"))
    shared_component_shape = raw_local_wait_array.shape

    shared_progress_reason = ""
    shared_progress_value = 0.0
    if (
        before_active is None
        or before_halting is None
        or after_active is None
        or after_halting is None
    ):
        shared_progress_reason = "network_state_unavailable"
        _mark_component(
            "r2_network_progress_component",
            available=False,
            reason=shared_progress_reason,
        )
    elif before_active <= 0.0:
        shared_progress_reason = "active_vehicle_count_nonpositive"
        _mark_component(
            "r2_network_progress_component",
            available=False,
            reason=shared_progress_reason,
        )
    else:
        before_halting_ratio = before_halting / before_active
        after_halting_ratio = after_halting / after_active if after_active > 0.0 else 0.0
        shared_progress_value = normalized_weights["w_progress"] * (
            before_halting_ratio - after_halting_ratio
        )
        shared_progress_array = np.full(
            shared_component_shape,
            shared_progress_value,
            dtype=np.float32,
        )
        r2_reward_values = r2_reward_values + shared_progress_array
        _mark_component(
            "r2_network_progress_component",
            available=True,
            samples=shared_progress_array,
        )

    completion_delta = None
    completion_reason = ""
    completion_value = 0.0
    if before_active is None or before_active <= 0.0:
        completion_reason = shared_progress_reason or "active_vehicle_count_nonpositive"
        _mark_component(
            "r2_completion_component",
            available=False,
            reason=completion_reason,
        )
    else:
        arrived_before = _float_or_none(
            (episode_counter_before or {}).get("arrived_vehicle_count")
        )
        arrived_after = _float_or_none(
            (episode_counter_after or {}).get("arrived_vehicle_count")
        )
        if arrived_before is not None and arrived_after is not None:
            completion_delta = arrived_after - arrived_before
        else:
            completion_delta = _float_or_none(
                (decision_step_counter or {}).get("arrived_vehicle_count")
            )
        if completion_delta is None:
            completion_reason = "completion_counter_unavailable"
            _mark_component(
                "r2_completion_component",
                available=False,
                reason=completion_reason,
            )
        else:
            completion_value = normalized_weights["w_completion"] * (
                float(completion_delta) / before_active
            )
            completion_array = np.full(
                shared_component_shape,
                completion_value,
                dtype=np.float32,
            )
            r2_reward_values = r2_reward_values + completion_array
            _mark_component(
                "r2_completion_component",
                available=True,
                samples=completion_array,
            )

    unfinished_reason = ""
    unfinished_value = 0.0
    if before_active is None or after_active is None:
        unfinished_reason = "network_state_unavailable"
        _mark_component(
            "r2_unfinished_component",
            available=False,
            reason=unfinished_reason,
        )
    elif before_active <= 0.0:
        unfinished_reason = "active_vehicle_count_nonpositive"
        _mark_component(
            "r2_unfinished_component",
            available=False,
            reason=unfinished_reason,
        )
    else:
        unfinished_value = -normalized_weights["w_unfinished"] * (
            max(after_active, 0.0) / before_active
        )
        unfinished_array = np.full(
            shared_component_shape,
            unfinished_value,
            dtype=np.float32,
        )
        r2_reward_values = r2_reward_values + unfinished_array
        _mark_component(
            "r2_unfinished_component",
            available=True,
            samples=unfinished_array,
        )

    _mark_component(
        "r2_total_reward",
        available=bool(r2_reward_values.size > 0 and np.all(np.isfinite(r2_reward_values))),
        samples=r2_reward_values,
        reason="r2_total_nonfinite",
    )

    pressure_after_available, pressure_after_reason = _validate_component_array(
        pressure_after_array,
        name="pressure_after",
    )
    if pressure_after_available:
        _mark_component(
            "pressure_abs_component",
            available=True,
            samples=-pressure_after_array,
        )
    else:
        _mark_component(
            "pressure_abs_component",
            available=False,
            reason=pressure_after_reason,
        )

    pressure_before_available, pressure_before_reason = _validate_component_array(
        pressure_before_array,
        name="pressure_before",
    )
    pressure_delta_available = False
    pressure_delta_reason = ""
    pressure_delta_array = np.asarray([], dtype=np.float32)
    if pressure_before_available and pressure_after_available:
        pressure_delta_array = np.asarray(
            pressure_before_array - pressure_after_array,
            dtype=np.float32,
        )
        pressure_delta_available = bool(
            pressure_delta_array.size > 0 and np.all(np.isfinite(pressure_delta_array))
        )
        pressure_delta_reason = (
            ""
            if pressure_delta_available
            else "pressure_delta_nonfinite"
        )
    else:
        pressure_delta_reason = (
            pressure_before_reason if not pressure_before_available else pressure_after_reason
        )
    if pressure_delta_available:
        _mark_component(
            "pressure_delta_component",
            available=True,
            samples=pressure_delta_array,
        )
    else:
        _mark_component(
            "pressure_delta_component",
            available=False,
            reason=pressure_delta_reason,
        )

    pressure_enhanced_pressure_array = np.asarray([], dtype=np.float32)
    if pressure_delta_available:
        pressure_enhanced_pressure_array = np.asarray(
            normalized_pressure_weights["w_pressure"] * pressure_delta_array,
            dtype=np.float32,
        )
        _mark_component(
            "pressure_enhanced_pressure_component",
            available=True,
            samples=pressure_enhanced_pressure_array,
        )
    else:
        _mark_component(
            "pressure_enhanced_pressure_component",
            available=False,
            reason=pressure_delta_reason,
        )

    pressure_enhanced_wait_array = np.asarray(
        normalized_pressure_weights["w_wait"] * raw_local_wait_array,
        dtype=np.float32,
    )
    if local_wait_available:
        _mark_component(
            "pressure_enhanced_wait_component",
            available=True,
            samples=pressure_enhanced_wait_array,
        )
    else:
        _mark_component(
            "pressure_enhanced_wait_component",
            available=False,
            reason=local_wait_reason,
        )

    pressure_enhanced_completion_array = np.asarray([], dtype=np.float32)
    if completion_delta is None or before_active is None or before_active <= 0.0:
        _mark_component(
            "pressure_enhanced_completion_component",
            available=False,
            reason=completion_reason or "completion_counter_unavailable",
        )
    else:
        pressure_enhanced_completion_value = normalized_pressure_weights["w_completion"] * (
            float(completion_delta) / before_active
        )
        pressure_enhanced_completion_array = np.full(
            shared_component_shape,
            pressure_enhanced_completion_value,
            dtype=np.float32,
        )
        _mark_component(
            "pressure_enhanced_completion_component",
            available=True,
            samples=pressure_enhanced_completion_array,
        )

    pressure_enhanced_spillback_array = np.asarray([], dtype=np.float32)
    if pressure_after_available:
        pressure_enhanced_spillback_array = np.asarray(
            -normalized_pressure_weights["w_spillback"] * pressure_after_array,
            dtype=np.float32,
        )
        _mark_component(
            "pressure_enhanced_spillback_component",
            available=True,
            samples=pressure_enhanced_spillback_array,
        )
    else:
        _mark_component(
            "pressure_enhanced_spillback_component",
            available=False,
            reason=pressure_after_reason,
        )

    unicorn_in_available, unicorn_in_reason = _validate_component_array(
        unicorn_in_queue_array,
        name="unicorn_in_queue",
    )
    if unicorn_in_available:
        _mark_component(
            "unicorn_in_queue_component",
            available=True,
            samples=-unicorn_in_queue_array,
        )
    else:
        _mark_component(
            "unicorn_in_queue_component",
            available=False,
            reason=unicorn_in_reason,
        )

    unicorn_out_available, unicorn_out_reason = _validate_component_array(
        unicorn_out_queue_array,
        name="unicorn_out_queue",
    )
    if unicorn_out_available:
        _mark_component(
            "unicorn_out_queue_component",
            available=True,
            samples=-unicorn_out_queue_array,
        )
    else:
        _mark_component(
            "unicorn_out_queue_component",
            available=False,
            reason=unicorn_out_reason,
        )

    unicorn_total_available, unicorn_total_reason = _validate_component_array(
        unicorn_total_queue_array,
        name="unicorn_total_queue",
    )
    if unicorn_total_available:
        _mark_component(
            "unicorn_total_queue_component",
            available=True,
            samples=-unicorn_total_queue_array,
        )
    else:
        _mark_component(
            "unicorn_total_queue_component",
            available=False,
            reason=unicorn_total_reason,
        )

    missing_outgoing_available, missing_outgoing_reason = _validate_component_array(
        missing_outgoing_lane_count_array,
        name="missing_outgoing_lane_count",
    )
    if missing_outgoing_available:
        _mark_component(
            "missing_outgoing_lane_count",
            available=True,
            samples=missing_outgoing_lane_count_array,
        )
    else:
        _mark_component(
            "missing_outgoing_lane_count",
            available=False,
            reason=missing_outgoing_reason,
        )

    downstream_efficiency_available, downstream_efficiency_reason = _validate_component_array(
        downstream_efficiency_reward_array,
        name="downstream_efficiency_reward",
    )
    downstream_efficiency_components = (
        ("downstream_efficiency_local_signal_component", downstream_efficiency_local_signal_array, "downstream_efficiency_local_signal"),
        ("downstream_efficiency_network_improvement_component", downstream_efficiency_network_array, "downstream_efficiency_network_improvement"),
        ("downstream_efficiency_completion_component", downstream_efficiency_completion_array, "downstream_efficiency_completion"),
        ("downstream_efficiency_total_reward", downstream_efficiency_reward_array, "downstream_efficiency_total_reward"),
        ("downstream_efficiency_local_cost_before", downstream_efficiency_cost_before_array, "downstream_efficiency_local_cost_before"),
        ("downstream_efficiency_local_cost_after", downstream_efficiency_cost_after_array, "downstream_efficiency_local_cost_after"),
        ("downstream_efficiency_local_improvement", downstream_efficiency_improvement_array, "downstream_efficiency_local_improvement"),
    )
    for field_name, values, component_name in downstream_efficiency_components:
        available, reason = _validate_component_array(values, name=component_name)
        if available:
            _mark_component(field_name, available=True, samples=values)
        else:
            _mark_component(field_name, available=False, reason=reason)

    residual_shape = downstream_efficiency_reward_array.shape
    if residual_shape == (0,):
        residual_shape = raw_local_wait_array.shape
    efficiency_residual_time_loss_array = np.zeros(residual_shape, dtype=np.float32)
    efficiency_residual_release_array = np.zeros(residual_shape, dtype=np.float32)
    efficiency_residual_switch_array = np.zeros(residual_shape, dtype=np.float32)
    efficiency_residual_total_array = np.zeros(residual_shape, dtype=np.float32)
    release_residual_status = "inactive"
    residual_profiles = {
        REWARD_PROFILE_EFFICIENCY_RESIDUAL_V1,
        REWARD_PROFILE_DOWNSTREAM_RELEASE_PRESSURE_V2,
        REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD,
    }
    release_pressure_profiles = {
        REWARD_PROFILE_DOWNSTREAM_RELEASE_PRESSURE_V2,
        REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD,
    }
    residual_active = bool(
        normalized_reward_profile in residual_profiles
        and normalized_reward_mode == REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1
    )
    if (
        normalized_reward_profile in residual_profiles
        and normalized_reward_mode != REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1
    ):
        raise ValueError(
            f"{normalized_reward_profile} requires "
            f"reward_mode={REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1!r}."
        )
    if (
        normalized_reward_profile in {
            REWARD_PROFILE_V48_HIGHQ_RELEASE_ALIGNMENT,
            REWARD_PROFILE_V59_COMPLETION_BALANCED,
        }
        and normalized_reward_mode != REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1
    ):
        raise ValueError(
            f"{normalized_reward_profile} requires "
            f"reward_mode={REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1!r}."
        )
    residual_time_loss_weight = (
        RELEASE_PRESSURE_V2_TIME_LOSS_WEIGHT
        if normalized_reward_profile in release_pressure_profiles
        else EFFICIENCY_RESIDUAL_TIME_LOSS_WEIGHT
    )
    residual_release_weight = (
        RELEASE_PRESSURE_V2_RELEASE_WEIGHT
        if normalized_reward_profile in release_pressure_profiles
        else EFFICIENCY_RESIDUAL_RELEASE_WEIGHT
    )
    residual_total_clip = (
        RELEASE_PRESSURE_V2_TOTAL_CLIP
        if normalized_reward_profile in release_pressure_profiles
        else 0.10
    )
    for field_name in EFFICIENCY_RESIDUAL_COMPONENT_FIELDS:
        _mark_component(field_name, available=False, reason="inactive_reward_profile")
    for field_name in HIGHQ_KEEP_GUARD_COMPONENT_FIELDS:
        _mark_component(field_name, available=False, reason="inactive_reward_profile")
    for field_name in HIGHQ_RELEASE_ALIGNMENT_COMPONENT_FIELDS:
        _mark_component(field_name, available=False, reason="inactive_reward_profile")

    if residual_active:
        if not downstream_efficiency_available:
            raise RuntimeError(
                "efficiency_residual_v1 unavailable: downstream_efficiency_reward_"
                + str(downstream_efficiency_reason)
            )
        time_loss_available, time_loss_reason = _validate_component_array(
            downstream_efficiency_cost_before_array,
            name="efficiency_residual_time_loss_before",
        )
        if time_loss_available:
            time_loss_available, time_loss_reason = _validate_component_array(
                downstream_efficiency_cost_after_array,
                name="efficiency_residual_time_loss_after",
            )
        if not time_loss_available:
            raise RuntimeError(
                "efficiency_residual time_loss component nonfinite or unavailable: "
                + str(time_loss_reason)
            )
        efficiency_residual_time_loss_array = np.asarray(
            residual_time_loss_weight
            * np.clip(
                downstream_efficiency_cost_before_array - downstream_efficiency_cost_after_array,
                -1.0,
                1.0,
            ),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(efficiency_residual_time_loss_array)):
            raise RuntimeError("efficiency_residual time_loss component nonfinite")
        _mark_component(
            "efficiency_residual_time_loss_component",
            available=True,
            samples=efficiency_residual_time_loss_array,
        )

        release_available, release_reason = _validate_component_array(
            downstream_efficiency_improvement_array,
            name="efficiency_residual_release_proxy",
        )
        if release_available:
            efficiency_residual_release_array = np.asarray(
                residual_release_weight
                * np.clip(downstream_efficiency_improvement_array, -1.0, 1.0),
                dtype=np.float32,
            )
            if not np.all(np.isfinite(efficiency_residual_release_array)):
                raise RuntimeError("efficiency_residual release component nonfinite")
            release_residual_status = "available"
            _mark_component(
                "efficiency_residual_release_component",
                available=True,
                samples=efficiency_residual_release_array,
            )
        else:
            release_residual_status = "unavailable"
            _mark_component(
                "efficiency_residual_release_component",
                available=False,
                reason="release_proxy_unavailable",
            )
        _mark_component(
            "efficiency_residual_switch_component",
            available=False,
            reason="switch_proxy_not_used",
        )
        efficiency_residual_total_array = np.asarray(
            np.clip(
                efficiency_residual_time_loss_array + efficiency_residual_release_array,
                -residual_total_clip,
                residual_total_clip,
            ),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(efficiency_residual_total_array)):
            raise RuntimeError("efficiency_residual total component nonfinite")
        _mark_component(
            "efficiency_residual_total_component",
            available=True,
            samples=efficiency_residual_total_array,
        )

    highq_keep_guard_active = bool(
        normalized_reward_profile == REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD
        and normalized_reward_mode == REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1
    )
    if highq_keep_guard_active:
        guard_available, guard_reason = _validate_component_array(
            highq_keep_guard_array,
            name="highq_keep_guard",
        )
        if not guard_available:
            raise RuntimeError(
                "v46 highq keep guard unavailable: " + str(guard_reason)
            )
        trigger_available, _trigger_reason = _validate_component_array(
            highq_keep_guard_trigger_array,
            name="highq_keep_guard_trigger",
        )
        queue_available, _queue_reason = _validate_component_array(
            highq_keep_guard_queue_array,
            name="highq_keep_guard_queue",
        )
        _mark_component(
            "highq_keep_guard_component",
            available=True,
            samples=highq_keep_guard_array,
        )
        _mark_component(
            "highq_keep_guard_trigger_rate",
            available=bool(trigger_available),
            samples=highq_keep_guard_trigger_array if trigger_available else None,
            reason="trigger_flags_unavailable" if not trigger_available else "",
        )
        _mark_component(
            "highq_keep_guard_queue_mean",
            available=bool(queue_available),
            samples=highq_keep_guard_queue_array if queue_available else None,
            reason="queue_values_unavailable" if not queue_available else "",
        )

    highq_release_alignment_active = bool(
        normalized_reward_profile == REWARD_PROFILE_V48_HIGHQ_RELEASE_ALIGNMENT
        and normalized_reward_mode == REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1
    )
    if highq_release_alignment_active:
        alignment_available, alignment_reason = _validate_component_array(highq_release_alignment_array, name="highq_release_alignment")
        if not alignment_available:
            raise RuntimeError("v48 highq release alignment unavailable: " + str(alignment_reason))
        alignment_trigger_available, _ = _validate_component_array(highq_release_alignment_trigger_array, name="highq_release_alignment_trigger")
        alignment_queue_available, _ = _validate_component_array(highq_release_alignment_queue_array, name="highq_release_alignment_queue")
        alignment_gap_available, _ = _validate_component_array(highq_release_alignment_gap_array, name="highq_release_alignment_gap")
        _mark_component("highq_release_alignment_component", available=True, samples=highq_release_alignment_array)
        _mark_component("highq_release_alignment_trigger_rate", available=bool(alignment_trigger_available), samples=highq_release_alignment_trigger_array if alignment_trigger_available else None, reason="trigger_flags_unavailable" if not alignment_trigger_available else "")
        _mark_component("highq_release_alignment_queue_mean", available=bool(alignment_queue_available), samples=highq_release_alignment_queue_array if alignment_queue_available else None, reason="queue_values_unavailable" if not alignment_queue_available else "")
        _mark_component("highq_release_alignment_gap_mean", available=bool(alignment_gap_available), samples=highq_release_alignment_gap_array if alignment_gap_available else None, reason="gap_values_unavailable" if not alignment_gap_available else "")

    regional_available, regional_reason = _validate_component_array(regional_reward_array, name="regional_reward")
    regional_components = (
        ("regional_reward", regional_reward_array, "regional_reward"),
        ("regional_cost_before", regional_cost_before_array, "regional_cost_before"),
        ("regional_cost_after", regional_cost_after_array, "regional_cost_after"),
        ("regional_cost_delta", regional_cost_delta_array, "regional_cost_delta"),
        ("local_cost_before", regional_local_cost_before_array, "local_cost_before"),
        ("local_cost_after", regional_local_cost_after_array, "local_cost_after"),
        ("neighbor_cost_before", regional_neighbor_cost_before_array, "neighbor_cost_before"),
        ("neighbor_cost_after", regional_neighbor_cost_after_array, "neighbor_cost_after"),
        ("local_pressure_before", regional_local_pressure_before_array, "local_pressure_before"),
        ("local_pressure_after", regional_local_pressure_after_array, "local_pressure_after"),
        ("local_efficiency_before", regional_local_efficiency_before_array, "local_efficiency_before"),
        ("local_efficiency_after", regional_local_efficiency_after_array, "local_efficiency_after"),
        ("downstream_pressure_before", regional_downstream_pressure_before_array, "downstream_pressure_before"),
        ("downstream_pressure_after", regional_downstream_pressure_after_array, "downstream_pressure_after"),
        ("missing_downstream_relation_count", regional_missing_downstream_array, "missing_downstream_relation_count"),
        ("reward_delta_scale", regional_reward_delta_scale_array, "reward_delta_scale"),
        ("delta_improvement", regional_delta_improvement_array, "delta_improvement"),
        ("excess_post_cost_penalty", regional_excess_post_cost_penalty_array, "excess_post_cost_penalty"),
        ("effective_release_guard", regional_effective_release_guard_array, "effective_release_guard"),
        ("served_demand_share", regional_served_demand_share_array, "served_demand_share"),
        ("served_blocked_demand_ratio", regional_served_blocked_demand_ratio_array, "served_blocked_demand_ratio"),
        ("demand_gate", regional_demand_gate_array, "demand_gate"),
        ("pressure_gate", regional_pressure_gate_array, "pressure_gate"),
        ("delta_scale", regional_delta_scale_array, "delta_scale"),
        ("cost_scale", regional_cost_scale_array, "cost_scale"),
        ("safe_cost_threshold", regional_safe_cost_threshold_array, "safe_cost_threshold"),
        ("reward_nan_count", regional_reward_nan_count_array, "reward_nan_count"),
        ("reward_inf_count", regional_reward_inf_count_array, "reward_inf_count"),
    )
    for field_name, values, component_name in regional_components:
        available, reason = _validate_component_array(values, name=component_name)
        if available:
            _mark_component(field_name, available=True, samples=values)
        else:
            _mark_component(field_name, available=False, reason=reason)

    if normalized_reward_mode == REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT:
        if not sumo_default_available:
            raise RuntimeError(
                f"sumo_default_diff_wait reward unavailable: {sumo_default_reason}"
            )
        reward_values = sumo_default_wait_array.astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT
    elif normalized_reward_mode == REWARD_MODE_LOCAL_WAIT:
        reward_values = scaled_local_wait_array.astype(np.float32, copy=False)
        reward_signal_name = "scaled_local_wait_delta"
    elif normalized_reward_mode == REWARD_MODE_NETWORK_SHAPING:
        reward_values = r2_reward_values.astype(np.float32, copy=False)
        reward_signal_name = "r2_network_shaping"
    elif normalized_reward_mode == REWARD_MODE_PRESSURE_ABS:
        if not pressure_after_available:
            raise RuntimeError(
                f"pressure_abs reward unavailable: {pressure_after_reason}"
            )
        reward_values = (-pressure_after_array).astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_PRESSURE_ABS
    elif normalized_reward_mode == REWARD_MODE_PRESSURE_DELTA:
        if not pressure_delta_available:
            raise RuntimeError(
                f"pressure_delta reward unavailable: {pressure_delta_reason}"
            )
        reward_values = pressure_delta_array.astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_PRESSURE_DELTA
    elif normalized_reward_mode == REWARD_MODE_PRESSURE_ENHANCED:
        required_fields = (
            "pressure_enhanced_pressure_component",
            "pressure_enhanced_wait_component",
            "pressure_enhanced_spillback_component",
        )
        unavailable_fields = [
            field_name
            for field_name in required_fields
            if not component_availability.get(field_name, False)
        ]
        if unavailable_fields:
            reasons = ",".join(
                component_reasons.get(field_name, "component_unavailable")
                for field_name in unavailable_fields
            )
            raise RuntimeError(
                "pressure_enhanced reward unavailable: "
                + ";".join(unavailable_fields)
                + f" ({reasons})"
            )
        reward_values = (
            pressure_enhanced_pressure_array
            + pressure_enhanced_wait_array
            + pressure_enhanced_spillback_array
        )
        if component_availability.get("pressure_enhanced_completion_component", False):
            reward_values = reward_values + pressure_enhanced_completion_array
        reward_values = reward_values.astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_PRESSURE_ENHANCED
    elif normalized_reward_mode == REWARD_MODE_UNICORN_QUEUE:
        if not unicorn_total_available:
            raise RuntimeError(
                f"unicorn_queue reward unavailable: {unicorn_total_reason}"
            )
        reward_values = (-unicorn_total_queue_array).astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_UNICORN_QUEUE
    elif normalized_reward_mode == REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1:
        if not downstream_efficiency_available:
            raise RuntimeError(
                "downstream_network_efficiency_v1 reward unavailable: "
                + str(downstream_efficiency_reason)
            )
        reward_values = downstream_efficiency_reward_array.astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1
    elif normalized_reward_mode == REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA:
        if not regional_available:
            raise RuntimeError(
                "regional_pressure_efficiency_delta reward unavailable: "
                + str(regional_reason)
        )
        reward_values = regional_reward_array.astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA
    elif normalized_reward_mode == REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2:
        if not regional_available:
            raise RuntimeError(
                "regional_pressure_efficiency_v2 reward unavailable: "
                + str(regional_reason)
            )
        reward_values = regional_reward_array.astype(np.float32, copy=False)
        reward_signal_name = REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2
    else:
        raise ValueError(f"Unhandled reward_mode: {normalized_reward_mode}")

    base_reward_values = reward_values.astype(np.float32, copy=True)
    if residual_active:
        base_abs_mean = (
            float(np.mean(np.abs(base_reward_values)))
            if int(base_reward_values.size) > 0
            else 0.0
        )
        residual_abs_mean = (
            float(np.mean(np.abs(efficiency_residual_total_array)))
            if int(efficiency_residual_total_array.size) > 0
            else 0.0
        )
        if residual_abs_mean > base_abs_mean and base_abs_mean > 0.0:
            residual_scale = float(0.95 * base_abs_mean / max(residual_abs_mean, 1.0e-12))
            efficiency_residual_time_loss_array = (
                efficiency_residual_time_loss_array * residual_scale
            ).astype(np.float32)
            efficiency_residual_release_array = (
                efficiency_residual_release_array * residual_scale
            ).astype(np.float32)
            efficiency_residual_total_array = (
                efficiency_residual_total_array * residual_scale
            ).astype(np.float32)
            _mark_component(
                "efficiency_residual_time_loss_component",
                available=True,
                samples=efficiency_residual_time_loss_array,
            )
            if release_residual_status == "available":
                _mark_component(
                    "efficiency_residual_release_component",
                    available=True,
                    samples=efficiency_residual_release_array,
                )
            _mark_component(
                "efficiency_residual_total_component",
                available=True,
                samples=efficiency_residual_total_array,
            )
        reward_values = (
            base_reward_values + efficiency_residual_total_array
        ).astype(np.float32, copy=False)
    if highq_keep_guard_active:
        reward_values = (
            reward_values.astype(np.float32, copy=False) + highq_keep_guard_array
        ).astype(np.float32, copy=False)
    if highq_release_alignment_active:
        reward_values = (
            reward_values.astype(np.float32, copy=False) + highq_release_alignment_array
        ).astype(np.float32, copy=False)

    diagnostics = {
        "reward_mode": normalized_reward_mode,
        "reward_profile": normalized_reward_profile,
        "reward_diagnostics_mode": normalized_reward_diagnostics_mode,
        "reward_scale": float(normalized_reward_scale),
        "reward_experiment_label": str(reward_experiment_label),
        "reward_signal": str(reward_signal_name),
        "reward_base_component": _mean_scalar(base_reward_values.tolist()),
        "reward_final": _mean_scalar(reward_values.tolist()),
        "base_reward_abs_mean": (
            float(np.mean(np.abs(base_reward_values)))
            if int(base_reward_values.size) > 0
            else 0.0
        ),
        "raw_local_wait_delta_reward": _mean_scalar(raw_local_wait_array.tolist()),
        "scaled_local_wait_reward": _mean_scalar(scaled_local_wait_array.tolist()),
        "r2_component_weights": dict(normalized_weights),
        "pressure_component_weights": dict(normalized_pressure_weights),
        "sumo_default_diff_wait_component": _mean_scalar(
            sumo_default_wait_array.tolist()
        )
        if sumo_default_available
        else 0.0,
        "local_wait_component": _mean_scalar(raw_local_wait_array.tolist()),
        "scaled_local_wait_component": _mean_scalar(scaled_local_wait_array.tolist()),
        "r2_local_component": _mean_scalar(local_component_values.tolist()),
        "r2_network_progress_component": round(float(shared_progress_value), 8),
        "r2_completion_component": round(float(completion_value), 8),
        "r2_unfinished_component": round(float(unfinished_value), 8),
        "r2_total_reward": _mean_scalar(r2_reward_values.tolist()),
        "pressure_abs_component": _mean_scalar((-pressure_after_array).tolist())
        if pressure_after_available
        else 0.0,
        "pressure_delta_component": _mean_scalar(pressure_delta_array.tolist())
        if pressure_delta_available
        else 0.0,
        "pressure_enhanced_pressure_component": _mean_scalar(
            pressure_enhanced_pressure_array.tolist()
        ),
        "pressure_enhanced_wait_component": _mean_scalar(
            pressure_enhanced_wait_array.tolist()
        ),
        "pressure_enhanced_completion_component": _mean_scalar(
            pressure_enhanced_completion_array.tolist()
        ),
        "pressure_enhanced_spillback_component": _mean_scalar(
            pressure_enhanced_spillback_array.tolist()
        ),
        "unicorn_in_queue_component": _mean_scalar(
            (-unicorn_in_queue_array).tolist()
        )
        if unicorn_in_available
        else 0.0,
        "unicorn_out_queue_component": _mean_scalar(
            (-unicorn_out_queue_array).tolist()
        )
        if unicorn_out_available
        else 0.0,
        "unicorn_total_queue_component": _mean_scalar(
            (-unicorn_total_queue_array).tolist()
        )
        if unicorn_total_available
        else 0.0,
        "missing_outgoing_lane_count": _mean_scalar(
            missing_outgoing_lane_count_array.tolist()
        )
        if missing_outgoing_available
        else 0.0,
        "downstream_efficiency_local_signal_component": _mean_scalar(downstream_efficiency_local_signal_array.tolist()),
        "downstream_efficiency_network_improvement_component": _mean_scalar(downstream_efficiency_network_array.tolist()),
        "downstream_efficiency_completion_component": _mean_scalar(downstream_efficiency_completion_array.tolist()),
        "downstream_efficiency_total_reward": _mean_scalar(downstream_efficiency_reward_array.tolist()),
        "downstream_efficiency_local_cost_before": _mean_scalar(downstream_efficiency_cost_before_array.tolist()),
        "downstream_efficiency_local_cost_after": _mean_scalar(downstream_efficiency_cost_after_array.tolist()),
        "downstream_efficiency_local_improvement": _mean_scalar(downstream_efficiency_improvement_array.tolist()),
        "efficiency_residual_time_loss_component": _mean_scalar(
            efficiency_residual_time_loss_array.tolist()
        ),
        "efficiency_residual_release_component": _mean_scalar(
            efficiency_residual_release_array.tolist()
        )
        if release_residual_status == "available"
        else 0.0,
        "efficiency_residual_switch_component": _mean_scalar(
            efficiency_residual_switch_array.tolist()
        ),
        "efficiency_residual_total_component": _mean_scalar(
            efficiency_residual_total_array.tolist()
        ),
        "efficiency_residual_total_abs_mean": (
            float(np.mean(np.abs(efficiency_residual_total_array)))
            if residual_active and int(efficiency_residual_total_array.size) > 0
            else 0.0
        ),
        "residual_active": bool(residual_active),
        "release_residual_status": str(release_residual_status),
        "highq_keep_guard_active": bool(highq_keep_guard_active),
        "highq_keep_guard_component": _mean_scalar(
            highq_keep_guard_array.tolist()
        ),
        "highq_keep_guard_trigger_rate": _mean_scalar(
            highq_keep_guard_trigger_array.tolist()
        ),
        "highq_keep_guard_queue_mean": _mean_scalar(
            highq_keep_guard_queue_array.tolist()
        ),
        "highq_release_alignment_active": bool(highq_release_alignment_active),
        "highq_release_alignment_component": _mean_scalar(highq_release_alignment_array.tolist()),
        "highq_release_alignment_trigger_rate": _mean_scalar(highq_release_alignment_trigger_array.tolist()),
        "highq_release_alignment_queue_mean": _mean_scalar(highq_release_alignment_queue_array.tolist()),
        "highq_release_alignment_gap_mean": _mean_scalar(highq_release_alignment_gap_array.tolist()),
        "regional_reward": _mean_scalar(regional_reward_array.tolist()),
        "regional_cost_before": _mean_scalar(regional_cost_before_array.tolist()),
        "regional_cost_after": _mean_scalar(regional_cost_after_array.tolist()),
        "regional_cost_delta": _mean_scalar(regional_cost_delta_array.tolist()),
        "local_cost_before": _mean_scalar(regional_local_cost_before_array.tolist()),
        "local_cost_after": _mean_scalar(regional_local_cost_after_array.tolist()),
        "neighbor_cost_before": _mean_scalar(regional_neighbor_cost_before_array.tolist()),
        "neighbor_cost_after": _mean_scalar(regional_neighbor_cost_after_array.tolist()),
        "local_pressure_before": _mean_scalar(regional_local_pressure_before_array.tolist()),
        "local_pressure_after": _mean_scalar(regional_local_pressure_after_array.tolist()),
        "local_efficiency_before": _mean_scalar(regional_local_efficiency_before_array.tolist()),
        "local_efficiency_after": _mean_scalar(regional_local_efficiency_after_array.tolist()),
        "downstream_pressure_before": _mean_scalar(regional_downstream_pressure_before_array.tolist()),
        "downstream_pressure_after": _mean_scalar(regional_downstream_pressure_after_array.tolist()),
        "missing_downstream_relation_count": _mean_scalar(regional_missing_downstream_array.tolist()),
        "reward_delta_scale": _mean_scalar(regional_reward_delta_scale_array.tolist()),
        "delta_improvement": _mean_scalar(regional_delta_improvement_array.tolist()),
        "excess_post_cost_penalty": _mean_scalar(regional_excess_post_cost_penalty_array.tolist()),
        "effective_release_guard": _mean_scalar(regional_effective_release_guard_array.tolist()),
        "served_demand_share": _mean_scalar(regional_served_demand_share_array.tolist()),
        "served_blocked_demand_ratio": _mean_scalar(regional_served_blocked_demand_ratio_array.tolist()),
        "demand_gate": _mean_scalar(regional_demand_gate_array.tolist()),
        "pressure_gate": _mean_scalar(regional_pressure_gate_array.tolist()),
        "delta_scale": _mean_scalar(regional_delta_scale_array.tolist()),
        "cost_scale": _mean_scalar(regional_cost_scale_array.tolist()),
        "safe_cost_threshold": _mean_scalar(regional_safe_cost_threshold_array.tolist()),
        "reward_nan_count": _mean_scalar(regional_reward_nan_count_array.tolist()),
        "reward_inf_count": _mean_scalar(regional_reward_inf_count_array.tolist()),
        "component_status": component_status,
    }
    if normalized_reward_diagnostics_mode == "active_only":
        active_component_fields = {
            REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT: {"sumo_default_diff_wait_component"},
            REWARD_MODE_LOCAL_WAIT: {
                "local_wait_component",
                "scaled_local_wait_component",
            },
            REWARD_MODE_NETWORK_SHAPING: {
                "local_wait_component",
                "scaled_local_wait_component",
                "r2_local_component",
                "r2_network_progress_component",
                "r2_completion_component",
                "r2_unfinished_component",
                "r2_total_reward",
            },
            REWARD_MODE_PRESSURE_ABS: {"pressure_abs_component"},
            REWARD_MODE_PRESSURE_DELTA: {"pressure_delta_component"},
            REWARD_MODE_PRESSURE_ENHANCED: {
                "pressure_enhanced_pressure_component",
                "pressure_enhanced_wait_component",
                "pressure_enhanced_completion_component",
                "pressure_enhanced_spillback_component",
            },
            REWARD_MODE_UNICORN_QUEUE: {
                "unicorn_in_queue_component",
                "unicorn_out_queue_component",
                "unicorn_total_queue_component",
                "missing_outgoing_lane_count",
            },
            REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1: {
                "downstream_efficiency_local_signal_component",
                "downstream_efficiency_network_improvement_component",
                "downstream_efficiency_completion_component",
                "downstream_efficiency_total_reward",
                "downstream_efficiency_local_cost_before",
                "downstream_efficiency_local_cost_after",
                "downstream_efficiency_local_improvement",
            },
            REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA: set(REGIONAL_PRESSURE_EFFICIENCY_COMPONENT_FIELDS),
            REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2: set(REGIONAL_PRESSURE_EFFICIENCY_COMPONENT_FIELDS),
        }[normalized_reward_mode]
        if residual_active:
            active_component_fields = set(active_component_fields) | set(
                EFFICIENCY_RESIDUAL_COMPONENT_FIELDS
            )
        if highq_keep_guard_active:
            active_component_fields = set(active_component_fields) | set(
                HIGHQ_KEEP_GUARD_COMPONENT_FIELDS
            )
        if highq_release_alignment_active:
            active_component_fields = set(active_component_fields) | set(
                HIGHQ_RELEASE_ALIGNMENT_COMPONENT_FIELDS
            )
        for field_name in ALL_REWARD_COMPONENT_FIELDS:
            if field_name in active_component_fields:
                continue
            component_samples[field_name] = np.asarray([], dtype=np.float32)
            component_availability[field_name] = False
            component_reasons[field_name] = "inactive_reward_mode"
            status_key = R2_COMPONENT_STATUS_KEYS.get(field_name, field_name)
            component_status[status_key] = _build_reward_component_status(
                available=False,
                reason="inactive_reward_mode",
            )
            diagnostics[field_name] = 0.0
    return {
        "reward_values": reward_values.astype(np.float32, copy=False),
        "diagnostics": diagnostics,
        "component_status": component_status,
        "component_samples": component_samples,
        "component_availability": component_availability,
        "component_reasons": component_reasons,
        "raw_local_wait_delta_values": raw_local_wait_array.astype(
            np.float32,
            copy=False,
        ),
        "scaled_local_wait_reward_values": scaled_local_wait_array.astype(
            np.float32,
            copy=False,
        ),
        "sumo_default_diff_wait_values": sumo_default_wait_array.astype(
            np.float32,
            copy=False,
        ),
        "pressure_before_values": pressure_before_array.astype(
            np.float32,
            copy=False,
        ),
        "pressure_after_values": pressure_after_array.astype(
            np.float32,
            copy=False,
        ),
        "unicorn_in_queue_values": unicorn_in_queue_array.astype(
            np.float32,
            copy=False,
        ),
        "unicorn_out_queue_values": unicorn_out_queue_array.astype(
            np.float32,
            copy=False,
        ),
        "unicorn_total_queue_values": unicorn_total_queue_array.astype(
            np.float32,
            copy=False,
        ),
        "missing_outgoing_lane_count_values": missing_outgoing_lane_count_array.astype(
            np.float32,
            copy=False,
        ),
        "downstream_efficiency_reward_values": downstream_efficiency_reward_array.astype(np.float32, copy=False),
        "downstream_efficiency_local_signal_values": downstream_efficiency_local_signal_array.astype(np.float32, copy=False),
        "downstream_efficiency_network_improvement_values": downstream_efficiency_network_array.astype(np.float32, copy=False),
        "downstream_efficiency_completion_signal_values": downstream_efficiency_completion_array.astype(np.float32, copy=False),
        "highq_release_alignment_values": highq_release_alignment_array.astype(np.float32, copy=False),
        "highq_release_alignment_trigger_values": highq_release_alignment_trigger_array.astype(np.float32, copy=False),
        "highq_release_alignment_queue_values": highq_release_alignment_queue_array.astype(np.float32, copy=False),
        "highq_release_alignment_gap_values": highq_release_alignment_gap_array.astype(np.float32, copy=False),
        "regional_reward_values": regional_reward_array.astype(np.float32, copy=False),
        "regional_cost_before_values": regional_cost_before_array.astype(np.float32, copy=False),
        "regional_cost_after_values": regional_cost_after_array.astype(np.float32, copy=False),
        "regional_cost_delta_values": regional_cost_delta_array.astype(np.float32, copy=False),
        "regional_reward_delta_scale_values": regional_reward_delta_scale_array.astype(np.float32, copy=False),
        "regional_delta_improvement_values": regional_delta_improvement_array.astype(np.float32, copy=False),
        "regional_excess_post_cost_penalty_values": regional_excess_post_cost_penalty_array.astype(np.float32, copy=False),
        "regional_effective_release_guard_values": regional_effective_release_guard_array.astype(np.float32, copy=False),
        "regional_served_demand_share_values": regional_served_demand_share_array.astype(np.float32, copy=False),
        "regional_served_blocked_demand_ratio_values": regional_served_blocked_demand_ratio_array.astype(np.float32, copy=False),
        "regional_demand_gate_values": regional_demand_gate_array.astype(np.float32, copy=False),
        "regional_pressure_gate_values": regional_pressure_gate_array.astype(np.float32, copy=False),
        "regional_delta_scale_values": regional_delta_scale_array.astype(np.float32, copy=False),
        "regional_cost_scale_values": regional_cost_scale_array.astype(np.float32, copy=False),
        "regional_safe_cost_threshold_values": regional_safe_cost_threshold_array.astype(np.float32, copy=False),
        "regional_reward_nan_count_values": regional_reward_nan_count_array.astype(np.float32, copy=False),
        "regional_reward_inf_count_values": regional_reward_inf_count_array.astype(np.float32, copy=False),
    }


def resolve_train_episode_seed(base_seed: int, train_episode: int, *, mode: str = "offset") -> int:
    normalized_mode = str(mode).strip().lower()
    if normalized_mode == "fixed":
        return int(base_seed)
    if normalized_mode != "offset":
        raise ValueError(f"Unsupported episode_seed_mode: {mode!r}")
    return int(base_seed) + int(train_episode)


def resolve_eval_episode_seed(
    base_seed: int,
    *,
    eval_round: int,
    eval_index: int,
    eval_scenario_count: int,
    mode: str = "offset",
) -> int:
    normalized_mode = str(mode).strip().lower()
    if normalized_mode == "fixed":
        return int(base_seed)
    if normalized_mode != "offset":
        raise ValueError(f"Unsupported episode_seed_mode: {mode!r}")
    return (
        int(base_seed)
        + 1000
        + int(eval_round) * max(1, int(eval_scenario_count))
        + int(eval_index)
    )


def build_episode_schedule(
    *,
    train_scenarios: list[str],
    start_episode: int,
    train_episodes: int,
) -> list[dict[str, Any]]:
    if int(train_episodes) <= 0:
        raise ValueError(f"train_episodes must be positive, got {train_episodes}.")
    if not train_scenarios:
        raise ValueError("train_scenarios must not be empty.")
    schedule = []
    scenario_count = len(train_scenarios)
    for offset in range(int(train_episodes)):
        train_episode = int(start_episode) + offset
        scenario_index = train_episode % scenario_count
        schedule.append(
            {
                "train_episode": int(train_episode),
                "episode_cycle": int(train_episode // scenario_count),
                "scenario": str(train_scenarios[scenario_index]),
            }
        )
    return schedule




def _candidate_feature_checkpoint_metadata(
    candidate_feature_version: str,
) -> dict[str, str]:
    return {
        "candidate_feature_version": str(candidate_feature_version),
        "candidate_feature_profile": candidate_feature_profile_for_version(
            candidate_feature_version
        ),
    }


def _checkpoint_resume_state(
    *,
    checkpoint: str,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = dict(payload.get("metadata", {}))
    result = reconcile_resume_state(
        checkpoint_metadata=metadata,
        train_rows=train_rows,
        eval_rows=eval_rows,
    )
    return {
        "payload": payload,
        "metadata": metadata,
        **result,
    }


def _csv_key_fields_for_path(path: Path) -> list[str]:
    name = path.name
    if name == "train_metrics.csv":
        return ["train_episode"]
    if name == "eval.csv":
        return ["eval_round", "eval_index", "scenario"]
    if name == "episode_metrics.csv":
        return ["split", "scenario", "episode", "seed"]
    if name == "eval_round_summary.csv":
        return ["eval_round"]
    if name == "scenario_trend.csv":
        return ["scenario"]
    return []


def load_csv_rows(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    normalized: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if "stage_m17_train_episode_success" not in item and "stage_m18_train_episode_success" in item:
            item["stage_m17_train_episode_success"] = item.get("stage_m18_train_episode_success")
        if "stage_m17_eval_success" not in item and "stage_m18_eval_success" in item:
            item["stage_m17_eval_success"] = item.get("stage_m18_eval_success")
        normalized.append(item)
    return normalized










def append_csv_rows(path: str | Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing_fields, existing_rows = [], []
    if p.is_file() and p.stat().st_size > 0:
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            existing_rows = list(reader)
    normalized_fields = [str(field) for field in fieldnames]
    if existing_fields and existing_fields != normalized_fields:
        if existing_fields != normalized_fields[: len(existing_fields)]:
            raise ValueError(
                f"Existing CSV header for {p} is incompatible with requested fields. "
                f"existing={existing_fields!r} requested={normalized_fields!r}"
            )
    key_fields = _csv_key_fields_for_path(p)
    normalized_rows = [
        {key: row.get(key, "") for key in normalized_fields}
        for row in rows
    ]
    existing_rows = [
        {key: row.get(key, "") for key in normalized_fields}
        for row in existing_rows
    ]
    if key_fields:
        merged_rows = list(existing_rows)
        for normalized_row in normalized_rows:
            target_key = tuple(str(normalized_row.get(field, "")) for field in key_fields)
            merged_rows = [
                existing
                for existing in merged_rows
                if tuple(str(existing.get(field, "")) for field in key_fields) != target_key
            ]
            merged_rows.append(normalized_row)
    else:
        merged_rows = list(existing_rows)
        merged_rows.extend(normalized_rows)
    atomic_write_csv(p, normalized_fields, merged_rows)


def write_csv(path: str | None, fields: list[str], rows: list[dict[str, Any]]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


AUDIT_MOVEMENT_COLLAPSE_FIELDS = ["run_label", *MOVEMENT_STEP_FIELDS, "risk_reason"]
AUDIT_ACTION_COLLAPSE_FIELDS = ["run_label", *ACTION_QUALITY_STEP_FIELDS, "risk_reason"]
AUDIT_COLLAPSE_COMPARE_FIELDS = [
    "run_label",
    "episode",
    "tls_id",
    "movement_risky_count",
    "action_risky_count",
    "max_service_age_decisions",
    "starvation_risk_action_count",
    "collapse_hypothesis",
]
AUDIT_TOP_RISKY_MOVEMENT_FIELDS = [
    "run_label",
    "episode",
    "tls_id",
    "movement_id",
    "max_service_age_decisions",
    "max_service_age_seconds",
    "movement_queue",
    "movement_wait",
    "risk_reason",
]
AUDIT_RUNTIME_OVERHEAD_FIELDS = [
    "run_label",
    "episode",
    "audit_enabled",
    "enable_reset_audit",
    "enable_movement_audit",
    "enable_action_quality_audit",
    "enable_semantic_mapping_audit",
    "movement_audit_detail",
    "audit_wall_time_sec",
    "audit_step_row_count",
    "audit_action_row_count",
]


def _audit_enabled(*, enable_reset_audit: bool, enable_movement_audit: bool, enable_action_quality_audit: bool, enable_semantic_mapping_audit: bool) -> bool:
    return any(
        bool(value)
        for value in (
            enable_reset_audit,
            enable_movement_audit,
            enable_action_quality_audit,
            enable_semantic_mapping_audit,
        )
    )


def _audit_path(audit_dir: Path, filename: str) -> Path:
    return Path(audit_dir) / filename


def _ensure_csv_header(path: str | Path, fields: list[str]) -> None:
    p = Path(path)
    if p.is_file() and p.stat().st_size > 0:
        return
    write_csv(str(p), fields, [])


def _ensure_audit_artifact_headers(audit_dir: Path) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    _ensure_csv_header(_audit_path(audit_dir, "reset_audit_episode_start.csv"), RESET_AUDIT_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "movement_inventory.csv"), MOVEMENT_INVENTORY_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "movement_step_summary.csv"), MOVEMENT_STEP_SUMMARY_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "movement_collapse_window_detail.csv"), AUDIT_MOVEMENT_COLLAPSE_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "action_quality_episode_summary.csv"), ACTION_QUALITY_EPISODE_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "action_quality_collapse_window.csv"), AUDIT_ACTION_COLLAPSE_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "semantic_movement_mapping.csv"), SEMANTIC_MOVEMENT_MAPPING_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "semantic_mapping_phase_coverage.csv"), SEMANTIC_PHASE_COVERAGE_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "collapse_window_compare.csv"), AUDIT_COLLAPSE_COMPARE_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "top_risky_tls_movements.csv"), AUDIT_TOP_RISKY_MOVEMENT_FIELDS)
    _ensure_csv_header(_audit_path(audit_dir, "runtime_overhead_summary.csv"), AUDIT_RUNTIME_OVERHEAD_FIELDS)


def _append_audit_rows(audit_dir: Path, filename: str, fields: list[str], rows: list[dict[str, Any]]) -> None:
    if rows:
        append_csv_rows(_audit_path(audit_dir, filename), fields, rows)
    else:
        _ensure_csv_header(_audit_path(audit_dir, filename), fields)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)



def _optional_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _mean_optional(values: list[Any]) -> float | None:
    nums = [_optional_float(value) for value in values]
    nums = [value for value in nums if value is not None]
    return float(np.mean(nums)) if nums else None


def _summarize_candidate_level_traffic_proxy(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    gap = _mean_optional([row.get("selected_vs_best_topk_quality_gap") for row in rows])
    high_queue_flags = [
        1.0 if (_optional_float(row.get("selected_ignores_high_queue_count")) or 0.0) > 0.0 else 0.0
        for row in rows
        if _optional_float(row.get("selected_ignores_high_queue_count")) is not None
    ]
    starvation_flags = [
        1.0 if (_optional_float(row.get("selected_starvation_risk_count")) or 0.0) > 0.0 else 0.0
        for row in rows
        if _optional_float(row.get("selected_starvation_risk_count")) is not None
    ]
    proxy = {
        "selected_vs_best_topk_quality_gap": gap,
        "high_queue_ignored_rate": float(np.mean(high_queue_flags)) if high_queue_flags else None,
        "starvation_risk_action_rate": float(np.mean(starvation_flags)) if starvation_flags else None,
    }
    return proxy if any(value is not None for value in proxy.values()) else None


def _summarize_rollout_traffic_risk_proxy(rollout_buffer: list[dict[str, Any]]) -> dict[str, Any] | None:
    proxies = [entry.get("traffic_risk_proxy") for entry in rollout_buffer if isinstance(entry.get("traffic_risk_proxy"), dict)]
    if not proxies:
        return None
    proxy: dict[str, Any] = {}
    for field in TRAFFIC_RISK_PROXY_FIELDS:
        proxy[field] = _mean_optional([item.get(field) for item in proxies])
    return proxy if any(value is not None for value in proxy.values()) else None


def _safe_int_or_empty(value: Any) -> int | str:
    if value in (None, ""):
        return ""
    try:
        return int(value)
    except (TypeError, ValueError):
        return ""


def _dispatch_rows_by_tls(dispatch_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("tls_id", "")): dict(row) for row in list(dispatch_rows or [])}


def _summarize_dispatch_fast_path(
    *,
    observations: list[dict[str, Any]],
    next_by_tls: dict[str, dict[str, Any]],
    dispatch_rows: list[dict[str, Any]],
    action_idx: np.ndarray,
    phase_id: np.ndarray,
) -> dict[str, Any]:
    transition_count = int(len(observations))
    selected_action_valid_count = 0
    phase_mapping_aligned_count = 0
    dispatch_success_count = 0
    next_observation_valid_count = 0
    transition_guard_applied_count = 0
    transition_guard_missing_count = 0
    transition_mismatch_count = 0
    non_transition_mismatch_count = 0
    direct_green_switch_count = 0
    transition_phase_available_but_skipped_count = 0
    transition_phase_missing_count = 0

    action_array = np.asarray(action_idx, dtype=np.int32).reshape(-1)
    phase_array = np.asarray(phase_id, dtype=np.int32).reshape(-1)
    for index, observation in enumerate(list(observations or [])):
        tls_id = str(observation.get("tls_id", ""))
        dispatch_row = dict(dispatch_rows[index]) if index < len(dispatch_rows) else {}
        selected_idx = int(action_array[index]) if index < action_array.shape[0] else -1
        selected_phase_id = int(phase_array[index]) if index < phase_array.shape[0] else -1
        cand_mask = np.asarray(observation.get("cand_mask", []), dtype=np.bool_)
        candidate_phase_ids = np.asarray(observation.get("candidate_phase_ids", []), dtype=np.int32)
        selected_action_valid_count += int(
            0 <= selected_idx < cand_mask.shape[0] and bool(cand_mask[selected_idx])
        )
        mapped_phase_id = (
            int(candidate_phase_ids[selected_idx])
            if 0 <= selected_idx < candidate_phase_ids.shape[0]
            else -1
        )
        phase_mapping_aligned_count += int(mapped_phase_id == selected_phase_id)
        dispatch_success_count += int(bool(dispatch_row.get("dispatch_success", False)))
        next_observation_valid_count += int(tls_id in next_by_tls)
        transition_guard_applied_count += int(bool(dispatch_row.get("transition_guard_applied", False)))
        transition_guard_missing_count += int(
            str(dispatch_row.get("safety_action", "")) == "transition_phase_missing_switch_allowed"
        )
        mismatch_items = [
            item for item in str(dispatch_row.get("mismatch_type", "")).split("|") if item
        ]
        transition_mismatch_count += int(TRANSITION_MISMATCH in mismatch_items)
        non_transition_mismatch_count += sum(
            1 for item in mismatch_items if item != TRANSITION_MISMATCH
        )
        target_phase_id = _safe_int_or_empty(
            dispatch_row.get(
                "effective_phase_id",
                dispatch_row.get("selected_phase_id", selected_phase_id),
            )
        )
        if target_phase_id == "":
            target_phase_id = selected_phase_id
        phase_audit = audit_phase_execution_switch(
            current_phase_id=observation.get("current_phase_id", -1),
            target_phase_id=target_phase_id,
            phase_states_by_id=observation.get("phase_states_by_id", {}),
        )
        direct_green_switch_count += int(bool(phase_audit.get("direct_green_switch", False)))
        transition_phase_available_but_skipped_count += int(
            bool(phase_audit.get("transition_phase_available_but_skipped", False))
        )
        transition_phase_missing_count += int(
            bool(phase_audit.get("transition_phase_missing", False))
        )

    return {
        "transition_count": int(transition_count),
        "selected_action_valid_count": int(selected_action_valid_count),
        "phase_mapping_aligned_count": int(phase_mapping_aligned_count),
        "dispatch_success_count": int(dispatch_success_count),
        "next_observation_valid_count": int(next_observation_valid_count),
        "transition_guard_applied_count": int(transition_guard_applied_count),
        "transition_guard_missing_count": int(transition_guard_missing_count),
        "transition_phase_observation_mismatch_count": int(transition_mismatch_count),
        "non_transition_dispatch_mismatch_count": int(non_transition_mismatch_count),
        "direct_green_switch_count": int(direct_green_switch_count),
        "transition_phase_available_but_skipped_count": int(
            transition_phase_available_but_skipped_count
        ),
        "transition_phase_missing_count": int(transition_phase_missing_count),
    }


def _candidate_index_for_phase(candidate_phase_ids: Any, phase_id: Any) -> int | str:
    try:
        target = int(phase_id)
    except (TypeError, ValueError):
        return -1
    for index, value in enumerate(list(candidate_phase_ids)):
        try:
            if int(value) == target:
                return int(index)
        except (TypeError, ValueError):
            continue
    return -1


def _audit_run_label(episode_metrics_csv: str | None, scenario: str) -> str:
    if episode_metrics_csv:
        return Path(episode_metrics_csv).resolve().parent.name
    return str(scenario)


def _read_initial_simulation_counts() -> dict[str, int]:
    counts = {}
    for key, getter_name in (
        ("loaded", "getLoadedNumber"),
        ("departed", "getDepartedNumber"),
        ("running", "getMinExpectedNumber"),
        ("arrived", "getArrivedNumber"),
    ):
        try:
            counts[key] = int(getattr(traci.simulation, getter_name)())
        except Exception:
            counts[key] = 0
    return counts


def _sumocfg_audit_files(sumocfg_path: str | Path | None) -> tuple[str, str]:
    net_file, route_files = _parse_sumocfg_bundle(Path(sumocfg_path) if sumocfg_path else None)
    route_file = route_files[0] if route_files else None
    return (
        str(route_file) if route_file is not None else "",
        str(net_file) if net_file is not None else "",
    )


def _write_reset_audit_rows(
    *,
    audit_dir: Path,
    scenario_config: dict[str, Any],
    train_episode: int,
    base_seed: int,
    seed: int,
    episode_seed_mode: str,
    obs: list[dict[str, Any]],
    phase_states_by_tls: dict[str, dict[int, str]],
    current_phase_by_tls: dict[str, int],
    dispatch_state_reset: bool,
    movement_service_age_reset: bool,
) -> None:
    route_file, net_file = _sumocfg_audit_files(scenario_config.get("sumocfg"))
    tls_snapshots = []
    for observation in list(obs or []):
        tls_id = str(observation.get("tls_id", ""))
        phase_id = int(current_phase_by_tls.get(tls_id, observation.get("current_phase_id", 0)) or 0)
        phase_state = dict(phase_states_by_tls.get(tls_id, {})).get(phase_id, "")
        tls_snapshots.append(
            {
                "tls_id": tls_id,
                "initial_phase_id": phase_id,
                "initial_phase_state": phase_state,
                "initial_phase_elapsed_time": 0.0,
                "initial_min_hold_counter": 0,
            }
        )
    rows = build_reset_audit_rows(
        episode=int(train_episode),
        seed=int(base_seed),
        episode_seed=int(seed),
        sumo_seed=int(seed),
        episode_seed_mode=str(episode_seed_mode),
        sim_start_time=_safe_float(getattr(traci.simulation, "getTime", lambda: 0.0)()),
        route_file=route_file,
        route_file_hash=audit_hash_file(route_file),
        net_file=net_file,
        net_file_hash=audit_hash_file(net_file),
        tls_snapshots=tls_snapshots,
        initial_counts=_read_initial_simulation_counts(),
        dispatch_state_reset=bool(dispatch_state_reset),
        last_served_state_reset=True,
        movement_service_age_reset=bool(movement_service_age_reset),
        rng_hashes={
            "exploration": audit_stable_hash(("exploration", int(seed), int(train_episode))),
            "action": audit_stable_hash(("action", int(seed), int(train_episode))),
            "numpy": audit_stable_hash(np.random.get_state()),
            "torch": audit_stable_hash(torch.random.get_rng_state().tolist()),
        },
    )
    _append_audit_rows(audit_dir, "reset_audit_episode_start.csv", RESET_AUDIT_FIELDS, rows)


def _build_lane_shapes_for_audit(inventory_rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    lane_ids = sorted(
        {
            str(value)
            for row in list(inventory_rows or [])
            for value in (row.get("incoming_lane", ""), row.get("outgoing_lane", ""))
            if str(value)
        }
    )
    shapes: dict[str, list[Any]] = {}
    for lane_id in lane_ids:
        try:
            shapes[lane_id] = list(traci.lane.getShape(lane_id) or [])
        except Exception:
            shapes[lane_id] = []
    return shapes


def _write_inventory_and_semantic_audit(
    *,
    audit_dir: Path,
    tls_ids: list[str],
    tls_static_contexts: dict[str, Any],
    phase_states_by_tls: dict[str, dict[int, str]],
    enable_movement_audit: bool,
    enable_semantic_mapping_audit: bool,
    semantic_straight_angle_threshold: float,
    semantic_turn_angle_threshold_min: float,
    semantic_turn_angle_threshold_max: float,
) -> list[dict[str, Any]]:
    inventory_rows: list[dict[str, Any]] = []
    for tls_id in list(tls_ids or []):
        context = tls_static_contexts.get(str(tls_id))
        controlled_links = list(getattr(context, "controlled_links", []) or [])
        phase_states = dict(getattr(context, "phase_states_by_id", {}) or phase_states_by_tls.get(str(tls_id), {}))
        inventory_rows.extend(
            build_movement_inventory(
                tls_id=str(tls_id),
                controlled_links=controlled_links,
                phase_states=phase_states,
            )
        )
    if enable_movement_audit:
        _append_audit_rows(audit_dir, "movement_inventory.csv", MOVEMENT_INVENTORY_FIELDS, inventory_rows)
    if enable_semantic_mapping_audit:
        semantic_rows = build_semantic_mapping_rows(
            movement_inventory_rows=inventory_rows,
            lane_shapes=_build_lane_shapes_for_audit(inventory_rows),
            straight_angle_threshold=float(semantic_straight_angle_threshold),
            turn_angle_threshold_min=float(semantic_turn_angle_threshold_min),
            turn_angle_threshold_max=float(semantic_turn_angle_threshold_max),
        )
        coverage_rows = build_phase_semantic_coverage_rows(
            semantic_rows=semantic_rows,
            movement_inventory_rows=inventory_rows,
        )
        _append_audit_rows(audit_dir, "semantic_movement_mapping.csv", SEMANTIC_MOVEMENT_MAPPING_FIELDS, semantic_rows)
        _append_audit_rows(audit_dir, "semantic_mapping_phase_coverage.csv", SEMANTIC_PHASE_COVERAGE_FIELDS, coverage_rows)
    return inventory_rows


def _build_and_write_step_audit(
    *,
    audit_dir: Path,
    run_label: str,
    train_episode: int,
    decision_step: int,
    sim_time: float,
    tls_ids: list[str],
    observations: list[dict[str, Any]],
    inventory_rows: list[dict[str, Any]],
    lane_metric_snapshot_before: dict[str, Any],
    current_phase_by_tls: dict[str, int],
    phase_id_tensor,
    action_idx_tensor,
    greedy_action_idx_tensor,
    greedy_match_mask_tensor,
    learning_action_idx_tensor,
    decision_eligible_mask_tensor,
    action_legality: dict[str, Any],
    dispatch_rows: list[dict[str, Any]],
    batch: dict[str, Any],
    train_action_mode: str,
    service_tracker: MovementServiceAgeTracker,
    phase_repeat_by_tls: dict[str, int],
    phase_last_by_tls: dict[str, int],
    phase_switch_recent_by_tls: dict[str, int],
    step_traffic_counter: dict[str, int],
    local_wait_deltas,
    decision_seconds: float,
    movement_audit_detail: str,
    enable_movement_audit: bool,
    enable_action_quality_audit: bool,
) -> dict[str, list[dict[str, Any]]]:
    result = {"movement_rows": [], "movement_summaries": [], "action_rows": []}
    dispatch_by_tls = _dispatch_rows_by_tls(dispatch_rows)
    selected_phase_ids = phase_id_tensor.detach().cpu().numpy().reshape(-1)
    action_indices = action_idx_tensor.detach().cpu().numpy().reshape(-1)
    greedy_indices = greedy_action_idx_tensor.detach().cpu().numpy().reshape(-1)
    greedy_match = greedy_match_mask_tensor.detach().cpu().numpy().reshape(-1)
    learning_indices = learning_action_idx_tensor.detach().cpu().numpy().reshape(-1)
    decision_eligible = decision_eligible_mask_tensor.detach().cpu().numpy().reshape(-1)
    candidate_phase_ids = np.asarray(batch.get("candidate_phase_ids", []), dtype=np.int32)
    legal_mask = action_legality.get("legal_candidate_mask")
    if legal_mask is None:
        legal_mask = action_legality.get("action_selection_mask")
    if legal_mask is not None:
        legal_candidate_counts = legal_mask.detach().cpu().numpy().sum(axis=1)
    else:
        legal_candidate_counts = np.asarray(batch.get("cand_mask", []), dtype=np.bool_).sum(axis=1)
    local_wait_delta_values = np.asarray(local_wait_deltas, dtype=np.float32).reshape(-1)
    active_feature_rates = _active_feature_rates_by_tls(observations)
    for tls_index, tls_id in enumerate(list(tls_ids or [])):
        dispatch_row = dispatch_by_tls.get(str(tls_id), {})
        selected_phase_id = int(selected_phase_ids[tls_index])
        executed_phase_id = _safe_int_or_empty(
            dispatch_row.get(
                "dispatched_phase_id",
                dispatch_row.get("observed_phase_id_after_step", dispatch_row.get("effective_phase_id", selected_phase_id)),
            )
        )
        if executed_phase_id == "":
            executed_phase_id = selected_phase_id
        movement_rows = build_movement_step_rows(
            episode=int(train_episode),
            decision_step=int(decision_step),
            sim_time=float(sim_time),
            tls_id=str(tls_id),
            inventory_rows=inventory_rows,
            current_phase_id=current_phase_by_tls.get(str(tls_id), selected_phase_id),
            selected_phase_id=selected_phase_id,
            executed_phase_id=executed_phase_id,
            lane_metric_snapshot=lane_metric_snapshot_before,
            service_tracker=service_tracker,
            decision_seconds=float(decision_seconds),
        )
        result["movement_rows"].extend(movement_rows)
        if enable_movement_audit:
            result["movement_summaries"].append(
                build_movement_step_summary_row(
                    episode=int(train_episode),
                    decision_step=int(decision_step),
                    sim_time=float(sim_time),
                    tls_id=str(tls_id),
                    rows=movement_rows,
                )
            )
        previous = phase_last_by_tls.get(str(tls_id))
        if previous is None or int(previous) != int(selected_phase_id):
            phase_repeat_by_tls[str(tls_id)] = 0
            phase_switch_recent_by_tls[str(tls_id)] = int(phase_switch_recent_by_tls.get(str(tls_id), 0)) + (0 if previous is None else 1)
        else:
            phase_repeat_by_tls[str(tls_id)] = int(phase_repeat_by_tls.get(str(tls_id), 0)) + 1
        phase_last_by_tls[str(tls_id)] = int(selected_phase_id)
        if enable_action_quality_audit:
            action_row = build_action_quality_row(
                episode=int(train_episode),
                decision_step=int(decision_step),
                sim_time=float(sim_time),
                tls_id=str(tls_id),
                selected_phase_id=selected_phase_id,
                executed_phase_id=executed_phase_id,
                actor_requested_action_idx=int(action_indices[tls_index]),
                executed_action_idx=_candidate_index_for_phase(candidate_phase_ids[tls_index], executed_phase_id),
                learning_action_idx=int(learning_indices[tls_index]),
                train_action_mode=str(train_action_mode),
                is_epsilon_random_action=bool(str(train_action_mode) == "epsilon_greedy" and not bool(greedy_match[tls_index])),
                is_greedy_action=bool(int(action_indices[tls_index]) == int(greedy_indices[tls_index])),
                actor_executed_action_match=bool(int(selected_phase_id) == int(executed_phase_id)),
                decision_eligible=bool(decision_eligible[tls_index]),
                legal_candidate_count=int(legal_candidate_counts[tls_index]),
                movement_rows=movement_rows,
                phase_sequence_repeat_count=int(phase_repeat_by_tls.get(str(tls_id), 0)),
                phase_switch_count_recent=int(phase_switch_recent_by_tls.get(str(tls_id), 0)),
                post_action_queue_delta=float(local_wait_delta_values[tls_index]) if tls_index < len(local_wait_delta_values) else 0.0,
                post_action_wait_delta=float(local_wait_delta_values[tls_index]) if tls_index < len(local_wait_delta_values) else 0.0,
                post_action_throughput_delta=int(step_traffic_counter.get("arrived_vehicle_count", 0)),
                active_feature_zero_rate=active_feature_rates.get(str(tls_id), {}).get(
                    "active_feature_zero_rate",
                    "unavailable",
                ),
                active_feature_missing_rate=active_feature_rates.get(str(tls_id), {}).get(
                    "active_feature_missing_rate",
                    "unavailable",
                ),
            )
            result["action_rows"].append(action_row)
    if enable_movement_audit:
        _append_audit_rows(audit_dir, "movement_step_summary.csv", MOVEMENT_STEP_SUMMARY_FIELDS, result["movement_summaries"])
    if movement_audit_detail == "collapse_window":
        risky_movement_rows = []
        for row in result["movement_rows"]:
            risk_reasons = []
            if int(row.get("service_age_decisions", 0) or 0) >= 6:
                risk_reasons.append("service_age_ge_6")
            if _safe_float(row.get("movement_queue")) > 0.0 and not bool(row.get("is_served_by_executed_phase", False)):
                risk_reasons.append("queued_unserved")
            if risk_reasons:
                risky_movement_rows.append({"run_label": run_label, **row, "risk_reason": ";".join(risk_reasons)})
        risky_action_rows = []
        for row in result["action_rows"]:
            risk_reasons = []
            for field in ("starvation_risk_action", "low_served_high_unserved_action", "high_queue_ignored", "high_wait_ignored"):
                if bool(row.get(field, False)):
                    risk_reasons.append(field)
            if risk_reasons:
                risky_action_rows.append({"run_label": run_label, **row, "risk_reason": ";".join(risk_reasons)})
        _append_audit_rows(audit_dir, "movement_collapse_window_detail.csv", AUDIT_MOVEMENT_COLLAPSE_FIELDS, risky_movement_rows)
        _append_audit_rows(audit_dir, "action_quality_collapse_window.csv", AUDIT_ACTION_COLLAPSE_FIELDS, risky_action_rows)
    return result


def _finalize_episode_audit(
    *,
    audit_dir: Path,
    run_label: str,
    train_episode: int,
    audit_start: float,
    enable_reset_audit: bool,
    enable_movement_audit: bool,
    enable_action_quality_audit: bool,
    enable_semantic_mapping_audit: bool,
    movement_audit_detail: str,
    movement_rows: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
) -> None:
    if enable_action_quality_audit:
        _append_audit_rows(
            audit_dir,
            "action_quality_episode_summary.csv",
            ACTION_QUALITY_EPISODE_FIELDS,
            summarize_action_quality_episode(action_rows, run_label=run_label),
        )
    if movement_audit_detail == "collapse_window":
        top_rows = []
        for row in sorted(
            movement_rows,
            key=lambda item: (
                int(item.get("service_age_decisions", 0) or 0),
                _safe_float(item.get("movement_queue")),
                _safe_float(item.get("movement_wait")),
            ),
            reverse=True,
        )[:50]:
            top_rows.append(
                {
                    "run_label": run_label,
                    "episode": int(train_episode),
                    "tls_id": row.get("tls_id", ""),
                    "movement_id": row.get("movement_id", ""),
                    "max_service_age_decisions": int(row.get("service_age_decisions", 0) or 0),
                    "max_service_age_seconds": _safe_float(row.get("service_age_seconds")),
                    "movement_queue": _safe_float(row.get("movement_queue")),
                    "movement_wait": _safe_float(row.get("movement_wait")),
                    "risk_reason": "ranked_by_age_queue_wait",
                }
            )
        _append_audit_rows(audit_dir, "top_risky_tls_movements.csv", AUDIT_TOP_RISKY_MOVEMENT_FIELDS, top_rows)
        compare_rows = []
        tls_ids = sorted({str(row.get("tls_id", "")) for row in movement_rows + action_rows if str(row.get("tls_id", ""))})
        for tls_id in tls_ids:
            tls_movement = [row for row in movement_rows if str(row.get("tls_id", "")) == tls_id]
            tls_action = [row for row in action_rows if str(row.get("tls_id", "")) == tls_id]
            risky_movement_count = sum(1 for row in tls_movement if int(row.get("service_age_decisions", 0) or 0) >= 6)
            starvation_action_count = sum(1 for row in tls_action if bool(row.get("starvation_risk_action", False)))
            compare_rows.append(
                {
                    "run_label": run_label,
                    "episode": int(train_episode),
                    "tls_id": tls_id,
                    "movement_risky_count": int(risky_movement_count),
                    "action_risky_count": int(starvation_action_count),
                    "max_service_age_decisions": max([int(row.get("service_age_decisions", 0) or 0) for row in tls_movement], default=0),
                    "starvation_risk_action_count": int(starvation_action_count),
                    "collapse_hypothesis": "movement_starvation_possible" if risky_movement_count or starvation_action_count else "not_observed",
                }
            )
        _append_audit_rows(audit_dir, "collapse_window_compare.csv", AUDIT_COLLAPSE_COMPARE_FIELDS, compare_rows)
    _append_audit_rows(
        audit_dir,
        "runtime_overhead_summary.csv",
        AUDIT_RUNTIME_OVERHEAD_FIELDS,
        [
            {
                "run_label": run_label,
                "episode": int(train_episode),
                "audit_enabled": True,
                "enable_reset_audit": bool(enable_reset_audit),
                "enable_movement_audit": bool(enable_movement_audit),
                "enable_action_quality_audit": bool(enable_action_quality_audit),
                "enable_semantic_mapping_audit": bool(enable_semantic_mapping_audit),
                "movement_audit_detail": str(movement_audit_detail),
                "audit_wall_time_sec": round(float(time.perf_counter() - audit_start), 6),
                "audit_step_row_count": int(len(movement_rows)),
                "audit_action_row_count": int(len(action_rows)),
            }
        ],
    )
    _write_audit_reports(audit_dir)


def _write_audit_reports(audit_dir: Path) -> None:
    reset_rows = load_csv_rows(_audit_path(audit_dir, "reset_audit_episode_start.csv"))
    movement_summary_rows = load_csv_rows(_audit_path(audit_dir, "movement_step_summary.csv"))
    action_summary_rows = load_csv_rows(_audit_path(audit_dir, "action_quality_episode_summary.csv"))
    action_collapse_rows = load_csv_rows(_audit_path(audit_dir, "action_quality_collapse_window.csv"))
    semantic_rows = load_csv_rows(_audit_path(audit_dir, "semantic_movement_mapping.csv"))
    reset_summary = summarize_reset_determinism(reset_rows)
    semantic_summary = summarize_semantic_feasibility(semantic_rows)
    max_age = max([int(float(row.get("max_service_age_decisions", 0) or 0)) for row in movement_summary_rows], default=0)
    starvation_rates = [_safe_float(row.get("starvation_risk_action_rate")) for row in action_summary_rows]
    starvation_observed = bool(max_age >= 6 or any(rate > 0.0 for rate in starvation_rates) or action_collapse_rows)
    semantic_feasible = bool(semantic_summary.get("semantic_8d_feasible", False))
    reset_consistent = bool(reset_summary.get("reset_consistent", False))
    if not reset_consistent:
        conclusion = "A. reset is inconsistent: next fix reset / dispatch internal state / RNG."
    elif starvation_observed and semantic_feasible:
        conclusion = "B. reset is consistent + movement starvation is visible + semantic mapping is feasible: next semantic movement feature v1."
    elif starvation_observed:
        conclusion = "C. reset is consistent + movement starvation is visible + semantic mapping is unreliable: next generic movement-token / lane-link service-age feature."
    else:
        conclusion = "D. reset is consistent + starvation is not obvious: next inspect safer exploration / dispatch / phase sequence constraints."
    run_labels = sorted({str(row.get("run_label", "")) for row in action_summary_rows if str(row.get("run_label", ""))})
    collapse_by_run = {
        label: any(
            str(row.get("run_label", "")) == label and _safe_float(row.get("starvation_risk_action_rate")) > 0.0
            for row in action_summary_rows
        )
        for label in run_labels
    }
    report_lines = [
        "# Movement Action Quality Audit 0606",
        "",
        f"1. episode reset consistent: {bool(reset_consistent)}; reasons={reset_summary.get('reasons', '')}",
        "2. dispatch / service_age / min_hold internal reset: " + ("reset" if reset_consistent else "not_reset_or_unknown"),
        "3. M1/M2/M3 collapse reproduced: " + (str(collapse_by_run) if collapse_by_run else "pending_or_not_observed"),
        f"4. movement starvation before collapse: {bool(starvation_observed)}; max_service_age_decisions={max_age}",
        "5. high-risk TLS / movements are listed in top_risky_tls_movements.csv.",
        "6. selected action serving low demand / ignoring high demand: see action_quality_episode_summary.csv high_queue/high_wait rates.",
        "7. epsilon vs greedy high-risk actions: compare run_label rows in action_quality_episode_summary.csv.",
        f"8. semantic 8D mapping feasible: {semantic_feasible}",
        f"9. unknown/ambiguous/right-turn rates: unknown_ambiguous={semantic_summary.get('unknown_ambiguous_rate', 1.0)}, right_turn={semantic_summary.get('right_turn_rate', 0.0)}",
        f"10. introduce 8D semantics: {'yes' if semantic_feasible and starvation_observed else 'not yet'}",
        f"11. if not 8D, use generic movement-token/service-age: {'yes' if (starvation_observed and not semantic_feasible) else 'not primary'}",
        f"12. can proceed to training feature changes: {reset_consistent and starvation_observed}",
        f"13. long training recommendation: {'still not recommended' if not (reset_consistent and starvation_observed) else 'short feature experiment first, not long training'}",
        "",
        f"Final conclusion: {conclusion}",
    ]
    _audit_path(audit_dir, "movement_action_quality_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    _audit_path(audit_dir, "reset_determinism_report.md").write_text(
        "# Reset Determinism Report\n\n"
        + f"reset_consistent: {reset_consistent}\n"
        + f"row_count: {reset_summary.get('row_count', 0)}\n"
        + f"reasons: {reset_summary.get('reasons', '')}\n",
        encoding="utf-8",
    )
    _audit_path(audit_dir, "semantic_mapping_feasibility_report.md").write_text(
        "# Semantic Mapping Feasibility Report\n\n"
        + "\n".join(f"{key}: {value}" for key, value in sorted(semantic_summary.items()))
        + "\n",
        encoding="utf-8",
    )
    _audit_path(audit_dir, "collapse_causal_hypothesis.md").write_text(
        "# Collapse Causal Hypothesis\n\n"
        + f"starvation_observed: {starvation_observed}\n"
        + f"semantic_feasible: {semantic_feasible}\n"
        + f"conclusion: {conclusion}\n",
        encoding="utf-8",
    )


def _summarize_v93_actor_event_rows(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not any("actor_event_started_count" in row for row in rows):
        return {}
    started_count = _sum_int(rows, "actor_event_started_count")
    closed_count = _sum_int(rows, "actor_event_closed_count")
    incomplete_count = _sum_int(rows, "actor_event_incomplete_boundary_count")
    duration_weighted_sum = 0.0
    target_weighted_sum = 0.0
    target_second_moment_sum = 0.0
    target_diff_weighted_sum = 0.0
    target_changed_weighted_sum = 0.0
    duration_min_values: list[int] = []
    duration_max_values: list[int] = []
    tls_summary: dict[str, dict[str, int]] = {}
    for row in rows:
        row_closed = max(0, int(_float_or_zero(row.get("actor_event_closed_count"))))
        for tls_id, raw_tls_row in dict(
            row.get("actor_event_tls_summary") or {}
        ).items():
            tls_row = dict(raw_tls_row or {})
            merged = tls_summary.setdefault(
                str(tls_id),
                {
                    "started_count": 0,
                    "closed_count": 0,
                    "incomplete_count": 0,
                    "duration_min": 0,
                    "duration_max": 0,
                },
            )
            merged["started_count"] += int(
                _float_or_zero(tls_row.get("started_count"))
            )
            merged["closed_count"] += int(
                _float_or_zero(tls_row.get("closed_count"))
            )
            merged["incomplete_count"] += int(
                _float_or_zero(tls_row.get("incomplete_count"))
            )
            row_duration_min = int(
                _float_or_zero(tls_row.get("duration_min"))
            )
            row_duration_max = int(
                _float_or_zero(tls_row.get("duration_max"))
            )
            if row_duration_min > 0:
                merged["duration_min"] = (
                    row_duration_min
                    if merged["duration_min"] <= 0
                    else min(merged["duration_min"], row_duration_min)
                )
            merged["duration_max"] = max(
                merged["duration_max"], row_duration_max
            )
        if row_closed <= 0:
            continue
        duration_mean = _float_or_zero(row.get("actor_event_duration_mean"))
        target_mean = _float_or_zero(row.get("actor_event_target_mean"))
        target_std = _float_or_zero(row.get("actor_event_target_std"))
        duration_weighted_sum += row_closed * duration_mean
        target_weighted_sum += row_closed * target_mean
        target_second_moment_sum += row_closed * (
            target_std * target_std + target_mean * target_mean
        )
        target_diff_weighted_sum += row_closed * _float_or_zero(
            row.get("event_vs_transition_target_abs_mean")
        )
        target_changed_weighted_sum += row_closed * _float_or_zero(
            row.get("event_vs_transition_target_changed_rate")
        )
        duration_min_values.append(
            int(_float_or_zero(row.get("actor_event_duration_min")))
        )
        duration_max_values.append(
            int(_float_or_zero(row.get("actor_event_duration_max")))
        )
    duration_mean = duration_weighted_sum / closed_count if closed_count else 0.0
    target_mean = target_weighted_sum / closed_count if closed_count else 0.0
    target_variance = (
        max(0.0, target_second_moment_sum / closed_count - target_mean * target_mean)
        if closed_count
        else 0.0
    )
    return {
        "actor_event_started_count": int(started_count),
        "actor_event_closed_count": int(closed_count),
        "actor_event_terminal_closed_count": _sum_int(
            rows, "actor_event_terminal_closed_count"
        ),
        "actor_event_incomplete_boundary_count": int(incomplete_count),
        "actor_event_incomplete_boundary_rate": (
            float(incomplete_count) / float(started_count) if started_count else 0.0
        ),
        "actor_event_duration_mean": float(duration_mean),
        "actor_event_duration_min": min(duration_min_values, default=0),
        "actor_event_duration_max": max(duration_max_values, default=0),
        "actor_event_target_mean": float(target_mean),
        "actor_event_target_std": float(math.sqrt(target_variance)),
        "actor_event_nonfinite_count": _sum_int(
            rows, "actor_event_nonfinite_count"
        ),
        "continuation_value_bootstrap_count": _sum_int(
            rows, "continuation_value_bootstrap_count"
        ),
        "event_vs_transition_target_abs_mean": (
            target_diff_weighted_sum / closed_count if closed_count else 0.0
        ),
        "event_vs_transition_target_abs_max": max(
            (
                _float_or_zero(row.get("event_vs_transition_target_abs_max"))
                for row in rows
            ),
            default=0.0,
        ),
        "event_vs_transition_target_changed_rate": (
            target_changed_weighted_sum / closed_count if closed_count else 0.0
        ),
        "actor_event_tls_summary": tls_summary,
        "continuation_reward_unassigned_count": _sum_int(
            rows, "continuation_reward_unassigned_count"
        ),
        "actor_event_requested_candidate_mapping_count": _sum_int(
            rows, "actor_event_requested_candidate_mapping_count"
        ),
    }






def _collect_controlled_lane_ids(tls_ids: list[str]) -> list[str]:
    lane_ids: list[str] = []
    for tls_id in tls_ids:
        for lane_id in traci.trafficlight.getControlledLanes(str(tls_id)):
            if lane_id and lane_id not in lane_ids:
                lane_ids.append(str(lane_id))
    return lane_ids


def _build_network_state_from_lane_ids(
    lane_ids: list[str],
    *,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    active_vehicle_count = 0.0
    halting_vehicle_count = 0.0
    for lane_id in lane_ids:
        if lane_metric_snapshot is not None:
            lane_metrics = lane_metric_snapshot.get(str(lane_id), {})
            active_vehicle_count += float(lane_metrics.get("vehicle_count", 0.0) or 0.0)
            halting_vehicle_count += float(lane_metrics.get("halt_count", 0.0) or 0.0)
            continue
        try:
            active_vehicle_count += float(traci.lane.getLastStepVehicleNumber(str(lane_id)))
        except Exception:
            continue
        try:
            halting_vehicle_count += float(traci.lane.getLastStepHaltingNumber(str(lane_id)))
        except Exception:
            continue
    return {
        "active_vehicle_count": float(active_vehicle_count),
        "halting_vehicle_count": float(halting_vehicle_count),
    }


def _optional_lane_metric(lane_id: str, metric_name: str) -> float | None:
    try:
        if metric_name == "halt":
            return float(traci.lane.getLastStepHaltingNumber(lane_id))
        if metric_name == "vehicle_count":
            return float(traci.lane.getLastStepVehicleNumber(lane_id))
        if metric_name == "waiting_time":
            return float(traci.lane.getWaitingTime(lane_id))
    except Exception:
        return None
    raise ValueError(f"Unsupported lane metric name: {metric_name}")


def _resolve_lane_halt_metric(
    lane_id: str,
    *,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
) -> float | None:
    if lane_metric_snapshot is None:
        return _optional_lane_metric(lane_id, "halt")
    snapshot_value = _float_or_none(
        lane_metric_snapshot.get(str(lane_id), {}).get("halt_count")
    )
    if snapshot_value is not None:
        return snapshot_value
    return _optional_lane_metric(lane_id, "halt")


def _resolve_snapshot_queue_metric(
    lane_id: str,
    *,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
) -> float | None:
    if lane_metric_snapshot is None:
        return None
    lane_metrics = lane_metric_snapshot.get(str(lane_id), {})
    for key in ("queue_length", "halt_count"):
        value = _float_or_none(lane_metrics.get(key))
        if value is not None and math.isfinite(float(value)):
            return float(value)
    return None


def _build_tls_pressure_snapshot(tls_id: str) -> dict[str, Any]:
    resolved_tls_id = str(tls_id)
    try:
        controlled_lanes = [
            str(lane_id)
            for lane_id in (traci.trafficlight.getControlledLanes(resolved_tls_id) or [])
            if str(lane_id)
        ]
    except Exception:
        controlled_lanes = []
    try:
        controlled_links = list(traci.trafficlight.getControlledLinks(resolved_tls_id) or [])
    except Exception:
        controlled_links = []
    return _build_tls_pressure_snapshot_from_parts(
        tls_id=resolved_tls_id,
        controlled_lanes=controlled_lanes,
        controlled_links=controlled_links,
    )


def _build_tls_pressure_snapshot_from_parts(
    *,
    tls_id: str,
    controlled_lanes: list[str],
    controlled_links: list,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    resolved_tls_id = str(tls_id)
    if not controlled_lanes and not controlled_links:
        return {
            "available": False,
            "reason": "controlled_lanes_or_links_unavailable",
            "normalized_pressure": 0.0,
            "raw_pressure": 0.0,
            "incoming_halt_total": 0.0,
            "outgoing_halt_total": 0.0,
            "incoming_lane_count": 0,
            "outgoing_lane_count": 0,
        }

    incoming_to_outgoing: dict[str, list[str]] = {}
    for signal_links in controlled_links:
        for link in signal_links or []:
            if not isinstance(link, (list, tuple)) or len(link) < 2:
                continue
            in_lane = str(link[0] or "")
            out_lane = str(link[1] or "")
            if not in_lane:
                continue
            if out_lane:
                incoming_to_outgoing.setdefault(in_lane, []).append(out_lane)

    incoming_lanes = list(dict.fromkeys(controlled_lanes or incoming_to_outgoing.keys()))
    if not incoming_lanes:
        return {
            "available": False,
            "reason": "incoming_lanes_unavailable",
            "normalized_pressure": 0.0,
            "raw_pressure": 0.0,
            "incoming_halt_total": 0.0,
            "outgoing_halt_total": 0.0,
            "incoming_lane_count": 0,
            "outgoing_lane_count": 0,
        }

    raw_pressure = 0.0
    incoming_halt_total = 0.0
    outgoing_halt_total = 0.0
    outgoing_lane_set: set[str] = set()
    for incoming_lane in incoming_lanes:
        incoming_halt = _resolve_lane_halt_metric(
            incoming_lane,
            lane_metric_snapshot=lane_metric_snapshot,
        )
        if incoming_halt is None:
            return {
                "available": False,
                "reason": f"missing_halting_metric:{incoming_lane}",
                "normalized_pressure": 0.0,
                "raw_pressure": 0.0,
                "incoming_halt_total": 0.0,
                "outgoing_halt_total": 0.0,
                "incoming_lane_count": len(incoming_lanes),
                "outgoing_lane_count": len(outgoing_lane_set),
            }
        outgoing_lanes = list(dict.fromkeys(incoming_to_outgoing.get(incoming_lane, [])))
        outgoing_values: list[float] = []
        for outgoing_lane in outgoing_lanes:
            outgoing_lane_set.add(outgoing_lane)
            outgoing_halt = _resolve_lane_halt_metric(
                outgoing_lane,
                lane_metric_snapshot=lane_metric_snapshot,
            )
            if outgoing_halt is None:
                return {
                    "available": False,
                    "reason": f"missing_outgoing_halting_metric:{outgoing_lane}",
                    "normalized_pressure": 0.0,
                    "raw_pressure": 0.0,
                    "incoming_halt_total": 0.0,
                    "outgoing_halt_total": 0.0,
                    "incoming_lane_count": len(incoming_lanes),
                    "outgoing_lane_count": len(outgoing_lane_set),
                }
            outgoing_values.append(float(outgoing_halt))
        outgoing_mean = float(np.mean(outgoing_values)) if outgoing_values else 0.0
        incoming_halt_total += float(incoming_halt)
        outgoing_halt_total += outgoing_mean
        raw_pressure += max(float(incoming_halt) - outgoing_mean, 0.0)

    denominator = max(incoming_halt_total + outgoing_halt_total, 1.0)
    normalized_pressure = raw_pressure / denominator
    return {
        "available": True,
        "reason": "",
        "normalized_pressure": float(normalized_pressure),
        "raw_pressure": float(raw_pressure),
        "incoming_halt_total": float(incoming_halt_total),
        "outgoing_halt_total": float(outgoing_halt_total),
        "incoming_lane_count": len(incoming_lanes),
        "outgoing_lane_count": len(outgoing_lane_set),
    }


def _numeric_values_for_v46_guard(values: Any) -> list[float]:
    if values is None:
        return []
    if isinstance(values, torch.Tensor):
        raw_values = values.detach().cpu().reshape(-1).tolist()
    elif isinstance(values, np.ndarray):
        raw_values = values.reshape(-1).tolist()
    elif isinstance(values, (list, tuple)):
        raw_values = list(values)
    else:
        raw_values = [values]
    parsed_values: list[float] = []
    for value in raw_values:
        parsed = _float_or_none(value)
        if parsed is not None and math.isfinite(float(parsed)):
            parsed_values.append(float(parsed))
    return parsed_values


def _observation_queue_total_for_v46_guard(observation: dict[str, Any]) -> float:
    for key in (
        "movement_halt_totals",
        "movement_queue_length_totals",
        "movement_vehicle_totals",
    ):
        values = _numeric_values_for_v46_guard(observation.get(key))
        if values:
            return float(sum(values))
    return 0.0


def _bool_mask_value(mask: Any | None, index: int, default: bool = True) -> bool:
    if mask is None:
        return bool(default)
    if isinstance(mask, torch.Tensor):
        flat = mask.detach().cpu().reshape(-1)
        if index >= int(flat.numel()):
            return bool(default)
        return bool(flat[index].item())
    if isinstance(mask, np.ndarray):
        flat = mask.reshape(-1)
        if index >= int(flat.size):
            return bool(default)
        return bool(flat[index])
    try:
        return bool(list(mask)[index])
    except Exception:
        return bool(default)


def _int_vector_value(values: Any, index: int, default: int = 0) -> int:
    if isinstance(values, torch.Tensor):
        flat = values.detach().cpu().reshape(-1)
        if index < int(flat.numel()):
            return int(flat[index].item())
        return int(default)
    if isinstance(values, np.ndarray):
        flat = values.reshape(-1)
        if index < int(flat.size):
            return int(flat[index])
        return int(default)
    try:
        return int(list(values)[index])
    except Exception:
        return int(default)


def _float_vector_value(values: Any, index: int, default: float = 0.0) -> float:
    if isinstance(values, torch.Tensor):
        flat = values.detach().cpu().reshape(-1)
        if index < int(flat.numel()):
            parsed = _float_or_none(flat[index].item())
            return float(default) if parsed is None else float(parsed)
        return float(default)
    if isinstance(values, np.ndarray):
        flat = values.reshape(-1)
        if index < int(flat.size):
            parsed = _float_or_none(flat[index])
            return float(default) if parsed is None else float(parsed)
        return float(default)
    try:
        parsed = _float_or_none(list(values)[index])
    except Exception:
        parsed = None
    return float(default) if parsed is None else float(parsed)


def _build_v48_highq_release_alignment_payload(
    *,
    observations: list[dict[str, Any]],
    tls_ids: list[str],
    selected_release_readiness: Any,
    best_release_readiness: Any,
    selected_unserved_need_max: Any,
    decision_eligible_mask: Any | None = None,
    actor_eligible_mask: Any | None = None,
    queue_threshold: float = V48_HIGHQ_RELEASE_ALIGNMENT_QUEUE_THRESHOLD,
    gap_threshold: float = V48_HIGHQ_RELEASE_ALIGNMENT_GAP_THRESHOLD,
    unserved_threshold: float = V48_HIGHQ_RELEASE_ALIGNMENT_UNSERVED_THRESHOLD,
    penalty_scale: float = V48_HIGHQ_RELEASE_ALIGNMENT_PENALTY_SCALE,
    max_penalty: float = V48_HIGHQ_RELEASE_ALIGNMENT_MAX_PENALTY,
) -> dict[str, np.ndarray]:
    observations_by_tls = {str(row.get("tls_id", "")): dict(row) for row in observations or []}
    guard_values: list[float] = []
    trigger_flags: list[float] = []
    queue_values: list[float] = []
    gap_values: list[float] = []
    for idx, tls_id in enumerate([str(value) for value in tls_ids]):
        observation = observations_by_tls.get(str(tls_id), {})
        queue_value = _observation_queue_total_for_v46_guard(observation)
        selected_readiness = _float_vector_value(selected_release_readiness, idx, default=0.0)
        best_readiness = _float_vector_value(best_release_readiness, idx, default=selected_readiness)
        unserved_need = _float_vector_value(selected_unserved_need_max, idx, default=0.0)
        gap_value = max(0.0, float(best_readiness) - float(selected_readiness))
        eligible = _bool_mask_value(decision_eligible_mask, idx, default=True) and _bool_mask_value(actor_eligible_mask, idx, default=True)
        triggered = bool(eligible and queue_value >= float(queue_threshold) and gap_value > float(gap_threshold) and unserved_need >= float(unserved_threshold))
        penalty_value = -min(float(max_penalty), float(penalty_scale) * gap_value) if triggered else 0.0
        guard_values.append(float(penalty_value))
        trigger_flags.append(1.0 if triggered else 0.0)
        queue_values.append(float(queue_value))
        gap_values.append(float(gap_value))
    return {"guard_values": np.asarray(guard_values, dtype=np.float32), "trigger_flags": np.asarray(trigger_flags, dtype=np.float32), "queue_values": np.asarray(queue_values, dtype=np.float32), "gap_values": np.asarray(gap_values, dtype=np.float32)}


def _build_v48_highq_release_alignment_payload_from_compact_summary(
    *,
    observations: list[dict[str, Any]],
    tls_ids: list[str],
    compact_candidate_summary: Any,
    cand_mask: Any,
    selected_action_idx: Any,
    movement_tokens: Any | None = None,
    movement_token_mask: Any | None = None,
    candidate_movement_mask: Any | None = None,
    decision_eligible_mask: Any | None = None,
    actor_eligible_mask: Any | None = None,
) -> dict[str, np.ndarray]:
    if compact_candidate_summary is None:
        if movement_tokens is None or movement_token_mask is None or candidate_movement_mask is None:
            raise RuntimeError("v48 highq release alignment requires compact_candidate_summary or movement tensors for recomputation.")
        summary = compute_compact_candidate_traffic_summary(
            movement_tokens=torch.as_tensor(movement_tokens).detach().float(),
            movement_token_mask=torch.as_tensor(movement_token_mask).detach().to(dtype=torch.bool),
            candidate_movement_mask=torch.as_tensor(candidate_movement_mask).detach().to(dtype=torch.bool),
        ).detach().float().cpu()
    else:
        summary = torch.as_tensor(compact_candidate_summary).detach().float().cpu()
    if summary.dim() != 3 or int(summary.shape[-1]) < 5:
        raise RuntimeError(f"v48 highq release alignment requires compact_candidate_summary shape [N,K,>=5], got {tuple(summary.shape)}.")
    mask = torch.as_tensor(cand_mask).detach().cpu().to(dtype=torch.bool)
    if tuple(mask.shape) != tuple(summary.shape[:2]):
        raise RuntimeError(f"v48 highq release alignment cand_mask shape mismatch: mask={tuple(mask.shape)}, summary={tuple(summary.shape)}.")
    selected = torch.as_tensor(selected_action_idx).detach().cpu().to(dtype=torch.long).reshape(-1)
    if int(selected.numel()) != int(summary.shape[0]):
        raise RuntimeError(f"v48 highq release alignment selected_action_idx shape mismatch: selected={tuple(selected.shape)}, N={int(summary.shape[0])}.")
    selected = selected.clamp(min=0, max=max(0, int(summary.shape[1]) - 1))
    release = summary[..., 4]
    unserved = summary[..., 2]
    selected_release = release.gather(1, selected[:, None]).squeeze(1).numpy()
    selected_unserved = unserved.gather(1, selected[:, None]).squeeze(1).numpy()
    masked_release = release.masked_fill(~mask, float("-inf"))
    best_release = masked_release.max(dim=1).values
    best_release = torch.where(torch.isfinite(best_release), best_release, torch.as_tensor(selected_release))
    return _build_v48_highq_release_alignment_payload(observations=observations, tls_ids=tls_ids, selected_release_readiness=selected_release, best_release_readiness=best_release.numpy(), selected_unserved_need_max=selected_unserved, decision_eligible_mask=decision_eligible_mask, actor_eligible_mask=actor_eligible_mask)


def _build_v46_highq_keep_guard_payload(
    *,
    observations: list[dict[str, Any]],
    tls_ids: list[str],
    selected_phase_ids: Any,
    current_phase_by_tls: dict[str, int],
    phase_hold_steps_by_tls: dict[str, int],
    decision_eligible_mask: Any | None = None,
    actor_eligible_mask: Any | None = None,
    queue_threshold: float = V46_HIGHQ_KEEP_GUARD_QUEUE_THRESHOLD,
    min_hold_decisions: int = V46_HIGHQ_KEEP_GUARD_MIN_HOLD_DECISIONS,
    penalty: float = V46_HIGHQ_KEEP_GUARD_PENALTY,
) -> dict[str, np.ndarray]:
    observations_by_tls = {str(row.get("tls_id", "")): dict(row) for row in observations or []}
    guard_values: list[float] = []
    trigger_flags: list[float] = []
    queue_values: list[float] = []
    for idx, tls_id in enumerate([str(value) for value in tls_ids]):
        observation = observations_by_tls.get(str(tls_id), {})
        queue_value = _observation_queue_total_for_v46_guard(observation)
        selected_phase_id = _int_vector_value(selected_phase_ids, idx, default=-1)
        current_phase_id = int(
            current_phase_by_tls.get(
                str(tls_id),
                int(observation.get("current_phase_id", selected_phase_id) or selected_phase_id),
            )
        )
        hold_steps = int(phase_hold_steps_by_tls.get(str(tls_id), 0) or 0)
        eligible = _bool_mask_value(decision_eligible_mask, idx, default=True) and _bool_mask_value(
            actor_eligible_mask,
            idx,
            default=True,
        )
        triggered = bool(
            eligible
            and queue_value >= float(queue_threshold)
            and selected_phase_id == current_phase_id
            and hold_steps >= int(min_hold_decisions)
        )
        guard_values.append(float(penalty) if triggered else 0.0)
        trigger_flags.append(1.0 if triggered else 0.0)
        queue_values.append(float(queue_value))
    return {
        "guard_values": np.asarray(guard_values, dtype=np.float32),
        "trigger_flags": np.asarray(trigger_flags, dtype=np.float32),
        "queue_values": np.asarray(queue_values, dtype=np.float32),
    }


def _build_neighbor_global_context_for_critic(
    *,
    critic_context_mode: str,
    observations: list[dict[str, Any]],
    tls_ids: list[str],
    tls_static_contexts: dict[str, Any],
    lane_metric_snapshot: dict[str, dict[str, float]] | None,
    device: torch.device,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    if critic_context_mode not in (
        CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1,
        CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48,
    ):
        return None, {}
    pressure_by_tls: dict[str, Any] = {}
    snapshot = dict(lane_metric_snapshot or {})
    if snapshot:
        for tls_id in tls_ids:
            context = tls_static_contexts.get(str(tls_id))
            if context is None:
                continue
            pressure_by_tls[str(tls_id)] = _build_tls_pressure_snapshot_from_parts(
                tls_id=str(tls_id),
                controlled_lanes=list(getattr(context, "unique_controlled_lanes", []) or []),
                controlled_links=list(getattr(context, "controlled_links", []) or []),
                lane_metric_snapshot=snapshot,
            )
    return build_neighbor_global_summary_context(
        observations=observations,
        mode=critic_context_mode,
        tls_ids=tls_ids,
        pressure_by_tls=pressure_by_tls,
        high_queue_threshold=V46_HIGHQ_KEEP_GUARD_QUEUE_THRESHOLD,
        device=device,
    )


def _build_tls_unicorn_queue_snapshot_from_parts(
    *,
    tls_id: str,
    controlled_lanes: list[str],
    controlled_links: list,
    lane_metric_snapshot: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    del tls_id
    if lane_metric_snapshot is None:
        return {
            "available": False,
            "reason": "lane_metric_snapshot_unavailable",
            "normalized_in_queue": 0.0,
            "normalized_out_queue": 0.0,
            "normalized_total_queue": 0.0,
            "unicorn_total_queue": 0.0,
            "incoming_queue_total": 0.0,
            "outgoing_queue_total": 0.0,
            "incoming_lane_count": 0,
            "outgoing_lane_count": 0,
            "missing_outgoing_lane_count": 0,
        }
    if not controlled_lanes and not controlled_links:
        return {
            "available": False,
            "reason": "controlled_lanes_or_links_unavailable",
            "normalized_in_queue": 0.0,
            "normalized_out_queue": 0.0,
            "normalized_total_queue": 0.0,
            "unicorn_total_queue": 0.0,
            "incoming_queue_total": 0.0,
            "outgoing_queue_total": 0.0,
            "incoming_lane_count": 0,
            "outgoing_lane_count": 0,
            "missing_outgoing_lane_count": 0,
        }

    incoming_to_outgoing: dict[str, list[str]] = {}
    for signal_links in controlled_links:
        for link in signal_links or []:
            if not isinstance(link, (list, tuple)) or len(link) < 2:
                continue
            in_lane = str(link[0] or "")
            out_lane = str(link[1] or "")
            if not in_lane:
                continue
            if out_lane:
                incoming_to_outgoing.setdefault(in_lane, []).append(out_lane)

    incoming_lanes = list(dict.fromkeys(controlled_lanes or incoming_to_outgoing.keys()))
    outgoing_lanes = list(
        dict.fromkeys(
            out_lane
            for lanes in incoming_to_outgoing.values()
            for out_lane in lanes
            if out_lane
        )
    )
    if not incoming_lanes:
        return {
            "available": False,
            "reason": "incoming_lanes_unavailable",
            "normalized_in_queue": 0.0,
            "normalized_out_queue": 0.0,
            "normalized_total_queue": 0.0,
            "unicorn_total_queue": 0.0,
            "incoming_queue_total": 0.0,
            "outgoing_queue_total": 0.0,
            "incoming_lane_count": 0,
            "outgoing_lane_count": len(outgoing_lanes),
            "missing_outgoing_lane_count": 0,
        }

    incoming_queue_total = 0.0
    for incoming_lane in incoming_lanes:
        incoming_value = _resolve_snapshot_queue_metric(
            incoming_lane,
            lane_metric_snapshot=lane_metric_snapshot,
        )
        if incoming_value is not None:
            incoming_queue_total += float(incoming_value)

    outgoing_queue_total = 0.0
    missing_outgoing_lane_count = 0
    for outgoing_lane in outgoing_lanes:
        outgoing_value = _resolve_snapshot_queue_metric(
            outgoing_lane,
            lane_metric_snapshot=lane_metric_snapshot,
        )
        if outgoing_value is None:
            missing_outgoing_lane_count += 1
            continue
        outgoing_queue_total += float(outgoing_value)

    denominator = max(1.0, float(len(incoming_lanes) + len(outgoing_lanes)))
    raw_total_queue = incoming_queue_total + outgoing_queue_total
    normalized_in_queue = incoming_queue_total / denominator
    normalized_out_queue = outgoing_queue_total / denominator
    normalized_total_queue = raw_total_queue / denominator
    return {
        "available": True,
        "reason": "",
        "normalized_in_queue": float(normalized_in_queue),
        "normalized_out_queue": float(normalized_out_queue),
        "normalized_total_queue": float(normalized_total_queue),
        "unicorn_total_queue": float(raw_total_queue),
        "incoming_queue_total": float(incoming_queue_total),
        "outgoing_queue_total": float(outgoing_queue_total),
        "incoming_lane_count": len(incoming_lanes),
        "outgoing_lane_count": len(outgoing_lanes),
        "missing_outgoing_lane_count": int(missing_outgoing_lane_count),
    }


def _compute_sumo_default_wait_snapshot(
    *,
    tls_ids: list[str],
    vehicle_wait_tracker: dict[str, dict[str, float]],
) -> dict[str, Any]:
    values: dict[str, float] = {}
    for tls_id in tls_ids:
        try:
            controlled_lanes = [
                str(lane_id)
                for lane_id in (traci.trafficlight.getControlledLanes(str(tls_id)) or [])
                if str(lane_id)
            ]
        except Exception:
            return {
                "available": False,
                "reason": f"controlled_lanes_unavailable:{tls_id}",
                "values": {},
            }
        if not controlled_lanes:
            return {
                "available": False,
                "reason": f"controlled_lanes_empty:{tls_id}",
                "values": {},
            }
        wait_time_per_lane: list[float] = []
        for lane_id in controlled_lanes:
            try:
                veh_list = list(traci.lane.getLastStepVehicleIDs(lane_id) or [])
            except Exception:
                return {
                    "available": False,
                    "reason": f"lane_vehicle_ids_unavailable:{lane_id}",
                    "values": {},
                }
            wait_time = 0.0
            for veh in veh_list:
                try:
                    veh_lane = str(traci.vehicle.getLaneID(veh))
                    acc = float(traci.vehicle.getAccumulatedWaitingTime(veh))
                except Exception:
                    return {
                        "available": False,
                        "reason": f"vehicle_wait_unavailable:{veh}",
                        "values": {},
                    }
                if veh not in vehicle_wait_tracker:
                    vehicle_wait_tracker[veh] = {veh_lane: acc}
                else:
                    vehicle_wait_tracker[veh][veh_lane] = acc - sum(
                        vehicle_wait_tracker[veh][lane]
                        for lane in vehicle_wait_tracker[veh].keys()
                        if lane != veh_lane
                    )
                wait_time += float(vehicle_wait_tracker[veh][veh_lane])
            wait_time_per_lane.append(wait_time)
        values[str(tls_id)] = float(sum(wait_time_per_lane) / 100.0)
    return {
        "available": True,
        "reason": "",
        "values": values,
    }


def _make_tripinfo_output_path(*, scope: str, scenario: str, seed: int) -> Path:
    scenario_token = "".join(
        ch if ch.isalnum() or ch in {"_", "-"} else "_"
        for ch in str(scenario)
    ).strip("_")
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".xml",
        prefix=f"second_{scope}_{scenario_token}_{int(seed)}_",
    ) as handle:
        path = Path(handle.name)
    if path.exists():
        path.unlink()
    return path




def _hash_file(path: Path | None) -> str:
    if path is None or not path.exists():
        return ''
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _semicolon_join(values: list[Path | str]) -> str:
    return ';'.join(str(value) for value in values if value)


def _hash_paths(paths: list[Path]) -> str:
    return ';'.join(_hash_file(path) for path in paths if path and path.exists())


def _parse_sumocfg_bundle(sumocfg_path: Path | None) -> tuple[Path | None, list[Path]]:
    if sumocfg_path is None or not sumocfg_path.exists():
        return None, []
    root = ET.parse(str(sumocfg_path)).getroot()
    input_node = root.find('input')
    if input_node is None:
        return None, []
    net_path = None
    route_paths: list[Path] = []
    net_file_node = input_node.find('net-file')
    if net_file_node is not None and net_file_node.attrib.get('value'):
        net_path = (sumocfg_path.parent / net_file_node.attrib['value']).resolve()
    route_files_node = input_node.find('route-files')
    if route_files_node is not None and route_files_node.attrib.get('value'):
        for raw_value in route_files_node.attrib['value'].split(','):
            text = raw_value.strip()
            if text:
                route_paths.append((sumocfg_path.parent / text).resolve())
    return net_path, route_paths


def _preserve_bundle_file(bundle_dir: Path, source_path: Path | None) -> Path | None:
    if source_path is None or not source_path.exists():
        return None
    bundle_dir.mkdir(parents=True, exist_ok=True)
    target = bundle_dir / source_path.name
    shutil.copy2(source_path, target)
    return target.resolve()


def _upsert_episode_artifact_manifest(manifest_path: Path, row: dict[str, Any]) -> None:
    existing_rows = load_csv_rows(manifest_path)
    key = (
        str(row.get('run_name') or ''),
        str(row.get('scenario') or ''),
        str(row.get('split') or ''),
        str(row.get('episode') or ''),
    )
    kept = []
    for existing in existing_rows:
        existing_key = (
            str(existing.get('run_name') or ''),
            str(existing.get('scenario') or ''),
            str(existing.get('split') or ''),
            str(existing.get('episode') or ''),
        )
        if existing_key != key:
            kept.append(existing)
    kept.append({field: row.get(field, '') for field in RAW_ARTIFACT_MANIFEST_FIELDS})
    write_csv(manifest_path, RAW_ARTIFACT_MANIFEST_FIELDS, kept)


def _normalize_raw_artifact_policy(raw_artifact_policy: str) -> str:
    normalized_policy = str(raw_artifact_policy).strip().lower()
    if normalized_policy not in RAW_ARTIFACT_POLICIES:
        raise ValueError(f"Unsupported raw_artifact_policy: {raw_artifact_policy!r}")
    return normalized_policy


def _normalize_checkpoint_policy(checkpoint_policy: str) -> str:
    normalized_policy = str(checkpoint_policy).strip().lower()
    if normalized_policy not in CHECKPOINT_POLICIES:
        raise ValueError(f"Unsupported checkpoint_policy: {checkpoint_policy!r}")
    return normalized_policy


def checkpoint_policy_saves_last(checkpoint_policy: str) -> bool:
    return _normalize_checkpoint_policy(checkpoint_policy) in CHECKPOINT_POLICIES






def checkpoint_policy_saves_periodic(checkpoint_policy: str) -> bool:
    return _normalize_checkpoint_policy(checkpoint_policy) == "last_periodic"


def periodic_checkpoint_interval(checkpoint_policy: str) -> int:
    if not checkpoint_policy_saves_periodic(checkpoint_policy):
        return 0
    return DEFAULT_PERIODIC_CHECKPOINT_INTERVAL


def resolve_periodic_checkpoint_dir(checkpoint: str) -> str:
    if not checkpoint:
        return ""
    return str(Path(checkpoint).with_name("periodic_checkpoints"))


def resolve_periodic_checkpoint_path(checkpoint: str, *, completed_episodes: int) -> str:
    checkpoint_dir = resolve_periodic_checkpoint_dir(checkpoint)
    if not checkpoint_dir:
        return ""
    return str(Path(checkpoint_dir) / f"checkpoint_ep{int(completed_episodes):03d}.pt")






def _should_write_train_reward_factor_trace(actor_arch_or_variant: str | None) -> bool:
    normalized = str(actor_arch_or_variant or "").strip().lower()
    return normalized not in {
        "relation_conditioned_set_candidate_actor_v82",
        "v82_relation_conditioned_set_v1",
        "role_decomposed_candidate_actor_v84",
        V84_ROLE_DECOMPOSED_ACTOR_VARIANT,
        "antisymmetric_pairwise_candidate_actor_v85",
        V85_ANTISYMMETRIC_PAIRWISE_ACTOR_VARIANT,
        "contextual_absolute_candidate_utility_actor_v86",
        V86_CONTEXTUAL_ABSOLUTE_CANDIDATE_UTILITY_VARIANT,
        "identifiable_candidate_advantage_critic_v87",
        V87_IDENTIFIABLE_CANDIDATE_ADVANTAGE_VARIANT,
        "policy_consistent_candidate_advantage_critic_v88",
        V88_POLICY_CONSISTENT_CANDIDATE_ADVANTAGE_VARIANT,
        "adjacent_coma_candidate_q_critic_v89",
        V89_ADJACENT_COMA_CANDIDATE_Q_VARIANT,
        "adjacent_baseline_candidate_advantage_critic_v90",
        V90_ADJACENT_BASELINE_CANDIDATE_ADVANTAGE_VARIANT,
        V91_MINIMAL_JOINT_DUELING_VARIANT,
        V92_UNIFIED_LOCAL_CANDIDATE_UTILITY_DUELING_VARIANT,
        V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT,
        V94_EVENT_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V95_ELIGIBILITY_ALIGNED_DECOUPLED_ACTOR_VALUE_VARIANT,
        V96_EXPLICIT_NONDUPLICATED_REWARD_COMPOSITION_VARIANT,
        V97_CONTEXT_CONDITIONED_HOLD_INTERACTION_VARIANT,
        V97R_PAIRED_INIT_CONTEXT_CONDITIONED_HOLD_VARIANT,
    }


def _should_write_train_reward_factor_trace_for_variant(
    *,
    actor_arch: str | None,
    candidate_structure_variant: str | None,
) -> bool:
    if (
        str(candidate_structure_variant or "").strip().lower()
        in ACTOR_DECISION_EVENT_VARIANTS
    ):
        return False
    return _should_write_train_reward_factor_trace(actor_arch)





def compute_candidate_logit_diagnostics(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
) -> dict[str, float]:
    logits_tensor = torch.as_tensor(logits).detach().float()
    mask = torch.as_tensor(cand_mask, device=logits_tensor.device, dtype=torch.bool)
    valid_logits = logits_tensor[mask]
    if valid_logits.numel() > 0:
        candidate_logits_mean = float(valid_logits.mean().item())
        candidate_logits_std = float(valid_logits.std(unbiased=False).item())
    else:
        candidate_logits_mean = 0.0
        candidate_logits_std = 0.0
    if int(logits_tensor.shape[1]) > 1:
        masked_logits = logits_tensor.masked_fill(~mask, -1.0e9)
        top2 = torch.topk(masked_logits, k=2, dim=1).values
        valid_count = mask.sum(dim=1)
        top2_margin = torch.where(
            valid_count >= 2,
            top2[:, 0] - top2[:, 1],
            torch.zeros_like(top2[:, 0]),
        )
        finite_top2_margin = top2_margin[torch.isfinite(top2_margin)]
        if finite_top2_margin.numel() > 0:
            candidate_logits_top2_margin_mean = float(
                finite_top2_margin.mean().item()
            )
            candidate_logits_top2_margin_std = float(
                finite_top2_margin.std(unbiased=False).item()
            )
        else:
            candidate_logits_top2_margin_mean = 0.0
            candidate_logits_top2_margin_std = 0.0
    else:
        candidate_logits_top2_margin_mean = 0.0
        candidate_logits_top2_margin_std = 0.0
    candidate_mask_valid_ratio = float(mask.float().mean().item()) if mask.numel() else 0.0
    return {
        "candidate_logits_mean": candidate_logits_mean,
        "candidate_logits_std": candidate_logits_std,
        "candidate_logits_top2_margin_mean": candidate_logits_top2_margin_mean,
        "candidate_logits_top2_margin_std": candidate_logits_top2_margin_std,
        "candidate_mask_valid_ratio": candidate_mask_valid_ratio,
    }


def _delete_temp_raw_artifact(path: Path) -> str:
    if not path.exists():
        return "missing"
    try:
        path.unlink()
    except OSError as exc:
        return f"failed:{type(exc).__name__}"
    return "deleted"


def preserve_episode_raw_artifacts(
    *,
    episode_metrics_csv: str | None,
    split: str,
    episode: int,
    tripinfo_output: Path,
    lanearea_output_paths: list[Path],
    raw_artifact_policy: str = "all",
    preserve_selected_artifacts: bool = False,
    metric_source: str = "",
    scenario: str | None = None,
    seed: int | None = None,
    episode_seed_mode: str | None = None,
    episode_duration: float | None = None,
    sumocfg_path: str | Path | None = None,
    notes: str = '',
) -> dict[str, Any]:
    normalized_policy = _normalize_raw_artifact_policy(raw_artifact_policy)
    run_dir = Path(episode_metrics_csv).resolve().parent if episode_metrics_csv else None
    manifest_path = (
        run_dir / 'episode_artifact_manifest.csv'
        if run_dir is not None and normalized_policy != "none"
        else None
    )
    copy_artifacts = normalized_policy == "all" or (
        normalized_policy == "selected" and bool(preserve_selected_artifacts)
    )
    artifact_copy_status = (
        "copied"
        if copy_artifacts
        else "selected_skipped"
        if normalized_policy == "selected"
        else "manifest_only"
        if normalized_policy == "manifest_only"
        else "not_requested"
    )
    preserved_tripinfo = ''
    preserved_laneareas = []
    preserved_sumocfg = None
    preserved_net = None
    preserved_routes: list[Path] = []
    tripinfo_temp_path = str(tripinfo_output.resolve()) if tripinfo_output.exists() else str(tripinfo_output)
    lanearea_temp_paths = [
        str(path.resolve()) if path.exists() else str(path)
        for path in lanearea_output_paths
    ]
    if copy_artifacts and run_dir is not None:
        artifact_dir = run_dir / 'episode_artifacts'
        artifact_dir.mkdir(parents=True, exist_ok=True)
        if tripinfo_output.exists():
            tripinfo_target = artifact_dir / f'{split}_episode_{int(episode)}_tripinfo.xml'
            shutil.copy2(tripinfo_output, tripinfo_target)
            preserved_tripinfo = str(tripinfo_target.resolve())
        for index, lanearea_output_path in enumerate(lanearea_output_paths):
            if not lanearea_output_path.exists():
                continue
            lanearea_target = artifact_dir / f'{split}_episode_{int(episode)}_lanearea_{int(index)}.xml'
            shutil.copy2(lanearea_output_path, lanearea_target)
            preserved_laneareas.append(str(lanearea_target.resolve()))

        resolved_sumocfg = Path(sumocfg_path).resolve() if sumocfg_path else None
        net_file_path, route_file_paths = _parse_sumocfg_bundle(resolved_sumocfg)
        bundle_dir = artifact_dir / 'scenario_bundle'
        preserved_sumocfg = _preserve_bundle_file(bundle_dir, resolved_sumocfg)
        preserved_net = _preserve_bundle_file(bundle_dir, net_file_path)
        preserved_routes = [
            preserve
            for preserve in (
                _preserve_bundle_file(bundle_dir, route_path)
                for route_path in route_file_paths
            )
            if preserve is not None
        ]

    tripinfo_delete_status = _delete_temp_raw_artifact(tripinfo_output)
    lanearea_delete_statuses = [
        _delete_temp_raw_artifact(path) for path in lanearea_output_paths
    ]

    if manifest_path is None:
        return {
            'tripinfo_path': preserved_tripinfo,
            'lanearea_paths': preserved_laneareas,
            'manifest_path': '',
            'tripinfo_delete_status': tripinfo_delete_status,
            'lanearea_delete_statuses': lanearea_delete_statuses,
        }

    note_parts = [str(notes or '').strip()]
    if preserved_tripinfo:
        note_parts.append('tripinfo_preserved')
    else:
        note_parts.append('tripinfo_not_copied')
    if preserved_laneareas:
        note_parts.append('lanearea_preserved')
    else:
        note_parts.append('lanearea_not_copied')
    if episode_seed_mode:
        note_parts.append(f'episode-seed-mode={episode_seed_mode}')
    note_parts.append(f'artifact_copy_status={artifact_copy_status}')

    manifest_row = {
        'project': 'candidate',
        'model': DEFAULT_CANDIDATE_MODEL_NAME,
        'simulator': 'sumo',
        'run_name': run_dir.name,
        'scenario': str(scenario or ''),
        'seed': '' if seed is None else int(seed),
        'split': str(split),
        'episode': int(episode),
        'episode_seed': '' if seed is None else int(seed),
        'episode_seed_mode': str(episode_seed_mode or ''),
        'episode_duration': '' if episode_duration is None else round(float(episode_duration), 6),
        'raw_artifact_policy': normalized_policy,
        'artifact_copy_status': artifact_copy_status,
        'tripinfo_temp_path': tripinfo_temp_path,
        'lanearea_temp_paths': _semicolon_join(lanearea_temp_paths),
        'tripinfo_parse_status': 'parsed' if tripinfo_temp_path else 'missing',
        'lanearea_parse_status': 'parsed' if lanearea_temp_paths else 'missing',
        'tripinfo_delete_status': tripinfo_delete_status,
        'lanearea_delete_statuses': _semicolon_join(lanearea_delete_statuses),
        'metric_source': str(metric_source or ''),
        'tripinfo_xml_path': preserved_tripinfo,
        'tripinfo_xml_hash': _hash_file(Path(preserved_tripinfo)) if preserved_tripinfo else '',
        'lanearea_xml_paths': _semicolon_join(preserved_laneareas),
        'lanearea_xml_hashes': _hash_paths([Path(path) for path in preserved_laneareas]),
        'sumocfg_path': str(preserved_sumocfg) if preserved_sumocfg is not None else '',
        'sumocfg_hash': _hash_file(preserved_sumocfg),
        'net_file_path': str(preserved_net) if preserved_net is not None else '',
        'net_file_hash': _hash_file(preserved_net),
        'route_file_paths': _semicolon_join(preserved_routes),
        'route_file_hashes': _hash_paths(preserved_routes),
        'raw_artifact_status': artifact_copy_status,
        'notes': '; '.join(part for part in note_parts if part),
    }
    _upsert_episode_artifact_manifest(manifest_path, manifest_row)
    return {
        'tripinfo_path': preserved_tripinfo,
        'lanearea_paths': preserved_laneareas,
        'manifest_path': str(manifest_path.resolve()),
        'tripinfo_delete_status': tripinfo_delete_status,
        'lanearea_delete_statuses': lanearea_delete_statuses,
    }

def _candidate_metric_source(row: dict[str, Any]) -> str:
    sources = ["sumo_tripinfo"]
    if row.get("sumo_metric_profile") == BASELINE_PORTABLE_SUMO_FOUR_METRIC_PROFILE:
        sources.append("runtime_controlled_lane_aq")
    if row.get("lanearea_average_speed") is not None:
        sources.append("sumo_lanearea")
    sources.append("step_counters")
    return "+".join(sources)


def _append_candidate_episode_metric_row(
    *,
    csv_path: str | None,
    scenario: str,
    seed: int,
    episode: int,
    split: str,
    row: dict[str, Any],
    notes: str,
) -> None:
    if not csv_path:
        return
    completed_vehicle_count = int(
        row.get("completed_tripinfo_count")
        if row.get("completed_tripinfo_count") is not None
        else row.get("throughput")
        if row.get("throughput") is not None
        else row.get("throughput_vehicle_count") or row.get("arrived_vehicle_count") or 0
    )
    unfinished_vehicle_count = int(
        row.get("unfinished_tripinfo_count")
        if row.get("unfinished_tripinfo_count") is not None
        else max(0, int(row.get("all_tripinfo_count") or 0) - completed_vehicle_count)
    )
    observed_vehicle_count = int(
        row.get("observed_vehicle_count")
        if row.get("observed_vehicle_count") is not None
        else row.get("all_tripinfo_count")
        if row.get("all_tripinfo_count") is not None
        else completed_vehicle_count + unfinished_vehicle_count
    )
    metric_status = normalize_completion_rate_fields(
        {
            **row,
            "completed_vehicle_count": completed_vehicle_count,
            "unfinished_vehicle_count": unfinished_vehicle_count,
            "observed_vehicle_count": observed_vehicle_count,
        }
    )
    completion_rate = metric_status.get("completion_rate")
    row.update(metric_status)
    row = attach_libsignal_auxiliary_metrics(
        row,
        libsignal_queue=row.get("libsignal_queue"),
        libsignal_delay=row.get("libsignal_delay"),
    )
    note_parts = [str(notes)]
    if row.get("lanearea_average_speed") is not None:
        note_parts.append(
            "average_speed uses tripinfo routeLength/duration; lanearea_average_speed is preserved separately"
        )
    unified_row = build_unified_episode_metric_row(
        project="candidate",
        model=DEFAULT_CANDIDATE_MODEL_NAME,
        simulator="sumo",
        scenario=str(scenario),
        seed=int(seed),
        episode=int(episode),
        split=str(split),
        average_travel_time=row.get("average_travel_time"),
        throughput=row.get("throughput"),
        average_waiting_time=row.get("average_waiting_time"),
        average_speed=row.get("average_speed"),
        completed_vehicle_count=completed_vehicle_count,
        observed_vehicle_count=observed_vehicle_count,
        unfinished_vehicle_count=unfinished_vehicle_count,
        completion_rate=completion_rate,
        all_tripinfo_count=row.get("all_tripinfo_count"),
        completed_tripinfo_count=row.get("completed_tripinfo_count"),
        unfinished_tripinfo_count=row.get("unfinished_tripinfo_count"),
        completed_average_waiting_time=row.get("completed_average_waiting_time"),
        metric_source=_candidate_metric_source(row),
        metric_parse_seconds=row.get("metric_parse_seconds"),
        episode_total_seconds=row.get("total_wall_time_sec"),
        training_update_seconds=row.get("training_update_seconds"),
        env_seconds=row.get("env_seconds"),
        notes="; ".join(part for part in note_parts if part),
        extra={
            "experiment_label": row.get("experiment_label")
            or row.get("reward_experiment_label"),
            "sumo_metric_profile": row.get("sumo_metric_profile"),
            "reward_mode": row.get("reward_mode"),
            "base_seed": row.get("base_seed"),
            "episode_seed": row.get("episode_seed", seed),
            "episode_seed_mode": row.get("episode_seed_mode"),
            "sumo_seed": row.get("sumo_seed", seed),
            "sumo_steps_per_decision": row.get("sumo_steps_per_decision"),
            "episode_decision_count": row.get("episode_decision_count"),
            "completion_rate_valid": row.get("completion_rate_valid"),
            "completion_rate_status": row.get("completion_rate_status"),
            "completion_rate_denominator": row.get("completion_rate_denominator"),
            "metric_consistency_warning": row.get("metric_consistency_warning"),
            "expected_vehicle_count": row.get("expected_vehicle_count"),
            "lanearea_average_speed": row.get("lanearea_average_speed"),
            "average_queue_length": row.get("average_queue_length"),
            "total_waiting_time": row.get("total_waiting_time"),
            "halting_vehicles": row.get("halting_vehicles"),
            "delay": row.get("delay"),
            "phase_switch_frequency": row.get("phase_switch_frequency"),
            "libsignal_travel_time": row.get("libsignal_travel_time"),
            "libsignal_throughput": row.get("libsignal_throughput"),
            "libsignal_queue": row.get("libsignal_queue"),
            "libsignal_delay": row.get("libsignal_delay"),
        },
    )
    append_unified_episode_metric_row(csv_path, unified_row)


def _build_libsignal_accumulator(
    tls_static_contexts: dict[str, Any] | None,
) -> LibSignalAuxiliaryMetricAccumulator | None:
    lane_groups = {
        str(tls_id): list(getattr(static_context, "unique_controlled_lanes", ()) or ())
        for tls_id, static_context in dict(tls_static_contexts or {}).items()
        if getattr(static_context, "unique_controlled_lanes", None)
    }
    if not lane_groups:
        return None
    return LibSignalAuxiliaryMetricAccumulator(lane_groups)


def _observe_libsignal_lane_snapshot(
    accumulator: LibSignalAuxiliaryMetricAccumulator | None,
    *,
    tls_static_contexts: dict[str, Any] | None,
    lane_metric_snapshot: dict[str, dict[str, float]] | None,
) -> LibSignalAuxiliaryMetricAccumulator | None:
    if not lane_metric_snapshot:
        return accumulator
    resolved_accumulator = accumulator or _build_libsignal_accumulator(tls_static_contexts)
    if resolved_accumulator is not None:
        resolved_accumulator.observe_lane_metric_snapshot(lane_metric_snapshot)
    return resolved_accumulator


def _build_step_traffic_counter() -> dict[str, int]:
    return {
        "arrived_vehicle_count": 0,
        "departed_vehicle_count": 0,
        "starting_teleport_count": 0,
        "ending_teleport_count": 0,
        "collision_vehicle_count": 0,
        "emergency_brake_vehicle_count": 0,
    }


def _merge_episode_traffic_metrics(
    *,
    step_traffic_counter: dict[str, int],
    tripinfo_metrics: dict[str, Any] | None = None,
    lanearea_metrics: dict[str, Any] | None = None,
    phase_switch_frequency: float | None = None,
    runtime_episode_metrics: dict[str, Any] | None = None,
):
    baseline_metrics = merge_metric_dicts(
        runtime_episode_metrics,
        tripinfo_metrics,
        lanearea_metrics,
        {"phase_switch_frequency": phase_switch_frequency},
    )

    def _metric_float(key: str) -> float:
        value = baseline_metrics.get(key)
        return float(value) if value is not None else 0.0

    return {
        "queue_vehicle_count": _metric_float("halting_vehicles"),
        "total_waiting_time_sec": _metric_float("total_waiting_time"),
        "vehicle_time_loss_sec": _metric_float("delay"),
        "arrived_vehicle_count": int(step_traffic_counter["arrived_vehicle_count"]),
        "departed_vehicle_count": int(step_traffic_counter["departed_vehicle_count"]),
        "starting_teleport_count": int(step_traffic_counter["starting_teleport_count"]),
        "ending_teleport_count": int(step_traffic_counter["ending_teleport_count"]),
        "collision_vehicle_count": int(step_traffic_counter["collision_vehicle_count"]),
        "emergency_brake_vehicle_count": int(
            step_traffic_counter["emergency_brake_vehicle_count"]
        ),
        "average_travel_time": baseline_metrics.get("average_travel_time"),
        "average_waiting_time": baseline_metrics.get("average_waiting_time"),
        "average_queue_length": baseline_metrics.get("average_queue_length"),
        "throughput": baseline_metrics.get("throughput"),
        "total_waiting_time": baseline_metrics.get("total_waiting_time"),
        "halting_vehicles": baseline_metrics.get("halting_vehicles"),
        "average_speed": baseline_metrics.get("average_speed"),
        "delay": baseline_metrics.get("delay"),
        "phase_switch_frequency": baseline_metrics.get("phase_switch_frequency"),
    }



def _take_or_reuse_observation_batch(
    *,
    cached_observation_batch: tuple[list[dict[str, Any]], dict[str, Any]] | None,
    env: SumoEnv,
    candidate_feature_version: str,
    state_feature_version: str,
    semantic_mask_mode: str,
    dispatch_policy: str,
    static_context_cache: bool = True,
    lane_metric_snapshot: bool = True,
    movement_service_age_by_tls: dict[str, dict[str, float]] | None = None,
    recently_active_movement_ids_by_tls: dict[str, set[str] | list[str] | tuple[str, ...]] | None = None,
    recent_activity_age_by_tls: dict[str, dict[str, float]] | None = None,
    recent_activity_window: int | None = None,
    movement_feature_group: str | None = None,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
    neighbor_context_mode: str = NEIGHBOR_CONTEXT_MODE_OFF,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if cached_observation_batch is not None:
        return cached_observation_batch
    return collect_multi_tls_observation_batch(
        env=env,
        candidate_feature_version=candidate_feature_version,
        state_feature_version=state_feature_version,
        semantic_mask_mode=semantic_mask_mode,
        candidate_set_mode=_candidate_set_mode_for_dispatch_policy(dispatch_policy),
        static_context_cache=static_context_cache,
        lane_metric_snapshot=lane_metric_snapshot,
        movement_service_age_by_tls=movement_service_age_by_tls,
        recently_active_movement_ids_by_tls=recently_active_movement_ids_by_tls,
        recent_activity_age_by_tls=recent_activity_age_by_tls,
        recent_activity_window=recent_activity_window,
        movement_feature_group=movement_feature_group,
        movement_token_version=movement_token_version,
        neighbor_context_mode=neighbor_context_mode,
    )


def _candidate_set_mode_for_dispatch_policy(dispatch_policy: str) -> str:
    return (
        "stable_green_only"
        if str(dispatch_policy) == DISPATCH_POLICY_SUMO_NATIVE_TRANSITION
        else "all_phases"
    )


def _generic_movement_token_feature_enabled(candidate_feature_version: str) -> bool:
    return str(candidate_feature_version) in {
        FEATURE_GENERIC_MOVEMENT_TOKEN_V1,
        FEATURE_MOVEMENT_ADDITIVE_V1_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    }


def _active_p_recent_activity_enabled(candidate_feature_version: str) -> bool:
    return str(candidate_feature_version) in {
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2,
    }


def _normalize_runtime_movement_feature_group(
    candidate_feature_version: str,
    movement_feature_group: str | None,
) -> str:
    if str(candidate_feature_version) == FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_2:
        return "weighted_active_p"
    if str(candidate_feature_version) in {
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2,
        FEATURE_MOVEMENT_ADDITIVE_ACTIVE_P_V1_2_1,
    }:
        return "active_p"
    return normalize_movement_feature_group(movement_feature_group)


def _call_critic_with_supported_kwargs(critic, **critic_kwargs):
    try:
        signature = inspect.signature(critic.forward)
    except (TypeError, ValueError):
        return critic(**critic_kwargs)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return critic(**critic_kwargs)
    supported_kwargs = {
        name: value for name, value in critic_kwargs.items() if name in signature.parameters
    }
    return critic(**supported_kwargs)


def _attach_optional_candidate_downstream_movement_mask(
    *,
    critic_kwargs: dict[str, Any],
    tensors: dict[str, torch.Tensor],
) -> dict[str, Any]:
    routed = dict(critic_kwargs)
    downstream_mask = tensors.get("candidate_downstream_movement_mask")
    if downstream_mask is not None:
        routed["candidate_downstream_movement_mask"] = downstream_mask
    return routed


def _build_joint_action_critic_kwargs(
    *,
    critic_kwargs: dict[str, Any],
    candidate_movement_mask: torch.Tensor,
    candidate_movement_relation: torch.Tensor,
    selected_action_idx: torch.Tensor,
    executed_action_valid_mask: torch.Tensor,
) -> dict[str, Any]:
    """Add only the tensors that define a representable executed joint action."""

    routed = dict(critic_kwargs)
    routed.update(
        {
            "candidate_movement_mask": candidate_movement_mask,
            "candidate_movement_relation": candidate_movement_relation,
            "selected_action_idx": selected_action_idx.detach(),
            "executed_action_valid_mask": executed_action_valid_mask.detach(),
        }
    )
    return routed


def _build_candidate_advantage_critic_kwargs(
    *,
    critic_kwargs: dict[str, Any],
    candidate_movement_mask: torch.Tensor,
    candidate_movement_relation: torch.Tensor,
    selected_action_idx: torch.Tensor | None = None,
    executed_action_valid_mask: torch.Tensor | None = None,
    behavior_policy_probabilities: torch.Tensor | None = None,
    tls_adjacency_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Route tensors used by the V87/V88 candidate-advantage surface."""

    routed = dict(critic_kwargs)
    routed.update(
        {
            "candidate_movement_mask": candidate_movement_mask,
            "candidate_movement_relation": candidate_movement_relation,
        }
    )
    if selected_action_idx is not None:
        routed["selected_action_idx"] = selected_action_idx.detach()
    if executed_action_valid_mask is not None:
        routed["executed_action_valid_mask"] = (
            executed_action_valid_mask.detach()
        )
    if behavior_policy_probabilities is not None:
        routed["behavior_policy_probabilities"] = (
            behavior_policy_probabilities.detach()
        )
    if tls_adjacency_mask is not None:
        routed["tls_adjacency_mask"] = tls_adjacency_mask.detach()
    return routed


def _build_detached_behavior_policy_probabilities(
    *,
    logits: torch.Tensor,
    candidate_mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Return the exact masked categorical distribution used by V88."""

    if logits.dim() != 2:
        raise ValueError("logits must have shape [N,K].")
    mask = candidate_mask.to(device=logits.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(logits.shape):
        raise ValueError("candidate_mask must match logits shape [N,K].")
    if bool((~mask.any(dim=1)).any().detach().cpu().item()):
        raise ValueError("every TLS must have at least one legal candidate.")
    temperature_value = float(temperature)
    if not math.isfinite(temperature_value) or temperature_value <= 0.0:
        raise ValueError("temperature must be finite and positive.")
    stable_logits = torch.nan_to_num(
        logits.detach().float(), nan=0.0, posinf=1.0e6, neginf=-1.0e6
    )
    masked_logits = (stable_logits / temperature_value).masked_fill(
        ~mask, -1.0e9
    )
    probabilities = torch.softmax(masked_logits, dim=1).masked_fill(
        ~mask, 0.0
    )
    return (
        probabilities
        / probabilities.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
    ).detach()


def _build_v87_candidate_advantage_masks(
    *,
    clean_actor_loss_mask: torch.Tensor,
    learning_action_valid_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    agent_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Keep Actor, selected-candidate, and state-value supervision distinct."""

    candidate = candidate_mask.to(dtype=torch.bool)
    agent = agent_mask.to(device=candidate.device, dtype=torch.bool).reshape(-1)
    clean_actor = clean_actor_loss_mask.to(
        device=candidate.device, dtype=torch.bool
    ).reshape(-1)
    executed = learning_action_valid_mask.to(
        device=candidate.device, dtype=torch.bool
    ).reshape(-1)
    if (
        candidate.dim() != 2
        or tuple(agent.shape) != (candidate.shape[0],)
        or tuple(clean_actor.shape) != tuple(agent.shape)
        or tuple(executed.shape) != tuple(agent.shape)
    ):
        raise ValueError("V87 candidate advantage masks have incompatible shapes.")
    multi_candidate = candidate.sum(dim=1) >= 2
    selected_candidate_advantage_loss_mask = (
        clean_actor & executed & multi_candidate & agent
    )
    actor_loss_mask = (
        clean_actor & executed & multi_candidate & agent
    )
    return {
        "multi_candidate_mask": multi_candidate,
        "selected_candidate_advantage_loss_mask": (
            selected_candidate_advantage_loss_mask
        ),
        "actor_loss_mask": actor_loss_mask,
        "state_value_loss_mask": agent,
    }


def _attach_actor_candidate_context_if_required(
    *,
    critic,
    critic_kwargs: dict[str, Any],
    actor_forward_outputs: dict[str, Any],
) -> dict[str, Any]:
    routed = dict(critic_kwargs)
    if not bool(getattr(critic, "requires_actor_candidate_context", False)):
        return routed
    candidate_embedding = actor_forward_outputs.get("candidate_embedding")
    if candidate_embedding is None:
        raise RuntimeError(
            "Action-conditioned Critic requires Actor candidate_embedding."
        )
    routed["actor_candidate_embedding"] = candidate_embedding
    return routed


def _build_unified_actor_eligibility_masks(
    *,
    candidate_structure_variant: str,
    clean_actor_loss_mask: torch.Tensor,
    learning_action_valid_mask: torch.Tensor,
    actor_eligibility_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    agent_mask: torch.Tensor,
) -> dict[str, Any]:
    masks: dict[str, Any] = _build_v87_candidate_advantage_masks(
        clean_actor_loss_mask=clean_actor_loss_mask,
        learning_action_valid_mask=learning_action_valid_mask,
        candidate_mask=candidate_mask,
        agent_mask=agent_mask,
    )
    if _uses_unified_actor_eligibility_mask(candidate_structure_variant):
        actual_actor_forward_mask = actor_eligibility_mask.to(
            device=masks["actor_loss_mask"].device,
            dtype=torch.bool,
        ).reshape(-1)
        if actual_actor_forward_mask.shape != masks["actor_loss_mask"].shape:
            raise ValueError("Unified Actor eligibility mask has incompatible shape.")
        masks["actor_loss_mask"] = (
            masks["actor_loss_mask"] & actual_actor_forward_mask
        )
        masks["selected_candidate_advantage_loss_mask"] = (
            masks["selected_candidate_advantage_loss_mask"]
            & actual_actor_forward_mask
        )
    masks["actor_loss_valid_count"] = int(
        masks["actor_loss_mask"].sum().detach().cpu().item()
    )
    return masks


def _add_selected_candidate_advantage_critic_objective(
    *,
    base_critic_objective: torch.Tensor,
    selected_candidate_advantage_loss: torch.Tensor,
    selected_candidate_advantage_loss_weight: float,
) -> torch.Tensor:
    weight = float(selected_candidate_advantage_loss_weight)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(
            "selected_candidate_advantage_loss_weight must be finite "
            "and non-negative."
        )
    return base_critic_objective + weight * selected_candidate_advantage_loss


def _selected_candidate_advantage_summary_fields(
    source: dict[str, Any],
) -> dict[str, Any]:
    return {
        "selected_candidate_advantage_loss": float(
            source.get("selected_candidate_advantage_loss", 0.0)
        ),
        "selected_candidate_advantage_loss_weight": float(
            source.get("selected_candidate_advantage_loss_weight", 0.0)
        ),
        "selected_candidate_advantage_loss_valid_count": int(
            source.get("selected_candidate_advantage_loss_valid_count", 0)
        ),
        "selected_candidate_advantage_pred_mean": float(
            source.get("selected_candidate_advantage_pred_mean", 0.0)
        ),
        "selected_candidate_advantage_pred_std": float(
            source.get("selected_candidate_advantage_pred_std", 0.0)
        ),
        "selected_candidate_advantage_target_mean": float(
            source.get("selected_candidate_advantage_target_mean", 0.0)
        ),
        "selected_candidate_advantage_target_std": float(
            source.get("selected_candidate_advantage_target_std", 0.0)
        ),
        "selected_candidate_advantage_target_correlation": float(
            source.get(
                "selected_candidate_advantage_target_correlation", 0.0
            )
        ),
        "selected_candidate_advantage_mae": float(
            source.get("selected_candidate_advantage_mae", 0.0)
        ),
        "candidate_advantage_spread_mean": float(
            source.get("candidate_advantage_spread_mean", 0.0)
        ),
    }


def _candidate_relative_credit_summary_fields(
    source: dict[str, Any],
) -> dict[str, int | float]:
    return {
        "candidate_relative_credit_valid_count": int(
            source.get("candidate_relative_credit_valid_count", 0)
        ),
        **{
            field: float(source.get(field, 0.0))
            for field in V102_RELATIVE_CREDIT_FIELDS
            if field != "candidate_relative_credit_valid_count"
        },
    }


def _selected_joint_dueling_summary_fields(
    source: dict[str, Any],
) -> dict[str, Any]:
    return {
        "selected_joint_action_value_loss": float(
            source.get("selected_joint_action_value_loss", 0.0)
        ),
        "selected_joint_action_value_loss_weight": float(
            source.get("selected_joint_action_value_loss_weight", 0.0)
        ),
        "selected_joint_action_value_loss_valid_count": int(
            source.get("selected_joint_action_value_loss_valid_count", 0)
        ),
        "selected_joint_action_value_pred_mean": float(
            source.get("selected_joint_action_value_pred_mean", 0.0)
        ),
        "selected_joint_action_value_pred_std": float(
            source.get("selected_joint_action_value_pred_std", 0.0)
        ),
        "selected_joint_action_value_target_mean": float(
            source.get("selected_joint_action_value_target_mean", 0.0)
        ),
        "selected_joint_action_value_target_std": float(
            source.get("selected_joint_action_value_target_std", 0.0)
        ),
        "selected_joint_action_value_target_correlation": float(
            source.get("selected_joint_action_value_target_correlation", 0.0)
        ),
        "selected_joint_action_value_mae": float(
            source.get("selected_joint_action_value_mae", 0.0)
        ),
        "effective_state_value_loss_weight": float(
            source.get("effective_state_value_loss_weight", 0.0)
        ),
    }


def _build_v83_clean_actor_loss_mask(
    *,
    dispatch_rows,
    candidate_phase_ids,
    cand_mask,
    actor_action_idx,
    decision_eligible_mask,
    agent_mask,
    selected_action_legal_mask,
):
    return build_clean_actor_decision_event_mask(
        dispatch_rows=dispatch_rows,
        candidate_phase_ids=candidate_phase_ids,
        cand_mask=cand_mask,
        actor_action_idx=actor_action_idx,
        decision_eligible_mask=decision_eligible_mask,
        agent_mask=agent_mask,
        selected_action_legal_mask=selected_action_legal_mask,
    )


def _build_selected_candidate_dynamics_aux_target(
    *,
    movement_tokens: torch.Tensor,
    next_movement_tokens: torch.Tensor,
    movement_token_mask: torch.Tensor,
    next_movement_token_mask: torch.Tensor,
    candidate_movement_mask: torch.Tensor,
    selected_action_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = movement_tokens.detach().float()
    next_tokens = next_movement_tokens.detach().float().to(device=tokens.device)
    token_mask = movement_token_mask.detach().to(device=tokens.device, dtype=torch.bool)
    next_token_mask = next_movement_token_mask.detach().to(device=tokens.device, dtype=torch.bool)
    relation_mask = candidate_movement_mask.detach().to(device=tokens.device, dtype=torch.bool)
    action = selected_action_idx.detach().to(device=tokens.device, dtype=torch.long).reshape(-1)
    if tokens.dim() != 3 or next_tokens.dim() != 3 or relation_mask.dim() != 3:
        raise ValueError("movement tokens and candidate_movement_mask must be rank-3 tensors.")
    if action.shape[0] != tokens.shape[0]:
        raise ValueError("selected_action_idx must have shape [N].")
    n = int(tokens.shape[0])
    t_count = min(int(tokens.shape[1]), int(next_tokens.shape[1]), int(relation_mask.shape[2]))
    if t_count <= 0:
        return tokens.new_zeros((n, 4)), torch.zeros(n, device=tokens.device, dtype=torch.bool)
    tokens = tokens[:, :t_count, :]
    next_tokens = next_tokens[:, :t_count, :]
    token_mask = token_mask[:, :t_count]
    next_token_mask = next_token_mask[:, :t_count]
    relation_mask = relation_mask[:, :, :t_count]
    valid_action = (action >= 0) & (action < int(relation_mask.shape[1]))
    safe_action = action.clamp(0, max(0, int(relation_mask.shape[1]) - 1))
    selected_relation = relation_mask.gather(
        1,
        safe_action[:, None, None].expand(-1, 1, t_count),
    ).squeeze(1)
    selected_valid = selected_relation & token_mask & next_token_mask & valid_action[:, None]
    denom = selected_valid.to(dtype=tokens.dtype).sum(dim=1).clamp_min(1.0)

    def _masked_mean_feature(source: torch.Tensor, index: int) -> torch.Tensor:
        if int(source.shape[-1]) <= int(index):
            return source.new_zeros((n,))
        values = source[..., int(index)] * selected_valid.to(dtype=source.dtype)
        return values.sum(dim=1) / denom

    current_queue = _masked_mean_feature(tokens, 0)
    next_queue = _masked_mean_feature(next_tokens, 0)
    current_wait = _masked_mean_feature(tokens, 1)
    next_wait = _masked_mean_feature(next_tokens, 1)
    downstream_risk_index = 7 if int(next_tokens.shape[-1]) >= 8 else 5
    next_downstream_risk = _masked_mean_feature(
        next_tokens,
        downstream_risk_index,
    ).clamp(0.0, 1.0)
    queue_delta = (current_queue - next_queue).clamp(-1.0, 1.0)
    wait_delta = (current_wait - next_wait).clamp(-1.0, 1.0)
    release_effect = (0.5 * queue_delta + 0.5 * wait_delta - 0.5 * next_downstream_risk).clamp(-1.0, 1.0)
    target = torch.stack([queue_delta, wait_delta, next_downstream_risk, release_effect], dim=1)
    valid_mask = valid_action & selected_valid.any(dim=1)
    return target, valid_mask


def _build_v107_event_response_target(
    *,
    current_tensors: dict[str, torch.Tensor],
    next_tensors: dict[str, torch.Tensor],
    selected_action_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return build_selected_event_response_targets_v107(
        movement_tokens=current_tensors["movement_tokens"],
        next_movement_tokens=next_tensors["movement_tokens"],
        movement_token_mask=current_tensors["movement_token_mask"],
        next_movement_token_mask=next_tensors["movement_token_mask"],
        candidate_movement_relation=current_tensors[
            "candidate_movement_relation"
        ],
        selected_action_idx=selected_action_idx,
    )


def _build_v108_event_response_target(
    *,
    current_tensors: dict[str, torch.Tensor],
    next_tensors: dict[str, torch.Tensor],
    selected_action_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return build_selected_event_response_targets_v108(
        movement_tokens=current_tensors["movement_tokens"],
        next_movement_tokens=next_tensors["movement_tokens"],
        movement_token_mask=current_tensors["movement_token_mask"],
        next_movement_token_mask=next_tensors["movement_token_mask"],
        candidate_movement_relation=current_tensors["candidate_movement_relation"],
        selected_action_idx=selected_action_idx,
    )


def _build_selected_raw_transition_target(
    *, movement_tokens: torch.Tensor, next_movement_tokens: torch.Tensor,
    movement_token_mask: torch.Tensor, next_movement_token_mask: torch.Tensor,
    candidate_movement_mask: torch.Tensor, selected_action_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a formula-free target from observed next tokens and their delta."""
    current = movement_tokens.detach().float()
    next_tokens = next_movement_tokens.detach().float().to(current.device)
    relation = candidate_movement_mask.detach().to(current.device, dtype=torch.bool)
    current_mask = movement_token_mask.detach().to(current.device, dtype=torch.bool)
    next_mask = next_movement_token_mask.detach().to(current.device, dtype=torch.bool)
    action = selected_action_idx.detach().to(current.device, dtype=torch.long).reshape(-1)
    n = int(current.shape[0])
    token_count = min(int(current.shape[1]), int(next_tokens.shape[1]), int(relation.shape[2]))
    feature_dim = min(int(current.shape[2]), int(next_tokens.shape[2]))
    if token_count <= 0 or feature_dim <= 0:
        return current.new_zeros((n, 2 * max(0, feature_dim))), torch.zeros(
            n, device=current.device, dtype=torch.bool
        )
    current = current[:, :token_count, :feature_dim]
    next_tokens = next_tokens[:, :token_count, :feature_dim]
    valid_action = (action >= 0) & (action < int(relation.shape[1]))
    safe_action = action.clamp(0, max(0, int(relation.shape[1]) - 1))
    selected_relation = relation[:, :, :token_count].gather(
        1, safe_action[:, None, None].expand(-1, 1, token_count)
    ).squeeze(1)
    selected_valid = (
        selected_relation & current_mask[:, :token_count] & next_mask[:, :token_count]
        & valid_action[:, None]
    )
    weights = selected_valid.to(current.dtype)[..., None]
    denom = weights.sum(dim=1).clamp_min(1.0)
    current_mean = (current * weights).sum(dim=1) / denom
    next_mean = (next_tokens * weights).sum(dim=1) / denom
    target = torch.cat([next_mean, next_mean - current_mean], dim=1).clamp(-1.0, 1.0)
    return target, valid_action & selected_valid.any(dim=1)


def _build_global_candidate_outcome_target(
    *,
    downstream_efficiency_payload: dict[str, Any] | None,
    agent_count: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep environment outcome components separate for vector critic learning."""
    n = max(0, int(agent_count))
    target = torch.zeros((n, 3), device=device, dtype=torch.float32)
    valid = torch.zeros(n, device=device, dtype=torch.bool)
    payload = dict(downstream_efficiency_payload or {})
    component_keys = (
        "local_signal_values",
        "network_improvement_values",
        "completion_signal_values",
    )
    components: list[torch.Tensor] = []
    for key in component_keys:
        try:
            component = torch.as_tensor(payload.get(key, []), device=device, dtype=torch.float32).reshape(-1)
        except (TypeError, ValueError):
            return target, valid
        if int(component.numel()) != n or not bool(torch.isfinite(component).all().item()):
            return target, valid
        components.append(component)
    if n > 0:
        target = torch.stack(components, dim=1).clamp(-1.0, 1.0)
        valid.fill_(True)
    return target, valid


def _build_v79_candidate_outcome_target(
    *,
    movement_tokens: torch.Tensor,
    next_movement_tokens: torch.Tensor,
    movement_token_mask: torch.Tensor,
    next_movement_token_mask: torch.Tensor,
    candidate_movement_mask: torch.Tensor,
    selected_action_idx: torch.Tensor,
    downstream_efficiency_payload: dict[str, Any] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    local_target, local_valid = _build_selected_candidate_dynamics_aux_target(
        movement_tokens=movement_tokens,
        next_movement_tokens=next_movement_tokens,
        movement_token_mask=movement_token_mask,
        next_movement_token_mask=next_movement_token_mask,
        candidate_movement_mask=candidate_movement_mask,
        selected_action_idx=selected_action_idx,
    )
    global_target, global_valid = _build_global_candidate_outcome_target(
        downstream_efficiency_payload=downstream_efficiency_payload,
        agent_count=int(local_target.shape[0]),
        device=local_target.device,
    )
    downstream_release_safety = 1.0 - local_target[:, 2].clamp(0.0, 1.0)
    target = torch.stack(
        [
            local_target[:, 0],
            local_target[:, 1],
            downstream_release_safety,
            global_target[:, 2],
        ],
        dim=1,
    )
    return target, local_valid & global_valid


def _build_v79_pareto_actor_advantage(
    *,
    candidate_outcome_pred: torch.Tensor,
    cand_mask: torch.Tensor,
    completion_tolerance: float = 0.0,
    downstream_tolerance: float = 0.25,
) -> torch.Tensor:
    """Build a completion-safe multi-objective teacher over candidate phases."""

    outcomes = torch.as_tensor(candidate_outcome_pred)
    mask = torch.as_tensor(cand_mask, device=outcomes.device, dtype=torch.bool)
    if outcomes.dim() != 3 or int(outcomes.shape[-1]) != 4:
        raise ValueError("candidate_outcome_pred must have shape [N,K,4].")
    if tuple(mask.shape) != tuple(outcomes.shape[:2]):
        raise ValueError("cand_mask must match candidate_outcome_pred [N,K].")
    valid = mask & torch.isfinite(outcomes).all(dim=-1)
    finite_outcomes = torch.where(
        valid[..., None],
        outcomes,
        torch.zeros_like(outcomes),
    )
    count = valid.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=outcomes.dtype)
    row_mean = finite_outcomes.sum(dim=1) / count
    centered = torch.where(
        valid[..., None],
        outcomes - row_mean[:, None, :],
        torch.zeros_like(outcomes),
    )
    row_scale = (centered.abs().sum(dim=1) / count).clamp_min(1.0e-6)
    normalized = centered / row_scale[:, None, :]
    completion = normalized[..., 3].masked_fill(~valid, float("-inf"))
    downstream = normalized[..., 2].masked_fill(~valid, float("-inf"))
    max_completion = completion.max(dim=1, keepdim=True).values
    max_downstream = downstream.max(dim=1, keepdim=True).values
    completion_safe = valid & (
        completion >= max_completion - float(completion_tolerance)
    )
    safe = completion_safe & (
        downstream >= max_downstream - float(downstream_tolerance)
    )
    safe = torch.where(
        safe.any(dim=1, keepdim=True),
        safe,
        completion_safe,
    )
    return normalized.mean(dim=-1).masked_fill(~safe, float("-inf"))


def _build_centered_vector_outcome_returns(
    *,
    immediate_targets: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build finite-rollout vector returns and remove the chunk-level scene baseline."""
    targets = immediate_targets.detach().float()
    valid = valid_mask.detach().to(device=targets.device, dtype=torch.bool)
    if targets.dim() != 3:
        raise ValueError("immediate_targets must have shape [L,N,D].")
    if valid.shape != targets.shape[:2]:
        raise ValueError("valid_mask must have shape [L,N].")
    discount = float(gamma)
    if not math.isfinite(discount) or discount < 0.0 or discount > 1.0:
        raise ValueError("gamma must be finite and in [0,1].")
    result = torch.zeros_like(targets)
    running = torch.zeros_like(targets[0])
    for step in range(int(targets.shape[0]) - 1, -1, -1):
        step_valid = valid[step]
        running = targets[step] + discount * running
        running = torch.where(step_valid[:, None], running, torch.zeros_like(running))
        result[step] = running
    if bool(valid.any().item()):
        weights = valid.to(dtype=result.dtype)[..., None]
        baseline = (result * weights).sum(dim=(0, 1), keepdim=True) / weights.sum().clamp_min(1.0)
        centered = result - baseline
        variance = ((centered.pow(2) * weights).sum(dim=(0, 1), keepdim=True) / weights.sum().clamp_min(1.0))
        scale = variance.sqrt().clamp_min(1.0e-6)
        result = torch.where(valid[..., None], torch.tanh(centered / scale), torch.zeros_like(result))
    return result, valid


def _build_vector_outcome_td_target(
    *,
    immediate_target: torch.Tensor,
    next_policy_expected_outcome: torch.Tensor,
    done_mask: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    immediate = immediate_target.detach().float()
    bootstrap = next_policy_expected_outcome.detach().to(device=immediate.device, dtype=immediate.dtype)
    done = done_mask.detach().to(device=immediate.device, dtype=torch.bool).reshape(-1)
    if immediate.dim() != 2 or bootstrap.shape != immediate.shape:
        raise ValueError(
            "vector TD tensors must both have shape [N,D]: "
            f"immediate={list(immediate.shape)}, bootstrap={list(bootstrap.shape)}."
        )
    if done.shape[0] != immediate.shape[0]:
        raise ValueError("done_mask must have shape [N].")
    discount = float(gamma)
    if not math.isfinite(discount) or discount < 0.0 or discount > 1.0:
        raise ValueError("gamma must be finite and in [0,1].")
    if not bool(torch.isfinite(immediate).all().item()) or not bool(torch.isfinite(bootstrap).all().item()):
        raise ValueError("vector TD inputs must be finite.")
    continuing = (1.0 - discount) * immediate + discount * bootstrap
    return torch.where(done[:, None], immediate, continuing).clamp(-1.0, 1.0).detach()


def _recently_active_movement_ids_by_tls(
    recent_activity_by_tls: dict[str, dict[str, int]],
    *,
    decision_step: int,
    recent_activity_window: int = ACTIVE_P_RECENT_ACTIVITY_WINDOW,
) -> dict[str, list[str]]:
    window = max(0, int(recent_activity_window))
    current_step = int(decision_step)
    result: dict[str, list[str]] = {}
    for tls_id, movement_steps in dict(recent_activity_by_tls or {}).items():
        active_ids = [
            str(movement_id)
            for movement_id, last_seen_step in dict(movement_steps or {}).items()
            if current_step - int(last_seen_step) <= window
        ]
        result[str(tls_id)] = sorted(active_ids)
    return result


def _recent_activity_age_by_tls(
    recent_activity_by_tls: dict[str, dict[str, int]],
    *,
    decision_step: int,
    recent_activity_window: int = ACTIVE_P_RECENT_ACTIVITY_WINDOW,
) -> dict[str, dict[str, float]]:
    window = max(0, int(recent_activity_window))
    current_step = int(decision_step)
    result: dict[str, dict[str, float]] = {}
    for tls_id, movement_steps in dict(recent_activity_by_tls or {}).items():
        ages = {
            str(movement_id): float(max(0, current_step - int(last_seen_step)))
            for movement_id, last_seen_step in dict(movement_steps or {}).items()
            if current_step - int(last_seen_step) <= window
        }
        result[str(tls_id)] = ages
    return result


def _extract_lane_metric_from_snapshot(
    lane_metric_snapshot: dict[str, Any],
    lane_id: str,
    names: tuple[str, ...],
) -> float:
    metrics = dict(lane_metric_snapshot.get(str(lane_id), {}) or {})
    for name in names:
        if name in metrics and metrics.get(name) not in (None, ""):
            return _safe_float(metrics.get(name))
    return 0.0


def _update_recent_activity_from_lane_snapshot(
    *,
    recent_activity_by_tls: dict[str, dict[str, int]],
    tls_static_contexts: dict[str, Any],
    lane_metric_snapshot: dict[str, Any],
    decision_step: int,
    recent_activity_window: int = ACTIVE_P_RECENT_ACTIVITY_WINDOW,
) -> None:
    current_step = int(decision_step)
    window = max(0, int(recent_activity_window))
    for tls_id, static_context in dict(tls_static_contexts or {}).items():
        tls_recent = recent_activity_by_tls.setdefault(str(tls_id), {})
        movement_ids = list(getattr(static_context, "movement_ids", []) or [])
        movement_lane_ids = list(getattr(static_context, "movement_lane_ids", []) or [])
        for movement_index, movement_id in enumerate(movement_ids):
            lane_ids = (
                list(movement_lane_ids[movement_index] or [])
                if movement_index < len(movement_lane_ids)
                else []
            )
            queue_sum = sum(
                _extract_lane_metric_from_snapshot(
                    lane_metric_snapshot,
                    str(lane_id),
                    ("queue_length_meters", "queue_length", "queue", "vehicle_count"),
                )
                for lane_id in lane_ids
            )
            halt_sum = sum(
                _extract_lane_metric_from_snapshot(
                    lane_metric_snapshot,
                    str(lane_id),
                    ("halt_count", "halting_number", "halting_count", "halting_vehicle_count"),
                )
                for lane_id in lane_ids
            )
            wait_sum = sum(
                _extract_lane_metric_from_snapshot(
                    lane_metric_snapshot,
                    str(lane_id),
                    ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
                )
                for lane_id in lane_ids
            )
            if queue_sum > 0.0 or halt_sum > 0.0 or wait_sum > 0.0:
                tls_recent[str(movement_id)] = current_step
        stale_ids = [
            str(movement_id)
            for movement_id, last_seen_step in dict(tls_recent).items()
            if current_step - int(last_seen_step) > window
        ]
        for movement_id in stale_ids:
            tls_recent.pop(movement_id, None)



def _build_candidate_level_movement_stats_by_tls(
    *,
    tls_ids: list[str],
    tls_static_contexts: dict[str, Any],
    lane_metric_snapshot: dict[str, Any],
    movement_service_age_by_tls: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for tls_id in list(tls_ids or []):
        context = dict(tls_static_contexts or {}).get(str(tls_id))
        movement_ids = [str(value) for value in list(getattr(context, "movement_ids", []) or [])]
        movement_lane_ids = list(getattr(context, "movement_lane_ids", []) or [])
        queue_by_movement: list[float] = []
        wait_by_movement: list[float] = []
        service_age_by_movement: list[float] = []
        for movement_index, movement_id in enumerate(movement_ids):
            lane_ids = (
                list(movement_lane_ids[movement_index] or [])
                if movement_index < len(movement_lane_ids)
                else []
            )
            queue_value = sum(
                _extract_lane_metric_from_snapshot(
                    lane_metric_snapshot,
                    str(lane_id),
                    ("queue_length_meters", "queue_length", "queue", "vehicle_count", "halt_count", "halting_number"),
                )
                for lane_id in lane_ids
            )
            wait_value = sum(
                _extract_lane_metric_from_snapshot(
                    lane_metric_snapshot,
                    str(lane_id),
                    ("waiting_time_total", "waiting_time", "wait", "accumulated_waiting_time"),
                )
                for lane_id in lane_ids
            )
            queue_by_movement.append(float(queue_value))
            wait_by_movement.append(float(wait_value))
            service_age_by_movement.append(
                float(dict(movement_service_age_by_tls or {}).get(str(tls_id), {}).get(str(movement_id), 0.0))
            )
        result[str(tls_id)] = {
            "movement_ids": movement_ids,
            "queue_by_movement": queue_by_movement,
            "wait_by_movement": wait_by_movement,
            "service_age_by_movement": service_age_by_movement,
        }
    return result


def _build_candidate_phase_debug_by_tls(observations: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for observation in list(observations or []):
        tls_id = str(observation.get("tls_id", ""))
        if not tls_id:
            continue
        debug_info = dict(observation.get("debug_info", {}) or {})
        phase_debug = [dict(row) for row in list(debug_info.get("phase_debug", []) or []) if isinstance(row, dict)]
        if phase_debug:
            result[tls_id] = phase_debug
    return result


def _build_release_blockage_shadow_features_by_tls(
    *,
    observations: list[dict[str, Any]],
    lane_metric_snapshot: dict[str, Any],
    candidate_feature_version: str = FEATURE_V3_FIXED_SCALAR,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    requested_shadow_version = str(candidate_feature_version or FEATURE_V3_FIXED_SCALAR)
    release_blockage_feature_version = requested_shadow_version
    if requested_shadow_version in {
        FEATURE_V23_QUEUE_WAIT_ONLY_V1,
        FEATURE_V23_DOWNSTREAM_ONLY_V1,
        FEATURE_V23_COMPACT_QUEUE_WAIT_DOWNSTREAM_V1,
        FEATURE_V79_QUEUE_WAIT_DOWNSTREAM_V1,
    }:
        release_blockage_feature_version = FEATURE_MASK_ONLY_PHASE_RELATION_V1
    for observation in list(observations or []):
        tls_id = str(observation.get("tls_id", ""))
        feature_result = build_release_blockage_candidate_features(
            candidate_movement_mask=observation.get("candidate_movement_mask", []),
            candidate_feature_version=release_blockage_feature_version,
            movement_lane_ids=list(observation.get("movement_lane_ids", []) or []),
            movement_receiving_lane_ids=list(
                observation.get("movement_receiving_lane_ids", []) or []
            ),
            lane_metrics_by_id=dict(lane_metric_snapshot or {}),
            movement_downstream_blockage_values=list(
                observation.get("movement_downstream_blockage_values", []) or []
            ),
        )
        movement_additive_result = build_movement_additive_candidate_features(
            candidate_movement_mask=observation.get("candidate_movement_mask", []),
            movement_ids=list(observation.get("movement_ids", []) or []),
            movement_lane_ids=list(observation.get("movement_lane_ids", []) or []),
            lane_metrics_by_id=dict(lane_metric_snapshot or {}),
            movement_service_age_by_id={},
            movement_feature_group="Q",
        )
        queue_wait_result = build_v23_queue_wait_only_candidate_features(
            candidate_movement_mask=observation.get("candidate_movement_mask", []),
            movement_lane_ids=list(observation.get("movement_lane_ids", []) or []),
            lane_metrics_by_id=dict(lane_metric_snapshot or {}),
        )
        merged_result = _merge_release_blockage_shadow_with_unserved_pressure(
            feature_result=feature_result,
            movement_additive_result=movement_additive_result,
            queue_wait_result=queue_wait_result,
        )
        merged_diagnostics = dict(merged_result.get("diagnostics", {}))
        merged_diagnostics.update(
            {
                "shadow_candidate_feature_version": requested_shadow_version,
                "release_blockage_shadow_feature_version": release_blockage_feature_version,
            }
        )
        result[tls_id] = {
            "candidate_feature_profile": "release_blockage_v1",
            "feature_schema": list(merged_result.get("feature_schema", [])),
            "features": list(merged_result.get("features", [])),
            "phase_debug": list(feature_result.get("phase_debug", [])),
            "diagnostics": merged_diagnostics,
        }
    return result


def _merge_release_blockage_shadow_with_unserved_pressure(
    *,
    feature_result: dict[str, Any],
    movement_additive_result: dict[str, Any],
    queue_wait_result: dict[str, Any],
) -> dict[str, Any]:
    feature_schema = [str(name) for name in list(feature_result.get("feature_schema", []) or [])]
    feature_rows = [list(row or []) for row in list(feature_result.get("features", []) or [])]
    additive_schema = [
        str(name) for name in list(movement_additive_result.get("feature_schema", []) or [])
    ]
    additive_rows = [
        list(row or []) for row in list(movement_additive_result.get("features", []) or [])
    ]
    queue_wait_schema = [
        str(name) for name in list(queue_wait_result.get("feature_schema", []) or [])
    ]
    queue_wait_rows = [
        list(row or []) for row in list(queue_wait_result.get("features", []) or [])
    ]

    diagnostics = dict(feature_result.get("diagnostics", {}))
    append_fields: list[tuple[str, list[float]]] = []
    source = ""

    if "candidate_starvation_pressure" in additive_schema:
        source = "candidate_starvation_pressure"
        source_index = additive_schema.index(source)
        values = []
        for candidate_index in range(len(feature_rows)):
            value = (
                additive_rows[candidate_index][source_index]
                if candidate_index < len(additive_rows)
                and source_index < len(additive_rows[candidate_index])
                else 0.0
            )
            values.append(_bounded_unit_float(value))
        append_fields.append(("candidate_unserved_pressure", values))
    else:
        queue_index = (
            additive_schema.index("candidate_unserved_queue_share")
            if "candidate_unserved_queue_share" in additive_schema
            else None
        )
        wait_index = (
            additive_schema.index("candidate_unserved_wait_share")
            if "candidate_unserved_wait_share" in additive_schema
            else None
        )
        if queue_index is not None:
            source = "queue_wait_share_mean"
            queue_values = []
            for candidate_index in range(len(feature_rows)):
                value = (
                    additive_rows[candidate_index][queue_index]
                    if candidate_index < len(additive_rows)
                    and queue_index < len(additive_rows[candidate_index])
                    else 0.0
                )
                queue_values.append(_bounded_unit_float(value))
            append_fields.append(("candidate_unserved_queue_share", queue_values))
        if wait_index is not None:
            source = "queue_wait_share_mean"
            wait_values = []
            for candidate_index in range(len(feature_rows)):
                value = (
                    additive_rows[candidate_index][wait_index]
                    if candidate_index < len(additive_rows)
                    and wait_index < len(additive_rows[candidate_index])
                    else 0.0
                )
                wait_values.append(_bounded_unit_float(value))
            append_fields.append(("candidate_unserved_wait_share", wait_values))

    diagnostics.update(
        {
            "candidate_unserved_pressure_available": bool(source),
            "candidate_unserved_pressure_source": str(source),
        }
    )
    if not append_fields:
        return {
            "feature_schema": feature_schema,
            "features": feature_rows,
            "diagnostics": diagnostics,
        }

    for field_name in (
        "served_queue_share",
        "downstream_available_ratio",
        "unserved_active_queue_share",
        "unserved_waiting_burden_share",
    ):
        if field_name not in queue_wait_schema and field_name != "downstream_available_ratio":
            continue
        if field_name == "downstream_available_ratio":
            coverage_field = (
                "downstream_relation_coverage"
                if "downstream_relation_coverage" in feature_schema
                else None
            )
            values = []
            for candidate_index in range(len(feature_rows)):
                if coverage_field is None:
                    values.append(0.0)
                    continue
                source_index = feature_schema.index(coverage_field)
                values.append(
                    _bounded_unit_float(
                        feature_rows[candidate_index][source_index]
                        if candidate_index < len(feature_rows)
                        and source_index < len(feature_rows[candidate_index])
                        else 0.0
                    )
                )
            append_fields.append((field_name, values))
            continue
        source_index = queue_wait_schema.index(field_name)
        values = []
        for candidate_index in range(len(feature_rows)):
            value = (
                queue_wait_rows[candidate_index][source_index]
                if candidate_index < len(queue_wait_rows)
                and source_index < len(queue_wait_rows[candidate_index])
                else 0.0
            )
            values.append(_bounded_unit_float(value))
        append_fields.append((field_name, values))

    merged_schema = list(feature_schema)
    for field_name, field_values in append_fields:
        if field_name not in merged_schema:
            merged_schema.append(field_name)
            target_index = len(merged_schema) - 1
            for candidate_index, row in enumerate(feature_rows):
                row.append(
                    float(field_values[candidate_index])
                    if candidate_index < len(field_values)
                    else 0.0
                )
        else:
            target_index = merged_schema.index(field_name)
            for candidate_index, row in enumerate(feature_rows):
                while len(row) <= target_index:
                    row.append(0.0)
                row[target_index] = (
                    float(field_values[candidate_index])
                    if candidate_index < len(field_values)
                    else 0.0
                )
    return {
        "feature_schema": merged_schema,
        "features": feature_rows,
        "diagnostics": diagnostics,
    }


def _bounded_unit_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    if number < 0.0:
        return 0.0
    return 1.0 if number > 1.0 else float(number)


def _active_feature_rates_by_tls(observations: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    active_feature_names = set(MOVEMENT_ADDITIVE_ACTIVE_P_FEATURE_NAMES) | set(
        MOVEMENT_ADDITIVE_WEIGHTED_ACTIVE_P_FEATURE_NAMES
    )
    for observation in list(observations or []):
        tls_id = str(observation.get("tls_id", ""))
        schema = [str(name) for name in list(observation.get("feature_schema", []) or [])]
        active_indices = [
            index for index, name in enumerate(schema) if name in active_feature_names
        ]
        cand_feat = np.asarray(observation.get("cand_feat", []), dtype=np.float32)
        cand_mask = np.asarray(observation.get("cand_mask", []), dtype=np.bool_)
        if (
            not active_indices
            or cand_feat.ndim != 2
            or cand_mask.ndim != 1
            or cand_feat.shape[0] != cand_mask.shape[0]
        ):
            result[tls_id] = {
                "active_feature_zero_rate": "unavailable",
                "active_feature_missing_rate": "unavailable",
            }
            continue
        total_candidates = int(cand_mask.shape[0])
        valid_candidates = int(np.count_nonzero(cand_mask))
        missing_rate = (
            float((total_candidates - valid_candidates) / total_candidates)
            if total_candidates
            else 0.0
        )
        values = cand_feat[cand_mask][:, active_indices] if valid_candidates else np.asarray([], dtype=np.float32)
        finite_values = values[np.isfinite(values)]
        zero_rate = (
            float(np.count_nonzero(np.abs(finite_values) <= 1e-6) / finite_values.size)
            if finite_values.size
            else "unavailable"
        )
        result[tls_id] = {
            "active_feature_zero_rate": zero_rate,
            "active_feature_missing_rate": float(missing_rate),
        }
    return result


def _update_movement_service_age_by_tls(
    *,
    movement_service_age_by_tls: dict[str, dict[str, float]],
    tls_static_contexts: dict[str, Any],
    dispatch_rows: list[dict[str, Any]],
) -> None:
    dispatch_by_tls = _dispatch_rows_by_tls(dispatch_rows)
    for tls_id, static_context in dict(tls_static_contexts or {}).items():
        dispatch_row = dispatch_by_tls.get(str(tls_id), {})
        executed_phase_id = _safe_int_or_empty(
            dispatch_row.get(
                "dispatched_phase_id",
                dispatch_row.get("observed_phase_id_after_step", dispatch_row.get("effective_phase_id", "")),
            )
        )
        if executed_phase_id == "":
            continue
        phase_state = str(
            dict(getattr(static_context, "phase_states_by_id", {})).get(
                int(executed_phase_id),
                "",
            )
        )
        tls_ages = movement_service_age_by_tls.setdefault(str(tls_id), {})
        for movement_index, movement_id in enumerate(list(getattr(static_context, "movement_ids", []) or [])):
            served = (
                movement_index < len(phase_state)
                and str(phase_state[movement_index]).lower() == "g"
            )
            tls_ages[str(movement_id)] = 0.0 if served else float(tls_ages.get(str(movement_id), 0.0) + 1.0)


def _get_latest_observation_runtime(env: SumoEnv) -> dict[str, Any]:
    runtime = getattr(env, "_latest_observation_runtime", None)
    if not isinstance(runtime, dict):
        return {
            "tls_ids": [],
            "tls_static_contexts": {},
            "lane_metric_snapshot": {},
            "lane_ids": [],
        }
    return runtime

def _step_and_collect_traffic(
    *,
    env: SumoEnv,
    lane_ids: list[str],
    sumo_steps_per_decision: int,
    sim_end: float,
    counter: dict[str, int],
    metric_tracker: UnifiedEpisodeMetricTracker | None = None,
    metric_lane_ids: list[str] | None = None,
    metric_tls_ids: list[str] | None = None,
    step_seconds: float | None = None,
    after_sumo_step: Callable[[], None] | None = None,
) -> None:
    for _ in range(int(sumo_steps_per_decision)):
        env.step()
        if after_sumo_step is not None:
            after_sumo_step()
        counter["arrived_vehicle_count"] += int(traci.simulation.getArrivedNumber())
        counter["departed_vehicle_count"] += int(traci.simulation.getDepartedNumber())
        counter["starting_teleport_count"] += int(
            traci.simulation.getStartingTeleportNumber()
        )
        counter["ending_teleport_count"] += int(traci.simulation.getEndingTeleportNumber())
        counter["collision_vehicle_count"] += int(
            traci.simulation.getCollidingVehiclesNumber()
        )
        try:
            emergency_brake_vehicle_count = int(
                traci.simulation.getEmergencyStoppingVehiclesNumber()
            )
        except Exception:
            vehicle_ids: set[str] = set()
            for lane_id in lane_ids:
                try:
                    for vehicle_id in traci.lane.getLastStepVehicleIDs(lane_id):
                        vehicle_ids.add(str(vehicle_id))
                except Exception:
                    continue
            emergency_brake_vehicle_count = 0
            for vehicle_id in vehicle_ids:
                try:
                    acceleration = float(traci.vehicle.getAcceleration(vehicle_id))
                    emergency_decel = float(traci.vehicle.getEmergencyDecel(vehicle_id))
                except Exception:
                    continue
                if emergency_decel > 0.0 and (-acceleration) >= emergency_decel - 1e-6:
                    emergency_brake_vehicle_count += 1
        counter["emergency_brake_vehicle_count"] += int(emergency_brake_vehicle_count)
        if metric_tracker is not None:
            observe_sumo_connection_step(
                metric_tracker,
                traci,
                step_seconds=step_seconds,
                lane_ids=metric_lane_ids,
                tls_ids=metric_tls_ids,
            )
        if env.get_sim_time() >= float(sim_end):
            break


def run_training(
    *,
    train_scenarios: list[str],
    train_episodes: int,
    resume: bool,
    warm_start_checkpoint: str | None = None,
    raw_artifact_policy: str = DEFAULT_RAW_ARTIFACT_POLICY,
    runtime_candidate_structure_variant: str = "control",
    candidate_feature_version: str,
    movement_feature_group: str = "all",
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
    neighbor_context_mode: str = NEIGHBOR_CONTEXT_MODE_OFF,
    candidate_scoring_profile: str = DEFAULT_CANDIDATE_SCORING_PROFILE,
    lambda_quality: float = 0.1,
    state_feature_version: str,
    semantic_mask_mode: str,
    static_context_cache: bool = True,
    lane_metric_snapshot: bool = True,
    hidden_dim: int,
    critic_hidden_dim: int,
    critic_context_mode: str = DEFAULT_CRITIC_CONTEXT_MODE,
    candidate_context_margin_reference: float | None = None,
    candidate_q_context_scope: str = "legacy_global",
    unicomm_aux_loss_weight: float = 0.0,
    selected_candidate_quality_aux_loss_weight: float = 0.0,
    candidate_action_q_loss_weight: float = 0.0,
    candidate_advantage_actor_loss_weight: float = 0.0,
    candidate_dynamics_aux_loss_weight: float = 0.0,
    candidate_distill_kl_loss_weight: float = 0.0,
    candidate_distill_temperature: float = 1.0,
    candidate_distill_calibration_mode: str = "none",
    candidate_distill_calibration_min_scale: float = 1e-06,
    execution_mismatch_distill_weight: float = 1.0,
    residual_saturation_penalty_weight: float = 0.0,
    residual_saturation_threshold: float = 0.95,
    candidate_quality_rank_loss_weight: float = 0.0,
    candidate_quality_rank_target_profile: str = DEFAULT_CANDIDATE_QUALITY_RANK_TARGET_PROFILE,
    candidate_quality_rank_temperature: float = 0.2,
    candidate_quality_rank_min_spread: float = 0.06,
    candidate_quality_rank_min_pressure: float = 0.0,
    critic_state_scale_profile: str = DEFAULT_CRITIC_STATE_SCALE_PROFILE,
    critic_time_feature_profile: str = DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
    critic_total_feature_profile: str = DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
    critic_total_stop_reference: float | None = None,
    critic_total_wait_reference: float | None = None,
    critic_wait_total_transform: str = DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM,
    critic_wait_total_clip_value: float = DEFAULT_CRITIC_WAIT_TOTAL_CLIP_VALUE,
    critic_wait_total_scale_value: float = DEFAULT_CRITIC_WAIT_TOTAL_SCALE_VALUE,
    seed: int,
    episode_seed_mode: str = "offset",
    sumo_steps_per_decision: int,
    sumo_metric_profile: str = LEGACY_SUMO_METRIC_PROFILE,
    dispatch_policy: str = DISPATCH_POLICY_SUMO_NATIVE_TRANSITION,
    dispatch_min_hold_decisions: int = 0,
    sumo_backend: str = DEFAULT_SUMO_BACKEND,
    learning_rate: float,
    entropy_coef: float,
    value_coef: float,
    reward_mode: str,
    reward_profile: str = "default",
    reward_scale: float,
    reward_diagnostics_mode: str = DEFAULT_REWARD_DIAGNOSTICS_MODE,
    v50_unicorn_reward_detail_csv: str | None = None,
    diagnostics_accumulator_mode: str = DEFAULT_DIAGNOSTICS_ACCUMULATOR_MODE,
    r2_component_weights: dict[str, Any] | None,
    pressure_component_weights: dict[str, Any] | None,
    train_metrics_csv: str,
    episode_metrics_csv: str | None,
    checkpoint: str,
    checkpoint_policy: str = DEFAULT_CHECKPOINT_POLICY,
    periodic_checkpoint_interval: int = DEFAULT_PERIODIC_CHECKPOINT_INTERVAL,
    train_action_mode: str = "categorical",
    sampling_temperature: float = 1.0,
    epsilon_start: float = 0.1,
    epsilon_end: float = 0.02,
    epsilon_decay_episodes: int = 60,
    exploration_seed: int | None = None,
    return_mode: str = "gae",
    advantage_policy_transform: str = DEFAULT_ADVANTAGE_POLICY_TRANSFORM,
    critic_target_profile: str = DEFAULT_CRITIC_TARGET_PROFILE,
    standardize_actor_loss_scale: float = 1.0,
    policy_update_mode: str = DEFAULT_POLICY_UPDATE_MODE,
    ppo_clip_coef: float = DEFAULT_PPO_CLIP_COEF,
    ppo_epochs: int = 1,
    enable_logit_delta_trust_region: bool = DEFAULT_LOGIT_DELTA_TRUST_REGION_ENABLED,
    max_logit_delta_mean: float = DEFAULT_MAX_LOGIT_DELTA_MEAN,
    max_top1_changed_rate: float = DEFAULT_MAX_TOP1_CHANGED_RATE,
    trust_region_retry_scales: str | tuple[float, ...] = DEFAULT_TRUST_REGION_RETRY_SCALES,
    enable_soft_logit_trust_region: bool = DEFAULT_SOFT_LOGIT_TRUST_REGION_ENABLED,
    soft_trust_region_mode: str = DEFAULT_SOFT_TRUST_REGION_MODE,
    soft_max_logit_delta_mean: float = DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN,
    soft_max_top1_changed_rate: float = DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE,
    soft_max_policy_kl_mean: float = DEFAULT_SOFT_MAX_POLICY_KL_MEAN,
    soft_param_interpolation_alphas: (
        str | tuple[float, ...]
    ) = DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS,
    soft_trust_region_max_skip_rate: float = DEFAULT_SOFT_TRUST_REGION_MAX_SKIP_RATE,
    soft_threshold_profile: str = DEFAULT_SOFT_THRESHOLD_PROFILE,
    soft_trust_region_reference_mode: str = DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE,
    traffic_aware_acceptance: bool = DEFAULT_TRAFFIC_AWARE_ACCEPTANCE,
    enable_pure_margin_bounded_route: bool = DEFAULT_ENABLE_PURE_MARGIN_BOUNDED_ROUTE,
    semantic_update_guard_version: str = SEMANTIC_UPDATE_GUARD_VERSION_OFF,
    semantic_update_guard_mode: str = SEMANTIC_UPDATE_GUARD_MODE_OFF,
    gamma: float = 0.99,
    n_step: int = 5,
    gae_lambda: float = 0.95,
    rollout_update_steps: int = DEFAULT_ROLLOUT_UPDATE_STEPS,
    debug_per_decision_update: bool = False,
    learning_action_source: str = DEFAULT_LEARNING_ACTION_SOURCE,
    enable_decision_eligibility_mask: bool = False,
    enable_pre_dispatch_legal_mask: bool = False,
    decision_eligibility_mode: str | None = None,
    pre_dispatch_legal_mask_mode: str | None = None,
    enable_update_safety: bool = DEFAULT_ENABLE_UPDATE_SAFETY,
    actor_update_safety_profile: str = DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE,
    late_margin_soft_start_episode: int = DEFAULT_LATE_MARGIN_SOFT_START_EPISODE,
    late_margin_actor_loss_scale: float = DEFAULT_LATE_MARGIN_ACTOR_LOSS_SCALE,
    late_logit_margin_threshold_multiplier: float = DEFAULT_LATE_LOGIT_MARGIN_THRESHOLD_MULTIPLIER,
    min_actor_loss_valid_rate: float = DEFAULT_MIN_ACTOR_LOSS_VALID_RATE,
    max_advantage_std: float = DEFAULT_MAX_ADVANTAGE_STD,
    max_critic_loss_for_actor_update: float = DEFAULT_MAX_CRITIC_LOSS_FOR_ACTOR_UPDATE,
    max_top2_logit_margin_mean: float = DEFAULT_MAX_TOP2_LOGIT_MARGIN_MEAN,
    max_return_std: float | None = DEFAULT_MAX_RETURN_STD,
    max_mean_abs_logit_delta: float | None = DEFAULT_MAX_MEAN_ABS_LOGIT_DELTA,
    max_top1_action_change_rate: float | None = DEFAULT_MAX_TOP1_ACTION_CHANGE_RATE,
    actor_grad_clip_norm: float | None = DEFAULT_ACTOR_GRAD_CLIP_NORM,
    critic_grad_clip_norm: float | None = DEFAULT_CRITIC_GRAD_CLIP_NORM,
    skip_actor_update_on_unsafe_rollout: bool = DEFAULT_SKIP_ACTOR_UPDATE_ON_UNSAFE_ROLLOUT,
    critic_update_on_unsafe_rollout: bool = DEFAULT_CRITIC_UPDATE_ON_UNSAFE_ROLLOUT,
    enable_actor_update_accumulator: bool = DEFAULT_ENABLE_ACTOR_UPDATE_ACCUMULATOR,
    min_actor_valid_samples_per_update: int = DEFAULT_MIN_ACTOR_VALID_SAMPLES_PER_UPDATE,
    max_actor_accumulated_rollouts: int = DEFAULT_MAX_ACTOR_ACCUMULATED_ROLLOUTS,
    freeze_actor_updates: bool = DEFAULT_FREEZE_ACTOR_UPDATES,
    read_only_event_preflight: bool = False,
    diagnostic_policy_checkpoint: str | None = None,
    enable_collapse_diagnostics: bool = DEFAULT_ENABLE_COLLAPSE_DIAGNOSTICS,
    collapse_diagnostics_csv: str | None = None,
    actor_update_safety_csv: str | None = None,
    actor_update_accumulator_csv: str | None = None,
    logit_trust_region_update_trace_csv: str | None = None,
    soft_trust_region_update_trace_csv: str | None = None,
    action_diagnostics_detail: str = DEFAULT_ACTION_DIAGNOSTICS_DETAIL,
    enable_reset_audit: bool = DEFAULT_ENABLE_RESET_AUDIT,
    enable_movement_audit: bool = DEFAULT_ENABLE_MOVEMENT_AUDIT,
    enable_action_quality_audit: bool = DEFAULT_ENABLE_ACTION_QUALITY_AUDIT,
    enable_semantic_mapping_audit: bool = DEFAULT_ENABLE_SEMANTIC_MAPPING_AUDIT,
    accepted_update_direction_audit: bool = DEFAULT_ACCEPTED_UPDATE_DIRECTION_AUDIT,
    movement_audit_detail: str = DEFAULT_MOVEMENT_AUDIT_DETAIL,
    semantic_straight_angle_threshold: float = DEFAULT_SEMANTIC_STRAIGHT_ANGLE_THRESHOLD,
    semantic_turn_angle_threshold_min: float = DEFAULT_SEMANTIC_TURN_ANGLE_THRESHOLD_MIN,
    semantic_turn_angle_threshold_max: float = DEFAULT_SEMANTIC_TURN_ANGLE_THRESHOLD_MAX,
    determinism_report_dir: str | None = None,
    run_label: str | None = None,
    experiment_group: str | None = None,
    model_init_seed: int | None = None,
    optimizer_init_seed: int | None = None,
    deterministic_algorithms: bool = False,
    candidate_level_diagnostics_csv: str | None = None,
    candidate_level_diagnostics_max_samples_per_episode: int = 0,
    candidate_level_diagnostics_top_k: int = 3,
    pregate_shadow_diagnostics_dir: str | None = None,
    checkpoint_stage: str = "M17",
):
    normalized_runtime_candidate_structure_variant = (
        str(runtime_candidate_structure_variant or "control").strip().lower()
    )
    determinism_global_seed_trace = set_global_determinism(
        int(seed), deterministic_algorithms=bool(deterministic_algorithms)
    )
    determinism_run_label = str(run_label or f"seed{int(seed)}_ep{int(train_episodes)}")
    determinism_experiment_group = str(experiment_group or "training")
    determinism_model_init_seed = int(seed if model_init_seed is None else model_init_seed)
    determinism_optimizer_init_seed = int(
        determinism_model_init_seed if optimizer_init_seed is None else optimizer_init_seed
    )
    normalized_reward_mode = _normalize_reward_mode(reward_mode)
    normalized_sumo_metric_profile = normalize_sumo_metric_profile(sumo_metric_profile)
    normalized_reward_profile = _normalize_reward_profile(reward_profile)
    normalized_reward_scale = _normalize_reward_scale(reward_scale)
    normalized_reward_diagnostics_mode = _normalize_reward_diagnostics_mode(reward_diagnostics_mode)
    normalized_diagnostics_accumulator_mode = _normalize_diagnostics_accumulator_mode(
        diagnostics_accumulator_mode
    )
    normalized_raw_artifact_policy = _normalize_raw_artifact_policy(raw_artifact_policy)
    normalized_movement_feature_group = _normalize_runtime_movement_feature_group(
        candidate_feature_version, movement_feature_group
    )
    normalized_candidate_scoring_profile = validate_candidate_scoring_profile(
        candidate_scoring_profile
    )
    normalized_lambda_quality = float(lambda_quality)
    normalized_checkpoint_policy = _normalize_checkpoint_policy(checkpoint_policy)
    normalized_semantic_update_guard_version = normalize_semantic_update_guard_version(
        semantic_update_guard_version
    )
    normalized_semantic_update_guard_mode = normalize_semantic_update_guard_mode(
        semantic_update_guard_mode
    )
    normalized_periodic_checkpoint_interval = int(periodic_checkpoint_interval)
    if (
        checkpoint_policy_saves_periodic(normalized_checkpoint_policy)
        and normalized_periodic_checkpoint_interval <= 0
    ):
        raise ValueError(
            f"periodic_checkpoint_interval is fixed at {DEFAULT_PERIODIC_CHECKPOINT_INTERVAL}, got {periodic_checkpoint_interval}."
        )
    normalized_critic_context_mode = normalize_critic_context_mode(critic_context_mode)
    normalized_candidate_context_margin_reference = (
        None
        if candidate_context_margin_reference is None
        else float(candidate_context_margin_reference)
    )
    normalized_candidate_q_context_scope = (
        str(candidate_q_context_scope or "legacy_global").strip().lower()
    )
    if normalized_candidate_q_context_scope not in {"legacy_global", "local_unicomm"}:
        raise ValueError("candidate_q_context_scope must be one of: legacy_global, local_unicomm.")
    normalized_unicomm_aux_loss_weight = max(0.0, float(unicomm_aux_loss_weight or 0.0))
    normalized_candidate_dynamics_aux_loss_weight = max(
        0.0, float(candidate_dynamics_aux_loss_weight or 0.0)
    )
    if (
        normalized_critic_context_mode == CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1
        and normalized_candidate_q_context_scope != "local_unicomm"
    ):
        raise ValueError(
            "v53 unicomm critic context requires candidate_q_context_scope='local_unicomm'."
        )
    if (
        normalized_candidate_context_margin_reference is not None
        and normalized_candidate_context_margin_reference <= 0.0
    ):
        raise ValueError(
            f"candidate_context_margin_reference must be positive when provided, got {candidate_context_margin_reference!r}."
        )
    normalized_critic_state_scale_profile = normalize_critic_state_scale_profile(
        critic_state_scale_profile
    )
    normalized_critic_time_feature_profile = normalize_critic_time_feature_profile(
        critic_time_feature_profile
    )
    normalized_critic_total_feature_profile = normalize_critic_total_feature_profile(
        critic_total_feature_profile
    )
    bounded_log_required = (
        normalized_critic_total_feature_profile == CRITIC_TOTAL_FEATURE_PROFILE_BOUNDED_LOG
    )
    normalized_critic_total_stop_reference = normalize_critic_total_reference(
        critic_total_stop_reference,
        field_name="critic_total_stop_reference",
        required=bounded_log_required,
    )
    normalized_critic_total_wait_reference = normalize_critic_total_reference(
        critic_total_wait_reference,
        field_name="critic_total_wait_reference",
        required=bounded_log_required,
    )
    normalized_critic_wait_total_transform = normalize_critic_wait_total_transform(
        critic_wait_total_transform
    )
    normalized_critic_wait_total_clip_value = normalize_critic_wait_total_clip_value(
        critic_wait_total_clip_value
    )
    normalized_critic_wait_total_scale_value = normalize_critic_wait_total_scale_value(
        critic_wait_total_scale_value
    )
    train_action_mode = validate_action_modes(train_action_mode, "greedy")[0]
    normalized_return_mode = str(return_mode or "gae").strip().lower()
    normalized_advantage_policy_transform = normalize_advantage_policy_transform(
        advantage_policy_transform
    )
    normalized_critic_target_profile = normalize_critic_target_profile(critic_target_profile)
    normalized_candidate_action_q_loss_weight = max(
        0.0, float(candidate_action_q_loss_weight or 0.0)
    )
    normalized_candidate_advantage_actor_loss_weight = max(
        0.0, float(candidate_advantage_actor_loss_weight or 0.0)
    )
    normalized_candidate_distill_kl_loss_weight = max(
        0.0, float(candidate_distill_kl_loss_weight or 0.0)
    )
    normalized_candidate_distill_temperature = max(
        1e-06, float(candidate_distill_temperature or 1.0)
    )
    normalized_candidate_distill_calibration_mode = (
        str(candidate_distill_calibration_mode or "none").strip().lower()
    )
    if normalized_candidate_distill_calibration_mode not in {"none", "row_center_scale_v1"}:
        raise ValueError(
            "candidate_distill_calibration_mode must be one of: none, row_center_scale_v1."
        )
    normalized_candidate_distill_calibration_min_scale = max(
        1e-12, float(candidate_distill_calibration_min_scale or 1e-06)
    )
    normalized_execution_mismatch_distill_weight = min(
        1.0, max(0.0, float(execution_mismatch_distill_weight or 0.0))
    )
    normalized_residual_saturation_penalty_weight = max(
        0.0, float(residual_saturation_penalty_weight or 0.0)
    )
    normalized_residual_saturation_threshold = max(0.0, float(residual_saturation_threshold or 0.0))
    normalized_candidate_quality_rank_loss_weight = max(
        0.0, float(candidate_quality_rank_loss_weight or 0.0)
    )
    normalized_candidate_quality_rank_target_profile = (
        normalize_candidate_quality_rank_target_profile(candidate_quality_rank_target_profile)
    )
    normalized_candidate_quality_rank_temperature = max(
        1e-06, float(candidate_quality_rank_temperature or 0.2)
    )
    normalized_candidate_quality_rank_min_spread = max(
        0.0, float(candidate_quality_rank_min_spread or 0.0)
    )
    normalized_candidate_quality_rank_min_pressure = max(
        0.0, float(candidate_quality_rank_min_pressure or 0.0)
    )
    normalized_standardize_actor_loss_scale = resolve_standardize_actor_loss_scale(
        normalized_advantage_policy_transform, standardize_actor_loss_scale
    )
    normalized_policy_update_mode = _resolve_v102_policy_update_mode(
        normalized_runtime_candidate_structure_variant, policy_update_mode
    )
    normalized_ppo_clip_coef = normalize_ppo_clip_coef(ppo_clip_coef)
    normalized_ppo_epochs = max(1, int(ppo_epochs))
    normalized_trust_region_retry_scales_tuple = parse_trust_region_retry_scales(
        trust_region_retry_scales
    )
    normalized_trust_region_retry_scales = ",".join(
        (str(float(scale)) for scale in normalized_trust_region_retry_scales_tuple)
    )
    normalized_soft_trust_region_mode = (
        str(soft_trust_region_mode or DEFAULT_SOFT_TRUST_REGION_MODE).strip().lower()
    )
    if normalized_soft_trust_region_mode not in SOFT_TRUST_REGION_MODES:
        supported = ", ".join(SOFT_TRUST_REGION_MODES)
        raise ValueError(
            f"Unsupported soft_trust_region_mode={soft_trust_region_mode!r}. Supported: {supported}."
        )
    normalized_soft_param_interpolation_alphas_tuple = parse_soft_param_interpolation_alphas(
        soft_param_interpolation_alphas
    )
    normalized_soft_param_interpolation_alphas = ",".join(
        (str(float(alpha)) for alpha in normalized_soft_param_interpolation_alphas_tuple)
    )
    normalized_soft_threshold_profile = (
        str(soft_threshold_profile or DEFAULT_SOFT_THRESHOLD_PROFILE).strip()
        or DEFAULT_SOFT_THRESHOLD_PROFILE
    )
    normalized_soft_trust_region_reference_mode = normalize_soft_trust_region_reference_mode(
        soft_trust_region_reference_mode
    )
    if normalized_return_mode not in RETURN_MODES:
        raise ValueError(f"Unsupported return_mode={return_mode!r}.")
    normalized_rollout_update_steps = validate_formal_rollout_update_contract(
        train_episodes=int(train_episodes),
        rollout_update_steps=int(rollout_update_steps),
        debug_per_decision_update=bool(debug_per_decision_update),
    )
    if normalized_policy_update_mode == "ppo_clip":
        if normalized_return_mode not in ROLLOUT_RETURN_MODES:
            supported = ", ".join(ROLLOUT_RETURN_MODES)
            raise ValueError(
                f"policy_update_mode='ppo_clip' requires rollout return targets ({supported}); got return_mode={return_mode!r}."
            )
        if bool(debug_per_decision_update):
            raise ValueError(
                "policy_update_mode='ppo_clip' requires rollout updates; disable debug_per_decision_update."
            )
        if bool(enable_actor_update_accumulator):
            raise ValueError(
                "policy_update_mode='ppo_clip' is not supported with actor_update_accumulator."
            )
        if normalized_ppo_epochs != 1:
            raise ValueError(
                "ppo_epochs>1 is not enabled in this guarded runtime yet; use --ppo-epochs 1 for the v2.2 PPO-clip baseline."
            )
    normalized_learning_action_source = (
        str(learning_action_source or DEFAULT_LEARNING_ACTION_SOURCE).strip().lower()
    )
    if normalized_learning_action_source not in LEARNING_ACTION_SOURCES:
        supported = ", ".join(LEARNING_ACTION_SOURCES)
        raise ValueError(
            f"Unsupported learning_action_source={learning_action_source!r}. Supported: {supported}."
        )
    normalized_decision_eligibility_mode = normalize_decision_eligibility_mode(
        decision_eligibility_mode,
        legacy_enable_decision_eligibility_mask=bool(enable_decision_eligibility_mask),
    )
    normalized_pre_dispatch_legal_mask_mode = normalize_pre_dispatch_legal_mask_mode(
        pre_dispatch_legal_mask_mode,
        legacy_enable_pre_dispatch_legal_mask=bool(enable_pre_dispatch_legal_mask),
    )
    if normalized_policy_update_mode == "ppo_clip" and normalized_ppo_epochs != 1:
        raise ValueError(
            "ppo_epochs>1 is not enabled in this guarded runtime yet; use --ppo-epochs 1 for the v2.2 PPO-clip baseline."
        )
    normalized_action_diagnostics_detail = (
        str(action_diagnostics_detail or DEFAULT_ACTION_DIAGNOSTICS_DETAIL).strip().lower()
    )
    if normalized_action_diagnostics_detail not in ACTION_DIAGNOSTICS_DETAIL_MODES:
        raise ValueError(f"Unsupported action_diagnostics_detail={action_diagnostics_detail!r}.")
    normalized_actor_update_safety_profile = normalize_actor_update_safety_profile(
        actor_update_safety_profile
    )
    normalized_late_margin_soft_start_episode = max(0, int(late_margin_soft_start_episode))
    normalized_late_margin_actor_loss_scale = float(late_margin_actor_loss_scale)
    normalized_late_logit_margin_threshold_multiplier = float(
        late_logit_margin_threshold_multiplier
    )
    resolve_actor_update_safety_profile(
        enable_update_safety=bool(enable_update_safety),
        actor_update_safety_profile=normalized_actor_update_safety_profile,
        current_episode=None,
        max_top2_logit_margin_mean=float(max_top2_logit_margin_mean),
        max_mean_abs_logit_delta=max_mean_abs_logit_delta,
        max_top1_action_change_rate=max_top1_action_change_rate,
        late_margin_soft_start_episode=normalized_late_margin_soft_start_episode,
        late_margin_actor_loss_scale=normalized_late_margin_actor_loss_scale,
        late_logit_margin_threshold_multiplier=normalized_late_logit_margin_threshold_multiplier,
    )
    normalized_r2_component_weights = _normalize_r2_component_weights(r2_component_weights)
    normalized_pressure_component_weights = _normalize_pressure_component_weights(
        pressure_component_weights
    )
    if int(dispatch_min_hold_decisions) < 0:
        raise ValueError(
            f"dispatch_min_hold_decisions must be non-negative, got {dispatch_min_hold_decisions}."
        )
    normalized_sumo_backend = configure_sumo_backend(sumo_backend)
    normalized_pressure_component_weights = _normalize_pressure_component_weights(
        pressure_component_weights
    )
    start = time.perf_counter()
    normalized_warm_start_checkpoint = (
        str(warm_start_checkpoint).strip() if warm_start_checkpoint else None
    )
    normalized_diagnostic_policy_checkpoint = (
        str(diagnostic_policy_checkpoint).strip() if diagnostic_policy_checkpoint else None
    )
    if bool(resume) and normalized_warm_start_checkpoint:
        raise ValueError("--warm-start-checkpoint cannot be used with --resume.")
    if normalized_diagnostic_policy_checkpoint:
        if not bool(read_only_event_preflight):
            raise ValueError(
                "diagnostic_policy_checkpoint requires read_only_event_preflight=true."
            )
        if (
            normalized_runtime_candidate_structure_variant
            != V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT
        ):
            raise ValueError(
                "diagnostic_policy_checkpoint is only valid for the V93 actor-event variant."
            )
        if bool(resume) or normalized_warm_start_checkpoint:
            raise ValueError("diagnostic_policy_checkpoint is not a resume or warm-start source.")
    if resume:
        raise ValueError(
            "use short_train with a source checkpoint; same-run resume is not supported"
        )
    existing_train_rows = []
    start_episode = 0
    diagnostic_actor_state_dict = None
    diagnostic_critic_state_dict = None
    if normalized_warm_start_checkpoint:
        actor, critic, actor_optimizer, critic_optimizer, reference_dims = (
            load_m13_warm_start_state(
                checkpoint=normalized_warm_start_checkpoint,
                hidden_dim=hidden_dim,
                critic_hidden_dim=critic_hidden_dim,
                learning_rate=learning_rate,
            )
        )
    else:
        actor, critic, actor_optimizer, critic_optimizer, reference_dims = load_m13_resume_state(
            checkpoint=checkpoint,
            resume=False,
            hidden_dim=hidden_dim,
            critic_hidden_dim=critic_hidden_dim,
            learning_rate=learning_rate,
            expected_start_step=0,
        )
    schedule = build_episode_schedule(
        train_scenarios=train_scenarios, start_episode=start_episode, train_episodes=train_episodes
    )
    selected_train_episodes = (
        {int(schedule[0]["train_episode"]), int(schedule[-1]["train_episode"])}
        if schedule
        else set()
    )
    new_train_rows = []
    periodic_checkpoint_paths = []
    for item in schedule:
        row, actor, critic, actor_optimizer, critic_optimizer, reference_dims = _run_train_episode(
            scenario=item["scenario"],
            candidate_structure_variant=normalized_runtime_candidate_structure_variant,
            train_episode=int(item["train_episode"]),
            episode_cycle=int(item["episode_cycle"]),
            base_seed=int(seed),
            seed=resolve_train_episode_seed(
                int(seed), int(item["train_episode"]), mode=episode_seed_mode
            ),
            episode_seed_mode=episode_seed_mode,
            episode_metrics_csv=episode_metrics_csv,
            raw_artifact_policy=normalized_raw_artifact_policy,
            preserve_selected_artifacts=int(item["train_episode"]) in selected_train_episodes,
            actor=actor,
            critic=critic,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            reference_dims=reference_dims,
            candidate_feature_version=candidate_feature_version,
            movement_feature_group=normalized_movement_feature_group,
            movement_token_version=movement_token_version,
            neighbor_context_mode=neighbor_context_mode,
            candidate_scoring_profile=normalized_candidate_scoring_profile,
            lambda_quality=normalized_lambda_quality,
            state_feature_version=state_feature_version,
            semantic_mask_mode=semantic_mask_mode,
            static_context_cache=bool(static_context_cache),
            lane_metric_snapshot=bool(lane_metric_snapshot),
            hidden_dim=hidden_dim,
            critic_hidden_dim=critic_hidden_dim,
            critic_context_mode=normalized_critic_context_mode,
            candidate_context_margin_reference=normalized_candidate_context_margin_reference,
            candidate_q_context_scope=normalized_candidate_q_context_scope,
            unicomm_aux_loss_weight=float(normalized_unicomm_aux_loss_weight),
            critic_state_scale_profile=normalized_critic_state_scale_profile,
            critic_time_feature_profile=normalized_critic_time_feature_profile,
            critic_total_feature_profile=normalized_critic_total_feature_profile,
            critic_total_stop_reference=normalized_critic_total_stop_reference,
            critic_total_wait_reference=normalized_critic_total_wait_reference,
            critic_wait_total_transform=normalized_critic_wait_total_transform,
            critic_wait_total_clip_value=normalized_critic_wait_total_clip_value,
            critic_wait_total_scale_value=normalized_critic_wait_total_scale_value,
            sumo_steps_per_decision=sumo_steps_per_decision,
            sumo_metric_profile=normalized_sumo_metric_profile,
            dispatch_policy=dispatch_policy,
            dispatch_min_hold_decisions=int(dispatch_min_hold_decisions),
            sumo_backend=normalized_sumo_backend,
            learning_rate=learning_rate,
            entropy_coef=entropy_coef,
            value_coef=value_coef,
            train_action_mode=train_action_mode,
            sampling_temperature=float(sampling_temperature),
            epsilon_start=float(epsilon_start),
            epsilon_end=float(epsilon_end),
            epsilon_decay_episodes=int(epsilon_decay_episodes),
            exploration_seed=exploration_seed,
            return_mode=return_mode,
            advantage_policy_transform=normalized_advantage_policy_transform,
            critic_target_profile=normalized_critic_target_profile,
            standardize_actor_loss_scale=float(normalized_standardize_actor_loss_scale),
            policy_update_mode=normalized_policy_update_mode,
            ppo_clip_coef=float(normalized_ppo_clip_coef),
            ppo_epochs=int(normalized_ppo_epochs),
            enable_logit_delta_trust_region=bool(enable_logit_delta_trust_region),
            max_logit_delta_mean=float(max_logit_delta_mean),
            max_top1_changed_rate=float(max_top1_changed_rate),
            trust_region_retry_scales=normalized_trust_region_retry_scales,
            enable_soft_logit_trust_region=bool(enable_soft_logit_trust_region),
            soft_trust_region_mode=normalized_soft_trust_region_mode,
            soft_max_logit_delta_mean=float(soft_max_logit_delta_mean),
            soft_max_top1_changed_rate=float(soft_max_top1_changed_rate),
            soft_max_policy_kl_mean=float(soft_max_policy_kl_mean),
            soft_param_interpolation_alphas=normalized_soft_param_interpolation_alphas,
            soft_trust_region_max_skip_rate=float(soft_trust_region_max_skip_rate),
            soft_threshold_profile=normalized_soft_threshold_profile,
            soft_trust_region_reference_mode=normalized_soft_trust_region_reference_mode,
            traffic_aware_acceptance=bool(traffic_aware_acceptance),
            enable_pure_margin_bounded_route=bool(enable_pure_margin_bounded_route),
            candidate_action_q_loss_weight=float(normalized_candidate_action_q_loss_weight),
            candidate_advantage_actor_loss_weight=float(
                normalized_candidate_advantage_actor_loss_weight
            ),
            candidate_dynamics_aux_loss_weight=float(normalized_candidate_dynamics_aux_loss_weight),
            candidate_distill_kl_loss_weight=float(normalized_candidate_distill_kl_loss_weight),
            candidate_distill_temperature=float(normalized_candidate_distill_temperature),
            candidate_distill_calibration_mode=normalized_candidate_distill_calibration_mode,
            candidate_distill_calibration_min_scale=float(
                normalized_candidate_distill_calibration_min_scale
            ),
            execution_mismatch_distill_weight=float(normalized_execution_mismatch_distill_weight),
            residual_saturation_penalty_weight=float(normalized_residual_saturation_penalty_weight),
            residual_saturation_threshold=float(normalized_residual_saturation_threshold),
            candidate_quality_rank_loss_weight=float(normalized_candidate_quality_rank_loss_weight),
            candidate_quality_rank_target_profile=str(
                normalized_candidate_quality_rank_target_profile
            ),
            candidate_quality_rank_temperature=float(normalized_candidate_quality_rank_temperature),
            candidate_quality_rank_min_spread=float(normalized_candidate_quality_rank_min_spread),
            candidate_quality_rank_min_pressure=float(
                normalized_candidate_quality_rank_min_pressure
            ),
            semantic_update_guard_version=normalized_semantic_update_guard_version,
            semantic_update_guard_mode=normalized_semantic_update_guard_mode,
            gamma=float(gamma),
            n_step=int(n_step),
            gae_lambda=float(gae_lambda),
            rollout_update_steps=int(normalized_rollout_update_steps),
            learning_action_source=normalized_learning_action_source,
            debug_per_decision_update=bool(debug_per_decision_update),
            enable_decision_eligibility_mask=bool(enable_decision_eligibility_mask),
            enable_pre_dispatch_legal_mask=bool(enable_pre_dispatch_legal_mask),
            decision_eligibility_mode=normalized_decision_eligibility_mode,
            pre_dispatch_legal_mask_mode=normalized_pre_dispatch_legal_mask_mode,
            enable_update_safety=bool(enable_update_safety),
            actor_update_safety_profile=normalized_actor_update_safety_profile,
            late_margin_soft_start_episode=int(normalized_late_margin_soft_start_episode),
            late_margin_actor_loss_scale=float(normalized_late_margin_actor_loss_scale),
            late_logit_margin_threshold_multiplier=float(
                normalized_late_logit_margin_threshold_multiplier
            ),
            min_actor_loss_valid_rate=float(min_actor_loss_valid_rate),
            max_advantage_std=float(max_advantage_std),
            max_critic_loss_for_actor_update=float(max_critic_loss_for_actor_update),
            max_top2_logit_margin_mean=float(max_top2_logit_margin_mean),
            max_return_std=max_return_std,
            max_mean_abs_logit_delta=max_mean_abs_logit_delta,
            max_top1_action_change_rate=max_top1_action_change_rate,
            actor_grad_clip_norm=actor_grad_clip_norm,
            critic_grad_clip_norm=critic_grad_clip_norm,
            skip_actor_update_on_unsafe_rollout=bool(skip_actor_update_on_unsafe_rollout),
            critic_update_on_unsafe_rollout=bool(critic_update_on_unsafe_rollout),
            enable_actor_update_accumulator=bool(enable_actor_update_accumulator),
            min_actor_valid_samples_per_update=int(min_actor_valid_samples_per_update),
            max_actor_accumulated_rollouts=int(max_actor_accumulated_rollouts),
            freeze_actor_updates=bool(freeze_actor_updates),
            read_only_event_preflight=bool(read_only_event_preflight),
            diagnostic_actor_state_dict=diagnostic_actor_state_dict,
            diagnostic_critic_state_dict=diagnostic_critic_state_dict,
            enable_collapse_diagnostics=bool(enable_collapse_diagnostics),
            collapse_diagnostics_csv=collapse_diagnostics_csv,
            actor_update_safety_csv=actor_update_safety_csv,
            actor_update_accumulator_csv=actor_update_accumulator_csv,
            logit_trust_region_update_trace_csv=logit_trust_region_update_trace_csv,
            soft_trust_region_update_trace_csv=soft_trust_region_update_trace_csv,
            action_diagnostics_detail=normalized_action_diagnostics_detail,
            enable_reset_audit=bool(enable_reset_audit),
            enable_movement_audit=bool(enable_movement_audit),
            enable_action_quality_audit=bool(enable_action_quality_audit),
            enable_semantic_mapping_audit=bool(enable_semantic_mapping_audit),
            accepted_update_direction_audit=bool(accepted_update_direction_audit),
            movement_audit_detail=str(movement_audit_detail),
            semantic_straight_angle_threshold=float(semantic_straight_angle_threshold),
            semantic_turn_angle_threshold_min=float(semantic_turn_angle_threshold_min),
            semantic_turn_angle_threshold_max=float(semantic_turn_angle_threshold_max),
            reward_mode=normalized_reward_mode,
            reward_profile=normalized_reward_profile,
            reward_scale=normalized_reward_scale,
            reward_diagnostics_mode=normalized_reward_diagnostics_mode,
            v50_unicorn_reward_detail_csv=v50_unicorn_reward_detail_csv,
            diagnostics_accumulator_mode=normalized_diagnostics_accumulator_mode,
            r2_component_weights=normalized_r2_component_weights,
            pressure_component_weights=normalized_pressure_component_weights,
            determinism_report_dir=determinism_report_dir,
            determinism_run_label=determinism_run_label,
            determinism_experiment_group=determinism_experiment_group,
            determinism_global_seed_trace=determinism_global_seed_trace,
            determinism_model_init_seed=determinism_model_init_seed,
            determinism_optimizer_init_seed=determinism_optimizer_init_seed,
            deterministic_algorithms=bool(deterministic_algorithms),
            candidate_level_diagnostics_csv=candidate_level_diagnostics_csv,
            candidate_level_diagnostics_max_samples_per_episode=int(
                candidate_level_diagnostics_max_samples_per_episode
            ),
            candidate_level_diagnostics_top_k=int(candidate_level_diagnostics_top_k),
            pregate_shadow_diagnostics_dir=pregate_shadow_diagnostics_dir,
        )
        new_train_rows.append(row)
        if train_metrics_csv and _should_write_train_reward_factor_trace_for_variant(
            actor_arch=getattr(actor, "actor_arch", ""),
            candidate_structure_variant=normalized_runtime_candidate_structure_variant,
        ):
            append_training_reward_factor_trace_for_episode(
                Path(train_metrics_csv).with_name("train_reward_factor_trace.csv"), row
            )
        if train_metrics_csv:
            append_csv_rows(
                train_metrics_csv,
                list(
                    dict.fromkeys(
                        train_metric_fields_for_candidate_structure_variant(
                            normalized_runtime_candidate_structure_variant
                        )
                        + ["sumo_metric_profile"]
                    )
                ),
                [row],
            )
        _append_candidate_episode_metric_row(
            csv_path=episode_metrics_csv,
            scenario=str(item["scenario"]),
            seed=resolve_train_episode_seed(
                int(seed), int(item["train_episode"]), mode=episode_seed_mode
            ),
            episode=int(item["train_episode"]),
            split="train",
            row=row,
            notes=f"episode_cycle={int(item['episode_cycle'])}; episode-seed-mode={episode_seed_mode}",
        )
        completed_episodes = int(item["train_episode"] + 1)
        if (
            checkpoint_policy_saves_periodic(normalized_checkpoint_policy)
            and completed_episodes % int(normalized_periodic_checkpoint_interval) == 0
        ):
            periodic_checkpoint_path = resolve_periodic_checkpoint_path(
                checkpoint, completed_episodes=completed_episodes
            )
            save_base_checkpoint(
                path=periodic_checkpoint_path,
                metadata={
                    "stage": str(checkpoint_stage),
                    "checkpoint_stage": str(checkpoint_stage),
                    "checkpoint_role": "periodic",
                    "fresh_init": not bool(resume),
                    "resume": bool(resume),
                    "checkpoint_policy": str(normalized_checkpoint_policy),
                    "periodic_checkpoint_interval": int(normalized_periodic_checkpoint_interval),
                    "periodic_checkpoint_dir": resolve_periodic_checkpoint_dir(checkpoint),
                    "at_train_episode": int(item["train_episode"]),
                    "completed_episodes": int(completed_episodes),
                    "next_train_step": int(completed_episodes),
                    "next_train_episode": int(completed_episodes),
                    "train_scenarios": list(train_scenarios),
                    "reward_mode": str(normalized_reward_mode),
                    "reward_profile": str(normalized_reward_profile),
                    "reward_scale": float(normalized_reward_scale),
                    "hidden_dim": int(hidden_dim),
                    "critic_hidden_dim": int(critic_hidden_dim),
                    "critic_context_mode": str(normalized_critic_context_mode),
                    "movement_token_version": str(movement_token_version),
                    "neighbor_context_mode": str(neighbor_context_mode),
                    **_candidate_feature_checkpoint_metadata(candidate_feature_version),
                },
                summary={
                    "train_episode": int(item["train_episode"]),
                    "committed_train_episode": int(item["train_episode"]),
                    "next_train_episode": int(completed_episodes),
                    "execution_status": str(row.get("execution_status", "not_started")),
                    "training_update_status": str(
                        row.get("training_update_status", "not_evaluated")
                    ),
                    "training_quality_status": str(
                        row.get("training_quality_status", "not_evaluated")
                    ),
                },
                actor_state_dict=actor.state_dict(),
                critic_state_dict=critic.state_dict(),
                actor_optimizer_state_dict=actor_optimizer.state_dict(),
                critic_optimizer_state_dict=critic_optimizer.state_dict(),
                reference_dims=reference_dims,
                rng_state=capture_rng_state(),
            )
            periodic_checkpoint_paths.append(str(periodic_checkpoint_path))
    if checkpoint_policy_saves_last(normalized_checkpoint_policy):
        save_base_checkpoint(
            path=checkpoint,
            metadata={
                "stage": "M17",
                "fresh_init": not bool(resume),
                "checkpoint_policy": str(normalized_checkpoint_policy),
                "periodic_checkpoint_interval": int(normalized_periodic_checkpoint_interval),
                "periodic_checkpoint_dir": resolve_periodic_checkpoint_dir(checkpoint),
                "periodic_checkpoint_paths": list(periodic_checkpoint_paths),
                "train_scenarios": list(train_scenarios),
                "resume": bool(resume),
                "warm_start_checkpoint": str(normalized_warm_start_checkpoint or ""),
                "warm_start_enabled": bool(normalized_warm_start_checkpoint),
                "critic_target_profile": str(normalized_critic_target_profile),
                "start_episode": int(start_episode),
                "end_episode": int(item["train_episode"]),
                "committed_train_episode": int(item["train_episode"]),
                "next_train_step": int(item["train_episode"] + 1),
                "next_train_episode": int(item["train_episode"] + 1),
                "reward_mode": str(reward_mode),
                "reward_scale": float(reward_scale),
                "hidden_dim": int(hidden_dim),
                "critic_hidden_dim": int(critic_hidden_dim),
                "critic_context_mode": str(normalized_critic_context_mode),
                "critic_state_scale_profile": str(normalized_critic_state_scale_profile),
                "critic_time_feature_profile": str(normalized_critic_time_feature_profile),
                "critic_total_feature_profile": str(normalized_critic_total_feature_profile),
                "critic_total_stop_reference": float(normalized_critic_total_stop_reference or 0.0),
                "critic_total_wait_reference": float(normalized_critic_total_wait_reference or 0.0),
                "candidate_context_margin_reference": float(
                    normalized_candidate_context_margin_reference or 0.0
                ),
            },
            summary={
                "train_episode": int(item["train_episode"]),
                "committed_train_episode": int(item["train_episode"]),
                "next_train_episode": int(item["train_episode"] + 1),
                "execution_status": str(row.get("execution_status", "not_started")),
                "training_update_status": str(row.get("training_update_status", "not_evaluated")),
                "training_quality_status": str(row.get("training_quality_status", "not_evaluated")),
            },
            actor_state_dict=actor.state_dict(),
            critic_state_dict=critic.state_dict(),
            actor_optimizer_state_dict=actor_optimizer.state_dict(),
            critic_optimizer_state_dict=critic_optimizer.state_dict(),
            reference_dims=reference_dims,
            rng_state=capture_rng_state(),
        )
    all_train_rows = (
        load_csv_rows(train_metrics_csv)
        if train_metrics_csv
        else [*existing_train_rows, *new_train_rows]
    )
    end_episode = int(schedule[-1]["train_episode"])
    return {
        "start_episode": int(start_episode),
        "end_episode": int(end_episode),
        "checkpoint_policy": str(normalized_checkpoint_policy),
        "periodic_checkpoint_interval": int(normalized_periodic_checkpoint_interval),
        "periodic_checkpoint_dir": resolve_periodic_checkpoint_dir(checkpoint),
        "periodic_checkpoint_paths": list(periodic_checkpoint_paths),
        "last_checkpoint_path": str(checkpoint),
        "fresh_init": not bool(resume),
        "resume": bool(resume),
        "warm_start_checkpoint": str(normalized_warm_start_checkpoint or ""),
        "warm_start_enabled": bool(normalized_warm_start_checkpoint),
        "critic_target_profile": str(normalized_critic_target_profile),
        "train_rows_current_run": new_train_rows,
        "train_rows_all": all_train_rows,
        "actor": actor,
        "critic": critic,
        "actor_optimizer": actor_optimizer,
        "critic_optimizer": critic_optimizer,
        "reference_dims": reference_dims,
        "timing": {"total_wall_time_sec": time.perf_counter() - start},
    }




def _build_rollout_return_targets_for_variant(
    *,
    candidate_structure_variant: str,
    rollout_buffer: list[dict[str, Any]],
    next_values: torch.Tensor,
    return_mode: str,
    gamma: float,
    n_step: int,
    gae_lambda: float,
    compare_legacy_transition_targets: bool = False,
) -> dict[str, Any]:
    rewards = torch.stack(
        [item["rewards"].detach().float() for item in rollout_buffer], dim=0
    )
    values_for_returns = torch.stack(
        [item["values_detached"].detach().float() for item in rollout_buffer], dim=0
    )
    dones = torch.stack(
        [item["done_flags"].detach().bool() for item in rollout_buffer], dim=0
    )
    normalized_variant = str(candidate_structure_variant).strip().lower()
    if _uses_actor_decision_event(normalized_variant):
        event_mask = torch.stack(
            [
                item["learning_action_valid_mask"].detach().bool()
                for item in rollout_buffer
            ],
            dim=0,
        )
        event_result = compute_actor_decision_event_returns_v93(
            rewards,
            values_for_returns,
            dones=dones,
            event_mask=event_mask,
            gamma=float(gamma),
            gae_lambda=float(gae_lambda),
        )
        diagnostics = dict(event_result["diagnostics"])
        event_advantages = event_result["event_advantages"]
        diagnostics.setdefault(
            "return_mean", float(diagnostics.get("actor_event_target_mean", 0.0))
        )
        diagnostics.setdefault(
            "return_std", float(diagnostics.get("actor_event_target_std", 0.0))
        )
        diagnostics.setdefault(
            "advantage_mean",
            float(event_advantages.mean().item())
            if event_advantages.numel()
            else 0.0,
        )
        diagnostics.setdefault(
            "advantage_std",
            float(event_advantages.float().std(unbiased=False).item())
            if event_advantages.numel()
            else 0.0,
        )
        closed_event_mask = event_result["closed_event_mask"].bool()
        if bool(compare_legacy_transition_targets):
            legacy_targets_2d, _legacy_diagnostics = compute_rollout_return_targets(
                rewards,
                values_for_returns,
                dones=dones,
                next_values=next_values,
                return_mode=return_mode,
                gamma=float(gamma),
                n_step=int(n_step),
                gae_lambda=float(gae_lambda),
            )
            closed_target_diff = (
                event_result["dense_targets"] - legacy_targets_2d
            ).abs()[closed_event_mask]
            diagnostics["event_vs_transition_target_abs_mean"] = (
                float(closed_target_diff.mean().item())
                if closed_target_diff.numel()
                else 0.0
            )
            diagnostics["event_vs_transition_target_abs_max"] = (
                float(closed_target_diff.max().item())
                if closed_target_diff.numel()
                else 0.0
            )
            diagnostics["event_vs_transition_target_changed_rate"] = (
                float((closed_target_diff > 1.0e-6).float().mean().item())
                if closed_target_diff.numel()
                else 0.0
            )
        tls_ids = list(rollout_buffer[0].get("tls_ids", []))
        tls_summary: dict[str, dict[str, int | float]] = {}
        event_tls_indices = event_result["event_tls_indices"].detach().cpu()
        event_durations = event_result["event_durations"].detach().cpu()
        for tls_index in range(int(event_mask.shape[1])):
            tls_key = (
                str(tls_ids[tls_index])
                if tls_index < len(tls_ids)
                else str(tls_index)
            )
            tls_closed_mask = event_tls_indices == int(tls_index)
            tls_durations = event_durations[tls_closed_mask]
            started = int(event_mask[:, tls_index].sum().item())
            closed = int(tls_closed_mask.sum().item())
            tls_summary[tls_key] = {
                "started_count": started,
                "closed_count": closed,
                "incomplete_count": max(0, started - closed),
                "duration_min": (
                    int(tls_durations.min().item()) if closed else 0
                ),
                "duration_max": (
                    int(tls_durations.max().item()) if closed else 0
                ),
            }
        diagnostics["actor_event_tls_summary"] = tls_summary
        diagnostics["continuation_reward_unassigned_count"] = 0
        diagnostics["actor_event_requested_candidate_mapping_count"] = int(
            diagnostics.get("actor_event_started_count", 0)
        )
        if int(diagnostics.get("continuation_value_bootstrap_count", -1)) != 0:
            raise RuntimeError(
                "Actor-event variants forbid continuation-value bootstrap."
            )
        return {
            "target_returns_2d": event_result["dense_targets"],
            "closed_event_mask_2d": event_result["closed_event_mask"],
            "event_return_result": event_result,
            "diagnostics": diagnostics,
            "rewards": rewards,
            "values_for_returns": values_for_returns,
            "dones": dones,
        }
    target_returns_2d, diagnostics = compute_rollout_return_targets(
        rewards,
        values_for_returns,
        dones=dones,
        next_values=next_values,
        return_mode=return_mode,
        gamma=float(gamma),
        n_step=int(n_step),
        gae_lambda=float(gae_lambda),
    )
    return {
        "target_returns_2d": target_returns_2d,
        "closed_event_mask_2d": None,
        "event_return_result": None,
        "diagnostics": dict(diagnostics),
        "rewards": rewards,
        "values_for_returns": values_for_returns,
        "dones": dones,
    }


def _apply_v93_closed_event_loss_masks(
    *,
    candidate_structure_variant: str,
    actor_loss_mask: torch.Tensor,
    selected_candidate_advantage_loss_mask: torch.Tensor,
    closed_event_mask_2d: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized_variant = str(candidate_structure_variant).strip().lower()
    if not _uses_actor_decision_event(normalized_variant):
        return actor_loss_mask, selected_candidate_advantage_loss_mask
    if closed_event_mask_2d is None:
        raise ValueError("V93 requires closed_event_mask_2d.")
    closed_flat = closed_event_mask_2d.to(
        device=actor_loss_mask.device, dtype=torch.bool
    ).reshape(-1)
    if closed_flat.shape != actor_loss_mask.reshape(-1).shape:
        raise ValueError("V93 closed event mask must match the flattened rollout shape.")
    candidate_mask = selected_candidate_advantage_loss_mask.to(
        device=actor_loss_mask.device, dtype=torch.bool
    ).reshape(-1)
    if candidate_mask.shape != closed_flat.shape:
        raise ValueError("V93 candidate-credit mask must match the closed event mask.")
    return (
        actor_loss_mask.reshape(-1).bool() & closed_flat,
        candidate_mask & closed_flat,
    )


V115_RECOMPUTE_INPUT_NAMES = (
    "movement_tokens",
    "movement_token_mask",
    "cand_feat",
    "actor_cand_mask",
    "candidate_movement_mask",
    "candidate_movement_relation",
)


def _recompute_v115_candidate_dynamics_pred(
    actor,
    rollout_buffer: list[dict[str, Any]],
) -> torch.Tensor:
    if not rollout_buffer:
        raise ValueError("V115 factual recomputation requires a rollout.")
    predict = getattr(actor, "predict_candidate_dynamics", None)
    if not callable(predict):
        raise TypeError(
            "V115 Actor must provide predict_candidate_dynamics()."
        )
    actor_parameter = next(iter(actor.factual_parameters()), None)
    if actor_parameter is None:
        raise ValueError("V115 Actor factual parameters must not be empty.")
    rollout_to_actor_name = {
        "movement_tokens": "movement_tokens",
        "movement_token_mask": "movement_token_mask",
        "cand_feat": "cand_feat",
        "actor_cand_mask": "cand_mask",
        "candidate_movement_mask": "candidate_movement_mask",
        "candidate_movement_relation": "candidate_movement_relation",
    }
    actor_inputs: dict[str, torch.Tensor] = {}
    for rollout_name, actor_name in rollout_to_actor_name.items():
        values = []
        for item in rollout_buffer:
            value = item.get(rollout_name)
            if not torch.is_tensor(value):
                raise RuntimeError(
                    "V115 rollout is missing detached factual input: "
                    f"{rollout_name}"
                )
            if value.requires_grad or value.grad_fn is not None:
                raise RuntimeError(
                    "V115 rollout factual input must be detached: "
                    f"{rollout_name}"
                )
            values.append(value)
        actor_inputs[actor_name] = torch.cat(values, dim=0).to(
            device=actor_parameter.device
        )
    prediction = predict(**actor_inputs)
    if not torch.is_tensor(prediction) or not prediction.requires_grad:
        raise RuntimeError(
            "V115 recomputed candidate_dynamics_pred must retain gradients."
        )
    return prediction


def _attach_policy_advantage_override_to_actor_sample(
    current_actor_sample: dict[str, Any],
    update_result: dict[str, Any],
) -> bool:
    """Carry a primary policy-credit override into the Actor-owned recompute.

    Legacy routes remain exact no-ops. When a primary update used a detached
    policy-credit override, persist that exact target with the Actor sample so
    the later live/accumulated Actor loss that owns the optimizer step consumes
    the same target.
    """
    if not bool(update_result.get("policy_advantage_target_override_used", False)):
        return False
    override = update_result.get("raw_actor_advantage_tensor")
    if not isinstance(override, torch.Tensor):
        raise RuntimeError(
            "policy_advantage_target_override_used=True but raw_actor_advantage_tensor is missing."
        )
    target_rows = int(torch.as_tensor(current_actor_sample["target_returns"]).numel())
    override_flat = override.detach().reshape(-1)
    if int(override_flat.numel()) != target_rows:
        raise RuntimeError(
            "Policy-credit override row mismatch while attaching to Actor sample: "
            f"expected={target_rows}, got={int(override_flat.numel())}."
        )
    actor_mask = torch.as_tensor(
        current_actor_sample["actor_loss_mask"],
        dtype=torch.bool,
        device=override_flat.device,
    ).reshape(-1)
    if int(actor_mask.numel()) != target_rows:
        raise RuntimeError("Actor loss mask row mismatch while attaching policy-credit override.")
    if int(actor_mask.sum().item()) > 0 and not bool(
        torch.isfinite(override_flat[actor_mask]).all().item()
    ):
        raise RuntimeError("Policy-credit override is non-finite on Actor rows.")
    current_actor_sample["policy_advantage_target_override"] = override_flat.clone()
    return True


def _run_rollout_chunk_update(
    *,
    rollout_buffer: list[dict[str, Any]],
    candidate_structure_variant: str = "control",
    next_values: torch.Tensor,
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    entropy_coef: float,
    value_coef: float,
    return_mode: str,
    advantage_policy_transform: str = DEFAULT_ADVANTAGE_POLICY_TRANSFORM,
    critic_target_profile: str = DEFAULT_CRITIC_TARGET_PROFILE,
    standardize_actor_loss_scale: float = 1.0,
    policy_update_mode: str = DEFAULT_POLICY_UPDATE_MODE,
    ppo_clip_coef: float = DEFAULT_PPO_CLIP_COEF,
    ppo_epochs: int = 1,
    enable_logit_delta_trust_region: bool = DEFAULT_LOGIT_DELTA_TRUST_REGION_ENABLED,
    max_logit_delta_mean: float = DEFAULT_MAX_LOGIT_DELTA_MEAN,
    max_top1_changed_rate: float = DEFAULT_MAX_TOP1_CHANGED_RATE,
    trust_region_retry_scales: str | tuple[float, ...] = DEFAULT_TRUST_REGION_RETRY_SCALES,
    enable_soft_logit_trust_region: bool = DEFAULT_SOFT_LOGIT_TRUST_REGION_ENABLED,
    soft_trust_region_mode: str = DEFAULT_SOFT_TRUST_REGION_MODE,
    soft_max_logit_delta_mean: float = DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN,
    soft_max_top1_changed_rate: float = DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE,
    soft_max_policy_kl_mean: float = DEFAULT_SOFT_MAX_POLICY_KL_MEAN,
    soft_param_interpolation_alphas: str | tuple[float, ...] = DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS,
    soft_trust_region_max_skip_rate: float = DEFAULT_SOFT_TRUST_REGION_MAX_SKIP_RATE,
    soft_threshold_profile: str = DEFAULT_SOFT_THRESHOLD_PROFILE,
    soft_trust_region_reference_mode: str = DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE,
    traffic_aware_acceptance: bool = DEFAULT_TRAFFIC_AWARE_ACCEPTANCE,
    enable_pure_margin_bounded_route: bool = DEFAULT_ENABLE_PURE_MARGIN_BOUNDED_ROUTE,
    candidate_action_q_loss_weight: float = 0.0,
    candidate_advantage_actor_loss_weight: float = 0.0,
    candidate_dynamics_aux_loss_weight: float = 0.0,
    candidate_distill_kl_loss_weight: float = 0.0,
    candidate_distill_temperature: float = 1.0,
    candidate_distill_calibration_mode: str = "none",
    candidate_distill_calibration_min_scale: float = 1.0e-6,
    execution_mismatch_distill_weight: float = 1.0,
    residual_saturation_penalty_weight: float = 0.0,
    residual_saturation_threshold: float = 0.95,
    semantic_update_guard_version: str = SEMANTIC_UPDATE_GUARD_VERSION_OFF,
    semantic_update_guard_mode: str = SEMANTIC_UPDATE_GUARD_MODE_OFF,
    traffic_risk_before: dict[str, Any] | None = None,
    traffic_risk_after: dict[str, Any] | None = None,
    gamma: float,
    n_step: int,
    gae_lambda: float,
    critic_uses_global_context: bool,
    enable_update_safety: bool = DEFAULT_ENABLE_UPDATE_SAFETY,
    actor_update_safety_profile: str = DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE,
    late_margin_soft_start_episode: int = DEFAULT_LATE_MARGIN_SOFT_START_EPISODE,
    late_margin_actor_loss_scale: float = DEFAULT_LATE_MARGIN_ACTOR_LOSS_SCALE,
    late_logit_margin_threshold_multiplier: float = DEFAULT_LATE_LOGIT_MARGIN_THRESHOLD_MULTIPLIER,
    min_actor_loss_valid_rate: float = DEFAULT_MIN_ACTOR_LOSS_VALID_RATE,
    max_advantage_std: float = DEFAULT_MAX_ADVANTAGE_STD,
    max_return_std: float | None = DEFAULT_MAX_RETURN_STD,
    max_critic_loss_for_actor_update: float = DEFAULT_MAX_CRITIC_LOSS_FOR_ACTOR_UPDATE,
    max_top2_logit_margin_mean: float = DEFAULT_MAX_TOP2_LOGIT_MARGIN_MEAN,
    max_mean_abs_logit_delta: float | None = DEFAULT_MAX_MEAN_ABS_LOGIT_DELTA,
    max_top1_action_change_rate: float | None = DEFAULT_MAX_TOP1_ACTION_CHANGE_RATE,
    actor_grad_clip_norm: float | None = DEFAULT_ACTOR_GRAD_CLIP_NORM,
    critic_grad_clip_norm: float | None = DEFAULT_CRITIC_GRAD_CLIP_NORM,
    skip_actor_update_on_unsafe_rollout: bool = DEFAULT_SKIP_ACTOR_UPDATE_ON_UNSAFE_ROLLOUT,
    critic_update_on_unsafe_rollout: bool = DEFAULT_CRITIC_UPDATE_ON_UNSAFE_ROLLOUT,
    top2_logit_margin_mean: float = 0.0,
    freeze_actor_updates: bool = False,
    read_only_event_preflight: bool = False,
    enable_actor_update_accumulator: bool = False,
    actor_update_accumulator: ActorUpdateAccumulator | None = None,
    min_actor_valid_samples_per_update: int = DEFAULT_MIN_ACTOR_VALID_SAMPLES_PER_UPDATE,
    max_actor_accumulated_rollouts: int = DEFAULT_MAX_ACTOR_ACCUMULATED_ROLLOUTS,
    enable_collapse_diagnostics: bool = False,
    episode: int = 0,
    rollout_index: int = 0,
    rollout_start_decision: int = 0,
    rollout_end_decision: int = 0,
    pregate_shadow_diagnostics_dir: str | None = None,
    pregate_run_id: str = "",
    pregate_group: str = "",
    pregate_seed: int = 0,
    accepted_update_direction_audit: bool = DEFAULT_ACCEPTED_UPDATE_DIRECTION_AUDIT,
) -> dict[str, Any]:
    if not rollout_buffer:
        raise ValueError("rollout_buffer must not be empty.")
    normalized_candidate_structure_variant = str(
        candidate_structure_variant
    ).strip().lower()
    is_v93_actor_event_variant = (
        normalized_candidate_structure_variant
        == V93_ACTOR_DECISION_EVENT_ALIGNED_UNIFIED_UTILITY_DUELING_VARIANT
    )
    is_actor_event_variant = _uses_actor_decision_event(
        normalized_candidate_structure_variant
    )
    uses_decoupled_actor_value_update_route = (
        _uses_decoupled_actor_value_update_route(
            normalized_candidate_structure_variant
        )
    )
    uses_v109_credit_grounded_value_route = (
        normalized_candidate_structure_variant
        in {V109_VARIANT, V110_VARIANT, V111_VARIANT, V112_VARIANT, V113_VARIANT, V115_VARIANT}
    )
    if bool(read_only_event_preflight) and not is_v93_actor_event_variant:
        raise ValueError(
            "read_only_event_preflight is only valid for the V93 actor-event variant."
        )
    normalized_soft_trust_region_reference_mode = normalize_soft_trust_region_reference_mode(
        soft_trust_region_reference_mode
    )
    normalized_policy_update_mode = _resolve_v102_policy_update_mode(
        candidate_structure_variant,
        policy_update_mode,
    )
    normalized_ppo_clip_coef = normalize_ppo_clip_coef(ppo_clip_coef)
    normalized_ppo_epochs = max(1, int(ppo_epochs))
    if normalized_policy_update_mode == "ppo_clip" and normalized_ppo_epochs != 1:
        raise ValueError(
            "ppo_epochs>1 is not enabled in this guarded runtime yet; "
            "use --ppo-epochs 1 for the v2.2 PPO-clip baseline."
        )
    if normalized_policy_update_mode == "ppo_clip" and bool(enable_actor_update_accumulator):
        raise ValueError("policy_update_mode='ppo_clip' is not supported with actor_update_accumulator.")

    def _actor_forward_outputs_for_batch(batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        required = ("movement_tokens", "movement_token_mask", "cand_feat", "cand_mask", "candidate_movement_mask")
        if not all(key in batch for key in required):
            return {"attention_logits": batch["logits"].detach()}
        output = actor(**_actor_kwargs_for_tensors(actor, batch, device=batch["cand_mask"].device))
        if isinstance(output, dict):
            return output
        return {"attention_logits": extract_logits(output)}

    def _maybe_actor_forward(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return extract_logits(_actor_forward_outputs_for_batch(batch))

    rollout_targets = _build_rollout_return_targets_for_variant(
        candidate_structure_variant=candidate_structure_variant,
        rollout_buffer=rollout_buffer,
        next_values=next_values,
        return_mode=return_mode,
        gamma=float(gamma),
        n_step=int(n_step),
        gae_lambda=float(gae_lambda),
        compare_legacy_transition_targets=bool(read_only_event_preflight),
    )
    rewards = rollout_targets["rewards"]
    values_for_returns = rollout_targets["values_for_returns"]
    target_returns_2d = rollout_targets["target_returns_2d"]
    return_diagnostics = dict(rollout_targets["diagnostics"])
    return_diagnostics.setdefault("reward_mean", float(rewards.detach().mean().cpu().item()))
    return_diagnostics.setdefault("reward_std", float(rewards.detach().float().std(unbiased=False).cpu().item()))
    return_diagnostics.setdefault("value_mean", float(values_for_returns.detach().mean().cpu().item()))
    return_diagnostics.setdefault("value_std", float(values_for_returns.detach().float().std(unbiased=False).cpu().item()))
    actor_event_closed_count = int(
        return_diagnostics.get("actor_event_closed_count", 0) or 0
    )
    skip_no_closed_actor_event = bool(
        is_actor_event_variant and actor_event_closed_count <= 0
    )
    skip_all_optimizer_mutation = bool(
        read_only_event_preflight or skip_no_closed_actor_event
    )
    training_update_status = (
        "read_only_event_preflight"
        if bool(read_only_event_preflight)
        else "skipped_no_closed_actor_event"
        if skip_no_closed_actor_event
        else "updated"
    )

    logits = torch.cat([item["logits"] for item in rollout_buffer], dim=0)
    values = torch.cat([item["values"] for item in rollout_buffer], dim=0)
    cand_mask = torch.cat([item["cand_mask"] for item in rollout_buffer], dim=0)
    learning_action_idx = torch.cat([item["learning_action_idx"] for item in rollout_buffer], dim=0)
    agent_mask = torch.cat([item["agent_mask"] for item in rollout_buffer], dim=0)
    executed_action_valid_mask = torch.cat(
        [
            item.get("executed_action_valid_mask", item["learning_action_valid_mask"])
            for item in rollout_buffer
        ],
        dim=0,
    )
    actor_loss_mask = torch.cat([item["learning_action_valid_mask"] for item in rollout_buffer], dim=0)
    rollout_old_logp = torch.cat([item["rollout_selected_logprob"] for item in rollout_buffer], dim=0) if all("rollout_selected_logprob" in item for item in rollout_buffer) else None
    if normalized_policy_update_mode == "ppo_clip" and rollout_old_logp is None:
        raise ValueError("policy_update_mode='ppo_clip' requires rollout_selected_logprob in every rollout item.")
    current_phase_ids = torch.cat([item["current_phase_ids"] for item in rollout_buffer], dim=0) if all("current_phase_ids" in item for item in rollout_buffer) else None
    selected_sumo_phase_ids = torch.cat([item["selected_sumo_phase_ids"] for item in rollout_buffer], dim=0) if all("selected_sumo_phase_ids" in item for item in rollout_buffer) else None
    selected_action_values = torch.cat([item["selected_action_values"] for item in rollout_buffer], dim=0) if all("selected_action_values" in item for item in rollout_buffer) else None
    executed_action_advantages = (
        torch.cat(
            [item["executed_action_advantages"] for item in rollout_buffer], dim=0
        )
        if all(item.get("executed_action_advantages") is not None for item in rollout_buffer)
        else None
    )
    executed_action_advantage_loss_weight = float(
        rollout_buffer[0].get("executed_action_advantage_loss_weight", 0.0)
    )
    selected_candidate_advantages = (
        torch.cat(
            [
                item["selected_candidate_advantages"]
                for item in rollout_buffer
            ],
            dim=0,
        )
        if all(
            item.get("selected_candidate_advantages") is not None
            for item in rollout_buffer
        )
        else None
    )
    selected_candidate_advantage_loss_mask = torch.cat(
        [
            item.get(
                "selected_candidate_advantage_loss_mask",
                item.get(
                    "executed_action_valid_mask",
                    item["learning_action_valid_mask"],
                ),
            )
            for item in rollout_buffer
        ],
        dim=0,
    )
    actor_loss_mask, selected_candidate_advantage_loss_mask = (
        _apply_v93_closed_event_loss_masks(
            candidate_structure_variant=candidate_structure_variant,
            actor_loss_mask=actor_loss_mask,
            selected_candidate_advantage_loss_mask=(
                selected_candidate_advantage_loss_mask
            ),
            closed_event_mask_2d=rollout_targets["closed_event_mask_2d"],
        )
    )
    critic_loss_mask = (
        actor_loss_mask if uses_decoupled_actor_value_update_route else None
    )
    selected_candidate_advantage_loss_weight = float(
        rollout_buffer[0].get(
            "selected_candidate_advantage_loss_weight", 0.0
        )
    )
    selected_joint_action_values = (
        torch.cat(
            [item["selected_joint_action_values"] for item in rollout_buffer],
            dim=0,
        )
        if all(
            item.get("selected_joint_action_values") is not None
            for item in rollout_buffer
        )
        else None
    )
    selected_joint_action_value_loss_weight = float(
        rollout_buffer[0].get(
            "selected_joint_action_value_loss_weight", 0.0
        )
    )
    candidate_advantage_spread_mean = float(
        np.mean(
            [
                float(
                    item.get("candidate_advantage_spread_mean", 0.0)
                )
                for item in rollout_buffer
            ]
        )
    )
    policy_advantage_source = str(
        rollout_buffer[0].get("policy_advantage_source", "state_value_residual")
    )
    candidate_action_values = (
        torch.cat([item["candidate_action_values"] for item in rollout_buffer], dim=0)
        if all(item.get("candidate_action_values") is not None for item in rollout_buffer)
        else None
    )
    candidate_action_q_target_mode = str(
        rollout_buffer[0].get("candidate_action_q_target_mode", "return")
    )
    candidate_action_q_group_ids = torch.cat(
        [torch.arange(int(item["values"].shape[0]), device=values.device) for item in rollout_buffer],
        dim=0,
    )
    counterfactual_candidate_advantages = (
        torch.cat([item["counterfactual_candidate_advantages"] for item in rollout_buffer], dim=0)
        if all(item.get("counterfactual_candidate_advantages") is not None for item in rollout_buffer)
        else None
    )
    if normalized_candidate_structure_variant == V115_VARIANT:
        candidate_dynamics_pred = (
            _recompute_v115_candidate_dynamics_pred(actor, rollout_buffer)
            if max(
                [
                    float(candidate_dynamics_aux_loss_weight or 0.0),
                    *[
                        float(
                            item.get(
                                "candidate_dynamics_aux_loss_weight",
                                0.0,
                            )
                            or 0.0
                        )
                        for item in rollout_buffer
                    ],
                ]
            )
            > 0.0
            else None
        )
    else:
        candidate_dynamics_pred = (
            torch.cat(
                [
                    item["candidate_dynamics_pred"]
                    for item in rollout_buffer
                ],
                dim=0,
            )
            if all(
                item.get("candidate_dynamics_pred") is not None
                for item in rollout_buffer
            )
            else None
        )
    movement_factual_pred = (
        torch.cat([item["movement_factual_pred"] for item in rollout_buffer], dim=0)
        if all(item.get("movement_factual_pred") is not None for item in rollout_buffer)
        else None
    )
    movement_baseline_response_pred = (
        torch.cat(
            [item["movement_baseline_response_pred"] for item in rollout_buffer],
            dim=0,
        )
        if all(
            item.get("movement_baseline_response_pred") is not None
            for item in rollout_buffer
        )
        else None
    )
    ema_movement_factual_pred = (
        torch.cat(
            [item["ema_movement_factual_pred"] for item in rollout_buffer],
            dim=0,
        )
        if all(
            item.get("ema_movement_factual_pred") is not None
            for item in rollout_buffer
        )
        else None
    )
    ema_movement_baseline_response_pred = (
        torch.cat(
            [
                item["ema_movement_baseline_response_pred"]
                for item in rollout_buffer
            ],
            dim=0,
        )
        if all(
            item.get("ema_movement_baseline_response_pred") is not None
            for item in rollout_buffer
        )
        else None
    )
    bounded_residual_logits = (
        torch.cat([item["bounded_residual_logits"] for item in rollout_buffer], dim=0)
        if all(item.get("bounded_residual_logits") is not None for item in rollout_buffer)
        else None
    )
    candidate_dynamics_target = (
        torch.cat([item["candidate_dynamics_target"] for item in rollout_buffer], dim=0)
        if all(item.get("candidate_dynamics_target") is not None for item in rollout_buffer)
        else None
    )
    candidate_dynamics_valid_mask = (
        torch.cat([item["candidate_dynamics_valid_mask"] for item in rollout_buffer], dim=0)
        if all(item.get("candidate_dynamics_valid_mask") is not None for item in rollout_buffer)
        else None
    )
    movement_factual_target = None
    movement_factual_baseline = None
    movement_factual_valid_mask = None
    movement_factual_scale = None
    candidate_dynamics_target_semantics_values = {
        str(item.get("candidate_dynamics_target_semantics") or "").strip().lower()
        for item in rollout_buffer
    }
    candidate_dynamics_target_semantics = (
        next(iter(candidate_dynamics_target_semantics_values))
        if len(candidate_dynamics_target_semantics_values) == 1
        else ""
    )
    v110_event_response_semantics = all(
        item.get("candidate_dynamics_target_semantics")
        == V110_RESPONSE_ROUTE_SEMANTICS
        for item in rollout_buffer
    )
    movement_factual_semantics = all(
        item.get("candidate_dynamics_target_semantics")
        in {
            V112_FACTUAL_ROUTE_SEMANTICS,
            V113_FACTUAL_ROUTE_SEMANTICS,
            V125_MOVEMENT_FACTUAL_TARGET_SEMANTICS,
            V126_MOVEMENT_FACTUAL_TARGET_SEMANTICS,
        }
        for item in rollout_buffer
    )
    if movement_factual_semantics:
        event_return_result = rollout_targets.get("event_return_result")
        closed_event_mask_2d = rollout_targets.get("closed_event_mask_2d")
        if not isinstance(event_return_result, dict) or closed_event_mask_2d is None:
            raise RuntimeError(
                "Movement factual routes require V93 closed Actor-event return metadata."
            )
        required_movement_factual_fields = (
            "movement_tokens",
            "next_movement_tokens",
            "movement_token_mask",
            "next_movement_token_mask",
            "candidate_movement_relation",
            "cand_mask",
            "learning_action_idx",
        )
        missing_movement_factual_fields = [
            name
            for name in required_movement_factual_fields
            if not all(name in item for item in rollout_buffer)
        ]
        if missing_movement_factual_fields:
            raise RuntimeError(
                "Movement factual rollout is missing event fields: "
                f"{missing_movement_factual_fields}"
            )
        if candidate_dynamics_target_semantics == V126_MOVEMENT_FACTUAL_TARGET_SEMANTICS:
            factual_builder = build_closed_actor_event_movement_targets_v126
        elif candidate_dynamics_target_semantics == V125_MOVEMENT_FACTUAL_TARGET_SEMANTICS:
            factual_builder = build_closed_actor_event_movement_targets_v125
        else:
            factual_builder = build_closed_actor_event_movement_targets_v112
        factual_result = factual_builder(
            movement_tokens=torch.stack(
                [item["movement_tokens"] for item in rollout_buffer], dim=0
            ),
            next_movement_tokens=torch.stack(
                [item["next_movement_tokens"] for item in rollout_buffer], dim=0
            ),
            movement_token_mask=torch.stack(
                [item["movement_token_mask"] for item in rollout_buffer], dim=0
            ),
            next_movement_token_mask=torch.stack(
                [item["next_movement_token_mask"] for item in rollout_buffer], dim=0
            ),
            candidate_movement_relation=torch.stack(
                [item["candidate_movement_relation"] for item in rollout_buffer],
                dim=0,
            ),
            candidate_mask=torch.stack(
                [item["cand_mask"] for item in rollout_buffer], dim=0
            ),
            selected_action_idx=torch.stack(
                [item["learning_action_idx"] for item in rollout_buffer], dim=0
            ),
            event_flat_indices=event_return_result["event_flat_indices"],
            event_durations=event_return_result["event_durations"],
            closed_event_mask=closed_event_mask_2d,
        )
        movement_factual_target = factual_result["targets"]
        movement_factual_baseline = factual_result.get("baselines")
        movement_factual_valid_mask = factual_result["valid_mask"]
        update_scale = getattr(actor, "update_factual_target_scale", None)
        if callable(update_scale):
            movement_factual_scale = update_scale(
                movement_factual_target,
                movement_factual_valid_mask,
                movement_factual_baseline,
            )
            return_diagnostics.update(
                {
                    f"movement_factual_scale_dim_{dim}": float(value)
                    for dim, value in enumerate(
                        movement_factual_scale.detach().cpu().tolist()
                    )
                }
            )
        update_reliability = getattr(actor, "update_factual_reliability", None)
        if callable(update_reliability):
            relation_rollout = torch.stack(
                [item["candidate_movement_relation"] for item in rollout_buffer],
                dim=0,
            )
            flat_relation = relation_rollout.reshape(
                -1, int(relation_rollout.shape[2]), int(relation_rollout.shape[3])
            )
            selected_relation = flat_relation.gather(
                1,
                learning_action_idx[:, None, None].expand(
                    -1, 1, int(flat_relation.shape[2])
                ),
            ).squeeze(1)
            reliability_prediction_source = movement_factual_pred
            reliability_baseline = movement_factual_baseline
            if (
                candidate_dynamics_target_semantics
                == V126_MOVEMENT_FACTUAL_TARGET_SEMANTICS
            ):
                if (
                    ema_movement_factual_pred is None
                    or ema_movement_baseline_response_pred is None
                ):
                    raise RuntimeError(
                        "V126 reliability gating requires EMA full and "
                        "action-independent baseline predictions because the "
                        "policy reads EMA treatment effects."
                    )
                reliability_prediction_source = ema_movement_factual_pred
                reliability_baseline = (
                    ema_movement_baseline_response_pred.detach()
                )
            selected_prediction = reliability_prediction_source.gather(
                1,
                learning_action_idx[:, None, None, None].expand(
                    -1,
                    1,
                    int(reliability_prediction_source.shape[2]),
                    int(reliability_prediction_source.shape[3]),
                ),
            ).squeeze(1)
            reliability = update_reliability(
                selected_prediction=selected_prediction.detach(),
                target=movement_factual_target,
                baseline=reliability_baseline,
                valid_mask=movement_factual_valid_mask,
                selected_relation=selected_relation,
            )
            return_diagnostics.update(
                {
                    "movement_factual_planner_readiness": float(
                        reliability.get("planner_readiness", 0.0)
                    ),
                    "movement_factual_reliability_valid_count": int(
                        reliability.get("served_reliability_valid_count", 0)
                    ),
                }
            )
            skill = reliability.get("served_reliability_skill")
            if isinstance(skill, torch.Tensor):
                return_diagnostics.update(
                    {
                        f"movement_factual_reliability_skill_dim_{dim}": float(value)
                        for dim, value in enumerate(skill.detach().cpu().tolist())
                    }
                )
        return_diagnostics.update(
            {
                f"movement_factual_{key}": value
                for key, value in dict(factual_result["diagnostics"]).items()
            }
        )
    v115_event_value_semantics = all(
        item.get("candidate_dynamics_target_semantics")
        == V115_EVENT_VALUE_ROUTE_SEMANTICS
        for item in rollout_buffer
    )
    if v115_event_value_semantics:
        event_return_result = rollout_targets.get("event_return_result")
        closed_event_mask_2d = rollout_targets.get("closed_event_mask_2d")
        if not isinstance(event_return_result, dict) or closed_event_mask_2d is None:
            raise RuntimeError(
                "V115 event-value route requires V93 closed Actor-event metadata."
            )
        required_v115_fields = (
            "movement_tokens",
            "next_movement_tokens",
            "movement_token_mask",
            "next_movement_token_mask",
            "candidate_movement_relation",
            "cand_mask",
            "learning_action_idx",
        )
        missing_v115_fields = [
            name
            for name in required_v115_fields
            if not all(name in item for item in rollout_buffer)
        ]
        if missing_v115_fields:
            raise RuntimeError(
                f"V115 rollout is missing event fields: {missing_v115_fields}"
            )
        event_value_result = build_closed_actor_event_candidate_value_targets_v115(
            movement_tokens=torch.stack(
                [item["movement_tokens"] for item in rollout_buffer], dim=0
            ),
            next_movement_tokens=torch.stack(
                [item["next_movement_tokens"] for item in rollout_buffer], dim=0
            ),
            movement_token_mask=torch.stack(
                [item["movement_token_mask"] for item in rollout_buffer], dim=0
            ),
            next_movement_token_mask=torch.stack(
                [item["next_movement_token_mask"] for item in rollout_buffer], dim=0
            ),
            candidate_movement_relation=torch.stack(
                [item["candidate_movement_relation"] for item in rollout_buffer],
                dim=0,
            ),
            candidate_mask=torch.stack(
                [item["cand_mask"] for item in rollout_buffer], dim=0
            ),
            selected_action_idx=torch.stack(
                [item["learning_action_idx"] for item in rollout_buffer], dim=0
            ),
            event_flat_indices=event_return_result["event_flat_indices"],
            event_durations=event_return_result["event_durations"],
            closed_event_mask=closed_event_mask_2d,
        )
        candidate_dynamics_target = event_value_result["targets"]
        candidate_dynamics_valid_mask = event_value_result["valid_mask"]
        return_diagnostics.update(
            {
                f"v115_event_value_{key}": value
                for key, value in dict(event_value_result["diagnostics"]).items()
            }
        )
    elif v110_event_response_semantics:
        event_return_result = rollout_targets.get("event_return_result")
        closed_event_mask_2d = rollout_targets.get("closed_event_mask_2d")
        if not isinstance(event_return_result, dict) or closed_event_mask_2d is None:
            raise RuntimeError("V110 requires V93 closed Actor-event return metadata.")
        required_v110_fields = (
            "movement_tokens",
            "next_movement_tokens",
            "movement_token_mask",
            "next_movement_token_mask",
            "candidate_movement_relation",
            "cand_mask",
            "learning_action_idx",
        )
        missing_v110_fields = [
            name
            for name in required_v110_fields
            if not all(name in item for item in rollout_buffer)
        ]
        if missing_v110_fields:
            raise RuntimeError(
                f"V110 rollout is missing event fields: {missing_v110_fields}"
            )
        response_result = build_closed_actor_event_response_targets_v110(
            movement_tokens=torch.stack(
                [item["movement_tokens"] for item in rollout_buffer], dim=0
            ),
            next_movement_tokens=torch.stack(
                [item["next_movement_tokens"] for item in rollout_buffer], dim=0
            ),
            movement_token_mask=torch.stack(
                [item["movement_token_mask"] for item in rollout_buffer], dim=0
            ),
            next_movement_token_mask=torch.stack(
                [item["next_movement_token_mask"] for item in rollout_buffer], dim=0
            ),
            candidate_movement_relation=torch.stack(
                [item["candidate_movement_relation"] for item in rollout_buffer],
                dim=0,
            ),
            candidate_mask=torch.stack(
                [item["cand_mask"] for item in rollout_buffer], dim=0
            ),
            selected_action_idx=torch.stack(
                [item["learning_action_idx"] for item in rollout_buffer], dim=0
            ),
            event_flat_indices=event_return_result["event_flat_indices"],
            event_durations=event_return_result["event_durations"],
            closed_event_mask=closed_event_mask_2d,
        )
        candidate_dynamics_target = response_result["targets"]
        candidate_dynamics_valid_mask = response_result["valid_mask"]
        response_diagnostics = dict(response_result["diagnostics"])
        return_diagnostics.update(
            {
                f"v110_response_{key}": value
                for key, value in response_diagnostics.items()
            }
        )
    vector_outcome_semantics = all(
        item.get("candidate_dynamics_target_semantics") == "global_vector_outcome_v1"
        for item in rollout_buffer
    )
    dual_horizon_semantics = all(
        item.get("candidate_dynamics_target_semantics")
        == "raw_transition_completion_return_v1"
        for item in rollout_buffer
    )
    if (
        vector_outcome_semantics
        and candidate_dynamics_target is not None
        and candidate_dynamics_valid_mask is not None
    ):
        stacked_targets = torch.stack(
            [item["candidate_dynamics_target"] for item in rollout_buffer], dim=0
        )
        stacked_valid = torch.stack(
            [item["candidate_dynamics_valid_mask"] for item in rollout_buffer], dim=0
        )
        centered_returns, centered_valid = _build_centered_vector_outcome_returns(
            immediate_targets=stacked_targets,
            valid_mask=stacked_valid,
            gamma=float(gamma),
        )
        candidate_dynamics_target = centered_returns.reshape(-1, centered_returns.shape[-1])
        candidate_dynamics_valid_mask = centered_valid.reshape(-1)
    elif (
        dual_horizon_semantics
        and candidate_dynamics_target is not None
        and candidate_dynamics_valid_mask is not None
    ):
        stacked_targets = torch.stack(
            [item["candidate_dynamics_target"] for item in rollout_buffer], dim=0
        )
        stacked_valid = torch.stack(
            [item["candidate_dynamics_valid_mask"] for item in rollout_buffer], dim=0
        )
        raw_transition_dim = 2 * int(rollout_buffer[0]["movement_tokens"].shape[-1])
        completion_returns, completion_valid = _build_centered_vector_outcome_returns(
            immediate_targets=stacked_targets[..., raw_transition_dim:],
            valid_mask=stacked_valid,
            gamma=float(gamma),
        )
        combined_targets = torch.cat(
            [stacked_targets[..., :raw_transition_dim], completion_returns], dim=-1
        )
        candidate_dynamics_target = combined_targets.reshape(
            -1, combined_targets.shape[-1]
        )
        candidate_dynamics_valid_mask = completion_valid.reshape(-1)
    execution_match_weight = (
        torch.cat([item["execution_match_weight"] for item in rollout_buffer], dim=0)
        if all(item.get("execution_match_weight") is not None for item in rollout_buffer)
        else None
    )
    selected_candidate_quality_pred = (
        torch.cat([item["selected_candidate_quality_pred"] for item in rollout_buffer], dim=0)
        if all(item.get("selected_candidate_quality_pred") is not None for item in rollout_buffer)
        else None
    )
    selected_candidate_quality_target = (
        torch.cat([item["selected_candidate_quality_target"] for item in rollout_buffer], dim=0)
        if all(item.get("selected_candidate_quality_target") is not None for item in rollout_buffer)
        else None
    )
    candidate_quality_rank_targets = (
        torch.cat([item["candidate_quality_rank_targets"] for item in rollout_buffer], dim=0)
        if all(item.get("candidate_quality_rank_targets") is not None for item in rollout_buffer)
        else None
    )
    candidate_quality_rank_mask = (
        torch.cat([item["candidate_quality_rank_mask"] for item in rollout_buffer], dim=0)
        if all(item.get("candidate_quality_rank_mask") is not None for item in rollout_buffer)
        else None
    )
    unicomm_arrival_pred = (
        torch.cat([item["unicomm_arrival_pred"] for item in rollout_buffer], dim=0)
        if all(item.get("unicomm_arrival_pred") is not None for item in rollout_buffer)
        else None
    )
    unicomm_arrival_target = (
        torch.cat([item["unicomm_arrival_target"] for item in rollout_buffer], dim=0)
        if all(item.get("unicomm_arrival_target") is not None for item in rollout_buffer)
        else None
    )
    unicomm_arrival_valid_mask = (
        torch.cat([item["unicomm_arrival_valid_mask"] for item in rollout_buffer], dim=0)
        if all(item.get("unicomm_arrival_valid_mask") is not None for item in rollout_buffer)
        else None
    )
    selected_action_value_aux_loss_weight = max(
        (float(item.get("selected_action_value_aux_loss_weight", 0.0) or 0.0) for item in rollout_buffer),
        default=0.0,
    )
    selected_candidate_quality_aux_loss_weight = max(
        (float(item.get("selected_candidate_quality_aux_loss_weight", 0.0) or 0.0) for item in rollout_buffer),
        default=0.0,
    )
    candidate_action_q_loss_weight = max(
        (float(item.get("candidate_action_q_loss_weight", 0.0) or 0.0) for item in rollout_buffer),
        default=0.0,
    )
    candidate_advantage_actor_loss_weight = max(
        (float(item.get("candidate_advantage_actor_loss_weight", 0.0) or 0.0) for item in rollout_buffer),
        default=0.0,
    )
    explicit_candidate_dynamics_aux_loss_weight = float(candidate_dynamics_aux_loss_weight or 0.0)
    buffer_candidate_dynamics_aux_loss_weights = [
        float(item.get("candidate_dynamics_aux_loss_weight", 0.0) or 0.0)
        for item in rollout_buffer
    ]
    candidate_dynamics_aux_loss_weight = max(
        [explicit_candidate_dynamics_aux_loss_weight, *buffer_candidate_dynamics_aux_loss_weights]
    )
    candidate_distill_kl_loss_weight = max(
        (float(item.get("candidate_distill_kl_loss_weight", 0.0) or 0.0) for item in rollout_buffer),
        default=0.0,
    )
    candidate_distill_temperature = max(
        (float(item.get("candidate_distill_temperature", 1.0) or 1.0) for item in rollout_buffer),
        default=1.0,
    )
    candidate_distill_calibration_mode = str(
        candidate_distill_calibration_mode or "none"
    ).strip().lower()
    candidate_distill_calibration_min_scale = max(
        1.0e-12,
        float(candidate_distill_calibration_min_scale or 1.0e-6),
    )
    candidate_quality_rank_loss_weight = max(
        (float(item.get("candidate_quality_rank_loss_weight", 0.0) or 0.0) for item in rollout_buffer),
        default=0.0,
    )
    candidate_quality_rank_temperature = max(
        (float(item.get("candidate_quality_rank_temperature", 0.20) or 0.20) for item in rollout_buffer),
        default=0.20,
    )
    unicomm_aux_loss_weight = max(
        (float(item.get("unicomm_aux_loss_weight", 0.0) or 0.0) for item in rollout_buffer),
        default=0.0,
    )
    residual_saturation_penalty_weight = max(
        (
            float(item.get("residual_saturation_penalty_weight", residual_saturation_penalty_weight) or 0.0)
            for item in rollout_buffer
        ),
        default=float(residual_saturation_penalty_weight or 0.0),
    )
    residual_saturation_threshold = max(
        (
            float(item.get("residual_saturation_threshold", residual_saturation_threshold) or 0.0)
            for item in rollout_buffer
        ),
        default=float(residual_saturation_threshold or 0.0),
    )
    flat_returns = target_returns_2d.reshape(-1).to(dtype=torch.float32)
    standardize_actor_loss_scale_effective = resolve_standardize_actor_loss_scale(
        advantage_policy_transform,
        standardize_actor_loss_scale,
    )
    safety_profile_diagnostics = resolve_actor_update_safety_profile(
        enable_update_safety=bool(enable_update_safety),
        actor_update_safety_profile=actor_update_safety_profile,
        current_episode=int(episode),
        max_top2_logit_margin_mean=float(max_top2_logit_margin_mean),
        max_mean_abs_logit_delta=max_mean_abs_logit_delta,
        max_top1_action_change_rate=max_top1_action_change_rate,
        late_margin_soft_start_episode=int(late_margin_soft_start_episode),
        late_margin_actor_loss_scale=float(late_margin_actor_loss_scale),
        late_logit_margin_threshold_multiplier=float(late_logit_margin_threshold_multiplier),
    )
    safety_actor_loss_scale_applied = float(safety_profile_diagnostics["actor_loss_scale_applied"])
    actor_loss_scale_applied = float(
        safety_actor_loss_scale_applied * standardize_actor_loss_scale_effective
    )

    current_actor_sample = {
        "logits": logits,
        "values_detached": values.detach(),
        "cand_mask": cand_mask,
        "learning_action_idx": learning_action_idx,
        "target_returns": flat_returns.detach(),
        "agent_mask": agent_mask,
        "executed_action_valid_mask": executed_action_valid_mask,
        "actor_loss_mask": actor_loss_mask,
    }
    if rollout_old_logp is not None:
        current_actor_sample["rollout_selected_logprob"] = rollout_old_logp.detach()
    if current_phase_ids is not None:
        current_actor_sample["current_phase_ids"] = current_phase_ids.detach()
    if selected_sumo_phase_ids is not None:
        current_actor_sample["selected_sumo_phase_ids"] = selected_sumo_phase_ids.detach()
    if candidate_action_values is not None:
        current_actor_sample["candidate_action_values"] = candidate_action_values.detach()
    if executed_action_advantages is not None:
        current_actor_sample["executed_action_advantages"] = (
            executed_action_advantages.detach()
        )
    if selected_candidate_advantages is not None:
        current_actor_sample["selected_candidate_advantages"] = (
            selected_candidate_advantages.detach()
        )
    if counterfactual_candidate_advantages is not None:
        current_actor_sample["counterfactual_candidate_advantages"] = counterfactual_candidate_advantages.detach()
    if bounded_residual_logits is not None:
        current_actor_sample["bounded_residual_logits"] = bounded_residual_logits.detach()
    if execution_match_weight is not None:
        current_actor_sample["execution_match_weight"] = execution_match_weight.detach()
    if candidate_quality_rank_targets is not None:
        current_actor_sample["candidate_quality_rank_targets"] = candidate_quality_rank_targets.detach()
    if candidate_quality_rank_mask is not None:
        current_actor_sample["candidate_quality_rank_mask"] = candidate_quality_rank_mask.detach()
    if all("tls_ids" in item for item in rollout_buffer):
        tls_ids: list[Any] = []
        for item in rollout_buffer:
            tls_ids.extend(list(item["tls_ids"]))
        current_actor_sample["tls_ids"] = tls_ids
    for key in (
        "movement_tokens",
        "movement_token_mask",
        "cand_feat",
        "cand_mask",
        "actor_cand_mask",
        "candidate_movement_mask",
        "candidate_movement_relation",
        "candidate_movement_context",
        "actor_context",
        "v160_hold_phase_action_idx",
        "v160_hold_action_idx",
        "v160_hold_old_logprob",
        "v160_hold_action_valid_mask",
        "v160_selected_hold_intervals",
        "temporal_context_tokens",
        "native_transition_context",
        "one_hop_current_acceptance_any",
        "one_hop_current_acceptance_protected",
        "one_hop_signal_coverage",
    ):
        if all(key in item for item in rollout_buffer):
            current_actor_sample[key] = torch.cat([item[key] for item in rollout_buffer], dim=0)
    for compatibility_key in (
        "one_hop_compatibility_any",
        "one_hop_compatibility_protected",
    ):
        if all(compatibility_key in item for item in rollout_buffer):
            blocks = [item[compatibility_key] for item in rollout_buffer]
            total = sum(int(block.shape[0]) for block in blocks)
            k = int(blocks[0].shape[1])
            compatibility = torch.zeros(
                (total, k, total, k),
                dtype=blocks[0].dtype,
                device=blocks[0].device,
            )
            offset = 0
            for block in blocks:
                n = int(block.shape[0])
                compatibility[offset:offset+n, :, offset:offset+n, :] = block
                offset += n
            current_actor_sample[compatibility_key] = compatibility

    if all("candidate_downstream_movement_mask" in item for item in rollout_buffer):
        blocks = [item["candidate_downstream_movement_mask"] for item in rollout_buffer]
        total = sum(int(block.shape[0]) for block in blocks)
        k, tmax = int(blocks[0].shape[1]), int(blocks[0].shape[3])
        topology = torch.zeros((total, k, total, tmax), dtype=torch.bool, device=blocks[0].device)
        offset = 0
        for block in blocks:
            n = int(block.shape[0])
            topology[offset:offset+n, :, offset:offset+n, :] = block
            offset += n
        current_actor_sample["candidate_downstream_movement_mask"] = topology

    if not skip_all_optimizer_mutation:
        actor_optimizer.zero_grad(set_to_none=True)
        critic_optimizer.zero_grad(set_to_none=True)
    v160_factual_presence = (
        movement_factual_pred is not None,
        movement_factual_target is not None,
        movement_factual_valid_mask is not None,
    )
    if any(v160_factual_presence) and not all(v160_factual_presence):
        raise RuntimeError(
            "V160 pre-update factual triplet mismatch: "
            f"presence={v160_factual_presence}, "
            f"semantics={candidate_dynamics_target_semantics!r}, "
            f"buffer_semantics={sorted(candidate_dynamics_target_semantics_values)!r}"
        )
    update_result = run_actor_critic_update_step(
        logits=logits,
        values=values,
        cand_mask=cand_mask,
        action_idx=learning_action_idx,
        target_returns=flat_returns,
        agent_mask=agent_mask,
        actor_loss_mask=actor_loss_mask,
        critic_loss_mask=critic_loss_mask,
        entropy_coef=entropy_coef,
        value_coef=value_coef,
        advantage_policy_transform=advantage_policy_transform,
        critic_target_profile=critic_target_profile,
        actor_loss_scale=actor_loss_scale_applied,
        policy_update_mode=normalized_policy_update_mode,
        rollout_old_logp=rollout_old_logp,
        ppo_clip_coef=normalized_ppo_clip_coef,
        selected_action_values=selected_action_values,
        executed_action_advantages=executed_action_advantages,
        executed_action_advantage_loss_mask=executed_action_valid_mask,
        executed_action_advantage_loss_weight=executed_action_advantage_loss_weight,
        selected_candidate_advantages=selected_candidate_advantages,
        selected_candidate_advantage_loss_mask=(
            selected_candidate_advantage_loss_mask
        ),
        selected_candidate_advantage_loss_weight=(
            selected_candidate_advantage_loss_weight
        ),
        selected_joint_action_values=selected_joint_action_values,
        selected_joint_action_value_loss_weight=(
            selected_joint_action_value_loss_weight
        ),
        policy_advantage_source=policy_advantage_source,
        candidate_action_values=candidate_action_values,
        counterfactual_candidate_advantages=counterfactual_candidate_advantages,
        candidate_action_q_loss_weight=candidate_action_q_loss_weight,
        candidate_action_q_target_mode=candidate_action_q_target_mode,
        candidate_action_q_group_ids=candidate_action_q_group_ids,
        candidate_advantage_actor_loss_weight=candidate_advantage_actor_loss_weight,
        candidate_distill_kl_loss_weight=candidate_distill_kl_loss_weight,
        candidate_distill_temperature=candidate_distill_temperature,
        candidate_distill_calibration_mode=candidate_distill_calibration_mode,
        candidate_distill_calibration_min_scale=candidate_distill_calibration_min_scale,
        execution_match_weight=execution_match_weight,
        selected_action_value_aux_loss_weight=selected_action_value_aux_loss_weight,
        selected_candidate_quality_pred=selected_candidate_quality_pred,
        selected_candidate_quality_target=selected_candidate_quality_target,
        selected_candidate_quality_aux_loss_weight=selected_candidate_quality_aux_loss_weight,
        candidate_quality_rank_targets=candidate_quality_rank_targets,
        candidate_quality_rank_mask=candidate_quality_rank_mask,
        candidate_quality_rank_loss_weight=candidate_quality_rank_loss_weight,
        candidate_quality_rank_temperature=candidate_quality_rank_temperature,
        candidate_dynamics_pred=candidate_dynamics_pred,
        candidate_dynamics_target=candidate_dynamics_target,
        candidate_dynamics_valid_mask=candidate_dynamics_valid_mask,
        movement_factual_pred=movement_factual_pred,
        movement_factual_target=movement_factual_target,
        movement_factual_baseline=movement_factual_baseline,
        movement_factual_valid_mask=movement_factual_valid_mask,
        movement_factual_scale=movement_factual_scale,
        candidate_dynamics_aux_loss_weight=candidate_dynamics_aux_loss_weight,
        bounded_residual_logits=bounded_residual_logits,
        residual_saturation_penalty_weight=float(residual_saturation_penalty_weight),
        residual_saturation_threshold=float(residual_saturation_threshold),
        unicomm_arrival_pred=unicomm_arrival_pred,
        unicomm_arrival_target=unicomm_arrival_target,
        unicomm_arrival_valid_mask=unicomm_arrival_valid_mask,
        unicomm_aux_loss_weight=unicomm_aux_loss_weight,
    )
    _attach_policy_advantage_override_to_actor_sample(current_actor_sample, update_result)
    update_result["candidate_advantage_spread_mean"] = float(
        candidate_advantage_spread_mean
    )
    selected_action_value_aux_loss = update_result.get(
        "selected_action_value_aux_loss",
        update_result["critic_loss"] * 0.0,
    )
    selected_action_value_aux_loss_weight_value = float(
        update_result.get("selected_action_value_aux_loss_weight", 0.0) or 0.0
    )
    candidate_action_q_loss = update_result.get(
        "candidate_action_q_loss",
        update_result["critic_loss"] * 0.0,
    )
    candidate_action_q_loss_weight_value = float(
        update_result.get("candidate_action_q_loss_weight", 0.0) or 0.0
    )
    selected_candidate_quality_aux_loss = update_result.get(
        "selected_candidate_quality_aux_loss",
        update_result["critic_loss"] * 0.0,
    )
    selected_candidate_quality_aux_loss_weight_value = float(
        update_result.get("selected_candidate_quality_aux_loss_weight", 0.0) or 0.0
    )
    candidate_dynamics_aux_loss = update_result.get(
        "candidate_dynamics_aux_loss",
        update_result["critic_loss"] * 0.0,
    )
    candidate_dynamics_aux_loss_weight_value = float(
        update_result.get("candidate_dynamics_aux_loss_weight", 0.0) or 0.0
    )
    unicomm_arrival_pred_loss = update_result.get(
        "unicomm_arrival_pred_loss",
        update_result["critic_loss"] * 0.0,
    )
    unicomm_aux_loss_weight_value = float(update_result.get("unicomm_aux_loss_weight", 0.0) or 0.0)
    selected_candidate_advantage_loss = update_result.get(
        "selected_candidate_advantage_loss",
        update_result["critic_loss"] * 0.0,
    )
    selected_candidate_advantage_loss_weight_value = float(
        update_result.get(
            "selected_candidate_advantage_loss_weight", 0.0
        )
        or 0.0
    )
    selected_joint_action_value_loss = update_result.get(
        "selected_joint_action_value_loss",
        update_result["critic_loss"] * 0.0,
    )
    selected_joint_action_value_loss_weight_value = float(
        update_result.get(
            "selected_joint_action_value_loss_weight", 0.0
        )
        or 0.0
    )
    effective_state_value_loss_weight = float(
        update_result.get("effective_state_value_loss_weight", value_coef)
    )
    critic_objective_without_candidate_dynamics = (
        effective_state_value_loss_weight * update_result["critic_loss"]
        + selected_action_value_aux_loss_weight_value * selected_action_value_aux_loss
        + candidate_action_q_loss_weight_value * candidate_action_q_loss
        + selected_joint_action_value_loss_weight_value
        * selected_joint_action_value_loss
        + selected_candidate_quality_aux_loss_weight_value * selected_candidate_quality_aux_loss
        + unicomm_aux_loss_weight_value * unicomm_arrival_pred_loss
    )
    candidate_dynamics_route = route_candidate_dynamics_auxiliary(
        candidate_dynamics_target_semantics=candidate_dynamics_target_semantics,
        critic_objective=critic_objective_without_candidate_dynamics,
        candidate_dynamics_aux_loss=candidate_dynamics_aux_loss,
        candidate_dynamics_aux_loss_weight=candidate_dynamics_aux_loss_weight_value,
    )
    critic_objective = candidate_dynamics_route["critic_objective"]
    actor_owned_candidate_dynamics_objective = candidate_dynamics_route[
        "actor_auxiliary_objective"
    ]
    candidate_dynamics_gradient_owner = str(candidate_dynamics_route["gradient_owner"])
    critic_objective = (
        _add_selected_candidate_advantage_critic_objective(
            base_critic_objective=critic_objective,
            selected_candidate_advantage_loss=(
                selected_candidate_advantage_loss
            ),
            selected_candidate_advantage_loss_weight=(
                selected_candidate_advantage_loss_weight_value
            ),
        )
    )

    actor_candidate_result = update_result
    actor_batch = current_actor_sample
    live_actor_outputs = _actor_forward_outputs_for_batch(actor_batch)
    live_actor_logits = extract_logits(live_actor_outputs)
    if live_actor_logits.requires_grad:
        actor_candidate_result = run_actor_critic_update_step(
            logits=live_actor_logits,
            values=values.detach(),
            cand_mask=cand_mask,
            action_idx=learning_action_idx,
            target_returns=flat_returns.detach(),
            agent_mask=agent_mask,
            actor_loss_mask=actor_loss_mask,
            critic_loss_mask=(
                actor_loss_mask
                if (
                    uses_decoupled_actor_value_update_route
                    or uses_v109_credit_grounded_value_route
                )
                else None
            ),
            entropy_coef=entropy_coef,
            value_coef=(
                1.0
                if (
                    uses_decoupled_actor_value_update_route
                    or uses_v109_credit_grounded_value_route
                )
                else 0.0
            ),
            advantage_policy_transform=advantage_policy_transform,
            critic_target_profile=critic_target_profile,
            actor_loss_scale=actor_loss_scale_applied,
            policy_update_mode=normalized_policy_update_mode,
            rollout_old_logp=actor_batch.get("rollout_selected_logprob"),
            ppo_clip_coef=normalized_ppo_clip_coef,
            policy_advantage_target_override=actor_batch.get("policy_advantage_target_override"),
            executed_action_advantages=actor_batch.get(
                "executed_action_advantages"
            ),
            executed_action_advantage_loss_mask=actor_batch.get(
                "executed_action_valid_mask"
            ),
            executed_action_advantage_loss_weight=0.0,
            selected_candidate_advantages=actor_batch.get(
                "selected_candidate_advantages"
            ),
            selected_candidate_advantage_loss_mask=actor_batch.get(
                "actor_loss_mask"
            ),
            selected_candidate_advantage_loss_weight=0.0,
            policy_advantage_source=policy_advantage_source,
            candidate_action_values=actor_batch.get("candidate_action_values"),
            counterfactual_candidate_advantages=actor_batch.get("counterfactual_candidate_advantages"),
            candidate_action_q_loss_weight=0.0,
            candidate_advantage_actor_loss_weight=candidate_advantage_actor_loss_weight,
            candidate_distill_kl_loss_weight=candidate_distill_kl_loss_weight,
            candidate_distill_temperature=candidate_distill_temperature,
            candidate_distill_calibration_mode=candidate_distill_calibration_mode,
            candidate_distill_calibration_min_scale=candidate_distill_calibration_min_scale,
            execution_match_weight=actor_batch.get("execution_match_weight"),
            candidate_quality_rank_targets=actor_batch.get("candidate_quality_rank_targets"),
            candidate_quality_rank_mask=actor_batch.get("candidate_quality_rank_mask"),
            candidate_quality_rank_loss_weight=candidate_quality_rank_loss_weight,
            candidate_quality_rank_temperature=candidate_quality_rank_temperature,
            bounded_residual_logits=live_actor_outputs.get(
                "bounded_residual_logits",
                actor_batch.get("bounded_residual_logits"),
            ),
            residual_saturation_penalty_weight=float(residual_saturation_penalty_weight),
            residual_saturation_threshold=float(residual_saturation_threshold),
        )
    accumulator_diag = {
        "actor_accumulator_enabled": bool(enable_actor_update_accumulator),
        "actor_accumulated_rollouts": 1,
        "actor_accumulated_valid_samples": int(actor_loss_mask.detach().bool().sum().cpu().item()),
        "actor_update_from_accumulator": False,
        "actor_update_low_sample": False,
        "actor_update_skipped_due_to_zero_valid_samples": 0,
    }
    if bool(enable_actor_update_accumulator):
        accumulator_update_allowed = not skip_all_optimizer_mutation
    else:
        accumulator_update_allowed = False
    if accumulator_update_allowed:
        if actor_update_accumulator is None:
            raise ValueError("actor_update_accumulator is required when enable_actor_update_accumulator=True.")
        decision = actor_update_accumulator.add_rollout(
            current_actor_sample,
            min_valid_samples=int(min_actor_valid_samples_per_update),
            max_rollouts=int(max_actor_accumulated_rollouts),
        )
        accumulator_diag.update(
            {
                "actor_accumulated_rollouts": int(decision.get("actor_accumulated_rollouts", 0)),
                "actor_accumulated_valid_samples": int(decision.get("actor_accumulated_valid_samples", 0)),
                "actor_update_low_sample": bool(decision.get("actor_update_low_sample", False)),
                "actor_update_skipped_due_to_zero_valid_samples": int(decision.get("actor_update_skipped_due_to_zero_valid_samples", 0)),
            }
        )
        if bool(decision.get("should_update", False)):
            actor_batch = actor_update_accumulator.build_batch()
            accumulator_diag["actor_update_from_accumulator"] = True
            actor_candidate_result = run_actor_critic_update_step(
                logits=actor_batch["logits"],
                values=actor_batch["values_detached"],
                cand_mask=actor_batch["cand_mask"],
                action_idx=actor_batch["learning_action_idx"],
                target_returns=actor_batch["target_returns"],
                agent_mask=actor_batch["agent_mask"],
                actor_loss_mask=actor_batch["actor_loss_mask"],
                critic_loss_mask=(
                    actor_batch["actor_loss_mask"]
                    if uses_decoupled_actor_value_update_route
                    else None
                ),
                entropy_coef=entropy_coef,
                value_coef=(1.0 if uses_decoupled_actor_value_update_route else 0.0),
                advantage_policy_transform=advantage_policy_transform,
                critic_target_profile=critic_target_profile,
                actor_loss_scale=actor_loss_scale_applied,
                policy_update_mode=normalized_policy_update_mode,
                rollout_old_logp=actor_batch.get("rollout_selected_logprob"),
                ppo_clip_coef=normalized_ppo_clip_coef,
                policy_advantage_target_override=actor_batch.get("policy_advantage_target_override"),
                executed_action_advantages=actor_batch.get(
                    "executed_action_advantages"
                ),
                executed_action_advantage_loss_mask=actor_batch.get(
                    "executed_action_valid_mask"
                ),
                executed_action_advantage_loss_weight=0.0,
                selected_candidate_advantages=actor_batch.get(
                    "selected_candidate_advantages"
                ),
                selected_candidate_advantage_loss_mask=actor_batch.get(
                    "actor_loss_mask"
                ),
                selected_candidate_advantage_loss_weight=0.0,
                policy_advantage_source=policy_advantage_source,
                candidate_action_values=actor_batch.get("candidate_action_values"),
                counterfactual_candidate_advantages=actor_batch.get("counterfactual_candidate_advantages"),
                candidate_action_q_loss_weight=0.0,
                candidate_advantage_actor_loss_weight=candidate_advantage_actor_loss_weight,
                candidate_distill_kl_loss_weight=candidate_distill_kl_loss_weight,
                candidate_distill_temperature=candidate_distill_temperature,
                candidate_distill_calibration_mode=candidate_distill_calibration_mode,
                candidate_distill_calibration_min_scale=candidate_distill_calibration_min_scale,
                execution_match_weight=actor_batch.get("execution_match_weight"),
                candidate_quality_rank_targets=actor_batch.get("candidate_quality_rank_targets"),
                candidate_quality_rank_mask=actor_batch.get("candidate_quality_rank_mask"),
                candidate_quality_rank_loss_weight=candidate_quality_rank_loss_weight,
                candidate_quality_rank_temperature=candidate_quality_rank_temperature,
                bounded_residual_logits=actor_batch.get("bounded_residual_logits"),
                residual_saturation_penalty_weight=float(residual_saturation_penalty_weight),
                residual_saturation_threshold=float(residual_saturation_threshold),
            )
        else:
            actor_batch = None
            actor_candidate_result = None

    if actor_candidate_result is not None and actor_batch is not None:
        hold_live_outputs = _actor_forward_outputs_for_batch(actor_batch)
        attach_hold_policy_objective(
            actor_candidate_result,
            hold_live_outputs,
            actor_batch,
        )
    summary_source = actor_candidate_result or update_result
    actor_objective = actor_owned_candidate_dynamics_objective * 0.0
    if actor_candidate_result is not None:
        actor_objective = (
            actor_candidate_result["actor_loss"]
            + actor_owned_candidate_dynamics_objective
        )
    safety_decision = evaluate_update_safety(
        enable_update_safety=bool(enable_update_safety),
        update_summary={
            "actor_loss_valid_rate": float(summary_source.get("actor_loss_valid_rate", 0.0)),
            "actor_loss_valid_count": int(summary_source.get("actor_loss_valid_count", 0)),
            "critic_loss": float(update_result["critic_loss"].detach()),
            "top2_logit_margin_mean": float(top2_logit_margin_mean),
            "actor_loss": float(summary_source["actor_loss"].detach()),
            "total_loss": float(update_result["total_loss"].detach()),
        },
        return_diagnostics=return_diagnostics,
        min_actor_loss_valid_rate=float(min_actor_loss_valid_rate),
        max_advantage_std=float(max_advantage_std),
        max_return_std=max_return_std,
        max_critic_loss_for_actor_update=float(max_critic_loss_for_actor_update),
        max_top2_logit_margin_mean=float(max_top2_logit_margin_mean),
        skip_actor_update_on_unsafe_rollout=bool(skip_actor_update_on_unsafe_rollout),
        critic_update_on_unsafe_rollout=bool(critic_update_on_unsafe_rollout),
        actor_update_safety_profile=str(safety_profile_diagnostics["actor_update_safety_profile"]),
        current_episode=int(episode),
        late_margin_soft_start_episode=int(late_margin_soft_start_episode),
        late_margin_actor_loss_scale=float(late_margin_actor_loss_scale),
        late_logit_margin_threshold_multiplier=float(late_logit_margin_threshold_multiplier),
    )
    safety_decision["actor_loss_scale_applied"] = float(actor_loss_scale_applied)
    safety_decision["standardize_actor_loss_scale"] = float(standardize_actor_loss_scale_effective)
    safety_decision["actor_loss_before_scale"] = float(
        summary_source.get("actor_loss_before_scale", summary_source.get("unscaled_actor_loss", summary_source["actor_loss"])).detach()
    )
    safety_decision["actor_loss_after_scale"] = float(
        summary_source.get("actor_loss_after_scale", summary_source["actor_loss"]).detach()
    )
    if bool(freeze_actor_updates):
        safety_decision["actor_update_should_skip"] = True
        safety_decision["actor_update_skipped_count"] = 1
        reasons = [p for p in str(safety_decision.get("actor_update_skip_reasons", "")).split(";") if p]
        if "freeze_actor" not in reasons:
            reasons.append("freeze_actor")
        safety_decision["actor_update_skip_reasons"] = ";".join(reasons)
    pure_margin_route_decision = build_pure_margin_route_decision(
        safety_decision,
        enable_pure_margin_bounded_route=bool(enable_pure_margin_bounded_route),
        actor_batch_available=actor_batch is not None,
        freeze_actor_updates=bool(freeze_actor_updates),
    )
    pure_margin_route_actor_update = bool(pure_margin_route_decision.get("route_actor_update", False))
    safety_decision.update({k: v for k, v in pure_margin_route_decision.items() if k != "route_actor_update"})
    safety_decision.update(classify_pure_margin_bounded_result(None, route_actor_update=False))
    if pure_margin_route_actor_update:
        if not (
            bool(enable_soft_logit_trust_region)
            and str(soft_trust_region_mode) == TRAFFIC_AWARE_BOUNDED_SOFT_TRUST_REGION_MODE
            and bool(traffic_aware_acceptance)
        ):
            raise ValueError(
                "enable_pure_margin_bounded_route requires frozen bounded v2.1 guardrail: "
                "enable_soft_logit_trust_region=true, "
                "soft_trust_region_mode=traffic_aware_bounded_param_interpolate, "
                "traffic_aware_acceptance=true."
            )
        safety_decision["actor_update_should_skip"] = False
        safety_decision["actor_update_skipped_count"] = 0
    if skip_all_optimizer_mutation:
        safety_decision["rollout_update_safe"] = True
        safety_decision["actor_update_should_skip"] = True
        safety_decision["actor_update_skipped_count"] = 1
        safety_decision["actor_update_executed_count"] = 0
        safety_decision["critic_update_should_continue"] = False
        safety_decision["critic_update_continued_count"] = 0
        reasons = [
            part
            for part in str(
                safety_decision.get("actor_update_skip_reasons", "")
            ).split(";")
            if part
        ]
        if training_update_status not in reasons:
            reasons.append(training_update_status)
        safety_decision["actor_update_skip_reasons"] = ";".join(reasons)
    actor_skip = bool(safety_decision.get("actor_update_should_skip", False))
    critic_continue = bool(safety_decision.get("critic_update_should_continue", True))
    actor_apply = bool(actor_batch is not None and not actor_skip and not bool(freeze_actor_updates))

    pre_policy = build_policy_snapshot(
        logits=(actor_batch["logits"] if actor_batch is not None else logits).detach(),
        cand_mask=(actor_batch["cand_mask"] if actor_batch is not None else cand_mask),
        prefix="pre_update",
    )
    pre_logits_for_shift = (actor_batch["logits"] if actor_batch is not None else logits).detach().clone()
    pre_cand_mask_for_shift = (actor_batch["cand_mask"] if actor_batch is not None else cand_mask).detach().clone()
    behavior_logits_for_soft = pre_logits_for_shift
    live_pre_update_logits = pre_logits_for_shift
    if actor_batch is not None:
        with torch.no_grad():
            live_pre_update_logits = _maybe_actor_forward(actor_batch).detach()
    actor_before = [p.detach().clone() for p in actor.parameters()]
    actor_optimizer_state_before_semantic = copy.deepcopy(actor_optimizer.state_dict())
    critic_before = [p.detach().clone() for p in critic.parameters()]
    proposal_actor_after = [p.detach().clone() for p in actor.parameters()]
    committed_actor_after = [p.detach().clone() for p in actor.parameters()]
    final_runtime_actor_after = [p.detach().clone() for p in actor.parameters()]
    if actor_batch is not None:
        current_logp_pre_step = torch.log_softmax(
            live_pre_update_logits.masked_fill(~pre_cand_mask_for_shift, -1e9),
            dim=1,
        ).gather(1, actor_batch["learning_action_idx"].to(live_pre_update_logits.device, dtype=torch.long)[:, None]).squeeze(1).detach()
    else:
        current_logp_pre_step = update_result.get("selected_logprob")
    current_logp_post_proposal = current_logp_pre_step
    current_logp_post_commit = current_logp_pre_step

    pregate_shadow_event_row = None
    pregate_selected_quality_by_sample: list[Any] = []
    shadow_actor_batch = v65_pregate_diag.choose_shadow_actor_batch(actor_batch, current_actor_sample)
    if (
        pregate_shadow_diagnostics_dir
        and shadow_actor_batch is not None
        and v65_pregate_diag.is_pure_high_logit_margin_skip(safety_decision)
    ):
        diag_dir = Path(str(pregate_shadow_diagnostics_dir))
        diag_dir.mkdir(parents=True, exist_ok=True)
        critic_fingerprint_before = v65_pregate_diag.fingerprint_torch_module(critic)
        critic_optimizer_fingerprint_before = v65_pregate_diag.fingerprint_torch_optimizer(critic_optimizer)

        def _shadow_forward_fn(shadow_actor, batch):
            return shadow_actor(**_actor_kwargs_for_tensors(shadow_actor, batch, device=batch["cand_mask"].device))["attention_logits"]

        def _shadow_loss_fn(shadow_logits):
            shadow_update = run_actor_critic_update_step(
                logits=shadow_logits,
                values=shadow_actor_batch["values_detached"],
                cand_mask=shadow_actor_batch["cand_mask"],
                action_idx=shadow_actor_batch["learning_action_idx"],
                target_returns=shadow_actor_batch["target_returns"],
                agent_mask=shadow_actor_batch["agent_mask"],
                actor_loss_mask=shadow_actor_batch["actor_loss_mask"],
                entropy_coef=entropy_coef,
                value_coef=0.0,
                advantage_policy_transform=advantage_policy_transform,
                critic_target_profile=critic_target_profile,
                actor_loss_scale=actor_loss_scale_applied,
                policy_update_mode=normalized_policy_update_mode,
                rollout_old_logp=shadow_actor_batch.get("rollout_selected_logprob"),
                ppo_clip_coef=normalized_ppo_clip_coef,
                policy_advantage_target_override=shadow_actor_batch.get("policy_advantage_target_override"),
            executed_action_advantages=shadow_actor_batch.get(
                "executed_action_advantages"
            ),
            executed_action_advantage_loss_mask=shadow_actor_batch.get(
                "executed_action_valid_mask"
            ),
            executed_action_advantage_loss_weight=0.0,
            selected_candidate_advantages=shadow_actor_batch.get(
                "selected_candidate_advantages"
            ),
            selected_candidate_advantage_loss_mask=shadow_actor_batch.get(
                "actor_loss_mask"
            ),
            selected_candidate_advantage_loss_weight=0.0,
                policy_advantage_source=policy_advantage_source,
                candidate_action_values=shadow_actor_batch.get("candidate_action_values"),
                candidate_action_q_loss_weight=0.0,
                candidate_advantage_actor_loss_weight=candidate_advantage_actor_loss_weight,
                candidate_quality_rank_targets=shadow_actor_batch.get("candidate_quality_rank_targets"),
                candidate_quality_rank_mask=shadow_actor_batch.get("candidate_quality_rank_mask"),
                candidate_quality_rank_loss_weight=candidate_quality_rank_loss_weight,
                candidate_quality_rank_temperature=candidate_quality_rank_temperature,
            )
            return shadow_update["actor_loss"]

        shadow_result = v65_pregate_diag.run_shadow_actor_update(
            actor=actor,
            actor_optimizer=actor_optimizer,
            actor_batch=shadow_actor_batch,
            forward_fn=_shadow_forward_fn,
            loss_fn=_shadow_loss_fn,
            pre_logits=pre_logits_for_shift,
            cand_mask=pre_cand_mask_for_shift,
            max_logit_delta_mean=float(soft_max_logit_delta_mean),
            max_top1_changed_rate=float(soft_max_top1_changed_rate),
            max_policy_kl_mean=float(soft_max_policy_kl_mean),
            conservative_alpha=0.75,
            actor_grad_clip_norm=actor_grad_clip_norm,
        )
        critic_fingerprint_after = v65_pregate_diag.fingerprint_torch_module(critic)
        critic_optimizer_fingerprint_after = v65_pregate_diag.fingerprint_torch_optimizer(critic_optimizer)
        shadow_result["live_critic_unchanged"] = "yes" if critic_fingerprint_before == critic_fingerprint_after else "no"
        shadow_result["live_critic_optimizer_unchanged"] = "yes" if critic_optimizer_fingerprint_before == critic_optimizer_fingerprint_after else "no"
        if not (
            shadow_result.get("fingerprint_restoration_passed") == "yes"
            and shadow_result["live_critic_unchanged"] == "yes"
            and shadow_result["live_critic_optimizer_unchanged"] == "yes"
        ):
            shadow_result["fingerprint_restoration_passed"] = "no"
        pregate_shadow_event_row = {
            "run_id": str(pregate_run_id),
            "group": str(pregate_group),
            "seed": int(pregate_seed),
            "episode": int(episode),
            "update_index": int(rollout_index),
            "rollout_start_decision": int(rollout_start_decision),
            "rollout_end_decision": int(rollout_end_decision),
            "source_skip_reason": str(safety_decision.get("actor_update_skip_reasons", "")),
            "pure_high_logit_margin_skip": "yes",
            **{field: shadow_result.get(field, "") for field in v65_pregate_diag.PREGATE_SHADOW_EVENT_FIELDS},
        }
        shadow_logits = shadow_result.get("_shadow_final_logits")
        if isinstance(shadow_logits, torch.Tensor):
            artifacts = v65_pregate_diag.build_shadow_candidate_artifacts(
                run_id=str(pregate_run_id),
                group=str(pregate_group),
                seed=int(pregate_seed),
                episode=int(episode),
                update_index=int(rollout_index),
                rollout_buffer=rollout_buffer,
                shadow_post_logits=shadow_logits,
            )
            v65_pregate_diag.append_csv_rows(diag_dir / "shadow_all_candidate_rows.csv", v65_pregate_diag.PREGATE_ALL_CANDIDATE_FIELDS, artifacts["all_candidate_rows"])
            v65_pregate_diag.append_csv_rows(diag_dir / "shadow_all_candidate_coverage.csv", v65_pregate_diag.PREGATE_ALL_CANDIDATE_COVERAGE_FIELDS, artifacts["coverage_rows"])
            v65_pregate_diag.append_csv_rows(diag_dir / "shadow_candidate_quality_vectors.csv", v65_pregate_diag.PREGATE_QUALITY_VECTOR_FIELDS, artifacts["quality_rows"])
            v65_pregate_diag.append_csv_rows(diag_dir / "all_candidate_feature_vectors.csv", v65_pregate_diag.PREGATE_FEATURE_VECTOR_FIELDS, artifacts["feature_rows"])
            selected_rows = [row for row in artifacts["all_candidate_rows"] if str(row.get("selected_flag")) == "yes"]
            pregate_selected_quality_by_sample = [row.get("quality_proxy", v65_pregate_diag.UNAVAILABLE) for row in selected_rows]

    logit_trust_region_trace_rows: list[dict[str, Any]] = []
    soft_trust_region_trace_rows: list[dict[str, Any]] = []
    actor_param_rollback_count = 0
    response_head_grad_norm = 0.0
    final_trust_movement_diagnostics: dict[str, Any] = {}
    trust_region_final_action = "not_attempted"
    trust_region_retry_count = 0

    def _final_policy_shift() -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
        post_logits = pre_logits_for_shift
        if actor_batch is not None:
            with torch.no_grad():
                post_logits = _maybe_actor_forward(actor_batch).detach()
        movement = compute_logit_delta_trust_region_diagnostics(
            pre_logits=pre_logits_for_shift,
            post_logits=post_logits,
            cand_mask=pre_cand_mask_for_shift,
        )
        legacy_shift = build_policy_shift_diagnostics(
            pre_logits=pre_logits_for_shift,
            post_logits=post_logits,
            cand_mask=pre_cand_mask_for_shift,
        )
        legacy_shift["mean_abs_logit_delta"] = float(movement["logit_delta_mean"])
        legacy_shift["top1_action_change_rate"] = float(movement["top1_changed_rate"])
        return post_logits, legacy_shift, movement

    def _soft_threshold_violated(movement: dict[str, Any]) -> bool:
        try:
            logit_delta = float(movement.get("logit_delta_mean"))
            top1_changed = float(movement.get("top1_changed_rate"))
            policy_kl = float(movement.get("policy_kl_mean"))
        except (TypeError, ValueError):
            return True
        if not (math.isfinite(logit_delta) and math.isfinite(top1_changed) and math.isfinite(policy_kl)):
            return True
        return bool(
            logit_delta > float(soft_max_logit_delta_mean)
            or top1_changed > float(soft_max_top1_changed_rate)
            or policy_kl > float(soft_max_policy_kl_mean)
        )

    if skip_all_optimizer_mutation:
        actor_apply = False
        critic_continue = False
        actor_grad_norm = 0.0
        critic_grad_norm = 0.0
        actor_grad_finite = True
        critic_grad_finite = True
        actor_grad_nonzero = False
        critic_grad_nonzero = False
        post_logits_for_shift = pre_logits_for_shift
        shift_diagnostics = build_policy_shift_diagnostics(
            pre_logits=pre_logits_for_shift,
            post_logits=pre_logits_for_shift,
            cand_mask=pre_cand_mask_for_shift,
        )
        final_trust_movement_diagnostics = (
            compute_logit_delta_trust_region_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=pre_logits_for_shift,
                cand_mask=pre_cand_mask_for_shift,
            )
        )
    elif bool(enable_soft_logit_trust_region) and actor_apply and actor_candidate_result is not None:
        actor_optimizer_state_before = copy.deepcopy(actor_optimizer.state_dict())
        if bool(critic_continue):
            critic_objective.backward(retain_graph=True)
            if critic_grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(critic.parameters(), float(critic_grad_clip_norm))
        critic_grad_norm, critic_grad_finite, critic_grad_nonzero = _grads(critic)
        actor_optimizer.zero_grad(set_to_none=True)
        actor_objective.backward()
        response_head_grad_norm = _named_grad_norm(actor, "response_head")
        base_actor_grads = clone_module_gradients(actor)
        actor_optimizer.zero_grad(set_to_none=True)
        assign_scaled_module_gradients(actor, base_actor_grads, 1.0)
        if actor_grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(actor.parameters(), float(actor_grad_clip_norm))
        actor_grad_norm, actor_grad_finite, actor_grad_nonzero = _grads(actor)
        actor_optimizer.step()
        actor_after = clone_module_parameters(actor)
        proposal_actor_after = [p.detach().clone() for p in actor_after]
        with torch.no_grad():
            initial_post_logits = _maybe_actor_forward(actor_batch).detach()
        current_logp_post_proposal = torch.log_softmax(
            initial_post_logits.masked_fill(~pre_cand_mask_for_shift, -1e9),
            dim=1,
        ).gather(1, actor_batch["learning_action_idx"].to(initial_post_logits.device, dtype=torch.long)[:, None]).squeeze(1).detach()
        initial_movement = compute_soft_trust_region_reference_diagnostics(
            behavior_logits=behavior_logits_for_soft,
            live_pre_update_logits=live_pre_update_logits,
            proposal_logits=initial_post_logits,
            candidate_logits=initial_post_logits,
            cand_mask=pre_cand_mask_for_shift,
            reference_mode=normalized_soft_trust_region_reference_mode,
            max_logit_delta_mean=float(soft_max_logit_delta_mean),
            max_top1_changed_rate=float(soft_max_top1_changed_rate),
            max_policy_kl_mean=float(soft_max_policy_kl_mean),
        )
        initial_movement["actor_grad_norm"] = float(actor_grad_norm)
        initial_movement["actor_param_delta_norm"] = sum(
            float((p.detach() - b).abs().sum()) for b, p in zip(actor_before, actor.parameters())
        )
        initial_movement["actor_loss_after_scale"] = float(actor_candidate_result["actor_loss_after_scale"].detach())

        def _diagnostics_for_soft_alpha(alpha: float) -> dict[str, Any]:
            interpolate_module_parameters(actor, actor_before, actor_after, alpha=float(alpha))
            with torch.no_grad():
                attempt_post_logits = _maybe_actor_forward(actor_batch).detach()
            movement = compute_soft_trust_region_reference_diagnostics(
                behavior_logits=behavior_logits_for_soft,
                live_pre_update_logits=live_pre_update_logits,
                proposal_logits=initial_post_logits,
                candidate_logits=attempt_post_logits,
                cand_mask=pre_cand_mask_for_shift,
                reference_mode=normalized_soft_trust_region_reference_mode,
                max_logit_delta_mean=float(soft_max_logit_delta_mean),
                max_top1_changed_rate=float(soft_max_top1_changed_rate),
                max_policy_kl_mean=float(soft_max_policy_kl_mean),
            )
            movement["actor_grad_norm"] = float(actor_grad_norm)
            movement["actor_param_delta_norm"] = sum(
                float((p.detach() - b).abs().sum()) for b, p in zip(actor_before, actor.parameters())
            )
            movement["actor_loss_after_scale"] = float(actor_candidate_result["actor_loss_after_scale"].detach())
            return movement

        soft_result = run_soft_logit_trust_region_param_interpolation(
            initial_diagnostics=initial_movement,
            interpolation_alphas=pure_margin_route_interpolation_alphas(
                route_actor_update=pure_margin_route_actor_update,
                configured_alphas=soft_param_interpolation_alphas,
            ),
            diagnostics_for_alpha=_diagnostics_for_soft_alpha,
            max_logit_delta_mean=float(soft_max_logit_delta_mean),
            max_top1_changed_rate=float(soft_max_top1_changed_rate),
            max_policy_kl_mean=float(soft_max_policy_kl_mean),
            traffic_aware_acceptance=bool(traffic_aware_acceptance) and str(soft_trust_region_mode) in {
                TRAFFIC_AWARE_SOFT_TRUST_REGION_MODE,
                TRAFFIC_AWARE_BOUNDED_SOFT_TRUST_REGION_MODE,
            },
            traffic_risk_before=traffic_risk_before,
            traffic_risk_after=traffic_risk_after,
        )
        soft_final_action = str(soft_result.get("final_action", "skipped"))
        if pure_margin_route_actor_update:
            safety_decision.update(
                classify_pure_margin_bounded_result(
                    soft_result,
                    route_actor_update=True,
                )
            )
        optimizer_state_restored = "no"
        optimizer_state_policy_on_interpolation = (
            "retained" if soft_final_action in {
                "interpolated_applied",
                "traffic_aware_interpolated_applied",
                "traffic_aware_bounded_interpolated_applied",
            } else UNAVAILABLE_TRUST_REGION_FIELD
        )
        if not bool(soft_result.get("soft_trust_region_pass", False)):
            restore_module_parameters(actor, actor_before)
            actor_optimizer.load_state_dict(actor_optimizer_state_before)
            actor_optimizer.zero_grad(set_to_none=True)
            actor_apply = False
            actor_param_rollback_count = 1
            optimizer_state_restored = "yes"
            safety_decision["rollout_update_safe"] = False
            safety_decision["actor_update_should_skip"] = True
            safety_decision["actor_update_skipped_count"] = 1
            safety_decision["actor_update_executed_count"] = 0
            reasons = [p for p in str(safety_decision.get("actor_update_skip_reasons", "")).split(";") if p]
            if "soft_trust_region_reject" not in reasons:
                reasons.append("soft_trust_region_reject")
            safety_decision["actor_update_skip_reasons"] = ";".join(reasons)
            committed_actor_after = [p.detach().clone() for p in actor_before]
        else:
            actor_param_rollback_count = 0
            committed_actor_after = clone_module_parameters(actor)
        if bool(critic_continue):
            critic_optimizer.step()
        post_logits_for_shift, shift_diagnostics, _legacy_final_trust_movement_diagnostics = _final_policy_shift()
        final_trust_movement_diagnostics = dict(soft_result.get("final_diagnostics", {}))
        if not actor_apply:
            post_logits_for_shift = pre_logits_for_shift
            shift_diagnostics = build_policy_shift_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=pre_logits_for_shift,
                cand_mask=pre_cand_mask_for_shift,
            )
            final_trust_movement_diagnostics = compute_logit_delta_trust_region_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=pre_logits_for_shift,
                cand_mask=pre_cand_mask_for_shift,
            )
            current_logp_post_commit = current_logp_pre_step.detach() if isinstance(current_logp_pre_step, torch.Tensor) else current_logp_pre_step
            final_runtime_actor_after = [p.detach().clone() for p in actor_before]
        else:
            current_logp_post_commit = torch.log_softmax(
                post_logits_for_shift.masked_fill(~pre_cand_mask_for_shift, -1e9),
                dim=1,
            ).gather(1, actor_batch["learning_action_idx"].to(post_logits_for_shift.device, dtype=torch.long)[:, None]).squeeze(1).detach()
            final_runtime_actor_after = clone_module_parameters(actor)
        final_attempt_index = max(0, len(soft_result.get("attempt_rows", [])) - 1)
        final_committed_unsafe = committed_unsafe_count_for_route(
            route_actor_update=pure_margin_route_actor_update,
            actor_update_committed=bool(actor_apply),
            final_movement_violates_cap=_soft_threshold_violated(final_trust_movement_diagnostics),
        )
        final_would_be_rejected = int(1 if not actor_apply and bool(soft_result.get("soft_trust_region_rejected", False)) else 0)
        for attempt_row in soft_result.get("attempt_rows", []):
            is_final = int(attempt_row.get("attempt_index", -1)) == final_attempt_index
            trace_row = {
                "run_id": "",
                "group": "",
                "seed": "",
                "episode": int(episode),
                "update_index": int(rollout_index),
                "soft_trust_region_enabled": True,
                "soft_trust_region_mode": str(soft_trust_region_mode),
                "threshold_profile": str(soft_threshold_profile),
                "attempt_index": int(attempt_row.get("attempt_index", 0)),
                "attempt_alpha": attempt_row.get("attempt_alpha", UNAVAILABLE_TRUST_REGION_FIELD),
                "initial_update_pass": attempt_row.get("initial_update_pass", UNAVAILABLE_TRUST_REGION_FIELD),
                "interpolation_attempted": attempt_row.get("interpolation_attempted", UNAVAILABLE_TRUST_REGION_FIELD),
                "interpolated_update_pass": attempt_row.get("interpolated_update_pass", UNAVAILABLE_TRUST_REGION_FIELD),
                "rescued_by_interpolation": bool(soft_result.get("rescued_by_interpolation", False)) if is_final else bool(attempt_row.get("rescued_by_interpolation", False)),
                "soft_trust_region_rejected": bool(soft_result.get("soft_trust_region_rejected", False)) if is_final else bool(attempt_row.get("soft_trust_region_rejected", False)),
                "final_action": soft_final_action if is_final else "",
                "skip_reason": str(soft_result.get("skip_reason", "")) if is_final else "",
                "actor_update_executed": int(1 if is_final and actor_apply else 0),
                "actor_update_skipped": int(1 if is_final and not actor_apply else 0),
                "committed_unsafe_policy_shift": int(final_committed_unsafe if is_final else 0),
                "would_be_unsafe_rejected": int(final_would_be_rejected if is_final else 0),
                "pure_margin_route_enabled": bool(enable_pure_margin_bounded_route),
                "pure_margin_route_event": bool(pure_margin_route_actor_update),
                "pure_margin_source_skip_reasons": str(pure_margin_route_decision.get("pure_margin_source_skip_reasons", "")),
                **{field: attempt_row.get(field, UNAVAILABLE_TRUST_REGION_FIELD) for field in TRAFFIC_AWARE_TRUST_REGION_FIELDS},
                **{field: attempt_row.get(field, UNAVAILABLE_TRUST_REGION_FIELD) for field in LOGIT_TRUST_REGION_MOVEMENT_FIELDS},
                **{field: attempt_row.get(field, UNAVAILABLE_TRUST_REGION_FIELD) for field in SOFT_TRUST_REGION_REFERENCE_FIELDS},
                "actor_loss_before_scale": float(summary_source.get("actor_loss_before_scale", summary_source.get("unscaled_actor_loss", summary_source["actor_loss"])).detach()),
                "actor_loss_after_scale": attempt_row.get("actor_loss_after_scale", UNAVAILABLE_TRUST_REGION_FIELD),
                "actor_grad_norm": attempt_row.get("actor_grad_norm", UNAVAILABLE_TRUST_REGION_FIELD),
                "actor_param_delta_norm": attempt_row.get("actor_param_delta_norm", UNAVAILABLE_TRUST_REGION_FIELD),
                "actor_param_interpolation_alpha": soft_result.get("final_alpha", UNAVAILABLE_TRUST_REGION_FIELD) if is_final else UNAVAILABLE_TRUST_REGION_FIELD,
                "actor_param_rollback_count": int(actor_param_rollback_count if is_final else 0),
                "optimizer_state_restored": optimizer_state_restored if is_final else "no",
                "optimizer_state_policy_on_interpolation": optimizer_state_policy_on_interpolation if is_final else UNAVAILABLE_TRUST_REGION_FIELD,
                "advantage_mean": float(summary_source.get("mean_advantage", 0.0)),
                "advantage_std": float(return_diagnostics.get("advantage_std", 0.0)),
                "advantage_abs_mean": float(update_result["advantage"].detach().abs().mean().item()),
                "advantage_abs_p95": UNAVAILABLE_TRUST_REGION_FIELD,
                "advantage_abs_p99": UNAVAILABLE_TRUST_REGION_FIELD,
                "critic_loss": float(update_result["critic_loss"].detach()),
                "td_error_abs_p95": UNAVAILABLE_TRUST_REGION_FIELD,
                "td_error_abs_p99": UNAVAILABLE_TRUST_REGION_FIELD,
                "mean_selected_candidate_prob": UNAVAILABLE_TRUST_REGION_FIELD,
                "mean_top1_top2_margin": UNAVAILABLE_TRUST_REGION_FIELD,
                "mean_selected_vs_best_topk_quality_gap": UNAVAILABLE_TRUST_REGION_FIELD,
                "selected_is_topk_quality_best_rate": UNAVAILABLE_TRUST_REGION_FIELD,
                "top1_is_topk_quality_best_rate": UNAVAILABLE_TRUST_REGION_FIELD,
                "high_queue_ignored_rate": UNAVAILABLE_TRUST_REGION_FIELD,
                "starvation_risk_action_rate": UNAVAILABLE_TRUST_REGION_FIELD,
            }
            soft_trust_region_trace_rows.append(trace_row)
    elif bool(enable_logit_delta_trust_region) and actor_apply and actor_candidate_result is not None:
        actor_optimizer_state_before = copy.deepcopy(actor_optimizer.state_dict())
        if bool(critic_continue):
            critic_objective.backward(retain_graph=True)
            if critic_grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(critic.parameters(), float(critic_grad_clip_norm))
        critic_grad_norm, critic_grad_finite, critic_grad_nonzero = _grads(critic)
        actor_optimizer.zero_grad(set_to_none=True)
        actor_objective.backward()
        response_head_grad_norm = _named_grad_norm(actor, "response_head")
        base_actor_grads = clone_module_gradients(actor)
        actor_optimizer.zero_grad(set_to_none=True)

        def _attempt_actor_update(attempt_scale: float) -> dict[str, Any]:
            nonlocal actor_grad_norm, actor_grad_finite, actor_grad_nonzero
            restore_module_parameters(actor, actor_before)
            actor_optimizer.load_state_dict(actor_optimizer_state_before)
            actor_optimizer.zero_grad(set_to_none=True)
            assign_scaled_module_gradients(actor, base_actor_grads, float(attempt_scale))
            if actor_grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(actor.parameters(), float(actor_grad_clip_norm))
            actor_grad_norm, actor_grad_finite, actor_grad_nonzero = _grads(actor)
            actor_optimizer.step()
            with torch.no_grad():
                attempt_post_logits = _maybe_actor_forward(actor_batch).detach()
            movement = compute_logit_delta_trust_region_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=attempt_post_logits,
                cand_mask=pre_cand_mask_for_shift,
            )
            movement["actor_grad_norm"] = float(actor_grad_norm)
            movement["actor_param_delta_norm"] = sum(float((p.detach() - b).abs().sum()) for b, p in zip(actor_before, actor.parameters()))
            movement["actor_loss_after_scale"] = float(actor_candidate_result["actor_loss_after_scale"].detach()) * float(attempt_scale)
            return movement

        trust_result = run_logit_delta_trust_region_attempts(
            attempt_fn=_attempt_actor_update,
            max_logit_delta_mean=float(max_logit_delta_mean),
            max_top1_changed_rate=float(max_top1_changed_rate),
            retry_scales=trust_region_retry_scales,
        )
        trust_region_final_action = str(trust_result.get("final_action", "skipped"))
        trust_region_retry_count = int(trust_result.get("retry_count", 0))
        if not bool(trust_result.get("trust_region_pass", False)):
            restore_module_parameters(actor, actor_before)
            actor_optimizer.load_state_dict(actor_optimizer_state_before)
            actor_optimizer.zero_grad(set_to_none=True)
            actor_apply = False
            actor_param_rollback_count = int(len(trust_result.get("attempt_rows", [])))
            safety_decision["rollout_update_safe"] = False
            safety_decision["actor_update_should_skip"] = True
            safety_decision["actor_update_skipped_count"] = 1
            safety_decision["actor_update_executed_count"] = 0
            reasons = [p for p in str(safety_decision.get("actor_update_skip_reasons", "")).split(";") if p]
            if "trust_region_reject" not in reasons:
                reasons.append("trust_region_reject")
            safety_decision["actor_update_skip_reasons"] = ";".join(reasons)
        else:
            actor_param_rollback_count = int(sum(1 for row in trust_result.get("attempt_rows", []) if row.get("trust_region_rejected")))
        if bool(critic_continue):
            critic_optimizer.step()
        post_logits_for_shift, shift_diagnostics, final_trust_movement_diagnostics = _final_policy_shift()
        if not actor_apply:
            post_logits_for_shift = pre_logits_for_shift
            shift_diagnostics = build_policy_shift_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=pre_logits_for_shift,
                cand_mask=pre_cand_mask_for_shift,
            )
            final_trust_movement_diagnostics = compute_logit_delta_trust_region_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=pre_logits_for_shift,
                cand_mask=pre_cand_mask_for_shift,
            )
            current_logp_post_proposal = current_logp_pre_step.detach() if isinstance(current_logp_pre_step, torch.Tensor) else current_logp_pre_step
            current_logp_post_commit = current_logp_pre_step.detach() if isinstance(current_logp_pre_step, torch.Tensor) else current_logp_pre_step
            proposal_actor_after = [p.detach().clone() for p in actor_before]
            committed_actor_after = [p.detach().clone() for p in actor_before]
            final_runtime_actor_after = [p.detach().clone() for p in actor_before]
        final_attempt_index = max(0, len(trust_result.get("attempt_rows", [])) - 1)
        for attempt_row in trust_result.get("attempt_rows", []):
            is_final = int(attempt_row.get("attempt_index", -1)) == final_attempt_index
            trace_row = {
                "run_id": "",
                "group": "",
                "seed": "",
                "episode": int(episode),
                "update_index": int(rollout_index),
                "attempt_index": int(attempt_row.get("attempt_index", 0)),
                "attempt_scale": float(attempt_row.get("attempt_scale", 1.0)),
                "trust_region_enabled": True,
                "trust_region_pass": bool(attempt_row.get("trust_region_pass", False)),
                "trust_region_rejected": bool(attempt_row.get("trust_region_rejected", False)),
                "trust_region_retry_count": int(trust_region_retry_count),
                "trust_region_final_action": trust_region_final_action,
                "skip_reason": str(trust_result.get("skip_reason", "")) if is_final else "",
                "actor_update_executed": int(1 if is_final and actor_apply else 0),
                "actor_update_skipped": int(1 if is_final and not actor_apply else 0),
                "unsafe_policy_shift": bool(attempt_row.get("trust_region_rejected", False)),
                **{field: attempt_row.get(field, UNAVAILABLE_TRUST_REGION_FIELD) for field in LOGIT_TRUST_REGION_MOVEMENT_FIELDS},
                "actor_loss_before_scale": float(summary_source.get("actor_loss_before_scale", summary_source.get("unscaled_actor_loss", summary_source["actor_loss"])).detach()),
                "actor_loss_after_scale": attempt_row.get("actor_loss_after_scale", UNAVAILABLE_TRUST_REGION_FIELD),
                "actor_grad_norm": attempt_row.get("actor_grad_norm", UNAVAILABLE_TRUST_REGION_FIELD),
                "actor_param_delta_norm": attempt_row.get("actor_param_delta_norm", UNAVAILABLE_TRUST_REGION_FIELD),
                "actor_param_rollback_count": int(actor_param_rollback_count),
                "advantage_mean": float(summary_source.get("mean_advantage", 0.0)),
                "advantage_std": float(return_diagnostics.get("advantage_std", 0.0)),
                "advantage_abs_mean": float(update_result["advantage"].detach().abs().mean().item()),
                "advantage_abs_p95": UNAVAILABLE_TRUST_REGION_FIELD,
                "advantage_abs_p99": UNAVAILABLE_TRUST_REGION_FIELD,
                "critic_loss": float(update_result["critic_loss"].detach()),
                "td_error_abs_p95": UNAVAILABLE_TRUST_REGION_FIELD,
                "td_error_abs_p99": UNAVAILABLE_TRUST_REGION_FIELD,
                "mean_selected_candidate_prob": UNAVAILABLE_TRUST_REGION_FIELD,
                "mean_top1_top2_margin": UNAVAILABLE_TRUST_REGION_FIELD,
                "mean_selected_vs_best_topk_quality_gap": UNAVAILABLE_TRUST_REGION_FIELD,
                "selected_is_topk_quality_best_rate": UNAVAILABLE_TRUST_REGION_FIELD,
                "top1_is_topk_quality_best_rate": UNAVAILABLE_TRUST_REGION_FIELD,
                "high_queue_ignored_rate": UNAVAILABLE_TRUST_REGION_FIELD,
                "starvation_risk_action_rate": UNAVAILABLE_TRUST_REGION_FIELD,
            }
            logit_trust_region_trace_rows.append(trace_row)
    else:
        loss_for_backward = update_result["critic_loss"] * 0.0
        if bool(critic_continue):
            loss_for_backward = loss_for_backward + critic_objective
        if actor_apply and actor_candidate_result is not None:
            loss_for_backward = loss_for_backward + actor_objective
        assert_finite_update_losses(
            actor_loss=(
                actor_candidate_result["actor_loss"]
                if actor_candidate_result is not None
                else update_result["actor_loss"]
            ),
            critic_loss=update_result["critic_loss"],
        )
        loss_for_backward.backward()
        response_head_grad_norm = _named_grad_norm(actor, "response_head")
        if actor_grad_clip_norm is not None and actor_apply:
            torch.nn.utils.clip_grad_norm_(actor.parameters(), float(actor_grad_clip_norm))
        if critic_grad_clip_norm is not None and bool(critic_continue):
            torch.nn.utils.clip_grad_norm_(critic.parameters(), float(critic_grad_clip_norm))
        actor_grad_norm, actor_grad_finite, actor_grad_nonzero = _grads(actor)
        critic_grad_norm, critic_grad_finite, critic_grad_nonzero = _grads(critic)
        try:
            assert_finite_update_gradients(
                actor_will_step=bool(actor_apply),
                critic_will_step=bool(critic_continue),
                actor_grad_finite=bool(actor_grad_finite),
                critic_grad_finite=bool(critic_grad_finite),
            )
        except FloatingPointError:
            actor_optimizer.zero_grad(set_to_none=True)
            critic_optimizer.zero_grad(set_to_none=True)
            raise
        if actor_apply:
            actor_optimizer.step()
            proposal_actor_after = clone_module_parameters(actor)
        if bool(critic_continue):
            critic_optimizer.step()
        post_logits_for_shift, shift_diagnostics, final_trust_movement_diagnostics = _final_policy_shift()
        if actor_apply:
            committed_actor_after = clone_module_parameters(actor)
            final_runtime_actor_after = clone_module_parameters(actor)
            current_logp_post_proposal = torch.log_softmax(
                post_logits_for_shift.masked_fill(~pre_cand_mask_for_shift, -1e9),
                dim=1,
            ).gather(1, actor_batch["learning_action_idx"].to(post_logits_for_shift.device, dtype=torch.long)[:, None]).squeeze(1).detach()
            current_logp_post_commit = current_logp_post_proposal.detach()
        unsafe_policy_shift = False
        if bool(enable_update_safety) and actor_apply:
            mean_abs_delta = float(shift_diagnostics.get("mean_abs_logit_delta", 0.0))
            top1_change = float(shift_diagnostics.get("top1_action_change_rate", 0.0))
            unsafe_policy_shift = bool(
                (max_mean_abs_logit_delta is not None and mean_abs_delta > float(max_mean_abs_logit_delta))
                or (max_top1_action_change_rate is not None and top1_change > float(max_top1_action_change_rate))
            )
        if unsafe_policy_shift and bool(skip_actor_update_on_unsafe_rollout):
            restore_rejected_actor_update(
                actor=actor,
                actor_optimizer=actor_optimizer,
                parameters_before=actor_before,
                optimizer_state_before=actor_optimizer_state_before_semantic,
            )
            safety_decision["unsafe_policy_shift"] = True
            safety_decision["rollout_update_safe"] = False
            safety_decision["actor_update_should_skip"] = True
            safety_decision["actor_update_skipped_count"] = 1
            if float(shift_diagnostics.get("mean_abs_logit_delta", 0.0)) > float(max_mean_abs_logit_delta or float("inf")):
                safety_decision["actor_update_skip_reason_high_logit_delta"] = 1
            if float(shift_diagnostics.get("top1_action_change_rate", 0.0)) > float(max_top1_action_change_rate or float("inf")):
                safety_decision["actor_update_skip_reason_high_action_change"] = 1
            reasons = [p for p in str(safety_decision.get("actor_update_skip_reasons", "")).split(";") if p]
            if "unsafe_policy_shift" not in reasons:
                reasons.append("unsafe_policy_shift")
            safety_decision["actor_update_skip_reasons"] = ";".join(reasons)
            actor_apply = False
            committed_actor_after = [p.detach().clone() for p in actor_before]
            final_runtime_actor_after = clone_module_parameters(actor)
            current_logp_post_commit = current_logp_pre_step.detach() if isinstance(current_logp_pre_step, torch.Tensor) else current_logp_pre_step
        trace_row = {
            "run_id": "",
            "group": "",
            "seed": "",
            "episode": int(episode),
            "update_index": int(rollout_index),
            "attempt_index": 0,
            "attempt_scale": 1.0,
            "trust_region_enabled": False,
            "trust_region_pass": UNAVAILABLE_TRUST_REGION_FIELD,
            "trust_region_rejected": False,
            "trust_region_retry_count": 0,
            "trust_region_final_action": "applied" if actor_apply else "skipped",
            "skip_reason": str(safety_decision.get("actor_update_skip_reasons", "")),
            "actor_update_executed": int(1 if actor_apply else 0),
            "actor_update_skipped": int(0 if actor_apply else 1),
            "unsafe_policy_shift": bool(safety_decision.get("unsafe_policy_shift", False)),
            **{field: final_trust_movement_diagnostics.get(field, UNAVAILABLE_TRUST_REGION_FIELD) for field in LOGIT_TRUST_REGION_MOVEMENT_FIELDS},
            "actor_loss_before_scale": float(summary_source.get("actor_loss_before_scale", summary_source.get("unscaled_actor_loss", summary_source["actor_loss"])).detach()),
            "actor_loss_after_scale": float(summary_source.get("actor_loss_after_scale", summary_source["actor_loss"]).detach()) if actor_apply else 0.0,
            "actor_grad_norm": float(actor_grad_norm),
            "actor_param_delta_norm": UNAVAILABLE_TRUST_REGION_FIELD,
            "actor_param_rollback_count": int(1 if not actor_apply and bool(safety_decision.get("unsafe_policy_shift", False)) else 0),
            "advantage_mean": float(summary_source.get("mean_advantage", 0.0)),
            "advantage_std": float(return_diagnostics.get("advantage_std", 0.0)),
            "advantage_abs_mean": float(update_result["advantage"].detach().abs().mean().item()),
            "advantage_abs_p95": UNAVAILABLE_TRUST_REGION_FIELD,
            "advantage_abs_p99": UNAVAILABLE_TRUST_REGION_FIELD,
            "critic_loss": float(update_result["critic_loss"].detach()),
            "td_error_abs_p95": UNAVAILABLE_TRUST_REGION_FIELD,
            "td_error_abs_p99": UNAVAILABLE_TRUST_REGION_FIELD,
            "mean_selected_candidate_prob": UNAVAILABLE_TRUST_REGION_FIELD,
            "mean_top1_top2_margin": UNAVAILABLE_TRUST_REGION_FIELD,
            "mean_selected_vs_best_topk_quality_gap": UNAVAILABLE_TRUST_REGION_FIELD,
            "selected_is_topk_quality_best_rate": UNAVAILABLE_TRUST_REGION_FIELD,
            "top1_is_topk_quality_best_rate": UNAVAILABLE_TRUST_REGION_FIELD,
            "high_queue_ignored_rate": UNAVAILABLE_TRUST_REGION_FIELD,
            "starvation_risk_action_rate": UNAVAILABLE_TRUST_REGION_FIELD,
        }
        logit_trust_region_trace_rows.append(trace_row)

    semantic_guard_decision = evaluate_semantic_update_guard(
        pre_logits=pre_logits_for_shift,
        post_logits=post_logits_for_shift,
        cand_mask=pre_cand_mask_for_shift,
        cand_feat=actor_batch.get("cand_feat") if actor_batch is not None else None,
        movement_tokens=actor_batch.get("movement_tokens") if actor_batch is not None else None,
        movement_token_mask=actor_batch.get("movement_token_mask") if actor_batch is not None else None,
        candidate_movement_mask=actor_batch.get("candidate_movement_mask") if actor_batch is not None else None,
        selected_action_idx=actor_batch.get("learning_action_idx") if actor_batch is not None else None,
        version=semantic_update_guard_version,
        mode=semantic_update_guard_mode,
    )
    if bool(actor_apply) and bool(semantic_guard_decision.get("semantic_guard_triggered", False)) and actor_batch is not None:
        semantic_actor_after = clone_module_parameters(actor)
        semantic_scaled_accept = False
        for semantic_alpha in SEMANTIC_UPDATE_GUARD_SCALE_DOWN_ALPHAS:
            interpolate_module_parameters(actor, actor_before, semantic_actor_after, alpha=float(semantic_alpha))
            with torch.no_grad():
                scaled_post_logits = _maybe_actor_forward(actor_batch).detach()
            scaled_decision = evaluate_semantic_update_guard(
                pre_logits=pre_logits_for_shift,
                post_logits=scaled_post_logits,
                cand_mask=pre_cand_mask_for_shift,
                cand_feat=actor_batch.get("cand_feat"),
                movement_tokens=actor_batch.get("movement_tokens"),
                movement_token_mask=actor_batch.get("movement_token_mask"),
                candidate_movement_mask=actor_batch.get("candidate_movement_mask"),
                selected_action_idx=actor_batch.get("learning_action_idx"),
                version=semantic_update_guard_version,
                mode=semantic_update_guard_mode,
            )
            if not bool(scaled_decision.get("semantic_guard_triggered", False)):
                semantic_guard_decision = with_semantic_guard_outcome(
                    semantic_guard_decision,
                    action="actor_update_scale_down",
                    accepted=True,
                    scaled=1,
                    skipped=0,
                    rollback=0,
                    scale_alpha=float(semantic_alpha),
                )
                post_logits_for_shift = scaled_post_logits
                shift_diagnostics = build_policy_shift_diagnostics(
                    pre_logits=pre_logits_for_shift,
                    post_logits=post_logits_for_shift,
                    cand_mask=pre_cand_mask_for_shift,
                )
                final_trust_movement_diagnostics = compute_logit_delta_trust_region_diagnostics(
                    pre_logits=pre_logits_for_shift,
                    post_logits=post_logits_for_shift,
                    cand_mask=pre_cand_mask_for_shift,
                )
                committed_actor_after = clone_module_parameters(actor)
                final_runtime_actor_after = clone_module_parameters(actor)
                current_logp_post_commit = torch.log_softmax(
                    post_logits_for_shift.masked_fill(~pre_cand_mask_for_shift, -1e9),
                    dim=1,
                ).gather(1, actor_batch["learning_action_idx"].to(post_logits_for_shift.device, dtype=torch.long)[:, None]).squeeze(1).detach()
                semantic_scaled_accept = True
                break
        if not semantic_scaled_accept:
            restore_module_parameters(actor, actor_before)
            actor_optimizer.load_state_dict(actor_optimizer_state_before_semantic)
            actor_optimizer.zero_grad(set_to_none=True)
            actor_apply = False
            actor_param_rollback_count += 1
            safety_decision["rollout_update_safe"] = False
            safety_decision["actor_update_should_skip"] = True
            safety_decision["actor_update_skipped_count"] = 1
            safety_decision["actor_update_executed_count"] = 0
            reasons = [p for p in str(safety_decision.get("actor_update_skip_reasons", "")).split(";") if p]
            if "semantic_guard_reject" not in reasons:
                reasons.append("semantic_guard_reject")
            safety_decision["actor_update_skip_reasons"] = ";".join(reasons)
            semantic_guard_decision = with_semantic_guard_outcome(
                semantic_guard_decision,
                action="rollback_actor_update",
                accepted=False,
                scaled=0,
                skipped=1,
                rollback=1,
                scale_alpha=0.0,
            )
            post_logits_for_shift = pre_logits_for_shift
            shift_diagnostics = build_policy_shift_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=pre_logits_for_shift,
                cand_mask=pre_cand_mask_for_shift,
            )
            final_trust_movement_diagnostics = compute_logit_delta_trust_region_diagnostics(
                pre_logits=pre_logits_for_shift,
                post_logits=pre_logits_for_shift,
                cand_mask=pre_cand_mask_for_shift,
            )
            committed_actor_after = [p.detach().clone() for p in actor_before]
            final_runtime_actor_after = [p.detach().clone() for p in actor_before]
            current_logp_post_commit = current_logp_pre_step.detach() if isinstance(current_logp_pre_step, torch.Tensor) else current_logp_pre_step
    safety_decision.update(semantic_guard_csv_diagnostics(semantic_guard_decision))

    post_policy = build_policy_snapshot(
        logits=post_logits_for_shift,
        cand_mask=pre_cand_mask_for_shift,
        prefix="post_update",
    )
    if _parameter_snapshots_equal(proposal_actor_after, actor_before):
        proposal_actor_after = clone_module_parameters(actor)
    if _parameter_snapshots_equal(committed_actor_after, actor_before) and actor_apply:
        committed_actor_after = clone_module_parameters(actor)
    if _parameter_snapshots_equal(final_runtime_actor_after, actor_before) and actor_apply:
        final_runtime_actor_after = clone_module_parameters(actor)
    actor_delta = sum(float((p.detach() - b).abs().sum()) for b, p in zip(actor_before, actor.parameters()))
    response_head_parameter_delta_abs_sum = sum(
        float((parameter.detach() - before).abs().sum())
        for (name, parameter), before in zip(actor.named_parameters(), actor_before)
        if "response_head" in str(name)
    )
    critic_delta = sum(float((p.detach() - b).abs().sum()) for b, p in zip(critic_before, critic.parameters()))
    if pregate_shadow_event_row is not None and pregate_shadow_diagnostics_dir:
        diag_dir = Path(str(pregate_shadow_diagnostics_dir))
        v65_pregate_diag.append_csv_rows(diag_dir / "high_margin_shadow_replay_events.csv", v65_pregate_diag.PREGATE_SHADOW_EVENT_FIELDS, [pregate_shadow_event_row])
        critic_trace_rows = v65_pregate_diag.build_critic_advantage_trace_rows(
            run_id=str(pregate_run_id),
            group=str(pregate_group),
            seed=int(pregate_seed),
            episode=int(episode),
            update_index=int(rollout_index),
            rollout_buffer=rollout_buffer,
            target_returns=flat_returns.detach(),
            advantage=update_result["advantage"].detach(),
            selected_quality_by_sample=pregate_selected_quality_by_sample,
            critic_parameter_delta=float(critic_delta),
            actor_parameter_delta=float(actor_delta),
            critic_only_update=bool(actor_delta == 0.0 and critic_delta > 0.0),
        )
        v65_pregate_diag.append_csv_rows(diag_dir / "critic_advantage_sample_trace.csv", v65_pregate_diag.PREGATE_CRITIC_TRACE_FIELDS, critic_trace_rows)
    if (
        bool(enable_actor_update_accumulator)
        and not skip_all_optimizer_mutation
        and (actor_batch is not None)
    ):
        actor_update_accumulator.clear()
    safety_decision["actor_update_executed_count"] = int(1 if actor_apply else 0)

    rank_target_sources: set[str] = set()
    global_candidate_q_valid_candidate_count = 0
    global_candidate_q_spread_values: list[float] = []
    for item in rollout_buffer:
        diagnostics = dict(item.get("candidate_quality_rank_diagnostics") or {})
        source = str(diagnostics.get("candidate_quality_rank_target_source", "")).strip()
        if source:
            rank_target_sources.add(source)
        try:
            global_candidate_q_valid_candidate_count += int(
                diagnostics.get("global_candidate_q_valid_candidate_count", 0) or 0
            )
        except (TypeError, ValueError):
            pass
        try:
            spread_value = float(diagnostics.get("global_candidate_q_spread_mean", 0.0) or 0.0)
        except (TypeError, ValueError):
            spread_value = 0.0
        if math.isfinite(spread_value) and spread_value > 0.0:
            global_candidate_q_spread_values.append(spread_value)
    global_candidate_q_spread_mean = (
        float(sum(global_candidate_q_spread_values) / len(global_candidate_q_spread_values))
        if global_candidate_q_spread_values
        else 0.0
    )

    count_totals: dict[str, int] = {}
    for item in rollout_buffer:
        for key, value in dict(item["counts"]).items():
            if isinstance(value, (bool, str)):
                continue
            try:
                count_totals[key] = count_totals.get(key, 0) + int(value)
            except (TypeError, ValueError):
                continue
    actor_loss_value = summary_source["actor_loss"] if actor_candidate_result is not None and actor_apply else update_result["actor_loss"] * 0.0
    actor_auxiliary_loss_value = (
        actor_owned_candidate_dynamics_objective
        if actor_candidate_result is not None and actor_apply
        else actor_owned_candidate_dynamics_objective * 0.0
    )
    total_loss_value = actor_loss_value + actor_auxiliary_loss_value + critic_objective
    update_summary = summarize_training_update(
        {
            **count_totals,
            "logits_nan_count": int(torch.isnan(logits).sum()),
            "logits_inf_count": int(torch.isinf(logits).sum()),
            "values_nan_count": int(torch.isnan(values).sum()),
            "values_inf_count": int(torch.isinf(values).sum()),
            "total_loss": float(total_loss_value.detach()),
            "actor_loss": float(actor_loss_value.detach()),
            "critic_loss": float(update_result["critic_loss"].detach()),
            "critic_loss_raw": float(update_result.get("critic_loss_raw", float(update_result["critic_loss"].detach()))),
            "critic_target_profile": str(update_result.get("critic_target_profile", DEFAULT_CRITIC_TARGET_PROFILE)),
            "critic_target_center": float(update_result.get("critic_target_center", 0.0)),
            "critic_target_scale": float(update_result.get("critic_target_scale", 1.0)),
            "critic_target_fallback": str(update_result.get("critic_target_fallback", "")),
            "selected_action_value_aux_loss": float(selected_action_value_aux_loss.detach()),
            "selected_action_value_aux_loss_weight": float(selected_action_value_aux_loss_weight_value),
            "selected_action_value_aux_loss_valid_count": int(update_result.get("selected_action_value_aux_loss_valid_count", 0)),
            "executed_action_advantage_loss": float(update_result.get("executed_action_advantage_loss", update_result["critic_loss"] * 0.0).detach()),
            "executed_action_advantage_loss_weight": float(update_result.get("executed_action_advantage_loss_weight", 0.0)),
            "executed_action_advantage_loss_valid_count": int(update_result.get("executed_action_advantage_loss_valid_count", 0)),
            "executed_action_advantage_pred_mean": float(update_result.get("executed_action_advantage_pred_mean", 0.0)),
            "executed_action_advantage_pred_std": float(update_result.get("executed_action_advantage_pred_std", 0.0)),
            "executed_action_advantage_target_mean": float(update_result.get("executed_action_advantage_target_mean", 0.0)),
            "executed_action_advantage_target_std": float(update_result.get("executed_action_advantage_target_std", 0.0)),
            "executed_action_advantage_target_correlation": float(update_result.get("executed_action_advantage_target_correlation", 0.0)),
            "executed_action_advantage_mae": float(update_result.get("executed_action_advantage_mae", 0.0)),
            "selected_candidate_advantage_loss": float(update_result.get("selected_candidate_advantage_loss", update_result["critic_loss"] * 0.0).detach()),
            "selected_candidate_advantage_loss_weight": float(update_result.get("selected_candidate_advantage_loss_weight", 0.0)),
            "selected_candidate_advantage_loss_valid_count": int(update_result.get("selected_candidate_advantage_loss_valid_count", 0)),
            "selected_candidate_advantage_pred_mean": float(update_result.get("selected_candidate_advantage_pred_mean", 0.0)),
            "selected_candidate_advantage_pred_std": float(update_result.get("selected_candidate_advantage_pred_std", 0.0)),
            "selected_candidate_advantage_target_mean": float(update_result.get("selected_candidate_advantage_target_mean", 0.0)),
            "selected_candidate_advantage_target_std": float(update_result.get("selected_candidate_advantage_target_std", 0.0)),
            "selected_candidate_advantage_target_correlation": float(update_result.get("selected_candidate_advantage_target_correlation", 0.0)),
            "selected_candidate_advantage_mae": float(update_result.get("selected_candidate_advantage_mae", 0.0)),
            "selected_joint_action_value_loss": float(update_result.get("selected_joint_action_value_loss", update_result["critic_loss"] * 0.0).detach()),
            "selected_joint_action_value_loss_weight": float(update_result.get("selected_joint_action_value_loss_weight", 0.0)),
            "selected_joint_action_value_loss_valid_count": int(update_result.get("selected_joint_action_value_loss_valid_count", 0)),
            "selected_joint_action_value_pred_mean": float(update_result.get("selected_joint_action_value_pred_mean", 0.0)),
            "selected_joint_action_value_pred_std": float(update_result.get("selected_joint_action_value_pred_std", 0.0)),
            "selected_joint_action_value_target_mean": float(update_result.get("selected_joint_action_value_target_mean", 0.0)),
            "selected_joint_action_value_target_std": float(update_result.get("selected_joint_action_value_target_std", 0.0)),
            "selected_joint_action_value_target_correlation": float(update_result.get("selected_joint_action_value_target_correlation", 0.0)),
            "selected_joint_action_value_mae": float(update_result.get("selected_joint_action_value_mae", 0.0)),
            "effective_state_value_loss_weight": float(update_result.get("effective_state_value_loss_weight", value_coef)),
            "actor_advantage_source": str(update_result.get("actor_advantage_source", "state_value_residual")),
            **{
                field: return_diagnostics.get(field, 0)
                for field in V93_ACTOR_EVENT_FIELDS
            },
            "candidate_action_q_loss": float(candidate_action_q_loss.detach()),
            "candidate_action_q_loss_weight": float(candidate_action_q_loss_weight_value),
            "candidate_action_q_loss_valid_count": int(update_result.get("candidate_action_q_loss_valid_count", 0)),
            "candidate_action_q_td_abs_mean": float(update_result.get("candidate_action_q_td_abs_mean", 0.0)),
            "candidate_action_q_target_std": float(update_result.get("candidate_action_q_target_std", 0.0)),
            "candidate_action_q_target_correlation": float(update_result.get("candidate_action_q_target_correlation", 0.0)),
            "candidate_action_q_spread_mean": float(update_result.get("candidate_action_q_spread_mean", 0.0)),
            "candidate_advantage_spread_mean": float(update_result.get("candidate_advantage_spread_mean", 0.0)),
            "candidate_dynamics_aux_loss": float(candidate_dynamics_aux_loss.detach()),
            "candidate_dynamics_aux_loss_weight": float(candidate_dynamics_aux_loss_weight_value),
            "candidate_dynamics_aux_loss_valid_count": int(update_result.get("candidate_dynamics_aux_loss_valid_count", 0)),
            "candidate_dynamics_aux_total_loss_ratio": float(update_result.get("candidate_dynamics_aux_total_loss_ratio", 0.0)),
            "candidate_dynamics_gradient_owner": candidate_dynamics_gradient_owner,
            "response_head_grad_norm": float(response_head_grad_norm),
            "response_head_parameter_delta_abs_sum": float(
                response_head_parameter_delta_abs_sum
            ),
            "candidate_dynamics_td_abs_mean": float(update_result.get("candidate_dynamics_td_abs_mean", 0.0)),
            "candidate_completion_td_abs_mean": float(update_result.get("candidate_completion_td_abs_mean", 0.0)),
            "candidate_completion_target_correlation": float(update_result.get("candidate_completion_target_correlation", 0.0)),
            "candidate_completion_spread_mean": float(update_result.get("candidate_completion_spread_mean", 0.0)),
            **{
                field: float(update_result.get(field, 0.0))
                for field in CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS
            },
            "residual_saturation_penalty_loss": float(summary_source.get("residual_saturation_penalty_loss", update_result["actor_loss"] * 0.0).detach()),
            "residual_saturation_penalty_weight": float(summary_source.get("residual_saturation_penalty_weight", 0.0)),
            "residual_saturation_penalty_total_loss_ratio": float(summary_source.get("residual_saturation_penalty_total_loss_ratio", 0.0)),
            "residual_saturation_threshold": float(summary_source.get("residual_saturation_threshold", 0.0)),
            "residual_saturation_rate": float(summary_source.get("residual_saturation_rate", 0.0)),
            "bounded_residual_abs_mean": float(summary_source.get("bounded_residual_abs_mean", 0.0)),
            "candidate_advantage_actor_loss": float(summary_source.get("candidate_advantage_actor_loss", update_result["actor_loss"] * 0.0).detach()),
            "candidate_advantage_actor_loss_weight": float(summary_source.get("candidate_advantage_actor_loss_weight", 0.0)),
            "candidate_advantage_actor_valid_count": int(summary_source.get("candidate_advantage_actor_valid_count", 0)),
            "candidate_advantage_policy_prob_on_q_argmax": float(summary_source.get("candidate_advantage_policy_prob_on_q_argmax", 0.0)),
            "policy_prob_on_advantage_argmax": float(summary_source.get("policy_prob_on_advantage_argmax", 0.0)),
            "selected_candidate_advantage_percentile": float(summary_source.get("selected_candidate_advantage_percentile", 0.0)),
            "candidate_advantage_policy_prob_on_positive_advantage": float(summary_source.get("candidate_advantage_policy_prob_on_positive_advantage", 0.0)),
            **_candidate_relative_credit_summary_fields(summary_source),
            "candidate_distill_kl_loss": float(summary_source.get("candidate_distill_kl_loss", update_result["actor_loss"] * 0.0).detach()),
            "candidate_distill_kl_loss_weight": float(summary_source.get("candidate_distill_kl_loss_weight", 0.0)),
            "candidate_distill_valid_count": int(summary_source.get("candidate_distill_valid_count", 0)),
            "candidate_distill_effective_weight_mean": float(summary_source.get("candidate_distill_effective_weight_mean", 0.0)),
            "candidate_distill_teacher_entropy": float(summary_source.get("candidate_distill_teacher_entropy", 0.0)),
            "candidate_distill_teacher_scale_mean": float(summary_source.get("candidate_distill_teacher_scale_mean", 0.0)),
            "candidate_distill_teacher_centered_abs_mean": float(summary_source.get("candidate_distill_teacher_centered_abs_mean", 0.0)),
            "candidate_distill_policy_teacher_kl": float(summary_source.get("candidate_distill_policy_teacher_kl", 0.0)),
            "candidate_distill_policy_prob_on_teacher_argmax": float(summary_source.get("candidate_distill_policy_prob_on_teacher_argmax", 0.0)),
            "execution_match_weight_mean": float(summary_source.get("execution_match_weight_mean", 0.0)),
            "selected_candidate_quality_aux_loss": float(selected_candidate_quality_aux_loss.detach()),
            "selected_candidate_quality_aux_loss_weight": float(selected_candidate_quality_aux_loss_weight_value),
            "selected_candidate_quality_aux_loss_valid_count": int(update_result.get("selected_candidate_quality_aux_loss_valid_count", 0)),
            "selected_candidate_quality_aux_pred_std": float(update_result.get("selected_candidate_quality_aux_pred_std", 0.0)),
            "selected_candidate_quality_aux_target_std": float(update_result.get("selected_candidate_quality_aux_target_std", 0.0)),
            "unicomm_arrival_pred_loss": float(update_result.get("unicomm_arrival_pred_loss", 0.0).detach() if hasattr(update_result.get("unicomm_arrival_pred_loss", 0.0), "detach") else update_result.get("unicomm_arrival_pred_loss", 0.0)),
            "unicomm_aux_loss_weight": float(update_result.get("unicomm_aux_loss_weight", 0.0)),
            "unicomm_aux_loss_valid_count": int(update_result.get("unicomm_aux_loss_valid_count", 0)),
            "unicomm_aux_total_loss_ratio": float(update_result.get("unicomm_aux_total_loss_ratio", 0.0)),
            **build_candidate_quality_rank_update_summary_fields(
                update_result=update_result,
                rank_target_sources=rank_target_sources,
                global_candidate_q_valid_candidate_count=global_candidate_q_valid_candidate_count,
                global_candidate_q_spread_mean=global_candidate_q_spread_mean,
            ),
            "entropy_mean": float(summary_source["entropy_mean"].detach()),
            "mean_reward": update_result["mean_reward"],
            "mean_advantage": summary_source["mean_advantage"],
            "top2_logit_margin_mean": float(top2_logit_margin_mean),
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "actor_parameter_delta_abs_sum": actor_delta,
            "critic_parameter_delta_abs_sum": critic_delta,
            "actor_loss_finite": bool(torch.isfinite(summary_source["actor_loss"]).item()),
            "critic_loss_finite": bool(torch.isfinite(update_result["critic_loss"]).item()),
            "actor_grad_finite": actor_grad_finite,
            "critic_grad_finite": critic_grad_finite,
            "actor_grad_nonzero": actor_grad_nonzero or actor_skip or not actor_apply,
            "critic_grad_nonzero": critic_grad_nonzero,
            "actor_optimizer_step_success": actor_delta > 0.0 or actor_skip or not actor_apply,
            "critic_optimizer_step_success": critic_delta > 0.0,
            "actor_decentralized_input_only": True,
            "critic_uses_global_context": bool(critic_uses_global_context),
            "actor_loss_valid_count": int(summary_source.get("actor_loss_valid_count", 0)) if actor_candidate_result is not None else 0,
            "actor_loss_valid_rate": float(summary_source.get("actor_loss_valid_rate", 0.0)) if actor_candidate_result is not None else 0.0,
            "critic_loss_valid_count": int(update_result.get("critic_loss_valid_count", 0)),
            "advantage_policy_transform": str(summary_source.get("advantage_policy_transform", DEFAULT_ADVANTAGE_POLICY_TRANSFORM)),
            "policy_update_mode": str(summary_source.get("policy_update_mode", normalized_policy_update_mode)),
            "ppo_clip_coef": float(summary_source.get("ppo_clip_coef", normalized_ppo_clip_coef)),
            "ppo_epochs": int(normalized_ppo_epochs),
            "ppo_old_logp_available": bool(summary_source.get("ppo_old_logp_available", False)),
            "ppo_ratio_mean": float(summary_source.get("ppo_ratio_mean", 1.0)),
            "ppo_ratio_min": float(summary_source.get("ppo_ratio_min", 1.0)),
            "ppo_ratio_max": float(summary_source.get("ppo_ratio_max", 1.0)),
            "ppo_clip_fraction": float(summary_source.get("ppo_clip_fraction", 0.0)),
            "ppo_approx_kl_mean": float(summary_source.get("ppo_approx_kl_mean", 0.0)),
            "ppo_surrogate_mean": float(summary_source.get("ppo_surrogate_mean", 0.0)),
            "final_actor_policy_advantage_override_used": bool(
                actor_candidate_result is not None
                and actor_candidate_result.get("policy_advantage_target_override_used", False)
            ),
            "final_actor_policy_advantage_override_present_in_batch": bool(
                actor_batch is not None
                and actor_batch.get("policy_advantage_target_override") is not None
            ),
            "final_actor_policy_advantage_override_vs_native_abs_mean": float(
                (
                    actor_candidate_result["raw_actor_advantage_tensor"].detach()
                    - actor_candidate_result["native_raw_actor_advantage_tensor"].detach()
                ).abs().mean().item()
                if actor_candidate_result is not None
                and actor_candidate_result.get("policy_advantage_target_override_used", False)
                else 0.0
            ),
            "raw_actor_advantage_mean": float(summary_source.get("raw_actor_advantage_mean", 0.0)),
            "raw_actor_advantage_std": float(summary_source.get("raw_actor_advantage_std", 0.0)),
            "raw_actor_advantage_abs_mean": float(summary_source.get("raw_actor_advantage_abs_mean", 0.0)),
            "policy_actor_advantage_mean": float(summary_source.get("policy_actor_advantage_mean", 0.0)),
            "policy_actor_advantage_std": float(summary_source.get("policy_actor_advantage_std", 0.0)),
            "policy_actor_advantage_abs_mean": float(summary_source.get("policy_actor_advantage_abs_mean", 0.0)),
            "advantage_transform_fallback": str(summary_source.get("advantage_transform_fallback", "")),
            "advantage_transform_valid_count": int(summary_source.get("advantage_transform_valid_count", 0)),
            "mean_abs_logit_delta": float(shift_diagnostics.get("mean_abs_logit_delta", 0.0)),
            "mean_abs_value_delta": float(shift_diagnostics.get("mean_abs_value_delta", 0.0)),
            "top1_action_change_rate": float(shift_diagnostics.get("top1_action_change_rate", 0.0)),
            "freeze_actor_updates": bool(freeze_actor_updates),
            **safety_decision,
            **accumulator_diag,
        }
    )
    update_summary["training_update_status"] = training_update_status
    update_summary["read_only_event_preflight"] = bool(
        read_only_event_preflight
    )
    collapse_row = None
    if bool(enable_collapse_diagnostics):
        collapse_row = build_collapse_rollout_row(
            episode=int(episode),
            rollout_index=int(rollout_index),
            rollout_start_decision=int(rollout_start_decision),
            rollout_end_decision=int(rollout_end_decision),
            pre_policy=pre_policy,
            post_policy=post_policy,
            update_summary=update_summary,
            return_diagnostics=return_diagnostics,
            safety_diagnostics=safety_decision,
            shift_diagnostics=shift_diagnostics,
        )
    actor_update_safety_row = {
        "episode": int(episode),
        "rollout_index": int(rollout_index),
        "actor_update_safety_profile": str(safety_decision.get("actor_update_safety_profile", DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE)),
        "late_margin_soft_active": bool(safety_decision.get("late_margin_soft_active", False)),
        "actor_loss_scale_applied": float(safety_decision.get("actor_loss_scale_applied", 1.0)),
        "standardize_actor_loss_scale": float(safety_decision.get("standardize_actor_loss_scale", 1.0)),
        "actor_loss_before_scale": float(safety_decision.get("actor_loss_before_scale", 0.0)),
        "actor_loss_after_scale": float(safety_decision.get("actor_loss_after_scale", 0.0)),
        "high_logit_margin_threshold_effective": float(safety_decision.get("high_logit_margin_threshold_effective", max_top2_logit_margin_mean)),
        "unsafe_policy_shift_threshold_effective": str(safety_decision.get("unsafe_policy_shift_threshold_effective", "")),
        "rollout_update_safe": bool(safety_decision.get("rollout_update_safe", True)),
        "actor_update_applied": bool(actor_apply and actor_delta > 0.0),
        "actor_update_skipped_count": int(safety_decision.get("actor_update_skipped_count", 0)),
        "actor_update_executed_count": int(safety_decision.get("actor_update_executed_count", 0)),
        "actor_update_skip_reason_low_valid_rate": int(safety_decision.get("actor_update_skip_reason_low_valid_rate", 0)),
        "actor_update_skip_reason_low_valid_count": int(safety_decision.get("actor_update_skip_reason_low_valid_count", 0)),
        "actor_update_skip_reason_high_advantage_std": int(safety_decision.get("actor_update_skip_reason_high_advantage_std", 0)),
        "actor_update_skip_reason_high_return_std": int(safety_decision.get("actor_update_skip_reason_high_return_std", 0)),
        "actor_update_skip_reason_high_critic_loss": int(safety_decision.get("actor_update_skip_reason_high_critic_loss", 0)),
        "actor_update_skip_reason_high_logit_margin": int(safety_decision.get("actor_update_skip_reason_high_logit_margin", 0)),
        "actor_update_skip_reason_high_logit_delta": int(safety_decision.get("actor_update_skip_reason_high_logit_delta", 0)),
        "actor_update_skip_reason_high_action_change": int(safety_decision.get("actor_update_skip_reason_high_action_change", 0)),
        "actor_update_skip_reason_nan_inf": int(safety_decision.get("actor_update_skip_reason_nan_inf", 0)),
        "actor_update_skip_reasons": str(safety_decision.get("actor_update_skip_reasons", "")),
        **semantic_guard_csv_diagnostics(safety_decision),
        "critic_update_continued_count": int(safety_decision.get("critic_update_continued_count", 0)),
        "unsafe_policy_shift": bool(safety_decision.get("unsafe_policy_shift", False)),
        "mean_abs_logit_delta": float(shift_diagnostics.get("mean_abs_logit_delta", 0.0)),
        "top1_action_change_rate": float(shift_diagnostics.get("top1_action_change_rate", 0.0)),
        "critic_loss": float(update_result["critic_loss"].detach()),
        "advantage_std": float(return_diagnostics.get("advantage_std", 0.0)),
        "return_std": float(return_diagnostics.get("return_std", 0.0)),
        **{field: safety_decision.get(field, 0) for field in PURE_MARGIN_ROUTE_SAFETY_FIELDS},
    }
    actor_update_accumulator_row = {
        "episode": int(episode),
        "rollout_index": int(rollout_index),
        **accumulator_diag,
        "actor_updates_per_episode_increment": int(1 if actor_apply and actor_delta > 0.0 else 0),
        "critic_updates_per_episode_increment": int(1 if critic_delta > 0.0 else 0),
    }
    accepted_update_batch_sample_rows: list[dict[str, Any]] = []
    accepted_update_runtime_trace_row: dict[str, Any] | None = None
    localized_target_gap_trace_rows: list[dict[str, Any]] = []
    localized_module_gap_shapley_rows: list[dict[str, Any]] = []
    if bool(accepted_update_direction_audit) and actor_batch is not None:
        rollout_logp_tensor = actor_batch.get("rollout_selected_logprob")
        current_phase_tensor = actor_batch.get("current_phase_ids")
        selected_phase_tensor = actor_batch.get("selected_sumo_phase_ids")
        tls_id_values = list(actor_batch.get("tls_ids", []))
        if (
            isinstance(rollout_logp_tensor, torch.Tensor)
            and isinstance(current_phase_tensor, torch.Tensor)
            and isinstance(selected_phase_tensor, torch.Tensor)
            and len(tls_id_values) == int(rollout_logp_tensor.shape[0])
        ):
            selected_idx_tensor = actor_batch["learning_action_idx"].detach().cpu()
            raw_adv_tensor = summary_source["advantage"].detach().cpu()
            transformed_adv_tensor = summary_source["policy_advantage"].detach().cpu()
            valid_mask_tensor = actor_batch["actor_loss_mask"].detach().cpu()
            old_logp_values = rollout_logp_tensor.detach().cpu().tolist()
            pre_step_logp_tensor = current_logp_pre_step.detach().cpu() if isinstance(current_logp_pre_step, torch.Tensor) else rollout_logp_tensor.detach().cpu()
            proposal_logp_tensor = current_logp_post_proposal.detach().cpu() if isinstance(current_logp_post_proposal, torch.Tensor) else pre_step_logp_tensor
            commit_logp_tensor = current_logp_post_commit.detach().cpu() if isinstance(current_logp_post_commit, torch.Tensor) else pre_step_logp_tensor
            accepted_update_batch_sample_rows = build_accepted_update_batch_sample_rows(
                episode=int(episode),
                rollout_index=int(rollout_index),
                update_index=int(rollout_index),
                attempt_index=0,
                tls_ids=tls_id_values,
                current_phase_ids=current_phase_tensor.detach().cpu().tolist(),
                selected_candidate_idx=selected_idx_tensor.tolist(),
                selected_phase_ids=selected_phase_tensor.detach().cpu().tolist(),
                valid_sample_mask=valid_mask_tensor.tolist(),
                raw_advantage=raw_adv_tensor.tolist(),
                transformed_advantage=transformed_adv_tensor.tolist(),
                rollout_old_logp=old_logp_values,
                current_logp_pre_step=pre_step_logp_tensor.tolist(),
                post_proposal_logp=proposal_logp_tensor.tolist(),
                post_commit_logp=commit_logp_tensor.tolist(),
            )
            accepted_update_runtime_trace_row = build_accepted_update_runtime_trace_row(
                episode=int(episode),
                rollout_index=int(rollout_index),
                update_index=int(rollout_index),
                attempt_index=0,
                final_action=str(
                    logit_trust_region_trace_rows[-1].get("trust_region_final_action")
                    if logit_trust_region_trace_rows
                    else soft_trust_region_trace_rows[-1].get("final_action")
                    if soft_trust_region_trace_rows
                    else "applied" if actor_apply else "skipped"
                ),
                actor_update_executed=int(1 if actor_apply else 0),
                actor_update_skipped=int(0 if actor_apply else 1),
                actor_param_interpolation_alpha=(
                    soft_trust_region_trace_rows[-1].get("actor_param_interpolation_alpha", UNAVAILABLE_TRUST_REGION_FIELD)
                    if soft_trust_region_trace_rows
                    else UNAVAILABLE_TRUST_REGION_FIELD
                ),
                skip_reason=str(safety_decision.get("actor_update_skip_reasons", "")),
                valid_sample_count=int(valid_mask_tensor.bool().sum().item()),
                selected_candidate_idx=selected_idx_tensor.tolist(),
                theta_before=_flatten_actor_snapshot(actor_before),
                theta_after_adam_full_proposal=_flatten_actor_snapshot(proposal_actor_after),
                theta_after_bounded_commit=_flatten_actor_snapshot(committed_actor_after),
                theta_final_runtime=_flatten_actor_snapshot(final_runtime_actor_after),
                rollout_old_logp=old_logp_values,
                current_logp_pre_step=pre_step_logp_tensor.tolist(),
                current_logp_post_proposal=proposal_logp_tensor.tolist(),
                current_logp_post_commit=commit_logp_tensor.tolist(),
            )
            if bool(actor_apply):
                (
                    localized_target_gap_trace_rows,
                    localized_module_gap_shapley_rows,
                ) = build_localized_target_gap_diagnostic_rows(
                    actor=actor,
                    episode=int(episode),
                    update_index=int(rollout_index),
                    update_lifecycle=str(accepted_update_runtime_trace_row.get("update_lifecycle", "")),
                    bounded_alpha=accepted_update_runtime_trace_row.get("bounded_alpha", UNAVAILABLE_TRUST_REGION_FIELD),
                    actor_before=actor_before,
                    proposal_actor_after=proposal_actor_after,
                    committed_actor_after=committed_actor_after,
                    final_runtime_actor_after=final_runtime_actor_after,
                )
    return {
        "update_result": update_result,
        "update_summary": update_summary,
        "return_diagnostics": return_diagnostics,
        "actor_delta": actor_delta,
        "critic_delta": critic_delta,
        "actor_grad_norm": actor_grad_norm,
        "critic_grad_norm": critic_grad_norm,
        "update_safety": safety_decision,
        "collapse_row": collapse_row,
        "actor_update_safety_row": actor_update_safety_row,
        "actor_update_accumulator_row": actor_update_accumulator_row,
        "logit_trust_region_trace_rows": logit_trust_region_trace_rows,
        "soft_trust_region_trace_rows": soft_trust_region_trace_rows,
        "advantage_abs_mean": float(update_result["advantage"].detach().abs().mean().item()),
        "accepted_update_batch_sample_rows": accepted_update_batch_sample_rows,
        "accepted_update_runtime_trace_row": accepted_update_runtime_trace_row,
        "final_actor_policy_advantage_override_used": bool(
            actor_candidate_result is not None
            and actor_candidate_result.get("policy_advantage_target_override_used", False)
        ),
        "final_actor_policy_advantage_override_present_in_batch": bool(
            actor_batch is not None
            and actor_batch.get("policy_advantage_target_override") is not None
        ),
        "final_actor_policy_advantage_override_vs_native_abs_mean": float(
            (
                actor_candidate_result["raw_actor_advantage_tensor"].detach()
                - actor_candidate_result["native_raw_actor_advantage_tensor"].detach()
            ).abs().mean().item()
            if actor_candidate_result is not None
            and actor_candidate_result.get("policy_advantage_target_override_used", False)
            else 0.0
        ),
        "actor_optimizer_commit_count": int(1 if actor_apply and actor_delta > 0.0 else 0),
        "localized_target_gap_trace_rows": localized_target_gap_trace_rows,
        "localized_module_gap_shapley_rows": localized_module_gap_shapley_rows,
    }


def _run_train_episode(
    *,
    scenario: str,
    candidate_structure_variant: str = "control",
    train_episode: int,
    episode_cycle: int,
    base_seed: int,
    seed: int,
    episode_seed_mode: str,
    episode_metrics_csv: str | None,
    raw_artifact_policy: str = DEFAULT_RAW_ARTIFACT_POLICY,
    preserve_selected_artifacts: bool = False,
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    reference_dims,
    candidate_feature_version: str,
    movement_feature_group: str,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
    neighbor_context_mode: str = NEIGHBOR_CONTEXT_MODE_OFF,
    candidate_scoring_profile: str = DEFAULT_CANDIDATE_SCORING_PROFILE,
    lambda_quality: float = 0.10,
    state_feature_version: str,
    semantic_mask_mode: str,
    static_context_cache: bool,
    lane_metric_snapshot: bool,
    hidden_dim: int,
    critic_hidden_dim: int,
    critic_context_mode: str = DEFAULT_CRITIC_CONTEXT_MODE,
    candidate_context_margin_reference: float | None = None,
    candidate_q_context_scope: str = "legacy_global",
    unicomm_aux_loss_weight: float = 0.0,
    critic_state_scale_profile: str = DEFAULT_CRITIC_STATE_SCALE_PROFILE,
    critic_time_feature_profile: str = DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
    critic_total_feature_profile: str = DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
    critic_total_stop_reference: float | None = None,
    critic_total_wait_reference: float | None = None,
    critic_wait_total_transform: str = DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM,
    critic_wait_total_clip_value: float = DEFAULT_CRITIC_WAIT_TOTAL_CLIP_VALUE,
    critic_wait_total_scale_value: float = DEFAULT_CRITIC_WAIT_TOTAL_SCALE_VALUE,
    sumo_steps_per_decision: int,
    sumo_metric_profile: str = LEGACY_SUMO_METRIC_PROFILE,
    dispatch_policy: str = DISPATCH_POLICY_SUMO_NATIVE_TRANSITION,
    dispatch_min_hold_decisions: int = 0,
    sumo_backend: str = DEFAULT_SUMO_BACKEND,
    learning_rate: float,
    entropy_coef: float,
    value_coef: float,
    train_action_mode: str,
    sampling_temperature: float,
    epsilon_start: float,
    epsilon_end: float,
    epsilon_decay_episodes: int,
    exploration_seed: int | None,
    return_mode: str,
    advantage_policy_transform: str = DEFAULT_ADVANTAGE_POLICY_TRANSFORM,
    critic_target_profile: str = DEFAULT_CRITIC_TARGET_PROFILE,
    standardize_actor_loss_scale: float = 1.0,
    policy_update_mode: str = DEFAULT_POLICY_UPDATE_MODE,
    ppo_clip_coef: float = DEFAULT_PPO_CLIP_COEF,
    ppo_epochs: int = 1,
    enable_logit_delta_trust_region: bool = DEFAULT_LOGIT_DELTA_TRUST_REGION_ENABLED,
    max_logit_delta_mean: float = DEFAULT_MAX_LOGIT_DELTA_MEAN,
    max_top1_changed_rate: float = DEFAULT_MAX_TOP1_CHANGED_RATE,
    trust_region_retry_scales: str | tuple[float, ...] = DEFAULT_TRUST_REGION_RETRY_SCALES,
    enable_soft_logit_trust_region: bool = DEFAULT_SOFT_LOGIT_TRUST_REGION_ENABLED,
    soft_trust_region_mode: str = DEFAULT_SOFT_TRUST_REGION_MODE,
    soft_max_logit_delta_mean: float = DEFAULT_SOFT_MAX_LOGIT_DELTA_MEAN,
    soft_max_top1_changed_rate: float = DEFAULT_SOFT_MAX_TOP1_CHANGED_RATE,
    soft_max_policy_kl_mean: float = DEFAULT_SOFT_MAX_POLICY_KL_MEAN,
    soft_param_interpolation_alphas: str | tuple[float, ...] = DEFAULT_SOFT_PARAM_INTERPOLATION_ALPHAS,
    soft_trust_region_max_skip_rate: float = DEFAULT_SOFT_TRUST_REGION_MAX_SKIP_RATE,
    soft_threshold_profile: str = DEFAULT_SOFT_THRESHOLD_PROFILE,
    soft_trust_region_reference_mode: str = DEFAULT_SOFT_TRUST_REGION_REFERENCE_MODE,
    traffic_aware_acceptance: bool = DEFAULT_TRAFFIC_AWARE_ACCEPTANCE,
    gamma: float,
    n_step: int,
    gae_lambda: float,
    rollout_update_steps: int,
    learning_action_source: str,
    debug_per_decision_update: bool = False,
    enable_decision_eligibility_mask: bool,
    enable_pre_dispatch_legal_mask: bool,
    decision_eligibility_mode: str | None,
    pre_dispatch_legal_mask_mode: str | None,
    enable_update_safety: bool,
    enable_pure_margin_bounded_route: bool = DEFAULT_ENABLE_PURE_MARGIN_BOUNDED_ROUTE,
    candidate_action_q_loss_weight: float = 0.0,
    candidate_advantage_actor_loss_weight: float = 0.0,
    candidate_dynamics_aux_loss_weight: float = 0.0,
    candidate_distill_kl_loss_weight: float = 0.0,
    candidate_distill_temperature: float = 1.0,
    candidate_distill_calibration_mode: str = "none",
    candidate_distill_calibration_min_scale: float = 1.0e-6,
    execution_mismatch_distill_weight: float = 1.0,
    residual_saturation_penalty_weight: float = 0.0,
    residual_saturation_threshold: float = 0.95,
    candidate_quality_rank_loss_weight: float = 0.0,
    candidate_quality_rank_target_profile: str = DEFAULT_CANDIDATE_QUALITY_RANK_TARGET_PROFILE,
    candidate_quality_rank_temperature: float = 0.20,
    candidate_quality_rank_min_spread: float = 0.0,
    candidate_quality_rank_min_pressure: float = 0.0,
    semantic_update_guard_version: str = SEMANTIC_UPDATE_GUARD_VERSION_OFF,
    semantic_update_guard_mode: str = SEMANTIC_UPDATE_GUARD_MODE_OFF,
    actor_update_safety_profile: str = DEFAULT_ACTOR_UPDATE_SAFETY_PROFILE,
    late_margin_soft_start_episode: int,
    late_margin_actor_loss_scale: float,
    late_logit_margin_threshold_multiplier: float,
    min_actor_loss_valid_rate: float,
    max_advantage_std: float,
    max_critic_loss_for_actor_update: float,
    max_top2_logit_margin_mean: float,
    max_return_std: float | None = DEFAULT_MAX_RETURN_STD,
    max_mean_abs_logit_delta: float | None = DEFAULT_MAX_MEAN_ABS_LOGIT_DELTA,
    max_top1_action_change_rate: float | None = DEFAULT_MAX_TOP1_ACTION_CHANGE_RATE,
    actor_grad_clip_norm: float | None = DEFAULT_ACTOR_GRAD_CLIP_NORM,
    critic_grad_clip_norm: float | None = DEFAULT_CRITIC_GRAD_CLIP_NORM,
    skip_actor_update_on_unsafe_rollout: bool,
    critic_update_on_unsafe_rollout: bool,
    enable_actor_update_accumulator: bool = DEFAULT_ENABLE_ACTOR_UPDATE_ACCUMULATOR,
    min_actor_valid_samples_per_update: int = DEFAULT_MIN_ACTOR_VALID_SAMPLES_PER_UPDATE,
    max_actor_accumulated_rollouts: int = DEFAULT_MAX_ACTOR_ACCUMULATED_ROLLOUTS,
    freeze_actor_updates: bool = DEFAULT_FREEZE_ACTOR_UPDATES,
    read_only_event_preflight: bool = False,
    diagnostic_actor_state_dict: dict[str, torch.Tensor] | None = None,
    diagnostic_critic_state_dict: dict[str, torch.Tensor] | None = None,
    enable_collapse_diagnostics: bool = DEFAULT_ENABLE_COLLAPSE_DIAGNOSTICS,
    collapse_diagnostics_csv: str | None = None,
    actor_update_safety_csv: str | None = None,
    actor_update_accumulator_csv: str | None = None,
    logit_trust_region_update_trace_csv: str | None = None,
    soft_trust_region_update_trace_csv: str | None = None,
    action_diagnostics_detail: str,
    enable_reset_audit: bool = DEFAULT_ENABLE_RESET_AUDIT,
    enable_movement_audit: bool = DEFAULT_ENABLE_MOVEMENT_AUDIT,
    enable_action_quality_audit: bool = DEFAULT_ENABLE_ACTION_QUALITY_AUDIT,
    enable_semantic_mapping_audit: bool = DEFAULT_ENABLE_SEMANTIC_MAPPING_AUDIT,
    accepted_update_direction_audit: bool = DEFAULT_ACCEPTED_UPDATE_DIRECTION_AUDIT,
    movement_audit_detail: str = DEFAULT_MOVEMENT_AUDIT_DETAIL,
    semantic_straight_angle_threshold: float = DEFAULT_SEMANTIC_STRAIGHT_ANGLE_THRESHOLD,
    semantic_turn_angle_threshold_min: float = DEFAULT_SEMANTIC_TURN_ANGLE_THRESHOLD_MIN,
    semantic_turn_angle_threshold_max: float = DEFAULT_SEMANTIC_TURN_ANGLE_THRESHOLD_MAX,
    reward_mode: str,
    reward_profile: str = "default",
    reward_scale: float,
    reward_diagnostics_mode: str = DEFAULT_REWARD_DIAGNOSTICS_MODE,
    v50_unicorn_reward_detail_csv: str | None = None,
    diagnostics_accumulator_mode: str = DEFAULT_DIAGNOSTICS_ACCUMULATOR_MODE,
    r2_component_weights: dict[str, Any] | None,
    pressure_component_weights: dict[str, Any] | None,
    determinism_report_dir: str | None = None,
    determinism_run_label: str | None = None,
    determinism_experiment_group: str | None = None,
    determinism_global_seed_trace: dict[str, Any] | None = None,
    determinism_model_init_seed: int | None = None,
    determinism_optimizer_init_seed: int | None = None,
    deterministic_algorithms: bool = False,
    candidate_level_diagnostics_csv: str | None = None,
    candidate_level_diagnostics_max_samples_per_episode: int = 0,
    candidate_level_diagnostics_top_k: int = 3,
    pregate_shadow_diagnostics_dir: str | None = None,
):
    normalized_sumo_metric_profile = normalize_sumo_metric_profile(
        sumo_metric_profile
    )
    _validate_v92_unified_update_route(
        candidate_structure_variant=candidate_structure_variant,
        enable_logit_delta_trust_region=enable_logit_delta_trust_region,
        enable_soft_logit_trust_region=enable_soft_logit_trust_region,
    )
    scenario_config = get_scenario_config(scenario)
    sumo_time_settings = _parse_sumo_time_settings(scenario_config["sumocfg"])
    episode_duration = max(
        1.0,
        float(sumo_time_settings["end"]) - float(sumo_time_settings["begin"]),
    )
    sumo_step_length = float(sumo_time_settings["step_length"])
    candidate_level_diagnostics_path = str(candidate_level_diagnostics_csv) if candidate_level_diagnostics_csv else None
    candidate_level_diag_max_samples = max(0, int(candidate_level_diagnostics_max_samples_per_episode))
    candidate_level_diag_top_k = max(1, int(candidate_level_diagnostics_top_k))
    candidate_level_diag_enabled = bool(candidate_level_diagnostics_path and candidate_level_diag_max_samples > 0)
    v50_unicorn_reward_detail_path = (
        Path(v50_unicorn_reward_detail_csv) if v50_unicorn_reward_detail_csv else None
    )
    v50_unicorn_reward_variant = (
        v50_unicorn_reward_detail_path.parent.name
        if v50_unicorn_reward_detail_path is not None
        else ""
    )
    normalized_candidate_action_q_loss_weight = max(0.0, float(candidate_action_q_loss_weight or 0.0))
    normalized_candidate_advantage_actor_loss_weight = max(0.0, float(candidate_advantage_actor_loss_weight or 0.0))
    normalized_candidate_dynamics_aux_loss_weight = max(0.0, float(candidate_dynamics_aux_loss_weight or 0.0))
    normalized_candidate_distill_kl_loss_weight = max(0.0, float(candidate_distill_kl_loss_weight or 0.0))
    normalized_candidate_distill_temperature = max(1.0e-6, float(candidate_distill_temperature or 1.0))
    normalized_candidate_distill_calibration_mode = str(
        candidate_distill_calibration_mode or "none"
    ).strip().lower()
    if normalized_candidate_distill_calibration_mode not in {"none", "row_center_scale_v1"}:
        raise ValueError(
            "candidate_distill_calibration_mode must be one of: none, row_center_scale_v1."
        )
    normalized_candidate_distill_calibration_min_scale = max(
        1.0e-12,
        float(candidate_distill_calibration_min_scale or 1.0e-6),
    )
    normalized_execution_mismatch_distill_weight = min(1.0, max(0.0, float(execution_mismatch_distill_weight or 0.0)))
    normalized_residual_saturation_penalty_weight = max(
        0.0,
        float(residual_saturation_penalty_weight or 0.0),
    )
    normalized_residual_saturation_threshold = max(
        0.0,
        float(residual_saturation_threshold or 0.0),
    )
    normalized_candidate_quality_rank_loss_weight = max(0.0, float(candidate_quality_rank_loss_weight or 0.0))
    normalized_candidate_quality_rank_target_profile = normalize_candidate_quality_rank_target_profile(
        candidate_quality_rank_target_profile
    )
    normalized_candidate_quality_rank_temperature = max(1.0e-6, float(candidate_quality_rank_temperature or 0.20))
    normalized_candidate_quality_rank_min_spread = max(0.0, float(candidate_quality_rank_min_spread or 0.0))
    normalized_candidate_quality_rank_min_pressure = max(0.0, float(candidate_quality_rank_min_pressure or 0.0))
    candidate_level_estimated_decisions = max(
        1,
        int(math.ceil(float(episode_duration) / max(1.0e-6, float(sumo_steps_per_decision) * float(sumo_step_length)))),
    )
    candidate_level_diag_sample_stride = max(
        1,
        int(math.ceil(candidate_level_estimated_decisions / max(1, candidate_level_diag_max_samples))),
    )
    tripinfo_output = _make_tripinfo_output_path(
        scope="train",
        scenario=scenario,
        seed=seed,
    )
    env = SumoEnv(
        scenario_config["sumocfg"],
        gui=False,
        state_feature_version=state_feature_version,
        sumo_backend=sumo_backend,
    )
    episode_start = time.perf_counter()
    episode_setup_start = time.perf_counter()
    episode_setup_seconds = 0.0
    rollout_loop_seconds = 0.0
    observation_seconds = 0.0
    model_forward_seconds = 0.0
    action_selection_seconds = 0.0
    dispatch_seconds = 0.0
    reward_return_seconds = 0.0
    post_update_accounting_seconds = 0.0
    env_close_seconds = 0.0
    env_seconds = 0.0
    training_update_seconds = 0.0
    metric_parse_seconds = 0.0
    lanearea_output_paths = resolve_sumo_lanearea_output_paths(scenario_config["sumocfg"])
    for lanearea_output_path in lanearea_output_paths:
        if lanearea_output_path.exists():
            try:
                lanearea_output_path.unlink()
            except OSError:
                pass
    env.start(seed=seed, tripinfo_output=str(tripinfo_output))
    baseline_queue_tracker = (
        UnifiedEpisodeMetricTracker()
        if normalized_sumo_metric_profile
        == BASELINE_PORTABLE_SUMO_FOUR_METRIC_PROFILE
        else None
    )
    baseline_queue_lane_ids: tuple[str, ...] = ()
    normalized_movement_feature_group = _normalize_runtime_movement_feature_group(
        candidate_feature_version,
        movement_feature_group,
    )
    normalized_candidate_scoring_profile = validate_candidate_scoring_profile(
        candidate_scoring_profile
    )
    normalized_lambda_quality = float(lambda_quality)
    normalized_critic_context_mode = normalize_critic_context_mode(critic_context_mode)
    normalized_candidate_context_margin_reference = (
        None
        if candidate_context_margin_reference is None
        else float(candidate_context_margin_reference)
    )
    if (
        normalized_candidate_context_margin_reference is not None
        and normalized_candidate_context_margin_reference <= 0.0
    ):
        raise ValueError(
            "candidate_context_margin_reference must be positive when provided, "
            f"got {candidate_context_margin_reference!r}."
        )
    normalized_critic_state_scale_profile = normalize_critic_state_scale_profile(
        critic_state_scale_profile
    )
    normalized_critic_time_feature_profile = normalize_critic_time_feature_profile(
        critic_time_feature_profile
    )
    normalized_critic_total_feature_profile = normalize_critic_total_feature_profile(
        critic_total_feature_profile
    )
    bounded_log_required = (
        normalized_critic_total_feature_profile == CRITIC_TOTAL_FEATURE_PROFILE_BOUNDED_LOG
    )
    normalized_critic_total_stop_reference = normalize_critic_total_reference(
        critic_total_stop_reference,
        field_name="critic_total_stop_reference",
        required=bounded_log_required,
    )
    normalized_critic_total_wait_reference = normalize_critic_total_reference(
        critic_total_wait_reference,
        field_name="critic_total_wait_reference",
        required=bounded_log_required,
    )
    normalized_critic_wait_total_transform = normalize_critic_wait_total_transform(
        critic_wait_total_transform
    )
    normalized_critic_wait_total_clip_value = normalize_critic_wait_total_clip_value(
        critic_wait_total_clip_value
    )
    normalized_critic_wait_total_scale_value = normalize_critic_wait_total_scale_value(
        critic_wait_total_scale_value
    )
    expected_critic_context_dim = critic_context_dim_for_mode(normalized_critic_context_mode)
    generic_movement_feature_enabled = _generic_movement_token_feature_enabled(candidate_feature_version)
    movement_service_age_by_tls: dict[str, dict[str, float]] = {}
    normalized_reward_mode = _normalize_reward_mode(reward_mode)
    normalized_reward_profile = _normalize_reward_profile(reward_profile)
    normalized_reward_scale = _normalize_reward_scale(reward_scale)
    determinism_report_path = Path(determinism_report_dir) if determinism_report_dir else None
    determinism_run_label_value = str(
        determinism_run_label or f"seed{int(base_seed)}_episode{int(train_episode)}"
    )
    determinism_experiment_group_value = str(determinism_experiment_group or "training")
    determinism_model_init_seed_value = int(
        base_seed if determinism_model_init_seed is None else determinism_model_init_seed
    )
    determinism_optimizer_init_seed_value = int(
        determinism_model_init_seed_value
        if determinism_optimizer_init_seed is None
        else determinism_optimizer_init_seed
    )
    if determinism_report_path is not None:
        seed_trace_row = build_seed_trace(
            run_label=determinism_run_label_value,
            experiment_group=determinism_experiment_group_value,
            seed=int(base_seed),
            base_seed=int(base_seed),
            episode=int(train_episode),
            episode_seed=int(seed),
            sumo_seed=int(seed),
            episode_seed_mode=str(episode_seed_mode),
            model_init_seed=int(determinism_model_init_seed_value),
            optimizer_init_seed=int(determinism_optimizer_init_seed_value),
            exploration_seed=(
                int(exploration_seed) if exploration_seed is not None else int(seed)
            ),
            global_seed_trace=determinism_global_seed_trace,
        )
        write_seed_trace_row(
            determinism_report_path / "seed_trace_compact.csv",
            seed_trace_row,
        )
    normalized_reward_diagnostics_mode = _normalize_reward_diagnostics_mode(
        reward_diagnostics_mode
    )
    _normalize_diagnostics_accumulator_mode(diagnostics_accumulator_mode)
    normalized_r2_component_weights = _normalize_r2_component_weights(
        r2_component_weights
    )
    normalized_pressure_component_weights = _normalize_pressure_component_weights(
        pressure_component_weights
    )
    normalized_return_mode = str(return_mode or "gae").strip().lower()
    normalized_advantage_policy_transform = normalize_advantage_policy_transform(
        advantage_policy_transform
    )
    normalized_critic_target_profile = normalize_critic_target_profile(
        critic_target_profile
    )
    normalized_standardize_actor_loss_scale = resolve_standardize_actor_loss_scale(
        normalized_advantage_policy_transform,
        standardize_actor_loss_scale,
    )
    normalized_policy_update_mode = _resolve_v102_policy_update_mode(
        candidate_structure_variant,
        policy_update_mode,
    )
    normalized_ppo_clip_coef = normalize_ppo_clip_coef(ppo_clip_coef)
    normalized_ppo_epochs = max(1, int(ppo_epochs))
    normalized_trust_region_retry_scales_tuple = parse_trust_region_retry_scales(trust_region_retry_scales)
    normalized_trust_region_retry_scales = ",".join(str(float(scale)) for scale in normalized_trust_region_retry_scales_tuple)
    normalized_actor_update_safety_profile = normalize_actor_update_safety_profile(
        actor_update_safety_profile
    )
    normalized_late_margin_soft_start_episode = max(0, int(late_margin_soft_start_episode))
    normalized_late_margin_actor_loss_scale = float(late_margin_actor_loss_scale)
    normalized_late_logit_margin_threshold_multiplier = float(late_logit_margin_threshold_multiplier)
    if normalized_return_mode not in RETURN_MODES:
        raise ValueError(f"Unsupported return_mode={return_mode!r}.")
    rollout_enabled = normalized_return_mode in ROLLOUT_RETURN_MODES
    normalized_rollout_update_steps = max(1, int(rollout_update_steps))
    normalized_learning_action_source = str(
        learning_action_source or DEFAULT_LEARNING_ACTION_SOURCE
    ).strip().lower()
    if normalized_learning_action_source not in LEARNING_ACTION_SOURCES:
        supported = ", ".join(LEARNING_ACTION_SOURCES)
        raise ValueError(
            f"Unsupported learning_action_source={learning_action_source!r}. Supported: {supported}."
        )
    normalized_decision_eligibility_mode = normalize_decision_eligibility_mode(
        decision_eligibility_mode,
        legacy_enable_decision_eligibility_mask=bool(enable_decision_eligibility_mask),
    )
    normalized_pre_dispatch_legal_mask_mode = normalize_pre_dispatch_legal_mask_mode(
        pre_dispatch_legal_mask_mode,
        legacy_enable_pre_dispatch_legal_mask=bool(enable_pre_dispatch_legal_mask),
    )
    normalized_enable_decision_eligibility_mask = normalized_decision_eligibility_mode != DECISION_ELIGIBILITY_MODE_OFF
    normalized_enable_pre_dispatch_legal_mask = normalized_pre_dispatch_legal_mask_mode != PRE_DISPATCH_LEGAL_MASK_MODE_OFF
    if normalized_policy_update_mode == "ppo_clip" and normalized_ppo_epochs != 1:
        raise ValueError(
            "ppo_epochs>1 is not enabled in this guarded runtime yet; "
            "use --ppo-epochs 1 for the v2.2 PPO-clip baseline."
        )
    normalized_action_diagnostics_detail = str(action_diagnostics_detail or DEFAULT_ACTION_DIAGNOSTICS_DETAIL).strip().lower()
    normalized_movement_audit_detail = str(movement_audit_detail or DEFAULT_MOVEMENT_AUDIT_DETAIL).strip().lower()
    if normalized_movement_audit_detail not in MOVEMENT_AUDIT_DETAIL_MODES:
        raise ValueError(f"Unsupported movement_audit_detail={movement_audit_detail!r}.")
    audit_is_enabled = _audit_enabled(
        enable_reset_audit=bool(enable_reset_audit),
        enable_movement_audit=bool(enable_movement_audit),
        enable_action_quality_audit=bool(enable_action_quality_audit),
        enable_semantic_mapping_audit=bool(enable_semantic_mapping_audit),
    )
    audit_dir = AUDIT_OUTPUT_DIR
    if audit_is_enabled:
        _ensure_audit_artifact_headers(audit_dir)
    audit_start = time.perf_counter()
    audit_run_label_value = _audit_run_label(episode_metrics_csv, scenario)
    audit_reset_written = False
    audit_inventory_written = False
    audit_movement_inventory_rows: list[dict[str, Any]] = []
    audit_movement_rows: list[dict[str, Any]] = []
    audit_action_rows: list[dict[str, Any]] = []
    audit_service_tracker = MovementServiceAgeTracker()
    generic_movement_feature_enabled = _generic_movement_token_feature_enabled(candidate_feature_version)
    movement_service_age_by_tls: dict[str, dict[str, float]] = {}
    audit_phase_repeat_by_tls: dict[str, int] = {}
    audit_phase_last_by_tls: dict[str, int] = {}
    audit_phase_switch_recent_by_tls: dict[str, int] = {}
    episode_setup_seconds = time.perf_counter() - episode_setup_start
    baseline_episode_metrics: dict[str, Any] = {}
    episode_traffic_metrics: dict[str, Any] = {}
    try:
        decision_count = 0
        successful_decision_count = 0
        candidate_level_diag_written_count = 0
        transition_count = 0
        dispatch_success_count = 0
        next_observation_valid_count = 0
        logits_nan_count = 0
        logits_inf_count = 0
        values_nan_count = 0
        values_inf_count = 0
        invalid_candidate_sampled_count = 0
        no_valid_candidate_fallback_count = 0
        actor_loss_values = []
        critic_loss_values = []
        critic_loss_raw_values = []
        critic_target_center_values = []
        critic_target_scale_values = []
        critic_target_fallback_count = 0
        critic_target_fallback_reasons_seen: set[str] = set()
        total_loss_values = []
        ppo_ratio_mean_values = []
        ppo_clip_fraction_values = []
        ppo_approx_kl_mean_values = []
        selected_action_value_aux_loss_values = []
        selected_action_value_aux_loss_weight_values = []
        selected_action_value_aux_loss_valid_count_total = 0
        executed_action_advantage_loss_values = []
        executed_action_advantage_loss_weight_values = []
        executed_action_advantage_loss_valid_count_total = 0
        executed_action_advantage_pred_mean_values = []
        executed_action_advantage_pred_std_values = []
        executed_action_advantage_target_mean_values = []
        executed_action_advantage_target_std_values = []
        executed_action_advantage_target_correlation_values = []
        executed_action_advantage_mae_values = []
        selected_candidate_advantage_loss_values = []
        selected_candidate_advantage_loss_weight_values = []
        selected_candidate_advantage_loss_valid_count_total = 0
        selected_candidate_advantage_pred_mean_values = []
        selected_candidate_advantage_pred_std_values = []
        selected_candidate_advantage_target_mean_values = []
        selected_candidate_advantage_target_std_values = []
        selected_candidate_advantage_target_correlation_values = []
        selected_candidate_advantage_mae_values = []
        selected_joint_action_value_loss_values = []
        selected_joint_action_value_loss_weight_values = []
        selected_joint_action_value_loss_valid_count_total = 0
        selected_joint_action_value_pred_mean_values = []
        selected_joint_action_value_pred_std_values = []
        selected_joint_action_value_target_mean_values = []
        selected_joint_action_value_target_std_values = []
        selected_joint_action_value_target_correlation_values = []
        selected_joint_action_value_mae_values = []
        effective_state_value_loss_weight_values = []
        actor_advantage_sources_seen: set[str] = set()
        candidate_action_q_loss_values = []
        candidate_action_q_loss_weight_values = []
        candidate_action_q_loss_valid_count_total = 0
        candidate_action_q_td_abs_mean_values = []
        candidate_action_q_target_std_values = []
        candidate_action_q_target_correlation_values = []
        candidate_action_q_spread_mean_values = []
        candidate_advantage_spread_mean_values = []
        candidate_dynamics_aux_loss_values = []
        candidate_dynamics_aux_loss_weight_values = []
        candidate_dynamics_aux_loss_valid_count_total = 0
        candidate_dynamics_aux_total_loss_ratio_values = []
        candidate_dynamics_gradient_owners_seen: set[str] = set()
        response_head_grad_norm_values = []
        response_head_parameter_delta_abs_sum_values = []
        candidate_dynamics_td_abs_mean_values = []
        candidate_completion_td_abs_mean_values = []
        candidate_completion_target_correlation_values = []
        candidate_completion_spread_mean_values = []
        candidate_dynamics_dim_diagnostic_values = {
            field: [] for field in CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS
        }
        residual_saturation_penalty_loss_values = []
        residual_saturation_penalty_weight_values = []
        residual_saturation_penalty_total_loss_ratio_values = []
        residual_saturation_threshold_values = []
        residual_saturation_rate_values = []
        bounded_residual_abs_mean_values = []
        unicomm_topology_coverage_rate_values = []
        unicomm_context_zero_ratio_values = []
        unicomm_mean_message_coverage_values = []
        unicomm_active_edge_count_values = []
        unicomm_arrival_pred_loss_values = []
        unicomm_aux_loss_weight_values = []
        unicomm_aux_total_loss_ratio_values = []
        unicomm_aux_loss_valid_count_total = 0
        unicomm_graph = None
        unicomm_topology_diagnostics = {}
        unicomm_topology_written = False
        candidate_advantage_actor_loss_values = []
        candidate_advantage_actor_loss_weight_values = []
        candidate_advantage_actor_valid_count_total = 0
        candidate_advantage_policy_prob_on_q_argmax_values = []
        policy_prob_on_advantage_argmax_values = []
        selected_candidate_advantage_percentile_values = []
        candidate_advantage_policy_prob_on_positive_advantage_values = []
        candidate_relative_credit_valid_count_total = 0
        candidate_relative_credit_metric_values = {
            field: []
            for field in V102_RELATIVE_CREDIT_FIELDS
            if field != "candidate_relative_credit_valid_count"
        }
        candidate_distill_kl_loss_values = []
        candidate_distill_kl_loss_weight_values = []
        candidate_distill_valid_count_total = 0
        candidate_distill_effective_weight_mean_values = []
        candidate_distill_teacher_entropy_values = []
        candidate_distill_teacher_scale_mean_values = []
        candidate_distill_teacher_centered_abs_mean_values = []
        candidate_distill_policy_teacher_kl_values = []
        candidate_distill_policy_prob_on_teacher_argmax_values = []
        execution_match_weight_mean_values = []
        selected_candidate_quality_aux_loss_values = []
        selected_candidate_quality_aux_loss_weight_values = []
        selected_candidate_quality_aux_loss_valid_count_total = 0
        selected_candidate_quality_aux_pred_std_values = []
        selected_candidate_quality_aux_target_std_values = []
        candidate_quality_rank_loss_values = []
        candidate_quality_rank_loss_weight_values = []
        candidate_quality_rank_valid_count_total = 0
        candidate_quality_rank_teacher_match_rate_values = []
        candidate_quality_rank_policy_prob_on_teacher_values = []
        candidate_quality_rank_gap_mean_values = []
        candidate_quality_rank_target_sources_seen: set[str] = set()
        global_candidate_q_valid_candidate_count_total = 0
        global_candidate_q_spread_mean_values = []
        reward_values = []
        advantage_values = []
        entropy_sample_values = []
        reward_sample_values = []
        v50_unicorn_reward_sample_rows = []
        advantage_sample_values = []
        value_sample_values = []
        raw_local_wait_delta_sample_values = []
        scaled_local_wait_reward_sample_values = []
        sumo_default_diff_wait_sample_values = []
        epsilon_values = []
        greedy_sample_match_rate_values = []
        sampled_action_entropy_values = []
        greedy_action_entropy_values = []
        top1_action_share_values = []
        top2_logit_margin_mean_values = []
        top2_logit_margin_std_values = []
        valid_candidate_count_mean_values = []
        return_mean_values = []
        return_std_values = []
        return_min_values = []
        return_max_values = []
        bootstrap_value_mean_values = []
        bootstrap_used_rate_values = []
        v93_event_update_rows: list[dict[str, Any]] = []
        advantage_abs_mean_values = []
        raw_actor_advantage_mean_values = []
        raw_actor_advantage_std_values = []
        raw_actor_advantage_abs_mean_values = []
        policy_actor_advantage_mean_values = []
        policy_actor_advantage_std_values = []
        policy_actor_advantage_abs_mean_values = []
        advantage_transform_valid_count_total = 0
        advantage_transform_fallback_count = 0
        advantage_transform_fallback_reasons_seen: set[str] = set()
        rollout_buffer: list[dict[str, Any]] = []
        last_traffic_risk_proxy: dict[str, Any] | None = None
        rollout_update_count = 0
        optimizer_update_count = 0
        rollout_transition_count = 0
        rollout_lengths: list[int] = []
        accepted_update_batch_sample_rows_all: list[dict[str, Any]] = []
        accepted_update_runtime_trace_rows_all: list[dict[str, Any]] = []
        localized_target_gap_trace_rows_all: list[dict[str, Any]] = []
        localized_module_gap_shapley_rows_all: list[dict[str, Any]] = []
        accepted_update_actor_hook_enter_count = 0
        accepted_update_runtime_accepted_count = 0
        accepted_update_runtime_export_call_count = 0
        accepted_update_runtime_export_success = "no"
        accepted_update_runtime_export_failure_reason = "not_called"
        decision_action_trace_rows_all: list[dict[str, Any]] = []
        actor_executed_action_match_rate_values = []
        executed_action_mappable_rate_values = []
        learning_action_fallback_count = 0
        actor_loss_masked_by_unmappable_execution_count = 0
        actor_loss_valid_count_total = 0
        actor_loss_masked_by_ineligible_decision_count = 0
        actor_loss_masked_by_transition_count = 0
        actor_loss_masked_by_min_hold_count = 0
        actor_loss_masked_by_dispatch_safety_count = 0
        actor_loss_masked_total_count = 0
        critic_loss_valid_count_total = 0
        decision_eligible_count = 0
        decision_ineligible_count = 0
        ineligible_reason_min_hold = 0
        ineligible_reason_transition = 0
        ineligible_reason_forced_hold = 0
        ineligible_reason_no_legal_candidate = 0
        legal_candidate_count_mean_values = []
        legal_candidate_count_min_values = []
        legal_candidate_count_max_values = []
        no_legal_candidate_count = 0
        pre_dispatch_mask_applied_count = 0
        candidate_mask_before_legal_count = 0
        candidate_mask_after_legal_count = 0
        actor_action_overridden_count = 0
        actor_loss_masked_by_override_count = 0
        actor_loss_masked_by_safety_guard_count = 0
        critic_only_transition_count = 0
        actor_decision_event_accepted_count = 0
        actor_decision_route_accepted_count = 0
        actor_decision_continuation_excluded_count = 0
        actor_decision_min_hold_excluded_count = 0
        actor_decision_illegal_excluded_count = 0
        actor_decision_dispatch_failure_excluded_count = 0
        actor_decision_override_excluded_count = 0
        actor_eligible_tls_count = 0
        actor_sampled_tls_count = 0
        actor_forward_tls_count = 0
        actor_forward_blocked_tls_count = 0
        actor_blocked_min_green_count = 0
        actor_blocked_transition_count = 0
        actor_blocked_pending_target_count = 0
        rollout_update_safe_values = []
        actor_update_skipped_count = 0
        actor_update_executed_count = 0
        late_margin_soft_active_values = []
        actor_loss_scale_applied_values = []
        standardize_actor_loss_scale_values = []
        actor_loss_before_scale_values = []
        actor_loss_after_scale_values = []
        high_logit_margin_threshold_effective_values = []
        unsafe_policy_shift_threshold_effective_values: set[str] = set()
        actor_update_skip_reason_low_valid_rate = 0
        actor_update_skip_reason_low_valid_count = 0
        actor_update_skip_reason_high_advantage_std = 0
        actor_update_skip_reason_high_return_std = 0
        actor_update_skip_reason_high_critic_loss = 0
        actor_update_skip_reason_high_logit_margin = 0
        actor_update_skip_reason_high_logit_delta = 0
        actor_update_skip_reason_high_action_change = 0
        actor_update_skip_reason_nan_inf = 0
        actor_update_skip_reasons_seen: set[str] = set()
        critic_update_continued_count = 0
        mean_abs_logit_delta_values = []
        mean_abs_value_delta_values = []
        top1_action_change_rate_values = []
        unsafe_policy_shift_count = 0
        actor_accumulated_rollouts_values = []
        actor_accumulated_valid_samples_values = []
        actor_update_from_accumulator_count = 0
        actor_update_low_sample_count = 0
        actor_update_skipped_due_to_zero_valid_samples = 0
        actor_updates_per_episode = 0
        critic_updates_per_episode = 0
        actor_update_accumulator = ActorUpdateAccumulator() if bool(enable_actor_update_accumulator) else None
        action_legality_seconds = 0.0
        dispatch_alignment_diagnostics_seconds = 0.0
        candidate_logits_mean_values = []
        candidate_logits_std_values = []
        candidate_logits_top2_margin_mean_values = []
        candidate_logits_top2_margin_std_values = []
        candidate_mask_valid_ratio_values = []
        raw_top2_margin_values = []
        policy_top2_margin_values = []
        raw_logit_abs_max_values = []
        policy_logit_abs_max_values = []
        ranking_preserved_values = []
        greedy_action_preserved_values = []
        interaction_abs_mean_values = []
        base_vs_corrected_greedy_change_rate_values = []
        conditional_modulation_abs_mean_values = []
        conditional_modulation_max_abs_values = []
        base_vs_conditioned_greedy_change_rate_values = []
        current_candidate_utility_shift_mean_values = []
        condition_scale_abs_mean_values = []
        condition_scale_max_abs_values = []
        relative_utility_contribution_abs_mean_values = []
        relative_utility_contribution_abs_p95_values = []
        base_vs_relative_greedy_change_rate_values = []
        legal_top2_margin_p05_values = []
        candidate_attention_offdiag_mass_values = []
        candidate_fusion_gate_abs_mean_values = []
        base_vs_attention_greedy_change_rate_values = []
        one_hop_top1_change_rate_values = []
        one_hop_base_top2_containment_rate_values = []
        one_hop_coordination_bonus_abs_mean_values = []
        one_hop_coordination_bonus_abs_max_values = []
        one_hop_signal_coverage_mean_values = []
        one_hop_current_acceptance_mean_values = []
        one_hop_intended_acceptance_mean_values = []
        one_hop_context_std_values = []
        one_hop_score_std_values = []
        one_hop_coordination_weight_abs_mean_values = []
        one_hop_coordination_weight_abs_max_values = []
        one_hop_base_top2_margin_mean_values = []
        candidate_scoring_enabled_values = []
        candidate_scoring_available_values = []
        candidate_scoring_ranking_changed_rate_values = []
        candidate_scoring_quality_score_mean_values = []
        candidate_scoring_quality_score_nonzero_count_values = []
        candidate_scoring_selected_current_phase_values = []
        candidate_scoring_selected_served_pressure_values = []
        candidate_scoring_selected_unserved_pressure_values = []
        candidate_scoring_selected_switch_gain_values = []
        critic_context_dim_values = []
        critic_input_dim_values = []
        critic_context_missing_rate_values = []
        critic_context_zero_rate_values = []
        critic_context_nan_count = 0
        critic_context_inf_count = 0
        candidate_set_summary_enabled_values = []
        candidate_set_summary_profile_values = []
        candidate_set_summary_field_name_values = []
        candidate_set_summary_static_field_values = []
        candidate_set_summary_policy_derived_field_values = []
        candidate_set_summary_dim_values = []
        candidate_set_summary_scale_values = {
            field_name: [] for field_name in CANDIDATE_SET_SUMMARY_SCALE_FLOAT_FIELDS
        }
        candidate_set_summary_scale_counts = {
            field_name: 0 for field_name in CANDIDATE_SET_SUMMARY_SCALE_COUNT_FIELDS
        }
        critic_input_scale_values = {
            field_name: [] for field_name in CRITIC_INPUT_SCALE_FLOAT_FIELDS
        }
        critic_input_scale_counts = {
            field_name: 0 for field_name in CRITIC_INPUT_SCALE_COUNT_FIELDS
        }
        actor_input_scale_values = {
            field_name: [] for field_name in ACTOR_INPUT_SCALE_FLOAT_FIELDS
        }
        critic_input_source_stats_by_name: dict[str, dict[str, Any]] = {}
        critic_input_topk_feature_rows: list[dict[str, Any]] = []
        raw_state_stats_rows: list[dict[str, Any]] = []
        raw_state_topk_feature_rows: list[dict[str, Any]] = []
        state_encoder_layer_stats_by_name: dict[str, dict[str, Any]] = {}
        hidden45_raw_contribution_rows: list[dict[str, Any]] = []
        wait_total_scale_stats_rows: list[dict[str, Any]] = []
        pressure_before_sample_values = []
        pressure_after_sample_values = []
        unicorn_in_queue_sample_values = []
        unicorn_out_queue_sample_values = []
        unicorn_total_queue_sample_values = []
        missing_outgoing_lane_count_sample_values = []
        reward_component_samples = {
            field_name: [] for field_name in ALL_REWARD_COMPONENT_FIELDS
        }
        reward_component_availability = {
            field_name: False for field_name in ALL_REWARD_COMPONENT_FIELDS
        }
        reward_component_reasons: dict[str, str] = {}
        wait_before_sample_values = []
        wait_after_sample_values = []
        action_idx_counts: dict[str, int] = {}
        tls_phase_counts: dict[str, int] = {}
        actor_grad_norm_values = []
        critic_grad_norm_values = []
        queue_vehicle_count_values = []
        total_waiting_time_values = []
        vehicle_time_loss_values = []
        actor_parameter_delta_abs_sum = 0.0
        critic_parameter_delta_abs_sum = 0.0
        throughput_vehicle_count = 0
        arrived_vehicle_count = 0
        departed_vehicle_count = 0
        starting_teleport_count = 0
        ending_teleport_count = 0
        collision_vehicle_count = 0
        emergency_brake_vehicle_count = 0
        phase_switch_count = 0
        dispatch_safety_block_count = 0
        direct_green_switch_count = 0
        transition_phase_available_but_skipped_count = 0
        transition_phase_missing_count = 0
        transition_guard_applied_count = 0
        transition_guard_missing_count = 0
        last_selected_phase_by_tls: dict[str, int] = {}
        observed_phase_by_tls: dict[str, int] = {}
        phase_hold_steps_by_tls: dict[str, int] = {}
        dispatch_state_by_tls: dict[str, dict[str, Any]] = {}
        sumo_default_wait_tracker: dict[str, dict[str, float]] = {}
        normalized_movement_feature_group = _normalize_runtime_movement_feature_group(
            candidate_feature_version,
            movement_feature_group,
        )
        generic_movement_feature_enabled = _generic_movement_token_feature_enabled(candidate_feature_version)
        movement_service_age_by_tls: dict[str, dict[str, float]] = {}
        active_recent_feature_enabled = _active_p_recent_activity_enabled(candidate_feature_version)
        recent_activity_by_tls: dict[str, dict[str, int]] = {}
        libsignal_metric_accumulator: LibSignalAuxiliaryMetricAccumulator | None = None
        dims = None
        cached_observation_batch = None
        exploration_generator = None
        reset_hold_runtime_state(actor)
        while env.get_sim_time() < float(sumo_time_settings["end"]):
            iteration_start = time.perf_counter()
            observation_start = time.perf_counter()
            obs, batch = _take_or_reuse_observation_batch(
                cached_observation_batch=cached_observation_batch,
                env=env,
                candidate_feature_version=candidate_feature_version,
                state_feature_version=state_feature_version,
                semantic_mask_mode=semantic_mask_mode,
                dispatch_policy=dispatch_policy,
                static_context_cache=static_context_cache,
                lane_metric_snapshot=lane_metric_snapshot,
                movement_service_age_by_tls=(
                    movement_service_age_by_tls
                    if generic_movement_feature_enabled
                    else None
                ),
                recently_active_movement_ids_by_tls=(
                    _recently_active_movement_ids_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_age_by_tls=(
                    _recent_activity_age_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_window=(
                    ACTIVE_P_RECENT_ACTIVITY_WINDOW
                    if active_recent_feature_enabled
                    else None
                ),
                movement_feature_group=normalized_movement_feature_group,
                movement_token_version=movement_token_version,
                neighbor_context_mode=neighbor_context_mode,
            )
            observation_seconds += time.perf_counter() - observation_start
            cached_observation_batch = None
            observation_runtime = _get_latest_observation_runtime(env)
            dims = batch
            reference_dims = _ensure_reference_dims(batch, reference_dims)
            needs_initial_fingerprint = (
                actor is None
                or critic is None
                or actor_optimizer is None
                or critic_optimizer is None
            )
            actor, critic, actor_optimizer, critic_optimizer = _ensure_shared_models(
                batch=batch,
                actor=actor,
                critic=critic,
                actor_optimizer=actor_optimizer,
                critic_optimizer=critic_optimizer,
                hidden_dim=hidden_dim,
                critic_hidden_dim=critic_hidden_dim,
                learning_rate=learning_rate,
                critic_context_mode=normalized_critic_context_mode,
                model_init_seed=int(determinism_model_init_seed_value),
                optimizer_init_seed=int(determinism_optimizer_init_seed_value),
                deterministic_algorithms=bool(deterministic_algorithms),
            )
            if needs_initial_fingerprint and (
                diagnostic_actor_state_dict is not None
                or diagnostic_critic_state_dict is not None
            ):
                if not bool(read_only_event_preflight):
                    raise RuntimeError(
                        "Diagnostic policy states require read_only_event_preflight."
                    )
                if diagnostic_actor_state_dict is None or diagnostic_critic_state_dict is None:
                    raise RuntimeError(
                        "Both diagnostic Actor and Critic states are required."
                    )
                actor.load_state_dict(diagnostic_actor_state_dict, strict=True)
                critic.load_state_dict(diagnostic_critic_state_dict, strict=True)
            if needs_initial_fingerprint and determinism_report_path is not None:
                model_row = build_model_init_fingerprint_row(
                    run_label=determinism_run_label_value,
                    seed=int(determinism_model_init_seed_value),
                    actor=actor,
                    critic=critic,
                )
                optimizer_row = build_optimizer_init_fingerprint_row(
                    run_label=determinism_run_label_value,
                    seed=int(determinism_optimizer_init_seed_value),
                    actor_optimizer=actor_optimizer,
                    critic_optimizer=critic_optimizer,
                )
                write_model_init_fingerprint_row(
                    determinism_report_path / "model_init_fingerprint.csv",
                    model_row,
                )
                write_optimizer_init_fingerprint_row(
                    determinism_report_path / "optimizer_init_fingerprint.csv",
                    optimizer_row,
                )
            if expected_critic_context_dim > 0 and int(getattr(critic, "critic_context_dim", -1)) != int(expected_critic_context_dim):
                raise ValueError(
                    "critic_context_mode requires a critic with matching critic_context_dim; "
                    f"mode={normalized_critic_context_mode}, expected_dim={expected_critic_context_dim}."
                )
            t = _batch_to_tensors(batch)
            actor_input_stats = _tensor_scale_probe_stats("actor_input", t["cand_feat"])
            for field_name in ACTOR_INPUT_SCALE_FLOAT_FIELDS:
                actor_input_scale_values[field_name].append(
                    float(actor_input_stats.get(field_name, 0.0))
                )
            agent_mask = torch.ones(int(batch["N"]), dtype=torch.bool)
            logits = torch.zeros(tuple(t["cand_mask"].shape), dtype=torch.float32, device=t["cand_mask"].device)
            critic_result = None
            values = None
            selected_action_values = None
            selected_action_value_aux_loss_weight = 0.0
            executed_action_advantages = None
            executed_action_advantage_loss_weight = 0.0
            selected_candidate_advantages = None
            selected_candidate_advantage_loss_mask = torch.zeros(
                int(batch["N"]), dtype=torch.bool
            )
            selected_candidate_advantage_loss_weight = 0.0
            selected_joint_action_values = None
            selected_joint_action_value_loss_weight = 0.0
            candidate_advantage_spread_mean = 0.0
            policy_advantage_source = "state_value_residual"
            critic_context = None
            critic_context_diagnostics = {}
            tls_ids = [str(o["tls_id"]) for o in obs]
            if baseline_queue_tracker is not None and not baseline_queue_lane_ids:
                baseline_queue_lane_ids = controlled_incoming_lane_ids(traci, tls_ids)
            legal_phase_ids_by_tls = {
                str(o["tls_id"]): [
                    int(v) for v in np.asarray(o["candidate_phase_ids"], dtype=np.int32)
                ]
                for o in obs
            }
            phase_hold_state = refresh_phase_hold_state_from_observations(
                observations=obs,
                previous_phase_by_tls=observed_phase_by_tls,
                previous_hold_steps_by_tls=phase_hold_steps_by_tls,
            )
            current_phase_by_tls = phase_hold_state["current_phase_by_tls"]
            observed_phase_by_tls = phase_hold_state["observed_phase_by_tls"]
            phase_hold_steps_by_tls = phase_hold_state["phase_hold_steps_by_tls"]
            phase_states_by_tls = {
                str(o["tls_id"]): dict(o.get("phase_states_by_id", {}))
                for o in obs
            }
            phase_min_durations_by_tls = {
                str(o["tls_id"]): dict(o.get("phase_min_durations_by_id", {}))
                for o in obs
            }
            phase_next_by_tls = {
                str(o["tls_id"]): dict(o.get("phase_next_by_id", {}))
                for o in obs
            }
            action_legality_start = time.perf_counter()
            action_legality = build_action_legality_masks(
                tls_ids=tls_ids,
                candidate_phase_ids=t["candidate_phase_ids"],
                cand_mask=t["cand_mask"],
                current_phase_by_tls=current_phase_by_tls,
                phase_hold_steps_by_tls=phase_hold_steps_by_tls,
                phase_states_by_tls=phase_states_by_tls,
                min_hold_decisions=int(dispatch_min_hold_decisions),
                enable_decision_eligibility_mask=bool(enable_decision_eligibility_mask),
                enable_pre_dispatch_legal_mask=bool(enable_pre_dispatch_legal_mask),
                decision_eligibility_mode=normalized_decision_eligibility_mode,
                pre_dispatch_legal_mask_mode=normalized_pre_dispatch_legal_mask_mode,
            )
            action_legality_seconds += time.perf_counter() - action_legality_start
            decision_eligible_mask = action_legality["decision_eligible_mask"].to(
                device=logits.device,
                dtype=torch.bool,
            )
            action_selection_mask = action_legality["action_selection_mask"].to(
                device=logits.device,
                dtype=torch.bool,
            )
            if dispatch_policy == DISPATCH_POLICY_SUMO_NATIVE_TRANSITION:
                action_selection_mask, _native_transition_selection_diagnostics = (
                    build_native_transition_action_selection_mask(
                        tls_ids=tls_ids,
                        candidate_phase_ids=t["candidate_phase_ids"],
                        cand_mask=action_selection_mask,
                        dispatch_state_by_tls=dispatch_state_by_tls,
                    )
                )
                action_selection_mask = action_selection_mask.to(
                    device=logits.device,
                    dtype=torch.bool,
                )
            legality_diagnostics = dict(action_legality["diagnostics"])
            decision_eligible_count += int(
                legality_diagnostics.get("decision_eligible_count", 0)
            )
            decision_ineligible_count += int(
                legality_diagnostics.get("decision_ineligible_count", 0)
            )
            ineligible_reason_min_hold += int(
                legality_diagnostics.get("ineligible_reason_min_hold", 0)
            )
            ineligible_reason_transition += int(
                legality_diagnostics.get("ineligible_reason_transition", 0)
            )
            ineligible_reason_forced_hold += int(
                legality_diagnostics.get("ineligible_reason_forced_hold", 0)
            )
            ineligible_reason_no_legal_candidate += int(
                legality_diagnostics.get("ineligible_reason_no_legal_candidate", 0)
            )
            legal_candidate_count_mean_values.append(
                float(legality_diagnostics.get("legal_candidate_count_mean", 0.0))
            )
            legal_candidate_count_min_values.append(
                float(legality_diagnostics.get("legal_candidate_count_min", 0.0))
            )
            legal_candidate_count_max_values.append(
                float(legality_diagnostics.get("legal_candidate_count_max", 0.0))
            )
            no_legal_candidate_count += int(
                legality_diagnostics.get("no_legal_candidate_count", 0)
            )
            pre_dispatch_mask_applied_count += int(
                legality_diagnostics.get("pre_dispatch_mask_applied_count", 0)
            )
            candidate_mask_before_legal_count += int(
                legality_diagnostics.get("candidate_mask_before_legal_count", 0)
            )
            candidate_mask_after_legal_count += int(
                legality_diagnostics.get("candidate_mask_after_legal_count", 0)
            )
            lane_ids = list(observation_runtime.get("lane_ids", [])) or _collect_controlled_lane_ids(
                tls_ids
            )
            tls_static_contexts = dict(observation_runtime.get("tls_static_contexts", {}))
            tls_adjacency_mask = None
            tls_adjacency_diagnostics: dict[str, Any] = {}
            if bool(
                getattr(critic, "requires_tls_adjacency_context", False)
            ):
                adjacency_result = build_controlled_tls_adjacency(
                    tls_ids=tls_ids,
                    tls_static_contexts=tls_static_contexts,
                    device=t["cand_mask"].device,
                )
                tls_adjacency_mask = adjacency_result.adjacency_mask
                tls_adjacency_diagnostics = dict(
                    adjacency_result.diagnostics
                )
            lane_metric_snapshot_before = dict(
                observation_runtime.get("lane_metric_snapshot", {})
            )
            if (
                normalized_critic_context_mode == CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1
                and unicomm_graph is None
            ):
                unicomm_graph, unicomm_topology_diagnostics = build_directed_comm_graph_from_static_contexts(
                    tls_ids=tls_ids,
                    tls_static_contexts=tls_static_contexts,
                )
                if episode_metrics_csv and not unicomm_topology_written:
                    topology_path = Path(episode_metrics_csv).resolve().parent / "v53_unicomm_topology_audit.csv"
                    topology_rows = [
                        {
                            "experiment_label": Path(episode_metrics_csv).resolve().parent.name,
                            "scenario": str(scenario),
                            **dict(row),
                        }
                        for row in getattr(unicomm_graph, "topology_audit_rows", [])
                    ]
                    append_csv_rows(
                        topology_path,
                        [
                            "experiment_label",
                            "scenario",
                            "edge_id",
                            "sender_tls_id",
                            "receiver_tls_id",
                            "sender_movement_indices",
                            "receiver_lane_ids",
                            "edge_lane_count",
                            "matched_movement_count",
                            "unmatched_movement_count",
                            "coverage_status",
                        ],
                        topology_rows,
                    )
                    unicomm_topology_written = True
            action_selection_start = time.perf_counter()
            actor_eligibility_mask = torch.ones_like(decision_eligible_mask, dtype=torch.bool)
            actor_eligibility_diagnostics = {
                "actor_eligible_tls_count": int(actor_eligibility_mask.sum().item()),
                "actor_sampled_tls_count": int(actor_eligibility_mask.sum().item()),
                "actor_blocked_min_green_count": 0,
                "actor_blocked_transition_count": 0,
                "actor_blocked_pending_target_count": 0,
            }
            if dispatch_policy == DISPATCH_POLICY_SUMO_NATIVE_TRANSITION:
                actor_eligibility_mask, actor_eligibility_diagnostics = (
                    build_native_transition_actor_eligibility_mask(
                        tls_ids=tls_ids,
                        current_phase_by_tls=current_phase_by_tls,
                        phase_states_by_tls=phase_states_by_tls,
                        phase_min_durations_by_tls=phase_min_durations_by_tls,
                        dispatch_state_by_tls=dispatch_state_by_tls,
                        current_sim_time=float(env.get_sim_time()),
                    )
                )
                actor_eligibility_mask = actor_eligibility_mask.to(
                    device=logits.device,
                    dtype=torch.bool,
                )
            actor_eligible_tls_count += int(
                actor_eligibility_diagnostics.get("actor_eligible_tls_count", 0)
            )
            actor_sampled_tls_count += int(
                actor_eligibility_diagnostics.get("actor_sampled_tls_count", 0)
            )
            actor_blocked_min_green_count += int(
                actor_eligibility_diagnostics.get("actor_blocked_min_green_count", 0)
            )
            actor_blocked_transition_count += int(
                actor_eligibility_diagnostics.get("actor_blocked_transition_count", 0)
            )
            actor_blocked_pending_target_count += int(
                actor_eligibility_diagnostics.get("actor_blocked_pending_target_count", 0)
            )
            neighbor_global_context = None
            neighbor_global_context_diagnostics: dict[str, Any] = {}
            if normalized_critic_context_mode not in (CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT, CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1):
                neighbor_global_context, neighbor_global_context_diagnostics = (
                    _build_neighbor_global_context_for_critic(
                        critic_context_mode=normalized_critic_context_mode,
                        observations=obs,
                        tls_ids=tls_ids,
                        tls_static_contexts=tls_static_contexts,
                        lane_metric_snapshot=lane_metric_snapshot_before,
                        device=t["cand_feat"].device,
                    )
                )
                if int(getattr(actor, "actor_context_dim", 0) or 0) > 0:
                    t["actor_context"] = neighbor_global_context.detach()
            model_forward_start = time.perf_counter()
            logits, actor_forward_diagnostics, actor_forward_outputs = forward_actor_for_eligible_tls(actor, t, actor_eligibility_mask, return_outputs=True)
            raw_top2_margin_values.append(float(actor_forward_diagnostics.get("raw_top2_margin", 0.0)))
            policy_top2_margin_values.append(float(actor_forward_diagnostics.get("policy_top2_margin", 0.0)))
            raw_logit_abs_max_values.append(float(actor_forward_diagnostics.get("raw_logit_abs_max", 0.0)))
            policy_logit_abs_max_values.append(float(actor_forward_diagnostics.get("policy_logit_abs_max", 0.0)))
            ranking_preserved_values.append(1.0 if bool(actor_forward_diagnostics.get("ranking_preserved", True)) else 0.0)
            greedy_action_preserved_values.append(1.0 if bool(actor_forward_diagnostics.get("greedy_action_preserved", True)) else 0.0)
            interaction_abs_mean_values.append(float(actor_forward_diagnostics.get("interaction_abs_mean", 0.0)))
            base_vs_corrected_greedy_change_rate_values.append(float(actor_forward_diagnostics.get("base_vs_corrected_greedy_change_rate", 0.0)))
            conditional_modulation_abs_mean_values.append(
                float(actor_forward_diagnostics.get("conditional_modulation_abs_mean", 0.0))
            )
            conditional_modulation_max_abs_values.append(
                float(actor_forward_diagnostics.get("conditional_modulation_max_abs", 0.0))
            )
            base_vs_conditioned_greedy_change_rate_values.append(
                float(actor_forward_diagnostics.get("base_vs_conditioned_greedy_change_rate", 0.0))
            )
            current_candidate_utility_shift_mean_values.append(
                float(actor_forward_diagnostics.get("current_candidate_utility_shift_mean", 0.0))
            )
            condition_scale_abs_mean_values.append(
                float(actor_forward_diagnostics.get("condition_scale_abs_mean", 0.0))
            )
            condition_scale_max_abs_values.append(
                float(actor_forward_diagnostics.get("condition_scale_max_abs", 0.0))
            )
            one_hop_top1_change_rate_values.append(float(actor_forward_diagnostics.get("one_hop_top1_change_rate", 0.0)))
            one_hop_base_top2_containment_rate_values.append(float(actor_forward_diagnostics.get("one_hop_base_top2_containment_rate", 0.0)))
            one_hop_coordination_bonus_abs_mean_values.append(float(actor_forward_diagnostics.get("one_hop_coordination_bonus_abs_mean", 0.0)))
            one_hop_coordination_bonus_abs_max_values.append(float(actor_forward_diagnostics.get("one_hop_coordination_bonus_abs_max", 0.0)))
            one_hop_signal_coverage_mean_values.append(float(actor_forward_diagnostics.get("one_hop_signal_coverage_mean", 0.0)))
            one_hop_current_acceptance_mean_values.append(float(actor_forward_diagnostics.get("one_hop_current_acceptance_mean", 0.0)))
            one_hop_intended_acceptance_mean_values.append(float(actor_forward_diagnostics.get("one_hop_intended_acceptance_mean", 0.0)))
            one_hop_context_std_values.append(float(actor_forward_diagnostics.get("one_hop_context_std", 0.0)))
            one_hop_score_std_values.append(float(actor_forward_diagnostics.get("one_hop_score_std", 0.0)))
            one_hop_coordination_weight_abs_mean_values.append(float(actor_forward_diagnostics.get("one_hop_coordination_weight_abs_mean", 0.0)))
            one_hop_coordination_weight_abs_max_values.append(float(actor_forward_diagnostics.get("one_hop_coordination_weight_abs_max", 0.0)))
            one_hop_base_top2_margin_mean_values.append(float(actor_forward_diagnostics.get("one_hop_base_top2_margin_mean", 0.0)))
            if (
                resolve_v105_training_semantics(candidate_structure_variant) is None
                and resolve_v99_training_semantics(candidate_structure_variant)
                is not None
            ):
                relative_utility_contribution_abs_mean_values.append(
                    float(
                        actor_forward_diagnostics.get(
                            "relative_utility_contribution_abs_mean", 0.0
                        )
                    )
                )
                relative_utility_contribution_abs_p95_values.append(
                    float(
                        actor_forward_diagnostics.get(
                            "relative_utility_contribution_abs_p95", 0.0
                        )
                    )
                )
                base_vs_relative_greedy_change_rate_values.append(
                    float(
                        actor_forward_diagnostics.get(
                            "base_vs_relative_greedy_change_rate", 0.0
                        )
                    )
                )
                legal_top2_margin_p05_values.append(
                    float(
                        actor_forward_diagnostics.get(
                            "legal_top2_margin_p05", 0.0
                        )
                    )
                )
            if (
                resolve_v105_training_semantics(candidate_structure_variant) is None
                and resolve_v100_training_semantics(candidate_structure_variant)
                is not None
            ):
                candidate_attention_offdiag_mass_values.append(
                    float(
                        actor_forward_diagnostics.get(
                            "candidate_attention_offdiag_mass_mean", 0.0
                        )
                    )
                )
                candidate_fusion_gate_abs_mean_values.append(
                    float(
                        actor_forward_diagnostics.get(
                            "candidate_fusion_gate_abs_mean", 0.0
                        )
                    )
                )
                base_vs_attention_greedy_change_rate_values.append(
                    float(
                        actor_forward_diagnostics.get(
                            "base_vs_attention_greedy_change_rate", 0.0
                        )
                    )
                )
            actor_forward_tls_count += int(actor_forward_diagnostics.get("actor_forward_tls_count", 0))
            actor_forward_blocked_tls_count += int(actor_forward_diagnostics.get("actor_forward_blocked_tls_count", 0))
            behavior_policy_probabilities = None
            if bool(
                getattr(
                    critic,
                    "requires_behavior_policy_probabilities",
                    False,
                )
            ):
                if str(train_action_mode).strip().lower() != "categorical":
                    raise ValueError(
                        "Behavior-baseline critics require train_action_mode='categorical' so their "
                        "behavior baseline matches rollout sampling."
                    )
                if abs(float(normalized_lambda_quality)) > 1.0e-12:
                    raise ValueError(
                        "Behavior-baseline critics require lambda_quality=0.0; an external scoring "
                        "adapter would change the rollout policy baseline."
                    )
                behavior_policy_probabilities = (
                    _build_detached_behavior_policy_probabilities(
                        logits=logits,
                        candidate_mask=action_selection_mask,
                        temperature=float(sampling_temperature),
                    )
                )
            if normalized_critic_context_mode not in (CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT, CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1):
                critic_context, critic_context_diagnostics = build_critic_candidate_context(
                    mode=normalized_critic_context_mode,
                    cand_feat=t["cand_feat"],
                    cand_mask=t["cand_mask"],
                    candidate_logits=logits.detach(),
                    candidate_context_margin_reference=normalized_candidate_context_margin_reference,
                    neighbor_global_context=neighbor_global_context,
                )
                critic_context_diagnostics.update(neighbor_global_context_diagnostics)
                critic_kwargs = {
                    "state_feat": t["state_feat"],
                    "movement_tokens": t["movement_tokens"],
                    "movement_token_mask": t["movement_token_mask"],
                    "cand_feat": t["cand_feat"],
                    "cand_mask": t["cand_mask"],
                    "agent_mask": agent_mask,
                    "critic_state_scale_profile": normalized_critic_state_scale_profile,
                    "critic_time_feature_profile": normalized_critic_time_feature_profile,
                    "critic_total_feature_profile": normalized_critic_total_feature_profile,
                    "critic_total_stop_reference": normalized_critic_total_stop_reference,
                    "critic_total_wait_reference": normalized_critic_total_wait_reference,
                    "current_sim_time": float(env.get_sim_time()),
                    "episode_begin_time": float(sumo_time_settings["begin"]),
                    "episode_end_time": float(sumo_time_settings["end"]),
                    "critic_wait_total_transform": normalized_critic_wait_total_transform,
                    "critic_wait_total_clip_value": normalized_critic_wait_total_clip_value,
                    "critic_wait_total_scale_value": normalized_critic_wait_total_scale_value,
                }
                critic_kwargs = _attach_optional_candidate_downstream_movement_mask(
                    critic_kwargs=critic_kwargs,
                    tensors=t,
                )
                critic_kwargs = _attach_actor_candidate_context_if_required(
                    critic=critic,
                    critic_kwargs=critic_kwargs,
                    actor_forward_outputs=actor_forward_outputs,
                )
                critic_kwargs["diagnostics_detail"] = normalized_action_diagnostics_detail
                if expected_critic_context_dim > 0:
                    critic_kwargs["critic_context"] = critic_context
                if bool(
                    getattr(
                        critic,
                        "requires_candidate_advantage_context",
                        False,
                    )
                ):
                    critic_kwargs = _build_candidate_advantage_critic_kwargs(
                        critic_kwargs=critic_kwargs,
                        candidate_movement_mask=t[
                            "candidate_movement_mask"
                        ],
                        candidate_movement_relation=t[
                            "candidate_movement_relation"
                        ],
                        behavior_policy_probabilities=(
                            behavior_policy_probabilities
                        ),
                        tls_adjacency_mask=tls_adjacency_mask,
                    )
                critic_result = _call_critic_with_supported_kwargs(critic, **critic_kwargs)
                values = critic_result["values"]
            model_forward_seconds += time.perf_counter() - model_forward_start
            candidate_quality_features, candidate_quality_tensor_diagnostics = (
                build_candidate_quality_feature_tensors_if_needed(
                    observations=obs,
                    lane_metric_snapshot=lane_metric_snapshot_before,
                    tls_ids=tls_ids,
                    logits=logits,
                    candidate_scoring_profile=normalized_candidate_scoring_profile,
                    lambda_quality=normalized_lambda_quality,
                    shadow_feature_builder=_build_release_blockage_shadow_features_by_tls,

                    candidate_scalar_features=t.get("cand_feat"),

                    candidate_scalar_feature_names=(

                        list(obs[0].get("feature_schema", [])) if obs else []

                    ),
                )
            )
            adapter_result = apply_candidate_scoring_adapter(
                logits=logits.detach(),
                cand_mask=action_selection_mask,
                candidate_scoring_profile=normalized_candidate_scoring_profile,
                lambda_quality=normalized_lambda_quality,
                candidate_quality_features=candidate_quality_features,
            )
            policy_logits = adapter_result.adjusted_logits
            adapter_diagnostics = dict(adapter_result.diagnostics)
            adapter_diagnostics.update(candidate_quality_tensor_diagnostics)
            candidate_scoring_enabled_values.append(
                1.0 if bool(adapter_diagnostics.get("candidate_scoring_enabled", False)) else 0.0
            )
            candidate_scoring_available_values.append(
                1.0
                if str(adapter_diagnostics.get("candidate_scoring_available", "")).lower() == "yes"
                else 0.0
            )
            for metric_name, metric_values in (
                ("ranking_changed_rate", candidate_scoring_ranking_changed_rate_values),
                ("quality_score_mean", candidate_scoring_quality_score_mean_values),
                ("quality_score_nonzero_count", candidate_scoring_quality_score_nonzero_count_values),
                ("adapter_selected_current_phase_mean", candidate_scoring_selected_current_phase_values),
                ("adapter_selected_served_pressure_mean", candidate_scoring_selected_served_pressure_values),
                ("adapter_selected_unserved_pressure_mean", candidate_scoring_selected_unserved_pressure_values),
                ("adapter_selected_switch_pressure_gain_mean", candidate_scoring_selected_switch_gain_values),
            ):
                try:
                    metric_value = float(adapter_diagnostics.get(metric_name, 0.0))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(metric_value):
                    metric_values.append(metric_value)
            (
                hold_actor_eligibility_mask,
                hold_fallback_action_idx,
                hold_forced_mask,
            ) = apply_hold_commitment(
                actor,
                tls_ids,
                t["candidate_phase_ids"],
                action_selection_mask,
                actor_eligibility_mask,
                action_legality["hold_action_idx"].to(logits.device),
                current_phase_by_tls=current_phase_by_tls,
                phase_states_by_tls=phase_states_by_tls,
                dispatch_state_by_tls=dispatch_state_by_tls,
            )
            episode_epsilon = epsilon_for_episode(
                int(train_episode),
                epsilon_start=float(epsilon_start),
                epsilon_end=float(epsilon_end),
                epsilon_decay_episodes=int(epsilon_decay_episodes),
            )
            if exploration_generator is None:
                exploration_generator = torch.Generator(device=logits.device)
                exploration_generator.manual_seed(
                    int(exploration_seed if exploration_seed is not None else seed)
                    + int(train_episode)
                )
            if dispatch_policy == DISPATCH_POLICY_SUMO_NATIVE_TRANSITION:
                (
                    action_idx,
                    _greedy_action_idx,
                    _sampled_action_log_prob,
                    _sampled_action_entropy,
                    _greedy_match_mask,
                    action_selection_diagnostics,
                ) = select_candidate_actions_with_actor_eligibility(
                    policy_logits.detach(),
                    action_selection_mask,
                    actor_eligible_mask=hold_actor_eligibility_mask,
                    fallback_action_idx=hold_fallback_action_idx,
                    mode=train_action_mode,
                    temperature=float(sampling_temperature),
                    epsilon=float(episode_epsilon),
                    generator=exploration_generator,
                )
            else:
                (
                    action_idx,
                    _greedy_action_idx,
                    _sampled_action_log_prob,
                    _sampled_action_entropy,
                    _greedy_match_mask,
                    action_selection_diagnostics,
                ) = select_candidate_actions(
                    policy_logits.detach(),
                    action_selection_mask,
                    mode=train_action_mode,
                    temperature=float(sampling_temperature),
                    epsilon=float(episode_epsilon),
                    generator=exploration_generator,
                )
            candidate_logit_diagnostics = compute_candidate_logit_diagnostics(
                logits=policy_logits.detach(),
                cand_mask=t["cand_mask"],
            )
            phase_id = t["candidate_phase_ids"].gather(1, action_idx[:, None]).squeeze(1)
            hold_sample = sample_hold_actions(
                actor_forward_outputs,
                action_idx,
                hold_actor_eligibility_mask & ~hold_forced_mask,
                mode=train_action_mode,
                temperature=float(sampling_temperature),
                generator=exploration_generator,
            )
            action_selection_seconds += time.perf_counter() - action_selection_start
            candidate_level_traffic_proxy: dict[str, Any] | None = None
            if (
                candidate_level_diag_enabled
                and candidate_level_diag_written_count < candidate_level_diag_max_samples
                and int(decision_count) % int(candidate_level_diag_sample_stride) == 0
            ):
                candidate_level_rows = build_candidate_decision_sample_rows(
                    run_id=determinism_run_label_value,
                    transform=normalized_advantage_policy_transform,
                    seed=int(base_seed),
                    episode=int(train_episode),
                    decision_step=int(decision_count),
                    tls_ids=tls_ids,
                    logits=logits.detach(),
                    cand_mask=t["cand_mask"],
                    action_idx=action_idx.detach(),
                    greedy_action_idx=_greedy_action_idx.detach(),
                    greedy_match_mask=_greedy_match_mask.detach(),
                    candidate_phase_ids=t["candidate_phase_ids"],
                    candidate_movement_mask=t.get("candidate_movement_mask"),
                    movement_token_mask=t.get("movement_token_mask"),
                    cand_feat=t.get("cand_feat"),
                    candidate_feature_names=(
                        list(obs[0].get("feature_schema", [])) if obs else []
                    ),
                    movement_tokens=t.get("movement_tokens"),
                    movement_token_field_names=(
                        list(obs[0].get("movement_token_field_names", [])) if obs else []
                    ),
                    candidate_movement_context=t.get("candidate_movement_context"),
                    candidate_movement_context_field_names=list(
                        batch.get("candidate_movement_context_field_names", []) or []
                    ),
                    selected_sumo_phase_ids=phase_id.detach(),
                    movement_stats_by_tls=_build_candidate_level_movement_stats_by_tls(
                        tls_ids=tls_ids,
                        tls_static_contexts=tls_static_contexts,
                        lane_metric_snapshot=lane_metric_snapshot_before,
                        movement_service_age_by_tls=movement_service_age_by_tls,
                    ),
                    candidate_quality_features_by_tls=(
                        _build_release_blockage_shadow_features_by_tls(
                            observations=obs,
                            lane_metric_snapshot=lane_metric_snapshot_before,
                            candidate_feature_version=candidate_feature_version,
                        )
                    ),
                    candidate_phase_debug_by_tls=_build_candidate_phase_debug_by_tls(obs),
                    actor_internal_tensors=actor_forward_outputs,
                    max_samples_per_episode=max(
                        0,
                        int(candidate_level_diag_max_samples) - int(candidate_level_diag_written_count),
                    ),
                    top_k=int(candidate_level_diag_top_k),
                )
                candidate_level_traffic_proxy = _summarize_candidate_level_traffic_proxy(candidate_level_rows)
                append_candidate_decision_sample_rows(candidate_level_diagnostics_path, candidate_level_rows)
                candidate_level_diag_written_count += int(len(candidate_level_rows))
            if audit_is_enabled:
                if bool(enable_reset_audit) and not audit_reset_written:
                    _write_reset_audit_rows(
                        audit_dir=audit_dir,
                        scenario_config=scenario_config,
                        train_episode=int(train_episode),
                        base_seed=int(base_seed),
                        seed=int(seed),
                        episode_seed_mode=str(episode_seed_mode),
                        obs=obs,
                        phase_states_by_tls=phase_states_by_tls,
                        current_phase_by_tls=current_phase_by_tls,
                        dispatch_state_reset=True,
                        movement_service_age_reset=not audit_service_tracker.age_decisions,
                    )
                    audit_reset_written = True
                if not audit_inventory_written and (
                    bool(enable_movement_audit)
                    or bool(enable_action_quality_audit)
                    or bool(enable_semantic_mapping_audit)
                ):
                    audit_movement_inventory_rows = _write_inventory_and_semantic_audit(
                        audit_dir=audit_dir,
                        tls_ids=tls_ids,
                        tls_static_contexts=tls_static_contexts,
                        phase_states_by_tls=phase_states_by_tls,
                        enable_movement_audit=bool(enable_movement_audit),
                        enable_semantic_mapping_audit=bool(enable_semantic_mapping_audit),
                        semantic_straight_angle_threshold=float(semantic_straight_angle_threshold),
                        semantic_turn_angle_threshold_min=float(semantic_turn_angle_threshold_min),
                        semantic_turn_angle_threshold_max=float(semantic_turn_angle_threshold_max),
                    )
                    audit_inventory_written = True
            libsignal_metric_accumulator = _observe_libsignal_lane_snapshot(
                libsignal_metric_accumulator,
                tls_static_contexts=tls_static_contexts,
                lane_metric_snapshot=lane_metric_snapshot_before,
            )
            for tls_index, tls_id in enumerate(tls_ids):
                selected_phase_id = int(phase_id[tls_index])
                previous_phase_id = last_selected_phase_by_tls.get(tls_id)
                if previous_phase_id is not None and previous_phase_id != selected_phase_id:
                    phase_switch_count += 1
                last_selected_phase_by_tls[tls_id] = selected_phase_id
            wait_before_by_tls = {
                str(o["tls_id"]): compute_local_wait_norm(o) for o in obs
            }
            reward_runtime_requirements = get_reward_runtime_requirements(
                reward_mode=normalized_reward_mode,
                reward_diagnostics_mode=normalized_reward_diagnostics_mode,
            )
            sumo_default_before_snapshot = None
            if reward_runtime_requirements["needs_sumo_default"]:
                sumo_default_before_snapshot = _compute_sumo_default_wait_snapshot(
                    tls_ids=tls_ids,
                    vehicle_wait_tracker=sumo_default_wait_tracker,
                )
                if not sumo_default_before_snapshot.get("available", False):
                    raise RuntimeError(
                        "Unable to compute SUMO default diff wait before-step snapshot: "
                        + str(sumo_default_before_snapshot.get("reason", "unknown"))
                    )
            pressure_before_by_tls = {}
            if reward_runtime_requirements["needs_pressure"]:
                pressure_before_by_tls = {
                    str(tls_id): (
                        _build_tls_pressure_snapshot_from_parts(
                            tls_id=str(tls_id),
                            controlled_lanes=list(
                                tls_static_contexts[str(tls_id)].unique_controlled_lanes
                            ),
                            controlled_links=list(
                                tls_static_contexts[str(tls_id)].controlled_links
                            ),
                            lane_metric_snapshot=lane_metric_snapshot_before,
                        )
                        if lane_metric_snapshot_before and str(tls_id) in tls_static_contexts
                        else _build_tls_pressure_snapshot(str(tls_id))
                    )
                    for tls_id in tls_ids
                }
                unavailable_pressure_before = [
                    f"{tls_id}:{payload.get('reason', 'unknown')}"
                    for tls_id, payload in pressure_before_by_tls.items()
                    if not bool(payload.get("available", False))
                ]
                if unavailable_pressure_before:
                    raise RuntimeError(
                        "Unable to compute pressure snapshot before-step: "
                        + ";".join(unavailable_pressure_before)
                    )
            network_state_before = (
                _build_network_state_from_lane_ids(
                    lane_ids,
                    lane_metric_snapshot=lane_metric_snapshot_before,
                )
                if reward_runtime_requirements["needs_network_state"] and lane_metric_snapshot_before
                else _build_network_state_from_lane_ids(lane_ids)
                if reward_runtime_requirements["needs_network_state"]
                else None
            )
            episode_counter_before = {
                "arrived_vehicle_count": int(arrived_vehicle_count),
                "departed_vehicle_count": int(departed_vehicle_count),
            }
            step_traffic_counter = _build_step_traffic_counter()

            def measured_step_fn(after_sumo_step=None):
                nonlocal env_seconds
                step_start = time.perf_counter()
                _step_and_collect_traffic(
                    env=env,
                    lane_ids=lane_ids,
                    sumo_steps_per_decision=int(sumo_steps_per_decision),
                    sim_end=float(sumo_time_settings["end"]),
                    counter=step_traffic_counter,
                    after_sumo_step=after_sumo_step,
                )
                env_seconds += time.perf_counter() - step_start

            dispatch_start = time.perf_counter()
            decision_metric_sim_time_before = float(env.get_sim_time())
            dispatch_rows = dispatch_multi_control_actions(
                tls_ids=tls_ids,
                action_idx=action_idx.detach().cpu().numpy().astype(np.int32),
                candidate_phase_ids=np.asarray(batch["candidate_phase_ids"], dtype=np.int32),
                cand_mask=np.asarray(batch["cand_mask"], dtype=np.bool_),
                legal_phase_ids_by_tls=legal_phase_ids_by_tls,
                step_fn=measured_step_fn,
                step_with_phase_callback_fn=measured_step_fn,
                dispatch_policy=dispatch_policy,
                current_phase_by_tls=current_phase_by_tls,
                phase_hold_steps_by_tls=phase_hold_steps_by_tls,
                phase_states_by_tls=phase_states_by_tls,
                phase_next_by_tls=phase_next_by_tls,
                phase_min_durations_by_tls=phase_min_durations_by_tls,
                dispatch_state_by_tls=dispatch_state_by_tls,
                current_sim_time=float(env.get_sim_time()),
                decision_step_seconds=float(sumo_steps_per_decision) * float(sumo_step_length),
                min_hold_decisions=int(dispatch_min_hold_decisions),
                phase_observation_mode=(
                    "strict"
                    if normalized_action_diagnostics_detail == "detailed"
                    else "none"
                ),
            )
            if baseline_queue_tracker is not None and baseline_queue_lane_ids:
                decision_metric_step_seconds = max(
                    0.0,
                    float(env.get_sim_time()) - decision_metric_sim_time_before,
                )
                if decision_metric_step_seconds > 0.0:
                    observe_baseline_portable_queue_decision(
                        baseline_queue_tracker,
                        traci,
                        lane_ids=baseline_queue_lane_ids,
                        step_seconds=decision_metric_step_seconds,
                    )
            dispatch_state_by_tls = {
                str(row.get("tls_id", "")): dict(row.get("dispatch_state_after", {}))
                for row in dispatch_rows
                if str(row.get("tls_id", ""))
            }
            dispatch_seconds += time.perf_counter() - dispatch_start
            if generic_movement_feature_enabled:
                _update_movement_service_age_by_tls(
                    movement_service_age_by_tls=movement_service_age_by_tls,
                    tls_static_contexts=tls_static_contexts,
                    dispatch_rows=dispatch_rows,
                )
            if active_recent_feature_enabled:
                _update_recent_activity_from_lane_snapshot(
                    recent_activity_by_tls=recent_activity_by_tls,
                    tls_static_contexts=tls_static_contexts,
                    lane_metric_snapshot=lane_metric_snapshot_before,
                    decision_step=int(decision_count),
                    recent_activity_window=ACTIVE_P_RECENT_ACTIVITY_WINDOW,
                )
            dispatch_safety_block_count += sum(
                1 for row in dispatch_rows if bool(row.get("switch_blocked_by_min_hold", False))
            )
            observation_start = time.perf_counter()
            next_obs, next_batch = collect_multi_tls_observation_batch(
                env=env,
                candidate_feature_version=candidate_feature_version,
                state_feature_version=state_feature_version,
                semantic_mask_mode=semantic_mask_mode,
                candidate_set_mode=_candidate_set_mode_for_dispatch_policy(dispatch_policy),
                static_context_cache=static_context_cache,
                lane_metric_snapshot=lane_metric_snapshot,
                movement_service_age_by_tls=(
                    movement_service_age_by_tls
                    if generic_movement_feature_enabled
                    else None
                ),
                recently_active_movement_ids_by_tls=(
                    _recently_active_movement_ids_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_age_by_tls=(
                    _recent_activity_age_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_window=(
                    ACTIVE_P_RECENT_ACTIVITY_WINDOW
                    if active_recent_feature_enabled
                    else None
                ),
                movement_feature_group=normalized_movement_feature_group,
                movement_token_version=movement_token_version,
                neighbor_context_mode=neighbor_context_mode,
            )
            observation_seconds += time.perf_counter() - observation_start
            cached_observation_batch = (next_obs, next_batch)
            next_observation_runtime = _get_latest_observation_runtime(env)
            reward_return_start = time.perf_counter()
            next_by_tls = {str(o["tls_id"]): o for o in next_obs}
            wait_after_by_tls = {
                str(o["tls_id"]): compute_local_wait_norm(next_by_tls[str(o["tls_id"])])
                for o in obs
            }
            sumo_default_after_snapshot = None
            if reward_runtime_requirements["needs_sumo_default"]:
                sumo_default_after_snapshot = _compute_sumo_default_wait_snapshot(
                    tls_ids=tls_ids,
                    vehicle_wait_tracker=sumo_default_wait_tracker,
                )
                if not sumo_default_after_snapshot.get("available", False):
                    raise RuntimeError(
                        "Unable to compute SUMO default diff wait after-step snapshot: "
                        + str(sumo_default_after_snapshot.get("reason", "unknown"))
                    )
            local_wait_deltas = np.asarray(
                [
                    wait_before_by_tls[str(o["tls_id"])]
                    - wait_after_by_tls[str(o["tls_id"])]
                    for o in obs
                ],
                dtype=np.float32,
            )
            sumo_default_diff_wait_deltas = (
                np.asarray(
                    [
                        float(sumo_default_before_snapshot["values"][str(o["tls_id"])])
                        - float(sumo_default_after_snapshot["values"][str(o["tls_id"])])
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                if reward_runtime_requirements["needs_sumo_default"]
                else None
            )
            pressure_after_by_tls = {}
            if reward_runtime_requirements["needs_pressure"]:
                pressure_after_by_tls = {
                    str(tls_id): (
                        _build_tls_pressure_snapshot_from_parts(
                            tls_id=str(tls_id),
                            controlled_lanes=list(
                                next_observation_runtime["tls_static_contexts"][str(tls_id)].unique_controlled_lanes
                            ),
                            controlled_links=list(
                                next_observation_runtime["tls_static_contexts"][str(tls_id)].controlled_links
                            ),
                            lane_metric_snapshot=dict(next_observation_runtime.get("lane_metric_snapshot", {})),
                        )
                        if dict(next_observation_runtime.get("lane_metric_snapshot", {}))
                        and str(tls_id) in dict(next_observation_runtime.get("tls_static_contexts", {}))
                        else _build_tls_pressure_snapshot(str(tls_id))
                    )
                    for tls_id in tls_ids
                }
                unavailable_pressure_after = [
                    f"{tls_id}:{payload.get('reason', 'unknown')}"
                    for tls_id, payload in pressure_after_by_tls.items()
                    if not bool(payload.get("available", False))
                ]
                if unavailable_pressure_after:
                    raise RuntimeError(
                        "Unable to compute pressure snapshot after-step: "
                        + ";".join(unavailable_pressure_after)
                    )
            pressure_before_values = (
                np.asarray(
                    [
                        float(
                            pressure_before_by_tls[str(o["tls_id"])][
                                "normalized_pressure"
                            ]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                if reward_runtime_requirements["needs_pressure"]
                else None
            )
            pressure_after_values = (
                np.asarray(
                    [
                        float(
                            pressure_after_by_tls[str(o["tls_id"])][
                                "normalized_pressure"
                            ]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                if reward_runtime_requirements["needs_pressure"]
                else None
            )
            unicorn_in_queue_values = np.asarray([], dtype=np.float32)
            unicorn_out_queue_values = np.asarray([], dtype=np.float32)
            unicorn_total_queue_values = np.asarray([], dtype=np.float32)
            missing_outgoing_lane_counts = np.asarray([], dtype=np.float32)
            lane_metric_snapshot_after = dict(
                next_observation_runtime.get("lane_metric_snapshot", {})
            )
            if reward_runtime_requirements["needs_unicorn"]:
                tls_contexts_after = dict(
                    next_observation_runtime.get("tls_static_contexts", {})
                )
                unicorn_after_by_tls = {
                    str(tls_id): _build_tls_unicorn_queue_snapshot_from_parts(
                        tls_id=str(tls_id),
                        controlled_lanes=list(
                            tls_contexts_after[str(tls_id)].unique_controlled_lanes
                        ),
                        controlled_links=list(
                            tls_contexts_after[str(tls_id)].controlled_links
                        ),
                        lane_metric_snapshot=lane_metric_snapshot_after,
                    )
                    if lane_metric_snapshot_after and str(tls_id) in tls_contexts_after
                    else _build_tls_unicorn_queue_snapshot_from_parts(
                        tls_id=str(tls_id),
                        controlled_lanes=[],
                        controlled_links=[],
                        lane_metric_snapshot=lane_metric_snapshot_after,
                    )
                    for tls_id in tls_ids
                }
                unavailable_unicorn_after = [
                    f"{tls_id}:{payload.get('reason', 'unknown')}"
                    for tls_id, payload in unicorn_after_by_tls.items()
                    if not bool(payload.get("available", False))
                ]
                if unavailable_unicorn_after:
                    raise RuntimeError(
                        "Unable to compute unicorn queue snapshot after-step: "
                        + ";".join(unavailable_unicorn_after)
                    )
                unicorn_in_queue_values = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])]["incoming_queue_total"]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                unicorn_out_queue_values = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])]["outgoing_queue_total"]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                unicorn_total_queue_values = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])]["unicorn_total_queue"]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                missing_outgoing_lane_counts = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])][
                                "missing_outgoing_lane_count"
                            ]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
            network_state_after = (
                _build_network_state_from_lane_ids(
                    lane_ids,
                    lane_metric_snapshot=dict(
                        next_observation_runtime.get("lane_metric_snapshot", {})
                    ),
                )
                if reward_runtime_requirements["needs_network_state"]
                and dict(next_observation_runtime.get("lane_metric_snapshot", {}))
                else _build_network_state_from_lane_ids(lane_ids)
                if reward_runtime_requirements["needs_network_state"]
                else None
            )
            episode_counter_after = {
                "arrived_vehicle_count": int(
                    arrived_vehicle_count + step_traffic_counter["arrived_vehicle_count"]
                ),
                "departed_vehicle_count": int(
                    departed_vehicle_count + step_traffic_counter["departed_vehicle_count"]
                ),
            }
            downstream_efficiency_reward = (
                _compute_downstream_reward_payload(
                    reward_profile=normalized_reward_profile,
                    before_observations=obs,
                    after_observations=next_obs,
                    episode_counter_before=episode_counter_before,
                    episode_counter_after=episode_counter_after,
                )
                if reward_runtime_requirements["needs_downstream_efficiency"]
                else None
            )
            regional_reward = (
                _compute_regional_reward_payload(
                    reward_mode=normalized_reward_mode,
                    before_observations=_with_regional_reward_runtime(
                        obs,
                        lane_metric_snapshot=lane_metric_snapshot_before,
                        action_indices=action_idx,
                    ),
                    after_observations=_with_regional_reward_runtime(
                        next_obs,
                        lane_metric_snapshot=lane_metric_snapshot_after,
                        action_indices=action_idx,
                    ),
                )
                if reward_runtime_requirements["needs_regional_reward"]
                else None
            )
            highq_keep_guard = (
                _build_v46_highq_keep_guard_payload(
                    observations=obs,
                    tls_ids=tls_ids,
                    selected_phase_ids=phase_id,
                    current_phase_by_tls=current_phase_by_tls,
                    phase_hold_steps_by_tls=phase_hold_steps_by_tls,
                    decision_eligible_mask=decision_eligible_mask,
                    actor_eligible_mask=actor_eligibility_mask,
                )
                if normalized_reward_profile == REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD
                else None
            )
            highq_release_alignment = (
                _build_v48_highq_release_alignment_payload_from_compact_summary(
                    observations=obs, tls_ids=tls_ids, compact_candidate_summary=actor_forward_outputs.get("compact_candidate_summary"), movement_tokens=t.get("movement_tokens"), movement_token_mask=t.get("movement_token_mask"), candidate_movement_mask=t.get("candidate_movement_mask"), cand_mask=action_selection_mask, selected_action_idx=action_idx, decision_eligible_mask=decision_eligible_mask, actor_eligible_mask=actor_eligibility_mask
                )
                if normalized_reward_profile == REWARD_PROFILE_V48_HIGHQ_RELEASE_ALIGNMENT
                else None
            )
            reward_signal = compute_step_reward_signal(
                reward_mode=normalized_reward_mode,
                reward_profile=normalized_reward_profile,
                reward_scale=normalized_reward_scale,
                local_wait_deltas=local_wait_deltas,
                network_state_before=network_state_before,
                network_state_after=network_state_after,
                decision_step_counter=step_traffic_counter,
                episode_counter_before=episode_counter_before,
                episode_counter_after=episode_counter_after,
                r2_component_weights=normalized_r2_component_weights,
                sumo_default_diff_wait_deltas=sumo_default_diff_wait_deltas,
                pressure_before_values=pressure_before_values,
                pressure_after_values=pressure_after_values,
                pressure_component_weights=normalized_pressure_component_weights,
                unicorn_in_queue_values=unicorn_in_queue_values,
                unicorn_out_queue_values=unicorn_out_queue_values,
                unicorn_total_queue_values=unicorn_total_queue_values,
                missing_outgoing_lane_counts=missing_outgoing_lane_counts,
                downstream_efficiency_reward=downstream_efficiency_reward,
                regional_reward=regional_reward,
                highq_keep_guard=highq_keep_guard,
                highq_release_alignment=highq_release_alignment,
                reward_diagnostics_mode=normalized_reward_diagnostics_mode,
            )
            rewards = np.asarray(reward_signal["reward_values"], dtype=np.float32)
            if v50_unicorn_reward_detail_path is not None:
                v50_unicorn_reward_sample_rows.extend(
                    build_v50_unicorn_reward_sample_rows(
                        train_episode=int(train_episode),
                        decision_step=int(decision_count),
                        tls_ids=tls_ids,
                        reward_values=rewards,
                        unicorn_in_queue_values=unicorn_in_queue_values,
                        unicorn_out_queue_values=unicorn_out_queue_values,
                        unicorn_total_queue_values=unicorn_total_queue_values,
                        missing_outgoing_lane_counts=missing_outgoing_lane_counts,
                        reward_mode=normalized_reward_mode,
                        reward_profile=normalized_reward_profile,
                        reward_scale=float(normalized_reward_scale),
                        scenario=str(scenario),
                        variant=str(v50_unicorn_reward_variant),
                    )
                )
                if len(v50_unicorn_reward_sample_rows) >= 4096:
                    append_v50_unicorn_reward_sample_rows(
                        v50_unicorn_reward_detail_path,
                        v50_unicorn_reward_sample_rows,
                    )
                    v50_unicorn_reward_sample_rows.clear()
            terminal_step = bool(env.get_sim_time() >= float(sumo_time_settings["end"]))
            done_flags = np.full(rewards.shape, terminal_step, dtype=np.bool_)
            dispatch_alignment_diagnostics_start = time.perf_counter()
            learning_action_idx, learning_action_valid_mask, learning_action_diagnostics = (
                resolve_learning_action_indices(
                    dispatch_rows=dispatch_rows,
                    candidate_phase_ids=t["candidate_phase_ids"],
                    cand_mask=t["cand_mask"],
                    actor_action_idx=action_idx,
                    learning_action_source=normalized_learning_action_source,
                )
            )
            actor_executed_action_match_rate_values.append(
                float(learning_action_diagnostics.get("actor_executed_action_match_rate", 0.0))
            )
            executed_action_mappable_rate_values.append(
                float(learning_action_diagnostics.get("executed_action_mappable_rate", 0.0))
            )
            learning_action_fallback_count += int(
                learning_action_diagnostics.get("learning_action_fallback_count", 0)
            )
            actor_loss_masked_by_unmappable_execution_count += int(
                learning_action_diagnostics.get(
                    "actor_loss_masked_by_unmappable_execution_count",
                    0,
                )
            )
            unicomm_arrival_pred = None
            unicomm_arrival_target = None
            unicomm_arrival_valid_mask = None
            candidate_dynamics_pred = None
            movement_factual_pred = None
            candidate_dynamics_target = None
            candidate_dynamics_valid_mask = None
            event_next_movement_tokens = None
            event_next_movement_token_mask = None
            if normalized_pre_dispatch_legal_mask_mode == PRE_DISPATCH_LEGAL_MASK_MODE_OFF:
                selected_action_legal_mask = None
            else:
                selected_action_legal_mask = action_legality["legal_candidate_mask"].to(
                    device=logits.device, dtype=torch.bool
                ).gather(1, action_idx[:, None]).squeeze(1)
            if _uses_clean_actor_decision_event_mask(candidate_structure_variant):
                final_actor_loss_mask, actor_loss_mask_diagnostics = (
                    _build_v83_clean_actor_loss_mask(
                        dispatch_rows=dispatch_rows,
                        candidate_phase_ids=t["candidate_phase_ids"],
                        cand_mask=t["cand_mask"],
                        actor_action_idx=action_idx,
                        decision_eligible_mask=decision_eligible_mask,
                        agent_mask=agent_mask,
                        selected_action_legal_mask=selected_action_legal_mask,
                    )
                )
            else:
                final_actor_loss_mask, actor_loss_mask_diagnostics = build_actor_loss_dispatch_mask(
                    dispatch_rows=dispatch_rows,
                    decision_eligible_mask=decision_eligible_mask,
                    learning_action_valid_mask=learning_action_valid_mask,
                    agent_mask=agent_mask,
                    selected_action_legal_mask=selected_action_legal_mask,
                )
            normalized_variant_for_mask = str(
                candidate_structure_variant
            ).strip().lower()
            if (
                normalized_variant_for_mask
                in {
                    V87_IDENTIFIABLE_CANDIDATE_ADVANTAGE_VARIANT,
                    V88_POLICY_CONSISTENT_CANDIDATE_ADVANTAGE_VARIANT,
                    V89_ADJACENT_COMA_CANDIDATE_Q_VARIANT,
                    V90_ADJACENT_BASELINE_CANDIDATE_ADVANTAGE_VARIANT,
                    V91_MINIMAL_JOINT_DUELING_VARIANT,
                }
                or _uses_unified_actor_eligibility_mask(
                    normalized_variant_for_mask
                )
            ):
                v87_masks = _build_unified_actor_eligibility_masks(
                    candidate_structure_variant=candidate_structure_variant,
                    clean_actor_loss_mask=final_actor_loss_mask,
                    learning_action_valid_mask=learning_action_valid_mask,
                    actor_eligibility_mask=actor_eligibility_mask,
                    candidate_mask=action_selection_mask,
                    agent_mask=agent_mask,
                )
                final_actor_loss_mask = v87_masks["actor_loss_mask"]
                selected_candidate_advantage_loss_mask = v87_masks[
                    "selected_candidate_advantage_loss_mask"
                ]
                actor_loss_mask_diagnostics[
                    "actor_loss_valid_count"
                ] = v87_masks["actor_loss_valid_count"]
                actor_loss_mask_diagnostics[
                    "critic_loss_valid_count"
                ] = int(agent_mask.sum().detach().cpu().item())
            dispatch_alignment_diagnostics_seconds += time.perf_counter() - dispatch_alignment_diagnostics_start
            hold_action_valid_mask = commit_hold_options(
                actor,
                tls_ids,
                t["candidate_phase_ids"],
                action_idx,
                hold_sample["requested_intervals"],
                final_actor_loss_mask.to(logits.device).bool()
                & hold_sample["pre_valid_mask"].to(logits.device).bool(),
            )
            actor_loss_valid_count_total += int(
                actor_loss_mask_diagnostics.get("actor_loss_valid_count", 0)
            )
            actor_loss_masked_by_ineligible_decision_count += int(
                actor_loss_mask_diagnostics.get(
                    "actor_loss_masked_by_ineligible_decision_count",
                    0,
                )
            )
            actor_loss_masked_by_transition_count += int(
                actor_loss_mask_diagnostics.get(
                    "actor_loss_masked_by_transition_count",
                    0,
                )
            )
            actor_loss_masked_by_min_hold_count += int(
                actor_loss_mask_diagnostics.get("actor_loss_masked_by_min_hold_count", 0)
            )
            actor_loss_masked_by_dispatch_safety_count += int(
                actor_loss_mask_diagnostics.get(
                    "actor_loss_masked_by_dispatch_safety_count",
                    0,
                )
            )
            actor_action_overridden_count += int(actor_loss_mask_diagnostics.get("actor_action_overridden_count", 0))
            actor_loss_masked_by_override_count += int(actor_loss_mask_diagnostics.get("actor_loss_masked_by_override_count", 0))
            actor_loss_masked_by_safety_guard_count += int(actor_loss_mask_diagnostics.get("actor_loss_masked_by_safety_guard_count", 0))
            critic_only_transition_count += int(actor_loss_mask_diagnostics.get("critic_only_transition_count", 0))
            actor_decision_event_accepted_count += int(
                actor_loss_mask_diagnostics.get("actor_decision_event_accepted_count", 0)
            )
            actor_decision_route_accepted_count += int(
                actor_loss_mask_diagnostics.get("actor_decision_route_accepted_count", 0)
            )
            actor_decision_continuation_excluded_count += int(
                actor_loss_mask_diagnostics.get(
                    "actor_decision_continuation_excluded_count", 0
                )
            )
            actor_decision_min_hold_excluded_count += int(
                actor_loss_mask_diagnostics.get("actor_decision_min_hold_excluded_count", 0)
            )
            actor_decision_illegal_excluded_count += int(
                actor_loss_mask_diagnostics.get("actor_decision_illegal_excluded_count", 0)
            )
            actor_decision_dispatch_failure_excluded_count += int(
                actor_loss_mask_diagnostics.get(
                    "actor_decision_dispatch_failure_excluded_count", 0
                )
            )
            actor_decision_override_excluded_count += int(
                actor_loss_mask_diagnostics.get("actor_decision_override_excluded_count", 0)
            )
            actor_loss_masked_total_count += int(
                actor_loss_mask_diagnostics.get("actor_loss_masked_total_count", 0)
            )
            critic_loss_valid_count_total += int(
                actor_loss_mask_diagnostics.get("critic_loss_valid_count", 0)
            )
            if normalized_critic_context_mode in (
                CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT,
                CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1,
            ):
                executed_indices = [
                    -1 if value is None else int(value)
                    for value in list(learning_action_diagnostics.get("executed_action_idx", []))
                ]
                selected_context_start = time.perf_counter()
                if normalized_critic_context_mode == CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1:
                    if unicomm_graph is None:
                        unicomm_graph, unicomm_topology_diagnostics = build_directed_comm_graph_from_static_contexts(
                            tls_ids=tls_ids,
                            tls_static_contexts=tls_static_contexts,
                        )
                    unicomm_result = compute_unicomm_messages_and_context(
                        graph=unicomm_graph,
                        movement_tokens=t["movement_tokens"],
                        movement_token_mask=t["movement_token_mask"],
                        candidate_movement_mask=t["candidate_movement_mask"],
                        executed_action_idx=torch.as_tensor(executed_indices, dtype=torch.long, device=logits.device),
                        selected_action_idx=action_idx.detach(),
                        candidate_phase_ids=t["candidate_phase_ids"],
                    )
                    aux_target, aux_target_mask = build_unicomm_arrival_aux_targets(
                        graph=unicomm_graph,
                        lane_metric_snapshot=lane_metric_snapshot_after,
                        device=logits.device,
                    )
                    unicomm_arrival_pred = unicomm_result.edge_pred_arrival_load
                    unicomm_arrival_target = aux_target
                    unicomm_arrival_valid_mask = unicomm_result.edge_aux_valid_mask & aux_target_mask
                    unicomm_topology_coverage_rate_values.append(float(unicomm_topology_diagnostics.get("topology_coverage_rate", 0.0)))
                    unicomm_context_zero_ratio_values.append(float(unicomm_result.diagnostics.get("unicomm_context_zero_ratio", 0.0)))
                    unicomm_mean_message_coverage_values.append(float(unicomm_result.diagnostics.get("unicomm_mean_message_coverage", 0.0)))
                    unicomm_active_edge_count_values.append(float(unicomm_result.diagnostics.get("unicomm_active_edge_count", 0.0)))
                    critic_context, critic_context_diagnostics = build_critic_candidate_context(
                        mode=normalized_critic_context_mode,
                        cand_feat=t["cand_feat"],
                        cand_mask=t["cand_mask"],
                        candidate_logits=logits.detach(),
                        candidate_context_margin_reference=normalized_candidate_context_margin_reference,
                        neighbor_global_context=unicomm_result.context.detach(),
                    )
                    critic_context_diagnostics.update(unicomm_result.diagnostics)
                    critic_context_diagnostics.update(unicomm_topology_diagnostics)
                else:
                    critic_context, critic_context_diagnostics = build_critic_candidate_context(
                        mode=normalized_critic_context_mode,
                        cand_feat=t["cand_feat"],
                        cand_mask=t["cand_mask"],
                        candidate_logits=logits.detach(),
                        selected_action_idx=action_idx.detach(),
                        executed_action_idx=torch.as_tensor(executed_indices, dtype=torch.long, device=logits.device),
                        candidate_context_margin_reference=normalized_candidate_context_margin_reference,
                    )
                critic_kwargs = {
                    "state_feat": t["state_feat"],
                    "movement_tokens": t["movement_tokens"],
                    "movement_token_mask": t["movement_token_mask"],
                    "cand_feat": t["cand_feat"],
                    "cand_mask": t["cand_mask"],
                    "agent_mask": agent_mask,
                    "critic_state_scale_profile": normalized_critic_state_scale_profile,
                    "critic_time_feature_profile": normalized_critic_time_feature_profile,
                    "critic_total_feature_profile": normalized_critic_total_feature_profile,
                    "critic_total_stop_reference": normalized_critic_total_stop_reference,
                    "critic_total_wait_reference": normalized_critic_total_wait_reference,
                    "current_sim_time": float(env.get_sim_time()),
                    "episode_begin_time": float(sumo_time_settings["begin"]),
                    "episode_end_time": float(sumo_time_settings["end"]),
                    "critic_wait_total_transform": normalized_critic_wait_total_transform,
                    "critic_wait_total_clip_value": normalized_critic_wait_total_clip_value,
                    "critic_wait_total_scale_value": normalized_critic_wait_total_scale_value,
                }
                critic_kwargs = _attach_actor_candidate_context_if_required(
                    critic=critic,
                    critic_kwargs=critic_kwargs,
                    actor_forward_outputs=actor_forward_outputs,
                )
                critic_kwargs["diagnostics_detail"] = normalized_action_diagnostics_detail
                if expected_critic_context_dim > 0:
                    critic_kwargs["critic_context"] = critic_context
                critic_result = _call_critic_with_supported_kwargs(critic, **critic_kwargs)
                values = critic_result["values"]
                model_forward_seconds += time.perf_counter() - selected_context_start
            if values is None or critic_result is None:
                raise RuntimeError("critic values were not computed for the current transition.")
            if bool(getattr(critic, "requires_joint_action_context", False)):
                joint_critic_kwargs = _build_joint_action_critic_kwargs(
                    critic_kwargs=critic_kwargs,
                    candidate_movement_mask=t["candidate_movement_mask"],
                    candidate_movement_relation=t["candidate_movement_relation"],
                    selected_action_idx=learning_action_idx,
                    executed_action_valid_mask=learning_action_valid_mask,
                )
                joint_critic_kwargs["selected_hold_intervals"] = hold_sample[
                    "requested_intervals"
                ].detach()
                critic_result = _call_critic_with_supported_kwargs(critic, **joint_critic_kwargs)
                values = critic_result["values"]
            if bool(
                getattr(
                    critic,
                    "requires_candidate_advantage_context",
                    False,
                )
            ):
                cached_option_conditioner = getattr(
                    critic, "condition_cached_selected_option", None
                )
                if callable(cached_option_conditioner):
                    critic_result = cached_option_conditioner(
                        critic_result,
                        movement_tokens=t["movement_tokens"],
                        movement_token_mask=t["movement_token_mask"],
                        candidate_movement_relation=t[
                            "candidate_movement_relation"
                        ],
                        actor_candidate_embedding=actor_forward_outputs[
                            "candidate_embedding"
                        ],
                        selected_action_idx=learning_action_idx,
                        selected_hold_intervals=hold_sample[
                            "requested_intervals"
                        ].detach(),
                    )
                else:
                    candidate_advantage_critic_kwargs = (
                        _build_candidate_advantage_critic_kwargs(
                            critic_kwargs=critic_kwargs,
                            candidate_movement_mask=t[
                                "candidate_movement_mask"
                            ],
                            candidate_movement_relation=t[
                                "candidate_movement_relation"
                            ],
                            selected_action_idx=learning_action_idx,
                            executed_action_valid_mask=(
                                learning_action_valid_mask
                            ),
                            behavior_policy_probabilities=(
                                behavior_policy_probabilities
                            ),
                            tls_adjacency_mask=tls_adjacency_mask,
                        )
                    )
                    candidate_advantage_critic_kwargs[
                        "selected_hold_intervals"
                    ] = hold_sample["requested_intervals"].detach()
                    critic_result = _call_critic_with_supported_kwargs(
                        critic, **candidate_advantage_critic_kwargs
                    )
                values = critic_result["values"]
            v92_candidate_credit_valid_mask = (
                _resolve_v92_candidate_credit_valid_mask(
                    candidate_structure_variant=candidate_structure_variant,
                    learning_action_valid_mask=learning_action_valid_mask,
                    selected_candidate_advantage_loss_mask=(
                        selected_candidate_advantage_loss_mask
                    ),
                    actor_forward_eligibility_mask=actor_eligibility_mask,
                )
            )
            critic_result = _compose_v92_transition_values(
                candidate_structure_variant=candidate_structure_variant,
                actor_forward_outputs=actor_forward_outputs,
                critic_result=critic_result,
                behavior_policy_probabilities=behavior_policy_probabilities,
                candidate_mask=action_selection_mask,
                agent_mask=agent_mask,
                selected_action_idx=learning_action_idx,
                selected_action_valid_mask=v92_candidate_credit_valid_mask,
            )
            critic_result = _strip_v160_frozen_factual_auxiliary(
                actor_forward_outputs=actor_forward_outputs,
                critic_result=critic_result,
            )
            values = critic_result["values"]
            selected_action_values = critic_result.get("selected_action_values")
            executed_action_advantages = critic_result.get("executed_action_advantages")
            executed_action_advantage_loss_weight = float(
                critic_result.get("executed_action_advantage_loss_weight", 0.0) or 0.0
            )
            policy_advantage_source = str(
                critic_result.get("policy_advantage_source", "state_value_residual")
            )
            selected_candidate_advantages = critic_result.get(
                "selected_candidate_advantages"
            )
            selected_candidate_advantage_loss_weight = float(
                critic_result.get(
                    "selected_candidate_advantage_loss_weight", 0.0
                )
                or 0.0
            )
            selected_joint_action_values = critic_result.get(
                "selected_joint_action_values"
            )
            selected_joint_action_value_loss_weight = float(
                critic_result.get(
                    "selected_joint_action_value_loss_weight", 0.0
                )
                or 0.0
            )
            candidate_advantages = critic_result.get(
                "candidate_advantages"
            )
            if candidate_advantages is not None:
                candidate_advantage_tensor = candidate_advantages.detach()
                candidate_advantage_mask = t["cand_mask"].to(
                    device=candidate_advantage_tensor.device,
                    dtype=torch.bool,
                )
                row_spreads = []
                for row_idx in range(
                    int(candidate_advantage_tensor.shape[0])
                ):
                    legal_values = candidate_advantage_tensor[row_idx][
                        candidate_advantage_mask[row_idx]
                    ]
                    row_spreads.append(
                        (
                            legal_values.max() - legal_values.min()
                            if int(legal_values.numel()) >= 2
                            else candidate_advantage_tensor.new_tensor(0.0)
                        )
                    )
                if row_spreads:
                    candidate_advantage_spread_mean = float(
                        torch.stack(row_spreads).mean().cpu().item()
                    )
            candidate_action_values = critic_result.get("candidate_action_values")
            counterfactual_candidate_advantages = critic_result.get("counterfactual_candidate_advantages")
            candidate_dynamics_pred = critic_result.get("candidate_dynamics_pred")
            movement_factual_pred = critic_result.get("movement_factual_pred")
            candidate_dynamics_target_semantics = critic_result.get("candidate_dynamics_target_semantics")
            # V115 constructs its factual label only after the rollout chunk has
            # identified a closed Actor event.  The endpoint target therefore
            # needs the real next Core8 snapshot from every transition in the
            # chunk, even though no per-step target is built here.
            if (
                candidate_dynamics_pred is not None
                and normalized_candidate_dynamics_aux_loss_weight > 0.0
                and candidate_dynamics_target_semantics
                == V115_EVENT_VALUE_ROUTE_SEMANTICS
            ):
                next_t_for_dynamics = _batch_to_tensors(next_batch)
                event_next_movement_tokens = next_t_for_dynamics[
                    "movement_tokens"
                ].detach()
                event_next_movement_token_mask = next_t_for_dynamics[
                    "movement_token_mask"
                ].detach()
            if (
                movement_factual_pred is not None
                and normalized_candidate_dynamics_aux_loss_weight > 0.0
                and candidate_dynamics_target_semantics
                in {
                    V112_MOVEMENT_FACTUAL_TARGET_SEMANTICS,
                    V113_FACTUAL_ROUTE_SEMANTICS,
                    V125_MOVEMENT_FACTUAL_TARGET_SEMANTICS,
                    V126_MOVEMENT_FACTUAL_TARGET_SEMANTICS,
                }
            ):
                next_t_for_dynamics = _batch_to_tensors(next_batch)
                event_next_movement_tokens = next_t_for_dynamics[
                    "movement_tokens"
                ].detach()
                event_next_movement_token_mask = next_t_for_dynamics[
                    "movement_token_mask"
                ].detach()
            if (
                candidate_dynamics_pred is not None
                and candidate_dynamics_target_semantics == "v79_graph_outcomes_v1"
            ):
                counterfactual_candidate_advantages = (
                    _build_v79_pareto_actor_advantage(
                        candidate_outcome_pred=candidate_dynamics_pred.detach(),
                        cand_mask=t["cand_mask"],
                    )
                )
            if (
                candidate_dynamics_pred is not None
                and normalized_candidate_dynamics_aux_loss_weight > 0.0
            ):
                if critic_result.get("candidate_dynamics_target_semantics") in {
                    "v107_event_response_v1",
                    V109_RESPONSE_ROUTE_SEMANTICS,
                }:
                    next_t_for_dynamics = _batch_to_tensors(next_batch)
                    candidate_dynamics_target, candidate_dynamics_valid_mask = (
                        _build_v107_event_response_target(
                            current_tensors=t,
                            next_tensors=next_t_for_dynamics,
                            selected_action_idx=learning_action_idx,
                        )
                    )
                elif (
                    critic_result.get("candidate_dynamics_target_semantics")
                    == V115_EVENT_VALUE_ROUTE_SEMANTICS
                ):
                    # V115 labels are closed-event endpoint targets.  Building a
                    # generic one-step target here is semantically wrong and is
                    # unnecessary: _run_rollout_chunk_update reconstructs the
                    # factual target after V93 has identified closed Actor events.
                    candidate_dynamics_target = None
                    candidate_dynamics_valid_mask = None
                elif (
                    critic_result.get("candidate_dynamics_target_semantics")
                    == V110_RESPONSE_ROUTE_SEMANTICS
                ):
                    next_t_for_dynamics = _batch_to_tensors(next_batch)
                    event_next_movement_tokens = next_t_for_dynamics[
                        "movement_tokens"
                    ].detach()
                    event_next_movement_token_mask = next_t_for_dynamics[
                        "movement_token_mask"
                    ].detach()
                    candidate_dynamics_target = torch.zeros(
                        (
                            int(candidate_dynamics_pred.shape[0]),
                            int(candidate_dynamics_pred.shape[-1]),
                        ),
                        device=candidate_dynamics_pred.device,
                        dtype=candidate_dynamics_pred.dtype,
                    )
                    candidate_dynamics_valid_mask = torch.zeros(
                        (int(candidate_dynamics_pred.shape[0]),),
                        device=candidate_dynamics_pred.device,
                        dtype=torch.bool,
                    )
                elif critic_result.get("candidate_dynamics_target_semantics") == "v108_selected_event_response_v1":
                    next_t_for_dynamics = _batch_to_tensors(next_batch)
                    candidate_dynamics_target, candidate_dynamics_valid_mask = (
                        _build_v108_event_response_target(
                            current_tensors=t,
                            next_tensors=next_t_for_dynamics,
                            selected_action_idx=learning_action_idx,
                        )
                    )
                elif critic_result.get("candidate_dynamics_target_semantics") in {
                    "global_vector_outcome_v1",
                    "global_vector_td_requested_v1",
                }:
                    candidate_dynamics_target, candidate_dynamics_valid_mask = (
                        _build_global_candidate_outcome_target(
                            downstream_efficiency_payload=downstream_efficiency_reward,
                            agent_count=int(candidate_dynamics_pred.shape[0]),
                            device=candidate_dynamics_pred.device,
                        )
                    )
                elif critic_result.get("candidate_dynamics_target_semantics") == "v79_graph_outcomes_v1":
                    next_t_for_dynamics = _batch_to_tensors(next_batch)
                    candidate_dynamics_target, candidate_dynamics_valid_mask = (
                        _build_v79_candidate_outcome_target(
                            movement_tokens=t["movement_tokens"],
                            next_movement_tokens=next_t_for_dynamics["movement_tokens"],
                            movement_token_mask=t["movement_token_mask"],
                            next_movement_token_mask=next_t_for_dynamics["movement_token_mask"],
                            candidate_movement_mask=t["candidate_movement_mask"],
                            selected_action_idx=learning_action_idx,
                            downstream_efficiency_payload=downstream_efficiency_reward,
                        )
                    )
                elif critic_result.get("candidate_dynamics_target_semantics") in {
                    "raw_movement_transition_v1",
                    "raw_transition_completion_return_v1",
                }:
                    next_t_for_dynamics = _batch_to_tensors(next_batch)
                    raw_target, raw_valid = (
                        _build_selected_raw_transition_target(
                            movement_tokens=t["movement_tokens"],
                            next_movement_tokens=next_t_for_dynamics["movement_tokens"],
                            movement_token_mask=t["movement_token_mask"],
                            next_movement_token_mask=next_t_for_dynamics["movement_token_mask"],
                            candidate_movement_mask=t["candidate_movement_mask"],
                            selected_action_idx=learning_action_idx,
                        )
                    )
                    if critic_result.get("candidate_dynamics_target_semantics") == "raw_transition_completion_return_v1":
                        global_target, global_valid = _build_global_candidate_outcome_target(
                            downstream_efficiency_payload=downstream_efficiency_reward,
                            agent_count=int(raw_target.shape[0]),
                            device=raw_target.device,
                        )
                        completion_dim = max(
                            1,
                            int(candidate_dynamics_pred.shape[-1]) - int(raw_target.shape[-1]),
                        )
                        candidate_dynamics_target = torch.cat([
                            raw_target,
                            global_target[:, 2:3].expand(-1, completion_dim),
                        ], dim=1)
                        candidate_dynamics_valid_mask = raw_valid & global_valid
                    else:
                        candidate_dynamics_target = raw_target
                        candidate_dynamics_valid_mask = raw_valid
                else:
                    next_t_for_dynamics = _batch_to_tensors(next_batch)
                    candidate_dynamics_target, candidate_dynamics_valid_mask = (
                        _build_selected_candidate_dynamics_aux_target(
                            movement_tokens=t["movement_tokens"],
                            next_movement_tokens=next_t_for_dynamics["movement_tokens"],
                            movement_token_mask=t["movement_token_mask"],
                            next_movement_token_mask=next_t_for_dynamics["movement_token_mask"],
                            candidate_movement_mask=t["candidate_movement_mask"],
                            selected_action_idx=learning_action_idx,
                        )
                    )
            selected_action_value_aux_loss_weight = float(
                critic_result.get("action_value_aux_loss_weight", 0.0) or 0.0
            )
            selected_candidate_quality_pred = critic_result.get("selected_candidate_quality_pred")
            selected_candidate_quality_aux_loss_weight = float(
                critic_result.get("selected_candidate_quality_aux_loss_weight", 0.0) or 0.0
            )
            selected_candidate_quality_target, selected_candidate_quality_target_diagnostics = (
                build_selected_candidate_quality_aux_target(
                    candidate_scalar_features=t.get("cand_feat"),
                    candidate_scalar_feature_names=(
                        list(obs[0].get("feature_schema", [])) if obs else []
                    ),
                    selected_action_idx=learning_action_idx,
                    cand_mask=action_selection_mask,
                )
            )
            candidate_quality_rank_targets = None
            candidate_quality_rank_mask = None
            candidate_quality_rank_diagnostics = {"candidate_quality_rank_valid_count": 0}
            if normalized_candidate_quality_rank_loss_weight > 0.0:
                if normalized_candidate_quality_rank_target_profile == GLOBAL_CANDIDATE_Q_RANK_TARGET_PROFILE:
                    candidate_quality_rank_targets, candidate_quality_rank_mask, candidate_quality_rank_diagnostics = (
                        build_global_candidate_q_rank_targets_from_critic_result(
                            critic_result=critic_result,
                            cand_mask=action_selection_mask,
                            min_quality_spread=normalized_candidate_quality_rank_min_spread,
                        )
                    )
                else:
                    candidate_quality_rank_targets, candidate_quality_rank_mask, candidate_quality_rank_diagnostics = (
                        build_candidate_quality_rank_targets_for_profile(
                            target_profile=normalized_candidate_quality_rank_target_profile,
                            candidate_scalar_features=t.get("cand_feat"),
                            candidate_scalar_feature_names=(
                                list(obs[0].get("feature_schema", [])) if obs else []
                            ),
                            compact_candidate_summary=actor_forward_outputs.get("compact_candidate_summary"),
                            cand_mask=action_selection_mask,
                            min_quality_spread=normalized_candidate_quality_rank_min_spread,
                            min_pressure_proxy=normalized_candidate_quality_rank_min_pressure,
                        )
                    )
            values_detached = values.detach().float()
            critic_context_dim_values.append(
                float(critic_context_diagnostics.get("critic_context_dim", expected_critic_context_dim))
            )
            critic_input_dim_values.append(
                float(critic_result["diagnostics"].get("critic_input_dim", 0))
            )
            critic_context_missing_rate_values.append(
                float(critic_context_diagnostics.get("critic_context_missing_rate", 0.0))
            )
            critic_context_zero_rate_values.append(
                float(critic_context_diagnostics.get("critic_context_zero_rate", 0.0))
            )
            critic_context_nan_count += int(critic_context_diagnostics.get("critic_context_nan_count", 0))
            critic_context_inf_count += int(critic_context_diagnostics.get("critic_context_inf_count", 0))
            candidate_set_summary_enabled_values.append(
                str(critic_context_diagnostics.get("candidate_set_summary_enabled", "no"))
            )
            candidate_set_summary_profile_values.append(
                str(critic_context_diagnostics.get("candidate_set_summary_profile", ""))
            )
            candidate_set_summary_field_name_values.append(
                str(critic_context_diagnostics.get("candidate_set_summary_field_names", ""))
            )
            candidate_set_summary_static_field_values.append(
                str(critic_context_diagnostics.get("candidate_set_summary_static_fields", ""))
            )
            candidate_set_summary_policy_derived_field_values.append(
                str(critic_context_diagnostics.get("candidate_set_summary_policy_derived_fields", ""))
            )
            candidate_set_summary_dim_values.append(
                float(critic_context_diagnostics.get("candidate_set_summary_dim", 0.0))
            )
            for field_name in CANDIDATE_SET_SUMMARY_SCALE_FLOAT_FIELDS:
                candidate_set_summary_scale_values[field_name].append(
                    float(critic_context_diagnostics.get(field_name, 0.0))
                )
            for field_name in CANDIDATE_SET_SUMMARY_SCALE_COUNT_FIELDS:
                candidate_set_summary_scale_counts[field_name] += int(
                    critic_context_diagnostics.get(field_name, 0)
                )
            critic_diagnostics = dict(critic_result.get("diagnostics", {}))
            for field_name in CRITIC_INPUT_SCALE_FLOAT_FIELDS:
                critic_input_scale_values[field_name].append(
                    float(critic_diagnostics.get(field_name, 0.0))
                )
            for field_name in CRITIC_INPUT_SCALE_COUNT_FIELDS:
                critic_input_scale_counts[field_name] += int(
                    critic_diagnostics.get(field_name, 0)
                )
            _accumulate_wait_total_scale_stats(
                wait_total_scale_stats_rows,
                critic_diagnostics,
            )
            _accumulate_critic_input_source_stats(
                critic_input_source_stats_by_name,
                critic_diagnostics.get("critic_input_source_stats", []),
            )
            critic_input_topk_feature_rows.extend(
                list(critic_diagnostics.get("critic_input_topk_features", []))
            )
            raw_state_stats = critic_diagnostics.get("raw_state_stats")
            if isinstance(raw_state_stats, dict):
                raw_state_stats_rows.append(dict(raw_state_stats))
            raw_state_topk_feature_rows.extend(
                _attach_tls_id_to_sample_rows(
                    critic_diagnostics.get("raw_state_topk_features", []),
                    tls_ids=tls_ids,
                )
            )
            _accumulate_state_encoder_layer_stats(
                state_encoder_layer_stats_by_name,
                critic_diagnostics.get("state_encoder_layer_stats", []),
            )
            hidden45_raw_contribution_rows.extend(
                _attach_tls_id_to_sample_rows(
                    critic_diagnostics.get("hidden45_raw_contribution", []),
                    tls_ids=tls_ids,
                )
            )
            if audit_is_enabled and audit_movement_inventory_rows:
                step_audit_rows = _build_and_write_step_audit(
                    audit_dir=audit_dir,
                    run_label=audit_run_label_value,
                    train_episode=int(train_episode),
                    decision_step=int(decision_count),
                    sim_time=float(env.get_sim_time()),
                    tls_ids=tls_ids,
                    observations=obs,
                    inventory_rows=audit_movement_inventory_rows,
                    lane_metric_snapshot_before=lane_metric_snapshot_before,
                    current_phase_by_tls=current_phase_by_tls,
                    phase_id_tensor=phase_id,
                    action_idx_tensor=action_idx,
                    greedy_action_idx_tensor=_greedy_action_idx,
                    greedy_match_mask_tensor=_greedy_match_mask,
                    learning_action_idx_tensor=learning_action_idx,
                    decision_eligible_mask_tensor=decision_eligible_mask,
                    action_legality=action_legality,
                    dispatch_rows=dispatch_rows,
                    batch=batch,
                    train_action_mode=train_action_mode,
                    service_tracker=audit_service_tracker,
                    phase_repeat_by_tls=audit_phase_repeat_by_tls,
                    phase_last_by_tls=audit_phase_last_by_tls,
                    phase_switch_recent_by_tls=audit_phase_switch_recent_by_tls,
                    step_traffic_counter=step_traffic_counter,
                    local_wait_deltas=local_wait_deltas,
                    decision_seconds=float(sumo_steps_per_decision) * float(sumo_step_length),
                    movement_audit_detail=normalized_movement_audit_detail,
                    enable_movement_audit=bool(enable_movement_audit),
                    enable_action_quality_audit=bool(enable_action_quality_audit),
                )
                audit_movement_rows.extend(step_audit_rows["movement_rows"])
                audit_action_rows.extend(step_audit_rows["action_rows"])
            trace_rows = []
            if determinism_report_path is not None and normalized_action_diagnostics_detail == "detailed":
                trace_rows = build_trace_rows(
                    scenario=scenario,
                    observations=obs,
                    next_by_tls=next_by_tls,
                    dispatch_rows=dispatch_rows,
                    action_idx=action_idx.detach().cpu().numpy(),
                    phase_id=phase_id.detach().cpu().numpy(),
                    rewards=rewards,
                    advantages=np.zeros_like(rewards, dtype=np.float32),
                    selected_logprob=np.zeros_like(rewards, dtype=np.float32),
                    entropy=_sampled_action_entropy.detach().cpu().numpy(),
                    wait_before_by_tls=wait_before_by_tls,
                )
            candidate_phase_ids_np = np.asarray(batch.get("candidate_phase_ids", []), dtype=np.int32)
            requested_action_idx_np = action_idx.detach().cpu().numpy().reshape(-1)
            requested_phase_ids_np = phase_id.detach().cpu().numpy().reshape(-1)
            decision_tls_ids: list[str] = []
            executed_phase_ids_np: list[int] = []
            executed_action_idx_np: list[int] = []
            for tls_index, tls_id in enumerate(tls_ids):
                dispatch_row = dict(dispatch_rows[tls_index]) if tls_index < len(dispatch_rows) else {}
                requested_phase_id = int(requested_phase_ids_np[tls_index])
                executed_phase_id = _safe_int_or_empty(
                    dispatch_row.get(
                        "dispatched_phase_id",
                        dispatch_row.get("observed_phase_id_after_step", dispatch_row.get("effective_phase_id", requested_phase_id)),
                    )
                )
                if executed_phase_id == "":
                    executed_phase_id = requested_phase_id
                decision_tls_ids.append(str(tls_id))
                executed_phase_ids_np.append(int(executed_phase_id))
                executed_action_idx_np.append(
                    int(
                        _candidate_index_for_phase(
                            candidate_phase_ids_np[tls_index],
                            int(executed_phase_id),
                        )
                    )
                )
            execution_match_weight_np = np.ones_like(requested_phase_ids_np, dtype=np.float32)
            if execution_match_weight_np.size:
                requested_phase_ids_for_weight = np.asarray(requested_phase_ids_np, dtype=np.int32).reshape(-1)
                executed_phase_ids_for_weight = np.asarray(executed_phase_ids_np, dtype=np.int32).reshape(-1)
                mismatch_mask = requested_phase_ids_for_weight != executed_phase_ids_for_weight
                execution_match_weight_np[mismatch_mask] = float(normalized_execution_mismatch_distill_weight)
            execution_match_weight_tensor = torch.as_tensor(
                execution_match_weight_np,
                dtype=torch.float32,
                device=values_detached.device,
            )
            if determinism_report_path is not None and normalized_action_diagnostics_detail == "detailed":
                decision_action_trace_rows_all.extend(
                    build_decision_action_trace_rows(
                        episode=int(train_episode),
                        decision_step=int(decision_count),
                        tls_ids=decision_tls_ids,
                        requested_action_idx=[int(value) for value in requested_action_idx_np],
                        requested_phase_ids=[int(value) for value in requested_phase_ids_np],
                        executed_phase_ids=executed_phase_ids_np,
                        executed_action_idx=executed_action_idx_np,
                    )
                )
                counts = summarize_trace_rows(trace_rows)
            else:
                counts = _summarize_dispatch_fast_path(
                    observations=obs,
                    next_by_tls=next_by_tls,
                    dispatch_rows=dispatch_rows,
                    action_idx=action_idx.detach().cpu().numpy(),
                    phase_id=phase_id.detach().cpu().numpy(),
                )
            next_values_detached = None
            next_policy_expected_outcome = None
            needs_vector_outcome_td = bool(
                candidate_dynamics_target_semantics == "global_vector_td_requested_v1"
                and normalized_candidate_dynamics_aux_loss_weight > 0.0
            )
            needs_next_values = normalized_return_mode == "one_step_td" or (
                rollout_enabled
                and (
                    len(rollout_buffer) + 1 >= int(normalized_rollout_update_steps)
                    or terminal_step
                )
            ) or needs_vector_outcome_td
            if needs_next_values:
                next_t = _batch_to_tensors(next_batch)
                next_agent_mask = torch.ones(int(next_batch["N"]), dtype=torch.bool)
                with torch.no_grad():
                    next_neighbor_global_context, _next_neighbor_global_context_diagnostics = (
                        _build_neighbor_global_context_for_critic(
                            critic_context_mode=normalized_critic_context_mode,
                            observations=next_obs,
                            tls_ids=[str(o["tls_id"]) for o in next_obs],
                            tls_static_contexts=dict(
                                next_observation_runtime.get("tls_static_contexts", {})
                            ),
                            lane_metric_snapshot=dict(
                                next_observation_runtime.get("lane_metric_snapshot", {})
                            ),
                            device=next_t["cand_feat"].device,
                        )
                    )
                    if int(getattr(actor, "actor_context_dim", 0) or 0) > 0:
                        next_t["actor_context"] = next_neighbor_global_context.detach()
                    next_candidate_logits = None
                    next_actor_forward_outputs: dict[str, Any] = {}
                    if needs_vector_outcome_td or bool(
                        getattr(
                            critic,
                            "requires_behavior_policy_probabilities",
                            False,
                        )
                    ) or (
                        expected_critic_context_dim > 0
                        and normalized_critic_context_mode != CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT
                    ) or bool(
                        getattr(critic, "requires_actor_candidate_context", False)
                    ):
                        next_actor_output = actor(
                            **_actor_kwargs_for_tensors(
                                actor, next_t, device=next_t["cand_mask"].device
                            )
                        )
                        next_actor_forward_outputs = (
                            dict(next_actor_output)
                            if isinstance(next_actor_output, dict)
                            else {}
                        )
                        next_candidate_logits = extract_logits(next_actor_output).detach()
                    next_context, _next_context_diagnostics = build_critic_candidate_context(
                        mode=normalized_critic_context_mode,
                        cand_feat=next_t["cand_feat"],
                        cand_mask=next_t["cand_mask"],
                        candidate_logits=next_candidate_logits,
                        candidate_context_margin_reference=normalized_candidate_context_margin_reference,
                        neighbor_global_context=next_neighbor_global_context,
                    )
                    next_critic_kwargs = {
                        "state_feat": next_t["state_feat"],
                        "movement_tokens": next_t["movement_tokens"],
                        "movement_token_mask": next_t["movement_token_mask"],
                        "cand_feat": next_t["cand_feat"],
                        "cand_mask": next_t["cand_mask"],
                        "agent_mask": next_agent_mask,
                        "critic_state_scale_profile": normalized_critic_state_scale_profile,
                        "critic_time_feature_profile": normalized_critic_time_feature_profile,
                        "critic_total_feature_profile": normalized_critic_total_feature_profile,
                        "critic_total_stop_reference": normalized_critic_total_stop_reference,
                        "critic_total_wait_reference": normalized_critic_total_wait_reference,
                        "current_sim_time": float(env.get_sim_time()),
                        "episode_begin_time": float(sumo_time_settings["begin"]),
                        "episode_end_time": float(sumo_time_settings["end"]),
                        "critic_wait_total_transform": normalized_critic_wait_total_transform,
                        "critic_wait_total_clip_value": normalized_critic_wait_total_clip_value,
                        "critic_wait_total_scale_value": normalized_critic_wait_total_scale_value,
                    }
                    next_critic_kwargs = _attach_optional_candidate_downstream_movement_mask(
                        critic_kwargs=next_critic_kwargs,
                        tensors=next_t,
                    )
                    next_critic_kwargs = _attach_actor_candidate_context_if_required(
                        critic=critic,
                        critic_kwargs=next_critic_kwargs,
                        actor_forward_outputs=next_actor_forward_outputs,
                    )
                    if expected_critic_context_dim > 0:
                        next_critic_kwargs["critic_context"] = next_context
                    if bool(
                        getattr(
                            critic,
                            "requires_candidate_advantage_context",
                            False,
                        )
                    ):
                        next_behavior_policy_probabilities = None
                        if bool(
                            getattr(
                                critic,
                                "requires_behavior_policy_probabilities",
                                False,
                            )
                        ):
                            if next_candidate_logits is None:
                                raise RuntimeError(
                                    "Behavior-baseline next-state critic call requires actor logits."
                                )
                            next_behavior_policy_probabilities = (
                                _build_detached_behavior_policy_probabilities(
                                    logits=next_candidate_logits,
                                    candidate_mask=next_t["cand_mask"],
                                    temperature=float(sampling_temperature),
                                )
                            )
                        next_critic_kwargs = (
                            _build_candidate_advantage_critic_kwargs(
                                critic_kwargs=next_critic_kwargs,
                                candidate_movement_mask=next_t[
                                    "candidate_movement_mask"
                                ],
                                candidate_movement_relation=next_t[
                                    "candidate_movement_relation"
                                ],
                                behavior_policy_probabilities=(
                                    next_behavior_policy_probabilities
                                ),
                            )
                        )
                    next_critic_result = _call_critic_with_supported_kwargs(critic, **next_critic_kwargs)
                    if needs_vector_outcome_td:
                        next_candidate_outcomes = next_critic_result.get("candidate_outcome_pred")
                        if next_candidate_outcomes is None or next_candidate_logits is None:
                            raise RuntimeError("vector TD requires next candidate outcomes and actor logits.")
                        next_mask = next_t["cand_mask"].to(dtype=torch.bool)
                        next_probabilities = torch.softmax(
                            next_candidate_logits.masked_fill(~next_mask, -1.0e9), dim=1
                        )
                        next_policy_expected_outcome = (
                            next_probabilities[..., None] * next_candidate_outcomes.detach()
                        ).sum(dim=1)
                next_values_by_tls = {
                    str(next_observation["tls_id"]): value
                    for next_observation, value in zip(
                        next_obs,
                        next_critic_result["values"].detach().float(),
                    )
                }
                missing_next_values = [tls_id for tls_id in tls_ids if tls_id not in next_values_by_tls]
                if missing_next_values:
                    raise RuntimeError(
                        "Missing next critic values for TLS ids: " + ",".join(missing_next_values)
                    )
                next_values_detached = torch.stack(
                    [next_values_by_tls[tls_id] for tls_id in tls_ids],
                    dim=0,
                )
            if needs_vector_outcome_td:
                if candidate_dynamics_target is None or next_policy_expected_outcome is None:
                    raise RuntimeError("vector TD target inputs were not constructed.")
                candidate_dynamics_target = _build_vector_outcome_td_target(
                    immediate_target=candidate_dynamics_target,
                    next_policy_expected_outcome=next_policy_expected_outcome,
                    done_mask=torch.full(
                        (int(candidate_dynamics_target.shape[0]),),
                        bool(terminal_step),
                        device=candidate_dynamics_target.device,
                        dtype=torch.bool,
                    ),
                    gamma=float(gamma),
                )
                candidate_dynamics_target_semantics = "global_vector_td_v1"
            return_diagnostics: dict[str, Any] = {}
            update_result = None
            update_performed = False
            advantage_abs_mean = 0.0
            step_summary = {
                **counts,
                "logits_nan_count": int(torch.isnan(logits).sum()),
                "logits_inf_count": int(torch.isinf(logits).sum()),
                "values_nan_count": int(torch.isnan(values).sum()),
                "values_inf_count": int(torch.isinf(values).sum()),
                "total_loss": 0.0,
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "entropy_mean": float(_sampled_action_entropy.detach().float().mean().item()),
                "mean_reward": float(np.mean(rewards)) if rewards.size else 0.0,
                "mean_advantage": 0.0,
                "actor_grad_norm": 0.0,
                "critic_grad_norm": 0.0,
                "actor_parameter_delta_abs_sum": 0.0,
                "critic_parameter_delta_abs_sum": 0.0,
                "training_smoke_success": bool(
                    int(counts.get("transition_count", 0)) > 0
                    and int(counts.get("dispatch_success_count", 0))
                    == int(counts.get("transition_count", 0))
                    and int(counts.get("next_observation_valid_count", 0))
                    == int(counts.get("transition_count", 0))
                    and int(counts.get("non_transition_dispatch_mismatch_count", 0)) == 0
                    and int(torch.isnan(logits).sum()) == 0
                    and int(torch.isinf(logits).sum()) == 0
                    and int(torch.isnan(values).sum()) == 0
                    and int(torch.isinf(values).sum()) == 0
                ),
            }
            reward_return_seconds += time.perf_counter() - reward_return_start
            training_update_start = time.perf_counter()
            pregate_movement_stats_by_tls = None
            if pregate_shadow_diagnostics_dir:
                pregate_movement_stats_by_tls = _build_candidate_level_movement_stats_by_tls(
                    tls_ids=tls_ids,
                    tls_static_contexts=tls_static_contexts,
                    lane_metric_snapshot=lane_metric_snapshot_before,
                    movement_service_age_by_tls=movement_service_age_by_tls,
                )
            if rollout_enabled:
                rollout_item = {
                        "logits": logits,
                        "values": values,
                        "values_detached": values_detached,
                        "selected_action_values": (
                            selected_action_values.detach()
                            if selected_action_values is not None
                            else torch.zeros_like(values_detached)
                        ),
                        "selected_action_value_aux_loss_weight": float(selected_action_value_aux_loss_weight),
                        "executed_action_advantages": (
                            executed_action_advantages
                            if executed_action_advantages is not None
                            else None
                        ),
                        "executed_action_advantage_loss_weight": float(
                            executed_action_advantage_loss_weight
                        ),
                        "selected_candidate_advantages": (
                            selected_candidate_advantages
                            if selected_candidate_advantages is not None
                            else None
                        ),
                        "selected_candidate_advantage_loss_mask": (
                            selected_candidate_advantage_loss_mask.to(
                                logits.device
                            )
                        ),
                        "selected_candidate_advantage_loss_weight": float(
                            selected_candidate_advantage_loss_weight
                        ),
                        "selected_joint_action_values": (
                            selected_joint_action_values
                            if selected_joint_action_values is not None
                            else None
                        ),
                        "selected_joint_action_value_loss_weight": float(
                            selected_joint_action_value_loss_weight
                        ),
                        "candidate_advantage_spread_mean": float(
                            candidate_advantage_spread_mean
                        ),
                        "policy_advantage_source": policy_advantage_source,
                        "candidate_action_values": candidate_action_values if candidate_action_values is not None else None,
                        "counterfactual_candidate_advantages": counterfactual_candidate_advantages if counterfactual_candidate_advantages is not None else None,
                        "bounded_residual_logits": actor_forward_outputs.get("bounded_residual_logits"),
                        "residual_saturation_penalty_weight": float(normalized_residual_saturation_penalty_weight),
                        "residual_saturation_threshold": float(normalized_residual_saturation_threshold),
                        "candidate_dynamics_pred": (
                            None
                            if str(candidate_structure_variant)
                            .strip()
                            .lower()
                            == V115_VARIANT
                            else candidate_dynamics_pred
                            if candidate_dynamics_pred is not None
                            else None
                        ),
                        "movement_factual_pred": movement_factual_pred if movement_factual_pred is not None else None,
                        "movement_baseline_response_pred": (
                            actor_forward_outputs.get("movement_baseline_response_pred")
                        ),
                        "ema_movement_factual_pred": (
                            actor_forward_outputs.get("ema_movement_factual_pred")
                        ),
                        "ema_movement_baseline_response_pred": (
                            actor_forward_outputs.get(
                                "ema_movement_baseline_response_pred"
                            )
                        ),
                        "candidate_dynamics_target": candidate_dynamics_target.detach() if candidate_dynamics_target is not None else None,
                        "candidate_dynamics_valid_mask": candidate_dynamics_valid_mask.detach() if candidate_dynamics_valid_mask is not None else None,
                        "candidate_dynamics_target_semantics": candidate_dynamics_target_semantics,
                        "candidate_dynamics_aux_loss_weight": float(normalized_candidate_dynamics_aux_loss_weight),
                        "candidate_action_q_loss_weight": float(normalized_candidate_action_q_loss_weight),
                        "candidate_action_q_target_mode": critic_result.get("candidate_action_q_target_mode", "return"),
                        "candidate_advantage_actor_loss_weight": float(normalized_candidate_advantage_actor_loss_weight),
                        "candidate_distill_kl_loss_weight": float(normalized_candidate_distill_kl_loss_weight),
                        "candidate_distill_temperature": float(normalized_candidate_distill_temperature),
                        "candidate_distill_calibration_mode": normalized_candidate_distill_calibration_mode,
                        "candidate_distill_calibration_min_scale": float(normalized_candidate_distill_calibration_min_scale),
                        "execution_match_weight": execution_match_weight_tensor.detach(),
                        "selected_candidate_quality_pred": selected_candidate_quality_pred,
                        "selected_candidate_quality_target": selected_candidate_quality_target.detach(),
                        "selected_candidate_quality_aux_loss_weight": float(selected_candidate_quality_aux_loss_weight),
                        "unicomm_arrival_pred": unicomm_arrival_pred.detach() if unicomm_arrival_pred is not None else None,
                        "unicomm_arrival_target": unicomm_arrival_target.detach() if unicomm_arrival_target is not None else None,
                        "unicomm_arrival_valid_mask": unicomm_arrival_valid_mask.detach() if unicomm_arrival_valid_mask is not None else None,
                        "unicomm_aux_loss_weight": float(unicomm_aux_loss_weight),
                        "candidate_quality_rank_targets": candidate_quality_rank_targets.detach() if candidate_quality_rank_targets is not None else None,
                        "candidate_quality_rank_mask": candidate_quality_rank_mask.detach() if candidate_quality_rank_mask is not None else None,
                        "candidate_quality_rank_diagnostics": dict(candidate_quality_rank_diagnostics),
                        "candidate_quality_rank_loss_weight": float(normalized_candidate_quality_rank_loss_weight),
                        "candidate_quality_rank_temperature": float(normalized_candidate_quality_rank_temperature),
                        "cand_mask": action_selection_mask,
                        "agent_mask": agent_mask,
                        "learning_action_idx": learning_action_idx.to(logits.device),
                        "executed_action_valid_mask": learning_action_valid_mask.to(
                            logits.device
                        ),
                        "learning_action_valid_mask": final_actor_loss_mask.to(logits.device),
                        "rewards": torch.as_tensor(rewards, dtype=torch.float32),
                        "done_flags": torch.as_tensor(done_flags, dtype=torch.bool),
                        "counts": counts,
                        "movement_tokens": t["movement_tokens"].detach(),
                        "movement_token_mask": t["movement_token_mask"].detach(),
                        "cand_feat": t["cand_feat"].detach(),
                        "actor_cand_mask": t["cand_mask"].detach(),
                        "candidate_movement_mask": t["candidate_movement_mask"].detach(),
                        "candidate_movement_relation": t["candidate_movement_relation"].detach(),
                        "traffic_risk_proxy": candidate_level_traffic_proxy,
                        "candidate_scoring_profile": str(normalized_candidate_scoring_profile),
                        "lambda_quality": float(normalized_lambda_quality),
                        "candidate_scoring_diagnostics": dict(adapter_diagnostics),
                        "tls_ids": list(tls_ids),
                        "decision_step": int(decision_count),
                        "candidate_phase_ids": t["candidate_phase_ids"].detach(),
                        "selected_sumo_phase_ids": phase_id.detach(),
                        "current_phase_ids": torch.as_tensor([int(current_phase_by_tls.get(str(tls_id), int(phase_id[idx].item()))) for idx, tls_id in enumerate(tls_ids)], dtype=torch.long, device=phase_id.device),
                        "rollout_selected_logprob": torch.as_tensor(_sampled_action_log_prob, dtype=torch.float32, device=logits.device),
                        "v160_hold_phase_action_idx": action_idx.detach().long(),
                        "v160_hold_action_idx": hold_sample["action_idx"].detach().long(),
                        "v160_hold_old_logprob": hold_sample["old_logprob"].detach().float(),
                        "v160_hold_action_valid_mask": hold_action_valid_mask.detach().bool(),
                        "v160_selected_hold_intervals": hold_sample["requested_intervals"].detach().long(),
                        "movement_stats_by_tls": dict(pregate_movement_stats_by_tls or {}),
                    }
                if "temporal_context_tokens" in t:
                    rollout_item["temporal_context_tokens"] = t["temporal_context_tokens"].detach()
                if "native_transition_context" in t:
                    rollout_item["native_transition_context"] = t["native_transition_context"].detach()
                for one_hop_key in (
                    "one_hop_compatibility_any",
                    "one_hop_compatibility_protected",
                    "one_hop_current_acceptance_any",
                    "one_hop_current_acceptance_protected",
                    "one_hop_signal_coverage",
                ):
                    if one_hop_key in t:
                        rollout_item[one_hop_key] = t[one_hop_key].detach()
                if "candidate_movement_context" in t:
                    rollout_item["candidate_movement_context"] = t["candidate_movement_context"].detach()
                if "actor_context" in t:
                    rollout_item["actor_context"] = t["actor_context"].detach()
                if "candidate_downstream_movement_mask" in t:
                    rollout_item["candidate_downstream_movement_mask"] = t["candidate_downstream_movement_mask"].detach()
                if event_next_movement_tokens is not None:
                    rollout_item["next_movement_tokens"] = event_next_movement_tokens
                    rollout_item[
                        "next_movement_token_mask"
                    ] = event_next_movement_token_mask
                rollout_buffer.append(rollout_item)
                if (
                    len(rollout_buffer) >= int(normalized_rollout_update_steps)
                    or terminal_step
                ):
                    chunk_length = len(rollout_buffer)
                    rollout_traffic_risk_proxy = _summarize_rollout_traffic_risk_proxy(rollout_buffer)
                    rollout_update = _run_rollout_chunk_update(
                        rollout_buffer=rollout_buffer,
                        candidate_structure_variant=candidate_structure_variant,
                        next_values=next_values_detached,
                        actor=actor,
                        critic=critic,
                        actor_optimizer=actor_optimizer,
                        critic_optimizer=critic_optimizer,
                        entropy_coef=entropy_coef,
                        value_coef=value_coef,
                        return_mode=normalized_return_mode,
                        advantage_policy_transform=normalized_advantage_policy_transform,
                        critic_target_profile=normalized_critic_target_profile,
                        standardize_actor_loss_scale=float(normalized_standardize_actor_loss_scale),
                        policy_update_mode=normalized_policy_update_mode,
                        ppo_clip_coef=float(normalized_ppo_clip_coef),
                        ppo_epochs=int(normalized_ppo_epochs),
                        enable_logit_delta_trust_region=bool(enable_logit_delta_trust_region),
                        max_logit_delta_mean=float(max_logit_delta_mean),
                        max_top1_changed_rate=float(max_top1_changed_rate),
                        trust_region_retry_scales=trust_region_retry_scales,
                        enable_soft_logit_trust_region=bool(enable_soft_logit_trust_region),
                        soft_trust_region_mode=str(soft_trust_region_mode),
                        soft_max_logit_delta_mean=float(soft_max_logit_delta_mean),
                        soft_max_top1_changed_rate=float(soft_max_top1_changed_rate),
                        soft_max_policy_kl_mean=float(soft_max_policy_kl_mean),
                        soft_param_interpolation_alphas=soft_param_interpolation_alphas,
                        soft_trust_region_max_skip_rate=float(soft_trust_region_max_skip_rate),
                        soft_threshold_profile=str(soft_threshold_profile),
                        soft_trust_region_reference_mode=str(soft_trust_region_reference_mode),
                        traffic_aware_acceptance=bool(traffic_aware_acceptance),
                        enable_pure_margin_bounded_route=bool(enable_pure_margin_bounded_route),
                        candidate_action_q_loss_weight=float(normalized_candidate_action_q_loss_weight),
                        candidate_advantage_actor_loss_weight=float(normalized_candidate_advantage_actor_loss_weight),
                        candidate_dynamics_aux_loss_weight=float(normalized_candidate_dynamics_aux_loss_weight),
                        candidate_distill_kl_loss_weight=float(normalized_candidate_distill_kl_loss_weight),
                        candidate_distill_temperature=float(normalized_candidate_distill_temperature),
                        candidate_distill_calibration_mode=normalized_candidate_distill_calibration_mode,
                        candidate_distill_calibration_min_scale=float(normalized_candidate_distill_calibration_min_scale),
                        execution_mismatch_distill_weight=float(normalized_execution_mismatch_distill_weight),
                        residual_saturation_penalty_weight=float(normalized_residual_saturation_penalty_weight),
                        residual_saturation_threshold=float(normalized_residual_saturation_threshold),
                        semantic_update_guard_version=semantic_update_guard_version,
                        semantic_update_guard_mode=semantic_update_guard_mode,
                        traffic_risk_before=last_traffic_risk_proxy,
                        traffic_risk_after=rollout_traffic_risk_proxy,
                        gamma=float(gamma),
                        n_step=int(n_step),
                        gae_lambda=float(gae_lambda),
                        critic_uses_global_context=bool(
                            critic_result["diagnostics"].get(
                                "critic_uses_global_context",
                                False,
                            )
                        ),
                        enable_update_safety=bool(enable_update_safety),
                        actor_update_safety_profile=normalized_actor_update_safety_profile,
                        late_margin_soft_start_episode=int(normalized_late_margin_soft_start_episode),
                        late_margin_actor_loss_scale=float(normalized_late_margin_actor_loss_scale),
                        late_logit_margin_threshold_multiplier=float(normalized_late_logit_margin_threshold_multiplier),
                        min_actor_loss_valid_rate=float(min_actor_loss_valid_rate),
                        max_advantage_std=float(max_advantage_std),
                        max_critic_loss_for_actor_update=float(max_critic_loss_for_actor_update),
                        max_top2_logit_margin_mean=float(max_top2_logit_margin_mean),
            max_return_std=max_return_std,
            max_mean_abs_logit_delta=max_mean_abs_logit_delta,
            max_top1_action_change_rate=max_top1_action_change_rate,
            actor_grad_clip_norm=actor_grad_clip_norm,
            critic_grad_clip_norm=critic_grad_clip_norm,
                        skip_actor_update_on_unsafe_rollout=bool(skip_actor_update_on_unsafe_rollout),
                        critic_update_on_unsafe_rollout=bool(critic_update_on_unsafe_rollout),
                        top2_logit_margin_mean=_mean_scalar(top2_logit_margin_mean_values),
                        freeze_actor_updates=bool(freeze_actor_updates),
                        read_only_event_preflight=bool(read_only_event_preflight),
                        enable_actor_update_accumulator=bool(enable_actor_update_accumulator),
                        actor_update_accumulator=actor_update_accumulator,
                        min_actor_valid_samples_per_update=int(min_actor_valid_samples_per_update),
                        max_actor_accumulated_rollouts=int(max_actor_accumulated_rollouts),
                        enable_collapse_diagnostics=bool(enable_collapse_diagnostics),
                        episode=int(train_episode),
                        rollout_index=int(rollout_update_count),
                        rollout_start_decision=max(0, int(decision_count) - int(chunk_length) + 1),
                        rollout_end_decision=int(decision_count),
                        pregate_shadow_diagnostics_dir=pregate_shadow_diagnostics_dir,
                        pregate_run_id=determinism_run_label_value,
                        pregate_group=(determinism_run_label_value.split("_seed", 1)[0] if "_seed" in determinism_run_label_value else determinism_experiment_group_value),
                        pregate_seed=int(base_seed),
                        accepted_update_direction_audit=bool(accepted_update_direction_audit),
                    )
                    update_result = rollout_update["update_result"]
                    rollout_update_summary = rollout_update["update_summary"]
                    current_step_ok = bool(step_summary.get("training_smoke_success", False))
                    step_summary.update(
                        {
                            "total_loss": float(rollout_update_summary.get("total_loss", 0.0)),
                            "actor_loss": float(rollout_update_summary.get("actor_loss", 0.0)),
                            "critic_loss": float(rollout_update_summary.get("critic_loss", 0.0)),
                            "critic_loss_raw": float(rollout_update_summary.get("critic_loss_raw", rollout_update_summary.get("critic_loss", 0.0))),
                            "critic_target_profile": str(rollout_update_summary.get("critic_target_profile", normalized_critic_target_profile)),
                            "critic_target_center": float(rollout_update_summary.get("critic_target_center", 0.0)),
                            "critic_target_scale": float(rollout_update_summary.get("critic_target_scale", 1.0)),
                            "critic_target_fallback": str(rollout_update_summary.get("critic_target_fallback", "")),
                            "selected_action_value_aux_loss": float(
                                rollout_update_summary.get("selected_action_value_aux_loss", 0.0)
                            ),
                            "selected_action_value_aux_loss_weight": float(
                                rollout_update_summary.get("selected_action_value_aux_loss_weight", 0.0)
                            ),
                            "selected_action_value_aux_loss_valid_count": int(
                                rollout_update_summary.get("selected_action_value_aux_loss_valid_count", 0)
                            ),
                            "executed_action_advantage_loss": float(rollout_update_summary.get("executed_action_advantage_loss", 0.0)),
                            "executed_action_advantage_loss_weight": float(rollout_update_summary.get("executed_action_advantage_loss_weight", 0.0)),
                            "executed_action_advantage_loss_valid_count": int(rollout_update_summary.get("executed_action_advantage_loss_valid_count", 0)),
                            "executed_action_advantage_pred_mean": float(rollout_update_summary.get("executed_action_advantage_pred_mean", 0.0)),
                            "executed_action_advantage_pred_std": float(rollout_update_summary.get("executed_action_advantage_pred_std", 0.0)),
                            "executed_action_advantage_target_mean": float(rollout_update_summary.get("executed_action_advantage_target_mean", 0.0)),
                            "executed_action_advantage_target_std": float(rollout_update_summary.get("executed_action_advantage_target_std", 0.0)),
                            "executed_action_advantage_target_correlation": float(rollout_update_summary.get("executed_action_advantage_target_correlation", 0.0)),
                            "executed_action_advantage_mae": float(rollout_update_summary.get("executed_action_advantage_mae", 0.0)),
                            **_selected_candidate_advantage_summary_fields(
                                rollout_update_summary
                            ),
                            **_selected_joint_dueling_summary_fields(
                                rollout_update_summary
                            ),
                            "actor_advantage_source": str(rollout_update_summary.get("actor_advantage_source", "state_value_residual")),
                            "candidate_action_q_loss": float(rollout_update_summary.get("candidate_action_q_loss", 0.0)),
                            "candidate_action_q_loss_weight": float(rollout_update_summary.get("candidate_action_q_loss_weight", 0.0)),
                            "candidate_action_q_loss_valid_count": int(rollout_update_summary.get("candidate_action_q_loss_valid_count", 0)),
                            "candidate_action_q_td_abs_mean": float(rollout_update_summary.get("candidate_action_q_td_abs_mean", 0.0)),
                            "candidate_action_q_target_std": float(rollout_update_summary.get("candidate_action_q_target_std", 0.0)),
                            "candidate_action_q_target_correlation": float(rollout_update_summary.get("candidate_action_q_target_correlation", 0.0)),
                            "candidate_action_q_spread_mean": float(rollout_update_summary.get("candidate_action_q_spread_mean", 0.0)),
                            "candidate_advantage_spread_mean": float(rollout_update_summary.get("candidate_advantage_spread_mean", 0.0)),
                            "candidate_dynamics_aux_loss": float(rollout_update_summary.get("candidate_dynamics_aux_loss", 0.0)),
                            "candidate_dynamics_aux_loss_weight": float(rollout_update_summary.get("candidate_dynamics_aux_loss_weight", 0.0)),
                            "candidate_dynamics_aux_loss_valid_count": int(rollout_update_summary.get("candidate_dynamics_aux_loss_valid_count", 0)),
                            "candidate_dynamics_aux_total_loss_ratio": float(rollout_update_summary.get("candidate_dynamics_aux_total_loss_ratio", 0.0)),
                            "candidate_dynamics_gradient_owner": str(rollout_update_summary.get("candidate_dynamics_gradient_owner", "")),
                            "response_head_grad_norm": float(rollout_update_summary.get("response_head_grad_norm", 0.0)),
                            "response_head_parameter_delta_abs_sum": float(rollout_update_summary.get("response_head_parameter_delta_abs_sum", 0.0)),
                            "candidate_dynamics_td_abs_mean": float(rollout_update_summary.get("candidate_dynamics_td_abs_mean", 0.0)),
                            "candidate_completion_td_abs_mean": float(rollout_update_summary.get("candidate_completion_td_abs_mean", 0.0)),
                            "candidate_completion_target_correlation": float(rollout_update_summary.get("candidate_completion_target_correlation", 0.0)),
                            "candidate_completion_spread_mean": float(rollout_update_summary.get("candidate_completion_spread_mean", 0.0)),
                            **{
                                field: float(rollout_update_summary.get(field, 0.0))
                                for field in CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS
                            },
                            "residual_saturation_penalty_loss": float(rollout_update_summary.get("residual_saturation_penalty_loss", 0.0)),
                            "residual_saturation_penalty_weight": float(rollout_update_summary.get("residual_saturation_penalty_weight", 0.0)),
                            "residual_saturation_penalty_total_loss_ratio": float(rollout_update_summary.get("residual_saturation_penalty_total_loss_ratio", 0.0)),
                            "residual_saturation_threshold": float(rollout_update_summary.get("residual_saturation_threshold", 0.0)),
                            "residual_saturation_rate": float(rollout_update_summary.get("residual_saturation_rate", 0.0)),
                            "bounded_residual_abs_mean": float(rollout_update_summary.get("bounded_residual_abs_mean", 0.0)),
                            "candidate_advantage_actor_loss": float(rollout_update_summary.get("candidate_advantage_actor_loss", 0.0)),
                            "candidate_advantage_actor_loss_weight": float(rollout_update_summary.get("candidate_advantage_actor_loss_weight", 0.0)),
                            "candidate_advantage_actor_valid_count": int(rollout_update_summary.get("candidate_advantage_actor_valid_count", 0)),
                            "candidate_advantage_policy_prob_on_q_argmax": float(rollout_update_summary.get("candidate_advantage_policy_prob_on_q_argmax", 0.0)),
                            "policy_prob_on_advantage_argmax": float(rollout_update_summary.get("policy_prob_on_advantage_argmax", 0.0)),
                            "selected_candidate_advantage_percentile": float(rollout_update_summary.get("selected_candidate_advantage_percentile", 0.0)),
                            "candidate_advantage_policy_prob_on_positive_advantage": float(rollout_update_summary.get("candidate_advantage_policy_prob_on_positive_advantage", 0.0)),
                            **_candidate_relative_credit_summary_fields(
                                rollout_update_summary
                            ),
                            "candidate_distill_kl_loss": float(rollout_update_summary.get("candidate_distill_kl_loss", 0.0)),
                            "candidate_distill_kl_loss_weight": float(rollout_update_summary.get("candidate_distill_kl_loss_weight", 0.0)),
                            "candidate_distill_valid_count": int(rollout_update_summary.get("candidate_distill_valid_count", 0)),
                            "candidate_distill_effective_weight_mean": float(rollout_update_summary.get("candidate_distill_effective_weight_mean", 0.0)),
                            "candidate_distill_teacher_entropy": float(rollout_update_summary.get("candidate_distill_teacher_entropy", 0.0)),
                            "candidate_distill_teacher_scale_mean": float(rollout_update_summary.get("candidate_distill_teacher_scale_mean", 0.0)),
                            "candidate_distill_teacher_centered_abs_mean": float(rollout_update_summary.get("candidate_distill_teacher_centered_abs_mean", 0.0)),
                            "candidate_distill_policy_teacher_kl": float(rollout_update_summary.get("candidate_distill_policy_teacher_kl", 0.0)),
                            "candidate_distill_policy_prob_on_teacher_argmax": float(rollout_update_summary.get("candidate_distill_policy_prob_on_teacher_argmax", 0.0)),
                            "execution_match_weight_mean": float(rollout_update_summary.get("execution_match_weight_mean", 0.0)),
                            "selected_candidate_quality_aux_loss": float(
                                rollout_update_summary.get("selected_candidate_quality_aux_loss", 0.0)
                            ),
                            "selected_candidate_quality_aux_loss_weight": float(
                                rollout_update_summary.get("selected_candidate_quality_aux_loss_weight", 0.0)
                            ),
                            "selected_candidate_quality_aux_loss_valid_count": int(
                                rollout_update_summary.get("selected_candidate_quality_aux_loss_valid_count", 0)
                            ),
                            "selected_candidate_quality_aux_pred_std": float(
                                rollout_update_summary.get("selected_candidate_quality_aux_pred_std", 0.0)
                            ),
                            "selected_candidate_quality_aux_target_std": float(
                                rollout_update_summary.get("selected_candidate_quality_aux_target_std", 0.0)
                            ),
                            "unicomm_arrival_pred_loss": float(rollout_update_summary.get("unicomm_arrival_pred_loss", 0.0)),
                            "unicomm_aux_loss_weight": float(rollout_update_summary.get("unicomm_aux_loss_weight", 0.0)),
                            "unicomm_aux_loss_valid_count": int(rollout_update_summary.get("unicomm_aux_loss_valid_count", 0)),
                            "unicomm_aux_total_loss_ratio": float(rollout_update_summary.get("unicomm_aux_total_loss_ratio", 0.0)),
                            "candidate_quality_rank_loss": float(
                                rollout_update_summary.get("candidate_quality_rank_loss", 0.0)
                            ),
                            "candidate_quality_rank_loss_weight": float(
                                rollout_update_summary.get("candidate_quality_rank_loss_weight", 0.0)
                            ),
                            "candidate_quality_rank_valid_count": int(
                                rollout_update_summary.get("candidate_quality_rank_valid_count", 0)
                            ),
                            "candidate_quality_rank_teacher_match_rate": float(
                                rollout_update_summary.get("candidate_quality_rank_teacher_match_rate", 0.0)
                            ),
                            "candidate_quality_rank_policy_prob_on_teacher": float(
                                rollout_update_summary.get("candidate_quality_rank_policy_prob_on_teacher", 0.0)
                            ),
                            "candidate_quality_rank_gap_mean": float(
                                rollout_update_summary.get("candidate_quality_rank_gap_mean", 0.0)
                            ),
                            "candidate_quality_rank_target_source": str(
                                rollout_update_summary.get("candidate_quality_rank_target_source", "")
                            ),
                            "global_candidate_q_valid_candidate_count": int(
                                rollout_update_summary.get("global_candidate_q_valid_candidate_count", 0)
                            ),
                            "global_candidate_q_spread_mean": float(
                                rollout_update_summary.get("global_candidate_q_spread_mean", 0.0)
                            ),
                            "entropy_mean": float(
                                rollout_update_summary.get("entropy_mean", 0.0)
                            ),
                            "mean_reward": float(
                                rollout_update_summary.get("mean_reward", 0.0)
                            ),
                            "mean_advantage": float(
                                rollout_update_summary.get("mean_advantage", 0.0)
                            ),
                            "actor_grad_norm": float(
                                rollout_update_summary.get("actor_grad_norm", 0.0)
                            ),
                            "critic_grad_norm": float(
                                rollout_update_summary.get("critic_grad_norm", 0.0)
                            ),
                            "actor_parameter_delta_abs_sum": float(
                                rollout_update_summary.get(
                                    "actor_parameter_delta_abs_sum",
                                    0.0,
                                )
                            ),
                            "critic_parameter_delta_abs_sum": float(
                                rollout_update_summary.get(
                                    "critic_parameter_delta_abs_sum",
                                    0.0,
                                )
                            ),
                            "actor_loss_valid_count": int(
                                rollout_update_summary.get("actor_loss_valid_count", 0)
                            ),
                            "actor_loss_valid_rate": float(
                                rollout_update_summary.get("actor_loss_valid_rate", 0.0)
                            ),
                            "critic_loss_valid_count": int(
                                rollout_update_summary.get("critic_loss_valid_count", 0)
                            ),
                            "advantage_policy_transform": str(
                                rollout_update_summary.get("advantage_policy_transform", DEFAULT_ADVANTAGE_POLICY_TRANSFORM)
                            ),
                            "policy_update_mode": str(
                                rollout_update_summary.get("policy_update_mode", normalized_policy_update_mode)
                            ),
                            "ppo_clip_coef": float(
                                rollout_update_summary.get("ppo_clip_coef", normalized_ppo_clip_coef)
                            ),
                            "ppo_epochs": int(
                                rollout_update_summary.get("ppo_epochs", normalized_ppo_epochs)
                            ),
                            "ppo_ratio_mean": float(
                                rollout_update_summary.get("ppo_ratio_mean", 1.0)
                            ),
                            "ppo_clip_fraction": float(
                                rollout_update_summary.get("ppo_clip_fraction", 0.0)
                            ),
                            "ppo_approx_kl_mean": float(
                                rollout_update_summary.get("ppo_approx_kl_mean", 0.0)
                            ),
                            "raw_actor_advantage_mean": float(
                                rollout_update_summary.get("raw_actor_advantage_mean", 0.0)
                            ),
                            "raw_actor_advantage_std": float(
                                rollout_update_summary.get("raw_actor_advantage_std", 0.0)
                            ),
                            "raw_actor_advantage_abs_mean": float(
                                rollout_update_summary.get("raw_actor_advantage_abs_mean", 0.0)
                            ),
                            "policy_actor_advantage_mean": float(
                                rollout_update_summary.get("policy_actor_advantage_mean", 0.0)
                            ),
                            "policy_actor_advantage_std": float(
                                rollout_update_summary.get("policy_actor_advantage_std", 0.0)
                            ),
                            "policy_actor_advantage_abs_mean": float(
                                rollout_update_summary.get("policy_actor_advantage_abs_mean", 0.0)
                            ),
                            "advantage_transform_fallback": str(
                                rollout_update_summary.get("advantage_transform_fallback", "")
                            ),
                            "advantage_transform_valid_count": int(
                                rollout_update_summary.get("advantage_transform_valid_count", 0)
                            ),
                            "training_smoke_success": bool(
                                current_step_ok
                                and rollout_update_summary.get(
                                    "training_smoke_success",
                                    False,
                                )
                            ),
                        }
                    )
                    safety_diag = dict(rollout_update.get("update_safety", {}))
                    rollout_update_safe_values.append(1.0 if bool(safety_diag.get("rollout_update_safe", True)) else 0.0)
                    late_margin_soft_active_values.append(1.0 if bool(safety_diag.get("late_margin_soft_active", False)) else 0.0)
                    actor_loss_scale_applied_values.append(float(safety_diag.get("actor_loss_scale_applied", 1.0) or 1.0))
                    standardize_actor_loss_scale_values.append(float(safety_diag.get("standardize_actor_loss_scale", normalized_standardize_actor_loss_scale) or normalized_standardize_actor_loss_scale))
                    actor_loss_before_scale_values.append(float(safety_diag.get("actor_loss_before_scale", 0.0) or 0.0))
                    actor_loss_after_scale_values.append(float(safety_diag.get("actor_loss_after_scale", 0.0) or 0.0))
                    high_logit_margin_threshold_effective_values.append(float(safety_diag.get("high_logit_margin_threshold_effective", max_top2_logit_margin_mean) or max_top2_logit_margin_mean))
                    if str(safety_diag.get("unsafe_policy_shift_threshold_effective", "")):
                        unsafe_policy_shift_threshold_effective_values.add(str(safety_diag.get("unsafe_policy_shift_threshold_effective", "")))
                    actor_update_skipped_count += int(safety_diag.get("actor_update_skipped_count", 0))
                    actor_update_executed_count += int(safety_diag.get("actor_update_executed_count", 0))
                    actor_update_skip_reason_low_valid_rate += int(safety_diag.get("actor_update_skip_reason_low_valid_rate", 0))
                    actor_update_skip_reason_low_valid_count += int(safety_diag.get("actor_update_skip_reason_low_valid_count", 0))
                    actor_update_skip_reason_high_advantage_std += int(safety_diag.get("actor_update_skip_reason_high_advantage_std", 0))
                    actor_update_skip_reason_high_return_std += int(safety_diag.get("actor_update_skip_reason_high_return_std", 0))
                    actor_update_skip_reason_high_critic_loss += int(safety_diag.get("actor_update_skip_reason_high_critic_loss", 0))
                    actor_update_skip_reason_high_logit_margin += int(safety_diag.get("actor_update_skip_reason_high_logit_margin", 0))
                    actor_update_skip_reason_high_logit_delta += int(safety_diag.get("actor_update_skip_reason_high_logit_delta", 0))
                    actor_update_skip_reason_high_action_change += int(safety_diag.get("actor_update_skip_reason_high_action_change", 0))
                    actor_update_skip_reason_nan_inf += int(safety_diag.get("actor_update_skip_reason_nan_inf", 0))
                    if str(safety_diag.get("actor_update_skip_reasons", "")):
                        actor_update_skip_reasons_seen.update(part for part in str(safety_diag.get("actor_update_skip_reasons", "")).split(";") if part)
                    semantic_guard_csv_latest = semantic_guard_csv_diagnostics(safety_diag)
                    critic_update_continued_count += int(safety_diag.get("critic_update_continued_count", 0))
                    actor_update_safety_row = dict(rollout_update.get("actor_update_safety_row", {}))
                    actor_update_accumulator_row = dict(rollout_update.get("actor_update_accumulator_row", {}))
                    accepted_update_batch_rows = list(rollout_update.get("accepted_update_batch_sample_rows", []))
                    accepted_update_runtime_row = rollout_update.get("accepted_update_runtime_trace_row")
                    localized_target_gap_rows = list(rollout_update.get("localized_target_gap_trace_rows", []))
                    localized_module_gap_rows = list(rollout_update.get("localized_module_gap_shapley_rows", []))
                    collapse_row = rollout_update.get("collapse_row")
                    if collapse_row and collapse_diagnostics_csv:
                        append_csv_rows(collapse_diagnostics_csv, COLLAPSE_ROLLOUT_DIAGNOSTIC_FIELDS, [collapse_row])
                    if actor_update_safety_csv and actor_update_safety_row:
                        append_csv_rows(actor_update_safety_csv, ACTOR_UPDATE_SAFETY_FIELDS, [actor_update_safety_row])
                    logit_trust_region_trace_rows = list(rollout_update.get("logit_trust_region_trace_rows", []))
                    if logit_trust_region_update_trace_csv and logit_trust_region_trace_rows:
                        append_csv_rows(logit_trust_region_update_trace_csv, LOGIT_TRUST_REGION_UPDATE_TRACE_FIELDS, logit_trust_region_trace_rows)
                    soft_trust_region_trace_rows = list(rollout_update.get("soft_trust_region_trace_rows", []))
                    if soft_trust_region_update_trace_csv and soft_trust_region_trace_rows:
                        append_csv_rows(soft_trust_region_update_trace_csv, SOFT_TRUST_REGION_UPDATE_TRACE_FIELDS, soft_trust_region_trace_rows)
                    if actor_update_accumulator_csv and actor_update_accumulator_row:
                        append_csv_rows(actor_update_accumulator_csv, ACTOR_UPDATE_ACCUMULATOR_FIELDS, [actor_update_accumulator_row])
                    accepted_update_is_runtime_commit = (
                        isinstance(accepted_update_runtime_row, dict)
                        and int(accepted_update_runtime_row.get("actor_update_executed", 0) or 0) == 1
                    )
                    accepted_update_executed_increment = int(
                        actor_update_safety_row.get("actor_update_executed_count", 0) or 0
                    )
                    if bool(accepted_update_direction_audit) and accepted_update_executed_increment > 0:
                        accepted_update_actor_hook_enter_count += 1
                        accepted_update_runtime_accepted_count += accepted_update_executed_increment
                    if accepted_update_is_runtime_commit:
                        if accepted_update_batch_rows:
                            accepted_update_batch_sample_rows_all.extend(accepted_update_batch_rows)
                        accepted_update_runtime_trace_rows_all.append(dict(accepted_update_runtime_row))
                        if localized_target_gap_rows:
                            localized_target_gap_trace_rows_all.extend(localized_target_gap_rows)
                        if localized_module_gap_rows:
                            localized_module_gap_shapley_rows_all.extend(localized_module_gap_rows)
                    mean_abs_logit_delta_values.append(float(actor_update_safety_row.get("mean_abs_logit_delta", 0.0) or 0.0))
                    mean_abs_value_delta_values.append(float(rollout_update.get("update_summary", {}).get("mean_abs_value_delta", 0.0) or 0.0))
                    top1_action_change_rate_values.append(float(actor_update_safety_row.get("top1_action_change_rate", 0.0) or 0.0))
                    unsafe_policy_shift_count += int(1 if actor_update_safety_row.get("unsafe_policy_shift", False) else 0)
                    actor_accumulated_rollouts_values.append(float(actor_update_accumulator_row.get("actor_accumulated_rollouts", 0) or 0))
                    actor_accumulated_valid_samples_values.append(float(actor_update_accumulator_row.get("actor_accumulated_valid_samples", 0) or 0))
                    actor_update_from_accumulator_count += int(1 if actor_update_accumulator_row.get("actor_update_from_accumulator", False) else 0)
                    actor_update_low_sample_count += int(1 if actor_update_accumulator_row.get("actor_update_low_sample", False) else 0)
                    actor_update_skipped_due_to_zero_valid_samples += int(actor_update_accumulator_row.get("actor_update_skipped_due_to_zero_valid_samples", 0) or 0)
                    actor_updates_per_episode += int(actor_update_accumulator_row.get("actor_updates_per_episode_increment", 0) or 0)
                    critic_updates_per_episode += int(actor_update_accumulator_row.get("critic_updates_per_episode_increment", 0) or 0)
                    return_diagnostics = rollout_update["return_diagnostics"]
                    if _uses_actor_decision_event(candidate_structure_variant):
                        v93_event_update_rows.append(dict(return_diagnostics))
                    advantage_abs_mean = float(rollout_update["advantage_abs_mean"])
                    rollout_update_count += 1
                    optimizer_update_count += 1
                    rollout_transition_count += int(chunk_length)
                    rollout_lengths.append(int(chunk_length))
                    rollout_buffer.clear()
                    last_traffic_risk_proxy = rollout_traffic_risk_proxy
                    update_performed = True
            else:
                target_returns, return_diagnostics = compute_decision_step_return_targets(
                    rewards,
                    values_detached,
                    dones=done_flags,
                    next_values=next_values_detached,
                    return_mode=normalized_return_mode,
                    gamma=float(gamma),
                )
                target_returns = target_returns.to(dtype=torch.float32)
                actor_optimizer.zero_grad(set_to_none=True)
                critic_optimizer.zero_grad(set_to_none=True)
                update_result = run_actor_critic_update_step(
                    logits=logits,
                    values=values,
                    cand_mask=action_selection_mask,
                    action_idx=learning_action_idx,
                    target_returns=target_returns,
                    agent_mask=agent_mask,
                    actor_loss_mask=final_actor_loss_mask,
                    entropy_coef=entropy_coef,
                    value_coef=value_coef,
                    advantage_policy_transform=normalized_advantage_policy_transform,
                    critic_target_profile=normalized_critic_target_profile,
                    actor_loss_scale=float(normalized_standardize_actor_loss_scale),
                    policy_update_mode=normalized_policy_update_mode,
                    rollout_old_logp=torch.as_tensor(_sampled_action_log_prob, dtype=torch.float32, device=logits.device),
                    ppo_clip_coef=normalized_ppo_clip_coef,
                    selected_action_values=selected_action_values,
                    executed_action_advantages=executed_action_advantages,
                    executed_action_advantage_loss_mask=learning_action_valid_mask,
                    executed_action_advantage_loss_weight=float(
                        executed_action_advantage_loss_weight
                    ),
                    selected_candidate_advantages=(
                        selected_candidate_advantages
                    ),
                    selected_candidate_advantage_loss_mask=(
                        selected_candidate_advantage_loss_mask
                    ),
                    selected_candidate_advantage_loss_weight=float(
                        selected_candidate_advantage_loss_weight
                    ),
                    selected_joint_action_values=selected_joint_action_values,
                    selected_joint_action_value_loss_weight=float(
                        selected_joint_action_value_loss_weight
                    ),
                    policy_advantage_source=policy_advantage_source,
                    candidate_action_values=candidate_action_values,
                    counterfactual_candidate_advantages=counterfactual_candidate_advantages,
                    candidate_action_q_loss_weight=float(normalized_candidate_action_q_loss_weight),
                    candidate_action_q_target_mode=str(critic_result.get("candidate_action_q_target_mode", "return")),
                    candidate_advantage_actor_loss_weight=float(normalized_candidate_advantage_actor_loss_weight),
                    candidate_distill_kl_loss_weight=float(normalized_candidate_distill_kl_loss_weight),
                    candidate_distill_temperature=float(normalized_candidate_distill_temperature),
                    candidate_distill_calibration_mode=normalized_candidate_distill_calibration_mode,
                    candidate_distill_calibration_min_scale=float(normalized_candidate_distill_calibration_min_scale),
                    execution_match_weight=execution_match_weight_tensor,
                    selected_action_value_aux_loss_weight=selected_action_value_aux_loss_weight,
                    selected_candidate_quality_pred=selected_candidate_quality_pred,
                    selected_candidate_quality_target=selected_candidate_quality_target,
                    selected_candidate_quality_aux_loss_weight=selected_candidate_quality_aux_loss_weight,
                    candidate_quality_rank_targets=candidate_quality_rank_targets,
                    candidate_quality_rank_mask=candidate_quality_rank_mask,
                    candidate_quality_rank_loss_weight=normalized_candidate_quality_rank_loss_weight,
                    candidate_quality_rank_temperature=normalized_candidate_quality_rank_temperature,
                    candidate_dynamics_pred=candidate_dynamics_pred,
                    candidate_dynamics_target=candidate_dynamics_target,
                    candidate_dynamics_valid_mask=candidate_dynamics_valid_mask,
                    candidate_dynamics_aux_loss_weight=float(normalized_candidate_dynamics_aux_loss_weight),
                    bounded_residual_logits=actor_forward_outputs.get("bounded_residual_logits"),
                    residual_saturation_penalty_weight=float(normalized_residual_saturation_penalty_weight),
                    residual_saturation_threshold=float(normalized_residual_saturation_threshold),
                )
                update_result["candidate_advantage_spread_mean"] = float(
                    candidate_advantage_spread_mean
                )
                update_result["total_loss"].backward()
                actor_grad_norm, actor_grad_finite, actor_grad_nonzero = _grads(actor)
                critic_grad_norm, critic_grad_finite, critic_grad_nonzero = _grads(critic)
                actor_before = [p.detach().clone() for p in actor.parameters()]
                critic_before = [p.detach().clone() for p in critic.parameters()]
                advantage_abs_mean = float(
                    update_result["advantage"].detach().abs().mean().item()
                )
                _step_direct_update_optimizers(
                    actor_optimizer=actor_optimizer,
                    critic_optimizer=critic_optimizer,
                    freeze_actor_updates=bool(freeze_actor_updates),
                )
                actor_delta = sum(
                    float((p.detach() - b).abs().sum())
                    for b, p in zip(actor_before, actor.parameters())
                )
                critic_delta = sum(
                    float((p.detach() - b).abs().sum())
                    for b, p in zip(critic_before, critic.parameters())
                )
                step_summary = summarize_training_update(
                    {
                        **counts,
                        "logits_nan_count": int(torch.isnan(logits).sum()),
                        "logits_inf_count": int(torch.isinf(logits).sum()),
                        "values_nan_count": int(torch.isnan(values).sum()),
                        "values_inf_count": int(torch.isinf(values).sum()),
                        "total_loss": float(update_result["total_loss"].detach()),
                        "actor_loss": float(update_result["actor_loss"].detach()),
                        "critic_loss": float(update_result["critic_loss"].detach()),
                        "critic_loss_raw": float(update_result.get("critic_loss_raw", float(update_result["critic_loss"].detach()))),
                        "critic_target_profile": str(update_result.get("critic_target_profile", DEFAULT_CRITIC_TARGET_PROFILE)),
                        "critic_target_center": float(update_result.get("critic_target_center", 0.0)),
                        "critic_target_scale": float(update_result.get("critic_target_scale", 1.0)),
                        "critic_target_fallback": str(update_result.get("critic_target_fallback", "")),
                        "selected_action_value_aux_loss": float(update_result.get("selected_action_value_aux_loss", update_result["critic_loss"] * 0.0).detach()),
                        "selected_action_value_aux_loss_weight": float(update_result.get("selected_action_value_aux_loss_weight", 0.0)),
                        "selected_action_value_aux_loss_valid_count": int(update_result.get("selected_action_value_aux_loss_valid_count", 0)),
                        "executed_action_advantage_loss": float(update_result.get("executed_action_advantage_loss", update_result["critic_loss"] * 0.0).detach()),
                        "executed_action_advantage_loss_weight": float(update_result.get("executed_action_advantage_loss_weight", 0.0)),
                        "executed_action_advantage_loss_valid_count": int(update_result.get("executed_action_advantage_loss_valid_count", 0)),
                        "executed_action_advantage_pred_mean": float(update_result.get("executed_action_advantage_pred_mean", 0.0)),
                        "executed_action_advantage_pred_std": float(update_result.get("executed_action_advantage_pred_std", 0.0)),
                        "executed_action_advantage_target_mean": float(update_result.get("executed_action_advantage_target_mean", 0.0)),
                        "executed_action_advantage_target_std": float(update_result.get("executed_action_advantage_target_std", 0.0)),
                        "executed_action_advantage_target_correlation": float(update_result.get("executed_action_advantage_target_correlation", 0.0)),
                        "executed_action_advantage_mae": float(update_result.get("executed_action_advantage_mae", 0.0)),
                        "selected_candidate_advantage_loss": float(update_result.get("selected_candidate_advantage_loss", update_result["critic_loss"] * 0.0).detach()),
                        "selected_candidate_advantage_loss_weight": float(update_result.get("selected_candidate_advantage_loss_weight", 0.0)),
                        "selected_candidate_advantage_loss_valid_count": int(update_result.get("selected_candidate_advantage_loss_valid_count", 0)),
                        "selected_candidate_advantage_pred_mean": float(update_result.get("selected_candidate_advantage_pred_mean", 0.0)),
                        "selected_candidate_advantage_pred_std": float(update_result.get("selected_candidate_advantage_pred_std", 0.0)),
                        "selected_candidate_advantage_target_mean": float(update_result.get("selected_candidate_advantage_target_mean", 0.0)),
                        "selected_candidate_advantage_target_std": float(update_result.get("selected_candidate_advantage_target_std", 0.0)),
                        "selected_candidate_advantage_target_correlation": float(update_result.get("selected_candidate_advantage_target_correlation", 0.0)),
                        "selected_candidate_advantage_mae": float(update_result.get("selected_candidate_advantage_mae", 0.0)),
                        "selected_joint_action_value_loss": float(update_result.get("selected_joint_action_value_loss", update_result["critic_loss"] * 0.0).detach()),
                        "selected_joint_action_value_loss_weight": float(update_result.get("selected_joint_action_value_loss_weight", 0.0)),
                        "selected_joint_action_value_loss_valid_count": int(update_result.get("selected_joint_action_value_loss_valid_count", 0)),
                        "selected_joint_action_value_pred_mean": float(update_result.get("selected_joint_action_value_pred_mean", 0.0)),
                        "selected_joint_action_value_pred_std": float(update_result.get("selected_joint_action_value_pred_std", 0.0)),
                        "selected_joint_action_value_target_mean": float(update_result.get("selected_joint_action_value_target_mean", 0.0)),
                        "selected_joint_action_value_target_std": float(update_result.get("selected_joint_action_value_target_std", 0.0)),
                        "selected_joint_action_value_target_correlation": float(update_result.get("selected_joint_action_value_target_correlation", 0.0)),
                        "selected_joint_action_value_mae": float(update_result.get("selected_joint_action_value_mae", 0.0)),
                        "effective_state_value_loss_weight": float(update_result.get("effective_state_value_loss_weight", value_coef)),
                        "actor_advantage_source": str(update_result.get("actor_advantage_source", "state_value_residual")),
                        "candidate_action_q_loss": float(update_result.get("candidate_action_q_loss", update_result["critic_loss"] * 0.0).detach()),
                        "candidate_action_q_loss_weight": float(update_result.get("candidate_action_q_loss_weight", 0.0)),
                        "candidate_action_q_loss_valid_count": int(update_result.get("candidate_action_q_loss_valid_count", 0)),
                        "candidate_action_q_td_abs_mean": float(update_result.get("candidate_action_q_td_abs_mean", 0.0)),
                        "candidate_action_q_target_std": float(update_result.get("candidate_action_q_target_std", 0.0)),
                        "candidate_action_q_target_correlation": float(update_result.get("candidate_action_q_target_correlation", 0.0)),
                        "candidate_action_q_spread_mean": float(update_result.get("candidate_action_q_spread_mean", 0.0)),
                        "candidate_advantage_spread_mean": float(update_result.get("candidate_advantage_spread_mean", 0.0)),
                        "candidate_dynamics_aux_loss": float(update_result.get("candidate_dynamics_aux_loss", update_result["critic_loss"] * 0.0).detach()),
                        "candidate_dynamics_aux_loss_weight": float(update_result.get("candidate_dynamics_aux_loss_weight", 0.0)),
                        "candidate_dynamics_aux_loss_valid_count": int(update_result.get("candidate_dynamics_aux_loss_valid_count", 0)),
                        "candidate_dynamics_aux_total_loss_ratio": float(update_result.get("candidate_dynamics_aux_total_loss_ratio", 0.0)),
                        "candidate_dynamics_td_abs_mean": float(update_result.get("candidate_dynamics_td_abs_mean", 0.0)),
                        "candidate_completion_td_abs_mean": float(update_result.get("candidate_completion_td_abs_mean", 0.0)),
                        "candidate_completion_target_correlation": float(update_result.get("candidate_completion_target_correlation", 0.0)),
                        "candidate_completion_spread_mean": float(update_result.get("candidate_completion_spread_mean", 0.0)),
                        **{
                            field: float(update_result.get(field, 0.0))
                            for field in CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS
                        },
                        "residual_saturation_penalty_loss": float(update_result.get("residual_saturation_penalty_loss", update_result["actor_loss"] * 0.0).detach()),
                        "residual_saturation_penalty_weight": float(update_result.get("residual_saturation_penalty_weight", 0.0)),
                        "residual_saturation_penalty_total_loss_ratio": float(update_result.get("residual_saturation_penalty_total_loss_ratio", 0.0)),
                        "residual_saturation_threshold": float(update_result.get("residual_saturation_threshold", 0.0)),
                        "residual_saturation_rate": float(update_result.get("residual_saturation_rate", 0.0)),
                        "bounded_residual_abs_mean": float(update_result.get("bounded_residual_abs_mean", 0.0)),
                        "candidate_advantage_actor_loss": float(update_result.get("candidate_advantage_actor_loss", update_result["actor_loss"] * 0.0).detach()),
                        "candidate_advantage_actor_loss_weight": float(update_result.get("candidate_advantage_actor_loss_weight", 0.0)),
                        "candidate_advantage_actor_valid_count": int(update_result.get("candidate_advantage_actor_valid_count", 0)),
                        "candidate_advantage_policy_prob_on_q_argmax": float(update_result.get("candidate_advantage_policy_prob_on_q_argmax", 0.0)),
                        "policy_prob_on_advantage_argmax": float(update_result.get("policy_prob_on_advantage_argmax", 0.0)),
                        "selected_candidate_advantage_percentile": float(update_result.get("selected_candidate_advantage_percentile", 0.0)),
                        "candidate_advantage_policy_prob_on_positive_advantage": float(update_result.get("candidate_advantage_policy_prob_on_positive_advantage", 0.0)),
                        **_candidate_relative_credit_summary_fields(update_result),
                        "candidate_distill_kl_loss": float(update_result.get("candidate_distill_kl_loss", update_result["actor_loss"] * 0.0).detach()),
                        "candidate_distill_kl_loss_weight": float(update_result.get("candidate_distill_kl_loss_weight", 0.0)),
                        "candidate_distill_valid_count": int(update_result.get("candidate_distill_valid_count", 0)),
                        "candidate_distill_effective_weight_mean": float(update_result.get("candidate_distill_effective_weight_mean", 0.0)),
                        "candidate_distill_teacher_entropy": float(update_result.get("candidate_distill_teacher_entropy", 0.0)),
                        "candidate_distill_teacher_scale_mean": float(update_result.get("candidate_distill_teacher_scale_mean", 0.0)),
                        "candidate_distill_teacher_centered_abs_mean": float(update_result.get("candidate_distill_teacher_centered_abs_mean", 0.0)),
                        "candidate_distill_policy_teacher_kl": float(update_result.get("candidate_distill_policy_teacher_kl", 0.0)),
                        "candidate_distill_policy_prob_on_teacher_argmax": float(update_result.get("candidate_distill_policy_prob_on_teacher_argmax", 0.0)),
                        "execution_match_weight_mean": float(update_result.get("execution_match_weight_mean", 0.0)),
                        "selected_candidate_quality_aux_loss": float(update_result.get("selected_candidate_quality_aux_loss", update_result["critic_loss"] * 0.0).detach()),
                        "selected_candidate_quality_aux_loss_weight": float(update_result.get("selected_candidate_quality_aux_loss_weight", 0.0)),
                        "selected_candidate_quality_aux_loss_valid_count": int(update_result.get("selected_candidate_quality_aux_loss_valid_count", 0)),
                        "selected_candidate_quality_aux_pred_std": float(update_result.get("selected_candidate_quality_aux_pred_std", 0.0)),
                        "selected_candidate_quality_aux_target_std": float(update_result.get("selected_candidate_quality_aux_target_std", 0.0)),
                        "entropy_mean": float(update_result["entropy_mean"].detach()),
                        "mean_reward": update_result["mean_reward"],
                        "mean_advantage": update_result["mean_advantage"],
                        "actor_grad_norm": actor_grad_norm,
                        "critic_grad_norm": critic_grad_norm,
                        "actor_parameter_delta_abs_sum": actor_delta,
                        "critic_parameter_delta_abs_sum": critic_delta,
                        "actor_loss_finite": bool(
                            torch.isfinite(update_result["actor_loss"]).item()
                        ),
                        "critic_loss_finite": bool(
                            torch.isfinite(update_result["critic_loss"]).item()
                        ),
                        "actor_grad_finite": actor_grad_finite,
                        "critic_grad_finite": critic_grad_finite,
                        "actor_grad_nonzero": actor_grad_nonzero,
                        "critic_grad_nonzero": critic_grad_nonzero,
                        "actor_optimizer_step_success": actor_delta > 0.0,
                        "critic_optimizer_step_success": critic_delta > 0.0,
                        "actor_decentralized_input_only": True,
                        "critic_uses_global_context": bool(
                            critic_result["diagnostics"].get(
                                "critic_uses_global_context",
                                False,
                            )
                        ),
                        "actor_loss_valid_count": int(
                            update_result.get("actor_loss_valid_count", 0)
                        ),
                        "actor_loss_valid_rate": float(
                            update_result.get("actor_loss_valid_rate", 0.0)
                        ),
                        "critic_loss_valid_count": int(
                            update_result.get("critic_loss_valid_count", 0)
                        ),
                        "actor_loss_scale_applied": float(update_result.get("actor_loss_scale_applied", 1.0)),
                        "standardize_actor_loss_scale": float(normalized_standardize_actor_loss_scale),
                        "actor_loss_before_scale": float(update_result.get("actor_loss_before_scale", update_result["actor_loss"]).detach()),
                        "actor_loss_after_scale": float(update_result.get("actor_loss_after_scale", update_result["actor_loss"]).detach()),
                        "advantage_policy_transform": str(
                            update_result.get("advantage_policy_transform", DEFAULT_ADVANTAGE_POLICY_TRANSFORM)
                        ),
                        "raw_actor_advantage_mean": float(update_result.get("raw_actor_advantage_mean", 0.0)),
                        "raw_actor_advantage_std": float(update_result.get("raw_actor_advantage_std", 0.0)),
                        "raw_actor_advantage_abs_mean": float(update_result.get("raw_actor_advantage_abs_mean", 0.0)),
                        "policy_actor_advantage_mean": float(update_result.get("policy_actor_advantage_mean", 0.0)),
                        "policy_actor_advantage_std": float(update_result.get("policy_actor_advantage_std", 0.0)),
                        "policy_actor_advantage_abs_mean": float(update_result.get("policy_actor_advantage_abs_mean", 0.0)),
                        "advantage_transform_fallback": str(update_result.get("advantage_transform_fallback", "")),
                        "advantage_transform_valid_count": int(update_result.get("advantage_transform_valid_count", 0)),
                    }
                )
                optimizer_update_count += 1
                update_performed = True
            training_update_seconds += time.perf_counter() - training_update_start
            post_update_accounting_start = time.perf_counter()
            if update_result is not None:
                entropy_sample_values.extend(
                    _finite_scalar_values(
                        update_result["entropy"].detach().cpu().numpy().reshape(-1)
                    )
                )
            else:
                entropy_sample_values.extend(
                    _finite_scalar_values(
                        _sampled_action_entropy.detach().cpu().numpy().reshape(-1)
                    )
                )
            reward_sample_values.extend(_finite_scalar_values(rewards.reshape(-1)))
            if update_result is not None:
                advantage_sample_values.extend(
                    _finite_scalar_values(
                        update_result["advantage"].detach().cpu().numpy().reshape(-1)
                    )
                )
            value_sample_values.extend(_finite_scalar_values(values.detach().cpu().numpy().reshape(-1)))
            epsilon_values.append(float(episode_epsilon))
            greedy_sample_match_rate_values.append(
                float(action_selection_diagnostics.get("greedy_sample_match_rate", 0.0))
            )
            sampled_action_entropy_values.append(
                float(action_selection_diagnostics.get("sampled_action_entropy", 0.0))
            )
            greedy_action_entropy_values.append(
                float(action_selection_diagnostics.get("greedy_action_entropy", 0.0))
            )
            top1_action_share_values.append(
                float(action_selection_diagnostics.get("top1_action_share", 0.0))
            )
            top2_logit_margin_mean_values.append(
                float(action_selection_diagnostics.get("top2_logit_margin_mean", 0.0))
            )
            top2_logit_margin_std_values.append(
                float(action_selection_diagnostics.get("top2_logit_margin_std", 0.0))
            )
            valid_candidate_count_mean_values.append(
                float(action_selection_diagnostics.get("valid_candidate_count_mean", 0.0))
            )
            invalid_candidate_sampled_count += int(
                action_selection_diagnostics.get("invalid_candidate_sampled_count", 0)
            )
            no_valid_candidate_fallback_count += int(
                action_selection_diagnostics.get(
                    "no_valid_candidate_fallback_count",
                    0,
                )
            )
            if return_diagnostics:
                return_mean_values.append(float(return_diagnostics.get("return_mean", 0.0)))
                return_std_values.append(float(return_diagnostics.get("return_std", 0.0)))
                return_min_values.append(float(return_diagnostics.get("return_min", 0.0)))
                return_max_values.append(float(return_diagnostics.get("return_max", 0.0)))
                bootstrap_value_mean_values.append(
                    float(return_diagnostics.get("bootstrap_value_mean", 0.0))
                )
                bootstrap_used_rate_values.append(
                    float(return_diagnostics.get("bootstrap_used_rate", 0.0))
                )
            if update_performed:
                advantage_abs_mean_values.append(float(advantage_abs_mean))
                raw_actor_advantage_mean_values.append(float(step_summary.get("raw_actor_advantage_mean", 0.0)))
                raw_actor_advantage_std_values.append(float(step_summary.get("raw_actor_advantage_std", 0.0)))
                raw_actor_advantage_abs_mean_values.append(float(step_summary.get("raw_actor_advantage_abs_mean", 0.0)))
                policy_actor_advantage_mean_values.append(float(step_summary.get("policy_actor_advantage_mean", 0.0)))
                policy_actor_advantage_std_values.append(float(step_summary.get("policy_actor_advantage_std", 0.0)))
                policy_actor_advantage_abs_mean_values.append(float(step_summary.get("policy_actor_advantage_abs_mean", 0.0)))
                advantage_transform_valid_count_total += int(step_summary.get("advantage_transform_valid_count", 0))
                fallback_reason = str(step_summary.get("advantage_transform_fallback", ""))
                if fallback_reason:
                    advantage_transform_fallback_count += 1
                    advantage_transform_fallback_reasons_seen.add(fallback_reason)
            candidate_logits_mean_values.append(
                float(candidate_logit_diagnostics.get("candidate_logits_mean", 0.0))
            )
            candidate_logits_std_values.append(
                float(candidate_logit_diagnostics.get("candidate_logits_std", 0.0))
            )
            candidate_logits_top2_margin_mean_values.append(
                float(
                    candidate_logit_diagnostics.get(
                        "candidate_logits_top2_margin_mean",
                        0.0,
                    )
                )
            )
            candidate_logits_top2_margin_std_values.append(
                float(
                    candidate_logit_diagnostics.get(
                        "candidate_logits_top2_margin_std",
                        0.0,
                    )
                )
            )
            candidate_mask_valid_ratio_values.append(
                float(candidate_logit_diagnostics.get("candidate_mask_valid_ratio", 0.0))
            )
            raw_local_wait_delta_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("raw_local_wait_delta_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            scaled_local_wait_reward_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("scaled_local_wait_reward_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            sumo_default_diff_wait_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("sumo_default_diff_wait_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            pressure_before_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("pressure_before_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            pressure_after_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("pressure_after_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            unicorn_in_queue_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("unicorn_in_queue_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            unicorn_out_queue_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("unicorn_out_queue_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            unicorn_total_queue_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("unicorn_total_queue_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            missing_outgoing_lane_count_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("missing_outgoing_lane_count_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            for field_name in ALL_REWARD_COMPONENT_FIELDS:
                reward_component_samples[field_name].extend(
                    _finite_scalar_values(
                        np.asarray(
                            reward_signal["component_samples"].get(field_name, []),
                            dtype=np.float32,
                        ).reshape(-1)
                    )
                )
                if reward_signal["component_availability"].get(field_name, False):
                    reward_component_availability[field_name] = True
                    reward_component_reasons.pop(field_name, None)
                elif not reward_component_availability[field_name]:
                    reason = reward_signal["component_reasons"].get(field_name)
                    if reason:
                        reward_component_reasons[field_name] = str(reason)
            action_idx_np = action_idx.detach().cpu().numpy().reshape(-1)
            phase_id_np = phase_id.detach().cpu().numpy().reshape(-1)
            for tls_index, tls_id in enumerate(tls_ids):
                action_key = str(int(action_idx_np[tls_index]))
                action_idx_counts[action_key] = action_idx_counts.get(action_key, 0) + 1
                phase_key = f"{tls_id}:{int(phase_id_np[tls_index])}"
                tls_phase_counts[phase_key] = tls_phase_counts.get(phase_key, 0) + 1
                wait_before_value = float(wait_before_by_tls.get(tls_id, math.nan))
                wait_after_value = float(wait_after_by_tls.get(tls_id, math.nan))
                if math.isfinite(wait_before_value):
                    wait_before_sample_values.append(wait_before_value)
                if math.isfinite(wait_after_value):
                    wait_after_sample_values.append(wait_after_value)
            decision_count += 1
            successful_decision_count += int(
                bool(step_summary.get("training_smoke_success", False))
            )
            transition_count += int(step_summary.get("transition_count", 0))
            direct_green_switch_count += int(
                step_summary.get("direct_green_switch_count", 0)
            )
            transition_phase_available_but_skipped_count += int(
                step_summary.get("transition_phase_available_but_skipped_count", 0)
            )
            transition_phase_missing_count += int(
                step_summary.get("transition_phase_missing_count", 0)
            )
            transition_guard_applied_count += int(
                step_summary.get("transition_guard_applied_count", 0)
            )
            transition_guard_missing_count += int(
                step_summary.get("transition_guard_missing_count", 0)
            )
            dispatch_success_count += int(
                step_summary.get("dispatch_success_count", 0)
            )
            next_observation_valid_count += int(
                step_summary.get("next_observation_valid_count", 0)
            )
            logits_nan_count += int(step_summary.get("logits_nan_count", 0))
            logits_inf_count += int(step_summary.get("logits_inf_count", 0))
            values_nan_count += int(step_summary.get("values_nan_count", 0))
            values_inf_count += int(step_summary.get("values_inf_count", 0))
            if update_performed:
                actor_loss_values.append(float(step_summary.get("actor_loss", 0.0)))
                critic_loss_values.append(float(step_summary.get("critic_loss", 0.0)))
                critic_loss_raw_values.append(float(step_summary.get("critic_loss_raw", step_summary.get("critic_loss", 0.0))))
                critic_target_center_values.append(float(step_summary.get("critic_target_center", 0.0)))
                critic_target_scale_values.append(float(step_summary.get("critic_target_scale", 1.0)))
                critic_target_fallback = str(step_summary.get("critic_target_fallback", ""))
                if critic_target_fallback:
                    critic_target_fallback_reasons_seen.add(critic_target_fallback)
                    critic_target_fallback_count += 1
                total_loss_values.append(float(step_summary.get("total_loss", 0.0)))
                ppo_ratio_mean_values.append(float(step_summary.get("ppo_ratio_mean", 1.0)))
                ppo_clip_fraction_values.append(float(step_summary.get("ppo_clip_fraction", 0.0)))
                ppo_approx_kl_mean_values.append(float(step_summary.get("ppo_approx_kl_mean", 0.0)))
                selected_action_value_aux_loss_values.append(float(step_summary.get("selected_action_value_aux_loss", 0.0)))
                selected_action_value_aux_loss_weight_values.append(float(step_summary.get("selected_action_value_aux_loss_weight", 0.0)))
                selected_action_value_aux_loss_valid_count_total += int(step_summary.get("selected_action_value_aux_loss_valid_count", 0))
                executed_action_advantage_loss_values.append(float(step_summary.get("executed_action_advantage_loss", 0.0)))
                executed_action_advantage_loss_weight_values.append(float(step_summary.get("executed_action_advantage_loss_weight", 0.0)))
                executed_action_advantage_loss_valid_count_total += int(step_summary.get("executed_action_advantage_loss_valid_count", 0))
                executed_action_advantage_pred_mean_values.append(float(step_summary.get("executed_action_advantage_pred_mean", 0.0)))
                executed_action_advantage_pred_std_values.append(float(step_summary.get("executed_action_advantage_pred_std", 0.0)))
                executed_action_advantage_target_mean_values.append(float(step_summary.get("executed_action_advantage_target_mean", 0.0)))
                executed_action_advantage_target_std_values.append(float(step_summary.get("executed_action_advantage_target_std", 0.0)))
                executed_action_advantage_target_correlation_values.append(float(step_summary.get("executed_action_advantage_target_correlation", 0.0)))
                executed_action_advantage_mae_values.append(float(step_summary.get("executed_action_advantage_mae", 0.0)))
                selected_candidate_advantage_loss_values.append(float(step_summary.get("selected_candidate_advantage_loss", 0.0)))
                selected_candidate_advantage_loss_weight_values.append(float(step_summary.get("selected_candidate_advantage_loss_weight", 0.0)))
                selected_candidate_advantage_loss_valid_count_total += int(step_summary.get("selected_candidate_advantage_loss_valid_count", 0))
                selected_candidate_advantage_pred_mean_values.append(float(step_summary.get("selected_candidate_advantage_pred_mean", 0.0)))
                selected_candidate_advantage_pred_std_values.append(float(step_summary.get("selected_candidate_advantage_pred_std", 0.0)))
                selected_candidate_advantage_target_mean_values.append(float(step_summary.get("selected_candidate_advantage_target_mean", 0.0)))
                selected_candidate_advantage_target_std_values.append(float(step_summary.get("selected_candidate_advantage_target_std", 0.0)))
                selected_candidate_advantage_target_correlation_values.append(float(step_summary.get("selected_candidate_advantage_target_correlation", 0.0)))
                selected_candidate_advantage_mae_values.append(float(step_summary.get("selected_candidate_advantage_mae", 0.0)))
                selected_joint_action_value_loss_values.append(float(step_summary.get("selected_joint_action_value_loss", 0.0)))
                selected_joint_action_value_loss_weight_values.append(float(step_summary.get("selected_joint_action_value_loss_weight", 0.0)))
                selected_joint_action_value_loss_valid_count_total += int(step_summary.get("selected_joint_action_value_loss_valid_count", 0))
                selected_joint_action_value_pred_mean_values.append(float(step_summary.get("selected_joint_action_value_pred_mean", 0.0)))
                selected_joint_action_value_pred_std_values.append(float(step_summary.get("selected_joint_action_value_pred_std", 0.0)))
                selected_joint_action_value_target_mean_values.append(float(step_summary.get("selected_joint_action_value_target_mean", 0.0)))
                selected_joint_action_value_target_std_values.append(float(step_summary.get("selected_joint_action_value_target_std", 0.0)))
                selected_joint_action_value_target_correlation_values.append(float(step_summary.get("selected_joint_action_value_target_correlation", 0.0)))
                selected_joint_action_value_mae_values.append(float(step_summary.get("selected_joint_action_value_mae", 0.0)))
                effective_state_value_loss_weight_values.append(float(step_summary.get("effective_state_value_loss_weight", value_coef)))
                actor_advantage_sources_seen.add(str(step_summary.get("actor_advantage_source", "state_value_residual")))
                candidate_action_q_loss_values.append(float(step_summary.get("candidate_action_q_loss", 0.0)))
                candidate_action_q_loss_weight_values.append(float(step_summary.get("candidate_action_q_loss_weight", 0.0)))
                candidate_action_q_loss_valid_count_total += int(step_summary.get("candidate_action_q_loss_valid_count", 0))
                candidate_action_q_td_abs_mean_values.append(float(step_summary.get("candidate_action_q_td_abs_mean", 0.0)))
                candidate_action_q_target_std_values.append(float(step_summary.get("candidate_action_q_target_std", 0.0)))
                candidate_action_q_target_correlation_values.append(float(step_summary.get("candidate_action_q_target_correlation", 0.0)))
                candidate_action_q_spread_mean_values.append(float(step_summary.get("candidate_action_q_spread_mean", 0.0)))
                candidate_advantage_spread_mean_values.append(float(step_summary.get("candidate_advantage_spread_mean", 0.0)))
                candidate_dynamics_aux_loss_values.append(float(step_summary.get("candidate_dynamics_aux_loss", 0.0)))
                candidate_dynamics_aux_loss_weight_values.append(float(step_summary.get("candidate_dynamics_aux_loss_weight", 0.0)))
                candidate_dynamics_aux_loss_valid_count_total += int(step_summary.get("candidate_dynamics_aux_loss_valid_count", 0))
                candidate_dynamics_aux_total_loss_ratio_values.append(float(step_summary.get("candidate_dynamics_aux_total_loss_ratio", 0.0)))
                gradient_owner = str(
                    step_summary.get("candidate_dynamics_gradient_owner", "")
                ).strip()
                if gradient_owner:
                    candidate_dynamics_gradient_owners_seen.add(gradient_owner)
                response_head_grad_norm_values.append(
                    float(step_summary.get("response_head_grad_norm", 0.0))
                )
                response_head_parameter_delta_abs_sum_values.append(
                    float(
                        step_summary.get(
                            "response_head_parameter_delta_abs_sum", 0.0
                        )
                    )
                )
                candidate_dynamics_td_abs_mean_values.append(float(step_summary.get("candidate_dynamics_td_abs_mean", 0.0)))
                candidate_completion_td_abs_mean_values.append(float(step_summary.get("candidate_completion_td_abs_mean", 0.0)))
                candidate_completion_target_correlation_values.append(float(step_summary.get("candidate_completion_target_correlation", 0.0)))
                candidate_completion_spread_mean_values.append(float(step_summary.get("candidate_completion_spread_mean", 0.0)))
                for field in CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS:
                    candidate_dynamics_dim_diagnostic_values[field].append(float(step_summary.get(field, 0.0)))
                residual_saturation_penalty_loss_values.append(float(step_summary.get("residual_saturation_penalty_loss", 0.0)))
                residual_saturation_penalty_weight_values.append(float(step_summary.get("residual_saturation_penalty_weight", 0.0)))
                residual_saturation_penalty_total_loss_ratio_values.append(float(step_summary.get("residual_saturation_penalty_total_loss_ratio", 0.0)))
                residual_saturation_threshold_values.append(float(step_summary.get("residual_saturation_threshold", 0.0)))
                residual_saturation_rate_values.append(float(step_summary.get("residual_saturation_rate", 0.0)))
                bounded_residual_abs_mean_values.append(float(step_summary.get("bounded_residual_abs_mean", 0.0)))
                candidate_advantage_actor_loss_values.append(float(step_summary.get("candidate_advantage_actor_loss", 0.0)))
                candidate_advantage_actor_loss_weight_values.append(float(step_summary.get("candidate_advantage_actor_loss_weight", 0.0)))
                candidate_advantage_actor_valid_count_total += int(step_summary.get("candidate_advantage_actor_valid_count", 0))
                candidate_advantage_policy_prob_on_q_argmax_values.append(float(step_summary.get("candidate_advantage_policy_prob_on_q_argmax", 0.0)))
                policy_prob_on_advantage_argmax_values.append(float(step_summary.get("policy_prob_on_advantage_argmax", 0.0)))
                selected_candidate_advantage_percentile_values.append(float(step_summary.get("selected_candidate_advantage_percentile", 0.0)))
                candidate_advantage_policy_prob_on_positive_advantage_values.append(float(step_summary.get("candidate_advantage_policy_prob_on_positive_advantage", 0.0)))
                candidate_relative_credit_valid_count_total += int(
                    step_summary.get("candidate_relative_credit_valid_count", 0)
                )
                for field in candidate_relative_credit_metric_values:
                    candidate_relative_credit_metric_values[field].append(
                        float(step_summary.get(field, 0.0))
                    )
                candidate_distill_kl_loss_values.append(float(step_summary.get("candidate_distill_kl_loss", 0.0)))
                candidate_distill_kl_loss_weight_values.append(float(step_summary.get("candidate_distill_kl_loss_weight", 0.0)))
                candidate_distill_valid_count_total += int(step_summary.get("candidate_distill_valid_count", 0))
                candidate_distill_effective_weight_mean_values.append(float(step_summary.get("candidate_distill_effective_weight_mean", 0.0)))
                candidate_distill_teacher_entropy_values.append(float(step_summary.get("candidate_distill_teacher_entropy", 0.0)))
                candidate_distill_teacher_scale_mean_values.append(float(step_summary.get("candidate_distill_teacher_scale_mean", 0.0)))
                candidate_distill_teacher_centered_abs_mean_values.append(float(step_summary.get("candidate_distill_teacher_centered_abs_mean", 0.0)))
                candidate_distill_policy_teacher_kl_values.append(float(step_summary.get("candidate_distill_policy_teacher_kl", 0.0)))
                candidate_distill_policy_prob_on_teacher_argmax_values.append(float(step_summary.get("candidate_distill_policy_prob_on_teacher_argmax", 0.0)))
                execution_match_weight_mean_values.append(float(step_summary.get("execution_match_weight_mean", 0.0)))
                selected_candidate_quality_aux_loss_values.append(float(step_summary.get("selected_candidate_quality_aux_loss", 0.0)))
                selected_candidate_quality_aux_loss_weight_values.append(float(step_summary.get("selected_candidate_quality_aux_loss_weight", 0.0)))
                selected_candidate_quality_aux_loss_valid_count_total += int(step_summary.get("selected_candidate_quality_aux_loss_valid_count", 0))
                selected_candidate_quality_aux_pred_std_values.append(float(step_summary.get("selected_candidate_quality_aux_pred_std", 0.0)))
                selected_candidate_quality_aux_target_std_values.append(float(step_summary.get("selected_candidate_quality_aux_target_std", 0.0)))
                unicomm_arrival_pred_loss_values.append(float(step_summary.get("unicomm_arrival_pred_loss", 0.0)))
                unicomm_aux_loss_weight_values.append(float(step_summary.get("unicomm_aux_loss_weight", 0.0)))
                unicomm_aux_loss_valid_count_total += int(step_summary.get("unicomm_aux_loss_valid_count", 0))
                unicomm_aux_total_loss_ratio_values.append(float(step_summary.get("unicomm_aux_total_loss_ratio", 0.0)))
                candidate_quality_rank_loss_values.append(float(step_summary.get("candidate_quality_rank_loss", 0.0)))
                candidate_quality_rank_loss_weight_values.append(float(step_summary.get("candidate_quality_rank_loss_weight", 0.0)))
                candidate_quality_rank_valid_count_total += int(step_summary.get("candidate_quality_rank_valid_count", 0))
                candidate_quality_rank_teacher_match_rate_values.append(float(step_summary.get("candidate_quality_rank_teacher_match_rate", 0.0)))
                candidate_quality_rank_policy_prob_on_teacher_values.append(float(step_summary.get("candidate_quality_rank_policy_prob_on_teacher", 0.0)))
                candidate_quality_rank_gap_mean_values.append(float(step_summary.get("candidate_quality_rank_gap_mean", 0.0)))
                rank_source = str(step_summary.get("candidate_quality_rank_target_source", "")).strip()
                if rank_source:
                    candidate_quality_rank_target_sources_seen.add(rank_source)
                global_candidate_q_valid_candidate_count_total += int(step_summary.get("global_candidate_q_valid_candidate_count", 0))
                q_spread_mean = float(step_summary.get("global_candidate_q_spread_mean", 0.0) or 0.0)
                if math.isfinite(q_spread_mean):
                    global_candidate_q_spread_mean_values.append(q_spread_mean)
                if not rollout_enabled:
                    actor_loss_scale_applied_values.append(float(step_summary.get("actor_loss_scale_applied", normalized_standardize_actor_loss_scale) or normalized_standardize_actor_loss_scale))
                    standardize_actor_loss_scale_values.append(float(step_summary.get("standardize_actor_loss_scale", normalized_standardize_actor_loss_scale) or normalized_standardize_actor_loss_scale))
                    actor_loss_before_scale_values.append(float(step_summary.get("actor_loss_before_scale", 0.0) or 0.0))
                    actor_loss_after_scale_values.append(float(step_summary.get("actor_loss_after_scale", 0.0) or 0.0))
            reward_values.append(float(step_summary.get("mean_reward", 0.0)))
            if update_performed:
                advantage_values.append(float(step_summary.get("mean_advantage", 0.0)))
                actor_grad_norm_values.append(
                    float(step_summary.get("actor_grad_norm", 0.0))
                )
                critic_grad_norm_values.append(
                    float(step_summary.get("critic_grad_norm", 0.0))
                )
                actor_parameter_delta_abs_sum += float(
                    step_summary.get("actor_parameter_delta_abs_sum", 0.0)
                )
                critic_parameter_delta_abs_sum += float(
                    step_summary.get("critic_parameter_delta_abs_sum", 0.0)
                )
            arrived_vehicle_count += int(step_traffic_counter["arrived_vehicle_count"])
            departed_vehicle_count += int(step_traffic_counter["departed_vehicle_count"])
            starting_teleport_count += int(step_traffic_counter["starting_teleport_count"])
            ending_teleport_count += int(step_traffic_counter["ending_teleport_count"])
            collision_vehicle_count += int(step_traffic_counter["collision_vehicle_count"])
            emergency_brake_vehicle_count += int(
                step_traffic_counter["emergency_brake_vehicle_count"]
            )
            post_update_accounting_seconds += (
                time.perf_counter() - post_update_accounting_start
            )
            rollout_loop_seconds += time.perf_counter() - iteration_start
    finally:
        env_close_start = time.perf_counter()
        env.close()
        env_close_seconds = time.perf_counter() - env_close_start
        metric_parse_start = time.perf_counter()
        tripinfo_metrics = collect_sumo_tripinfo_metrics([tripinfo_output])
        lanearea_metrics = collect_sumo_lanearea_metrics(lanearea_output_paths)
        metric_parse_seconds = round(float(time.perf_counter() - metric_parse_start), 6)
        phase_switch_frequency = phase_switch_frequency_from_count(
            phase_switch_count,
            episode_duration,
        )
        baseline_episode_metrics = merge_metric_dicts(
            compose_sumo_four_metrics(
                profile=normalized_sumo_metric_profile,
                tripinfo_metrics=tripinfo_metrics,
                lanearea_metrics=lanearea_metrics,
                runtime_metrics=(
                    baseline_queue_tracker.finalize()
                    if baseline_queue_tracker is not None
                    else None
                ),
            ),
            {"phase_switch_frequency": phase_switch_frequency},
        )
        libsignal_snapshot_metrics = (
            None
            if libsignal_metric_accumulator is None
            else libsignal_metric_accumulator.finalize()
        )
        baseline_episode_metrics = attach_libsignal_auxiliary_metrics(
            baseline_episode_metrics,
            libsignal_queue=(
                None
                if libsignal_snapshot_metrics is None
                else libsignal_snapshot_metrics.get("libsignal_queue")
            ),
            libsignal_delay=(
                None
                if libsignal_snapshot_metrics is None
                else libsignal_snapshot_metrics.get("libsignal_delay")
            ),
        )
        baseline_episode_metrics = normalize_completion_rate_fields(
            {
                **baseline_episode_metrics,
                "completed_vehicle_count": baseline_episode_metrics.get("completed_tripinfo_count"),
                "departed_vehicle_count": int(departed_vehicle_count),
                "arrived_vehicle_count": int(arrived_vehicle_count),
            }
        )
        episode_traffic_metrics = _merge_episode_traffic_metrics(
            step_traffic_counter={
                "arrived_vehicle_count": int(arrived_vehicle_count),
                "departed_vehicle_count": int(departed_vehicle_count),
                "starting_teleport_count": int(starting_teleport_count),
                "ending_teleport_count": int(ending_teleport_count),
                "collision_vehicle_count": int(collision_vehicle_count),
                "emergency_brake_vehicle_count": int(emergency_brake_vehicle_count),
            },
            tripinfo_metrics=tripinfo_metrics,
            lanearea_metrics=lanearea_metrics,
            phase_switch_frequency=phase_switch_frequency,
        )
        throughput_vehicle_count = int(
            baseline_episode_metrics.get("throughput")
            if baseline_episode_metrics.get("throughput") is not None
            else arrived_vehicle_count
        )
        queue_vehicle_count_values.append(
            float(episode_traffic_metrics["queue_vehicle_count"])
        )
        total_waiting_time_values.append(
            float(episode_traffic_metrics["total_waiting_time_sec"])
        )
        vehicle_time_loss_values.append(
            float(episode_traffic_metrics["vehicle_time_loss_sec"])
        )
    if dims is None:
        raise RuntimeError(f"No episode decisions collected for scenario={scenario}.")
    runtime_trace_output_path = (
        determinism_report_path / "accepted_update_runtime_trace_compact.csv"
        if determinism_report_path is not None
        else None
    )
    batch_sample_output_path = (
        determinism_report_path / "accepted_update_batch_samples_compact.csv"
        if determinism_report_path is not None
        else None
    )
    localized_target_gap_output_path = (
        determinism_report_path / "localized_target_gap_trace.csv"
        if determinism_report_path is not None
        else None
    )
    localized_module_gap_shapley_output_path = (
        determinism_report_path / "localized_module_gap_shapley.csv"
        if determinism_report_path is not None
        else None
    )
    if (
        bool(accepted_update_direction_audit)
        and determinism_report_path is not None
        and accepted_update_batch_sample_rows_all
    ):
        append_csv_rows(
            batch_sample_output_path,
            ACCEPTED_UPDATE_BATCH_SAMPLE_FIELDS,
            accepted_update_batch_sample_rows_all,
        )
    if (
        bool(accepted_update_direction_audit)
        and determinism_report_path is not None
        and accepted_update_runtime_trace_rows_all
    ):
        append_csv_rows(
            runtime_trace_output_path,
            ACCEPTED_UPDATE_RUNTIME_TRACE_FIELDS,
            accepted_update_runtime_trace_rows_all,
        )
    if (
        bool(accepted_update_direction_audit)
        and determinism_report_path is not None
        and localized_target_gap_trace_rows_all
    ):
        append_csv_rows(
            localized_target_gap_output_path,
            LOCALIZED_TARGET_GAP_TRACE_FIELDS,
            localized_target_gap_trace_rows_all,
        )
    if (
        bool(accepted_update_direction_audit)
        and determinism_report_path is not None
        and localized_module_gap_shapley_rows_all
    ):
        append_csv_rows(
            localized_module_gap_shapley_output_path,
            LOCALIZED_MODULE_GAP_SHAPLEY_FIELDS,
            localized_module_gap_shapley_rows_all,
        )
    if bool(accepted_update_direction_audit):
        accepted_update_runtime_export_call_count += 1
        runtime_trace_row_count = int(len(accepted_update_runtime_trace_rows_all))
        batch_sample_row_count = int(len(accepted_update_batch_sample_rows_all))
        localized_target_gap_row_count = int(len(localized_target_gap_trace_rows_all))
        localized_module_gap_shapley_row_count = int(len(localized_module_gap_shapley_rows_all))
        localized_target_gap_expected = int(accepted_update_runtime_accepted_count) * len(LOCALIZED_TARGET_GAP_PANEL_SPECS)
        localized_shapley_expected = localized_target_gap_expected * 2 * len(PRIMARY_GROUPS)
        trace_contract_failed = (
            int(accepted_update_runtime_accepted_count) > 0
            and (
                runtime_trace_row_count == 0
                or runtime_trace_row_count != int(accepted_update_runtime_accepted_count)
                or batch_sample_row_count == 0
                or localized_target_gap_row_count != localized_target_gap_expected
                or localized_module_gap_shapley_row_count != localized_shapley_expected
            )
        )
        if trace_contract_failed:
            accepted_update_runtime_export_success = "no"
            if runtime_trace_row_count == 0:
                accepted_update_runtime_export_failure_reason = "missing_runtime_trace_rows"
            elif runtime_trace_row_count != int(accepted_update_runtime_accepted_count):
                accepted_update_runtime_export_failure_reason = "runtime_trace_row_count_mismatch"
            elif localized_target_gap_row_count != localized_target_gap_expected:
                accepted_update_runtime_export_failure_reason = "localized_target_gap_row_count_mismatch"
            elif localized_module_gap_shapley_row_count != localized_shapley_expected:
                accepted_update_runtime_export_failure_reason = "localized_module_gap_shapley_row_count_mismatch"
            else:
                accepted_update_runtime_export_failure_reason = "missing_batch_sample_rows"
        else:
            accepted_update_runtime_export_success = "yes"
            accepted_update_runtime_export_failure_reason = ""
        if determinism_report_path is not None:
            append_csv_rows(
                determinism_report_path / "accepted_update_runtime_export_counters.csv",
                ACCEPTED_UPDATE_RUNTIME_COUNTER_FIELDS,
                [
                    {
                        "episode": int(train_episode),
                        "diagnostic_flag_seen": "yes",
                        "actor_update_hook_enter_count": int(accepted_update_actor_hook_enter_count),
                        "runtime_accepted_update_count": int(accepted_update_runtime_accepted_count),
                        "runtime_trace_row_append_count": runtime_trace_row_count,
                        "batch_sample_row_append_count": batch_sample_row_count,
                        "localized_target_gap_row_count": localized_target_gap_row_count,
                        "localized_module_gap_shapley_row_count": localized_module_gap_shapley_row_count,
                        "runtime_export_call_count": int(accepted_update_runtime_export_call_count),
                        "runtime_export_success": accepted_update_runtime_export_success,
                        "runtime_export_failure_reason": accepted_update_runtime_export_failure_reason,
                        "runtime_trace_output_path": str(runtime_trace_output_path or ""),
                        "batch_sample_output_path": str(batch_sample_output_path or ""),
                        "localized_target_gap_output_path": str(localized_target_gap_output_path or ""),
                        "localized_module_gap_shapley_output_path": str(localized_module_gap_shapley_output_path or ""),
                        "trace_output_contract": "failed" if trace_contract_failed else "pass",
                    }
                ],
            )
    if determinism_report_path is not None and decision_action_trace_rows_all:
        append_csv_rows(
            determinism_report_path / "decision_action_trace_compact.csv",
            DECISION_ACTION_TRACE_FIELDS,
            decision_action_trace_rows_all,
        )
    if v50_unicorn_reward_detail_path is not None and v50_unicorn_reward_sample_rows:
        append_v50_unicorn_reward_sample_rows(
            v50_unicorn_reward_detail_path,
            v50_unicorn_reward_sample_rows,
        )
    diagnostic_fields = build_episode_level_diagnostic_fields(
        entropy_values=entropy_sample_values,
        action_idx_counts=action_idx_counts,
        tls_phase_counts=tls_phase_counts,
        phase_switch_count=phase_switch_count,
        wait_before_values=wait_before_sample_values,
        wait_after_values=wait_after_sample_values,
        reward_values=reward_sample_values,
        advantage_values=advantage_sample_values,
        value_values=value_sample_values,
        reward_scale=normalized_reward_scale,
        raw_local_wait_delta_values=raw_local_wait_delta_sample_values,
        scaled_local_wait_reward_values=scaled_local_wait_reward_sample_values,
        sumo_default_diff_wait_values=sumo_default_diff_wait_sample_values,
        pressure_before_values=pressure_before_sample_values,
        pressure_after_values=pressure_after_sample_values,
        unicorn_in_queue_values=unicorn_in_queue_sample_values,
        unicorn_out_queue_values=unicorn_out_queue_sample_values,
        unicorn_total_queue_values=unicorn_total_queue_sample_values,
        missing_outgoing_lane_count_values=missing_outgoing_lane_count_sample_values,
        reward_mode=normalized_reward_mode,
        reward_profile=normalized_reward_profile,
        reward_component_samples=reward_component_samples,
        reward_component_availability=reward_component_availability,
        reward_component_reasons=reward_component_reasons,
        r2_component_weights=normalized_r2_component_weights,
        pressure_component_weights=normalized_pressure_component_weights,
    )
    episode_contract_metrics = {
        "episode_decision_count": int(decision_count),
        "transition_count": int(transition_count),
        "dispatch_success_count": int(dispatch_success_count),
        "next_observation_valid_count": int(next_observation_valid_count),
        "invalid_candidate_sampled_count": int(invalid_candidate_sampled_count),
        "logits_nan_count": int(logits_nan_count),
        "logits_inf_count": int(logits_inf_count),
        "values_nan_count": int(values_nan_count),
        "values_inf_count": int(values_inf_count),
        "actor_update_executed_count": int(actor_update_executed_count),
        "actor_update_skipped_count": int(actor_update_skipped_count),
        "actor_loss_valid_count": int(actor_loss_valid_count_total),
        "actor_update_skipped_due_to_zero_valid_samples": int(
            actor_update_skipped_due_to_zero_valid_samples
        ),
        "optimizer_update_count": int(optimizer_update_count),
        "freeze_actor_updates": bool(freeze_actor_updates),
        "actor_update_skip_reasons": ";".join(sorted(actor_update_skip_reasons_seen)),
    }
    execution_status = derive_execution_status(episode_contract_metrics)
    training_update_status = derive_training_update_status(episode_contract_metrics)
    training_quality_status = derive_training_quality_status(
        {
            **episode_contract_metrics,
            "execution_status": execution_status,
            "training_update_status": training_update_status,
        }
    )
    actor_event_summary = _summarize_v93_actor_event_rows(v93_event_update_rows)
    episode_loss_valid_counts = _resolve_episode_loss_valid_counts(
        candidate_structure_variant=candidate_structure_variant,
        actor_loss_valid_count=actor_loss_valid_count_total,
        critic_loss_valid_count=critic_loss_valid_count_total,
        actor_event_closed_count=int(
            actor_event_summary.get("actor_event_closed_count", 0) or 0
        ),
        transition_count=transition_count,
    )
    row = {
        "train_episode": int(train_episode),
        "episode_cycle": int(episode_cycle),
        "scenario": str(scenario),
        "experiment_label": (
            Path(episode_metrics_csv).resolve().parent.name if episode_metrics_csv else ""
        ),
        "base_seed": int(base_seed),
        "seed": int(seed),
        "episode_seed": int(seed),
        "episode_seed_mode": str(episode_seed_mode),
        "sumo_metric_profile": str(normalized_sumo_metric_profile),
        "sumo_seed": int(seed),
        "sumo_steps_per_decision": int(sumo_steps_per_decision),
        "dispatch_policy": str(dispatch_policy),
        "dispatch_min_hold_decisions": int(dispatch_min_hold_decisions),
        "dispatch_safety_block_count": int(dispatch_safety_block_count),
        "switch_blocked_by_min_hold_count": int(dispatch_safety_block_count),
        "status": "passed" if execution_status == "completed" else "failed",
        "execution_status": str(execution_status),
        "training_update_status": str(training_update_status),
        "training_quality_status": str(training_quality_status),
        "stage_m17_train_episode_success": bool(execution_status == "completed"),
        "N": int(dims["N"]),
        "Fs": int(dims["Fs"]),
        "Fm": int(dims["Fm"]),
        "Fp": int(dims["Fp"]),
        "Fc": int(dims.get("Fc", 0) or 0),
        "max_K": int(dims["max_K"]),
        "max_T": int(dims["max_T"]),
        "critic_context_mode": str(normalized_critic_context_mode),
        "critic_state_scale_profile": str(normalized_critic_state_scale_profile),
        "critic_time_feature_profile": str(normalized_critic_time_feature_profile),
        "critic_total_feature_profile": str(normalized_critic_total_feature_profile),
        "critic_total_stop_reference": float(normalized_critic_total_stop_reference or 0.0),
        "critic_total_wait_reference": float(normalized_critic_total_wait_reference or 0.0),
        "candidate_context_margin_reference": float(
            normalized_candidate_context_margin_reference or 0.0
        ),
        "critic_wait_total_transform": str(normalized_critic_wait_total_transform),
        "critic_wait_total_clip_value": float(normalized_critic_wait_total_clip_value),
        "critic_wait_total_scale_value": float(normalized_critic_wait_total_scale_value),
        "critic_context_dim": int(_mean_scalar(critic_context_dim_values)),
        "critic_input_dim": int(_mean_scalar(critic_input_dim_values)),
        "actor_input_dim": int(dims["Fp"]),
        "actor_input_changed": "no",
        "candidate_set_summary_enabled": "yes"
        if "yes" in candidate_set_summary_enabled_values
        else "no",
        "candidate_set_summary_profile": _merge_unique_value_strings(
            *candidate_set_summary_profile_values
        ),
        "candidate_set_summary_field_names": _merge_unique_value_strings(
            *candidate_set_summary_field_name_values
        ),
        "candidate_set_summary_static_fields": _merge_unique_value_strings(
            *candidate_set_summary_static_field_values
        ),
        "candidate_set_summary_policy_derived_fields": _merge_unique_value_strings(
            *candidate_set_summary_policy_derived_field_values
        ),
        "candidate_set_summary_dim": int(_mean_scalar(candidate_set_summary_dim_values)),
        "candidate_set_summary_mean": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_mean"]),
        "candidate_set_summary_std": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_std"]),
        "candidate_set_summary_min": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_min"]),
        "candidate_set_summary_max": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_max"]),
        "candidate_set_summary_l1_norm_mean": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_l1_norm_mean"]),
        "candidate_set_summary_l2_norm_mean": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_l2_norm_mean"]),
        "candidate_set_summary_absmax": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_absmax"]),
        "candidate_set_summary_nan_count": int(candidate_set_summary_scale_counts["candidate_set_summary_nan_count"]),
        "candidate_set_summary_inf_count": int(candidate_set_summary_scale_counts["candidate_set_summary_inf_count"]),
        "candidate_set_summary_zero_ratio": _mean_scalar(candidate_set_summary_scale_values["candidate_set_summary_zero_ratio"]),
        "critic_input_mean": _mean_scalar(critic_input_scale_values["critic_input_mean"]),
        "critic_input_std": _mean_scalar(critic_input_scale_values["critic_input_std"]),
        "critic_input_min": _mean_scalar(critic_input_scale_values["critic_input_min"]),
        "critic_input_max": _mean_scalar(critic_input_scale_values["critic_input_max"]),
        "critic_input_l1_norm_mean": _mean_scalar(critic_input_scale_values["critic_input_l1_norm_mean"]),
        "critic_input_l2_norm_mean": _mean_scalar(critic_input_scale_values["critic_input_l2_norm_mean"]),
        "critic_input_absmax": _mean_scalar(critic_input_scale_values["critic_input_absmax"]),
        "critic_input_nan_count": int(critic_input_scale_counts["critic_input_nan_count"]),
        "critic_input_inf_count": int(critic_input_scale_counts["critic_input_inf_count"]),
        "actor_input_mean": _mean_scalar(actor_input_scale_values["actor_input_mean"]),
        "actor_input_std": _mean_scalar(actor_input_scale_values["actor_input_std"]),
        "actor_input_min": _mean_scalar(actor_input_scale_values["actor_input_min"]),
        "actor_input_max": _mean_scalar(actor_input_scale_values["actor_input_max"]),
        "critic_input_source_stats_json": json.dumps(
            _finalize_critic_input_source_stats(critic_input_source_stats_by_name),
            sort_keys=True,
        ),
        "critic_input_topk_features_json": json.dumps(
            _finalize_critic_input_topk_features(critic_input_topk_feature_rows, top_k=20),
            sort_keys=True,
        ),
        "raw_state_stats_json": json.dumps(
            _finalize_raw_state_stats(raw_state_stats_rows),
            sort_keys=True,
        ),
        "raw_state_topk_features_json": json.dumps(
            _finalize_raw_state_topk_features(raw_state_topk_feature_rows, top_k=30),
            sort_keys=True,
        ),
        "state_encoder_layer_stats_json": json.dumps(
            _finalize_state_encoder_layer_stats(state_encoder_layer_stats_by_name),
            sort_keys=True,
        ),
        "hidden45_raw_contribution_json": json.dumps(
            _finalize_hidden45_raw_contribution(hidden45_raw_contribution_rows, top_k=30),
            sort_keys=True,
        ),
        "wait_total_scale_stats_json": json.dumps(
            _finalize_wait_total_scale_stats(wait_total_scale_stats_rows),
            sort_keys=True,
        ),
        "critic_context_missing_rate": _mean_scalar(critic_context_missing_rate_values),
        "critic_context_zero_rate": _mean_scalar(critic_context_zero_rate_values),
        "critic_context_nan_count": int(critic_context_nan_count),
        "critic_context_inf_count": int(critic_context_inf_count),
        "episode_decision_count": int(decision_count),
        "transition_count": int(transition_count),
        "direct_green_switch_count": int(direct_green_switch_count),
        "transition_phase_available_but_skipped_count": int(
            transition_phase_available_but_skipped_count
        ),
        "transition_phase_missing_count": int(transition_phase_missing_count),
        "transition_guard_applied_count": int(transition_guard_applied_count),
        "transition_guard_missing_count": int(transition_guard_missing_count),
        "dispatch_success_count": int(dispatch_success_count),
        "next_observation_valid_count": int(next_observation_valid_count),
        "logits_nan_count": int(logits_nan_count),
        "logits_inf_count": int(logits_inf_count),
        "train_action_mode": str(train_action_mode),
        "sampling_temperature": float(sampling_temperature),
        "epsilon_value": _mean_scalar(epsilon_values),
        "greedy_sample_match_rate": _mean_scalar(greedy_sample_match_rate_values),
        "sampled_action_entropy": _mean_scalar(sampled_action_entropy_values),
        "greedy_action_entropy": _mean_scalar(greedy_action_entropy_values),
        "top1_action_share": _mean_scalar(top1_action_share_values),
        "top2_logit_margin_mean": _mean_scalar(top2_logit_margin_mean_values),
        "top2_logit_margin_std": _mean_scalar(top2_logit_margin_std_values),
        "invalid_candidate_sampled_count": int(invalid_candidate_sampled_count),
        "valid_candidate_count_mean": _mean_scalar(valid_candidate_count_mean_values),
        "no_valid_candidate_fallback_count": int(no_valid_candidate_fallback_count),
        "candidate_logits_mean": _mean_scalar(candidate_logits_mean_values),
        "candidate_logits_std": _mean_scalar(candidate_logits_std_values),
        "candidate_logits_top2_margin_mean": _mean_scalar(
            candidate_logits_top2_margin_mean_values
        ),
        "candidate_logits_top2_margin_std": _mean_scalar(
            candidate_logits_top2_margin_std_values
        ),
        "candidate_mask_valid_ratio": _mean_scalar(candidate_mask_valid_ratio_values),
        "raw_top2_margin": _mean_scalar(raw_top2_margin_values),
        "policy_top2_margin": _mean_scalar(policy_top2_margin_values),
        "raw_logit_abs_max": _mean_scalar(raw_logit_abs_max_values),
        "policy_logit_abs_max": _mean_scalar(policy_logit_abs_max_values),
        "ranking_preserved_rate": _mean_scalar(ranking_preserved_values),
        "greedy_action_preserved_rate": _mean_scalar(greedy_action_preserved_values),
        "interaction_abs_mean": _mean_scalar(interaction_abs_mean_values),
        "base_vs_corrected_greedy_change_rate": _mean_scalar(
            base_vs_corrected_greedy_change_rate_values
        ),
        "conditional_modulation_abs_mean": _mean_scalar(
            conditional_modulation_abs_mean_values
        ),
        "conditional_modulation_max_abs": _mean_scalar(
            conditional_modulation_max_abs_values
        ),
        "base_vs_conditioned_greedy_change_rate": _mean_scalar(
            base_vs_conditioned_greedy_change_rate_values
        ),
        "current_candidate_utility_shift_mean": _mean_scalar(
            current_candidate_utility_shift_mean_values
        ),
        "condition_scale_abs_mean": _mean_scalar(condition_scale_abs_mean_values),
        "condition_scale_max_abs": _mean_scalar(condition_scale_max_abs_values),
        "one_hop_top1_change_rate": _mean_scalar(one_hop_top1_change_rate_values),
        "one_hop_base_top2_containment_rate": _mean_scalar(one_hop_base_top2_containment_rate_values),
        "one_hop_coordination_bonus_abs_mean": _mean_scalar(one_hop_coordination_bonus_abs_mean_values),
        "one_hop_coordination_bonus_abs_max": _mean_scalar(one_hop_coordination_bonus_abs_max_values),
        "one_hop_signal_coverage_mean": _mean_scalar(one_hop_signal_coverage_mean_values),
        "one_hop_current_acceptance_mean": _mean_scalar(one_hop_current_acceptance_mean_values),
        "one_hop_intended_acceptance_mean": _mean_scalar(one_hop_intended_acceptance_mean_values),
        "one_hop_context_std": _mean_scalar(one_hop_context_std_values),
        "one_hop_score_std": _mean_scalar(one_hop_score_std_values),
        "one_hop_coordination_weight_abs_mean": _mean_scalar(one_hop_coordination_weight_abs_mean_values),
        "one_hop_coordination_weight_abs_max": _mean_scalar(one_hop_coordination_weight_abs_max_values),
        "one_hop_base_top2_margin_mean": _mean_scalar(one_hop_base_top2_margin_mean_values),
        "relative_utility_contribution_abs_mean": _mean_scalar(
            relative_utility_contribution_abs_mean_values
        ),
        "relative_utility_contribution_abs_p95": _mean_scalar(
            relative_utility_contribution_abs_p95_values
        ),
        "base_vs_relative_greedy_change_rate": _mean_scalar(
            base_vs_relative_greedy_change_rate_values
        ),
        "legal_top2_margin_p05": _mean_scalar(legal_top2_margin_p05_values),
        "candidate_attention_offdiag_mass_mean": _mean_scalar(
            candidate_attention_offdiag_mass_values
        ),
        "candidate_fusion_gate_abs_mean": _mean_scalar(
            candidate_fusion_gate_abs_mean_values
        ),
        "base_vs_attention_greedy_change_rate": _mean_scalar(
            base_vs_attention_greedy_change_rate_values
        ),
        "candidate_scoring_profile": str(normalized_candidate_scoring_profile),
        "lambda_quality": float(normalized_lambda_quality),
        "candidate_scoring_enabled_rate": _mean_scalar(candidate_scoring_enabled_values),
        "candidate_scoring_available_rate": _mean_scalar(candidate_scoring_available_values),
        "candidate_scoring_ranking_changed_rate": _mean_scalar(candidate_scoring_ranking_changed_rate_values),
        "candidate_scoring_quality_score_mean": _mean_scalar(candidate_scoring_quality_score_mean_values),
        "candidate_scoring_quality_score_nonzero_count_mean": _mean_scalar(candidate_scoring_quality_score_nonzero_count_values),
        "candidate_scoring_selected_current_phase_mean": _mean_scalar(candidate_scoring_selected_current_phase_values),
        "candidate_scoring_selected_served_pressure_mean": _mean_scalar(candidate_scoring_selected_served_pressure_values),
        "candidate_scoring_selected_unserved_pressure_mean": _mean_scalar(candidate_scoring_selected_unserved_pressure_values),
        "candidate_scoring_selected_switch_pressure_gain_mean": _mean_scalar(candidate_scoring_selected_switch_gain_values),
        "mean_actor_loss": _mean_scalar(actor_loss_values),
        "mean_critic_loss": _mean_scalar(critic_loss_values),
        "mean_critic_loss_raw": _mean_scalar(critic_loss_raw_values) if critic_loss_raw_values else _mean_scalar(critic_loss_values),
        "critic_target_profile": str(normalized_critic_target_profile),
        "critic_target_center": _mean_scalar(critic_target_center_values),
        "critic_target_scale": _mean_scalar(critic_target_scale_values) if critic_target_scale_values else 1.0,
        "critic_target_fallback": ";".join(sorted(critic_target_fallback_reasons_seen)),
        "critic_target_fallback_count": int(critic_target_fallback_count),
        "mean_total_loss": _mean_scalar(total_loss_values),
        "selected_action_value_aux_loss": _mean_scalar(selected_action_value_aux_loss_values),
        "selected_action_value_aux_loss_weight": _mean_scalar(selected_action_value_aux_loss_weight_values),
        "selected_action_value_aux_loss_valid_count": int(selected_action_value_aux_loss_valid_count_total),
        "executed_action_advantage_loss": _mean_scalar(executed_action_advantage_loss_values),
        "executed_action_advantage_loss_weight": _mean_scalar(executed_action_advantage_loss_weight_values),
        "executed_action_advantage_loss_valid_count": int(executed_action_advantage_loss_valid_count_total),
        "executed_action_advantage_pred_mean": _mean_scalar(executed_action_advantage_pred_mean_values),
        "executed_action_advantage_pred_std": _mean_scalar(executed_action_advantage_pred_std_values),
        "executed_action_advantage_target_mean": _mean_scalar(executed_action_advantage_target_mean_values),
        "executed_action_advantage_target_std": _mean_scalar(executed_action_advantage_target_std_values),
        "executed_action_advantage_target_correlation": _mean_scalar(executed_action_advantage_target_correlation_values),
        "executed_action_advantage_mae": _mean_scalar(executed_action_advantage_mae_values),
        "selected_candidate_advantage_loss": _mean_scalar(selected_candidate_advantage_loss_values),
        "selected_candidate_advantage_loss_weight": _mean_scalar(selected_candidate_advantage_loss_weight_values),
        "selected_candidate_advantage_loss_valid_count": int(selected_candidate_advantage_loss_valid_count_total),
        "selected_candidate_advantage_pred_mean": _mean_scalar(selected_candidate_advantage_pred_mean_values),
        "selected_candidate_advantage_pred_std": _mean_scalar(selected_candidate_advantage_pred_std_values),
        "selected_candidate_advantage_target_mean": _mean_scalar(selected_candidate_advantage_target_mean_values),
        "selected_candidate_advantage_target_std": _mean_scalar(selected_candidate_advantage_target_std_values),
        "selected_candidate_advantage_target_correlation": _mean_scalar(selected_candidate_advantage_target_correlation_values),
        "selected_candidate_advantage_mae": _mean_scalar(selected_candidate_advantage_mae_values),
        "selected_joint_action_value_loss": _mean_scalar(selected_joint_action_value_loss_values),
        "selected_joint_action_value_loss_weight": _mean_scalar(selected_joint_action_value_loss_weight_values),
        "selected_joint_action_value_loss_valid_count": int(selected_joint_action_value_loss_valid_count_total),
        "selected_joint_action_value_pred_mean": _mean_scalar(selected_joint_action_value_pred_mean_values),
        "selected_joint_action_value_pred_std": _mean_scalar(selected_joint_action_value_pred_std_values),
        "selected_joint_action_value_target_mean": _mean_scalar(selected_joint_action_value_target_mean_values),
        "selected_joint_action_value_target_std": _mean_scalar(selected_joint_action_value_target_std_values),
        "selected_joint_action_value_target_correlation": _mean_scalar(selected_joint_action_value_target_correlation_values),
        "selected_joint_action_value_mae": _mean_scalar(selected_joint_action_value_mae_values),
        "effective_state_value_loss_weight": _mean_scalar(effective_state_value_loss_weight_values),
        "actor_advantage_source": ";".join(sorted(actor_advantage_sources_seen)),
        **actor_event_summary,
        "candidate_action_q_loss": _mean_scalar(candidate_action_q_loss_values),
        "candidate_action_q_loss_weight": _mean_scalar(candidate_action_q_loss_weight_values),
        "candidate_action_q_loss_valid_count": int(candidate_action_q_loss_valid_count_total),
        "candidate_action_q_td_abs_mean": _mean_scalar(candidate_action_q_td_abs_mean_values),
        "candidate_action_q_target_std": _mean_scalar(candidate_action_q_target_std_values),
        "candidate_action_q_target_correlation": _mean_scalar(candidate_action_q_target_correlation_values),
        "candidate_action_q_spread_mean": _mean_scalar(candidate_action_q_spread_mean_values),
        "candidate_advantage_spread_mean": _mean_scalar(candidate_advantage_spread_mean_values),
        "candidate_dynamics_aux_loss": _mean_scalar(candidate_dynamics_aux_loss_values),
        "candidate_dynamics_aux_loss_weight": _mean_scalar(candidate_dynamics_aux_loss_weight_values),
        "candidate_dynamics_aux_loss_valid_count": int(candidate_dynamics_aux_loss_valid_count_total),
        "candidate_dynamics_aux_total_loss_ratio": _mean_scalar(candidate_dynamics_aux_total_loss_ratio_values),
        "candidate_dynamics_gradient_owner": ";".join(
            sorted(candidate_dynamics_gradient_owners_seen)
        ),
        "response_head_grad_norm": _mean_scalar(response_head_grad_norm_values),
        "response_head_parameter_delta_abs_sum": _sum_scalar(
            response_head_parameter_delta_abs_sum_values
        ),
        "candidate_dynamics_td_abs_mean": _mean_scalar(candidate_dynamics_td_abs_mean_values),
        "candidate_completion_td_abs_mean": _mean_scalar(candidate_completion_td_abs_mean_values),
        "candidate_completion_target_correlation": _mean_scalar(candidate_completion_target_correlation_values),
        "candidate_completion_spread_mean": _mean_scalar(candidate_completion_spread_mean_values),
        **{
            field: _mean_scalar(candidate_dynamics_dim_diagnostic_values[field])
            for field in CANDIDATE_DYNAMICS_DIM_DIAGNOSTIC_FIELDS
        },
        "residual_saturation_penalty_loss": _mean_scalar(residual_saturation_penalty_loss_values),
        "residual_saturation_penalty_weight": _mean_scalar(residual_saturation_penalty_weight_values),
        "residual_saturation_penalty_total_loss_ratio": _mean_scalar(residual_saturation_penalty_total_loss_ratio_values),
        "residual_saturation_threshold": _mean_scalar(residual_saturation_threshold_values),
        "residual_saturation_rate": _mean_scalar(residual_saturation_rate_values),
        "bounded_residual_abs_mean": _mean_scalar(bounded_residual_abs_mean_values),
        "candidate_q_context_scope": str(candidate_q_context_scope),
        "unicomm_topology_coverage_rate": _mean_scalar(unicomm_topology_coverage_rate_values),
        "unicomm_context_zero_ratio": _mean_scalar(unicomm_context_zero_ratio_values),
        "unicomm_mean_message_coverage": _mean_scalar(unicomm_mean_message_coverage_values),
        "unicomm_active_edge_count_mean": _mean_scalar(unicomm_active_edge_count_values),
        "unicomm_edge_count": int(unicomm_topology_diagnostics.get("directed_edge_count", 0) or 0),
        "unicomm_aux_loss_weight": _mean_scalar(unicomm_aux_loss_weight_values),
        "unicomm_arrival_pred_loss": _mean_scalar(unicomm_arrival_pred_loss_values),
        "unicomm_aux_loss_valid_count": int(unicomm_aux_loss_valid_count_total),
        "unicomm_aux_total_loss_ratio": _mean_scalar(unicomm_aux_total_loss_ratio_values),
        "candidate_advantage_actor_loss": _mean_scalar(candidate_advantage_actor_loss_values),
        "candidate_advantage_actor_loss_weight": _mean_scalar(candidate_advantage_actor_loss_weight_values),
        "candidate_advantage_actor_valid_count": int(candidate_advantage_actor_valid_count_total),
        "candidate_advantage_policy_prob_on_q_argmax": _mean_scalar(candidate_advantage_policy_prob_on_q_argmax_values),
        "policy_prob_on_advantage_argmax": _mean_scalar(policy_prob_on_advantage_argmax_values),
        "selected_candidate_advantage_percentile": _mean_scalar(selected_candidate_advantage_percentile_values),
        "candidate_advantage_policy_prob_on_positive_advantage": _mean_scalar(candidate_advantage_policy_prob_on_positive_advantage_values),
        "candidate_relative_credit_valid_count": int(
            candidate_relative_credit_valid_count_total
        ),
        **{
            field: _mean_scalar(values)
            for field, values in candidate_relative_credit_metric_values.items()
        },
        "candidate_distill_kl_loss": _mean_scalar(candidate_distill_kl_loss_values),
        "candidate_distill_kl_loss_weight": _mean_scalar(candidate_distill_kl_loss_weight_values),
        "candidate_distill_valid_count": int(candidate_distill_valid_count_total),
        "candidate_distill_effective_weight_mean": _mean_scalar(candidate_distill_effective_weight_mean_values),
        "candidate_distill_teacher_entropy": _mean_scalar(candidate_distill_teacher_entropy_values),
        "candidate_distill_teacher_scale_mean": _mean_scalar(candidate_distill_teacher_scale_mean_values),
        "candidate_distill_teacher_centered_abs_mean": _mean_scalar(candidate_distill_teacher_centered_abs_mean_values),
        "candidate_distill_policy_teacher_kl": _mean_scalar(candidate_distill_policy_teacher_kl_values),
        "candidate_distill_policy_prob_on_teacher_argmax": _mean_scalar(candidate_distill_policy_prob_on_teacher_argmax_values),
        "execution_match_weight_mean": _mean_scalar(execution_match_weight_mean_values),
        "selected_candidate_quality_aux_loss": _mean_scalar(selected_candidate_quality_aux_loss_values),
        "selected_candidate_quality_aux_loss_weight": _mean_scalar(selected_candidate_quality_aux_loss_weight_values),
        "selected_candidate_quality_aux_loss_valid_count": int(selected_candidate_quality_aux_loss_valid_count_total),
        "selected_candidate_quality_aux_pred_std": _mean_scalar(selected_candidate_quality_aux_pred_std_values),
        "selected_candidate_quality_aux_target_std": _mean_scalar(selected_candidate_quality_aux_target_std_values),
        "candidate_quality_rank_loss": _mean_scalar(candidate_quality_rank_loss_values),
        "candidate_quality_rank_loss_weight": _mean_scalar(candidate_quality_rank_loss_weight_values),
        "candidate_quality_rank_valid_count": int(candidate_quality_rank_valid_count_total),
        "candidate_quality_rank_teacher_match_rate": _mean_scalar(candidate_quality_rank_teacher_match_rate_values),
        "candidate_quality_rank_policy_prob_on_teacher": _mean_scalar(candidate_quality_rank_policy_prob_on_teacher_values),
        "candidate_quality_rank_gap_mean": _mean_scalar(candidate_quality_rank_gap_mean_values),
        "candidate_quality_rank_target_source": ";".join(sorted(candidate_quality_rank_target_sources_seen)),
        "global_candidate_q_valid_candidate_count": int(global_candidate_q_valid_candidate_count_total),
        "global_candidate_q_spread_mean": _mean_scalar(global_candidate_q_spread_mean_values),
        "mean_reward": diagnostic_fields["reward_mean"],
        "total_reward": diagnostic_fields["total_reward"],
        "reward_mean": diagnostic_fields["reward_mean"],
        "reward_std": diagnostic_fields["reward_std"],
        "reward_min": diagnostic_fields["reward_min"],
        "reward_max": diagnostic_fields["reward_max"],
        "reward_base_component": diagnostic_fields.get("reward_base_component", 0.0),
        "reward_final": diagnostic_fields.get("reward_final", diagnostic_fields["reward_mean"]),
        "reward_profile": diagnostic_fields.get("reward_profile", normalized_reward_profile),
        "efficiency_residual_time_loss_component": diagnostic_fields.get("efficiency_residual_time_loss_component", 0.0),
        "efficiency_residual_release_component": diagnostic_fields.get("efficiency_residual_release_component", 0.0),
        "efficiency_residual_switch_component": diagnostic_fields.get("efficiency_residual_switch_component", 0.0),
        "efficiency_residual_total_component": diagnostic_fields.get("efficiency_residual_total_component", 0.0),
        "efficiency_residual_total_abs_mean": diagnostic_fields.get("efficiency_residual_total_abs_mean", 0.0),
        "highq_keep_guard_component": diagnostic_fields.get("highq_keep_guard_component", 0.0),
        "highq_keep_guard_trigger_rate": diagnostic_fields.get("highq_keep_guard_trigger_rate", 0.0),
        "highq_keep_guard_queue_mean": diagnostic_fields.get("highq_keep_guard_queue_mean", 0.0),
        "highq_release_alignment_component": diagnostic_fields.get("highq_release_alignment_component", 0.0),
        "highq_release_alignment_trigger_rate": diagnostic_fields.get("highq_release_alignment_trigger_rate", 0.0),
        "highq_release_alignment_queue_mean": diagnostic_fields.get("highq_release_alignment_queue_mean", 0.0),
        "highq_release_alignment_gap_mean": diagnostic_fields.get("highq_release_alignment_gap_mean", 0.0),
        "reward_mode": diagnostic_fields["reward_mode"],
        "reward_scale": diagnostic_fields["reward_scale"],
        "reward_experiment_label": diagnostic_fields["reward_experiment_label"],
        "return_mode": str(normalized_return_mode),
        "policy_update_mode": str(normalized_policy_update_mode),
        "ppo_clip_coef": float(normalized_ppo_clip_coef),
        "ppo_epochs": int(normalized_ppo_epochs),
        "ppo_ratio_mean": _mean_scalar(ppo_ratio_mean_values) if ppo_ratio_mean_values else 1.0,
        "ppo_clip_fraction": _mean_scalar(ppo_clip_fraction_values),
        "ppo_approx_kl_mean": _mean_scalar(ppo_approx_kl_mean_values),
        "gamma": float(gamma),
        "n_step": int(n_step),
        "gae_lambda": float(gae_lambda),
        "rollout_update_steps": int(normalized_rollout_update_steps),
        "rollout_update_count": int(rollout_update_count),
        "rollout_update_count_per_episode": int(rollout_update_count),
        "optimizer_update_count": int(optimizer_update_count),
        "actor_update_attempts_per_episode": int(actor_update_executed_count) + int(actor_update_skipped_count),
        "debug_per_decision_update": bool(debug_per_decision_update),
        "actor_update_safety_profile": str(normalized_actor_update_safety_profile),
        "late_margin_soft_active": bool(max(late_margin_soft_active_values) > 0.0) if late_margin_soft_active_values else False,
        "actor_loss_scale_applied": _mean_scalar(actor_loss_scale_applied_values) if actor_loss_scale_applied_values else float(normalized_standardize_actor_loss_scale),
        "standardize_actor_loss_scale": _mean_scalar(standardize_actor_loss_scale_values) if standardize_actor_loss_scale_values else float(normalized_standardize_actor_loss_scale),
        "actor_loss_before_scale": _mean_scalar(actor_loss_before_scale_values),
        "actor_loss_after_scale": _mean_scalar(actor_loss_after_scale_values),
        "high_logit_margin_threshold_effective": _mean_scalar(high_logit_margin_threshold_effective_values) if high_logit_margin_threshold_effective_values else float(max_top2_logit_margin_mean),
        "unsafe_policy_shift_threshold_effective": ";".join(sorted(unsafe_policy_shift_threshold_effective_values)),
        "rollout_update_safe": _mean_scalar(rollout_update_safe_values) if rollout_update_safe_values else 1.0,
        "actor_update_skipped_count": int(actor_update_skipped_count),
        "actor_update_executed_count": int(actor_update_executed_count),
        "actor_update_skip_reason_low_valid_rate": int(actor_update_skip_reason_low_valid_rate),
        "actor_update_skip_reason_low_valid_count": int(actor_update_skip_reason_low_valid_count),
        "actor_update_skip_reason_high_advantage_std": int(actor_update_skip_reason_high_advantage_std),
        "actor_update_skip_reason_high_return_std": int(actor_update_skip_reason_high_return_std),
        "actor_update_skip_reason_high_critic_loss": int(actor_update_skip_reason_high_critic_loss),
        "actor_update_skip_reason_high_logit_margin": int(actor_update_skip_reason_high_logit_margin),
        "actor_update_skip_reason_high_logit_delta": int(actor_update_skip_reason_high_logit_delta),
        "actor_update_skip_reason_high_action_change": int(actor_update_skip_reason_high_action_change),
        "actor_update_skip_reason_nan_inf": int(actor_update_skip_reason_nan_inf),
        "actor_update_skip_reasons": ";".join(sorted(actor_update_skip_reasons_seen)),
        **locals().get("semantic_guard_csv_latest", semantic_guard_csv_diagnostics({})),
        "critic_update_continued_count": int(critic_update_continued_count),
        "freeze_actor_updates": bool(freeze_actor_updates),
        "mean_abs_logit_delta": _mean_scalar(mean_abs_logit_delta_values),
        "mean_abs_value_delta": _mean_scalar(mean_abs_value_delta_values),
        "top1_action_change_rate": _mean_scalar(top1_action_change_rate_values),
        "unsafe_policy_shift": int(unsafe_policy_shift_count),
        "actor_accumulator_enabled": bool(enable_actor_update_accumulator),
        "actor_accumulated_rollouts": _mean_scalar(actor_accumulated_rollouts_values),
        "actor_accumulated_valid_samples": _mean_scalar(actor_accumulated_valid_samples_values),
        "actor_update_from_accumulator": int(actor_update_from_accumulator_count),
        "actor_update_low_sample": int(actor_update_low_sample_count),
        "actor_update_skipped_due_to_zero_valid_samples": int(actor_update_skipped_due_to_zero_valid_samples),
        "actor_updates_per_episode": int(actor_updates_per_episode),
        "critic_updates_per_episode": int(critic_updates_per_episode),
        "mean_rollout_length": _mean_scalar(rollout_lengths),
        "rollout_transition_count": int(rollout_transition_count),
        "updates_per_episode": int(optimizer_update_count),
        "learning_action_source": str(normalized_learning_action_source),
        "guarded_learning_enabled": bool(normalized_learning_action_source == "guarded_executed_only"),
        "actor_executed_action_match_rate": _mean_scalar(
            actor_executed_action_match_rate_values
        ),
        "executed_action_mappable_rate": _mean_scalar(
            executed_action_mappable_rate_values
        ),
        "learning_action_fallback_count": int(learning_action_fallback_count),
        "learning_action_fallback_rate": round(
            float(learning_action_fallback_count)
            / max(1, int(decision_count) * int(dims["N"])),
            8,
        ),
        "actor_loss_masked_by_unmappable_execution_count": int(
            actor_loss_masked_by_unmappable_execution_count
        ),
        "actor_loss_valid_count": int(
            episode_loss_valid_counts["actor_loss_valid_count"]
        ),
        "actor_loss_valid_rate": round(
            float(episode_loss_valid_counts["actor_loss_valid_rate"]), 8
        ),
        "actor_loss_masked_by_ineligible_decision_count": int(
            actor_loss_masked_by_ineligible_decision_count
        ),
        "actor_loss_masked_by_transition_count": int(
            actor_loss_masked_by_transition_count
        ),
        "actor_loss_masked_by_min_hold_count": int(actor_loss_masked_by_min_hold_count),
        "actor_loss_masked_by_dispatch_safety_count": int(
            actor_loss_masked_by_dispatch_safety_count
        ),
        "actor_action_overridden_count": int(actor_action_overridden_count),
        "actor_action_overridden_rate": round(float(actor_action_overridden_count) / max(1, int(decision_count) * int(dims["N"])), 8),
        "actor_loss_masked_by_override_count": int(actor_loss_masked_by_override_count),
        "actor_loss_masked_by_safety_guard_count": int(actor_loss_masked_by_safety_guard_count),
        "actor_loss_masked_total_count": int(actor_loss_masked_total_count),
        "critic_loss_valid_count": int(
            episode_loss_valid_counts["critic_loss_valid_count"]
        ),
        "critic_only_transition_count": int(critic_only_transition_count),
        "actor_decision_event_accepted_count": int(actor_decision_event_accepted_count),
        "actor_decision_route_accepted_count": int(actor_decision_route_accepted_count),
        "actor_decision_continuation_excluded_count": int(
            actor_decision_continuation_excluded_count
        ),
        "actor_decision_min_hold_excluded_count": int(
            actor_decision_min_hold_excluded_count
        ),
        "actor_decision_illegal_excluded_count": int(
            actor_decision_illegal_excluded_count
        ),
        "actor_decision_dispatch_failure_excluded_count": int(
            actor_decision_dispatch_failure_excluded_count
        ),
        "actor_decision_override_excluded_count": int(
            actor_decision_override_excluded_count
        ),
        "actor_eligible_tls_count": int(actor_eligible_tls_count),
        "actor_sampled_tls_count": int(actor_sampled_tls_count),
        "actor_forward_tls_count": int(actor_forward_tls_count),
        "actor_forward_blocked_tls_count": int(actor_forward_blocked_tls_count),
        "actor_blocked_min_green_count": int(actor_blocked_min_green_count),
        "actor_blocked_transition_count": int(actor_blocked_transition_count),
        "actor_blocked_pending_target_count": int(actor_blocked_pending_target_count),
        "decision_eligibility_mode": str(normalized_decision_eligibility_mode),
        "pre_dispatch_legal_mask_mode": str(normalized_pre_dispatch_legal_mask_mode),
        "enable_decision_eligibility_mask": bool(
            normalized_enable_decision_eligibility_mask
        ),
        "enable_pre_dispatch_legal_mask": bool(
            normalized_enable_pre_dispatch_legal_mask
        ),
        "decision_eligible_count": int(decision_eligible_count),
        "decision_ineligible_count": int(decision_ineligible_count),
        "decision_eligible_rate": round(
            float(decision_eligible_count)
            / max(1, int(decision_eligible_count) + int(decision_ineligible_count)),
            8,
        ),
        "ineligible_reason_min_hold": int(ineligible_reason_min_hold),
        "ineligible_reason_transition": int(ineligible_reason_transition),
        "ineligible_reason_forced_hold": int(ineligible_reason_forced_hold),
        "ineligible_reason_no_legal_candidate": int(ineligible_reason_no_legal_candidate),
        "legal_candidate_count_mean": _mean_scalar(legal_candidate_count_mean_values),
        "legal_candidate_count_min": _min_scalar(legal_candidate_count_min_values),
        "legal_candidate_count_max": _max_scalar(legal_candidate_count_max_values),
        "no_legal_candidate_count": int(no_legal_candidate_count),
        "pre_dispatch_mask_applied_count": int(pre_dispatch_mask_applied_count),
        "candidate_mask_before_legal_count": int(candidate_mask_before_legal_count),
        "candidate_mask_after_legal_count": int(candidate_mask_after_legal_count),
        "return_mean": _mean_scalar(return_mean_values),
        "return_std": _mean_scalar(return_std_values),
        "return_min": _min_scalar(return_min_values),
        "return_max": _max_scalar(return_max_values),
        "bootstrap_value_mean": _mean_scalar(bootstrap_value_mean_values),
        "bootstrap_used_rate": _mean_scalar(bootstrap_used_rate_values),
        "raw_local_wait_delta_reward": diagnostic_fields["raw_local_wait_delta_reward"],
        "scaled_local_wait_reward": diagnostic_fields["scaled_local_wait_reward"],
        "sumo_default_diff_wait_component": diagnostic_fields[
            "sumo_default_diff_wait_component"
        ],
        "local_wait_component": diagnostic_fields["local_wait_component"],
        "scaled_local_wait_component": diagnostic_fields[
            "scaled_local_wait_component"
        ],
        "reward_components": diagnostic_fields["reward_components"],
        "r2_component_weights": diagnostic_fields["r2_component_weights"],
        "pressure_component_weights": diagnostic_fields["pressure_component_weights"],
        "r2_local_component": diagnostic_fields["r2_local_component"],
        "r2_network_progress_component": diagnostic_fields[
            "r2_network_progress_component"
        ],
        "r2_completion_component": diagnostic_fields["r2_completion_component"],
        "r2_unfinished_component": diagnostic_fields["r2_unfinished_component"],
        "r2_total_reward": diagnostic_fields["r2_total_reward"],
        "pressure_abs_component": diagnostic_fields["pressure_abs_component"],
        "pressure_delta_component": diagnostic_fields["pressure_delta_component"],
        "pressure_enhanced_pressure_component": diagnostic_fields[
            "pressure_enhanced_pressure_component"
        ],
        "pressure_enhanced_wait_component": diagnostic_fields[
            "pressure_enhanced_wait_component"
        ],
        "pressure_enhanced_completion_component": diagnostic_fields[
            "pressure_enhanced_completion_component"
        ],
        "pressure_enhanced_spillback_component": diagnostic_fields[
            "pressure_enhanced_spillback_component"
        ],
        "regional_reward": diagnostic_fields["regional_reward"],
        "regional_cost_before": diagnostic_fields["regional_cost_before"],
        "regional_cost_after": diagnostic_fields["regional_cost_after"],
        "regional_cost_delta": diagnostic_fields["regional_cost_delta"],
        "local_cost_before": diagnostic_fields["local_cost_before"],
        "local_cost_after": diagnostic_fields["local_cost_after"],
        "neighbor_cost_before": diagnostic_fields["neighbor_cost_before"],
        "neighbor_cost_after": diagnostic_fields["neighbor_cost_after"],
        "local_pressure_before": diagnostic_fields["local_pressure_before"],
        "local_pressure_after": diagnostic_fields["local_pressure_after"],
        "local_efficiency_before": diagnostic_fields["local_efficiency_before"],
        "local_efficiency_after": diagnostic_fields["local_efficiency_after"],
        "downstream_pressure_before": diagnostic_fields["downstream_pressure_before"],
        "downstream_pressure_after": diagnostic_fields["downstream_pressure_after"],
        "missing_downstream_relation_count": diagnostic_fields["missing_downstream_relation_count"],
        "reward_delta_scale": diagnostic_fields["reward_delta_scale"],
        "delta_improvement": diagnostic_fields["delta_improvement"],
        "excess_post_cost_penalty": diagnostic_fields["excess_post_cost_penalty"],
        "effective_release_guard": diagnostic_fields["effective_release_guard"],
        "highq_keep_guard_component": diagnostic_fields["highq_keep_guard_component"],
        "highq_keep_guard_trigger_rate": diagnostic_fields["highq_keep_guard_trigger_rate"],
        "highq_keep_guard_queue_mean": diagnostic_fields["highq_keep_guard_queue_mean"],
        "served_demand_share": diagnostic_fields["served_demand_share"],
        "served_blocked_demand_ratio": diagnostic_fields["served_blocked_demand_ratio"],
        "demand_gate": diagnostic_fields["demand_gate"],
        "pressure_gate": diagnostic_fields["pressure_gate"],
        "delta_scale": diagnostic_fields["delta_scale"],
        "cost_scale": diagnostic_fields["cost_scale"],
        "safe_cost_threshold": diagnostic_fields["safe_cost_threshold"],
        "reward_nan_count": diagnostic_fields["reward_nan_count"],
        "reward_inf_count": diagnostic_fields["reward_inf_count"],
        "mean_advantage": _mean_scalar(advantage_values),
        "advantage_mean": diagnostic_fields["advantage_mean"],
        "advantage_std": diagnostic_fields["advantage_std"],
        "advantage_abs_mean": _mean_scalar(advantage_abs_mean_values),
        "advantage_policy_transform": str(normalized_advantage_policy_transform),
        "raw_actor_advantage_mean": _mean_scalar(raw_actor_advantage_mean_values),
        "raw_actor_advantage_std": _mean_scalar(raw_actor_advantage_std_values),
        "raw_actor_advantage_abs_mean": _mean_scalar(raw_actor_advantage_abs_mean_values),
        "policy_actor_advantage_mean": _mean_scalar(policy_actor_advantage_mean_values),
        "policy_actor_advantage_std": _mean_scalar(policy_actor_advantage_std_values),
        "policy_actor_advantage_abs_mean": _mean_scalar(policy_actor_advantage_abs_mean_values),
        "advantage_transform_fallback": ";".join(sorted(advantage_transform_fallback_reasons_seen)),
        "advantage_transform_fallback_count": int(advantage_transform_fallback_count),
        "advantage_transform_valid_count": int(advantage_transform_valid_count_total),
        "value_mean": diagnostic_fields["value_mean"],
        "value_std": diagnostic_fields["value_std"],
        "mean_entropy": diagnostic_fields["mean_entropy"],
        "action_distribution": diagnostic_fields["action_distribution"],
        "tls_phase_distribution": diagnostic_fields["tls_phase_distribution"],
        "phase_switch_count": diagnostic_fields["phase_switch_count"],
        "mean_actor_grad_norm": _mean_scalar(actor_grad_norm_values),
        "mean_critic_grad_norm": _mean_scalar(critic_grad_norm_values),
        "actor_parameter_delta_abs_sum": round(float(actor_parameter_delta_abs_sum), 8),
        "critic_parameter_delta_abs_sum": round(float(critic_parameter_delta_abs_sum), 8),
        "mean_queue_vehicle_count": _mean_scalar(queue_vehicle_count_values),
        "mean_total_waiting_time_sec": _mean_scalar(total_waiting_time_values),
        "mean_vehicle_time_loss_sec": _mean_scalar(vehicle_time_loss_values),
        "throughput_vehicle_count": int(throughput_vehicle_count),
        "average_travel_time": baseline_episode_metrics.get("average_travel_time"),
        "average_waiting_time": baseline_episode_metrics.get("average_waiting_time"),
        "average_queue_length": baseline_episode_metrics.get("average_queue_length"),
        "throughput": baseline_episode_metrics.get("throughput"),
        "total_waiting_time": baseline_episode_metrics.get("total_waiting_time"),
        "halting_vehicles": baseline_episode_metrics.get("halting_vehicles"),
        "average_speed": baseline_episode_metrics.get("average_speed"),
        "delay": baseline_episode_metrics.get("delay"),
        "libsignal_travel_time": baseline_episode_metrics.get(
            "libsignal_travel_time"
        ),
        "libsignal_throughput": baseline_episode_metrics.get(
            "libsignal_throughput"
        ),
        "libsignal_queue": baseline_episode_metrics.get("libsignal_queue"),
        "libsignal_delay": baseline_episode_metrics.get("libsignal_delay"),
        "phase_switch_frequency": baseline_episode_metrics.get(
            "phase_switch_frequency"
        ),
        "completion_rate_valid": baseline_episode_metrics.get("completion_rate_valid"),
        "completion_rate_denominator": baseline_episode_metrics.get("completion_rate_denominator"),
        "completion_rate_status": baseline_episode_metrics.get("completion_rate_status"),
        "metric_consistency_warning": baseline_episode_metrics.get("metric_consistency_warning"),
        "all_tripinfo_count": baseline_episode_metrics.get("all_tripinfo_count"),
        "completed_tripinfo_count": baseline_episode_metrics.get(
            "completed_tripinfo_count"
        ),
        "unfinished_tripinfo_count": baseline_episode_metrics.get(
            "unfinished_tripinfo_count"
        ),
        "observed_vehicle_count": baseline_episode_metrics.get(
            "observed_vehicle_count"
        ),
        "completion_rate": baseline_episode_metrics.get("completion_rate"),
        "completed_average_waiting_time": baseline_episode_metrics.get(
            "completed_average_waiting_time"
        ),
        "arrived_vehicle_count": int(arrived_vehicle_count),
        "departed_vehicle_count": int(departed_vehicle_count),
        "starting_teleport_count": int(starting_teleport_count),
        "ending_teleport_count": int(ending_teleport_count),
        "collision_vehicle_count": int(collision_vehicle_count),
        "emergency_brake_vehicle_count": int(emergency_brake_vehicle_count),
        "sim_begin": float(sumo_time_settings["begin"]),
        "sim_end": float(sumo_time_settings["end"]),
        "episode_setup_seconds": round(float(episode_setup_seconds), 6),
        "rollout_loop_seconds": round(float(rollout_loop_seconds), 6),
        "observation_seconds": round(float(observation_seconds), 6),
        "model_forward_seconds": round(float(model_forward_seconds), 6),
        "action_selection_seconds": round(float(action_selection_seconds), 6),
        "action_legality_seconds": round(float(action_legality_seconds), 6),
        "dispatch_alignment_diagnostics_seconds": round(float(dispatch_alignment_diagnostics_seconds), 6),
        "dispatch_seconds": round(float(dispatch_seconds), 6),
        "reward_return_seconds": round(float(reward_return_seconds), 6),
        "post_update_accounting_seconds": round(
            float(post_update_accounting_seconds),
            6,
        ),
        "env_close_seconds": round(float(env_close_seconds), 6),
        "metric_parse_seconds": metric_parse_seconds,
        "env_seconds": round(float(env_seconds), 6),
        "training_update_seconds": round(float(training_update_seconds), 6),
        "lanearea_average_speed": baseline_episode_metrics.get("lanearea_average_speed"),
        "episode_wall_time_sec": round(float(time.perf_counter() - episode_start), 6),
        "total_wall_time_sec": round(float(time.perf_counter() - episode_start), 6),
    }
    preserve_episode_raw_artifacts(
        episode_metrics_csv=episode_metrics_csv,
        split='train',
        episode=int(train_episode),
        tripinfo_output=tripinfo_output,
        lanearea_output_paths=lanearea_output_paths,
        raw_artifact_policy=raw_artifact_policy,
        preserve_selected_artifacts=(
            bool(preserve_selected_artifacts)
            or row["status"] != "passed"
            or int(row["logits_nan_count"]) > 0
            or int(row["logits_inf_count"]) > 0
        ),
        metric_source=_candidate_metric_source(row),
        scenario=scenario,
        seed=int(seed),
        episode_seed_mode=episode_seed_mode,
        episode_duration=episode_duration,
        sumocfg_path=scenario_config["sumocfg"],
        notes=f"episode_cycle={int(episode_cycle)}",
    )
    if audit_is_enabled:
        _finalize_episode_audit(
            audit_dir=audit_dir,
            run_label=audit_run_label_value,
            train_episode=int(train_episode),
            audit_start=audit_start,
            enable_reset_audit=bool(enable_reset_audit),
            enable_movement_audit=bool(enable_movement_audit),
            enable_action_quality_audit=bool(enable_action_quality_audit),
            enable_semantic_mapping_audit=bool(enable_semantic_mapping_audit),
            movement_audit_detail=normalized_movement_audit_detail,
            movement_rows=audit_movement_rows,
            action_rows=audit_action_rows,
        )
    return (
        row,
        actor,
        critic,
        actor_optimizer,
        critic_optimizer,
        reference_dims,
    )


def _run_eval_episode(
    *,
    scenario: str,
    eval_round: int,
    at_train_episode: int,
    eval_index: int,
    base_seed: int,
    seed: int,
    episode_seed_mode: str,
    episode_metrics_csv: str | None,
    raw_artifact_policy: str = DEFAULT_RAW_ARTIFACT_POLICY,
    preserve_selected_artifacts: bool = False,
    actor,
    reference_dims,
    candidate_feature_version: str,
    movement_feature_group: str,
    movement_token_version: str = CURRENT5_MOVEMENT_TOKEN_VERSION,
    neighbor_context_mode: str = NEIGHBOR_CONTEXT_MODE_OFF,
    candidate_scoring_profile: str = DEFAULT_CANDIDATE_SCORING_PROFILE,
    lambda_quality: float = 0.10,
    state_feature_version: str,
    semantic_mask_mode: str,
    static_context_cache: bool = True,
    lane_metric_snapshot: bool = True,
    sumo_steps_per_decision: int,
    sumo_metric_profile: str = LEGACY_SUMO_METRIC_PROFILE,
    dispatch_policy: str = DISPATCH_POLICY_SUMO_NATIVE_TRANSITION,
    dispatch_min_hold_decisions: int = 0,
    sumo_backend: str = DEFAULT_SUMO_BACKEND,
    reward_mode: str,
    reward_profile: str = DEFAULT_REWARD_PROFILE,
    reward_scale: float,
    reward_diagnostics_mode: str = DEFAULT_REWARD_DIAGNOSTICS_MODE,
    diagnostics_accumulator_mode: str = DEFAULT_DIAGNOSTICS_ACCUMULATOR_MODE,
    r2_component_weights: dict[str, Any] | None,
    pressure_component_weights: dict[str, Any] | None,
    candidate_level_diagnostics_csv: str | None = None,
    candidate_level_diagnostics_max_samples_per_episode: int = 0,
    candidate_level_diagnostics_top_k: int = 3,
    candidate_level_diagnostics_run_id: str | None = None,
    candidate_level_diagnostics_label: str | None = None,
    probe_action_mode: str = "greedy",
    probe_sampling_temperature: float = 1.0,
    probe_epsilon: float = 0.0,
    probe_exploration_seed: int | None = None,
):
    normalized_sumo_metric_profile = normalize_sumo_metric_profile(
        sumo_metric_profile
    )
    scenario_config = get_scenario_config(scenario)
    sumo_time_settings = _parse_sumo_time_settings(scenario_config["sumocfg"])
    episode_duration = max(
        1.0,
        float(sumo_time_settings["end"]) - float(sumo_time_settings["begin"]),
    )
    sumo_step_length = float(sumo_time_settings["step_length"])
    tripinfo_output = _make_tripinfo_output_path(
        scope="eval",
        scenario=scenario,
        seed=seed,
    )
    env = SumoEnv(
        scenario_config["sumocfg"],
        gui=False,
        state_feature_version=state_feature_version,
        sumo_backend=sumo_backend,
    )
    episode_start = time.perf_counter()
    env_seconds = 0.0
    metric_parse_seconds = 0.0
    lanearea_output_paths = resolve_sumo_lanearea_output_paths(scenario_config["sumocfg"])
    for lanearea_output_path in lanearea_output_paths:
        if lanearea_output_path.exists():
            try:
                lanearea_output_path.unlink()
            except OSError:
                pass
    env.start(seed=seed, tripinfo_output=str(tripinfo_output))
    baseline_queue_tracker = (
        UnifiedEpisodeMetricTracker()
        if normalized_sumo_metric_profile
        == BASELINE_PORTABLE_SUMO_FOUR_METRIC_PROFILE
        else None
    )
    baseline_queue_lane_ids: tuple[str, ...] = ()
    normalized_movement_feature_group = _normalize_runtime_movement_feature_group(
        candidate_feature_version,
        movement_feature_group,
    )
    normalized_candidate_scoring_profile = validate_candidate_scoring_profile(
        candidate_scoring_profile
    )
    normalized_lambda_quality = float(lambda_quality)
    generic_movement_feature_enabled = _generic_movement_token_feature_enabled(candidate_feature_version)
    movement_service_age_by_tls: dict[str, dict[str, float]] = {}
    normalized_reward_mode = _normalize_reward_mode(reward_mode)
    normalized_reward_profile = _normalize_reward_profile(reward_profile)
    normalized_reward_scale = _normalize_reward_scale(reward_scale)
    normalized_reward_diagnostics_mode = _normalize_reward_diagnostics_mode(
        reward_diagnostics_mode
    )
    _normalize_diagnostics_accumulator_mode(diagnostics_accumulator_mode)
    normalized_r2_component_weights = _normalize_r2_component_weights(
        r2_component_weights
    )
    normalized_pressure_component_weights = _normalize_pressure_component_weights(
        pressure_component_weights
    )
    candidate_level_diagnostics_path = str(candidate_level_diagnostics_csv) if candidate_level_diagnostics_csv else None
    candidate_level_diag_max_samples = max(0, int(candidate_level_diagnostics_max_samples_per_episode))
    candidate_level_diag_top_k = max(1, int(candidate_level_diagnostics_top_k))
    candidate_level_diag_enabled = bool(candidate_level_diagnostics_path and candidate_level_diag_max_samples > 0)
    candidate_level_estimated_decisions = max(
        1,
        int(math.ceil(float(episode_duration) / max(1.0e-6, float(sumo_steps_per_decision) * float(sumo_step_length)))),
    )
    candidate_level_diag_sample_stride = max(
        1,
        int(math.ceil(candidate_level_estimated_decisions / max(1, candidate_level_diag_max_samples))),
    )
    candidate_level_diag_written_count = 0
    candidate_level_diag_run_id = str(candidate_level_diagnostics_run_id or "eval_no_update_candidate_replay")
    candidate_level_diag_label = str(candidate_level_diagnostics_label or "eval_greedy_no_update")
    normalized_probe_action_mode = str(probe_action_mode).strip().lower()
    if normalized_probe_action_mode not in {"greedy", "categorical", "epsilon_greedy", "temperature"}:
        raise ValueError(f"Unsupported probe_action_mode: {probe_action_mode!r}.")
    probe_exploration_generator: torch.Generator | None = None
    baseline_episode_metrics: dict[str, Any] = {}
    episode_traffic_metrics: dict[str, Any] = {}
    try:
        decision_count = 0
        successful_decision_count = 0
        transition_count = 0
        dispatch_success_count = 0
        next_observation_valid_count = 0
        logits_nan_count = 0
        logits_inf_count = 0
        reward_values = []
        raw_local_wait_delta_values = []
        scaled_local_wait_reward_values = []
        sumo_default_diff_wait_values = []
        pressure_before_sample_values = []
        pressure_after_sample_values = []
        unicorn_in_queue_sample_values = []
        unicorn_out_queue_sample_values = []
        unicorn_total_queue_sample_values = []
        missing_outgoing_lane_count_sample_values = []
        reward_component_samples = {
            field_name: [] for field_name in ALL_REWARD_COMPONENT_FIELDS
        }
        reward_component_availability = {
            field_name: False for field_name in ALL_REWARD_COMPONENT_FIELDS
        }
        reward_component_reasons: dict[str, str] = {}
        wait_before_sample_values = []
        wait_after_sample_values = []
        action_idx_counts: dict[str, int] = {}
        tls_phase_counts: dict[str, int] = {}
        greedy_sample_match_rate_values = []
        sampled_action_entropy_values = []
        top1_action_share_values = []
        top2_logit_margin_mean_values = []
        top2_logit_margin_std_values = []
        valid_candidate_count_mean_values = []
        invalid_candidate_sampled_count = 0
        no_valid_candidate_fallback_count = 0
        logprob_values = []
        entropy_values = []
        queue_vehicle_count_values = []
        total_waiting_time_values = []
        vehicle_time_loss_values = []
        arrived_vehicle_count = 0
        departed_vehicle_count = 0
        starting_teleport_count = 0
        ending_teleport_count = 0
        collision_vehicle_count = 0
        emergency_brake_vehicle_count = 0
        phase_switch_count = 0
        dispatch_safety_block_count = 0
        direct_green_switch_count = 0
        transition_phase_available_but_skipped_count = 0
        transition_phase_missing_count = 0
        transition_guard_applied_count = 0
        transition_guard_missing_count = 0
        last_selected_phase_by_tls: dict[str, int] = {}
        observed_phase_by_tls: dict[str, int] = {}
        phase_hold_steps_by_tls: dict[str, int] = {}
        dispatch_state_by_tls: dict[str, dict[str, Any]] = {}
        sumo_default_wait_tracker: dict[str, dict[str, float]] = {}
        libsignal_metric_accumulator: LibSignalAuxiliaryMetricAccumulator | None = None
        dims = None
        cached_observation_batch = None
        active_recent_feature_enabled = _active_p_recent_activity_enabled(candidate_feature_version)
        recent_activity_by_tls: dict[str, dict[str, int]] = {}
        reset_hold_runtime_state(actor)
        while env.get_sim_time() < float(sumo_time_settings["end"]):
            obs, batch = _take_or_reuse_observation_batch(
                cached_observation_batch=cached_observation_batch,
                env=env,
                candidate_feature_version=candidate_feature_version,
                state_feature_version=state_feature_version,
                semantic_mask_mode=semantic_mask_mode,
                dispatch_policy=dispatch_policy,
                static_context_cache=static_context_cache,
                lane_metric_snapshot=lane_metric_snapshot,
                movement_service_age_by_tls=(
                    movement_service_age_by_tls
                    if generic_movement_feature_enabled
                    else None
                ),
                recently_active_movement_ids_by_tls=(
                    _recently_active_movement_ids_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_age_by_tls=(
                    _recent_activity_age_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_window=(
                    ACTIVE_P_RECENT_ACTIVITY_WINDOW
                    if active_recent_feature_enabled
                    else None
                ),
                movement_feature_group=normalized_movement_feature_group,
                movement_token_version=movement_token_version,
                neighbor_context_mode=neighbor_context_mode,
            )
            cached_observation_batch = None
            observation_runtime = _get_latest_observation_runtime(env)
            dims = batch
            _ensure_reference_dims(batch, reference_dims)
            t = _batch_to_tensors(batch)
            tls_ids = [str(o["tls_id"]) for o in obs]
            if baseline_queue_tracker is not None and not baseline_queue_lane_ids:
                baseline_queue_lane_ids = controlled_incoming_lane_ids(traci, tls_ids)
            phase_hold_state = refresh_phase_hold_state_from_observations(
                observations=obs,
                previous_phase_by_tls=observed_phase_by_tls,
                previous_hold_steps_by_tls=phase_hold_steps_by_tls,
            )
            current_phase_by_tls = phase_hold_state["current_phase_by_tls"]
            observed_phase_by_tls = phase_hold_state["observed_phase_by_tls"]
            phase_hold_steps_by_tls = phase_hold_state["phase_hold_steps_by_tls"]
            phase_states_by_tls = {
                str(o["tls_id"]): dict(o.get("phase_states_by_id", {}))
                for o in obs
            }
            phase_min_durations_by_tls = {
                str(o["tls_id"]): dict(o.get("phase_min_durations_by_id", {}))
                for o in obs
            }
            phase_next_by_tls = {
                str(o["tls_id"]): dict(o.get("phase_next_by_id", {}))
                for o in obs
            }
            lane_ids = list(observation_runtime.get("lane_ids", [])) or _collect_controlled_lane_ids(
                tls_ids
            )
            tls_static_contexts = dict(observation_runtime.get("tls_static_contexts", {}))
            lane_metric_snapshot_before = dict(
                observation_runtime.get("lane_metric_snapshot", {})
            )
            eval_action_mask = t["cand_mask"]
            if dispatch_policy == DISPATCH_POLICY_SUMO_NATIVE_TRANSITION:
                eval_action_mask, _native_transition_eval_selection_diagnostics = (
                    build_native_transition_action_selection_mask(
                        tls_ids=tls_ids,
                        candidate_phase_ids=t["candidate_phase_ids"],
                        cand_mask=eval_action_mask,
                        dispatch_state_by_tls=dispatch_state_by_tls,
                    )
                )
                eval_action_mask = eval_action_mask.to(
                    device=t["cand_mask"].device,
                    dtype=torch.bool,
                )
            eval_hold_actor_eligible = eval_action_mask.sum(dim=1) > 1
            eval_hold_fallback = eval_action_mask.to(dtype=torch.int64).argmax(dim=1)
            (
                eval_hold_actor_eligible,
                eval_hold_fallback,
                eval_hold_forced_mask,
            ) = apply_hold_commitment(
                actor,
                tls_ids,
                t["candidate_phase_ids"],
                eval_action_mask,
                eval_hold_actor_eligible,
                eval_hold_fallback,
                current_phase_by_tls=current_phase_by_tls,
                phase_states_by_tls=phase_states_by_tls,
                dispatch_state_by_tls=dispatch_state_by_tls,
            )
            if bool(eval_hold_forced_mask.any()):
                eval_action_mask = eval_action_mask.clone()
                eval_action_mask[eval_hold_forced_mask] = False
                eval_action_mask[
                    eval_hold_forced_mask,
                    eval_hold_fallback[eval_hold_forced_mask],
                ] = True
            with torch.no_grad():
                actor_output = actor(**_actor_kwargs_for_tensors(actor, t, device=t["cand_mask"].device))
                logits = actor_output["attention_logits"]
                candidate_quality_features, _candidate_quality_tensor_diagnostics = (
                    build_candidate_quality_feature_tensors_if_needed(
                        observations=obs,
                        lane_metric_snapshot=lane_metric_snapshot_before,
                        tls_ids=tls_ids,
                        logits=logits,
                        candidate_scoring_profile=normalized_candidate_scoring_profile,
                        lambda_quality=normalized_lambda_quality,
                        shadow_feature_builder=_build_release_blockage_shadow_features_by_tls,

                        candidate_scalar_features=t.get("cand_feat"),

                        candidate_scalar_feature_names=(

                            list(obs[0].get("feature_schema", [])) if obs else []

                        ),
                    )
                )
                adapter_result = apply_candidate_scoring_adapter(
                    logits=logits.detach(),
                    cand_mask=eval_action_mask,
                    candidate_scoring_profile=normalized_candidate_scoring_profile,
                    lambda_quality=normalized_lambda_quality,
                    candidate_quality_features=candidate_quality_features,
                )
                policy_logits = adapter_result.adjusted_logits
                if probe_exploration_generator is None:
                    probe_exploration_generator = torch.Generator(device=policy_logits.device)
                    probe_exploration_generator.manual_seed(
                        int(probe_exploration_seed if probe_exploration_seed is not None else seed)
                    )
                (
                    action_idx,
                    _greedy_action_idx,
                    selected_logprob,
                    entropy,
                    _greedy_match_mask,
                    action_selection_diagnostics,
                ) = select_candidate_actions(
                    policy_logits.detach(),
                    eval_action_mask,
                    mode=normalized_probe_action_mode,
                    temperature=float(probe_sampling_temperature),
                    epsilon=float(probe_epsilon),
                    generator=probe_exploration_generator,
                )
                phase_id = t["candidate_phase_ids"].gather(
                    1,
                    action_idx[:, None],
                ).squeeze(1)
                eval_hold_sample = sample_hold_actions(
                    actor_output,
                    action_idx,
                    eval_hold_actor_eligible & ~eval_hold_forced_mask,
                    mode=normalized_probe_action_mode,
                    temperature=float(probe_sampling_temperature),
                    generator=probe_exploration_generator,
                )
                greedy_sample_match_rate_values.append(
                    float(action_selection_diagnostics.get("greedy_sample_match_rate", 0.0))
                )
                sampled_action_entropy_values.append(
                    float(action_selection_diagnostics.get("sampled_action_entropy", 0.0))
                )
                top1_action_share_values.append(
                    float(action_selection_diagnostics.get("top1_action_share", 0.0))
                )
                top2_logit_margin_mean_values.append(
                    float(action_selection_diagnostics.get("top2_logit_margin_mean", 0.0))
                )
                top2_logit_margin_std_values.append(
                    float(action_selection_diagnostics.get("top2_logit_margin_std", 0.0))
                )
                valid_candidate_count_mean_values.append(
                    float(action_selection_diagnostics.get("valid_candidate_count_mean", 0.0))
                )
                invalid_candidate_sampled_count += int(
                    action_selection_diagnostics.get("invalid_candidate_sampled_count", 0)
                )
                no_valid_candidate_fallback_count += int(
                    action_selection_diagnostics.get("no_valid_candidate_fallback_count", 0)
                )
            if (
                candidate_level_diag_enabled
                and candidate_level_diag_written_count < candidate_level_diag_max_samples
                and int(decision_count) % int(candidate_level_diag_sample_stride) == 0
            ):
                candidate_level_rows = build_candidate_decision_sample_rows(
                    run_id=candidate_level_diag_run_id,
                    transform=candidate_level_diag_label,
                    seed=int(seed),
                    episode=int(at_train_episode),
                    decision_step=int(decision_count),
                    tls_ids=tls_ids,
                    logits=logits.detach(),
                    cand_mask=eval_action_mask.detach(),
                    action_idx=action_idx.detach(),
                    greedy_action_idx=_greedy_action_idx.detach(),
                    greedy_match_mask=_greedy_match_mask.detach(),
                    candidate_phase_ids=t["candidate_phase_ids"],
                    candidate_movement_mask=t.get("candidate_movement_mask"),
                    movement_token_mask=t.get("movement_token_mask"),
                    cand_feat=t.get("cand_feat"),
                    candidate_feature_names=(
                        list(obs[0].get("feature_schema", [])) if obs else []
                    ),
                    movement_tokens=t.get("movement_tokens"),
                    movement_token_field_names=(
                        list(obs[0].get("movement_token_field_names", [])) if obs else []
                    ),
                    candidate_movement_context=t.get("candidate_movement_context"),
                    candidate_movement_context_field_names=list(
                        batch.get("candidate_movement_context_field_names", []) or []
                    ),
                    selected_sumo_phase_ids=phase_id.detach(),
                    movement_stats_by_tls=_build_candidate_level_movement_stats_by_tls(
                        tls_ids=tls_ids,
                        tls_static_contexts=tls_static_contexts,
                        lane_metric_snapshot=lane_metric_snapshot_before,
                        movement_service_age_by_tls=movement_service_age_by_tls,
                    ),
                    candidate_quality_features_by_tls=(
                        _build_release_blockage_shadow_features_by_tls(
                            observations=obs,
                            lane_metric_snapshot=lane_metric_snapshot_before,
                            candidate_feature_version=candidate_feature_version,
                        )
                    ),
                    candidate_phase_debug_by_tls=_build_candidate_phase_debug_by_tls(obs),
                    actor_internal_tensors=actor_output if isinstance(actor_output, dict) else None,
                    max_samples_per_episode=max(
                        0,
                        int(candidate_level_diag_max_samples) - int(candidate_level_diag_written_count),
                    ),
                    top_k=int(candidate_level_diag_top_k),
                )
                append_candidate_decision_sample_rows(candidate_level_diagnostics_path, candidate_level_rows)
                candidate_level_diag_written_count += int(len(candidate_level_rows))
            libsignal_metric_accumulator = _observe_libsignal_lane_snapshot(
                libsignal_metric_accumulator,
                tls_static_contexts=tls_static_contexts,
                lane_metric_snapshot=lane_metric_snapshot_before,
            )
            for tls_index, tls_id in enumerate(tls_ids):
                selected_phase_id = int(phase_id[tls_index])
                previous_phase_id = last_selected_phase_by_tls.get(tls_id)
                if previous_phase_id is not None and previous_phase_id != selected_phase_id:
                    phase_switch_count += 1
                last_selected_phase_by_tls[tls_id] = selected_phase_id
            legal_phase_ids_by_tls = {
                str(o["tls_id"]): [
                    int(v) for v in np.asarray(o["candidate_phase_ids"], dtype=np.int32)
                ]
                for o in obs
            }
            wait_before_by_tls = {
                str(o["tls_id"]): compute_local_wait_norm(o) for o in obs
            }
            reward_runtime_requirements = get_reward_runtime_requirements(
                reward_mode=normalized_reward_mode,
                reward_diagnostics_mode=normalized_reward_diagnostics_mode,
            )
            sumo_default_before_snapshot = None
            if reward_runtime_requirements["needs_sumo_default"]:
                sumo_default_before_snapshot = _compute_sumo_default_wait_snapshot(
                    tls_ids=tls_ids,
                    vehicle_wait_tracker=sumo_default_wait_tracker,
                )
                if not sumo_default_before_snapshot.get("available", False):
                    raise RuntimeError(
                        "Unable to compute SUMO default diff wait before-step snapshot: "
                        + str(sumo_default_before_snapshot.get("reason", "unknown"))
                    )
            pressure_before_by_tls = {}
            if reward_runtime_requirements["needs_pressure"]:
                pressure_before_by_tls = {
                    str(tls_id): (
                        _build_tls_pressure_snapshot_from_parts(
                            tls_id=str(tls_id),
                            controlled_lanes=list(
                                tls_static_contexts[str(tls_id)].unique_controlled_lanes
                            ),
                            controlled_links=list(
                                tls_static_contexts[str(tls_id)].controlled_links
                            ),
                            lane_metric_snapshot=lane_metric_snapshot_before,
                        )
                        if lane_metric_snapshot_before and str(tls_id) in tls_static_contexts
                        else _build_tls_pressure_snapshot(str(tls_id))
                    )
                    for tls_id in tls_ids
                }
                unavailable_pressure_before = [
                    f"{tls_id}:{payload.get('reason', 'unknown')}"
                    for tls_id, payload in pressure_before_by_tls.items()
                    if not bool(payload.get("available", False))
                ]
                if unavailable_pressure_before:
                    raise RuntimeError(
                        "Unable to compute pressure snapshot before-step: "
                        + ";".join(unavailable_pressure_before)
                    )
            network_state_before = (
                _build_network_state_from_lane_ids(
                    lane_ids,
                    lane_metric_snapshot=lane_metric_snapshot_before,
                )
                if reward_runtime_requirements["needs_network_state"] and lane_metric_snapshot_before
                else _build_network_state_from_lane_ids(lane_ids)
                if reward_runtime_requirements["needs_network_state"]
                else None
            )
            episode_counter_before = {
                "arrived_vehicle_count": int(arrived_vehicle_count),
                "departed_vehicle_count": int(departed_vehicle_count),
            }
            step_traffic_counter = _build_step_traffic_counter()

            def measured_step_fn(after_sumo_step=None):
                nonlocal env_seconds
                step_start = time.perf_counter()
                _step_and_collect_traffic(
                    env=env,
                    lane_ids=lane_ids,
                    sumo_steps_per_decision=int(sumo_steps_per_decision),
                    sim_end=float(sumo_time_settings["end"]),
                    counter=step_traffic_counter,
                    after_sumo_step=after_sumo_step,
                )
                env_seconds += time.perf_counter() - step_start

            decision_metric_sim_time_before = float(env.get_sim_time())
            dispatch_rows = dispatch_multi_control_actions(
                tls_ids=tls_ids,
                action_idx=action_idx.detach().cpu().numpy().astype(np.int32),
                candidate_phase_ids=np.asarray(batch["candidate_phase_ids"], dtype=np.int32),
                cand_mask=np.asarray(batch["cand_mask"], dtype=np.bool_),
                legal_phase_ids_by_tls=legal_phase_ids_by_tls,
                step_fn=measured_step_fn,
                step_with_phase_callback_fn=measured_step_fn,
                dispatch_policy=dispatch_policy,
                current_phase_by_tls=current_phase_by_tls,
                phase_hold_steps_by_tls=phase_hold_steps_by_tls,
                phase_states_by_tls=phase_states_by_tls,
                phase_next_by_tls=phase_next_by_tls,
                phase_min_durations_by_tls=phase_min_durations_by_tls,
                dispatch_state_by_tls=dispatch_state_by_tls,
                current_sim_time=float(env.get_sim_time()),
                decision_step_seconds=float(sumo_steps_per_decision) * float(sumo_step_length),
                min_hold_decisions=int(dispatch_min_hold_decisions),
                phase_observation_mode="none",
            )
            if baseline_queue_tracker is not None and baseline_queue_lane_ids:
                decision_metric_step_seconds = max(
                    0.0,
                    float(env.get_sim_time()) - decision_metric_sim_time_before,
                )
                if decision_metric_step_seconds > 0.0:
                    observe_baseline_portable_queue_decision(
                        baseline_queue_tracker,
                        traci,
                        lane_ids=baseline_queue_lane_ids,
                        step_seconds=decision_metric_step_seconds,
                    )
            dispatch_state_by_tls = {
                str(row.get("tls_id", "")): dict(row.get("dispatch_state_after", {}))
                for row in dispatch_rows
                if str(row.get("tls_id", ""))
            }
            eval_agent_mask = t.get(
                "agent_mask", torch.ones_like(action_idx, dtype=torch.bool)
            )
            eval_selected_legal = eval_action_mask.gather(
                1, action_idx[:, None]
            ).squeeze(1)
            eval_clean_mask, _ = _build_v83_clean_actor_loss_mask(
                dispatch_rows=dispatch_rows,
                candidate_phase_ids=t["candidate_phase_ids"],
                cand_mask=t["cand_mask"],
                actor_action_idx=action_idx,
                decision_eligible_mask=torch.ones_like(action_idx, dtype=torch.bool),
                agent_mask=eval_agent_mask,
                selected_action_legal_mask=eval_selected_legal,
            )
            commit_hold_options(
                actor,
                tls_ids,
                t["candidate_phase_ids"],
                action_idx,
                eval_hold_sample["requested_intervals"],
                eval_clean_mask.to(logits.device).bool()
                & eval_hold_sample["pre_valid_mask"].to(logits.device).bool(),
            )
            if generic_movement_feature_enabled:
                _update_movement_service_age_by_tls(
                    movement_service_age_by_tls=movement_service_age_by_tls,
                    tls_static_contexts=tls_static_contexts,
                    dispatch_rows=dispatch_rows,
                )
            if active_recent_feature_enabled:
                _update_recent_activity_from_lane_snapshot(
                    recent_activity_by_tls=recent_activity_by_tls,
                    tls_static_contexts=tls_static_contexts,
                    lane_metric_snapshot=lane_metric_snapshot_before,
                    decision_step=int(decision_count),
                    recent_activity_window=ACTIVE_P_RECENT_ACTIVITY_WINDOW,
                )
            dispatch_safety_block_count += sum(
                1 for row in dispatch_rows if bool(row.get("switch_blocked_by_min_hold", False))
            )
            next_obs, next_batch = collect_multi_tls_observation_batch(
                env=env,
                candidate_feature_version=candidate_feature_version,
                state_feature_version=state_feature_version,
                semantic_mask_mode=semantic_mask_mode,
                candidate_set_mode=_candidate_set_mode_for_dispatch_policy(dispatch_policy),
                static_context_cache=static_context_cache,
                lane_metric_snapshot=lane_metric_snapshot,
                movement_service_age_by_tls=(
                    movement_service_age_by_tls
                    if generic_movement_feature_enabled
                    else None
                ),
                recently_active_movement_ids_by_tls=(
                    _recently_active_movement_ids_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_age_by_tls=(
                    _recent_activity_age_by_tls(
                        recent_activity_by_tls,
                        decision_step=int(decision_count),
                    )
                    if active_recent_feature_enabled
                    else None
                ),
                recent_activity_window=(
                    ACTIVE_P_RECENT_ACTIVITY_WINDOW
                    if active_recent_feature_enabled
                    else None
                ),
                movement_feature_group=normalized_movement_feature_group,
                movement_token_version=movement_token_version,
                neighbor_context_mode=neighbor_context_mode,
            )
            cached_observation_batch = (next_obs, next_batch)
            next_observation_runtime = _get_latest_observation_runtime(env)
            next_by_tls = {str(o["tls_id"]): o for o in next_obs}
            wait_after_by_tls = {
                str(o["tls_id"]): compute_local_wait_norm(next_by_tls[str(o["tls_id"])])
                for o in obs
            }
            sumo_default_after_snapshot = None
            if reward_runtime_requirements["needs_sumo_default"]:
                sumo_default_after_snapshot = _compute_sumo_default_wait_snapshot(
                    tls_ids=tls_ids,
                    vehicle_wait_tracker=sumo_default_wait_tracker,
                )
                if not sumo_default_after_snapshot.get("available", False):
                    raise RuntimeError(
                        "Unable to compute SUMO default diff wait after-step snapshot: "
                        + str(sumo_default_after_snapshot.get("reason", "unknown"))
                    )
            local_wait_deltas = np.asarray(
                [
                    wait_before_by_tls[str(o["tls_id"])]
                    - wait_after_by_tls[str(o["tls_id"])]
                    for o in obs
                ],
                dtype=np.float32,
            )
            sumo_default_diff_wait_deltas = (
                np.asarray(
                    [
                        float(sumo_default_before_snapshot["values"][str(o["tls_id"])])
                        - float(sumo_default_after_snapshot["values"][str(o["tls_id"])])
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                if reward_runtime_requirements["needs_sumo_default"]
                else None
            )
            pressure_after_by_tls = {}
            if reward_runtime_requirements["needs_pressure"]:
                pressure_after_by_tls = {
                    str(tls_id): (
                        _build_tls_pressure_snapshot_from_parts(
                            tls_id=str(tls_id),
                            controlled_lanes=list(
                                next_observation_runtime["tls_static_contexts"][str(tls_id)].unique_controlled_lanes
                            ),
                            controlled_links=list(
                                next_observation_runtime["tls_static_contexts"][str(tls_id)].controlled_links
                            ),
                            lane_metric_snapshot=dict(next_observation_runtime.get("lane_metric_snapshot", {})),
                        )
                        if dict(next_observation_runtime.get("lane_metric_snapshot", {}))
                        and str(tls_id) in dict(next_observation_runtime.get("tls_static_contexts", {}))
                        else _build_tls_pressure_snapshot(str(tls_id))
                    )
                    for tls_id in tls_ids
                }
                unavailable_pressure_after = [
                    f"{tls_id}:{payload.get('reason', 'unknown')}"
                    for tls_id, payload in pressure_after_by_tls.items()
                    if not bool(payload.get("available", False))
                ]
                if unavailable_pressure_after:
                    raise RuntimeError(
                        "Unable to compute pressure snapshot after-step: "
                        + ";".join(unavailable_pressure_after)
                    )
            pressure_before_values = (
                np.asarray(
                    [
                        float(
                            pressure_before_by_tls[str(o["tls_id"])][
                                "normalized_pressure"
                            ]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                if reward_runtime_requirements["needs_pressure"]
                else None
            )
            pressure_after_values = (
                np.asarray(
                    [
                        float(
                            pressure_after_by_tls[str(o["tls_id"])][
                                "normalized_pressure"
                            ]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                if reward_runtime_requirements["needs_pressure"]
                else None
            )
            unicorn_in_queue_values = np.asarray([], dtype=np.float32)
            unicorn_out_queue_values = np.asarray([], dtype=np.float32)
            unicorn_total_queue_values = np.asarray([], dtype=np.float32)
            missing_outgoing_lane_counts = np.asarray([], dtype=np.float32)
            lane_metric_snapshot_after = dict(
                next_observation_runtime.get("lane_metric_snapshot", {})
            )
            if reward_runtime_requirements["needs_unicorn"]:
                tls_contexts_after = dict(
                    next_observation_runtime.get("tls_static_contexts", {})
                )
                unicorn_after_by_tls = {
                    str(tls_id): _build_tls_unicorn_queue_snapshot_from_parts(
                        tls_id=str(tls_id),
                        controlled_lanes=list(
                            tls_contexts_after[str(tls_id)].unique_controlled_lanes
                        ),
                        controlled_links=list(
                            tls_contexts_after[str(tls_id)].controlled_links
                        ),
                        lane_metric_snapshot=lane_metric_snapshot_after,
                    )
                    if lane_metric_snapshot_after and str(tls_id) in tls_contexts_after
                    else _build_tls_unicorn_queue_snapshot_from_parts(
                        tls_id=str(tls_id),
                        controlled_lanes=[],
                        controlled_links=[],
                        lane_metric_snapshot=lane_metric_snapshot_after,
                    )
                    for tls_id in tls_ids
                }
                unavailable_unicorn_after = [
                    f"{tls_id}:{payload.get('reason', 'unknown')}"
                    for tls_id, payload in unicorn_after_by_tls.items()
                    if not bool(payload.get("available", False))
                ]
                if unavailable_unicorn_after:
                    raise RuntimeError(
                        "Unable to compute unicorn queue snapshot after-step: "
                        + ";".join(unavailable_unicorn_after)
                    )
                unicorn_in_queue_values = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])]["incoming_queue_total"]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                unicorn_out_queue_values = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])]["outgoing_queue_total"]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                unicorn_total_queue_values = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])]["unicorn_total_queue"]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
                missing_outgoing_lane_counts = np.asarray(
                    [
                        float(
                            unicorn_after_by_tls[str(o["tls_id"])][
                                "missing_outgoing_lane_count"
                            ]
                        )
                        for o in obs
                    ],
                    dtype=np.float32,
                )
            network_state_after = (
                _build_network_state_from_lane_ids(
                    lane_ids,
                    lane_metric_snapshot=dict(
                        next_observation_runtime.get("lane_metric_snapshot", {})
                    ),
                )
                if reward_runtime_requirements["needs_network_state"]
                and dict(next_observation_runtime.get("lane_metric_snapshot", {}))
                else _build_network_state_from_lane_ids(lane_ids)
                if reward_runtime_requirements["needs_network_state"]
                else None
            )
            episode_counter_after = {
                "arrived_vehicle_count": int(
                    arrived_vehicle_count + step_traffic_counter["arrived_vehicle_count"]
                ),
                "departed_vehicle_count": int(
                    departed_vehicle_count + step_traffic_counter["departed_vehicle_count"]
                ),
            }
            downstream_efficiency_reward = (
                _compute_downstream_reward_payload(
                    reward_profile=normalized_reward_profile,
                    before_observations=obs,
                    after_observations=next_obs,
                    episode_counter_before=episode_counter_before,
                    episode_counter_after=episode_counter_after,
                )
                if reward_runtime_requirements["needs_downstream_efficiency"]
                else None
            )
            regional_reward = (
                _compute_regional_reward_payload(
                    reward_mode=normalized_reward_mode,
                    before_observations=_with_regional_reward_runtime(
                        obs,
                        lane_metric_snapshot=lane_metric_snapshot_before,
                        action_indices=action_idx,
                    ),
                    after_observations=_with_regional_reward_runtime(
                        next_obs,
                        lane_metric_snapshot=lane_metric_snapshot_after,
                        action_indices=action_idx,
                    ),
                )
                if reward_runtime_requirements["needs_regional_reward"]
                else None
            )
            highq_keep_guard = (
                _build_v46_highq_keep_guard_payload(
                    observations=obs,
                    tls_ids=tls_ids,
                    selected_phase_ids=phase_id,
                    current_phase_by_tls=current_phase_by_tls,
                    phase_hold_steps_by_tls=phase_hold_steps_by_tls,
                )
                if normalized_reward_profile == REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD
                else None
            )
            highq_release_alignment = (
                _build_v48_highq_release_alignment_payload_from_compact_summary(
                    observations=obs, tls_ids=tls_ids, compact_candidate_summary=actor_output.get("compact_candidate_summary"), movement_tokens=t.get("movement_tokens"), movement_token_mask=t.get("movement_token_mask"), candidate_movement_mask=t.get("candidate_movement_mask"), cand_mask=eval_action_mask, selected_action_idx=action_idx
                )
                if normalized_reward_profile == REWARD_PROFILE_V48_HIGHQ_RELEASE_ALIGNMENT
                else None
            )
            reward_signal = compute_step_reward_signal(
                reward_mode=normalized_reward_mode,
                reward_profile=normalized_reward_profile,
                reward_scale=normalized_reward_scale,
                local_wait_deltas=local_wait_deltas,
                network_state_before=network_state_before,
                network_state_after=network_state_after,
                decision_step_counter=step_traffic_counter,
                episode_counter_before=episode_counter_before,
                episode_counter_after=episode_counter_after,
                r2_component_weights=normalized_r2_component_weights,
                sumo_default_diff_wait_deltas=sumo_default_diff_wait_deltas,
                pressure_before_values=pressure_before_values,
                pressure_after_values=pressure_after_values,
                pressure_component_weights=normalized_pressure_component_weights,
                unicorn_in_queue_values=unicorn_in_queue_values,
                unicorn_out_queue_values=unicorn_out_queue_values,
                unicorn_total_queue_values=unicorn_total_queue_values,
                missing_outgoing_lane_counts=missing_outgoing_lane_counts,
                downstream_efficiency_reward=downstream_efficiency_reward,
                regional_reward=regional_reward,
                highq_keep_guard=highq_keep_guard,
                highq_release_alignment=highq_release_alignment,
                reward_diagnostics_mode=normalized_reward_diagnostics_mode,
            )
            rewards = np.asarray(reward_signal["reward_values"], dtype=np.float32)
            selected_logprob_np = _probe_numpy_vector(selected_logprob)
            entropy_np = _probe_numpy_vector(entropy)
            raw_local_wait_delta_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("raw_local_wait_delta_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            scaled_local_wait_reward_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("scaled_local_wait_reward_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            sumo_default_diff_wait_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("sumo_default_diff_wait_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            pressure_before_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("pressure_before_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            pressure_after_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("pressure_after_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            unicorn_in_queue_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("unicorn_in_queue_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            unicorn_out_queue_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("unicorn_out_queue_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            unicorn_total_queue_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("unicorn_total_queue_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            missing_outgoing_lane_count_sample_values.extend(
                _finite_scalar_values(
                    np.asarray(
                        reward_signal.get("missing_outgoing_lane_count_values", []),
                        dtype=np.float32,
                    ).reshape(-1)
                )
            )
            for field_name in ALL_REWARD_COMPONENT_FIELDS:
                reward_component_samples[field_name].extend(
                    _finite_scalar_values(
                        np.asarray(
                            reward_signal["component_samples"].get(field_name, []),
                            dtype=np.float32,
                        ).reshape(-1)
                    )
                )
                if reward_signal["component_availability"].get(field_name, False):
                    reward_component_availability[field_name] = True
                    reward_component_reasons.pop(field_name, None)
                elif not reward_component_availability[field_name]:
                    reason = reward_signal["component_reasons"].get(field_name)
                    if reason:
                        reward_component_reasons[field_name] = str(reason)
            action_idx_np = action_idx.detach().cpu().numpy().reshape(-1)
            phase_id_np = phase_id.detach().cpu().numpy().reshape(-1)
            for tls_index, tls_id in enumerate(tls_ids):
                action_key = str(int(action_idx_np[tls_index]))
                action_idx_counts[action_key] = action_idx_counts.get(action_key, 0) + 1
                phase_key = f"{tls_id}:{int(phase_id_np[tls_index])}"
                tls_phase_counts[phase_key] = tls_phase_counts.get(phase_key, 0) + 1
                wait_before_value = float(wait_before_by_tls.get(tls_id, math.nan))
                wait_after_value = float(wait_after_by_tls.get(tls_id, math.nan))
                if math.isfinite(wait_before_value):
                    wait_before_sample_values.append(wait_before_value)
                if math.isfinite(wait_after_value):
                    wait_after_sample_values.append(wait_after_value)
            trace_rows = build_trace_rows(
                scenario=scenario,
                observations=obs,
                next_by_tls=next_by_tls,
                dispatch_rows=dispatch_rows,
                action_idx=action_idx.detach().cpu().numpy(),
                phase_id=phase_id.detach().cpu().numpy(),
                rewards=rewards,
                advantages=np.zeros_like(rewards, dtype=np.float32),
                selected_logprob=selected_logprob_np,
                entropy=entropy_np,
                wait_before_by_tls=wait_before_by_tls,
            )
            counts = summarize_trace_rows(trace_rows)
            step_transition_count = int(counts.get("transition_count", 0))
            step_ok = bool(
                step_transition_count > 0
                and int(counts.get("dispatch_success_count", 0)) == step_transition_count
                and int(counts.get("selected_action_valid_count", 0))
                == step_transition_count
                and int(counts.get("phase_mapping_aligned_count", 0))
                == step_transition_count
                and int(counts.get("next_observation_valid_count", 0))
                == step_transition_count
                and int(counts.get("non_transition_dispatch_mismatch_count", 0)) == 0
                and int(torch.isnan(logits).sum()) == 0
                and int(torch.isinf(logits).sum()) == 0
            )
            decision_count += 1
            successful_decision_count += int(step_ok)
            transition_count += step_transition_count
            direct_green_switch_count += int(counts.get("direct_green_switch_count", 0))
            transition_phase_available_but_skipped_count += int(
                counts.get("transition_phase_available_but_skipped_count", 0)
            )
            transition_phase_missing_count += int(
                counts.get("transition_phase_missing_count", 0)
            )
            transition_guard_applied_count += int(
                counts.get("transition_guard_applied_count", 0)
            )
            transition_guard_missing_count += int(
                counts.get("transition_guard_missing_count", 0)
            )
            dispatch_success_count += int(counts.get("dispatch_success_count", 0))
            next_observation_valid_count += int(
                counts.get("next_observation_valid_count", 0)
            )
            logits_nan_count += int(torch.isnan(logits).sum())
            logits_inf_count += int(torch.isinf(logits).sum())
            reward_values.append(float(np.mean(rewards)) if rewards.size else 0.0)
            logprob_values.append(float(np.mean(selected_logprob_np)) if selected_logprob_np.size else 0.0)
            entropy_values.append(float(np.mean(entropy_np)) if entropy_np.size else 0.0)
            arrived_vehicle_count += int(step_traffic_counter["arrived_vehicle_count"])
            departed_vehicle_count += int(step_traffic_counter["departed_vehicle_count"])
            starting_teleport_count += int(step_traffic_counter["starting_teleport_count"])
            ending_teleport_count += int(step_traffic_counter["ending_teleport_count"])
            collision_vehicle_count += int(step_traffic_counter["collision_vehicle_count"])
            emergency_brake_vehicle_count += int(
                step_traffic_counter["emergency_brake_vehicle_count"]
            )
    finally:
        env.close()
        metric_parse_start = time.perf_counter()
        tripinfo_metrics = collect_sumo_tripinfo_metrics([tripinfo_output])
        lanearea_metrics = collect_sumo_lanearea_metrics(lanearea_output_paths)
        metric_parse_seconds = round(float(time.perf_counter() - metric_parse_start), 6)
        phase_switch_frequency = phase_switch_frequency_from_count(
            phase_switch_count,
            episode_duration,
        )
        baseline_episode_metrics = merge_metric_dicts(
            compose_sumo_four_metrics(
                profile=normalized_sumo_metric_profile,
                tripinfo_metrics=tripinfo_metrics,
                lanearea_metrics=lanearea_metrics,
                runtime_metrics=(
                    baseline_queue_tracker.finalize()
                    if baseline_queue_tracker is not None
                    else None
                ),
            ),
            {"phase_switch_frequency": phase_switch_frequency},
        )
        libsignal_snapshot_metrics = (
            None
            if libsignal_metric_accumulator is None
            else libsignal_metric_accumulator.finalize()
        )
        baseline_episode_metrics = attach_libsignal_auxiliary_metrics(
            baseline_episode_metrics,
            libsignal_queue=(
                None
                if libsignal_snapshot_metrics is None
                else libsignal_snapshot_metrics.get("libsignal_queue")
            ),
            libsignal_delay=(
                None
                if libsignal_snapshot_metrics is None
                else libsignal_snapshot_metrics.get("libsignal_delay")
            ),
        )
        baseline_episode_metrics = normalize_completion_rate_fields(
            {
                **baseline_episode_metrics,
                "completed_vehicle_count": baseline_episode_metrics.get("completed_tripinfo_count"),
                "departed_vehicle_count": int(departed_vehicle_count),
                "arrived_vehicle_count": int(arrived_vehicle_count),
            }
        )
        episode_traffic_metrics = _merge_episode_traffic_metrics(
            step_traffic_counter={
                "arrived_vehicle_count": int(arrived_vehicle_count),
                "departed_vehicle_count": int(departed_vehicle_count),
                "starting_teleport_count": int(starting_teleport_count),
                "ending_teleport_count": int(ending_teleport_count),
                "collision_vehicle_count": int(collision_vehicle_count),
                "emergency_brake_vehicle_count": int(emergency_brake_vehicle_count),
            },
            tripinfo_metrics=tripinfo_metrics,
            lanearea_metrics=lanearea_metrics,
            phase_switch_frequency=phase_switch_frequency,
        )
        queue_vehicle_count_values.append(
            float(episode_traffic_metrics["queue_vehicle_count"])
        )
        total_waiting_time_values.append(
            float(episode_traffic_metrics["total_waiting_time_sec"])
        )
        vehicle_time_loss_values.append(
            float(episode_traffic_metrics["vehicle_time_loss_sec"])
        )
    if dims is None:
        raise RuntimeError(f"No eval episode decisions collected for scenario={scenario}.")
    diagnostic_fields = build_episode_level_diagnostic_fields(
        entropy_values=entropy_values,
        action_idx_counts=action_idx_counts,
        tls_phase_counts=tls_phase_counts,
        phase_switch_count=phase_switch_count,
        wait_before_values=wait_before_sample_values,
        wait_after_values=wait_after_sample_values,
        reward_values=reward_values,
        reward_profile=normalized_reward_profile,
        advantage_values=[],
        value_values=[],
        reward_mode=normalized_reward_mode,
        reward_scale=normalized_reward_scale,
        raw_local_wait_delta_values=raw_local_wait_delta_values,
        scaled_local_wait_reward_values=scaled_local_wait_reward_values,
        sumo_default_diff_wait_values=sumo_default_diff_wait_values,
        pressure_before_values=pressure_before_sample_values,
        pressure_after_values=pressure_after_sample_values,
        unicorn_in_queue_values=unicorn_in_queue_sample_values,
        unicorn_out_queue_values=unicorn_out_queue_sample_values,
        unicorn_total_queue_values=unicorn_total_queue_sample_values,
        missing_outgoing_lane_count_values=missing_outgoing_lane_count_sample_values,
        reward_component_samples=reward_component_samples,
        reward_component_availability=reward_component_availability,
        reward_component_reasons=reward_component_reasons,
        r2_component_weights=normalized_r2_component_weights,
        pressure_component_weights=normalized_pressure_component_weights,
    )
    row = {
        "eval_round": int(eval_round),
        "at_train_episode": int(at_train_episode),
        "eval_index": int(eval_index),
        "scenario": str(scenario),
        "experiment_label": (
            Path(episode_metrics_csv).resolve().parent.name if episode_metrics_csv else ""
        ),
        "base_seed": int(base_seed),
        "seed": int(seed),
        "episode_seed": int(seed),
        "episode_seed_mode": str(episode_seed_mode),
        "sumo_metric_profile": str(normalized_sumo_metric_profile),
        "sumo_seed": int(seed),
        "sumo_steps_per_decision": int(sumo_steps_per_decision),
        "dispatch_policy": str(dispatch_policy),
        "dispatch_min_hold_decisions": int(dispatch_min_hold_decisions),
        "dispatch_safety_block_count": int(dispatch_safety_block_count),
        "status": "passed"
        if decision_count > 0 and successful_decision_count == decision_count
        else "failed",
        "stage_m17_eval_success": bool(
            decision_count > 0 and successful_decision_count == decision_count
        ),
        "N": int(dims["N"]),
        "Fs": int(dims["Fs"]),
        "Fm": int(dims["Fm"]),
        "Fp": int(dims["Fp"]),
        "Fc": int(dims.get("Fc", 0) or 0),
        "max_K": int(dims["max_K"]),
        "max_T": int(dims["max_T"]),
        "episode_decision_count": int(decision_count),
        "transition_count": int(transition_count),
        "direct_green_switch_count": int(direct_green_switch_count),
        "transition_phase_available_but_skipped_count": int(
            transition_phase_available_but_skipped_count
        ),
        "transition_phase_missing_count": int(transition_phase_missing_count),
        "transition_guard_applied_count": int(transition_guard_applied_count),
        "transition_guard_missing_count": int(transition_guard_missing_count),
        "dispatch_success_count": int(dispatch_success_count),
        "next_observation_valid_count": int(next_observation_valid_count),
        "logits_nan_count": int(logits_nan_count),
        "logits_inf_count": int(logits_inf_count),
        "mean_reward": _mean_scalar(reward_values),
        "reward_profile": str(normalized_reward_profile),
        "mean_logprob": _mean_scalar(logprob_values),
        "mean_entropy": _mean_scalar(entropy_values),
        "mean_queue_vehicle_count": _mean_scalar(queue_vehicle_count_values),
        "mean_total_waiting_time_sec": _mean_scalar(total_waiting_time_values),
        "mean_vehicle_time_loss_sec": _mean_scalar(vehicle_time_loss_values),
        "throughput_vehicle_count": int(
            baseline_episode_metrics.get("throughput")
            if baseline_episode_metrics.get("throughput") is not None
            else arrived_vehicle_count
        ),
        "average_travel_time": baseline_episode_metrics.get("average_travel_time"),
        "average_waiting_time": baseline_episode_metrics.get("average_waiting_time"),
        "average_queue_length": baseline_episode_metrics.get("average_queue_length"),
        "throughput": baseline_episode_metrics.get("throughput"),
        "total_waiting_time": baseline_episode_metrics.get("total_waiting_time"),
        "halting_vehicles": baseline_episode_metrics.get("halting_vehicles"),
        "average_speed": baseline_episode_metrics.get("average_speed"),
        "delay": baseline_episode_metrics.get("delay"),
        "libsignal_travel_time": baseline_episode_metrics.get(
            "libsignal_travel_time"
        ),
        "libsignal_throughput": baseline_episode_metrics.get(
            "libsignal_throughput"
        ),
        "libsignal_queue": baseline_episode_metrics.get("libsignal_queue"),
        "libsignal_delay": baseline_episode_metrics.get("libsignal_delay"),
        "phase_switch_frequency": baseline_episode_metrics.get(
            "phase_switch_frequency"
        ),
        "completion_rate_valid": baseline_episode_metrics.get("completion_rate_valid"),
        "completion_rate_denominator": baseline_episode_metrics.get("completion_rate_denominator"),
        "completion_rate_status": baseline_episode_metrics.get("completion_rate_status"),
        "metric_consistency_warning": baseline_episode_metrics.get("metric_consistency_warning"),
        "all_tripinfo_count": baseline_episode_metrics.get("all_tripinfo_count"),
        "completed_tripinfo_count": baseline_episode_metrics.get(
            "completed_tripinfo_count"
        ),
        "unfinished_tripinfo_count": baseline_episode_metrics.get(
            "unfinished_tripinfo_count"
        ),
        "observed_vehicle_count": baseline_episode_metrics.get(
            "observed_vehicle_count"
        ),
        "completion_rate": baseline_episode_metrics.get("completion_rate"),
        "completed_average_waiting_time": baseline_episode_metrics.get(
            "completed_average_waiting_time"
        ),
        "arrived_vehicle_count": int(arrived_vehicle_count),
        "departed_vehicle_count": int(departed_vehicle_count),
        "starting_teleport_count": int(starting_teleport_count),
        "ending_teleport_count": int(ending_teleport_count),
        "collision_vehicle_count": int(collision_vehicle_count),
        "emergency_brake_vehicle_count": int(emergency_brake_vehicle_count),
        "sim_begin": float(sumo_time_settings["begin"]),
        "sim_end": float(sumo_time_settings["end"]),
        "metric_parse_seconds": metric_parse_seconds,
        "env_seconds": round(float(env_seconds), 6),
        "training_update_seconds": None,
        "lanearea_average_speed": baseline_episode_metrics.get("lanearea_average_speed"),
        "total_wall_time_sec": round(float(time.perf_counter() - episode_start), 6),
    }
    row.update(
        {
            "probe_action_mode": str(normalized_probe_action_mode),
            "eval_action_mode": str(normalized_probe_action_mode),
            "sampling_temperature": float(probe_sampling_temperature),
            "epsilon_value": float(probe_epsilon),
            "greedy_sample_match_rate": _mean_scalar(greedy_sample_match_rate_values),
            "sampled_action_entropy": _mean_scalar(sampled_action_entropy_values),
            "top1_action_share": _mean_scalar(top1_action_share_values),
            "top2_logit_margin_mean": _mean_scalar(top2_logit_margin_mean_values),
            "top2_logit_margin_std": _mean_scalar(top2_logit_margin_std_values),
            "invalid_candidate_sampled_count": int(invalid_candidate_sampled_count),
            "valid_candidate_count_mean": _mean_scalar(valid_candidate_count_mean_values),
            "no_valid_candidate_fallback_count": int(no_valid_candidate_fallback_count),
            "mean_reward": diagnostic_fields["reward_mean"],
            "total_reward": diagnostic_fields["total_reward"],
            "reward_mean": diagnostic_fields["reward_mean"],
            "reward_std": diagnostic_fields["reward_std"],
            "reward_min": diagnostic_fields["reward_min"],
            "reward_max": diagnostic_fields["reward_max"],
            "reward_base_component": diagnostic_fields.get("reward_base_component", 0.0),
            "reward_final": diagnostic_fields.get("reward_final", diagnostic_fields["reward_mean"]),
            "reward_mode": diagnostic_fields["reward_mode"],
            "reward_profile": diagnostic_fields.get("reward_profile", normalized_reward_profile),
            "reward_scale": diagnostic_fields["reward_scale"],
            "reward_experiment_label": diagnostic_fields["reward_experiment_label"],
            "raw_local_wait_delta_reward": diagnostic_fields["raw_local_wait_delta_reward"],
            "scaled_local_wait_reward": diagnostic_fields["scaled_local_wait_reward"],
            "sumo_default_diff_wait_component": diagnostic_fields[
                "sumo_default_diff_wait_component"
            ],
            "local_wait_component": diagnostic_fields["local_wait_component"],
            "scaled_local_wait_component": diagnostic_fields[
                "scaled_local_wait_component"
            ],
            "reward_components": diagnostic_fields["reward_components"],
            "r2_component_weights": diagnostic_fields["r2_component_weights"],
            "pressure_component_weights": diagnostic_fields["pressure_component_weights"],
            "efficiency_residual_total_abs_mean": diagnostic_fields.get(
                "efficiency_residual_total_abs_mean", 0.0
            ),
        }
    )
    for field_name in (
        *R2_COMPONENT_FIELDS,
        *PRESSURE_COMPONENT_FIELDS,
        *UNICORN_COMPONENT_FIELDS,
        *DOWNSTREAM_EFFICIENCY_COMPONENT_FIELDS,
        *EFFICIENCY_RESIDUAL_COMPONENT_FIELDS,
        *HIGHQ_KEEP_GUARD_COMPONENT_FIELDS,
        *HIGHQ_RELEASE_ALIGNMENT_COMPONENT_FIELDS,
        *REGIONAL_PRESSURE_EFFICIENCY_COMPONENT_FIELDS,
    ):
        row[field_name] = diagnostic_fields[field_name]
    preserve_episode_raw_artifacts(
        episode_metrics_csv=episode_metrics_csv,
        split='eval',
        episode=int(at_train_episode),
        tripinfo_output=tripinfo_output,
        lanearea_output_paths=lanearea_output_paths,
        raw_artifact_policy=raw_artifact_policy,
        preserve_selected_artifacts=(
            bool(preserve_selected_artifacts)
            or row["status"] != "passed"
            or int(row["logits_nan_count"]) > 0
            or int(row["logits_inf_count"]) > 0
        ),
        metric_source=_candidate_metric_source(row),
        scenario=scenario,
        seed=int(seed),
        episode_seed_mode=episode_seed_mode,
        episode_duration=episode_duration,
        sumocfg_path=scenario_config["sumocfg"],
        notes=f"eval_round={int(eval_round)}; eval_index={int(eval_index)}",
    )
    return row


def _parse_sumo_time_settings(sumo_config: str | Path) -> dict[str, float]:
    sumo_config_path = Path(sumo_config)
    try:
        root = ET.parse(sumo_config_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Unable to parse SUMO config XML: {sumo_config_path}") from exc

    def _read_float(tag_name: str, default: float | None = None) -> float | None:
        element = root.find(f".//{tag_name}")
        if element is None:
            return default
        value = element.get("value")
        if value is None:
            return default
        return float(value)

    begin = _read_float("begin", 0.0)
    end = _read_float("end", None)
    step_length = _read_float("step-length", 1.0)
    if end is None:
        raise ValueError(
            f"SUMO config must define an <end> time for episode training: {sumo_config_path}"
        )
    if float(end) <= float(begin):
        raise ValueError(
            "SUMO config end time must be greater than begin time: "
            f"begin={begin}, end={end}."
        )
    if float(step_length) <= 0:
        raise ValueError(f"SUMO step-length must be positive, got {step_length}.")
    return {
        "begin": float(begin),
        "end": float(end),
        "step_length": float(step_length),
    }


def _merge_unique_value_strings(*values: str) -> str:
    merged = []
    for value in values:
        for item in _split_unique_value_string(str(value)):
            if item not in merged:
                merged.append(item)
    return "|".join(merged)


def _split_unique_value_string(value: str) -> list[str]:
    return [item for item in str(value).split("|") if item]


def _unique_values(rows: list[dict[str, Any]], key: str) -> list[str]:
    values = []
    for row in rows:
        value = str(row.get(key, ""))
        if value and value not in values:
            values.append(value)
    return values


def _string_values(rows: list[dict[str, Any]], key: str) -> list[str]:
    return [str(row.get(key, "")) for row in rows if str(row.get(key, "")) != ""]


def _unique_join(rows: list[dict[str, Any]], key: str) -> str:
    return "|".join(_unique_values(rows, key))


def _is_true(value: Any) -> bool:
    return str(value) in ("True", "true", "1")


def _bool_consistent(rows: list[dict[str, Any]], key: str) -> bool:
    values = {str(row.get(key, "")) for row in rows if str(row.get(key, "")) != ""}
    return len(values) <= 1


def _build_reward_summary_payload(
    values: list[float] | None,
    *,
    available: bool = True,
    reason: str = "",
) -> dict[str, Any]:
    if not available:
        return {"available": False, "reason": str(reason)}
    finite_values = _finite_scalar_values(values or [])
    return {
        "available": True,
        "mean": _mean_scalar(finite_values),
        "std": _std_scalar(finite_values),
    }


def build_episode_level_diagnostic_fields(
    *,
    entropy_values: list[float],
    action_idx_counts: dict[str, int],
    tls_phase_counts: dict[str, int],
    phase_switch_count: int,
    wait_before_values: list[float],
    wait_after_values: list[float],
    reward_values: list[float],
    reward_profile: str = "default",
    advantage_values: list[float],
    value_values: list[float],
    reward_mode: str = REWARD_MODE_LOCAL_WAIT,
    reward_scale: float = 1.0,
    raw_local_wait_delta_values: list[float] | None = None,
    scaled_local_wait_reward_values: list[float] | None = None,
    sumo_default_diff_wait_values: list[float] | None = None,
    pressure_before_values: list[float] | None = None,
    pressure_after_values: list[float] | None = None,
    unicorn_in_queue_values: list[float] | None = None,
    unicorn_out_queue_values: list[float] | None = None,
    unicorn_total_queue_values: list[float] | None = None,
    missing_outgoing_lane_count_values: list[float] | None = None,
    reward_component_samples: dict[str, list[float]] | None = None,
    reward_component_availability: dict[str, bool] | None = None,
    reward_component_reasons: dict[str, str] | None = None,
    r2_component_weights: dict[str, Any] | None = None,
    pressure_component_weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_reward_mode = _normalize_reward_mode(reward_mode)
    normalized_reward_scale = _normalize_reward_scale(reward_scale)
    normalized_reward_profile = _normalize_reward_profile(reward_profile)
    reward_experiment_label = resolve_reward_experiment_label(
        reward_mode=normalized_reward_mode,
        reward_scale=normalized_reward_scale,
    )
    normalized_r2_component_weights = _normalize_r2_component_weights(
        r2_component_weights
    )
    normalized_pressure_component_weights = _normalize_pressure_component_weights(
        pressure_component_weights
    )
    raw_local_wait_delta_values = (
        list(raw_local_wait_delta_values)
        if raw_local_wait_delta_values is not None
        else list(reward_values)
    )
    scaled_local_wait_reward_values = (
        list(scaled_local_wait_reward_values)
        if scaled_local_wait_reward_values is not None
        else list(reward_values)
    )
    sumo_default_diff_wait_values = (
        list(sumo_default_diff_wait_values)
        if sumo_default_diff_wait_values is not None
        else []
    )
    pressure_before_values = (
        list(pressure_before_values) if pressure_before_values is not None else []
    )
    pressure_after_values = (
        list(pressure_after_values) if pressure_after_values is not None else []
    )
    unicorn_in_queue_values = (
        list(unicorn_in_queue_values) if unicorn_in_queue_values is not None else []
    )
    unicorn_out_queue_values = (
        list(unicorn_out_queue_values) if unicorn_out_queue_values is not None else []
    )
    unicorn_total_queue_values = (
        list(unicorn_total_queue_values)
        if unicorn_total_queue_values is not None
        else []
    )
    missing_outgoing_lane_count_values = (
        list(missing_outgoing_lane_count_values)
        if missing_outgoing_lane_count_values is not None
        else []
    )
    reward_component_samples = reward_component_samples or {}
    reward_component_availability = reward_component_availability or {}
    reward_component_reasons = reward_component_reasons or {}
    normalized_action_counts = _normalize_count_dict(action_idx_counts)
    normalized_tls_phase_counts = _normalize_count_dict(tls_phase_counts)
    total_actions = int(sum(normalized_tls_phase_counts.values()))
    top_tls_phase = ""
    top_tls_phase_share = 0.0
    if total_actions > 0 and normalized_tls_phase_counts:
        top_tls_phase, top_count = max(
            normalized_tls_phase_counts.items(),
            key=lambda item: (int(item[1]), str(item[0])),
        )
        top_tls_phase_share = round(float(top_count) / float(total_actions), 8)
    action_distribution = {
        "action_idx_counts": normalized_action_counts,
        "tls_phase_counts": normalized_tls_phase_counts,
        "top_tls_phase": str(top_tls_phase),
        "top_tls_phase_share": float(top_tls_phase_share),
        "total_actions": int(total_actions),
    }
    tls_phase_distribution = {
        "tls_phase_counts": normalized_tls_phase_counts,
        "top_tls_phase": str(top_tls_phase),
        "top_tls_phase_share": float(top_tls_phase_share),
        "total_actions": int(total_actions),
    }
    reward_signal = {
        REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT: REWARD_MODE_SUMO_DEFAULT_DIFF_WAIT,
        REWARD_MODE_LOCAL_WAIT: "scaled_local_wait_delta",
        REWARD_MODE_NETWORK_SHAPING: "r2_network_shaping",
        REWARD_MODE_PRESSURE_ABS: REWARD_MODE_PRESSURE_ABS,
        REWARD_MODE_PRESSURE_DELTA: REWARD_MODE_PRESSURE_DELTA,
        REWARD_MODE_PRESSURE_ENHANCED: REWARD_MODE_PRESSURE_ENHANCED,
        REWARD_MODE_UNICORN_QUEUE: REWARD_MODE_UNICORN_QUEUE,
        REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1: REWARD_MODE_DOWNSTREAM_NETWORK_EFFICIENCY_V1,
        REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA: REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_DELTA,
        REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2: REWARD_MODE_REGIONAL_PRESSURE_EFFICIENCY_V2,
    }[normalized_reward_mode]
    reward_components = {
        "reward_signal": reward_signal,
        "reward_mode": normalized_reward_mode,
        "reward_profile": normalized_reward_profile,
        "reward_scale": float(normalized_reward_scale),
        "reward_base_component": _mean_scalar(
            _finite_scalar_values(
                reward_component_samples.get("downstream_efficiency_total_reward", [])
            )
        )
        if normalized_reward_profile in {
            REWARD_PROFILE_EFFICIENCY_RESIDUAL_V1,
            REWARD_PROFILE_DOWNSTREAM_RELEASE_PRESSURE_V2,
            REWARD_PROFILE_V46_HIGHQ_KEEP_GUARD,
            REWARD_PROFILE_V48_HIGHQ_RELEASE_ALIGNMENT,
        }
        else _mean_scalar(reward_values),
        "reward_final": _mean_scalar(reward_values),
        "local_wait_before_mean": _mean_scalar(wait_before_values),
        "local_wait_after_mean": _mean_scalar(wait_after_values),
        "local_wait_delta_mean": _mean_scalar(raw_local_wait_delta_values),
        "local_wait_delta_std": _std_scalar(raw_local_wait_delta_values),
        "sumo_default_diff_wait_mean": _mean_scalar(sumo_default_diff_wait_values),
        "pressure_before_mean": _mean_scalar(pressure_before_values),
        "pressure_after_mean": _mean_scalar(pressure_after_values),
        "unicorn_in_queue_mean": _mean_scalar(unicorn_in_queue_values),
        "unicorn_out_queue_mean": _mean_scalar(unicorn_out_queue_values),
        "unicorn_total_queue_mean": _mean_scalar(unicorn_total_queue_values),
        "missing_outgoing_lane_count_mean": _mean_scalar(
            missing_outgoing_lane_count_values
        ),
        "active_reward_mean": _mean_scalar(reward_values),
        "active_reward_std": _std_scalar(reward_values),
    }
    row = {
        "mean_entropy": _mean_scalar(entropy_values),
        "action_distribution": _compact_json(action_distribution),
        "tls_phase_distribution": _compact_json(tls_phase_distribution),
        "phase_switch_count": int(phase_switch_count),
        "reward_mode": normalized_reward_mode,
        "reward_profile": normalized_reward_profile,
        "reward_scale": float(normalized_reward_scale),
        "reward_experiment_label": str(reward_experiment_label),
        "total_reward": _sum_scalar(reward_values),
        "reward_mean": _mean_scalar(reward_values),
        "reward_std": _std_scalar(reward_values),
        "reward_min": _min_scalar(reward_values),
        "reward_max": _max_scalar(reward_values),
        "reward_base_component": reward_components["reward_base_component"],
        "reward_final": reward_components["reward_final"],
        "raw_local_wait_delta_reward": _compact_json(
            _build_reward_summary_payload(raw_local_wait_delta_values)
        ),
        "scaled_local_wait_reward": _compact_json(
            _build_reward_summary_payload(scaled_local_wait_reward_values)
        ),
        "sumo_default_diff_wait_component": _compact_json(
            _build_reward_summary_payload(
                sumo_default_diff_wait_values,
                available=bool(_finite_scalar_values(sumo_default_diff_wait_values)),
                reason="sumo_default_diff_wait_unavailable",
            )
        ),
        "local_wait_component": _compact_json(
            _build_reward_summary_payload(raw_local_wait_delta_values)
        ),
        "scaled_local_wait_component": _compact_json(
            _build_reward_summary_payload(scaled_local_wait_reward_values)
        ),
        "reward_components": _compact_json(reward_components),
        "r2_component_weights": _compact_json(normalized_r2_component_weights),
        "pressure_component_weights": _compact_json(
            normalized_pressure_component_weights
        ),
        "advantage_mean": _mean_scalar(advantage_values),
        "advantage_std": _std_scalar(advantage_values),
        "value_mean": _mean_scalar(value_values),
        "value_std": _std_scalar(value_values),
    }
    for field_name in (
        *R2_COMPONENT_FIELDS,
        *PRESSURE_COMPONENT_FIELDS,
        *UNICORN_COMPONENT_FIELDS,
        *DOWNSTREAM_EFFICIENCY_COMPONENT_FIELDS,
        *EFFICIENCY_RESIDUAL_COMPONENT_FIELDS,
        *HIGHQ_KEEP_GUARD_COMPONENT_FIELDS,
        *HIGHQ_RELEASE_ALIGNMENT_COMPONENT_FIELDS,
        *REGIONAL_PRESSURE_EFFICIENCY_COMPONENT_FIELDS,
    ):
        samples = _finite_scalar_values(reward_component_samples.get(field_name, []))
        available = bool(
            reward_component_availability.get(field_name, False) or samples
        )
        if available:
            payload = {
                "available": True,
                "mean": _mean_scalar(samples),
                "std": _std_scalar(samples),
            }
        else:
            payload = {
                "available": False,
                "reason": str(
                    reward_component_reasons.get(field_name, "component_unavailable")
                ),
            }
        row[field_name] = _compact_json(payload)
    residual_total_values = _finite_scalar_values(
        reward_component_samples.get("efficiency_residual_total_component", [])
    )
    row["efficiency_residual_total_abs_mean"] = (
        _mean_scalar([abs(value) for value in residual_total_values])
        if residual_total_values
        else 0.0
    )
    return row


def _normalize_count_dict(counts: dict[str, int]) -> dict[str, int]:
    normalized: dict[str, int] = {}
    for key, value in sorted(counts.items(), key=lambda item: str(item[0])):
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            normalized[str(key)] = count
    return normalized


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _finite_scalar_values(values: Any) -> list[float]:
    finite_values: list[float] = []
    for value in values:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed):
            finite_values.append(parsed)
    return finite_values


def _sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(int(float(row.get(key, 0) or 0)) for row in rows)


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = []
    for row in rows:
        try:
            value = float(row.get(key, ""))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return round(float(np.mean(values)), 8) if values else 0.0



def _attach_tls_id_to_sample_rows(
    rows: Any,
    *,
    tls_ids: list[str],
) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    enriched: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        try:
            sample_index = int(item.get("sample_index", -1))
        except (TypeError, ValueError):
            sample_index = -1
        item["tls_id"] = str(tls_ids[sample_index]) if 0 <= sample_index < len(tls_ids) else ""
        enriched.append(item)
    return enriched


def _accumulate_wait_total_scale_stats(
    accumulator: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> None:
    if not isinstance(diagnostics, dict):
        return
    row: dict[str, Any] = {
        "critic_wait_total_transform": normalize_critic_wait_total_transform(
            str(diagnostics.get("critic_wait_total_transform", DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM))
        ),
        "critic_state_scale_profile": normalize_critic_state_scale_profile(
            str(diagnostics.get("critic_state_scale_profile", DEFAULT_CRITIC_STATE_SCALE_PROFILE))
        ),
        "critic_time_feature_profile": normalize_critic_time_feature_profile(
            str(diagnostics.get("critic_time_feature_profile", DEFAULT_CRITIC_TIME_FEATURE_PROFILE))
        ),
        "critic_total_feature_profile": normalize_critic_total_feature_profile(
            str(diagnostics.get("critic_total_feature_profile", DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE))
        ),
        "critic_total_stop_reference": float(diagnostics.get("critic_total_stop_reference", 0.0) or 0.0),
        "critic_total_wait_reference": float(diagnostics.get("critic_total_wait_reference", 0.0) or 0.0),
        "critic_state_scale_changed_field_count": int(
            diagnostics.get("critic_state_scale_changed_field_count", 0) or 0
        ),
    }
    for field_name in WAIT_TOTAL_SCALE_FLOAT_FIELDS:
        row[field_name] = float(diagnostics.get(field_name, 0.0) or 0.0)
    for field_name in CRITIC_STATE_SCALE_FLOAT_FIELDS:
        row[field_name] = float(diagnostics.get(field_name, 0.0) or 0.0)
    for field_name in WAIT_TOTAL_SCALE_COUNT_FIELDS:
        row[field_name] = int(diagnostics.get(field_name, 0) or 0)
    for field_name in CRITIC_STATE_SCALE_COUNT_FIELDS:
        row[field_name] = int(diagnostics.get(field_name, 0) or 0)
    accumulator.append(row)


def _finalize_wait_total_scale_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        result: dict[str, Any] = {
            "critic_wait_total_transform": DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM,
            "critic_state_scale_profile": DEFAULT_CRITIC_STATE_SCALE_PROFILE,
            "critic_time_feature_profile": DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
            "critic_total_feature_profile": DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
            "critic_total_stop_reference": 0.0,
            "critic_total_wait_reference": 0.0,
            "critic_state_scale_changed_field_count": 0,
            "decision_count": 0,
        }
        for field_name in WAIT_TOTAL_SCALE_FLOAT_FIELDS:
            result[field_name] = 0.0
        for field_name in CRITIC_STATE_SCALE_FLOAT_FIELDS:
            result[field_name] = 0.0
        for field_name in WAIT_TOTAL_SCALE_COUNT_FIELDS:
            result[field_name] = 0
        for field_name in CRITIC_STATE_SCALE_COUNT_FIELDS:
            result[field_name] = 0
        return result

    modes = sorted(
        {
            str(row.get("critic_wait_total_transform", DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM))
            for row in rows
        }
    )
    max_fields = {
        "wait_total_raw_max",
        "wait_total_raw_l2_norm",
        "wait_total_raw_absmax",
        "wait_total_critic_scaled_max",
        "wait_total_critic_scaled_l2_norm",
        "wait_total_critic_scaled_absmax",
    }
    profile_modes = sorted(
        {
            str(row.get("critic_state_scale_profile", DEFAULT_CRITIC_STATE_SCALE_PROFILE))
            for row in rows
        }
    )
    time_profile_modes = sorted(
        {
            str(row.get("critic_time_feature_profile", DEFAULT_CRITIC_TIME_FEATURE_PROFILE))
            for row in rows
        }
    )
    total_profile_modes = sorted(
        {
            str(row.get("critic_total_feature_profile", DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE))
            for row in rows
        }
    )
    result = {
        "critic_wait_total_transform": modes[0] if len(modes) == 1 else "mixed",
        "critic_state_scale_profile": profile_modes[0] if len(profile_modes) == 1 else "mixed",
        "critic_time_feature_profile": time_profile_modes[0] if len(time_profile_modes) == 1 else "mixed",
        "critic_total_feature_profile": total_profile_modes[0] if len(total_profile_modes) == 1 else "mixed",
        "critic_total_stop_reference": _mean_scalar(
            [float(row.get("critic_total_stop_reference", 0.0) or 0.0) for row in rows]
        ),
        "critic_total_wait_reference": _mean_scalar(
            [float(row.get("critic_total_wait_reference", 0.0) or 0.0) for row in rows]
        ),
        "critic_state_scale_changed_field_count": int(
            max(int(row.get("critic_state_scale_changed_field_count", 0) or 0) for row in rows)
        ),
        "decision_count": int(len(rows)),
    }
    for field_name in WAIT_TOTAL_SCALE_FLOAT_FIELDS:
        values = [float(row.get(field_name, 0.0) or 0.0) for row in rows]
        result[field_name] = _max_scalar(values) if field_name in max_fields else _mean_scalar(values)
    state_scale_max_fields = {
        "critic_state_scale_sim_time_raw_max",
        "critic_state_scale_sim_time_scaled_max",
        "critic_state_scale_stop_total_raw_max",
        "critic_state_scale_stop_total_raw_absmax",
        "critic_state_scale_stop_total_scaled_max",
        "critic_state_scale_stop_total_scaled_absmax",
        "critic_state_scale_wait_total_raw_max",
        "critic_state_scale_wait_total_raw_absmax",
        "critic_state_scale_wait_total_scaled_max",
        "critic_state_scale_wait_total_scaled_absmax",
    }
    state_scale_min_fields = {
        "critic_state_scale_sim_time_raw_min",
        "critic_state_scale_sim_time_scaled_min",
        "critic_state_scale_stop_total_raw_min",
        "critic_state_scale_stop_total_scaled_min",
        "critic_state_scale_wait_total_raw_min",
        "critic_state_scale_wait_total_scaled_min",
    }
    for field_name in CRITIC_STATE_SCALE_FLOAT_FIELDS:
        values = [float(row.get(field_name, 0.0) or 0.0) for row in rows]
        if field_name in state_scale_max_fields:
            result[field_name] = _max_scalar(values)
        elif field_name in state_scale_min_fields:
            result[field_name] = _min_scalar(values)
        else:
            result[field_name] = _mean_scalar(values)
    for field_name in WAIT_TOTAL_SCALE_COUNT_FIELDS:
        result[field_name] = int(sum(int(row.get(field_name, 0) or 0) for row in rows))
    for field_name in CRITIC_STATE_SCALE_COUNT_FIELDS:
        result[field_name] = int(sum(int(row.get(field_name, 0) or 0) for row in rows))
    return result


def _finalize_raw_state_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "raw_state_dim": 0,
            "raw_state_mean": 0.0,
            "raw_state_std": 0.0,
            "raw_state_min": 0.0,
            "raw_state_max": 0.0,
            "raw_state_l1_norm_mean": 0.0,
            "raw_state_l2_norm_mean": 0.0,
            "raw_state_absmax": 0.0,
            "raw_state_nan_count": 0,
            "raw_state_inf_count": 0,
            "raw_state_zero_ratio": 0.0,
            "top_raw_feature_name": "unknown",
            "top_raw_feature_group": "unknown",
            "top_raw_feature_value": 0.0,
            "top_raw_feature_abs_value": 0.0,
            "top_raw_feature_tls_id": "",
        }
    def values(key: str) -> list[float]:
        parsed: list[float] = []
        for row in rows:
            try:
                value = float(row.get(key, 0.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                parsed.append(value)
        return parsed
    top = max(
        rows,
        key=lambda row: abs(float(row.get("top_raw_feature_abs_value", 0.0) or 0.0)),
    )
    return {
        "raw_state_dim": int(max((int(row.get("raw_state_dim", 0) or 0) for row in rows), default=0)),
        "raw_state_mean": _mean_scalar(values("raw_state_mean")),
        "raw_state_std": _mean_scalar(values("raw_state_std")),
        "raw_state_min": _min_scalar(values("raw_state_min")),
        "raw_state_max": _max_scalar(values("raw_state_max")),
        "raw_state_l1_norm_mean": _mean_scalar(values("raw_state_l1_norm_mean")),
        "raw_state_l2_norm_mean": _mean_scalar(values("raw_state_l2_norm_mean")),
        "raw_state_absmax": _max_scalar(values("raw_state_absmax")),
        "raw_state_nan_count": int(sum(int(row.get("raw_state_nan_count", 0) or 0) for row in rows)),
        "raw_state_inf_count": int(sum(int(row.get("raw_state_inf_count", 0) or 0) for row in rows)),
        "raw_state_zero_ratio": _mean_scalar(values("raw_state_zero_ratio")),
        "top_raw_feature_name": str(top.get("top_raw_feature_name", "unknown")),
        "top_raw_feature_group": str(top.get("top_raw_feature_group", "unknown")),
        "top_raw_feature_value": float(top.get("top_raw_feature_value", 0.0) or 0.0),
        "top_raw_feature_abs_value": float(top.get("top_raw_feature_abs_value", 0.0) or 0.0),
        "top_raw_feature_tls_id": str(top.get("top_raw_feature_tls_id", "")),
    }


def _finalize_raw_state_topk_features(
    rows: list[dict[str, Any]],
    *,
    top_k: int = 30,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in rows:
        try:
            abs_value = float(row.get("raw_feature_abs_value", 0.0))
            feature_value = float(row.get("raw_feature_value", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(abs_value):
            continue
        normalized.append(
            {
                "raw_feature_index": int(row.get("raw_feature_index", -1)),
                "raw_feature_name": str(row.get("raw_feature_name", "unknown")),
                "raw_feature_group": str(row.get("raw_feature_group", "unknown")),
                "raw_feature_value": feature_value,
                "raw_feature_abs_value": abs_value,
                "tls_id": str(row.get("tls_id", "")),
                "sample_index": int(row.get("sample_index", -1) or -1),
            }
        )
    normalized.sort(key=lambda item: abs(float(item.get("raw_feature_abs_value", 0.0))), reverse=True)
    top_rows = normalized[: int(top_k)]
    for rank, row in enumerate(top_rows, start=1):
        row["rank"] = int(rank)
    return top_rows


def _accumulate_state_encoder_layer_stats(
    accumulator: dict[str, dict[str, Any]],
    rows: Any,
) -> None:
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        layer_name = str(row.get("layer_name", "unknown"))
        entry = accumulator.setdefault(
            layer_name,
            {
                "layer_name": layer_name,
                "layer_dim": int(row.get("layer_dim", 0) or 0),
                "layer_l2_norm_mean": [],
                "layer_absmax": [],
                "top_rows": [],
            },
        )
        entry["layer_dim"] = int(row.get("layer_dim", entry.get("layer_dim", 0)) or 0)
        for key in ("layer_l2_norm_mean", "layer_absmax"):
            try:
                value = float(row.get(key, 0.0))
            except (TypeError, ValueError):
                value = 0.0
            if math.isfinite(value):
                entry[key].append(value)
        entry["top_rows"].append(dict(row))


def _finalize_state_encoder_layer_stats(
    accumulator: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    order = ["raw_state", "state_encoder_pre_activation", "state_part"]
    names = [name for name in order if name in accumulator]
    names.extend(sorted(name for name in accumulator if name not in set(names)))
    rows: list[dict[str, Any]] = []
    for name in names:
        entry = accumulator[name]
        top_rows = list(entry.get("top_rows", []))
        top = max(
            top_rows,
            key=lambda row: abs(float(row.get("top_feature_value", 0.0) or 0.0)),
        ) if top_rows else {}
        rows.append(
            {
                "layer_name": name,
                "layer_dim": int(entry.get("layer_dim", 0) or 0),
                "layer_l2_norm_mean": _mean_scalar(entry.get("layer_l2_norm_mean", [])),
                "layer_absmax": _max_scalar(entry.get("layer_absmax", [])),
                "top_feature_index": int(top.get("top_feature_index", -1) or -1),
                "top_feature_name": str(top.get("top_feature_name", "unknown")),
                "top_feature_value": float(top.get("top_feature_value", 0.0) or 0.0),
            }
        )
    return rows


def _finalize_hidden45_raw_contribution(
    rows: list[dict[str, Any]],
    *,
    top_k: int = 30,
) -> list[dict[str, Any]]:
    if not rows:
        return [
            {
                "attribution_available": "no",
                "reason": "hidden45_raw_contribution_missing",
                "hidden_feature_name": "state_part_hidden_45",
            }
        ]
    unavailable = [row for row in rows if str(row.get("attribution_available", "yes")) == "no"]
    available_rows = [row for row in rows if str(row.get("attribution_available", "yes")) != "no"]
    if not available_rows:
        reason = str(unavailable[0].get("reason", "attribution_unavailable")) if unavailable else "attribution_unavailable"
        return [
            {
                "attribution_available": "no",
                "reason": reason,
                "hidden_feature_name": "state_part_hidden_45",
            }
        ]
    normalized: list[dict[str, Any]] = []
    for row in available_rows:
        try:
            abs_value = float(row.get("contribution_abs_value", 0.0))
            contribution_value = float(row.get("contribution_value", 0.0))
            raw_feature_value = float(row.get("raw_feature_value", 0.0))
            weight_to_hidden = float(row.get("weight_to_hidden", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(abs_value):
            continue
        normalized.append(
            {
                "attribution_available": "yes",
                "reason": str(row.get("reason", "linear_first_layer_contribution")),
                "hidden_feature_name": str(row.get("hidden_feature_name", "state_part_hidden_45")),
                "raw_feature_index": int(row.get("raw_feature_index", -1)),
                "raw_feature_name": str(row.get("raw_feature_name", "unknown")),
                "raw_feature_group": str(row.get("raw_feature_group", "unknown")),
                "raw_feature_value": raw_feature_value,
                "weight_to_hidden": weight_to_hidden,
                "contribution_value": contribution_value,
                "contribution_abs_value": abs_value,
                "tls_id": str(row.get("tls_id", "")),
                "sample_index": int(row.get("sample_index", -1) or -1),
            }
        )
    normalized.sort(key=lambda item: abs(float(item.get("contribution_abs_value", 0.0))), reverse=True)
    top_rows = normalized[: int(top_k)]
    for rank, row in enumerate(top_rows, start=1):
        row["rank"] = int(rank)
    return top_rows


def _accumulate_critic_input_source_stats(
    accumulator: dict[str, dict[str, Any]],
    rows: Any,
) -> None:
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        source_name = str(row.get("source_name", "unknown"))
        entry = accumulator.setdefault(
            source_name,
            {
                "source_name": source_name,
                "source_dim": int(row.get("source_dim", 0) or 0),
                "source_mean": [],
                "source_std": [],
                "source_min": [],
                "source_max": [],
                "source_l1_norm_mean": [],
                "source_l2_norm_mean": [],
                "source_absmax": [],
                "source_nan_count": 0,
                "source_inf_count": 0,
                "source_zero_ratio": [],
            },
        )
        entry["source_dim"] = int(row.get("source_dim", entry.get("source_dim", 0)) or 0)
        for key in (
            "source_mean",
            "source_std",
            "source_min",
            "source_max",
            "source_l1_norm_mean",
            "source_l2_norm_mean",
            "source_absmax",
            "source_zero_ratio",
        ):
            try:
                value = float(row.get(key, 0.0))
            except (TypeError, ValueError):
                value = 0.0
            if math.isfinite(value):
                entry[key].append(value)
        for key in ("source_nan_count", "source_inf_count"):
            try:
                entry[key] += int(row.get(key, 0) or 0)
            except (TypeError, ValueError):
                pass


def _finalize_critic_input_source_stats(
    accumulator: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    order = [
        "state_part",
        "movement_part",
        "candidate_part",
        "candidate_set_summary_part",
        "critic_input_total",
    ]
    names = [name for name in order if name in accumulator]
    names.extend(sorted(name for name in accumulator if name not in set(names)))
    for name in names:
        entry = accumulator[name]
        rows.append(
            {
                "source_name": name,
                "source_dim": int(entry.get("source_dim", 0) or 0),
                "source_mean": _mean_scalar(entry.get("source_mean", [])),
                "source_std": _mean_scalar(entry.get("source_std", [])),
                "source_min": _min_scalar(entry.get("source_min", [])),
                "source_max": _max_scalar(entry.get("source_max", [])),
                "source_l1_norm_mean": _mean_scalar(entry.get("source_l1_norm_mean", [])),
                "source_l2_norm_mean": _mean_scalar(entry.get("source_l2_norm_mean", [])),
                "source_absmax": _max_scalar(entry.get("source_absmax", [])),
                "source_nan_count": int(entry.get("source_nan_count", 0) or 0),
                "source_inf_count": int(entry.get("source_inf_count", 0) or 0),
                "source_zero_ratio": _mean_scalar(entry.get("source_zero_ratio", [])),
            }
        )
    return rows


def _finalize_critic_input_topk_features(
    rows: list[dict[str, Any]],
    *,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in rows:
        try:
            abs_value = float(row.get("feature_abs_value", 0.0))
            feature_value = float(row.get("feature_value", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(abs_value):
            continue
        normalized.append(
            {
                "feature_index": int(row.get("feature_index", -1)),
                "feature_name": str(row.get("feature_name", "unknown")),
                "feature_source": str(row.get("feature_source", "unknown")),
                "feature_value": feature_value,
                "feature_abs_value": abs_value,
            }
        )
    normalized.sort(key=lambda item: abs(float(item.get("feature_abs_value", 0.0))), reverse=True)
    top_rows = normalized[: int(top_k)]
    for rank, row in enumerate(top_rows, start=1):
        row["rank"] = int(rank)
    return top_rows


def _tensor_scale_probe_stats(prefix: str, tensor: torch.Tensor) -> dict[str, float | int]:
    detached = tensor.detach().float()
    nan_count = int(torch.isnan(detached).sum().cpu().item())
    inf_count = int(torch.isinf(detached).sum().cpu().item())
    if int(detached.numel()) == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_l1_norm_mean": 0.0,
            f"{prefix}_l2_norm_mean": 0.0,
            f"{prefix}_absmax": 0.0,
            f"{prefix}_nan_count": nan_count,
            f"{prefix}_inf_count": inf_count,
        }
    finite = detached[torch.isfinite(detached)]
    if int(finite.numel()) == 0:
        mean = std = min_value = max_value = absmax = 0.0
    else:
        mean = float(finite.mean().cpu().item())
        std = float(finite.std(unbiased=False).cpu().item())
        min_value = float(finite.min().cpu().item())
        max_value = float(finite.max().cpu().item())
        absmax = float(finite.abs().max().cpu().item())
    finite_rows = torch.nan_to_num(detached, nan=0.0, posinf=0.0, neginf=0.0).reshape(detached.shape[0], -1)
    if int(finite_rows.numel()) == 0:
        l1_norm_mean = 0.0
        l2_norm_mean = 0.0
    else:
        l1_norm_mean = float(finite_rows.abs().sum(dim=1).mean().cpu().item())
        l2_norm_mean = float(torch.linalg.vector_norm(finite_rows, ord=2, dim=1).mean().cpu().item())
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_min": min_value,
        f"{prefix}_max": max_value,
        f"{prefix}_l1_norm_mean": l1_norm_mean,
        f"{prefix}_l2_norm_mean": l2_norm_mean,
        f"{prefix}_absmax": absmax,
        f"{prefix}_nan_count": nan_count,
        f"{prefix}_inf_count": inf_count,
    }


def _mean_scalar(values: list[float]) -> float:
    finite_values = _finite_scalar_values(values)
    return round(float(np.mean(finite_values)), 8) if finite_values else 0.0


def _probe_numpy_vector(values: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
    return np.asarray(values, dtype=np.float32).reshape(-1)


def _fingerprint_actor_snapshot(snapshots: list[torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for tensor in snapshots:
        detached = tensor.detach().cpu().contiguous()
        digest.update(str(tuple(detached.shape)).encode("utf-8"))
        digest.update(str(detached.dtype).encode("utf-8"))
        digest.update(detached.numpy().tobytes())
    return digest.hexdigest()


def _flatten_actor_snapshot(snapshots: list[torch.Tensor]) -> list[float]:
    values: list[float] = []
    for tensor in snapshots:
        values.extend(float(v) for v in tensor.detach().cpu().reshape(-1).tolist())
    return values


def _module_name_for_parameter(parameter_name: str) -> str:
    return str(parameter_name).split(".", 1)[0]


def _snapshot_parameter_mapping(
    actor: torch.nn.Module,
    snapshots: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    named_parameters = list(actor.named_parameters())
    if len(named_parameters) != len(snapshots):
        raise ValueError("actor snapshot length does not match actor parameter count")
    mapped: dict[str, torch.Tensor] = {}
    for (name, parameter), snapshot in zip(named_parameters, snapshots):
        mapped[str(name)] = snapshot.detach().to(device=parameter.device, dtype=parameter.dtype)
    for name, buffer in actor.named_buffers():
        mapped[str(name)] = buffer.detach()
    return mapped



def forward_actor_for_eligible_tls(
    actor: torch.nn.Module,
    tensors: dict[str, torch.Tensor],
    actor_eligible_mask: torch.Tensor,
    *,
    return_outputs: bool = False,
) -> tuple[torch.Tensor, dict[str, int]] | tuple[torch.Tensor, dict[str, int], dict[str, Any]]:
    cand_mask = tensors["cand_mask"]
    eligible = torch.as_tensor(actor_eligible_mask, dtype=torch.bool, device=cand_mask.device).reshape(-1)
    if int(eligible.shape[0]) != int(cand_mask.shape[0]):
        raise ValueError(
            "actor_eligible_mask must have shape [N], "
            f"got {tuple(eligible.shape)} for N={int(cand_mask.shape[0])}."
        )
    logits = torch.zeros(tuple(cand_mask.shape), dtype=torch.float32, device=cand_mask.device)
    diagnostics: dict[str, Any] = {}
    actor_outputs: dict[str, Any] = {}
    forward_count = int(eligible.sum().detach().cpu().item())
    use_full_batch = bool(getattr(actor, "requires_full_tls_batch", False))
    if forward_count > 0 or use_full_batch:
        eligible_tensors = tensors if use_full_batch else {
            key: value[eligible]
            for key, value in tensors.items()
            if torch.is_tensor(value) and int(value.shape[0]) == int(cand_mask.shape[0])
        }
        actor_output = actor(**_actor_kwargs_for_tensors(actor, eligible_tensors, device=cand_mask.device))
        all_logits = extract_logits(actor_output)
        eligible_logits = all_logits[eligible] if use_full_batch else all_logits
        if isinstance(actor_output, dict):
            diagnostics = dict(actor_output.get("diagnostics", {}))
            full_batch_output_names = {
                str(name)
                for name in getattr(
                    actor,
                    "full_batch_training_output_names",
                    (),
                )
            }
            gradient_output_names = {
                "bounded_residual_logits",
                "raw_candidate_utilities",
                *tuple(
                    str(name)
                    for name in getattr(
                        actor,
                        "training_gradient_output_names",
                        (),
                    )
                ),
            }
            metadata_output_names = {
                str(name)
                for name in getattr(
                    actor,
                    "training_metadata_output_names",
                    (),
                )
            }
            for key, value in actor_output.items():
                # Preserve only explicitly declared non-tensor training metadata.
                # V126 needs its target-semantics marker to survive this adapter;
                # otherwise compose_v112_transition_values falls back to V112 and
                # builds a six-dimensional target for the three-dimensional V126
                # predictor.
                if str(key) in metadata_output_names:
                    actor_outputs[str(key)] = value
                    continue
                if not torch.is_tensor(value):
                    continue
                if (
                    use_full_batch
                    and value.dim() > 0
                    and int(value.shape[0]) == int(cand_mask.shape[0])
                    and str(key) in full_batch_output_names
                ):
                    actor_outputs[str(key)] = (
                        value
                        if str(key) in gradient_output_names
                        else value.detach()
                    )
                    continue
                if (
                    use_full_batch
                    and value.dim() > 0
                    and int(value.shape[0]) == int(cand_mask.shape[0])
                ):
                    value = value[eligible]
                if value.dim() == 0:
                    continue
                if int(value.shape[0]) != int(forward_count):
                    continue
                full_shape = (int(cand_mask.shape[0]),) + tuple(value.shape[1:])
                full_value = torch.zeros(full_shape, dtype=value.dtype, device=value.device)
                source_value = (
                    value
                    if str(key) in gradient_output_names
                    else value.detach()
                )
                full_value[eligible] = source_value
                actor_outputs[str(key)] = full_value
        logits = logits.to(dtype=eligible_logits.dtype)
        logits[eligible] = eligible_logits
    result = {
        "actor_forward_tls_count": int(forward_count),
        "actor_forward_blocked_tls_count": 0,
        "raw_top2_margin": float(diagnostics.get("raw_top2_margin", 0.0)),
        "policy_top2_margin": float(diagnostics.get("policy_top2_margin", 0.0)),
        "raw_logit_abs_max": float(diagnostics.get("raw_logit_abs_max", 0.0)),
        "policy_logit_abs_max": float(diagnostics.get("policy_logit_abs_max", 0.0)),
        "ranking_preserved": bool(diagnostics.get("ranking_preserved", True)),
        "greedy_action_preserved": bool(diagnostics.get("greedy_action_preserved", True)),
        "interaction_abs_mean": float(diagnostics.get("interaction_abs_mean", 0.0)),
        "base_vs_corrected_greedy_change_rate": float(
            diagnostics.get("base_vs_corrected_greedy_change_rate", 0.0)
        ),
        "conditional_modulation_abs_mean": float(
            diagnostics.get("conditional_modulation_abs_mean", 0.0)
        ),
        "conditional_modulation_max_abs": float(
            diagnostics.get("conditional_modulation_max_abs", 0.0)
        ),
        "base_vs_conditioned_greedy_change_rate": float(
            diagnostics.get("base_vs_conditioned_greedy_change_rate", 0.0)
        ),
        "current_candidate_utility_shift_mean": float(
            diagnostics.get("current_candidate_utility_shift_mean", 0.0)
        ),
        "condition_scale_abs_mean": float(
            diagnostics.get("condition_scale_abs_mean", 0.0)
        ),
        "condition_scale_max_abs": float(
            diagnostics.get("condition_scale_max_abs", 0.0)
        ),
        "one_hop_top1_change_rate": float(diagnostics.get("one_hop_top1_change_rate", 0.0)),
        "one_hop_base_top2_containment_rate": float(diagnostics.get("one_hop_base_top2_containment_rate", 0.0)),
        "one_hop_coordination_bonus_abs_mean": float(diagnostics.get("one_hop_coordination_bonus_abs_mean", 0.0)),
        "one_hop_coordination_bonus_abs_max": float(diagnostics.get("one_hop_coordination_bonus_abs_max", 0.0)),
        "one_hop_signal_coverage_mean": float(diagnostics.get("one_hop_signal_coverage_mean", 0.0)),
        "one_hop_current_acceptance_mean": float(diagnostics.get("one_hop_current_acceptance_mean", 0.0)),
        "one_hop_intended_acceptance_mean": float(diagnostics.get("one_hop_intended_acceptance_mean", 0.0)),
        "one_hop_context_std": float(diagnostics.get("one_hop_context_std", 0.0)),
        "one_hop_score_std": float(diagnostics.get("one_hop_score_std", 0.0)),
        "one_hop_coordination_weight_abs_mean": float(diagnostics.get("one_hop_coordination_weight_abs_mean", 0.0)),
        "one_hop_coordination_weight_abs_max": float(diagnostics.get("one_hop_coordination_weight_abs_max", 0.0)),
        "one_hop_base_top2_margin_mean": float(diagnostics.get("one_hop_base_top2_margin_mean", 0.0)),
        "relative_utility_contribution_abs_mean": float(
            diagnostics.get("relative_utility_contribution_abs_mean", 0.0)
        ),
        "relative_utility_contribution_abs_p95": float(
            diagnostics.get("relative_utility_contribution_abs_p95", 0.0)
        ),
        "base_vs_relative_greedy_change_rate": float(
            diagnostics.get("base_vs_relative_greedy_change_rate", 0.0)
        ),
        "legal_top2_margin_p05": float(
            diagnostics.get("legal_top2_margin_p05", 0.0)
        ),
        "candidate_attention_offdiag_mass_mean": float(
            diagnostics.get("candidate_attention_offdiag_mass_mean", 0.0)
        ),
        "candidate_fusion_gate_abs_mean": float(
            diagnostics.get("candidate_fusion_gate_abs_mean", 0.0)
        ),
        "base_vs_attention_greedy_change_rate": float(
            diagnostics.get("base_vs_attention_greedy_change_rate", 0.0)
        ),
    }
    if return_outputs:
        return logits, result, actor_outputs
    return logits, result

def _actor_kwargs_for_tensors(
    actor: torch.nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    # Two masks have different contracts during rollout/update:
    #   actor_cand_mask: semantic/model candidate set used by Actor internals.
    #   cand_mask: potentially narrower action-selection/PPO-support mask.
    # Native transition legality may temporarily suppress the current candidate
    # from action selection without making it a padded/inactive model candidate.
    # Feeding the narrower mask into V126/V127 conflates those contracts and
    # triggers the fail-closed "padded current candidate" guard.
    actor_cand_mask = tensors.get("actor_cand_mask", tensors["cand_mask"]).bool()
    action_selection_mask = tensors["cand_mask"].bool()
    if actor_cand_mask.shape != action_selection_mask.shape:
        raise ValueError(
            "actor_cand_mask and cand_mask must have identical shapes; "
            f"got {tuple(actor_cand_mask.shape)} vs {tuple(action_selection_mask.shape)}."
        )
    if bool((action_selection_mask & ~actor_cand_mask).any().item()):
        raise ValueError(
            "Action-selection cand_mask cannot enable a candidate excluded by actor_cand_mask."
        )
    kwargs = {
        "movement_tokens": tensors["movement_tokens"].to(device=device),
        "movement_token_mask": tensors["movement_token_mask"].to(device=device),
        "cand_feat": tensors["cand_feat"].to(device=device),
        "cand_mask": actor_cand_mask.to(device=device),
        "candidate_movement_mask": tensors["candidate_movement_mask"].to(device=device),
    }
    if "candidate_movement_context" in tensors:
        kwargs["candidate_movement_context"] = tensors["candidate_movement_context"].to(device=device)
    if "actor_context" in tensors:
        kwargs["actor_context"] = tensors["actor_context"].to(device=device)
    # Pilot diagnostics temporarily wrap the instance-level ``actor.forward``.
    # Inspecting that wrapper loses the original keyword-only signature and can
    # therefore omit required tensors such as ``candidate_movement_relation``.
    # The class-level forward method remains the authoritative model contract.
    class_forward = getattr(type(actor), "forward", None)
    class_forward_parameters = (
        inspect.signature(class_forward).parameters if callable(class_forward) else {}
    )

    # A subclass may preserve its parent tensor contract through ``**kwargs``.
    # Inspect the complete MRO as a defensive fallback so instance-level audit
    # wrappers or generic subclass signatures cannot silently drop a tensor that
    # an inherited implementation requires.
    def _mro_forward_accepts(keyword: str) -> bool:
        for cls in type(actor).__mro__:
            method = cls.__dict__.get("forward")
            if not callable(method):
                continue
            try:
                if keyword in inspect.signature(method).parameters:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    if (
        (
            "candidate_movement_relation" in class_forward_parameters
            or _mro_forward_accepts("candidate_movement_relation")
        )
        and "candidate_movement_relation" in tensors
    ):
        kwargs["candidate_movement_relation"] = tensors["candidate_movement_relation"].to(device=device)
    if (
        getattr(actor, "requires_full_tls_batch", False)
        and "candidate_downstream_movement_mask" in tensors
    ):
        kwargs["candidate_downstream_movement_mask"] = tensors["candidate_downstream_movement_mask"].to(device=device)
    return kwargs


def functional_actor_logits_for_snapshot(
    actor: torch.nn.Module,
    tensors: dict[str, torch.Tensor],
    snapshots: list[torch.Tensor],
) -> torch.Tensor:
    named_parameters = list(actor.named_parameters())
    device = named_parameters[0][1].device if named_parameters else torch.device("cpu")
    params_and_buffers = _snapshot_parameter_mapping(actor, snapshots)
    kwargs = _actor_kwargs_for_tensors(actor, tensors, device=device)
    with torch.inference_mode():
        output = torch.func.functional_call(actor, params_and_buffers, (), kwargs)
    return extract_logits(output).detach().cpu()


def _rng_fingerprint_for_localized_eval() -> str:
    digest = hashlib.sha256()
    digest.update(repr(random.getstate()).encode("utf-8"))
    numpy_state = np.random.get_state()
    digest.update(str(numpy_state[0]).encode("utf-8"))
    digest.update(np.ascontiguousarray(numpy_state[1]).view(np.uint8).tobytes())
    digest.update(str(int(numpy_state[2])).encode("utf-8"))
    digest.update(str(int(numpy_state[3])).encode("utf-8"))
    digest.update(str(float(numpy_state[4])).encode("utf-8"))
    torch_state = torch.random.get_rng_state().detach().cpu().contiguous()
    digest.update(torch_state.numpy().tobytes())
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            digest.update(state.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_or_empty(path: Path | str) -> dict[str, Any]:
    if not path:
        return {}
    candidate = Path(path)
    if not candidate.is_file():
        return {}
    try:
        return json.loads(candidate.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _manifest_event_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    event = manifest.get("event", manifest)
    return dict(event) if isinstance(event, dict) else {}


def _load_localized_target_gap_panels() -> list[dict[str, Any]]:
    panels: list[dict[str, Any]] = []
    for spec in LOCALIZED_TARGET_GAP_PANEL_SPECS:
        policy_path = Path(spec["policy_inputs_path"])
        manifest_path = Path(spec["manifest_path"])
        tensors = load_policy_npz(str(policy_path))
        manifest = _read_json_or_empty(manifest_path)
        event = _manifest_event_payload(manifest)
        env_payload = _read_json_or_empty(spec.get("environment_fingerprint_path", ""))
        env_fingerprint = (
            event.get("environment_fingerprint")
            or event.get("environment_fingerprint_before")
            or env_payload.get("fingerprint")
            or env_payload.get("environment_fingerprint")
            or ""
        )
        expected_hash = (
            event.get("policy_input_hash")
            or event.get("policy_input_tensor_hash")
            or event.get("full_tensor_hash")
            or ""
        )
        actual_hash = policy_input_tensor_hash(tensors)
        tls_index = int(spec["tls_index"])
        cand_mask = tensors["cand_mask"].detach().cpu().bool()
        panels.append(
            {
                "panel_id": str(spec["panel_id"]),
                "seed": int(spec["seed"]),
                "decision": int(spec["decision"]),
                "tls_index": tls_index,
                "current_phase": int(spec["current_phase"]),
                "tensors": tensors,
                "policy_input_hash": actual_hash,
                "expected_policy_input_hash": str(expected_hash),
                "environment_fingerprint": str(env_fingerprint),
                "source_path": str(policy_path),
                "source_sha256": _file_sha256(policy_path) if policy_path.is_file() else "",
                "candidate0_legal": "yes" if bool(cand_mask[tls_index, 0].item()) else "no",
                "candidate4_legal": "yes" if bool(cand_mask[tls_index, 4].item()) else "no",
                "asset_validation": "pass"
                if (
                    bool(policy_path.is_file())
                    and bool(manifest_path.is_file())
                    and (not expected_hash or str(expected_hash) == actual_hash)
                    and bool(cand_mask[tls_index, 0].item())
                    and bool(cand_mask[tls_index, 4].item())
                )
                else "failed",
            }
        )
    return panels


def _top1_for_logits(logits: torch.Tensor, cand_mask: torch.Tensor, tls_index: int) -> int:
    tls = int(tls_index)
    masked = logits[tls].float().masked_fill(~cand_mask[tls].detach().cpu().bool(), -1.0e9)
    return int(torch.argmax(masked).item())


def _candidate_gap_from_logits(logits: torch.Tensor, tls_index: int) -> dict[str, float]:
    tls = int(tls_index)
    c0 = float(logits[tls, 0].item())
    c4 = float(logits[tls, 4].item())
    return {"candidate0_logit": c0, "candidate4_logit": c4, "gap": float(c0 - c4)}


def _hybrid_snapshot_for_modules(
    actor: torch.nn.Module,
    before_snapshot: list[torch.Tensor],
    endpoint_snapshot: list[torch.Tensor],
    repair_modules: set[str],
) -> list[torch.Tensor]:
    hybrid: list[torch.Tensor] = []
    for (name, _parameter), before, endpoint in zip(actor.named_parameters(), before_snapshot, endpoint_snapshot):
        source = endpoint if _module_name_for_parameter(str(name)) in repair_modules else before
        hybrid.append(source.detach().clone())
    return hybrid


def _parameter_coverage_label(actor: torch.nn.Module) -> str:
    total = 0
    covered = 0
    for name, parameter in actor.named_parameters():
        count = int(parameter.numel())
        total += count
        if _module_name_for_parameter(str(name)) in set(PRIMARY_GROUPS):
            covered += count
    if total > 0 and covered == total:
        return "100%"
    return f"{(100.0 * covered / total) if total else 100.0:.6f}%"


def _subset_gap_values_for_endpoint(
    *,
    actor: torch.nn.Module,
    panel: dict[str, Any],
    before_snapshot: list[torch.Tensor],
    endpoint_snapshot: list[torch.Tensor],
) -> dict[frozenset[str], float]:
    modules = [str(module) for module in PRIMARY_GROUPS]
    values: dict[frozenset[str], float] = {}
    for mask in range(1 << len(modules)):
        subset = frozenset(module for bit, module in enumerate(modules) if mask & (1 << bit))
        snapshot = _hybrid_snapshot_for_modules(actor, before_snapshot, endpoint_snapshot, set(subset))
        logits = functional_actor_logits_for_snapshot(actor, panel["tensors"], snapshot)
        values[subset] = _candidate_gap_from_logits(logits, int(panel["tls_index"]))["gap"]
    return values


def build_localized_target_gap_diagnostic_rows(
    *,
    actor: torch.nn.Module,
    episode: int,
    update_index: int,
    update_lifecycle: str,
    bounded_alpha: Any,
    actor_before: list[torch.Tensor],
    proposal_actor_after: list[torch.Tensor],
    committed_actor_after: list[torch.Tensor],
    final_runtime_actor_after: list[torch.Tensor],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    panels = _load_localized_target_gap_panels()
    rng_before = _rng_fingerprint_for_localized_eval()
    actor_state_before = _fingerprint_actor_snapshot(clone_module_parameters(actor))
    trace_rows: list[dict[str, Any]] = []
    shapley_rows: list[dict[str, Any]] = []
    coverage = _parameter_coverage_label(actor)
    for panel in panels:
        tls_index = int(panel["tls_index"])
        cand_mask = panel["tensors"]["cand_mask"].detach().cpu().bool()
        logits_before = functional_actor_logits_for_snapshot(actor, panel["tensors"], actor_before)
        logits_proposal = functional_actor_logits_for_snapshot(actor, panel["tensors"], proposal_actor_after)
        logits_commit = functional_actor_logits_for_snapshot(actor, panel["tensors"], committed_actor_after)
        logits_final = functional_actor_logits_for_snapshot(actor, panel["tensors"], final_runtime_actor_after)
        before_gap = _candidate_gap_from_logits(logits_before, tls_index)
        proposal_gap = _candidate_gap_from_logits(logits_proposal, tls_index)
        commit_gap = _candidate_gap_from_logits(logits_commit, tls_index)
        final_gap = _candidate_gap_from_logits(logits_final, tls_index)
        rng_after = _rng_fingerprint_for_localized_eval()
        actor_state_after = _fingerprint_actor_snapshot(clone_module_parameters(actor))
        trace_rows.append(
            build_localized_target_gap_trace_row(
                episode=int(episode),
                update_index=int(update_index),
                panel_id=str(panel["panel_id"]),
                seed=int(panel["seed"]),
                decision=int(panel["decision"]),
                tls_index=tls_index,
                current_phase=int(panel["current_phase"]),
                update_lifecycle=str(update_lifecycle),
                bounded_alpha=bounded_alpha,
                candidate0_logit_before=before_gap["candidate0_logit"],
                candidate4_logit_before=before_gap["candidate4_logit"],
                candidate0_logit_post_proposal=proposal_gap["candidate0_logit"],
                candidate4_logit_post_proposal=proposal_gap["candidate4_logit"],
                candidate0_logit_post_commit=commit_gap["candidate0_logit"],
                candidate4_logit_post_commit=commit_gap["candidate4_logit"],
                candidate0_logit_final_runtime=final_gap["candidate0_logit"],
                candidate4_logit_final_runtime=final_gap["candidate4_logit"],
                top1_before=_top1_for_logits(logits_before, cand_mask, tls_index),
                top1_post_proposal=_top1_for_logits(logits_proposal, cand_mask, tls_index),
                top1_post_commit=_top1_for_logits(logits_commit, cand_mask, tls_index),
                top1_final_runtime=_top1_for_logits(logits_final, cand_mask, tls_index),
                rng_before_hash=rng_before,
                rng_after_hash=rng_after,
                actor_state_before_hash=actor_state_before,
                actor_state_after_hash=actor_state_after,
            )
        )
        for stage, endpoint_snapshot in (
            ("proposal", proposal_actor_after),
            ("committed", committed_actor_after),
        ):
            subset_values = _subset_gap_values_for_endpoint(
                actor=actor,
                panel=panel,
                before_snapshot=actor_before,
                endpoint_snapshot=endpoint_snapshot,
            )
            shapley_rows.extend(
                build_localized_module_gap_shapley_rows(
                    episode=int(episode),
                    update_index=int(update_index),
                    panel_id=str(panel["panel_id"]),
                    stage=stage,
                    modules=PRIMARY_GROUPS,
                    subset_gap_values=subset_values,
                    parameter_coverage=coverage,
                )
            )
    return trace_rows, shapley_rows


def _parameter_snapshots_equal(
    left: list[torch.Tensor],
    right: list[torch.Tensor],
) -> bool:
    if len(left) != len(right):
        return False
    return all(torch.equal(a.detach(), b.detach()) for a, b in zip(left, right))


def _sum_scalar(values: list[float]) -> float:
    finite_values = _finite_scalar_values(values)
    return round(float(np.sum(finite_values)), 8) if finite_values else 0.0


def _std_scalar(values: list[float]) -> float:
    finite_values = _finite_scalar_values(values)
    return round(float(np.std(finite_values)), 8) if finite_values else 0.0


def _min_scalar(values: list[float]) -> float:
    finite_values = _finite_scalar_values(values)
    return round(float(np.min(finite_values)), 8) if finite_values else 0.0


def _max_scalar(values: list[float]) -> float:
    finite_values = _finite_scalar_values(values)
    return round(float(np.max(finite_values)), 8) if finite_values else 0.0


def _float_or_zero(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _float_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _mean_or_none(rows: list[dict[str, Any]], key: str) -> float | None:
    values = []
    for row in rows:
        parsed = _float_or_none(row.get(key))
        if parsed is not None:
            values.append(parsed)
    return round(float(np.mean(values)), 8) if values else None


def compute_traffic_checkpoint_score(
    eval_summary_row: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    average_travel_time = _float_or_none(eval_summary_row.get("average_travel_time"))
    average_speed = _float_or_none(eval_summary_row.get("average_speed"))
    throughput = _float_or_none(eval_summary_row.get("throughput"))
    unfinished_vehicle_count = _float_or_none(
        eval_summary_row.get("unfinished_vehicle_count")
    )
    if unfinished_vehicle_count is None:
        unfinished_vehicle_count = _float_or_none(
            eval_summary_row.get("unfinished_tripinfo_count")
        )
    total_waiting_time = _float_or_none(eval_summary_row.get("total_waiting_time"))
    if total_waiting_time is None:
        total_waiting_time = _float_or_none(
            eval_summary_row.get("mean_total_waiting_time_sec")
        )
    libsignal_queue = _float_or_none(eval_summary_row.get("libsignal_queue"))

    missing_core_fields = []
    if average_travel_time is None:
        missing_core_fields.append("average_travel_time")
    if average_speed is None:
        missing_core_fields.append("average_speed")
    if throughput is None:
        missing_core_fields.append("throughput")
    if missing_core_fields:
        invalid_reason = "missing_or_nonfinite_core_metrics:" + ",".join(missing_core_fields)
        return float("-inf"), {
            "selection_basis": TRAFFIC_BEST_SELECTION_BASIS,
            "traffic_rank_key": (float("inf"), float("inf"), float("inf")),
            "traffic_score_valid": False,
            "traffic_score_invalid_reason": invalid_reason,
            "traffic_best_ATT": average_travel_time,
            "traffic_best_AS": average_speed,
            "traffic_best_throughput": throughput,
            "traffic_best_unfinished_vehicle_count": unfinished_vehicle_count,
            "traffic_best_total_waiting_time": total_waiting_time,
            "traffic_best_libsignal_queue": libsignal_queue,
            "traffic_best_average_travel_time": average_travel_time,
            "traffic_best_average_speed": average_speed,
            "traffic_best_score": float("-inf"),
        }

    att_rank = float(average_travel_time)
    speed_rank = float(average_speed)
    throughput_rank = float(throughput)
    unfinished_rank = (
        float(unfinished_vehicle_count) if unfinished_vehicle_count is not None else 0.0
    )
    waiting_rank = float(total_waiting_time) if total_waiting_time is not None else 0.0
    libsignal_queue_rank = float(libsignal_queue) if libsignal_queue is not None else 0.0
    traffic_rank_key = (
        round(float(att_rank), 8),
        round(float(-speed_rank), 8),
        round(float(-throughput_rank), 8),
        round(float(unfinished_rank), 8) if unfinished_vehicle_count is not None else 0.0,
        round(float(waiting_rank), 8) if total_waiting_time is not None else 0.0,
        round(float(libsignal_queue_rank), 8) if libsignal_queue is not None else 0.0,
    )
    traffic_best_score = float(
        (-att_rank * 1.0e6)
        + (speed_rank * 1.0e4)
        + throughput_rank
        - ((unfinished_rank * 100.0) if unfinished_vehicle_count is not None else 0.0)
        - ((waiting_rank * 1.0e-2) if total_waiting_time is not None else 0.0)
        - ((libsignal_queue_rank * 1.0e-2) if libsignal_queue is not None else 0.0)
    )
    return traffic_best_score, {
        "selection_basis": TRAFFIC_BEST_SELECTION_BASIS,
        "traffic_rank_key": traffic_rank_key,
        "traffic_score_valid": True,
        "traffic_score_invalid_reason": "",
        "traffic_best_ATT": average_travel_time,
        "traffic_best_AS": average_speed,
        "traffic_best_throughput": throughput,
        "traffic_best_unfinished_vehicle_count": unfinished_vehicle_count,
        "traffic_best_total_waiting_time": total_waiting_time,
        "traffic_best_libsignal_queue": libsignal_queue,
        "traffic_best_average_travel_time": average_travel_time,
        "traffic_best_average_speed": average_speed,
        "traffic_best_score": traffic_best_score,
    }


def _int_or_default(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


if __name__ == "__main__":
    main()

