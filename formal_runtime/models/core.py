from __future__ import annotations
"""Merged readable model implementation."""

# ===== original module: candidate_scoring_adapter.py =====
import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from formal_runtime.models.phase_state_encoder import PhaseStateRelationEncoder


DEFAULT_CANDIDATE_SCORING_PROFILE = "default"
QUALITY_ADAPTER_V1_PROFILE = "quality_adapter_v1"
QUALITY_ADAPTER_BASIC_PROFILE = "quality_adapter_basic"
QUALITY_ADAPTER_UNSERVED_PROFILE = "quality_adapter_unserved"
QUALITY_ADAPTER_TIMELOSS_PROFILE = "quality_adapter_timeloss"
QKV8_LOCAL_PRESSURE_PROFILE = "qkv8_local_pressure_v1"
QKV8_LOCAL_PRESSURE_V1_1_PROFILE = "qkv8_local_pressure_v1_1"
QKV8_LOCAL_PRESSURE_PROFILES = (
    QKV8_LOCAL_PRESSURE_PROFILE,
    QKV8_LOCAL_PRESSURE_V1_1_PROFILE,
)
CANDIDATE_SCORING_PROFILES = (
    DEFAULT_CANDIDATE_SCORING_PROFILE,
    QUALITY_ADAPTER_V1_PROFILE,
    QUALITY_ADAPTER_BASIC_PROFILE,
    QUALITY_ADAPTER_UNSERVED_PROFILE,
    QUALITY_ADAPTER_TIMELOSS_PROFILE,
    *QKV8_LOCAL_PRESSURE_PROFILES,
)

_BASE_REQUIRED_QUALITY_FIELDS = (
    "candidate_release_potential",
    "candidate_blockage_risk",
)
_OPTIONAL_COVERAGE_FIELD = "downstream_relation_coverage"
_UNSERVED_PRESSURE_FIELD = "candidate_unserved_pressure"
_SERVED_TIME_LOSS_FIELD = "candidate_served_time_loss_burden"
_SERVED_TIME_LOSS_ALIASES = (
    _SERVED_TIME_LOSS_FIELD,
    "served_time_loss_burden",
)
_UNSERVED_PRESSURE_ALIASES = (
    _UNSERVED_PRESSURE_FIELD,
    "candidate_starvation_pressure",
    "candidate_active_starvation_pressure",
    "candidate_weighted_active_starvation_pressure",
)
_UNSERVED_QUEUE_WAIT_ALIASES = (
    "candidate_unserved_queue_share",
    "candidate_unserved_wait_share",
)
_QKV8_LOCAL_PRESSURE_FIELDS = (
    "q_is_current_phase",
    "q_served_queue_share",
    "q_served_wait_share",
    "q_unserved_queue_share",
    "q_unserved_wait_share",
    "q_switch_pressure_gain_01",
    "q_serves_top_pressure_movement",
)
_EPSILON = 1.0e-8


@dataclass(frozen=True)
class CandidateScoringAdapterResult:
    adjusted_logits: torch.Tensor
    quality_adapter_score: torch.Tensor
    diagnostics: dict[str, Any]


def build_quality_feature_tensors_from_release_blockage_shadow(
    *,
    tls_ids: list[str],
    candidate_shape: tuple[int, int],
    candidate_quality_features_by_tls: Mapping[str, Any] | None,
    device: torch.device | str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    row_count, candidate_count = int(candidate_shape[0]), int(candidate_shape[1])
    if row_count != len(list(tls_ids or [])):
        raise ValueError(
            "candidate_shape[0] must match len(tls_ids), "
            f"got shape={candidate_shape}, tls_ids={len(list(tls_ids or []))}."
        )

    quality_by_tls = dict(candidate_quality_features_by_tls or {})
    tensor_device = torch.device(device) if device is not None else torch.device("cpu")
    schemas_by_tls: dict[str, list[str]] = {}
    for tls_id in list(tls_ids or []):
        payload = dict(quality_by_tls.get(str(tls_id), {}) or {})
        schemas_by_tls[str(tls_id)] = [
            str(name) for name in list(payload.get("feature_schema", []) or [])
        ]

    all_schema_names = {
        name for schema in schemas_by_tls.values() for name in list(schema or [])
    }
    include_coverage = _OPTIONAL_COVERAGE_FIELD in all_schema_names
    include_time_loss = any(alias in all_schema_names for alias in _SERVED_TIME_LOSS_ALIASES)
    include_unserved = (
        any(alias in all_schema_names for alias in _UNSERVED_PRESSURE_ALIASES)
        or any(alias in all_schema_names for alias in _UNSERVED_QUEUE_WAIT_ALIASES)
    )

    values_by_field: dict[str, torch.Tensor] = {
        "candidate_release_potential": torch.zeros(
            (row_count, candidate_count),
            dtype=torch.float32,
            device=tensor_device,
        ),
        "candidate_blockage_risk": torch.zeros(
            (row_count, candidate_count),
            dtype=torch.float32,
            device=tensor_device,
        ),
    }
    if include_coverage:
        values_by_field[_OPTIONAL_COVERAGE_FIELD] = torch.zeros(
            (row_count, candidate_count),
            dtype=torch.float32,
            device=tensor_device,
        )
    if include_time_loss:
        values_by_field[_SERVED_TIME_LOSS_FIELD] = torch.zeros(
            (row_count, candidate_count),
            dtype=torch.float32,
            device=tensor_device,
        )
    if include_unserved:
        values_by_field[_UNSERVED_PRESSURE_FIELD] = torch.zeros(
            (row_count, candidate_count),
            dtype=torch.float32,
            device=tensor_device,
        )

    missing_tls_count = 0
    missing_field_count = 0
    padded_candidate_count = 0
    truncated_candidate_count = 0
    unserved_pressure_source_counts = {
        "candidate_unserved_pressure": 0,
        "candidate_starvation_pressure": 0,
        "candidate_active_starvation_pressure": 0,
        "candidate_weighted_active_starvation_pressure": 0,
        "queue_wait_share_mean": 0,
    }
    served_time_loss_source_count = 0

    for row_index, tls_id in enumerate(list(tls_ids or [])):
        payload = dict(quality_by_tls.get(str(tls_id), {}) or {})
        if not payload:
            missing_tls_count += 1
            padded_candidate_count += candidate_count
            missing_field_count += len(values_by_field)
            continue
        schema = [str(name) for name in list(payload.get("feature_schema", []) or [])]
        schema_index = {name: index for index, name in enumerate(schema)}
        features = list(payload.get("features", []) or [])
        if len(features) < candidate_count:
            padded_candidate_count += int(candidate_count - len(features))
        elif len(features) > candidate_count:
            truncated_candidate_count += int(len(features) - candidate_count)

        for base_field in _BASE_REQUIRED_QUALITY_FIELDS:
            field_index = schema_index.get(base_field)
            if field_index is None:
                missing_field_count += 1
                continue
            for candidate_index in range(candidate_count):
                value, ok = _extract_schema_value(features, candidate_index, field_index)
                if not ok:
                    missing_field_count += 1
                    continue
                values_by_field[base_field][row_index, candidate_index] = _finite_unit_float(value)

        if include_coverage:
            field_index = schema_index.get(_OPTIONAL_COVERAGE_FIELD)
            if field_index is None:
                missing_field_count += 1
            else:
                for candidate_index in range(candidate_count):
                    value, ok = _extract_schema_value(features, candidate_index, field_index)
                    if not ok:
                        missing_field_count += 1
                        continue
                    values_by_field[_OPTIONAL_COVERAGE_FIELD][row_index, candidate_index] = _finite_unit_float(value)

        if include_time_loss:
            field_name, field_index = _first_schema_index(schema_index, _SERVED_TIME_LOSS_ALIASES)
            if field_index is None:
                missing_field_count += 1
            else:
                served_time_loss_source_count += 1
                for candidate_index in range(candidate_count):
                    value, ok = _extract_schema_value(features, candidate_index, field_index)
                    if not ok:
                        missing_field_count += 1
                        continue
                    values_by_field[_SERVED_TIME_LOSS_FIELD][row_index, candidate_index] = _finite_unit_float(value)

        if include_unserved:
            field_name, field_index = _first_schema_index(schema_index, _UNSERVED_PRESSURE_ALIASES)
            if field_index is not None:
                if field_name in unserved_pressure_source_counts:
                    unserved_pressure_source_counts[field_name] += 1
                for candidate_index in range(candidate_count):
                    value, ok = _extract_schema_value(features, candidate_index, field_index)
                    if not ok:
                        missing_field_count += 1
                        continue
                    values_by_field[_UNSERVED_PRESSURE_FIELD][row_index, candidate_index] = _finite_unit_float(value)
            else:
                queue_index = schema_index.get("candidate_unserved_queue_share")
                wait_index = schema_index.get("candidate_unserved_wait_share")
                if queue_index is None and wait_index is None:
                    missing_field_count += 1
                    continue
                unserved_pressure_source_counts["queue_wait_share_mean"] += 1
                for candidate_index in range(candidate_count):
                    values = []
                    for index in (queue_index, wait_index):
                        if index is None:
                            continue
                        value, ok = _extract_schema_value(features, candidate_index, index)
                        if ok:
                            values.append(_finite_unit_float(value))
                    if not values:
                        missing_field_count += 1
                        continue
                    values_by_field[_UNSERVED_PRESSURE_FIELD][row_index, candidate_index] = float(sum(values) / len(values))

    diagnostics = {
        "candidate_quality_tensor_missing_tls_count": int(missing_tls_count),
        "candidate_quality_tensor_missing_field_count": int(missing_field_count),
        "candidate_quality_tensor_padded_candidate_count": int(padded_candidate_count),
        "candidate_quality_tensor_truncated_candidate_count": int(truncated_candidate_count),
        "candidate_quality_tensor_has_unserved_pressure": bool(include_unserved),
        "candidate_quality_tensor_has_served_time_loss_burden": bool(include_time_loss),
        "candidate_quality_tensor_served_time_loss_source_count": int(served_time_loss_source_count),
    }
    for source_name, count in unserved_pressure_source_counts.items():
        diagnostics[f"candidate_quality_tensor_unserved_pressure_source_{source_name}_count"] = int(count)
    return values_by_field, diagnostics


def validate_candidate_scoring_profile(candidate_scoring_profile: str | None = None) -> str:
    profile = str(candidate_scoring_profile or DEFAULT_CANDIDATE_SCORING_PROFILE)
    if profile not in CANDIDATE_SCORING_PROFILES:
        raise ValueError(
            f"Unsupported candidate_scoring_profile={profile!r}; "
            f"expected one of {CANDIDATE_SCORING_PROFILES}."
        )
    return profile


def apply_candidate_scoring_adapter(
    *,
    logits,
    cand_mask,
    candidate_scoring_profile: str | None = None,
    lambda_quality: float | None = None,
    candidate_quality_features: Mapping[str, Any] | None = None,
) -> CandidateScoringAdapterResult:
    profile = validate_candidate_scoring_profile(candidate_scoring_profile)
    logits_tensor = torch.as_tensor(logits)
    if logits_tensor.dim() != 2:
        raise ValueError(f"logits must have shape [N, K], got {tuple(logits_tensor.shape)}.")
    if logits_tensor.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
        logits_tensor = logits_tensor.float()
    mask = torch.as_tensor(cand_mask, device=logits_tensor.device, dtype=torch.bool)
    if mask.shape != logits_tensor.shape:
        raise ValueError(
            "cand_mask shape must match logits shape, "
            f"got cand_mask={tuple(mask.shape)}, logits={tuple(logits_tensor.shape)}."
        )

    lambda_value = 0.0 if profile == DEFAULT_CANDIDATE_SCORING_PROFILE else float(
        0.10 if lambda_quality is None else lambda_quality
    )
    zero_score = torch.zeros_like(logits_tensor, dtype=torch.float32)
    diagnostics = _base_diagnostics(
        profile=profile,
        lambda_value=lambda_value,
        mask=mask,
        score=zero_score,
    )
    diagnostics.update(_logit_diagnostics(logits_tensor, logits_tensor, zero_score, mask))
    if profile == DEFAULT_CANDIDATE_SCORING_PROFILE:
        diagnostics.update(
            {
                "candidate_scoring_enabled": False,
                "candidate_scoring_available": "yes",
                "unavailable_reason": "",
                "missing_field_count": 0,
            }
        )
        return CandidateScoringAdapterResult(
            adjusted_logits=logits_tensor.clone(),
            quality_adapter_score=zero_score,
            diagnostics=diagnostics,
        )

    quality_features = dict(candidate_quality_features or {})
    feature_lookup = _canonical_feature_lookup(quality_features)
    if profile in QKV8_LOCAL_PRESSURE_PROFILES:
        return _apply_qkv8_local_pressure_adapter(
            logits_tensor=logits_tensor,
            mask=mask,
            feature_lookup=feature_lookup,
            lambda_value=lambda_value,
            profile=profile,
        )

    required_fields = list(_BASE_REQUIRED_QUALITY_FIELDS)
    if profile == QUALITY_ADAPTER_UNSERVED_PROFILE:
        required_fields.append(_UNSERVED_PRESSURE_FIELD)
    if profile == QUALITY_ADAPTER_TIMELOSS_PROFILE:
        required_fields.append(_SERVED_TIME_LOSS_FIELD)

    missing = [name for name in required_fields if name not in feature_lookup]
    if missing:
        diagnostics.update(
            {
                "candidate_scoring_enabled": True,
                "candidate_scoring_available": "unavailable",
                "unavailable_reason": "missing fields: " + ",".join(missing),
                "missing_field_count": int(len(missing)),
            }
        )
        return CandidateScoringAdapterResult(
            adjusted_logits=logits_tensor.clone(),
            quality_adapter_score=zero_score,
            diagnostics=diagnostics,
        )

    release = _coerce_feature_tensor(
        feature_lookup["candidate_release_potential"],
        like=logits_tensor,
        field_name="candidate_release_potential",
    )
    blockage = _coerce_feature_tensor(
        feature_lookup["candidate_blockage_risk"],
        like=logits_tensor,
        field_name="candidate_blockage_risk",
    )
    coverage = None
    if _OPTIONAL_COVERAGE_FIELD in feature_lookup:
        coverage = _coerce_feature_tensor(
            feature_lookup[_OPTIONAL_COVERAGE_FIELD],
            like=logits_tensor,
            field_name=_OPTIONAL_COVERAGE_FIELD,
        )

    unserved_pressure = torch.zeros_like(logits_tensor, dtype=torch.float32)
    if profile == QUALITY_ADAPTER_UNSERVED_PROFILE:
        unserved_pressure = _coerce_feature_tensor(
            feature_lookup[_UNSERVED_PRESSURE_FIELD],
            like=logits_tensor,
            field_name=_UNSERVED_PRESSURE_FIELD,
        )

    time_loss_burden = torch.zeros_like(logits_tensor, dtype=torch.float32)
    if profile == QUALITY_ADAPTER_TIMELOSS_PROFILE:
        time_loss_burden = _coerce_feature_tensor(
            feature_lookup[_SERVED_TIME_LOSS_FIELD],
            like=logits_tensor,
            field_name=_SERVED_TIME_LOSS_FIELD,
        )

    finite_fields = torch.isfinite(release) & torch.isfinite(blockage)
    if coverage is not None:
        finite_fields = finite_fields & torch.isfinite(coverage)
    if profile == QUALITY_ADAPTER_UNSERVED_PROFILE:
        finite_fields = finite_fields & torch.isfinite(unserved_pressure)
    if profile == QUALITY_ADAPTER_TIMELOSS_PROFILE:
        finite_fields = finite_fields & torch.isfinite(time_loss_burden)

    invalid_quality_count = int((mask & ~finite_fields).sum().detach().cpu().item())
    if invalid_quality_count > 0:
        diagnostics.update(
            {
                "candidate_scoring_enabled": True,
                "candidate_scoring_available": "unavailable",
                "unavailable_reason": f"non-finite quality fields: {invalid_quality_count}",
                "quality_field_nonfinite_count": invalid_quality_count,
                "missing_field_count": 0,
            }
        )
        return CandidateScoringAdapterResult(
            adjusted_logits=logits_tensor.clone(),
            quality_adapter_score=zero_score,
            diagnostics=diagnostics,
        )

    release = torch.clamp(torch.nan_to_num(release, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    blockage = torch.clamp(torch.nan_to_num(blockage, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    unserved_pressure = torch.clamp(
        torch.nan_to_num(unserved_pressure, nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    time_loss_burden = torch.clamp(
        torch.nan_to_num(time_loss_burden, nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    valid_mask = mask & finite_fields

    if profile == QUALITY_ADAPTER_V1_PROFILE:
        release_relative = _relative_normalize_valid(release, valid_mask)
        blockage_relative = _relative_normalize_valid(blockage, valid_mask)
        effective_release = release_relative * (1.0 - blockage_relative)
        quality_raw = effective_release - 0.5 * blockage_relative
        score = torch.tanh(quality_raw)
        if coverage is not None:
            coverage_clamped = torch.clamp(
                torch.nan_to_num(coverage, nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            score = coverage_clamped * score
        else:
            coverage_clamped = torch.ones_like(release, dtype=torch.float32)
        release_diag = release_relative
        blockage_diag = blockage_relative
    else:
        coverage_clamped = (
            torch.clamp(torch.nan_to_num(coverage, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            if coverage is not None
            else torch.ones_like(release, dtype=torch.float32)
        )
        effective_release = release * (1.0 - blockage)
        quality_raw = effective_release - blockage
        if profile == QUALITY_ADAPTER_UNSERVED_PROFILE:
            quality_raw = quality_raw - unserved_pressure
        elif profile == QUALITY_ADAPTER_TIMELOSS_PROFILE:
            quality_raw = effective_release + time_loss_burden - blockage
        score = torch.tanh(quality_raw)
        release_diag = release
        blockage_diag = blockage

    score = torch.where(valid_mask, score, torch.zeros_like(score))
    score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=-1.0)
    score = torch.clamp(score, -1.0, 1.0)

    adjusted_logits = logits_tensor + (float(lambda_value) * score).to(dtype=logits_tensor.dtype)
    diagnostics = _base_diagnostics(
        profile=profile,
        lambda_value=lambda_value,
        mask=mask,
        score=score,
    )
    missing_downstream_count = int((valid_mask & (coverage_clamped <= _EPSILON)).sum().detach().cpu().item())
    diagnostics.update(
        {
            "candidate_scoring_enabled": True,
            "candidate_scoring_available": "yes",
            "unavailable_reason": "",
            "missing_field_count": 0,
            "quality_field_nonfinite_count": 0,
            "missing_downstream_relation_count": missing_downstream_count,
            "release_relative_min": _masked_min(release_diag, valid_mask),
            "release_relative_max": _masked_max(release_diag, valid_mask),
            "blockage_relative_min": _masked_min(blockage_diag, valid_mask),
            "blockage_relative_max": _masked_max(blockage_diag, valid_mask),
            "effective_release_mean": _masked_mean(effective_release, valid_mask),
            "candidate_unserved_pressure_mean": _masked_mean(unserved_pressure, valid_mask),
            "candidate_served_time_loss_burden_mean": _masked_mean(time_loss_burden, valid_mask),
            "adapter_delta_abs_max": float(abs(float(lambda_value)) * max(abs(diagnostics["quality_score_min"]), abs(diagnostics["quality_score_max"]))),
        }
    )
    diagnostics.update(_logit_diagnostics(logits_tensor, adjusted_logits, score, mask))
    diagnostics.update(
        _selection_diagnostics(
            base_logits=logits_tensor,
            adjusted_logits=adjusted_logits,
            mask=mask,
            blockage=blockage,
            effective_release=effective_release,
            unserved_pressure=unserved_pressure,
            time_loss_burden=time_loss_burden,
        )
    )
    return CandidateScoringAdapterResult(
        adjusted_logits=adjusted_logits,
        quality_adapter_score=score,
        diagnostics=diagnostics,
    )


def qkv8_local_pressure_required_fields() -> tuple[str, ...]:
    return tuple(_QKV8_LOCAL_PRESSURE_FIELDS)


def _apply_qkv8_local_pressure_adapter(
    *,
    logits_tensor: torch.Tensor,
    mask: torch.Tensor,
    feature_lookup: Mapping[str, Any],
    lambda_value: float,
    profile: str,
) -> CandidateScoringAdapterResult:
    missing = [name for name in _QKV8_LOCAL_PRESSURE_FIELDS if name not in feature_lookup]
    zero_score = torch.zeros_like(logits_tensor, dtype=torch.float32)
    if missing:
        diagnostics = _base_diagnostics(
            profile=profile,
            lambda_value=lambda_value,
            mask=mask,
            score=zero_score,
        )
        diagnostics.update(
            {
                "candidate_scoring_enabled": True,
                "candidate_scoring_available": "unavailable",
                "unavailable_reason": "missing fields: " + ",".join(missing),
                "missing_field_count": int(len(missing)),
            }
        )
        diagnostics.update(_logit_diagnostics(logits_tensor, logits_tensor, zero_score, mask))
        return CandidateScoringAdapterResult(
            adjusted_logits=logits_tensor.clone(),
            quality_adapter_score=zero_score,
            diagnostics=diagnostics,
        )

    fields = {
        name: torch.clamp(
            torch.nan_to_num(
                _coerce_feature_tensor(feature_lookup[name], like=logits_tensor, field_name=name),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        )
        for name in _QKV8_LOCAL_PRESSURE_FIELDS
    }
    finite_fields = mask.clone()
    for tensor in fields.values():
        finite_fields = finite_fields & torch.isfinite(tensor)
    invalid_quality_count = int((mask & ~finite_fields).sum().detach().cpu().item())
    if invalid_quality_count > 0:
        diagnostics = _base_diagnostics(
            profile=profile,
            lambda_value=lambda_value,
            mask=mask,
            score=zero_score,
        )
        diagnostics.update(
            {
                "candidate_scoring_enabled": True,
                "candidate_scoring_available": "unavailable",
                "unavailable_reason": f"non-finite qkv8 local pressure fields: {invalid_quality_count}",
                "quality_field_nonfinite_count": invalid_quality_count,
                "missing_field_count": 0,
            }
        )
        diagnostics.update(_logit_diagnostics(logits_tensor, logits_tensor, zero_score, mask))
        return CandidateScoringAdapterResult(
            adjusted_logits=logits_tensor.clone(),
            quality_adapter_score=zero_score,
            diagnostics=diagnostics,
        )

    served_pressure = 0.5 * (fields["q_served_queue_share"] + fields["q_served_wait_share"])
    unserved_pressure = 0.5 * (fields["q_unserved_queue_share"] + fields["q_unserved_wait_share"])
    switch_gain_centered = (fields["q_switch_pressure_gain_01"] - 0.5) * 2.0
    current_phase = fields["q_is_current_phase"]
    serves_top = fields["q_serves_top_pressure_movement"]
    stay_unserved_penalty = current_phase * unserved_pressure
    if profile == QKV8_LOCAL_PRESSURE_V1_1_PROFILE:
        raw_score = (
            1.35 * served_pressure
            - 1.05 * unserved_pressure
            + 0.55 * switch_gain_centered
            + 0.20 * serves_top
            - 0.35 * current_phase
            - 1.15 * stay_unserved_penalty
        )
    else:
        raw_score = (
            1.25 * served_pressure
            - 0.75 * unserved_pressure
            + 0.55 * switch_gain_centered
            + 0.20 * serves_top
            - 0.70 * current_phase
        )
    score = torch.tanh(raw_score)
    score = torch.where(mask & finite_fields, score, torch.zeros_like(score))
    score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=-1.0)
    score = torch.clamp(score, -1.0, 1.0)
    adjusted_logits = logits_tensor + (float(lambda_value) * score).to(dtype=logits_tensor.dtype)
    diagnostics = _base_diagnostics(
        profile=profile,
        lambda_value=lambda_value,
        mask=mask,
        score=score,
    )
    diagnostics.update(
        {
            "candidate_scoring_enabled": True,
            "candidate_scoring_available": "yes",
            "unavailable_reason": "",
            "missing_field_count": 0,
            "quality_field_nonfinite_count": 0,
            "qkv8_served_pressure_mean": _masked_mean(served_pressure, mask),
            "qkv8_unserved_pressure_mean": _masked_mean(unserved_pressure, mask),
            "qkv8_current_phase_mean": _masked_mean(current_phase, mask),
            "qkv8_switch_gain_centered_mean": _masked_mean(switch_gain_centered, mask),
            "qkv8_stay_unserved_penalty_mean": _masked_mean(stay_unserved_penalty, mask),
            "qkv8_local_pressure_formula": str(profile),
            "adapter_delta_abs_max": float(abs(float(lambda_value)) * max(abs(_masked_min(score, mask)), abs(_masked_max(score, mask)))),
        }
    )
    diagnostics.update(_logit_diagnostics(logits_tensor, adjusted_logits, score, mask))
    diagnostics.update(
        _qkv8_selection_diagnostics(
            base_logits=logits_tensor,
            adjusted_logits=adjusted_logits,
            mask=mask,
            current_phase=current_phase,
            served_pressure=served_pressure,
            unserved_pressure=unserved_pressure,
            switch_gain=fields["q_switch_pressure_gain_01"],
        )
    )
    return CandidateScoringAdapterResult(
        adjusted_logits=adjusted_logits,
        quality_adapter_score=score,
        diagnostics=diagnostics,
    )


def _qkv8_selection_diagnostics(
    *,
    base_logits: torch.Tensor,
    adjusted_logits: torch.Tensor,
    mask: torch.Tensor,
    current_phase: torch.Tensor,
    served_pressure: torch.Tensor,
    unserved_pressure: torch.Tensor,
    switch_gain: torch.Tensor,
) -> dict[str, Any]:
    changed = []
    selected_current = []
    selected_served = []
    selected_unserved = []
    selected_switch_gain = []
    for row_index in range(int(mask.shape[0])):
        row_mask = mask[row_index]
        if not bool(row_mask.any().item()):
            continue
        base_idx = int(torch.argmax(base_logits[row_index].masked_fill(~row_mask, -1.0e9)).detach().cpu().item())
        adjusted_idx = int(torch.argmax(adjusted_logits[row_index].masked_fill(~row_mask, -1.0e9)).detach().cpu().item())
        changed.append(1.0 if base_idx != adjusted_idx else 0.0)
        selected_current.append(float(current_phase[row_index, adjusted_idx].detach().cpu().item()))
        selected_served.append(float(served_pressure[row_index, adjusted_idx].detach().cpu().item()))
        selected_unserved.append(float(unserved_pressure[row_index, adjusted_idx].detach().cpu().item()))
        selected_switch_gain.append(float(switch_gain[row_index, adjusted_idx].detach().cpu().item()))
    return {
        "ranking_changed_rate": _mean(selected=changed),
        "adapter_selected_current_phase_mean": _mean(selected=selected_current),
        "adapter_selected_served_pressure_mean": _mean(selected=selected_served),
        "adapter_selected_unserved_pressure_mean": _mean(selected=selected_unserved),
        "adapter_selected_switch_pressure_gain_mean": _mean(selected=selected_switch_gain),
    }


def _canonical_feature_lookup(features: Mapping[str, Any]) -> dict[str, Any]:
    lookup = {str(name): value for name, value in dict(features or {}).items()}
    for alias in _SERVED_TIME_LOSS_ALIASES:
        if alias in lookup:
            lookup[_SERVED_TIME_LOSS_FIELD] = lookup[alias]
            break
    for alias in _UNSERVED_PRESSURE_ALIASES:
        if alias in lookup:
            lookup[_UNSERVED_PRESSURE_FIELD] = lookup[alias]
            break
    if _UNSERVED_PRESSURE_FIELD not in lookup:
        queue = lookup.get("candidate_unserved_queue_share")
        wait = lookup.get("candidate_unserved_wait_share")
        if queue is not None and wait is not None:
            lookup[_UNSERVED_PRESSURE_FIELD] = (
                torch.as_tensor(queue, dtype=torch.float32)
                + torch.as_tensor(wait, dtype=torch.float32)
            ) * 0.5
    return lookup


def _coerce_feature_tensor(value: Any, *, like: torch.Tensor, field_name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32, device=like.device)
    if tuple(tensor.shape) != tuple(like.shape):
        raise ValueError(
            f"{field_name} must have shape {tuple(like.shape)}, got {tuple(tensor.shape)}."
        )
    return tensor


def _relative_normalize_valid(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(values, dtype=torch.float32)
    for row_index in range(int(values.shape[0])):
        row_mask = valid_mask[row_index]
        if not bool(row_mask.any().item()):
            continue
        row_values = values[row_index]
        valid_values = row_values[row_mask]
        row_min = torch.min(valid_values)
        row_max = torch.max(valid_values)
        denom = row_max - row_min
        if float(denom.detach().cpu().item()) <= _EPSILON:
            normalized = torch.zeros_like(valid_values, dtype=torch.float32)
        else:
            normalized = (valid_values - row_min) / torch.clamp(denom, min=_EPSILON)
        result[row_index, row_mask] = normalized
    return result


def _base_diagnostics(
    *,
    profile: str,
    lambda_value: float,
    mask: torch.Tensor,
    score: torch.Tensor,
) -> dict[str, Any]:
    valid_count = int(mask.sum().detach().cpu().item())
    invalid_count = int((~mask).sum().detach().cpu().item())
    finite_count = int(torch.isfinite(score).sum().detach().cpu().item())
    return {
        "candidate_scoring_profile": str(profile),
        "lambda_quality": float(lambda_value),
        "valid_candidate_count": valid_count,
        "invalid_candidate_count": invalid_count,
        "missing_field_count": 0,
        "missing_downstream_relation_count": 0,
        "quality_field_nonfinite_count": 0,
        "quality_score_min": _masked_min(score, mask),
        "quality_score_max": _masked_max(score, mask),
        "quality_score_mean": _masked_mean(score, mask),
        "quality_score_nonzero_count": int((mask & (torch.abs(score) > _EPSILON)).sum().detach().cpu().item()),
        "quality_score_finite_count": finite_count,
    }


def _logit_diagnostics(
    base_logits: torch.Tensor,
    final_logits: torch.Tensor,
    score: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, Any]:
    return {
        "base_logit": _masked_mean(base_logits, mask),
        "base_logit_mean": _masked_mean(base_logits, mask),
        "quality_score": _masked_mean(score, mask),
        "final_logit": _masked_mean(final_logits, mask),
        "final_logit_mean": _masked_mean(final_logits, mask),
    }


def _selection_diagnostics(
    *,
    base_logits: torch.Tensor,
    adjusted_logits: torch.Tensor,
    mask: torch.Tensor,
    blockage: torch.Tensor,
    effective_release: torch.Tensor,
    unserved_pressure: torch.Tensor,
    time_loss_burden: torch.Tensor,
) -> dict[str, Any]:
    selected_blockage = []
    selected_effective = []
    selected_unserved = []
    selected_time_loss = []
    changed = []
    for row_index in range(int(mask.shape[0])):
        row_mask = mask[row_index]
        if not bool(row_mask.any().item()):
            continue
        base_idx = int(torch.argmax(base_logits[row_index].masked_fill(~row_mask, -1.0e9)).detach().cpu().item())
        adjusted_idx = int(torch.argmax(adjusted_logits[row_index].masked_fill(~row_mask, -1.0e9)).detach().cpu().item())
        changed.append(1.0 if base_idx != adjusted_idx else 0.0)
        selected_blockage.append(float(blockage[row_index, adjusted_idx].detach().cpu().item()))
        selected_effective.append(float(effective_release[row_index, adjusted_idx].detach().cpu().item()))
        selected_unserved.append(float(unserved_pressure[row_index, adjusted_idx].detach().cpu().item()))
        selected_time_loss.append(float(time_loss_burden[row_index, adjusted_idx].detach().cpu().item()))
    return {
        "ranking_changed_rate": _mean(selected=changed),
        "adapter_selected_blockage_risk": _mean(selected=selected_blockage),
        "adapter_selected_effective_release": _mean(selected=selected_effective),
        "adapter_selected_unserved_pressure": _mean(selected=selected_unserved),
        "adapter_selected_time_loss_burden": _mean(selected=selected_time_loss),
    }


def _first_schema_index(
    schema_index: Mapping[str, int],
    aliases: tuple[str, ...],
) -> tuple[str | None, int | None]:
    for alias in aliases:
        if alias in schema_index:
            return alias, int(schema_index[alias])
    return None, None


def _extract_schema_value(
    features: list[Any],
    candidate_index: int,
    field_index: int,
) -> tuple[Any, bool]:
    if candidate_index >= len(features):
        return 0.0, False
    row = list(features[candidate_index] or [])
    if field_index >= len(row):
        return 0.0, False
    return row[field_index], True


def _masked_values(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if tuple(values.shape) != tuple(mask.shape):
        raise ValueError("values and mask shapes must match.")
    selected = values.detach().float()[mask]
    if selected.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32, device=values.device)
    return selected


def _masked_min(values: torch.Tensor, mask: torch.Tensor) -> float:
    selected = _masked_values(values, mask)
    return float(torch.min(selected).detach().cpu().item()) if selected.numel() else 0.0


def _masked_max(values: torch.Tensor, mask: torch.Tensor) -> float:
    selected = _masked_values(values, mask)
    return float(torch.max(selected).detach().cpu().item()) if selected.numel() else 0.0


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
    selected = _masked_values(values, mask)
    return float(torch.mean(selected).detach().cpu().item()) if selected.numel() else 0.0


def _mean(*, selected: list[float]) -> float:
    values = [float(value) for value in list(selected or []) if math.isfinite(float(value))]
    return float(sum(values) / len(values)) if values else 0.0


def _finite_unit_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    if number < 0.0:
        return 0.0
    return 1.0 if number > 1.0 else float(number)


# ===== original module: critic_candidate_context.py =====
import math
from typing import Any

import torch


UNICOMM_CONTEXT_FIELD_NAMES = (
    "unicomm_in_arrival_mean",
    "unicomm_in_arrival_max",
    "unicomm_in_wait_mean",
    "unicomm_in_timeloss_mean",
    "unicomm_in_release_capacity_mean",
    "unicomm_in_blocked_risk_mean",
    "unicomm_in_message_count_norm",
    "unicomm_in_coverage",
)


CRITIC_CONTEXT_MODE_STATE_ONLY = "state_only"
CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY = "candidate_set_summary"
CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_RAW = "candidate_set_summary_raw"
CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_BOUNDED = "candidate_set_summary_bounded"
CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL = "candidate_set_summary_structural"
CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT = "selected_candidate_context"
CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1 = "neighbor_global_summary_v1"
CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48 = "neighbor_global_summary_v48"
CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1 = "unicomm_predicted_arrival_v1"
CRITIC_CONTEXT_MODES = (
    CRITIC_CONTEXT_MODE_STATE_ONLY,
    CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY,
    CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_RAW,
    CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_BOUNDED,
    CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL,
    CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT,
    CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1,
    CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48,
    CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1,
)
DEFAULT_CRITIC_CONTEXT_MODE = CRITIC_CONTEXT_MODE_STATE_ONLY

_COMPACT_CONTEXT_DIM = 7
_STRUCTURAL_CONTEXT_DIM = 6
_NEIGHBOR_GLOBAL_SUMMARY_QUEUE_REFERENCE = 20.0
_NEIGHBOR_GLOBAL_SUMMARY_WAIT_REFERENCE = 300.0
_RAW_FIELD_NAMES = (
    "candidate_count",
    "valid_count",
    "candidate_feature_mean",
    "candidate_feature_max",
    "candidate_feature_std",
    "top2_logit_margin",
    "valid_ratio",
)
_STRUCTURAL_FIELD_NAMES = (
    "candidate_count",
    "valid_count",
    "candidate_feature_mean",
    "candidate_feature_max",
    "candidate_feature_std",
    "valid_ratio",
)
_POLICY_DERIVED_FIELDS = ("top2_logit_margin",)
_STATIC_CANDIDATE_FIELDS = (
    "candidate_count",
    "valid_count",
    "candidate_feature_mean",
    "candidate_feature_max",
    "candidate_feature_std",
    "valid_ratio",
)
_NEIGHBOR_GLOBAL_SUMMARY_FIELD_NAMES = (
    "neighbor_queue_mean",
    "neighbor_queue_max",
    "neighbor_wait_mean",
    "neighbor_wait_max",
    "neighbor_highq_frac",
    "neighbor_pressure_mean",
    "neighbor_pressure_max",
    "neighbor_downstream_blocked_mean",
    "neighbor_downstream_available_min",
    "global_queue_mean",
    "global_wait_mean",
    "global_highq_frac",
)
_NEIGHBOR_GLOBAL_SUMMARY_CONTEXT_DIM = len(_NEIGHBOR_GLOBAL_SUMMARY_FIELD_NAMES)
_NEIGHBOR_GLOBAL_SUMMARY_V48_FIELD_NAMES = (
    "local_queue_norm",
    "local_wait_norm",
    "neighbor_queue_max",
    "neighbor_wait_max",
    "neighbor_highq_frac",
    "downstream_blocked_mean",
    "downstream_available_min",
    "global_queue_mean",
    "global_highq_frac",
)
_NEIGHBOR_GLOBAL_SUMMARY_V48_CONTEXT_DIM = len(_NEIGHBOR_GLOBAL_SUMMARY_V48_FIELD_NAMES)


def normalize_critic_context_mode(mode: str | None) -> str:
    normalized = str(mode or DEFAULT_CRITIC_CONTEXT_MODE).strip().lower()
    if normalized not in CRITIC_CONTEXT_MODES:
        supported = ", ".join(CRITIC_CONTEXT_MODES)
        raise ValueError(f"Unsupported critic_context_mode={mode!r}. Supported: {supported}.")
    return normalized


def critic_context_dim_for_mode(mode: str | None) -> int:
    normalized = normalize_critic_context_mode(mode)
    if normalized == CRITIC_CONTEXT_MODE_STATE_ONLY:
        return 0
    if normalized == CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1:
        return _NEIGHBOR_GLOBAL_SUMMARY_CONTEXT_DIM
    if normalized == CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48:
        return _NEIGHBOR_GLOBAL_SUMMARY_V48_CONTEXT_DIM
    if normalized == CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1:
        return len(UNICOMM_CONTEXT_FIELD_NAMES)
    if normalized == CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL:
        return _STRUCTURAL_CONTEXT_DIM
    return _COMPACT_CONTEXT_DIM


def critic_context_field_names_for_mode(mode: str | None) -> tuple[str, ...]:
    normalized = normalize_critic_context_mode(mode)
    if normalized == CRITIC_CONTEXT_MODE_STATE_ONLY:
        return ()
    if normalized == CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1:
        return _NEIGHBOR_GLOBAL_SUMMARY_FIELD_NAMES
    if normalized == CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48:
        return _NEIGHBOR_GLOBAL_SUMMARY_V48_FIELD_NAMES
    if normalized == CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1:
        return tuple(UNICOMM_CONTEXT_FIELD_NAMES)
    if normalized == CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL:
        return _STRUCTURAL_FIELD_NAMES
    return _RAW_FIELD_NAMES


def build_critic_candidate_context(
    *,
    mode: str | None,
    cand_feat: torch.Tensor,
    cand_mask: torch.Tensor,
    candidate_logits: torch.Tensor | None = None,
    selected_action_idx: torch.Tensor | None = None,
    executed_action_idx: torch.Tensor | None = None,
    candidate_context_margin_reference: float | None = None,
    neighbor_global_context: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    normalized = normalize_critic_context_mode(mode)
    features = cand_feat.float()
    mask = cand_mask.to(device=features.device, dtype=torch.bool)
    if features.dim() != 3:
        raise ValueError(f"cand_feat must have shape [N, K, Fp], got {tuple(features.shape)}.")
    if mask.shape != features.shape[:2]:
        raise ValueError(f"cand_mask must have shape [N, K], got {tuple(mask.shape)}.")
    if normalized == CRITIC_CONTEXT_MODE_STATE_ONLY:
        context = features.new_zeros((features.shape[0], 0))
        return context, _diagnostics(normalized, context, missing_count=0)
    if normalized in (
        CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1,
        CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48,
    ):
        context, missing_count = _neighbor_global_summary_context(
            neighbor_global_context=neighbor_global_context,
            features=features,
            mode=normalized,
        )
        diagnostics = _diagnostics(normalized, context, missing_count=missing_count)
        diagnostics.update(
            _neighbor_global_summary_diagnostics(
                context,
                missing_count=missing_count,
                provided=neighbor_global_context is not None,
                mode=normalized,
            )
        )
        return context, diagnostics
    if normalized == CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1:
        context, missing_count = _provided_fixed_dim_context(
            context_tensor=neighbor_global_context,
            features=features,
            mode=normalized,
            context_name="unicomm_context",
        )
        diagnostics = _diagnostics(normalized, context, missing_count=missing_count)
        stats = _tensor_scale_stats(context)
        diagnostics.update({
            "unicomm_context_provided": neighbor_global_context is not None,
            "unicomm_context_missing_count": int(missing_count),
            "unicomm_context_dim": int(context.shape[1]) if context.dim() == 2 else 0,
            "unicomm_context_field_names": ",".join(critic_context_field_names_for_mode(normalized)),
            "unicomm_context_mean": stats["mean"],
            "unicomm_context_std": stats["std"],
            "unicomm_context_zero_ratio": stats["zero_ratio"],
        })
        return context, diagnostics
    if normalized in (
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY,
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_RAW,
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_BOUNDED,
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL,
    ):
        context = _candidate_set_summary_context(
            normalized,
            features,
            mask,
            candidate_logits,
            candidate_context_margin_reference=candidate_context_margin_reference,
        )
        return context, _diagnostics(
            normalized,
            context,
            missing_count=0,
            candidate_context_margin_reference=candidate_context_margin_reference,
        )
    context, missing_count = _selected_candidate_context(
        features=features,
        mask=mask,
        candidate_logits=candidate_logits,
        selected_action_idx=selected_action_idx,
        executed_action_idx=executed_action_idx,
    )
    return context, _diagnostics(normalized, context, missing_count=missing_count)


def build_neighbor_global_summary_context(
    *,
    observations: list[dict[str, Any]],
    mode: str | None = CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1,
    tls_ids: list[str] | None = None,
    pressure_by_tls: dict[str, Any] | None = None,
    high_queue_threshold: float = 3.0,
    queue_reference: float = _NEIGHBOR_GLOBAL_SUMMARY_QUEUE_REFERENCE,
    wait_reference: float = _NEIGHBOR_GLOBAL_SUMMARY_WAIT_REFERENCE,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    normalized_mode = normalize_critic_context_mode(mode)
    if normalized_mode not in (CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1, CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48):
        raise ValueError(f"Unsupported neighbor/global summary mode={mode!r}.")
    context_field_names = critic_context_field_names_for_mode(normalized_mode)
    context_dim = critic_context_dim_for_mode(normalized_mode)
    resolved_ids = [str(value) for value in (tls_ids or []) if str(value)]
    rows_by_tls = {str(row.get("tls_id", "")): dict(row) for row in list(observations or [])}
    if not resolved_ids:
        resolved_ids = [tls_id for tls_id in rows_by_tls if tls_id]
    raw_stats = []
    pressure_payload = dict(pressure_by_tls or {})
    for tls_id in resolved_ids:
        observation = rows_by_tls.get(str(tls_id), {})
        queue_raw = _sum_numeric(
            observation.get("movement_halt_totals")
            or observation.get("movement_queue_length_totals")
            or observation.get("movement_vehicle_totals")
            or []
        )
        wait_raw = _sum_numeric(observation.get("movement_wait_totals") or [])
        blocked = _mean_numeric(
            observation.get("movement_downstream_blockage_values")
            or observation.get("movement_downstream_blocked_release_risk_values")
            or []
        )
        pressure = _pressure_value_for_tls(str(tls_id), pressure_payload)
        raw_stats.append(
            {
                "tls_id": str(tls_id),
                "queue_raw": queue_raw,
                "queue": _bounded_log_load(queue_raw, queue_reference),
                "wait": _bounded_log_load(wait_raw, wait_reference),
                "highq": 1.0 if queue_raw >= float(high_queue_threshold) else 0.0,
                "pressure": _bounded_unit(pressure),
                "blocked": _bounded_unit(blocked),
                "available": _bounded_unit(1.0 - _bounded_unit(blocked)),
            }
        )

    context_rows: list[list[float]] = []
    neighbor_counts: list[int] = []
    for row in raw_stats:
        neighbors = [item for item in raw_stats if item["tls_id"] != row["tls_id"]]
        neighbor_counts.append(len(neighbors))
        source = neighbors if neighbors else []
        if normalized_mode == CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48:
            downstream_source = neighbors if neighbors else [row]
            context_rows.append([float(row["queue"]), float(row["wait"]), _max_field(downstream_source, "queue"), _max_field(downstream_source, "wait"), _mean_field(downstream_source, "highq"), _mean_field(downstream_source, "blocked"), _min_field(downstream_source, "available"), _mean_field(raw_stats, "queue"), _mean_field(raw_stats, "highq")])
        else:
            context_rows.append([_mean_field(source, "queue"), _max_field(source, "queue"), _mean_field(source, "wait"), _max_field(source, "wait"), _mean_field(source, "highq"), _mean_field(source, "pressure"), _max_field(source, "pressure"), _mean_field(source, "blocked"), _min_field(source, "available"), _mean_field(raw_stats, "queue"), _mean_field(raw_stats, "wait"), _mean_field(raw_stats, "highq")])
    if not context_rows:
        context = torch.zeros((0, context_dim), dtype=torch.float32, device=device)
    else:
        context = torch.tensor(context_rows, dtype=torch.float32, device=device)
    diagnostics = {
        "neighbor_global_summary_enabled": "yes",
        "neighbor_global_summary_mode": normalized_mode,
        "neighbor_global_summary_field_names": ",".join(context_field_names),
        "neighbor_global_summary_dim": int(context_dim),
        "neighbor_global_summary_tls_count": int(len(raw_stats)),
        "neighbor_global_summary_neighbor_count_mean": _mean_plain(neighbor_counts),
        "neighbor_global_summary_high_queue_threshold": float(high_queue_threshold),
        "neighbor_global_summary_queue_reference": float(queue_reference),
        "neighbor_global_summary_wait_reference": float(wait_reference),
    }
    diagnostics.update(_neighbor_global_summary_diagnostics(context, missing_count=0, provided=True, mode=normalized_mode))
    return context, diagnostics


def _neighbor_global_summary_context(
    *,
    neighbor_global_context: torch.Tensor | None,
    features: torch.Tensor,
    mode: str = CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1,
) -> tuple[torch.Tensor, int]:
    n = int(features.shape[0])
    normalized_mode = normalize_critic_context_mode(mode)
    context_dim = critic_context_dim_for_mode(normalized_mode)
    if neighbor_global_context is None:
        return features.new_zeros((n, context_dim)), n
    context = torch.as_tensor(neighbor_global_context, device=features.device, dtype=torch.float32)
    if context.dim() != 2 or context.shape != (n, context_dim):
        raise ValueError(
            "neighbor_global_context must have shape "
            f"[N, {context_dim}], got {tuple(context.shape)} for N={n}."
        )
    if not torch.isfinite(context).all():
        raise ValueError("neighbor_global_context contains NaN or inf values.")
    return context, 0


def _provided_fixed_dim_context(
    *,
    context_tensor: torch.Tensor | None,
    features: torch.Tensor,
    mode: str,
    context_name: str,
) -> tuple[torch.Tensor, int]:
    n = int(features.shape[0])
    context_dim = critic_context_dim_for_mode(mode)
    if context_tensor is None:
        return features.new_zeros((n, context_dim)), n
    context = torch.as_tensor(context_tensor, device=features.device, dtype=torch.float32)
    if context.dim() != 2 or context.shape != (n, context_dim):
        raise ValueError(
            f"{context_name} must have shape [N, {context_dim}], "
            f"got {tuple(context.shape)} for N={n}."
        )
    if not torch.isfinite(context).all():
        raise ValueError(f"{context_name} contains NaN or inf values.")
    return context, 0


def _neighbor_global_summary_diagnostics(
    context: torch.Tensor,
    *,
    missing_count: int,
    provided: bool,
    mode: str = CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1,
) -> dict[str, Any]:
    stats = _tensor_scale_stats(context)
    normalized_mode = normalize_critic_context_mode(mode)
    field_names = critic_context_field_names_for_mode(normalized_mode)
    return {
        "neighbor_global_summary_enabled": "yes",
        "neighbor_global_summary_mode": normalized_mode,
        "neighbor_global_summary_provided": "yes" if provided else "no",
        "neighbor_global_summary_missing_count": int(missing_count),
        "neighbor_global_summary_dim": int(context.shape[1]) if context.dim() == 2 else 0,
        "neighbor_global_summary_field_names": ",".join(field_names),
        "neighbor_global_summary_mean": stats["mean"],
        "neighbor_global_summary_std": stats["std"],
        "neighbor_global_summary_min": stats["min"],
        "neighbor_global_summary_max": stats["max"],
        "neighbor_global_summary_l1_norm_mean": stats["l1_norm_mean"],
        "neighbor_global_summary_l2_norm_mean": stats["l2_norm_mean"],
        "neighbor_global_summary_absmax": stats["absmax"],
        "neighbor_global_summary_nan_count": stats["nan_count"],
        "neighbor_global_summary_inf_count": stats["inf_count"],
        "neighbor_global_summary_zero_ratio": stats["zero_ratio"],
    }


def _sum_numeric(values: Any) -> float:
    return float(sum(_numeric_list(values)))


def _mean_numeric(values: Any) -> float:
    numbers = _numeric_list(values)
    return float(sum(numbers) / len(numbers)) if numbers else 0.0


def _numeric_list(values: Any) -> list[float]:
    if values is None:
        return []
    if isinstance(values, torch.Tensor):
        raw_values = values.detach().cpu().reshape(-1).tolist()
    elif isinstance(values, (list, tuple)):
        raw_values = list(values)
    else:
        raw_values = [values]
    numbers: list[float] = []
    for value in raw_values:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed):
            numbers.append(parsed)
    return numbers


def _pressure_value_for_tls(tls_id: str, pressure_by_tls: dict[str, Any]) -> float:
    payload = dict(pressure_by_tls.get(str(tls_id), {}) or {})
    for key in ("normalized_pressure", "pressure", "raw_pressure"):
        if key in payload:
            try:
                value = float(payload.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value if key != "raw_pressure" else _bounded_log_load(value, _NEIGHBOR_GLOBAL_SUMMARY_QUEUE_REFERENCE)
    return 0.0


def _bounded_log_load(value: float, reference: float) -> float:
    ref = max(float(reference), 1.0e-6)
    parsed = max(float(value), 0.0)
    return _bounded_unit(math.log1p(parsed) / math.log1p(ref))


def _bounded_unit(value: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.0
    if not math.isfinite(parsed):
        parsed = 0.0
    return float(min(1.0, max(0.0, parsed)))


def _mean_field(rows: list[dict[str, float]], field_name: str) -> float:
    return _mean_plain([float(row.get(field_name, 0.0)) for row in rows])


def _mean_plain(values: Any) -> float:
    numbers = _numeric_list(values)
    return float(sum(numbers) / len(numbers)) if numbers else 0.0


def _max_field(rows: list[dict[str, float]], field_name: str) -> float:
    values = [float(row.get(field_name, 0.0)) for row in rows]
    return float(max(values)) if values else 0.0


def _min_field(rows: list[dict[str, float]], field_name: str) -> float:
    values = [float(row.get(field_name, 0.0)) for row in rows]
    return float(min(values)) if values else 0.0


def _candidate_set_summary_context(
    mode: str,
    cand_feat: torch.Tensor,
    cand_mask: torch.Tensor,
    candidate_logits: torch.Tensor | None,
    *,
    candidate_context_margin_reference: float | None = None,
) -> torch.Tensor:
    valid_count = cand_mask.sum(dim=1).to(dtype=cand_feat.dtype)
    candidate_count = torch.full_like(valid_count, float(cand_feat.shape[1]))
    valid_ratio = valid_count / candidate_count.clamp_min(1.0)
    weights = cand_mask.to(dtype=cand_feat.dtype).unsqueeze(-1)
    valid_features = cand_feat * weights
    denom = valid_count.clamp_min(1.0).unsqueeze(-1)
    per_feature_mean = valid_features.sum(dim=1) / denom
    feature_mean = per_feature_mean.mean(dim=1)
    masked_max = cand_feat.masked_fill(~cand_mask.unsqueeze(-1), 0.0)
    feature_max = masked_max.amax(dim=(1, 2))
    centered = (cand_feat - per_feature_mean.unsqueeze(1)) * weights
    feature_std = torch.sqrt((centered.square().sum(dim=(1, 2)) / (valid_count * cand_feat.shape[2]).clamp_min(1.0)).clamp_min(0.0))
    top2_margin = _top2_logit_margin(candidate_logits, cand_mask, cand_feat.device, cand_feat.dtype)
    if mode in (
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_BOUNDED,
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL,
    ):
        candidate_count_out = candidate_count / float(max(1, int(cand_feat.shape[1])))
        valid_count_out = valid_count / float(max(1, int(cand_feat.shape[1])))
        top2_margin = _bounded_log_margin(
            top2_margin,
            reference=candidate_context_margin_reference,
        )
    else:
        candidate_count_out = candidate_count
        valid_count_out = valid_count
    if mode == CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL:
        return torch.stack(
            [
                candidate_count_out,
                valid_count_out,
                feature_mean,
                feature_max,
                feature_std,
                valid_ratio,
            ],
            dim=1,
        )
    return torch.stack(
        [
            candidate_count_out,
            valid_count_out,
            feature_mean,
            feature_max,
            feature_std,
            top2_margin,
            valid_ratio,
        ],
        dim=1,
    )


def _selected_candidate_context(
    *,
    features: torch.Tensor,
    mask: torch.Tensor,
    candidate_logits: torch.Tensor | None,
    selected_action_idx: torch.Tensor | None,
    executed_action_idx: torch.Tensor | None,
) -> tuple[torch.Tensor, int]:
    n, k, _ = features.shape
    context = features.new_zeros((n, _COMPACT_CONTEXT_DIM))
    selected = _index_tensor(selected_action_idx, n, features.device)
    executed = _index_tensor(executed_action_idx, n, features.device)
    logits = _optional_logits(candidate_logits, mask, features.device, features.dtype)
    missing_count = 0
    for row in range(n):
        chosen = _valid_index(executed[row], k, mask[row])
        if chosen is None:
            chosen = _valid_index(selected[row], k, mask[row])
        if chosen is None:
            missing_count += 1
            continue
        vector = features[row, chosen]
        selected_logit = logits[row, chosen] if logits is not None else features.new_tensor(0.0)
        rank_norm = _rank_norm(logits[row], mask[row], chosen) if logits is not None else features.new_tensor(0.0)
        context[row] = torch.stack(
            [
                vector.mean(),
                vector.max(),
                vector.std(unbiased=False),
                selected_logit,
                rank_norm,
                features.new_tensor(1.0),
                torch.linalg.vector_norm(vector, ord=2),
            ]
        )
    return context, missing_count


def _index_tensor(values: torch.Tensor | None, n: int, device: torch.device) -> torch.Tensor:
    if values is None:
        return torch.full((n,), -1, device=device, dtype=torch.long)
    tensor = torch.as_tensor(values, device=device, dtype=torch.long).reshape(-1)
    if int(tensor.shape[0]) < n:
        padded = torch.full((n,), -1, device=device, dtype=torch.long)
        padded[: int(tensor.shape[0])] = tensor
        return padded
    return tensor[:n]


def _valid_index(index: torch.Tensor, k: int, mask_row: torch.Tensor) -> int | None:
    value = int(index.detach().item())
    if value < 0 or value >= int(k):
        return None
    if not bool(mask_row[value].detach().item()):
        return None
    return value


def _optional_logits(
    candidate_logits: torch.Tensor | None,
    cand_mask: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if candidate_logits is None:
        return None
    logits = torch.as_tensor(candidate_logits, device=device, dtype=dtype)
    if logits.shape != cand_mask.shape:
        return None
    return logits.masked_fill(~cand_mask, 0.0)


def _top2_logit_margin(
    candidate_logits: torch.Tensor | None,
    cand_mask: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    logits = _optional_logits(candidate_logits, cand_mask, device, dtype)
    if logits is None:
        return torch.zeros(cand_mask.shape[0], device=device, dtype=dtype)
    masked = logits.masked_fill(~cand_mask, -1.0e9)
    top2 = torch.topk(masked, k=min(2, int(masked.shape[1])), dim=1).values
    if top2.shape[1] < 2:
        return torch.zeros(cand_mask.shape[0], device=device, dtype=dtype)
    enough = cand_mask.sum(dim=1) >= 2
    return torch.where(enough, top2[:, 0] - top2[:, 1], torch.zeros_like(top2[:, 0]))


def _bounded_log_margin(margin: torch.Tensor, *, reference: float | None) -> torch.Tensor:
    try:
        ref = float(reference) if reference is not None else 1.0
    except (TypeError, ValueError):
        ref = 1.0
    ref = max(ref, 1.0e-6)
    scaled = torch.log1p(margin.clamp_min(0.0)) / float(torch.log1p(margin.new_tensor(ref)).cpu().item())
    return scaled.clamp(0.0, 1.0)


def _rank_norm(logit_row: torch.Tensor, mask_row: torch.Tensor, chosen: int) -> torch.Tensor:
    valid_logits = logit_row.masked_select(mask_row)
    if int(valid_logits.numel()) <= 1:
        return logit_row.new_tensor(0.0)
    selected_logit = logit_row[chosen]
    better_count = (valid_logits > selected_logit).sum().to(dtype=logit_row.dtype)
    return better_count / float(max(1, int(valid_logits.numel()) - 1))


def _diagnostics(
    mode: str,
    context: torch.Tensor,
    *,
    missing_count: int,
    candidate_context_margin_reference: float | None = None,
) -> dict[str, Any]:
    n = int(context.shape[0])
    dim = int(context.shape[1])
    finite_context = torch.nan_to_num(context.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    zero_rows = (
        int((finite_context.abs().sum(dim=1) == 0.0).sum().cpu().item())
        if dim > 0 and n > 0
        else 0
    )
    diagnostics = {
        "critic_context_mode": str(mode),
        "critic_context_dim": dim,
        "critic_context_field_names": ",".join(critic_context_field_names_for_mode(mode)),
        "critic_context_missing_rate": float(missing_count / max(1, n)),
        "critic_context_zero_rate": float(zero_rows / max(1, n)),
        "critic_context_nan_count": int(torch.isnan(context).sum().cpu().item()),
        "critic_context_inf_count": int(torch.isinf(context).sum().cpu().item()),
        "candidate_context_margin_reference": float(candidate_context_margin_reference or 0.0),
    }
    diagnostics.update(_candidate_set_summary_scale_diagnostics(mode, context))
    return diagnostics


def _candidate_set_summary_scale_diagnostics(mode: str, context: torch.Tensor) -> dict[str, Any]:
    enabled = mode in (
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY,
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_RAW,
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_BOUNDED,
        CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL,
    )
    stats = _tensor_scale_stats(context if enabled else context.new_zeros((context.shape[0], 0)))
    normalized = normalize_critic_context_mode(mode)
    profile = "none"
    if normalized in (CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY, CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_RAW):
        profile = "raw"
    elif normalized == CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_BOUNDED:
        profile = "bounded"
    elif normalized == CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL:
        profile = "structural"
    policy_fields = (
        ""
        if normalized == CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL or not enabled
        else ",".join(_POLICY_DERIVED_FIELDS)
    )
    return {
        "candidate_set_summary_enabled": "yes" if enabled else "no",
        "candidate_set_summary_profile": profile,
        "candidate_set_summary_field_names": ",".join(critic_context_field_names_for_mode(mode)),
        "candidate_set_summary_static_fields": ",".join(_STATIC_CANDIDATE_FIELDS) if enabled else "",
        "candidate_set_summary_policy_derived_fields": policy_fields,
        "candidate_set_summary_dim": int(context.shape[1]) if enabled else 0,
        "candidate_set_summary_mean": stats["mean"],
        "candidate_set_summary_std": stats["std"],
        "candidate_set_summary_min": stats["min"],
        "candidate_set_summary_max": stats["max"],
        "candidate_set_summary_l1_norm_mean": stats["l1_norm_mean"],
        "candidate_set_summary_l2_norm_mean": stats["l2_norm_mean"],
        "candidate_set_summary_absmax": stats["absmax"],
        "candidate_set_summary_nan_count": stats["nan_count"],
        "candidate_set_summary_inf_count": stats["inf_count"],
        "candidate_set_summary_zero_ratio": stats["zero_ratio"],
    }


def _tensor_scale_stats(tensor: torch.Tensor) -> dict[str, float | int]:
    detached = tensor.detach().float()
    nan_count = int(torch.isnan(detached).sum().cpu().item())
    inf_count = int(torch.isinf(detached).sum().cpu().item())
    if int(detached.numel()) == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "l1_norm_mean": 0.0,
            "l2_norm_mean": 0.0,
            "absmax": 0.0,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "zero_ratio": 0.0,
        }
    finite = detached[torch.isfinite(detached)]
    if int(finite.numel()) == 0:
        mean = std = min_value = max_value = absmax = zero_ratio = 0.0
    else:
        mean = float(finite.mean().cpu().item())
        std = float(finite.std(unbiased=False).cpu().item())
        min_value = float(finite.min().cpu().item())
        max_value = float(finite.max().cpu().item())
        absmax = float(finite.abs().max().cpu().item())
        zero_ratio = float((finite == 0.0).to(dtype=torch.float32).mean().cpu().item())
    finite_rows = torch.nan_to_num(detached, nan=0.0, posinf=0.0, neginf=0.0).reshape(detached.shape[0], -1)
    if int(finite_rows.numel()) == 0:
        l1_norm_mean = 0.0
        l2_norm_mean = 0.0
    else:
        l1_norm_mean = float(finite_rows.abs().sum(dim=1).mean().cpu().item())
        l2_norm_mean = float(torch.linalg.vector_norm(finite_rows, ord=2, dim=1).mean().cpu().item())
    return {
        "mean": mean,
        "std": std,
        "min": min_value,
        "max": max_value,
        "l1_norm_mean": l1_norm_mean,
        "l2_norm_mean": l2_norm_mean,
        "absmax": absmax,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_ratio": zero_ratio,
    }


__all__ = [
    "CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY",
    "CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_BOUNDED",
    "CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_RAW",
    "CRITIC_CONTEXT_MODE_CANDIDATE_SET_SUMMARY_STRUCTURAL",
    "CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V1",
    "CRITIC_CONTEXT_MODE_NEIGHBOR_GLOBAL_SUMMARY_V48",
    "CRITIC_CONTEXT_MODE_UNICOMM_PREDICTED_ARRIVAL_V1",
    "CRITIC_CONTEXT_MODE_SELECTED_CANDIDATE_CONTEXT",
    "CRITIC_CONTEXT_MODE_STATE_ONLY",
    "CRITIC_CONTEXT_MODES",
    "DEFAULT_CRITIC_CONTEXT_MODE",
    "build_critic_candidate_context",
    "build_neighbor_global_summary_context",
    "critic_context_dim_for_mode",
    "critic_context_field_names_for_mode",
    "normalize_critic_context_mode",
]


# ===== original module: policy_logits.py =====
from typing import Any

import torch


INVALID_POLICY_LOGIT = -1.0e9
POLICY_LOGIT_BOUND = 2.0


def bounded_centered_softsign_policy_logits(
    raw_logits: torch.Tensor,
    cand_mask: torch.Tensor,
) -> dict[str, Any]:
    logits = torch.as_tensor(raw_logits)
    if logits.dim() != 2:
        raise ValueError(f"raw_logits must have shape [N, K], got {tuple(logits.shape)}.")
    if (not torch.is_floating_point(logits)) or logits.dtype != torch.float32:
        logits = logits.to(dtype=torch.float32)
    mask = torch.as_tensor(cand_mask, device=logits.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(logits.shape):
        raise ValueError(
            "cand_mask shape must match raw_logits shape, "
            f"got cand_mask={tuple(mask.shape)}, raw_logits={tuple(logits.shape)}."
        )
    finite_logits = torch.nan_to_num(logits, nan=0.0, posinf=1.0e6, neginf=-1.0e6)
    valid_counts = mask.sum(dim=1, keepdim=True).clamp(min=1).to(dtype=finite_logits.dtype)
    valid_sum = finite_logits.masked_fill(~mask, 0.0).sum(dim=1, keepdim=True)
    valid_mean = valid_sum / valid_counts
    centered_logits = finite_logits - valid_mean
    policy_valid = POLICY_LOGIT_BOUND * torch.nn.functional.softsign(centered_logits / POLICY_LOGIT_BOUND)
    policy_logits = policy_valid.masked_fill(~mask, INVALID_POLICY_LOGIT)
    raw_masked = finite_logits.masked_fill(~mask, INVALID_POLICY_LOGIT)

    raw_top2_margin = _top2_margin(raw_masked, mask)
    policy_top2_margin = _top2_margin(policy_logits, mask)
    raw_valid = finite_logits[mask]
    policy_valid_values = policy_logits[mask]

    # Subtracting one row-wise constant and applying softsign with a positive
    # scale are both strictly monotonic.  Therefore every legal-candidate order
    # (including exact ties) is preserved by construction.  The previous audit
    # rebuilt the whole transform in float64 and sorted every row on every
    # decision, even though this property is a theorem of the transform itself.
    # Keep a cheap runtime argmax check against the tensors that actually drive
    # action selection, without duplicating policy computation.
    ranking_preserved = True
    with torch.no_grad():
        raw_greedy = torch.argmax(raw_masked.detach(), dim=1)
        policy_greedy = torch.argmax(policy_logits.detach(), dim=1)
        greedy_preserved = bool(torch.equal(raw_greedy, policy_greedy))

    return {
        "raw_logits": raw_masked,
        "centered_logits": centered_logits.masked_fill(~mask, 0.0),
        "policy_logits": policy_logits,
        "raw_top2_margin": raw_top2_margin,
        "policy_top2_margin": policy_top2_margin,
        "raw_logit_abs_max": _abs_max(raw_valid),
        "policy_logit_abs_max": _abs_max(policy_valid_values),
        "ranking_preserved": ranking_preserved,
        "ranking_preservation_basis": "strictly_monotonic_centered_softsign",
        "greedy_action_preserved": greedy_preserved,
    }


def _top2_margin(masked_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if int(masked_logits.shape[1]) <= 1:
        return torch.zeros(int(masked_logits.shape[0]), device=masked_logits.device, dtype=masked_logits.dtype)
    top2 = torch.topk(masked_logits, k=2, dim=1).values
    valid_count = mask.sum(dim=1)
    margin = top2[:, 0] - top2[:, 1]
    return torch.where(valid_count >= 2, margin, torch.zeros_like(margin))


def _abs_max(values: torch.Tensor) -> float:
    finite = values.detach().float().reshape(-1)
    finite = finite[torch.isfinite(finite)]
    return 0.0 if finite.numel() == 0 else float(finite.abs().max().item())


def _valid_ranking_preserved(raw_masked: torch.Tensor, policy_logits: torch.Tensor, mask: torch.Tensor) -> bool:
    for row_index in range(int(raw_masked.shape[0])):
        valid = mask[row_index]
        if int(valid.sum().item()) <= 1:
            continue
        raw_order = torch.argsort(raw_masked[row_index][valid], descending=True)
        policy_order = torch.argsort(policy_logits[row_index][valid], descending=True)
        if not torch.equal(raw_order, policy_order):
            return False
    return True


# ===== original module: relation_current_reference.py =====
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn


@dataclass(frozen=True)
class CandidateUtilityOutput:
    raw_utility: torch.Tensor
    current_reference_embedding: torch.Tensor
    current_candidate_index: torch.Tensor
    current_relative_embedding: torch.Tensor


def _utility_scorer(hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(4 * hidden_dim),
        nn.Linear(4 * hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
    )


def _validated_inputs(
    *,
    candidate_embedding: torch.Tensor,
    candidate_mask: torch.Tensor,
    current_feature: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if candidate_embedding.ndim != 3:
        raise ValueError("candidate_embedding must have shape [N,K,H]")
    if tuple(candidate_mask.shape) != tuple(candidate_embedding.shape[:2]):
        raise ValueError("candidate_mask must match candidate [N,K]")
    if tuple(current_feature.shape) != tuple(candidate_embedding.shape[:2]):
        raise ValueError("current_feature must match candidate [N,K]")
    candidate_mask = candidate_mask.to(
        device=candidate_embedding.device, dtype=torch.bool
    )
    current_feature = current_feature.to(
        device=candidate_embedding.device, dtype=candidate_embedding.dtype
    )
    if bool(((current_feature > 0.5) & ~candidate_mask).any().detach().cpu().item()):
        raise ValueError("a padded candidate cannot be the current candidate")
    candidate_embedding = torch.where(
        candidate_mask[..., None],
        candidate_embedding,
        torch.zeros_like(candidate_embedding),
    )
    return candidate_embedding, candidate_mask, current_feature


class CurrentRelativeUtility(nn.Module):
    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.utility_scorer = _utility_scorer(self.hidden_dim)

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return "candidate_embedding", "candidate_mask", "current_feature"

    def forward(
        self,
        *,
        candidate_embedding: torch.Tensor,
        candidate_mask: torch.Tensor,
        current_feature: torch.Tensor,
    ) -> CandidateUtilityOutput:
        candidate_embedding, candidate_mask, current_feature = _validated_inputs(
            candidate_embedding=candidate_embedding,
            candidate_mask=candidate_mask,
            current_feature=current_feature,
        )
        current_mask = (current_feature > 0.5) & candidate_mask
        current_counts = current_mask.sum(dim=1)
        if not bool(torch.all(current_counts <= 1).detach().cpu().item()):
            raise ValueError("current-relative RC requires at most one current candidate")
        current_valid = current_counts == 1
        detected_index = current_mask.to(torch.long).argmax(dim=1)
        detected_embedding = candidate_embedding.gather(
            1,
            detected_index[:, None, None].expand(-1, 1, self.hidden_dim),
        )
        legal_weight = candidate_mask[..., None].to(candidate_embedding.dtype)
        legal_centroid = (
            (candidate_embedding * legal_weight).sum(dim=1, keepdim=True)
            / legal_weight.sum(dim=1, keepdim=True).clamp_min(1.0)
        )
        reference = torch.where(
            current_valid[:, None, None], detected_embedding, legal_centroid
        )
        expanded_reference = reference.expand(
            -1, candidate_embedding.shape[1], -1
        )
        relative = torch.cat(
            [
                candidate_embedding,
                expanded_reference,
                candidate_embedding - expanded_reference,
                candidate_embedding * expanded_reference,
            ],
            dim=-1,
        )
        relative = torch.where(
            candidate_mask[..., None], relative, torch.zeros_like(relative)
        )
        raw_utility = self.utility_scorer(relative).squeeze(-1)
        current_index = torch.where(
            current_valid, detected_index, torch.full_like(detected_index, -1)
        )
        return CandidateUtilityOutput(
            raw_utility=raw_utility,
            current_reference_embedding=reference,
            current_candidate_index=current_index,
            current_relative_embedding=relative,
        )


class FeatureBasedIndependentCandidateUtility(nn.Module):
    """Equal-capacity lower RC whose score is candidate-local."""

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.utility_scorer = _utility_scorer(self.hidden_dim)

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return "candidate_embedding", "candidate_mask", "current_feature"

    def forward(
        self,
        *,
        candidate_embedding: torch.Tensor,
        candidate_mask: torch.Tensor,
        current_feature: torch.Tensor,
    ) -> CandidateUtilityOutput:
        candidate_embedding, candidate_mask, current_feature = _validated_inputs(
            candidate_embedding=candidate_embedding,
            candidate_mask=candidate_mask,
            current_feature=current_feature,
        )
        local_features = torch.cat(
            [
                candidate_embedding,
                candidate_embedding.tanh(),
                candidate_embedding.square(),
                current_feature[..., None] * candidate_embedding,
            ],
            dim=-1,
        )
        local_features = torch.where(
            candidate_mask[..., None], local_features, torch.zeros_like(local_features)
        )
        raw_utility = self.utility_scorer(local_features).squeeze(-1)
        current_mask = (current_feature > 0.5) & candidate_mask
        current_counts = current_mask.sum(dim=1)
        if not bool(torch.all(current_counts <= 1).detach().cpu().item()):
            raise ValueError("independent RC requires at most one current candidate")
        current_valid = current_counts == 1
        detected_index = current_mask.to(torch.long).argmax(dim=1)
        current_index = torch.where(
            current_valid, detected_index, torch.full_like(detected_index, -1)
        )
        reference = torch.zeros(
            candidate_embedding.shape[0],
            1,
            self.hidden_dim,
            device=candidate_embedding.device,
            dtype=candidate_embedding.dtype,
        )
        return CandidateUtilityOutput(
            raw_utility=raw_utility,
            current_reference_embedding=reference,
            current_candidate_index=current_index,
            current_relative_embedding=local_features,
        )


def _independent_candidate_scorer(hidden_dim: int) -> nn.Sequential:
    """Scorer with the same hidden stack as RC, but candidate-local input."""
    return nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
    )


class CandidateLocalUtility(nn.Module):
    """V169 w/o-RS scorer: score each final candidate representation alone."""

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.utility_scorer = _independent_candidate_scorer(self.hidden_dim)

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        # current_feature remains part of the common interface for validation;
        # it is not consumed by the w/o-RS scorer.
        return "candidate_embedding", "candidate_mask", "current_feature"

    def forward(
        self,
        *,
        candidate_embedding: torch.Tensor,
        candidate_mask: torch.Tensor,
        current_feature: torch.Tensor,
    ) -> CandidateUtilityOutput:
        candidate_embedding, candidate_mask, _ = _validated_inputs(
            candidate_embedding=candidate_embedding,
            candidate_mask=candidate_mask,
            current_feature=current_feature,
        )
        local_features = torch.where(
            candidate_mask[..., None], candidate_embedding, torch.zeros_like(candidate_embedding)
        )
        raw_utility = self.utility_scorer(local_features).squeeze(-1)
        reference = torch.zeros(
            candidate_embedding.shape[0], 1, self.hidden_dim,
            device=candidate_embedding.device, dtype=candidate_embedding.dtype,
        )
        current_index = torch.full(
            (candidate_embedding.shape[0],), -1, dtype=torch.long,
            device=candidate_embedding.device,
        )
        return CandidateUtilityOutput(
            raw_utility=raw_utility,
            current_reference_embedding=reference,
            current_candidate_index=current_index,
            current_relative_embedding=local_features,
        )


__all__ = [
    "CandidateUtilityOutput",
    "CurrentRelativeUtility",
    "FeatureBasedIndependentCandidateUtility",
    "CandidateLocalUtility",
]



# ===== original module: relation_service_role.py =====
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn


@dataclass(frozen=True)
class ServiceRoleOutput:
    relation_context: Optional[torch.Tensor]
    served_mask: torch.Tensor
    unserved_mask: torch.Tensor
    role_ids: torch.Tensor
    candidate_mask: torch.Tensor
    relation_blind: bool


def _validated_masks(*, token_mask: torch.Tensor, candidate_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if token_mask.ndim != 2 or candidate_mask.ndim != 2:
        raise ValueError("token_mask and candidate_mask must be rank-2")
    if int(token_mask.shape[0]) != int(candidate_mask.shape[0]):
        raise ValueError("token and candidate batch dimensions must match")
    return token_mask.to(dtype=torch.bool), candidate_mask.to(dtype=torch.bool)


class TypedServiceRoleRelation(nn.Module):
    """Full RS: typed candidate-to-movement service/conflict relation."""

    semantic_role = "typed_candidate_movement_service_relation"

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.relation_embedding = nn.Embedding(4, self.hidden_dim)

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return ("relation_ids", "candidate_movement_mask", "token_mask", "candidate_mask")

    def forward(self, *, relation_ids: torch.Tensor, candidate_movement_mask: torch.Tensor,
                token_mask: torch.Tensor, candidate_mask: torch.Tensor) -> ServiceRoleOutput:
        token_mask, candidate_mask = _validated_masks(token_mask=token_mask, candidate_mask=candidate_mask)
        expected = (int(token_mask.shape[0]), int(candidate_mask.shape[1]), int(token_mask.shape[1]))
        if tuple(relation_ids.shape) != expected or tuple(candidate_movement_mask.shape) != expected:
            raise ValueError("relation_ids and candidate_movement_mask must have shape [N,K,T]")
        role_ids = relation_ids.to(device=token_mask.device, dtype=torch.long)
        service_mask = candidate_movement_mask.to(device=token_mask.device, dtype=torch.bool)
        if bool(((role_ids < 0) | (role_ids > 3)).any().detach().cpu().item()):
            raise ValueError("relation_ids values must be in [0, 3]")
        if not torch.equal(service_mask, role_ids > 0):
            raise ValueError("candidate_movement_mask must equal relation_ids > 0")
        valid = token_mask[:, None, :] & candidate_mask[:, :, None]
        context = None
        if self.relation_embedding is not None:
            context = self.relation_embedding(role_ids)
            context = torch.where(valid[..., None], context, torch.zeros_like(context))
        return ServiceRoleOutput(
            relation_context=context,
            served_mask=valid & service_mask,
            unserved_mask=valid & ~service_mask,
            role_ids=torch.where(valid, role_ids, torch.zeros_like(role_ids)),
            candidate_mask=candidate_mask,
            relation_blind=False,
        )


class RelationBlindGlobalGrouping(nn.Module):
    """Equal-width binary-service lower RS without typed relations."""

    semantic_role = "binary_candidate_movement_service_relation"

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        # Four rows match Embedding(4,H) exactly; mean keeps every row live.
        self.neutral_role_table = nn.Parameter(torch.empty(4, self.hidden_dim))
        nn.init.normal_(self.neutral_role_table, std=0.02)

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return ("candidate_movement_mask", "token_mask", "candidate_mask")

    def forward(self, *, relation_ids: torch.Tensor, candidate_movement_mask: torch.Tensor,
                token_mask: torch.Tensor, candidate_mask: torch.Tensor) -> ServiceRoleOutput:
        del relation_ids
        token_mask, candidate_mask = _validated_masks(token_mask=token_mask, candidate_mask=candidate_mask)
        valid = token_mask[:, None, :] & candidate_mask[:, :, None]
        service_mask = candidate_movement_mask.to(device=valid.device, dtype=torch.bool)
        if tuple(service_mask.shape) != tuple(valid.shape):
            raise ValueError("candidate_movement_mask must have shape [N,K,T]")
        # Row 0 is the unserved role.  Averaging rows 1..3 keeps the exact
        # capacity and optimizer surface while removing all typed 1/2/3
        # semantics.  Only the indispensable binary service map remains.
        unserved_role = self.neutral_role_table[0]
        served_role = self.neutral_role_table[1:].mean(dim=0)
        context = torch.where(
            service_mask[..., None],
            served_role.reshape(1, 1, 1, -1),
            unserved_role.reshape(1, 1, 1, -1),
        ).expand(-1, -1, -1, self.hidden_dim)
        context = torch.where(valid[..., None], context, torch.zeros_like(context))
        role_ids = service_mask.to(dtype=torch.long)
        return ServiceRoleOutput(
            relation_context=context,
            served_mask=valid & service_mask,
            unserved_mask=valid & ~service_mask,
            role_ids=role_ids,
            candidate_mask=candidate_mask,
            relation_blind=True,
        )


__all__ = ["ServiceRoleOutput", "TypedServiceRoleRelation", "RelationBlindGlobalGrouping"]



# ===== original module: adaptive_phase_hold.py =====
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import torch

from formal_runtime.models.core import bounded_centered_softsign_policy_logits


DURATION_BINS = (1, 2, 3)


def gather_selected_duration_logits(
    duration_logits: torch.Tensor, selected_action_idx: torch.Tensor
) -> torch.Tensor:
    if duration_logits.dim() != 3 or int(duration_logits.shape[-1]) != len(
        DURATION_BINS
    ):
        raise ValueError("duration_logits must have shape [N,K,3]")
    selected = selected_action_idx.to(
        device=duration_logits.device, dtype=torch.long
    ).reshape(-1)
    if int(selected.shape[0]) != int(duration_logits.shape[0]):
        raise ValueError("selected_action_idx must have shape [N]")
    return duration_logits.gather(
        1,
        selected[:, None, None].expand(-1, 1, len(DURATION_BINS)),
    ).squeeze(1)




@dataclass(frozen=True)
class HoldResolution:
    force_phase_id: int | None
    reason: str


@dataclass
class _Commitment:
    target_phase_id: int
    requested_intervals: int
    target_reached: bool = False
    remaining_forced_intervals: int = 0


class TargetReachedHoldController:
    """Per-TLS hold clock whose time origin is exact target-phase arrival."""

    def __init__(self, *, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._states: dict[str, _Commitment] = {}
        self.diagnostics = {
            "registered": 0,
            "target_arrived": 0,
            "forced": 0,
            "transition_not_consumed": 0,
            "awaiting_exact_target": 0,
            "completed": 0,
        }

    @property
    def active_count(self) -> int:
        return len(self._states)

    def clear(self) -> None:
        self._states.clear()

    def register(
        self, tls_id: str, *, target_phase_id: int, requested_intervals: int
    ) -> None:
        intervals = int(requested_intervals)
        if intervals not in DURATION_BINS:
            raise ValueError(f"requested_intervals must be one of {DURATION_BINS}")
        if not self.enabled or intervals == 1:
            self._states.pop(str(tls_id), None)
            return
        self._states[str(tls_id)] = _Commitment(
            target_phase_id=int(target_phase_id),
            requested_intervals=intervals,
        )
        self.diagnostics["registered"] += 1

    def resolve(
        self,
        tls_id: str,
        *,
        effective_phase_id: int,
        transition_active: bool,
        actor_eligible: bool,
    ) -> HoldResolution:
        key = str(tls_id)
        if not self.enabled:
            self._states.pop(key, None)
            return HoldResolution(None, "disabled_exact_one_interval")
        state = self._states.get(key)
        if state is None:
            return HoldResolution(None, "no_commitment")
        if bool(transition_active) or not bool(actor_eligible):
            self.diagnostics["transition_not_consumed"] += 1
            return HoldResolution(None, "transition_not_consumed")
        if not state.target_reached:
            if int(effective_phase_id) != int(state.target_phase_id):
                self.diagnostics["awaiting_exact_target"] += 1
                return HoldResolution(None, "awaiting_exact_target")
            state.target_reached = True
            state.remaining_forced_intervals = state.requested_intervals - 1
            self.diagnostics["target_arrived"] += 1
            # The exact target has already run for the interval since it was
            # dispatched. At this actor opportunity we force the second interval.
            state.remaining_forced_intervals -= 1
            self.diagnostics["forced"] += 1
            if state.remaining_forced_intervals == 0:
                self._states.pop(key, None)
                self.diagnostics["completed"] += 1
            return HoldResolution(
                int(state.target_phase_id), "target_arrived_and_forced"
            )
        if int(effective_phase_id) != int(state.target_phase_id):
            raise RuntimeError(
                "effective stable phase drifted away during an active V160 hold"
            )
        if state.remaining_forced_intervals <= 0:
            self._states.pop(key, None)
            self.diagnostics["completed"] += 1
            return HoldResolution(None, "completed")
        state.remaining_forced_intervals -= 1
        self.diagnostics["forced"] += 1
        if state.remaining_forced_intervals == 0:
            self._states.pop(key, None)
            self.diagnostics["completed"] += 1
        return HoldResolution(int(state.target_phase_id), "forced_exact_target_hold")


def _controller(actor: Any) -> TargetReachedHoldController | None:
    return getattr(actor, "_v160_hold_controller", None)


def reset_hold_runtime_state(actor: Any) -> None:
    if actor is None:
        return
    controller = _controller(actor)
    if controller is None:
        controller = TargetReachedHoldController(
            enabled=bool(getattr(actor, "hold_enabled", False))
        )
        setattr(actor, "_v160_hold_controller", controller)
    controller.clear()


def apply_hold_commitment(
    actor: Any,
    tls_ids: Iterable[str],
    candidate_phase_ids: torch.Tensor,
    cand_mask: torch.Tensor,
    actor_eligible_mask: torch.Tensor,
    fallback_action_idx: torch.Tensor,
    *,
    current_phase_by_tls: Mapping[str, int],
    phase_states_by_tls: Mapping[str, Mapping[int, str]],
    dispatch_state_by_tls: Mapping[str, Mapping[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    controller = _controller(actor)
    if controller is None:
        reset_hold_runtime_state(actor)
        controller = _controller(actor)
    eligible = actor_eligible_mask.clone().bool()
    fallback = fallback_action_idx.clone().long()
    forced = torch.zeros_like(eligible)
    assert controller is not None
    for row, tls_id_value in enumerate(tls_ids):
        tls_id = str(tls_id_value)
        current = int(current_phase_by_tls.get(tls_id, -1))
        phase_state = str(phase_states_by_tls.get(tls_id, {}).get(current, ""))
        dispatch_state = dict(dispatch_state_by_tls.get(tls_id, {}) or {})
        transition_active = (
            dispatch_state.get("pending_target_phase_id") not in (None, "")
            or ("y" in phase_state.lower())
            or ("r" in phase_state.lower() and "g" not in phase_state.lower())
        )
        resolution = controller.resolve(
            tls_id,
            effective_phase_id=current,
            transition_active=transition_active,
            actor_eligible=bool(eligible[row]),
        )
        if resolution.force_phase_id is None:
            continue
        matches = (
            candidate_phase_ids[row].long().eq(int(resolution.force_phase_id))
            & cand_mask[row].bool()
        ).nonzero(as_tuple=False).flatten()
        if int(matches.numel()) != 1:
            raise RuntimeError(
                f"V160 active hold target missing from candidates for {tls_id}"
            )
        fallback[row] = int(matches[0].item())
        eligible[row] = False
        forced[row] = True
    return eligible, fallback, forced


def sample_hold_actions(
    actor_output: dict[str, Any],
    phase_action_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mode: str,
    temperature: float,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    logits = actor_output.get("duration_logits")
    n = int(phase_action_idx.numel())
    device = phase_action_idx.device
    if not isinstance(logits, torch.Tensor):
        zeros = torch.zeros(n, device=device, dtype=torch.long)
        return {
            "action_idx": zeros,
            "old_logprob": torch.zeros(n, device=device),
            "entropy": torch.zeros(n, device=device),
            "requested_intervals": torch.ones(n, device=device, dtype=torch.long),
            "pre_valid_mask": torch.zeros(n, device=device, dtype=torch.bool),
        }
    selected = gather_selected_duration_logits(logits, phase_action_idx)
    probabilities = torch.softmax(selected / max(float(temperature), 1.0e-6), dim=-1)
    if str(mode).strip().lower() in {"greedy", "deterministic"}:
        action = probabilities.argmax(dim=-1)
    else:
        action = torch.multinomial(
            probabilities, 1, replacement=True, generator=generator
        ).squeeze(1)
    logp = torch.log(probabilities.clamp_min(1.0e-12)).gather(
        1, action[:, None]
    ).squeeze(1)
    entropy = -(
        probabilities * torch.log(probabilities.clamp_min(1.0e-12))
    ).sum(dim=-1)
    bins = torch.as_tensor(DURATION_BINS, device=device, dtype=torch.long)
    requested = bins[action]
    return {
        "action_idx": action,
        "old_logprob": logp.detach(),
        "entropy": entropy.detach(),
        "requested_intervals": requested,
        "pre_valid_mask": valid_mask.to(device=device, dtype=torch.bool),
    }


def commit_hold_options(
    actor: Any,
    tls_ids: Iterable[str],
    candidate_phase_ids: torch.Tensor,
    phase_action_idx: torch.Tensor,
    requested_intervals: torch.Tensor,
    clean_valid_mask: torch.Tensor,
) -> torch.Tensor:
    controller = _controller(actor)
    if controller is None:
        reset_hold_runtime_state(actor)
        controller = _controller(actor)
    valid = clean_valid_mask.bool().clone()
    assert controller is not None
    for row, tls_id_value in enumerate(tls_ids):
        if not bool(valid[row]):
            continue
        action = int(phase_action_idx[row].item())
        phase_id = int(candidate_phase_ids[row, action].item())
        controller.register(
            str(tls_id_value),
            target_phase_id=phase_id,
            requested_intervals=int(requested_intervals[row].item()),
        )
        runtime = getattr(actor, "_v160_runtime", None)
        if isinstance(runtime, dict):
            intervals = int(requested_intervals[row].item())
            runtime["hold_sample_count"] = int(runtime.get("hold_sample_count", 0)) + 1
            runtime["hold_requested_interval_sum"] = int(
                runtime.get("hold_requested_interval_sum", 0)
            ) + intervals
            runtime["hold_long_sample_count"] = int(
                runtime.get("hold_long_sample_count", 0)
            ) + int(intervals > 1)
    return valid


def attach_hold_policy_objective(
    result: dict[str, Any],
    live_actor_outputs: dict[str, Any],
    actor_batch: dict[str, Any],
    *,
    weight: float = 0.35,
    entropy_coef: float = 0.01,
    clip_coef: float = 0.20,
) -> dict[str, Any]:
    logits = live_actor_outputs.get("duration_logits")
    names = (
        "v160_hold_phase_action_idx",
        "v160_hold_action_idx",
        "v160_hold_old_logprob",
        "v160_hold_action_valid_mask",
    )
    if not isinstance(logits, torch.Tensor) or not all(
        name in actor_batch for name in names
    ):
        return result
    phase_idx = actor_batch[names[0]].to(logits.device).long()
    action_idx = actor_batch[names[1]].to(logits.device).long()
    old_logp = actor_batch[names[2]].to(logits.device).float()
    valid = actor_batch[names[3]].to(logits.device).bool()
    selected = gather_selected_duration_logits(logits, phase_idx)
    log_probs = torch.log_softmax(selected, dim=-1)
    new_logp = log_probs.gather(1, action_idx[:, None]).squeeze(1)
    probs = torch.softmax(selected, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    advantage = (
        actor_batch.get("policy_advantage_target_override")
        if "policy_advantage_target_override" in actor_batch
        else actor_batch["target_returns"] - actor_batch["values_detached"]
    ).to(logits.device).float().detach()
    count = int(valid.sum().item())
    if count:
        valid_adv = advantage[valid]
        if count > 1:
            valid_adv = (valid_adv - valid_adv.mean()) / valid_adv.std(
                unbiased=False
            ).clamp_min(1.0e-6)
        ratio = torch.exp((new_logp[valid] - old_logp[valid]).clamp(-20.0, 20.0))
        surrogate = torch.minimum(
            ratio * valid_adv,
            ratio.clamp(1.0 - float(clip_coef), 1.0 + float(clip_coef))
            * valid_adv,
        )
        policy_loss = -surrogate.mean()
        entropy_mean = entropy[valid].mean()
    else:
        policy_loss = selected.sum() * 0.0
        entropy_mean = selected.sum() * 0.0
    hold_loss = policy_loss - float(entropy_coef) * entropy_mean
    result["actor_loss"] = result["actor_loss"] + float(weight) * hold_loss
    result.update(
        {
            "v160_hold_policy_loss": hold_loss,
            "v160_hold_policy_entropy": entropy_mean,
            "v160_hold_policy_valid_count": count,
            "v160_hold_policy_weight": float(weight),
        }
    )
    return result


__all__ = [
    "DURATION_BINS",
    "HoldResolution",
    "TargetReachedHoldController",
    "gather_selected_duration_logits",
    "apply_hold_commitment",
    "attach_hold_policy_objective",
    "commit_hold_options",
    "reset_hold_runtime_state",
    "sample_hold_actions",
]


# ===== original module: attention_ctde.py =====
import math
from typing import Any

import torch
from torch import nn

from formal_runtime.models.core import bounded_centered_softsign_policy_logits


_STATE_FEATURE_V0_FIELD_NAMES = (
    "sim_time_norm",
    "phase_norm",
    "stop_total",
    "wait_total",
)
_STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES = (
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
CRITIC_WAIT_TOTAL_TRANSFORM_NONE = "none"
CRITIC_WAIT_TOTAL_TRANSFORM_LOG1P = "log1p"
CRITIC_WAIT_TOTAL_TRANSFORM_CLIP_SCALE = "clip_scale"
CRITIC_WAIT_TOTAL_TRANSFORMS = (
    CRITIC_WAIT_TOTAL_TRANSFORM_NONE,
    CRITIC_WAIT_TOTAL_TRANSFORM_LOG1P,
    CRITIC_WAIT_TOTAL_TRANSFORM_CLIP_SCALE,
)
DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM = CRITIC_WAIT_TOTAL_TRANSFORM_NONE
DEFAULT_CRITIC_WAIT_TOTAL_CLIP_VALUE = 50000.0
DEFAULT_CRITIC_WAIT_TOTAL_SCALE_VALUE = 10000.0
CRITIC_STATE_SCALE_PROFILE_LEGACY = "legacy"
CRITIC_STATE_SCALE_PROFILE_SCALE_CLEAN_V1 = "scale_clean_v1"
CRITIC_STATE_SCALE_PROFILES = (
    CRITIC_STATE_SCALE_PROFILE_LEGACY,
    CRITIC_STATE_SCALE_PROFILE_SCALE_CLEAN_V1,
)
DEFAULT_CRITIC_STATE_SCALE_PROFILE = CRITIC_STATE_SCALE_PROFILE_LEGACY
CRITIC_TIME_FEATURE_PROFILE_LEGACY_ABSOLUTE = "legacy_absolute"
CRITIC_TIME_FEATURE_PROFILE_EPISODE_PROGRESS = "episode_progress"
CRITIC_TIME_FEATURE_PROFILES = (
    CRITIC_TIME_FEATURE_PROFILE_LEGACY_ABSOLUTE,
    CRITIC_TIME_FEATURE_PROFILE_EPISODE_PROGRESS,
)
DEFAULT_CRITIC_TIME_FEATURE_PROFILE = CRITIC_TIME_FEATURE_PROFILE_LEGACY_ABSOLUTE
CRITIC_TOTAL_FEATURE_PROFILE_LEGACY_RAW = "legacy_raw"
CRITIC_TOTAL_FEATURE_PROFILE_BOUNDED_LOG = "bounded_log"
CRITIC_TOTAL_FEATURE_PROFILES = (
    CRITIC_TOTAL_FEATURE_PROFILE_LEGACY_RAW,
    CRITIC_TOTAL_FEATURE_PROFILE_BOUNDED_LOG,
)
DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE = CRITIC_TOTAL_FEATURE_PROFILE_LEGACY_RAW
CRITIC_DIAGNOSTICS_DETAIL_SUMMARY = "summary"
CRITIC_DIAGNOSTICS_DETAIL_DETAILED = "detailed"
CRITIC_DIAGNOSTICS_DETAIL_MODES = (
    CRITIC_DIAGNOSTICS_DETAIL_SUMMARY,
    CRITIC_DIAGNOSTICS_DETAIL_DETAILED,
)
DEFAULT_CRITIC_DIAGNOSTICS_DETAIL = CRITIC_DIAGNOSTICS_DETAIL_DETAILED


COMPACT_CANDIDATE_TRAFFIC_SUMMARY_DISABLED = "none"
COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION = "compact_candidate_traffic_summary_v1"
COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES = (
    "served_need_share",
    "served_need_mean",
    "unserved_need_max",
    "candidate_down_risk",
    "release_readiness",
)
COMPACT_CANDIDATE_TRAFFIC_SUMMARY_LITE_FIELD_NAMES = COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES[:3]
PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V2_QUEUEWAIT_HYBRID_ARCH = "phase_centric_dual_movement_fusion_v2_queuewait_hybrid"
PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V3_QUALITY_RANKER_ARCH = "phase_centric_dual_movement_fusion_v3_quality_ranker"
PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V4_PRESSURE_ANCHOR_ARCH = "phase_centric_dual_movement_fusion_v4_pressure_anchor"
PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V5_GLOBAL_CONTEXT_ARCH = "phase_centric_dual_movement_fusion_v5_global_context"
PHASE_CENTRIC_ACTION_CONDITIONED_DYNAMICS_ARCH = "phase_centric_action_conditioned_dynamics_v1"
DEFAULT_PRESSURE_ANCHOR_GAIN = 1.0
DEFAULT_PRESSURE_ANCHOR_RESIDUAL_CAP = 0.02
PRESSURE_ANCHOR_PROFILE_SERVED_PRESSURE_SUM_V1 = "served_pressure_sum_v1"
PRESSURE_ANCHOR_PROFILE_COMPACT_RELEASE_V1 = "compact_release_anchor_v1"
PRESSURE_ANCHOR_PROFILES = (
    PRESSURE_ANCHOR_PROFILE_SERVED_PRESSURE_SUM_V1,
    PRESSURE_ANCHOR_PROFILE_COMPACT_RELEASE_V1,
)
DEFAULT_PRESSURE_ANCHOR_PROFILE = PRESSURE_ANCHOR_PROFILE_SERVED_PRESSURE_SUM_V1
DEFAULT_PRESSURE_ANCHOR_CAP = 0.5
DEFAULT_PRESSURE_ANCHOR_GATE_THRESHOLD = 0.05
QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES = (
    "served_queue_share",
    "served_waiting_burden_share",
    "unserved_active_queue_share",
    "unserved_waiting_burden_share",
)
QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_ALIASES = (
    ("served_queue_share", "q_served_queue_share"),
    ("served_waiting_burden_share", "served_wait_share", "q_served_wait_share"),
    ("unserved_active_queue_share", "unserved_queue_share", "q_unserved_queue_share", "candidate_unserved_queue_share"),
    ("unserved_waiting_burden_share", "unserved_wait_share", "q_unserved_wait_share", "candidate_unserved_wait_share"),
)
COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSIONS = (
    COMPACT_CANDIDATE_TRAFFIC_SUMMARY_DISABLED,
    COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION,
)


def normalize_compact_candidate_traffic_summary_version(value: str | None) -> str:
    text = str(value or COMPACT_CANDIDATE_TRAFFIC_SUMMARY_DISABLED).strip().lower()
    if text in {"", "off", "false", "disabled"}:
        return COMPACT_CANDIDATE_TRAFFIC_SUMMARY_DISABLED
    if text in COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSIONS:
        return text
    supported = ", ".join(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSIONS)
    raise ValueError(f"Unsupported compact_summary_version={value!r}. Supported: {supported}.")


def normalize_pressure_anchor_profile(value: str | None) -> str:
    text = str(value or DEFAULT_PRESSURE_ANCHOR_PROFILE).strip().lower()
    if text in {"", "default", "served_sum", "pressure_anchor_served_sum_v1"}:
        return PRESSURE_ANCHOR_PROFILE_SERVED_PRESSURE_SUM_V1
    if text in PRESSURE_ANCHOR_PROFILES:
        return text
    supported = ", ".join(PRESSURE_ANCHOR_PROFILES)
    raise ValueError(f"Unsupported pressure_anchor_profile={value!r}. Supported: {supported}.")


def _resolve_queue_wait_feature_indices(
    *,
    candidate_feature_names: list[str] | tuple[str, ...] | None,
    candidate_feature_dim: int,
) -> tuple[tuple[int, ...], str, tuple[str, ...]]:
    names = tuple(str(value) for value in list(candidate_feature_names or []) if str(value))
    if names:
        if len(names) != int(candidate_feature_dim):
            raise ValueError(
                "candidate_feature_names length must match candidate_feature_dim, "
                f"got len={len(names)} and candidate_feature_dim={int(candidate_feature_dim)}."
            )
        name_to_index = {name: index for index, name in enumerate(names)}
        indices: list[int] = []
        resolved_names: list[str] = []
        missing: list[str] = []
        for canonical_name, aliases in zip(
            QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES,
            QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_ALIASES,
        ):
            matched_name = next((alias for alias in aliases if alias in name_to_index), None)
            if matched_name is None:
                missing.append(str(canonical_name))
                continue
            indices.append(int(name_to_index[matched_name]))
            resolved_names.append(str(matched_name))
        if missing:
            raise ValueError(
                "candidate_feature_names missing required queue/wait fields: "
                + ",".join(missing)
            )
        return tuple(indices), "candidate_feature_names", tuple(resolved_names)
    if int(candidate_feature_dim) == len(QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES):
        return (
            tuple(range(len(QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES))),
            "leading_queue_wait_only_without_schema",
            tuple(QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES),
        )
    return (
        tuple(range(len(QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES))),
        "legacy_leading_four_without_schema",
        tuple(f"candidate_feature_{index}" for index in range(len(QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES))),
    )


def compute_compact_candidate_traffic_summary(
    *,
    movement_tokens: torch.Tensor,
    movement_token_mask: torch.Tensor,
    candidate_movement_mask: torch.Tensor,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """Build the v39 per-candidate traffic summary from core6 movement tokens."""
    if movement_tokens.dim() != 3:
        raise ValueError(f"movement_tokens must have shape [N, T, 6], got {tuple(movement_tokens.shape)}.")
    if movement_token_mask.dim() != 2:
        raise ValueError(f"movement_token_mask must have shape [N, T], got {tuple(movement_token_mask.shape)}.")
    if candidate_movement_mask.dim() != 3:
        raise ValueError(
            "candidate_movement_mask must have shape [N, K, T], "
            f"got {tuple(candidate_movement_mask.shape)}."
        )
    if int(movement_tokens.shape[-1]) != 6:
        raise ValueError(
            "compact_candidate_traffic_summary_v1 requires movement_tokens last dim 6, "
            f"got {movement_tokens.shape[-1]}."
        )
    if tuple(movement_token_mask.shape) != tuple(movement_tokens.shape[:2]):
        raise ValueError(
            "movement_token_mask must share [N, T] with movement_tokens, "
            f"got mask={tuple(movement_token_mask.shape)}, tokens={tuple(movement_tokens.shape)}."
        )
    if int(candidate_movement_mask.shape[0]) != int(movement_tokens.shape[0]) or int(candidate_movement_mask.shape[2]) != int(movement_tokens.shape[1]):
        raise ValueError(
            "candidate_movement_mask must share N and T with movement_tokens, "
            f"got relation={tuple(candidate_movement_mask.shape)}, tokens={tuple(movement_tokens.shape)}."
        )

    tokens = torch.nan_to_num(movement_tokens.float(), nan=0.0, posinf=1.0, neginf=0.0)
    valid = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
    relation = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)
    valid_f = valid.to(dtype=tokens.dtype)
    relation_f = (relation & valid[:, None, :]).to(dtype=tokens.dtype)
    unserved_f = ((~relation) & valid[:, None, :]).to(dtype=tokens.dtype)

    upstream = tokens[..., :4].clamp(0.0, 1.0)
    downstream_capacity = tokens[..., 4].clamp(0.0, 1.0)
    downstream_blocked_risk = tokens[..., 5].clamp(0.0, 1.0)

    count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (upstream * valid_f[..., None]).sum(dim=1, keepdim=True) / count[..., None]
    centered = (upstream - mean) * valid_f[..., None]
    std = torch.sqrt((centered * centered).sum(dim=1, keepdim=True) / count[..., None]).clamp_min(0.05)
    rel = (0.5 + (upstream - mean) / (4.0 * std)).clamp(0.0, 1.0)
    separated = (0.6 * upstream + 0.4 * rel).clamp(0.0, 1.0)
    upstream_need = (
        0.30 * separated[..., 0]
        + 0.30 * separated[..., 1]
        + 0.20 * separated[..., 3]
        + 0.20 * separated[..., 2]
    ).clamp(0.0, 1.0) * valid_f

    tau = 0.75
    capacity_deficit = ((tau - downstream_capacity).clamp_min(0.0) / tau).clamp(0.0, 1.0)
    down_risk = (0.5 * downstream_blocked_risk + 0.5 * capacity_deficit).clamp(0.0, 1.0) * valid_f

    served_need_sum = (relation_f * upstream_need[:, None, :]).sum(dim=2)
    total_need_sum = upstream_need.sum(dim=1)
    served_count = relation_f.sum(dim=2)
    served_need_share = served_need_sum / total_need_sum[:, None].clamp_min(float(eps))
    served_need_mean = served_need_sum / served_count.clamp_min(float(eps))
    unserved_need_max = (unserved_f * upstream_need[:, None, :]).amax(dim=2)
    candidate_down_risk = (
        relation_f * upstream_need[:, None, :] * down_risk[:, None, :]
    ).sum(dim=2) / served_need_sum.clamp_min(float(eps))
    release_readiness = served_need_share * (1.0 - candidate_down_risk)

    summary = torch.stack(
        [
            served_need_share,
            served_need_mean,
            unserved_need_max,
            candidate_down_risk,
            release_readiness,
        ],
        dim=-1,
    )
    return torch.nan_to_num(summary, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


class M18CandidateAttentionActor(nn.Module):
    """Decentralized candidate-to-movement attention actor.

    Each intersection is scored from its own movement tokens, candidate scalar
    features, candidate mask, and candidate-movement relation mask.
    """

    def __init__(
        self,
        *,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        self.candidate_feature_dim = int(candidate_feature_dim)
        self.candidate_movement_context_dim = int(candidate_movement_context_dim)
        if self.candidate_movement_context_dim < 0:
            raise ValueError(
                "candidate_movement_context_dim must be non-negative, "
                f"got {candidate_movement_context_dim}."
            )
        self.use_candidate_movement_context = self.candidate_movement_context_dim > 0
        self.compact_candidate_contract = self.candidate_feature_dim == 5
        self.candidate_query_feature_dim = 2 if self.compact_candidate_contract else self.candidate_feature_dim
        self.candidate_query_input_dim = self.candidate_query_feature_dim + (
            self.candidate_movement_context_dim if self.use_candidate_movement_context else 0
        )
        self.candidate_post_attention_feature_dim = 3 if self.compact_candidate_contract else 0
        self.movement_key = nn.Sequential(
            nn.Linear(int(movement_token_dim), self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.movement_value = nn.Sequential(
            nn.Linear(int(movement_token_dim), self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.candidate_query = nn.Sequential(
            nn.Linear(int(self.candidate_query_input_dim), self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.logit_head = nn.Sequential(
            nn.Linear(
                2 * self.hidden_dim + int(self.candidate_post_attention_feature_dim),
                self.hidden_dim,
            ),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        movement_token_mask: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        candidate_movement_context: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _validate_actor_shapes(
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
            candidate_movement_mask=candidate_movement_mask,
        )
        tokens = movement_tokens.float()
        candidates = cand_feat.float()
        token_mask = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
        candidate_mask = cand_mask.to(device=tokens.device, dtype=torch.bool)
        relation_mask = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)

        movement_key = self.movement_key(tokens)
        movement_value = self.movement_value(tokens)
        candidate_query_base = candidates[..., : int(self.candidate_query_feature_dim)]
        candidate_context_input = None
        if self.use_candidate_movement_context:
            if candidate_movement_context is None:
                raise ValueError(
                    "candidate_movement_context is required when "
                    "candidate_movement_context_dim > 0."
                )
            candidate_context_input = candidate_movement_context.to(
                device=tokens.device,
                dtype=tokens.dtype,
            )
            if candidate_context_input.dim() != 3 or candidate_context_input.shape[:2] != candidates.shape[:2]:
                raise ValueError(
                    "candidate_movement_context must have shape [N, K, Fc] and share [N, K] "
                    f"with cand_feat, got context={tuple(candidate_context_input.shape)}, "
                    f"cand_feat={tuple(candidates.shape)}."
                )
            if int(candidate_context_input.shape[2]) != int(self.candidate_movement_context_dim):
                raise ValueError(
                    "candidate_movement_context last dimension mismatch: "
                    f"expected {self.candidate_movement_context_dim}, "
                    f"got {candidate_context_input.shape[2]}."
                )
            candidate_query_input = torch.cat([candidate_query_base, candidate_context_input], dim=-1)
        else:
            candidate_query_input = candidate_query_base
        candidate_post_attention_features = candidates[
            ...,
            int(self.candidate_query_feature_dim) : int(
                self.candidate_query_feature_dim + self.candidate_post_attention_feature_dim
            ),
        ]
        candidate_query = self.candidate_query(candidate_query_input)
        attention_scores = torch.einsum("nkd,ntd->nkt", candidate_query, movement_key)
        attention_scores = attention_scores / math.sqrt(float(self.hidden_dim))
        final_attention_mask = relation_mask & token_mask[:, None, :]
        attention_weights = _safe_masked_softmax(attention_scores, final_attention_mask, dim=2)
        candidate_context = torch.einsum("nkt,ntd->nkd", attention_weights, movement_value)
        logit_inputs = [candidate_query, candidate_context]
        if int(self.candidate_post_attention_feature_dim) > 0:
            logit_inputs.append(candidate_post_attention_features)
        raw_logits = self.logit_head(torch.cat(logit_inputs, dim=-1)).squeeze(-1)
        policy_logit_result = bounded_centered_softsign_policy_logits(raw_logits, candidate_mask)
        logits = policy_logit_result["policy_logits"]

        diagnostics = {
            "actor_arch": "m18_candidate_to_movement_attention",
            "decentralized_actor_input_only": True,
            "compact_candidate_contract": bool(self.compact_candidate_contract),
            "candidate_query_feature_dim": int(self.candidate_query_feature_dim),
            "candidate_query_input_dim": int(self.candidate_query_input_dim),
            "candidate_movement_context_dim": int(self.candidate_movement_context_dim),
            "use_candidate_movement_context": bool(self.use_candidate_movement_context),
            "candidate_movement_context_shape": _shape(candidate_context_input) if candidate_context_input is not None else [],
            "candidate_post_attention_feature_dim": int(self.candidate_post_attention_feature_dim),
            "query_uses_structure_only": bool(self.compact_candidate_contract),
            "traffic_summary_after_attention": bool(self.compact_candidate_contract),
            "movement_tokens_shape": _shape(tokens),
            "cand_feat_shape": _shape(candidates),
            "candidate_query_input_shape": _shape(candidate_query_input),
            "candidate_post_attention_features_shape": _shape(candidate_post_attention_features),
            "candidate_movement_mask_shape": _shape(relation_mask),
            "final_attention_mask_shape": _shape(final_attention_mask),
            "attention_weights_shape": _shape(attention_weights),
            "candidate_context_shape": _shape(candidate_context),
            "logits_shape": _shape(logits),
            "bounded_policy_logit_enabled": True,
            "raw_top2_margin": float(policy_logit_result["raw_top2_margin"].detach().float().mean().cpu().item()),
            "policy_top2_margin": float(policy_logit_result["policy_top2_margin"].detach().float().mean().cpu().item()),
            "raw_logit_abs_max": float(policy_logit_result["raw_logit_abs_max"]),
            "policy_logit_abs_max": float(policy_logit_result["policy_logit_abs_max"]),
            "ranking_preserved": bool(policy_logit_result["ranking_preserved"]),
            "greedy_action_preserved": bool(policy_logit_result["greedy_action_preserved"]),
            "invalid_candidate_count": int((~candidate_mask).sum().detach().cpu().item()),
            "empty_attention_candidate_count": int(
                (~final_attention_mask.any(dim=2)).sum().detach().cpu().item()
            ),
            "masked_attention_weight_abs_sum": float(
                attention_weights.masked_select(~final_attention_mask).abs().sum().detach().cpu().item()
            ),
            "attention_weight_nan_count": int(torch.isnan(attention_weights).sum().detach().cpu().item()),
            "attention_weight_inf_count": int(torch.isinf(attention_weights).sum().detach().cpu().item()),
            "logits_nan_count": int(torch.isnan(logits).sum().detach().cpu().item()),
            "logits_inf_count": int(torch.isinf(logits).sum().detach().cpu().item()),
        }
        return {
            "logits": logits,
            "attention_logits": logits,
            "policy_logits": logits,
            "raw_logits": policy_logit_result["raw_logits"],
            "centered_logits": policy_logit_result["centered_logits"],
            "attention_scores": attention_scores,
            "attention_weights": attention_weights,
            "attn_weights": attention_weights,
            "candidate_query_input": candidate_query_input,
            "candidate_query_input_shape": _shape(candidate_query_input),
            "candidate_movement_context_input": candidate_context_input,
            "candidate_movement_context_shape": _shape(candidate_context_input) if candidate_context_input is not None else [],
            "candidate_post_attention_features": candidate_post_attention_features,
            "candidate_post_attention_features_shape": _shape(candidate_post_attention_features),
            "candidate_query": candidate_query,
            "candidate_context": candidate_context,
            "movement_key": movement_key,
            "movement_value": movement_value,
            "final_attention_mask": final_attention_mask,
            "diagnostics": diagnostics,
        }


class M18MovementQueryCandidateKVActorV3(nn.Module):
    """Decentralized movement-query to candidate key/value attention actor."""

    def __init__(
        self,
        *,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        self.candidate_feature_dim = int(candidate_feature_dim)
        self.candidate_movement_context_dim = int(candidate_movement_context_dim)
        if self.candidate_movement_context_dim < 0:
            raise ValueError(
                "candidate_movement_context_dim must be non-negative, "
                f"got {candidate_movement_context_dim}."
            )
        self.use_candidate_movement_context = self.candidate_movement_context_dim > 0
        self.compact_candidate_contract = self.candidate_feature_dim == 5
        self.candidate_kv_feature_dim = 2 if self.compact_candidate_contract else self.candidate_feature_dim
        self.candidate_kv_input_dim = self.candidate_kv_feature_dim + (
            self.candidate_movement_context_dim if self.use_candidate_movement_context else 0
        )
        self.candidate_post_attention_feature_dim = 3 if self.compact_candidate_contract else 0
        self.movement_query = nn.Sequential(
            nn.Linear(int(movement_token_dim), self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.candidate_key = nn.Sequential(
            nn.Linear(int(self.candidate_kv_input_dim), self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.candidate_value = nn.Sequential(
            nn.Linear(int(self.candidate_kv_input_dim), self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.logit_head = nn.Sequential(
            nn.Linear(
                2 * self.hidden_dim + int(self.candidate_post_attention_feature_dim),
                self.hidden_dim,
            ),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        movement_token_mask: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        candidate_movement_context: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _validate_actor_shapes(
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
            candidate_movement_mask=candidate_movement_mask,
        )
        tokens = movement_tokens.float()
        candidates = cand_feat.float()
        token_mask = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
        candidate_mask = cand_mask.to(device=tokens.device, dtype=torch.bool)
        relation_mask = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)

        candidate_kv_base = candidates[..., : int(self.candidate_kv_feature_dim)]
        candidate_context_input = None
        if self.use_candidate_movement_context:
            if candidate_movement_context is None:
                raise ValueError(
                    "candidate_movement_context is required when "
                    "candidate_movement_context_dim > 0."
                )
            candidate_context_input = candidate_movement_context.to(
                device=tokens.device,
                dtype=tokens.dtype,
            )
            if candidate_context_input.dim() != 3 or candidate_context_input.shape[:2] != candidates.shape[:2]:
                raise ValueError(
                    "candidate_movement_context must have shape [N, K, Fc] and share [N, K] "
                    f"with cand_feat, got context={tuple(candidate_context_input.shape)}, "
                    f"cand_feat={tuple(candidates.shape)}."
                )
            if int(candidate_context_input.shape[2]) != int(self.candidate_movement_context_dim):
                raise ValueError(
                    "candidate_movement_context last dimension mismatch: "
                    f"expected {self.candidate_movement_context_dim}, "
                    f"got {candidate_context_input.shape[2]}."
                )
            candidate_kv_input = torch.cat([candidate_kv_base, candidate_context_input], dim=-1)
        else:
            candidate_kv_input = candidate_kv_base
        candidate_post_attention_features = candidates[
            ...,
            int(self.candidate_kv_feature_dim) : int(
                self.candidate_kv_feature_dim + self.candidate_post_attention_feature_dim
            ),
        ]

        movement_query = self.movement_query(tokens)
        candidate_key = self.candidate_key(candidate_kv_input)
        candidate_value = self.candidate_value(candidate_kv_input)
        attention_scores = torch.einsum("ntd,nkd->ntk", movement_query, candidate_key)
        attention_scores = attention_scores / math.sqrt(float(self.hidden_dim))
        movement_to_candidate_mask = relation_mask.transpose(1, 2) & token_mask[:, :, None] & candidate_mask[:, None, :]
        attention_weights = _safe_masked_softmax(attention_scores, movement_to_candidate_mask, dim=2)
        movement_context = torch.einsum("ntk,nkd->ntd", attention_weights, candidate_value)

        candidate_relation_weights = relation_mask & token_mask[:, None, :]
        candidate_relation_weights_float = candidate_relation_weights.to(dtype=movement_context.dtype)
        candidate_relation_weights_float = candidate_relation_weights_float / candidate_relation_weights_float.sum(
            dim=2,
            keepdim=True,
        ).clamp_min(1.0)
        candidate_context = torch.einsum("nkt,ntd->nkd", candidate_relation_weights_float, movement_context)
        logit_inputs = [candidate_value, candidate_context]
        if int(self.candidate_post_attention_feature_dim) > 0:
            logit_inputs.append(candidate_post_attention_features)
        raw_logits = self.logit_head(torch.cat(logit_inputs, dim=-1)).squeeze(-1)
        policy_logit_result = bounded_centered_softsign_policy_logits(raw_logits, candidate_mask)
        logits = policy_logit_result["policy_logits"]

        diagnostics = {
            "actor_arch": "movement_query_candidate_kv_v3",
            "attention_direction": "movement_query_candidate_key_value",
            "decentralized_actor_input_only": True,
            "compact_candidate_contract": bool(self.compact_candidate_contract),
            "candidate_kv_feature_dim": int(self.candidate_kv_feature_dim),
            "candidate_kv_input_dim": int(self.candidate_kv_input_dim),
            "candidate_movement_context_dim": int(self.candidate_movement_context_dim),
            "use_candidate_movement_context": bool(self.use_candidate_movement_context),
            "candidate_post_attention_feature_dim": int(self.candidate_post_attention_feature_dim),
            "movement_tokens_shape": _shape(tokens),
            "cand_feat_shape": _shape(candidates),
            "candidate_kv_input_shape": _shape(candidate_kv_input),
            "candidate_movement_mask_shape": _shape(relation_mask),
            "movement_to_candidate_mask_shape": _shape(movement_to_candidate_mask),
            "attention_weights_shape": _shape(attention_weights),
            "movement_query_shape": _shape(movement_query),
            "candidate_key_shape": _shape(candidate_key),
            "candidate_value_shape": _shape(candidate_value),
            "movement_context_shape": _shape(movement_context),
            "candidate_context_shape": _shape(candidate_context),
            "logits_shape": _shape(logits),
            "bounded_policy_logit_enabled": True,
            "raw_top2_margin": float(policy_logit_result["raw_top2_margin"].detach().float().mean().cpu().item()),
            "policy_top2_margin": float(policy_logit_result["policy_top2_margin"].detach().float().mean().cpu().item()),
            "raw_logit_abs_max": float(policy_logit_result["raw_logit_abs_max"]),
            "policy_logit_abs_max": float(policy_logit_result["policy_logit_abs_max"]),
            "ranking_preserved": bool(policy_logit_result["ranking_preserved"]),
            "greedy_action_preserved": bool(policy_logit_result["greedy_action_preserved"]),
            "invalid_candidate_count": int((~candidate_mask).sum().detach().cpu().item()),
            "empty_attention_movement_count": int(
                (~movement_to_candidate_mask.any(dim=2)).sum().detach().cpu().item()
            ),
            "empty_candidate_relation_count": int(
                (~candidate_relation_weights.any(dim=2)).sum().detach().cpu().item()
            ),
            "masked_attention_weight_abs_sum": float(
                attention_weights.masked_select(~movement_to_candidate_mask).abs().sum().detach().cpu().item()
            ),
            "attention_weight_nan_count": int(torch.isnan(attention_weights).sum().detach().cpu().item()),
            "attention_weight_inf_count": int(torch.isinf(attention_weights).sum().detach().cpu().item()),
            "logits_nan_count": int(torch.isnan(logits).sum().detach().cpu().item()),
            "logits_inf_count": int(torch.isinf(logits).sum().detach().cpu().item()),
        }
        return {
            "logits": logits,
            "attention_logits": logits,
            "policy_logits": logits,
            "raw_logits": policy_logit_result["raw_logits"],
            "centered_logits": policy_logit_result["centered_logits"],
            "attention_scores": attention_scores,
            "attention_weights": attention_weights,
            "attn_weights": attention_weights,
            "candidate_kv_input": candidate_kv_input,
            "candidate_kv_input_shape": _shape(candidate_kv_input),
            "candidate_movement_context_input": candidate_context_input,
            "candidate_movement_context_shape": _shape(candidate_context_input) if candidate_context_input is not None else [],
            "candidate_post_attention_features": candidate_post_attention_features,
            "candidate_post_attention_features_shape": _shape(candidate_post_attention_features),
            "movement_query": movement_query,
            "candidate_key": candidate_key,
            "candidate_value": candidate_value,
            "movement_context": movement_context,
            "candidate_context": candidate_context,
            "movement_to_candidate_mask": movement_to_candidate_mask,
            "final_attention_mask": movement_to_candidate_mask,
            "diagnostics": diagnostics,
        }



class M18PhaseCentricDualMovementFusionActor(nn.Module):
    """Phase-centric actor that scores candidates from served and unserved movement contexts."""

    actor_arch = "phase_centric_dual_movement_fusion_v1"

    def __init__(
        self,
        *,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
        compact_summary_version: str | None = COMPACT_CANDIDATE_TRAFFIC_SUMMARY_DISABLED,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.movement_token_dim = int(movement_token_dim)
        self.candidate_feature_dim = int(candidate_feature_dim)
        self.candidate_movement_context_dim = int(candidate_movement_context_dim)
        self.compact_summary_version = normalize_compact_candidate_traffic_summary_version(compact_summary_version)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if self.movement_token_dim != 6:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v1 requires movement_token_dim=6, "
                f"got {movement_token_dim}."
            )
        if self.candidate_feature_dim != 1:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v1 requires candidate_feature_dim=1, "
                f"got {candidate_feature_dim}."
            )
        if self.candidate_movement_context_dim < 0:
            raise ValueError(
                "candidate_movement_context_dim must be non-negative, "
                f"got {candidate_movement_context_dim}."
            )
        self.use_compact_summary = (
            self.compact_summary_version == COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION
        )
        self.compact_summary_dim = (
            len(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES) if self.use_compact_summary else 0
        )
        self.upstream_demand_encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.downstream_condition_encoder = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.movement_semantic_fusion = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.candidate_scorer = nn.Sequential(
            nn.Linear(64 + int(self.compact_summary_dim), 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        movement_token_mask: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        candidate_movement_context: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _validate_actor_shapes(
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
            candidate_movement_mask=candidate_movement_mask,
        )
        tokens = movement_tokens.float()
        candidates = cand_feat.float()
        if int(tokens.shape[-1]) != 6:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v1 forward requires movement_tokens last dim 6, "
                f"got {tokens.shape[-1]}."
            )
        if int(candidates.shape[-1]) != 1:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v1 forward requires cand_feat last dim 1, "
                f"got {candidates.shape[-1]}."
            )
        token_mask = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
        candidate_mask = cand_mask.to(device=tokens.device, dtype=torch.bool)
        relation_mask = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)
        valid_relation = relation_mask & token_mask[:, None, :]
        valid_unserved = (~relation_mask) & token_mask[:, None, :]

        upstream_emb = self.upstream_demand_encoder(tokens[..., :4])
        downstream_emb = self.downstream_condition_encoder(tokens[..., 4:6])
        movement_semantic_emb = self.movement_semantic_fusion(torch.cat([upstream_emb, downstream_emb], dim=-1))
        served_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_relation[..., None], dim=2)
        unserved_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_unserved[..., None], dim=2)
        compact_summary = tokens.new_zeros((*candidate_mask.shape, 0))
        scorer_inputs = [served_context, unserved_context]
        if self.use_compact_summary:
            compact_summary = compute_compact_candidate_traffic_summary(
                movement_tokens=tokens,
                movement_token_mask=token_mask,
                candidate_movement_mask=relation_mask,
            ).to(device=served_context.device, dtype=served_context.dtype)
            scorer_inputs.append(compact_summary)
        candidate_scorer_input = torch.cat(scorer_inputs, dim=-1)
        compact_summary_for_logits = compact_summary
        raw_logits = self.candidate_scorer(candidate_scorer_input).squeeze(-1)
        policy_logit_result = bounded_centered_softsign_policy_logits(raw_logits, candidate_mask)
        logits = policy_logit_result["policy_logits"]

        served_norm = torch.linalg.vector_norm(served_context.detach().float(), ord=2, dim=-1)
        unserved_norm = torch.linalg.vector_norm(unserved_context.detach().float(), ord=2, dim=-1)
        context_gap = served_context.detach().float() - unserved_context.detach().float()
        context_cosine = torch.nn.functional.cosine_similarity(
            served_context.detach().float(),
            unserved_context.detach().float(),
            dim=-1,
            eps=1.0e-8,
        )
        compact_summary_values = compact_summary.detach().float()
        diagnostics = {
            "actor_arch": self.actor_arch,
            "attention_direction": "phase_candidate_served_unserved_movement_fusion",
            "decentralized_actor_input_only": True,
            "candidate_scalar_used_in_logits": False,
            "movement_token_dim": int(tokens.shape[-1]),
            "candidate_feature_dim": int(candidates.shape[-1]),
            "movement_tokens_shape": _shape(tokens),
            "cand_feat_shape": _shape(candidates),
            "candidate_movement_mask_shape": _shape(relation_mask),
            "movement_semantic_emb_shape": _shape(movement_semantic_emb),
            "served_context_shape": _shape(served_context),
            "unserved_context_shape": _shape(unserved_context),
            "compact_summary_version": self.compact_summary_version,
            "compact_summary_enabled": bool(self.use_compact_summary),
            "compact_summary_dim": int(self.compact_summary_dim),
            "compact_candidate_summary_shape": _shape(compact_summary),
            "candidate_scorer_input_shape": _shape(candidate_scorer_input),
            "logits_shape": _shape(logits),
            "bounded_policy_logit_enabled": True,
            "raw_top2_margin": float(policy_logit_result["raw_top2_margin"].detach().float().mean().cpu().item()),
            "policy_top2_margin": float(policy_logit_result["policy_top2_margin"].detach().float().mean().cpu().item()),
            "raw_logit_abs_max": float(policy_logit_result["raw_logit_abs_max"]),
            "policy_logit_abs_max": float(policy_logit_result["policy_logit_abs_max"]),
            "ranking_preserved": bool(policy_logit_result["ranking_preserved"]),
            "greedy_action_preserved": bool(policy_logit_result["greedy_action_preserved"]),
            "invalid_candidate_count": int((~candidate_mask).sum().detach().cpu().item()),
            "empty_served_candidate_count": int((~valid_relation.any(dim=2)).sum().detach().cpu().item()),
            "empty_unserved_candidate_count": int((~valid_unserved.any(dim=2)).sum().detach().cpu().item()),
            "served_context_norm_mean": float(served_norm.mean().cpu().item()) if int(served_norm.numel()) else 0.0,
            "unserved_context_norm_mean": float(unserved_norm.mean().cpu().item()) if int(unserved_norm.numel()) else 0.0,
            "fusion_context_cosine_mean": float(context_cosine.mean().cpu().item()) if int(context_cosine.numel()) else 0.0,
            "fusion_context_gap_norm_mean": float(torch.linalg.vector_norm(context_gap, ord=2, dim=-1).mean().cpu().item()) if int(context_gap.numel()) else 0.0,
            "compact_summary_nan_count": int(torch.isnan(compact_summary_values).sum().cpu().item()),
            "compact_summary_inf_count": int(torch.isinf(compact_summary_values).sum().cpu().item()),
            "compact_summary_min": float(compact_summary_values.min().cpu().item()) if int(compact_summary_values.numel()) else 0.0,
            "compact_summary_max": float(compact_summary_values.max().cpu().item()) if int(compact_summary_values.numel()) else 0.0,
            "compact_summary_mean": float(compact_summary_values.mean().cpu().item()) if int(compact_summary_values.numel()) else 0.0,
            "logits_nan_count": int(torch.isnan(logits).sum().detach().cpu().item()),
            "logits_inf_count": int(torch.isinf(logits).sum().detach().cpu().item()),
        }
        return {
            "logits": logits,
            "attention_logits": logits,
            "policy_logits": logits,
            "raw_logits": policy_logit_result["raw_logits"],
            "centered_logits": policy_logit_result["centered_logits"],
            "movement_upstream_emb": upstream_emb,
            "movement_downstream_emb": downstream_emb,
            "movement_semantic_emb": movement_semantic_emb,
            "served_context": served_context,
            "unserved_context": unserved_context,
            "compact_candidate_summary": compact_summary,
            "compact_summary_for_logits": compact_summary_for_logits,
            "candidate_scorer_input": candidate_scorer_input,
            "candidate_context": served_context,
            "unserved_candidate_context": unserved_context,
            "final_attention_mask": valid_relation,
            "unserved_attention_mask": valid_unserved,
            "diagnostics": diagnostics,
        }

class M18PhaseCentricDualMovementFusionQueueWaitHybridActor(nn.Module):
    """v40 phase-centric actor with explicit queue/wait candidate features plus lite compact summary."""

    actor_arch = PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V2_QUEUEWAIT_HYBRID_ARCH

    def __init__(
        self,
        *,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
        compact_summary_version: str | None = COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION,
        candidate_feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.movement_token_dim = int(movement_token_dim)
        self.candidate_feature_dim = int(candidate_feature_dim)
        self.candidate_movement_context_dim = int(candidate_movement_context_dim)
        self.compact_summary_version = normalize_compact_candidate_traffic_summary_version(compact_summary_version)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if self.movement_token_dim != 6:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v2_queuewait_hybrid requires movement_token_dim=6, "
                f"got {movement_token_dim}."
            )
        if self.candidate_feature_dim < len(QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES):
            raise ValueError(
                "phase_centric_dual_movement_fusion_v2_queuewait_hybrid requires at least 4 candidate features, "
                f"got {candidate_feature_dim}."
            )
        if self.candidate_movement_context_dim < 0:
            raise ValueError(
                "candidate_movement_context_dim must be non-negative, "
                f"got {candidate_movement_context_dim}."
            )
        if self.compact_summary_version != COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v2_queuewait_hybrid requires "
                "compact_summary_version=compact_candidate_traffic_summary_v1."
            )
        self.queue_wait_dim = len(QUEUE_WAIT_HYBRID_CANDIDATE_FIELD_NAMES)
        self.candidate_feature_names = tuple(str(value) for value in list(candidate_feature_names or []))
        (
            self.queue_wait_feature_indices,
            self.queue_wait_feature_source,
            self.queue_wait_resolved_field_names,
        ) = _resolve_queue_wait_feature_indices(
            candidate_feature_names=self.candidate_feature_names,
            candidate_feature_dim=self.candidate_feature_dim,
        )
        self.register_buffer(
            "_queue_wait_feature_index_tensor",
            torch.tensor(self.queue_wait_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.compact_summary_lite_dim = len(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_LITE_FIELD_NAMES)
        self.upstream_demand_encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.downstream_condition_encoder = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.movement_semantic_fusion = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.candidate_scorer = nn.Sequential(
            nn.Linear(64 + self.queue_wait_dim + self.compact_summary_lite_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def _extract_queue_wait_candidate(self, candidates: torch.Tensor) -> torch.Tensor:
        index_tensor = self._queue_wait_feature_index_tensor.to(device=candidates.device)
        queue_wait_candidate = candidates.index_select(dim=-1, index=index_tensor)
        return torch.nan_to_num(queue_wait_candidate, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        movement_token_mask: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        candidate_movement_context: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _validate_actor_shapes(
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
            candidate_movement_mask=candidate_movement_mask,
        )
        tokens = movement_tokens.float()
        candidates = cand_feat.float()
        if int(tokens.shape[-1]) != 6:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v2_queuewait_hybrid forward requires movement_tokens last dim 6, "
                f"got {tokens.shape[-1]}."
            )
        if int(candidates.shape[-1]) < self.queue_wait_dim:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v2_queuewait_hybrid forward requires cand_feat last dim >= 4, "
                f"got {candidates.shape[-1]}."
            )
        token_mask = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
        candidate_mask = cand_mask.to(device=tokens.device, dtype=torch.bool)
        relation_mask = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)
        valid_relation = relation_mask & token_mask[:, None, :]
        valid_unserved = (~relation_mask) & token_mask[:, None, :]

        upstream_emb = self.upstream_demand_encoder(tokens[..., :4])
        downstream_emb = self.downstream_condition_encoder(tokens[..., 4:6])
        movement_semantic_emb = self.movement_semantic_fusion(torch.cat([upstream_emb, downstream_emb], dim=-1))
        served_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_relation[..., None], dim=2)
        unserved_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_unserved[..., None], dim=2)
        queue_wait_candidate = self._extract_queue_wait_candidate(candidates)
        compact_summary = compute_compact_candidate_traffic_summary(
            movement_tokens=tokens,
            movement_token_mask=token_mask,
            candidate_movement_mask=relation_mask,
        ).to(device=served_context.device, dtype=served_context.dtype)
        compact_summary_lite = compact_summary[..., : self.compact_summary_lite_dim]
        compact_summary_for_logits = compact_summary_lite
        candidate_scorer_input = torch.cat(
            [served_context, unserved_context, queue_wait_candidate, compact_summary_for_logits], dim=-1
        )
        raw_logits = self.candidate_scorer(candidate_scorer_input).squeeze(-1)
        policy_logit_result = bounded_centered_softsign_policy_logits(raw_logits, candidate_mask)
        logits = policy_logit_result["policy_logits"]

        served_norm = torch.linalg.vector_norm(served_context.detach().float(), ord=2, dim=-1)
        unserved_norm = torch.linalg.vector_norm(unserved_context.detach().float(), ord=2, dim=-1)
        context_gap = served_context.detach().float() - unserved_context.detach().float()
        context_cosine = torch.nn.functional.cosine_similarity(
            served_context.detach().float(),
            unserved_context.detach().float(),
            dim=-1,
            eps=1.0e-8,
        )
        compact_values = compact_summary.detach().float()
        compact_summary_full_dim = int(len(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES))
        compact_summary_used_dim = int(self.compact_summary_lite_dim)
        downstream_risk_shadow_only = bool(compact_summary_used_dim <= 3)
        release_readiness_shadow_only = bool(compact_summary_used_dim <= 4)
        down_risk = compact_values[..., 3] if int(compact_values.shape[-1]) > 3 else compact_values.new_zeros(candidate_mask.shape)
        release_readiness = compact_values[..., 4] if int(compact_values.shape[-1]) > 4 else compact_values.new_zeros(candidate_mask.shape)
        diagnostics = {
            "actor_arch": self.actor_arch,
            "attention_direction": "phase_candidate_served_unserved_movement_fusion_queuewait_hybrid",
            "decentralized_actor_input_only": True,
            "candidate_scalar_used_in_logits": True,
            "movement_token_dim": int(tokens.shape[-1]),
            "candidate_feature_dim": int(candidates.shape[-1]),
            "queue_wait_candidate_dim": int(self.queue_wait_dim),
            "queue_wait_feature_source": str(self.queue_wait_feature_source),
            "queue_wait_field_names": list(self.queue_wait_resolved_field_names),
            "queue_wait_field_indices": [int(value) for value in self.queue_wait_feature_indices],
            "candidate_feature_names": list(self.candidate_feature_names),
            "compact_summary_version": self.compact_summary_version,
            "compact_summary_enabled": True,
            "compact_summary_dim": compact_summary_full_dim,
            "compact_summary_lite_dim": compact_summary_used_dim,
            "compact_summary_full_dim": compact_summary_full_dim,
            "downstream_risk_shadow_only": downstream_risk_shadow_only,
            "release_readiness_shadow_only": release_readiness_shadow_only,
            "movement_tokens_shape": _shape(tokens),
            "cand_feat_shape": _shape(candidates),
            "candidate_movement_mask_shape": _shape(relation_mask),
            "movement_semantic_emb_shape": _shape(movement_semantic_emb),
            "served_context_shape": _shape(served_context),
            "unserved_context_shape": _shape(unserved_context),
            "queue_wait_candidate_shape": _shape(queue_wait_candidate),
            "compact_summary_lite_shape": _shape(compact_summary_lite),
            "compact_summary_for_logits_shape": _shape(compact_summary_for_logits),
            "compact_candidate_summary_shape": _shape(compact_summary),
            "candidate_scorer_input_shape": _shape(candidate_scorer_input),
            "logits_shape": _shape(logits),
            "bounded_policy_logit_enabled": True,
            "raw_top2_margin": float(policy_logit_result["raw_top2_margin"].detach().float().mean().cpu().item()),
            "policy_top2_margin": float(policy_logit_result["policy_top2_margin"].detach().float().mean().cpu().item()),
            "raw_logit_abs_max": float(policy_logit_result["raw_logit_abs_max"]),
            "policy_logit_abs_max": float(policy_logit_result["policy_logit_abs_max"]),
            "ranking_preserved": bool(policy_logit_result["ranking_preserved"]),
            "greedy_action_preserved": bool(policy_logit_result["greedy_action_preserved"]),
            "invalid_candidate_count": int((~candidate_mask).sum().detach().cpu().item()),
            "empty_served_candidate_count": int((~valid_relation.any(dim=2)).sum().detach().cpu().item()),
            "empty_unserved_candidate_count": int((~valid_unserved.any(dim=2)).sum().detach().cpu().item()),
            "served_context_norm_mean": float(served_norm.mean().cpu().item()) if int(served_norm.numel()) else 0.0,
            "unserved_context_norm_mean": float(unserved_norm.mean().cpu().item()) if int(unserved_norm.numel()) else 0.0,
            "fusion_context_cosine_mean": float(context_cosine.mean().cpu().item()) if int(context_cosine.numel()) else 0.0,
            "fusion_context_gap_norm_mean": float(torch.linalg.vector_norm(context_gap, ord=2, dim=-1).mean().cpu().item()) if int(context_gap.numel()) else 0.0,
            "compact_summary_nan_count": int(torch.isnan(compact_values).sum().cpu().item()),
            "compact_summary_inf_count": int(torch.isinf(compact_values).sum().cpu().item()),
            "compact_summary_min": float(compact_values.min().cpu().item()) if int(compact_values.numel()) else 0.0,
            "compact_summary_max": float(compact_values.max().cpu().item()) if int(compact_values.numel()) else 0.0,
            "compact_summary_mean": float(compact_values.mean().cpu().item()) if int(compact_values.numel()) else 0.0,
            "candidate_down_risk_mean": float(down_risk.mean().cpu().item()) if int(down_risk.numel()) else 0.0,
            "candidate_down_risk_max": float(down_risk.max().cpu().item()) if int(down_risk.numel()) else 0.0,
            "candidate_down_risk_nonzero_rate": float((down_risk > 0.0).to(dtype=torch.float32).mean().cpu().item()) if int(down_risk.numel()) else 0.0,
            "release_readiness_mean": float(release_readiness.mean().cpu().item()) if int(release_readiness.numel()) else 0.0,
            "release_readiness_nonzero_rate": float((release_readiness > 0.0).to(dtype=torch.float32).mean().cpu().item()) if int(release_readiness.numel()) else 0.0,
            "queue_wait_candidate_nan_count": int(torch.isnan(queue_wait_candidate.detach().float()).sum().cpu().item()),
            "queue_wait_candidate_inf_count": int(torch.isinf(queue_wait_candidate.detach().float()).sum().cpu().item()),
            "logits_nan_count": int(torch.isnan(logits).sum().detach().cpu().item()),
            "logits_inf_count": int(torch.isinf(logits).sum().detach().cpu().item()),
        }
        return {
            "logits": logits,
            "attention_logits": logits,
            "policy_logits": logits,
            "raw_logits": policy_logit_result["raw_logits"],
            "centered_logits": policy_logit_result["centered_logits"],
            "movement_upstream_emb": upstream_emb,
            "movement_downstream_emb": downstream_emb,
            "movement_semantic_emb": movement_semantic_emb,
            "served_context": served_context,
            "unserved_context": unserved_context,
            "queue_wait_candidate": queue_wait_candidate,
            "compact_summary_lite": compact_summary_lite,
            "compact_candidate_summary": compact_summary,
            "candidate_scorer_input": candidate_scorer_input,
            "candidate_context": served_context,
            "unserved_candidate_context": unserved_context,
            "final_attention_mask": valid_relation,
            "unserved_attention_mask": valid_unserved,
            "diagnostics": diagnostics,
        }


class M18PhaseCentricDualMovementFusionQualityRankerActor(M18PhaseCentricDualMovementFusionQueueWaitHybridActor):
    """v41 queue/wait actor that scores candidates with the full compact traffic summary."""

    actor_arch = PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V3_QUALITY_RANKER_ARCH

    def __init__(
        self,
        *,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
        compact_summary_version: str | None = COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION,
        candidate_feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(
            movement_token_dim=movement_token_dim,
            candidate_feature_dim=candidate_feature_dim,
            hidden_dim=hidden_dim,
            candidate_movement_context_dim=candidate_movement_context_dim,
            compact_summary_version=compact_summary_version,
            candidate_feature_names=candidate_feature_names,
        )
        self.compact_summary_lite_dim = len(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES)
        self.candidate_scorer = nn.Sequential(
            nn.Linear(64 + self.queue_wait_dim + self.compact_summary_lite_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )


class M18PhaseCentricDualMovementFusionPressureAnchorActor(M18PhaseCentricDualMovementFusionQueueWaitHybridActor):
    """v44 actor with an explicit pressure anchor plus a bounded learned residual."""

    actor_arch = PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V4_PRESSURE_ANCHOR_ARCH

    def __init__(
        self,
        *,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
        compact_summary_version: str | None = COMPACT_CANDIDATE_TRAFFIC_SUMMARY_DISABLED,
        pressure_anchor_gain: float = DEFAULT_PRESSURE_ANCHOR_GAIN,
        pressure_anchor_residual_cap: float = DEFAULT_PRESSURE_ANCHOR_RESIDUAL_CAP,
        pressure_anchor_profile: str | None = DEFAULT_PRESSURE_ANCHOR_PROFILE,
        pressure_anchor_cap: float = DEFAULT_PRESSURE_ANCHOR_CAP,
        pressure_anchor_gate_threshold: float = DEFAULT_PRESSURE_ANCHOR_GATE_THRESHOLD,
        actor_context_dim: int = 0,
        candidate_feature_names: list[str] | tuple[str, ...] | None = None,
        residual_calibration_temperature: float = 1.0,
        residual_saturation_threshold: float = 0.95,
    ) -> None:
        super().__init__(
            movement_token_dim=movement_token_dim,
            candidate_feature_dim=candidate_feature_dim,
            hidden_dim=hidden_dim,
            candidate_movement_context_dim=candidate_movement_context_dim,
            compact_summary_version=COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION,
            candidate_feature_names=candidate_feature_names,
        )
        self.compact_summary_version = normalize_compact_candidate_traffic_summary_version(compact_summary_version)
        self.pressure_anchor_profile = normalize_pressure_anchor_profile(pressure_anchor_profile)
        self.pressure_anchor_gain = float(pressure_anchor_gain)
        self.pressure_anchor_residual_cap = float(pressure_anchor_residual_cap)
        self.pressure_anchor_cap = float(pressure_anchor_cap)
        self.pressure_anchor_gate_threshold = float(pressure_anchor_gate_threshold)
        self.actor_context_dim = int(actor_context_dim or 0)
        if self.pressure_anchor_gain < 0.0:
            raise ValueError("pressure_anchor_gain must be non-negative.")
        if self.pressure_anchor_residual_cap < 0.0:
            raise ValueError("pressure_anchor_residual_cap must be non-negative.")
        if self.pressure_anchor_cap < 0.0:
            raise ValueError("pressure_anchor_cap must be non-negative.")
        if self.pressure_anchor_gate_threshold < 0.0:
            raise ValueError("pressure_anchor_gate_threshold must be non-negative.")
        if self.actor_context_dim < 0:
            raise ValueError("actor_context_dim must be non-negative.")
        self.pressure_scalar_dim = self.queue_wait_dim + 2
        self.candidate_scorer = nn.Sequential(
            nn.Linear(64 + self.pressure_scalar_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.actor_context_scorer = None
        if self.actor_context_dim > 0:
            self.actor_context_scorer = nn.Sequential(
                nn.Linear(self.pressure_scalar_dim + self.actor_context_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.actor_context_scorer[-1].weight)
            nn.init.zeros_(self.actor_context_scorer[-1].bias)

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        movement_token_mask: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        candidate_movement_context: torch.Tensor | None = None,
        actor_context: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _validate_actor_shapes(
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
            candidate_movement_mask=candidate_movement_mask,
        )
        tokens = movement_tokens.float()
        candidates = cand_feat.float()
        if int(tokens.shape[-1]) != 6:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v4_pressure_anchor forward requires movement_tokens last dim 6, "
                f"got {tokens.shape[-1]}."
            )
        if int(candidates.shape[-1]) < self.queue_wait_dim:
            raise ValueError(
                "phase_centric_dual_movement_fusion_v4_pressure_anchor forward requires cand_feat last dim >= 4, "
                f"got {candidates.shape[-1]}."
            )
        token_mask = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
        candidate_mask = cand_mask.to(device=tokens.device, dtype=torch.bool)
        relation_mask = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)
        valid_relation = relation_mask & token_mask[:, None, :]
        valid_unserved = (~relation_mask) & token_mask[:, None, :]

        upstream_emb = self.upstream_demand_encoder(tokens[..., :4])
        downstream_emb = self.downstream_condition_encoder(tokens[..., 4:6])
        movement_semantic_emb = self.movement_semantic_fusion(torch.cat([upstream_emb, downstream_emb], dim=-1))
        served_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_relation[..., None], dim=2)
        unserved_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_unserved[..., None], dim=2)
        queue_wait_candidate = self._extract_queue_wait_candidate(candidates)
        served_pressure_sum = queue_wait_candidate[..., 0] + queue_wait_candidate[..., 1]
        unserved_pressure_sum = queue_wait_candidate[..., 2] + queue_wait_candidate[..., 3]
        pressure_scalar_features = torch.cat(
            [
                queue_wait_candidate,
                served_pressure_sum.unsqueeze(-1),
                unserved_pressure_sum.unsqueeze(-1),
            ],
            dim=-1,
        )
        candidate_scorer_input = torch.cat(
            [served_context, unserved_context, pressure_scalar_features], dim=-1
        )
        residual_raw_logits = self.candidate_scorer(candidate_scorer_input).squeeze(-1)
        bounded_residual_logits = self.pressure_anchor_residual_cap * torch.tanh(residual_raw_logits)
        actor_context_residual_logits = torch.zeros_like(bounded_residual_logits)
        actor_context_used = False
        actor_context_shape = "[]"
        if self.actor_context_dim > 0:
            if actor_context is None:
                actor_context_tensor = torch.zeros(
                    (int(tokens.shape[0]), int(self.actor_context_dim)),
                    device=tokens.device,
                    dtype=tokens.dtype,
                )
            else:
                actor_context_tensor = actor_context.to(device=tokens.device, dtype=tokens.dtype)
                if actor_context_tensor.shape != (int(tokens.shape[0]), int(self.actor_context_dim)):
                    raise ValueError(
                        "actor_context must have shape [N, actor_context_dim], "
                        f"got {tuple(actor_context_tensor.shape)} for N={int(tokens.shape[0])}, "
                        f"actor_context_dim={int(self.actor_context_dim)}."
                    )
                actor_context_used = True
            actor_context_tensor = torch.nan_to_num(actor_context_tensor, nan=0.0, posinf=1.0, neginf=-1.0)
            actor_context_shape = _shape(actor_context_tensor)
            actor_context_expanded = actor_context_tensor[:, None, :].expand(
                -1,
                int(pressure_scalar_features.shape[1]),
                -1,
            )
            actor_context_scorer_input = torch.cat(
                [pressure_scalar_features, actor_context_expanded],
                dim=-1,
            )
            actor_context_raw_logits = self.actor_context_scorer(actor_context_scorer_input).squeeze(-1)
            actor_context_residual_logits = self.pressure_anchor_residual_cap * torch.tanh(actor_context_raw_logits)
        compact_summary = compute_compact_candidate_traffic_summary(
            movement_tokens=tokens,
            movement_token_mask=token_mask,
            candidate_movement_mask=relation_mask,
        ).to(device=served_context.device, dtype=served_context.dtype)
        compact_release_anchor_raw = torch.nan_to_num(
            0.70 * compact_summary[..., 4]
            + 0.20 * compact_summary[..., 0]
            - 0.20 * compact_summary[..., 2],
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp(-1.0, 1.0)
        upstream_need = (
            0.30 * tokens[..., 0]
            + 0.30 * tokens[..., 1]
            + 0.20 * tokens[..., 3]
            + 0.20 * tokens[..., 2]
        ).clamp(0.0, 1.0) * token_mask.to(device=tokens.device, dtype=tokens.dtype)
        traffic_pressure_gate = upstream_need.max(dim=1).values if upstream_need.numel() else upstream_need.new_zeros((tokens.shape[0],))
        candidate_mask_f = candidate_mask.to(device=compact_release_anchor_raw.device, dtype=compact_release_anchor_raw.dtype)
        valid_candidate_count = candidate_mask_f.sum(dim=1)
        raw_min = compact_release_anchor_raw.masked_fill(~candidate_mask, float("inf")).amin(dim=1)
        raw_max = compact_release_anchor_raw.masked_fill(~candidate_mask, -float("inf")).amax(dim=1)
        compact_anchor_range = torch.nan_to_num(raw_max - raw_min, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        compact_anchor_mean = (compact_release_anchor_raw * candidate_mask_f).sum(dim=1) / valid_candidate_count.clamp_min(1.0)
        compact_anchor_active_tls = (valid_candidate_count > 1.0) & (traffic_pressure_gate >= float(self.pressure_anchor_gate_threshold)) & (compact_anchor_range > 1.0e-6)
        compact_anchor_centered = compact_release_anchor_raw - compact_anchor_mean[:, None]
        compact_anchor_normalized = torch.nan_to_num(
            self.pressure_anchor_gain * self.pressure_anchor_cap * compact_anchor_centered / (compact_anchor_range[:, None] + 1.0e-6),
            nan=0.0,
            posinf=float(self.pressure_anchor_cap),
            neginf=-float(self.pressure_anchor_cap),
        ).clamp(-float(self.pressure_anchor_cap), float(self.pressure_anchor_cap))
        compact_anchor_active = compact_anchor_active_tls[:, None] & candidate_mask
        compact_release_anchor_logits = torch.where(compact_anchor_active, compact_anchor_normalized, torch.zeros_like(compact_anchor_normalized))
        if self.pressure_anchor_profile == PRESSURE_ANCHOR_PROFILE_SERVED_PRESSURE_SUM_V1:
            pressure_anchor_logits = self.pressure_anchor_gain * served_pressure_sum
            compact_release_anchor_logits = torch.zeros_like(pressure_anchor_logits)
            compact_anchor_active = torch.zeros_like(candidate_mask, dtype=torch.bool)
        elif self.pressure_anchor_profile == PRESSURE_ANCHOR_PROFILE_COMPACT_RELEASE_V1:
            pressure_anchor_logits = compact_release_anchor_logits
        else:
            raise ValueError(f"Unsupported pressure_anchor_profile={self.pressure_anchor_profile!r}.")
        pre_centered_logits = pressure_anchor_logits + bounded_residual_logits + actor_context_residual_logits
        policy_logit_result = bounded_centered_softsign_policy_logits(pre_centered_logits, candidate_mask)
        logits = policy_logit_result["policy_logits"]

        served_norm = torch.linalg.vector_norm(served_context.detach().float(), ord=2, dim=-1)
        unserved_norm = torch.linalg.vector_norm(unserved_context.detach().float(), ord=2, dim=-1)
        context_gap = served_context.detach().float() - unserved_context.detach().float()
        context_cosine = torch.nn.functional.cosine_similarity(
            served_context.detach().float(),
            unserved_context.detach().float(),
            dim=-1,
            eps=1.0e-8,
        )
        compact_summary = compute_compact_candidate_traffic_summary(
            movement_tokens=tokens,
            movement_token_mask=token_mask,
            candidate_movement_mask=relation_mask,
        ).to(device=served_context.device, dtype=served_context.dtype)
        diagnostics = {
            "actor_arch": self.actor_arch,
            "attention_direction": "phase_candidate_pressure_anchor_bounded_residual",
            "decentralized_actor_input_only": True,
            "candidate_scalar_used_in_logits": True,
            "movement_token_dim": int(tokens.shape[-1]),
            "candidate_feature_dim": int(candidates.shape[-1]),
            "pressure_scalar_dim": int(self.pressure_scalar_dim),
            "queue_wait_candidate_dim": int(self.queue_wait_dim),
            "queue_wait_feature_source": str(self.queue_wait_feature_source),
            "queue_wait_field_names": list(self.queue_wait_resolved_field_names),
            "queue_wait_field_indices": [int(value) for value in self.queue_wait_feature_indices],
            "candidate_feature_names": list(self.candidate_feature_names),
            "actor_context_dim": int(self.actor_context_dim),
            "actor_context_used": bool(actor_context_used),
            "actor_context_shape": actor_context_shape,
            "pressure_anchor_gain": float(self.pressure_anchor_gain),
            "pressure_anchor_residual_cap": float(self.pressure_anchor_residual_cap),
            "pressure_anchor_profile": self.pressure_anchor_profile,
            "pressure_anchor_cap": float(self.pressure_anchor_cap),
            "pressure_anchor_gate_threshold": float(self.pressure_anchor_gate_threshold),
            "compact_summary_version": self.compact_summary_version,
            "compact_summary_enabled": False,
            "compact_summary_dim": int(len(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES)),
            "movement_tokens_shape": _shape(tokens),
            "cand_feat_shape": _shape(candidates),
            "candidate_movement_mask_shape": _shape(relation_mask),
            "movement_semantic_emb_shape": _shape(movement_semantic_emb),
            "served_context_shape": _shape(served_context),
            "unserved_context_shape": _shape(unserved_context),
            "queue_wait_candidate_shape": _shape(queue_wait_candidate),
            "pressure_scalar_features_shape": _shape(pressure_scalar_features),
            "candidate_scorer_input_shape": _shape(candidate_scorer_input),
            "logits_shape": _shape(logits),
            "bounded_policy_logit_enabled": True,
            "raw_top2_margin": float(policy_logit_result["raw_top2_margin"].detach().float().mean().cpu().item()),
            "policy_top2_margin": float(policy_logit_result["policy_top2_margin"].detach().float().mean().cpu().item()),
            "raw_logit_abs_max": float(policy_logit_result["raw_logit_abs_max"]),
            "policy_logit_abs_max": float(policy_logit_result["policy_logit_abs_max"]),
            "ranking_preserved": bool(policy_logit_result["ranking_preserved"]),
            "greedy_action_preserved": bool(policy_logit_result["greedy_action_preserved"]),
            "invalid_candidate_count": int((~candidate_mask).sum().detach().cpu().item()),
            "empty_served_candidate_count": int((~valid_relation.any(dim=2)).sum().detach().cpu().item()),
            "empty_unserved_candidate_count": int((~valid_unserved.any(dim=2)).sum().detach().cpu().item()),
            "served_context_norm_mean": float(served_norm.mean().cpu().item()) if int(served_norm.numel()) else 0.0,
            "unserved_context_norm_mean": float(unserved_norm.mean().cpu().item()) if int(unserved_norm.numel()) else 0.0,
            "fusion_context_cosine_mean": float(context_cosine.mean().cpu().item()) if int(context_cosine.numel()) else 0.0,
            "fusion_context_gap_norm_mean": float(torch.linalg.vector_norm(context_gap, ord=2, dim=-1).mean().cpu().item()) if int(context_gap.numel()) else 0.0,
            "pressure_anchor_logit_mean": float(pressure_anchor_logits.detach().float().mean().cpu().item()) if int(pressure_anchor_logits.numel()) else 0.0,
            "compact_release_anchor_raw_mean": float(compact_release_anchor_raw.detach().float().mean().cpu().item()) if int(compact_release_anchor_raw.numel()) else 0.0,
            "compact_release_anchor_logit_abs_max": float(compact_release_anchor_logits.detach().float().abs().max().cpu().item()) if int(compact_release_anchor_logits.numel()) else 0.0,
            "compact_anchor_active_rate": float(compact_anchor_active.detach().float().mean().cpu().item()) if int(compact_anchor_active.numel()) else 0.0,
            "compact_anchor_range_mean": float(compact_anchor_range.detach().float().mean().cpu().item()) if int(compact_anchor_range.numel()) else 0.0,
            "traffic_pressure_gate_mean": float(traffic_pressure_gate.detach().float().mean().cpu().item()) if int(traffic_pressure_gate.numel()) else 0.0,
            "traffic_pressure_gate_max": float(traffic_pressure_gate.detach().float().max().cpu().item()) if int(traffic_pressure_gate.numel()) else 0.0,
            "bounded_residual_abs_max": float(bounded_residual_logits.detach().float().abs().max().cpu().item()) if int(bounded_residual_logits.numel()) else 0.0,
            "actor_context_residual_abs_max": float(actor_context_residual_logits.detach().float().abs().max().cpu().item()) if int(actor_context_residual_logits.numel()) else 0.0,
            "actor_context_residual_mean": float(actor_context_residual_logits.detach().float().mean().cpu().item()) if int(actor_context_residual_logits.numel()) else 0.0,
            "served_pressure_sum_mean": float(served_pressure_sum.detach().float().mean().cpu().item()) if int(served_pressure_sum.numel()) else 0.0,
            "unserved_pressure_sum_mean": float(unserved_pressure_sum.detach().float().mean().cpu().item()) if int(unserved_pressure_sum.numel()) else 0.0,
            "logits_nan_count": int(torch.isnan(logits).sum().detach().cpu().item()),
            "logits_inf_count": int(torch.isinf(logits).sum().detach().cpu().item()),
        }
        return {
            "logits": logits,
            "attention_logits": logits,
            "policy_logits": logits,
            "raw_logits": policy_logit_result["raw_logits"],
            "centered_logits": policy_logit_result["centered_logits"],
            "pre_centered_logits": pre_centered_logits,
            "pressure_anchor_logits": pressure_anchor_logits,
            "compact_release_anchor_raw": compact_release_anchor_raw,
            "compact_release_anchor_logit": compact_release_anchor_logits,
            "traffic_pressure_gate": traffic_pressure_gate,
            "compact_anchor_active": compact_anchor_active.to(dtype=pressure_anchor_logits.dtype),
            "bounded_residual_logits": bounded_residual_logits,
            "actor_context_residual_logits": actor_context_residual_logits,
            "residual_raw_logits": residual_raw_logits,
            "served_pressure_sum": served_pressure_sum,
            "unserved_pressure_sum": unserved_pressure_sum,
            "pressure_scalar_features": pressure_scalar_features,
            "movement_upstream_emb": upstream_emb,
            "movement_downstream_emb": downstream_emb,
            "movement_semantic_emb": movement_semantic_emb,
            "served_context": served_context,
            "unserved_context": unserved_context,
            "queue_wait_candidate": queue_wait_candidate,
            "compact_candidate_summary": compact_summary,
            "candidate_scorer_input": candidate_scorer_input,
            "candidate_context": served_context,
            "unserved_candidate_context": unserved_context,
            "final_attention_mask": valid_relation,
            "unserved_attention_mask": valid_unserved,
            "diagnostics": diagnostics,
        }


class M18PhaseCentricDualMovementFusionGlobalContextActor(M18PhaseCentricDualMovementFusionPressureAnchorActor):
    """Pressure-anchor actor with a learnable global-context residual branch."""

    actor_arch = PHASE_CENTRIC_DUAL_MOVEMENT_FUSION_V5_GLOBAL_CONTEXT_ARCH

    def __init__(
        self,
        *,
        actor_context_dim: int,
        **kwargs: Any,
    ) -> None:
        if int(actor_context_dim) <= 0:
            raise ValueError("actor_context_dim must be positive for the global-context actor.")
        super().__init__(actor_context_dim=int(actor_context_dim), **kwargs)


class M18PhaseCentricActionConditionedDynamicsActor(M18PhaseCentricDualMovementFusionPressureAnchorActor):
    """v54 actor that scores candidates from learned action-consequence embeddings."""

    actor_arch = PHASE_CENTRIC_ACTION_CONDITIONED_DYNAMICS_ARCH

    def __init__(
        self,
        *,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        candidate_movement_context_dim: int = 0,
        compact_summary_version: str | None = COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION,
        pressure_anchor_gain: float = DEFAULT_PRESSURE_ANCHOR_GAIN,
        pressure_anchor_residual_cap: float = DEFAULT_PRESSURE_ANCHOR_RESIDUAL_CAP,
        pressure_anchor_profile: str | None = DEFAULT_PRESSURE_ANCHOR_PROFILE,
        pressure_anchor_cap: float = DEFAULT_PRESSURE_ANCHOR_CAP,
        pressure_anchor_gate_threshold: float = DEFAULT_PRESSURE_ANCHOR_GATE_THRESHOLD,
        actor_context_dim: int = 0,
        candidate_feature_names: list[str] | tuple[str, ...] | None = None,
        residual_calibration_temperature: float = 1.0,
        residual_saturation_threshold: float = 0.95,
    ) -> None:
        super().__init__(
            movement_token_dim=movement_token_dim,
            candidate_feature_dim=candidate_feature_dim,
            hidden_dim=hidden_dim,
            candidate_movement_context_dim=candidate_movement_context_dim,
            compact_summary_version=compact_summary_version,
            pressure_anchor_gain=pressure_anchor_gain,
            pressure_anchor_residual_cap=pressure_anchor_residual_cap,
            pressure_anchor_profile=pressure_anchor_profile,
            pressure_anchor_cap=pressure_anchor_cap,
            pressure_anchor_gate_threshold=pressure_anchor_gate_threshold,
            actor_context_dim=actor_context_dim,
            candidate_feature_names=candidate_feature_names,
        )
        self.residual_calibration_temperature = float(residual_calibration_temperature)
        if (
            not math.isfinite(self.residual_calibration_temperature)
            or self.residual_calibration_temperature <= 0.0
        ):
            raise ValueError("residual_calibration_temperature must be finite and positive.")
        self.residual_saturation_threshold = float(residual_saturation_threshold)
        if (
            not math.isfinite(self.residual_saturation_threshold)
            or self.residual_saturation_threshold < 0.0
        ):
            raise ValueError("residual_saturation_threshold must be finite and non-negative.")
        self.compact_summary_full_dim = len(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES)
        self.consequence_feature_dim = self.pressure_scalar_dim + self.compact_summary_full_dim
        self.consequence_embedding_dim = 32
        consequence_input_dim = 64 + self.consequence_feature_dim + int(self.actor_context_dim)
        self.candidate_consequence_encoder = nn.Sequential(
            nn.Linear(consequence_input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.consequence_embedding_dim),
            nn.ReLU(),
        )
        self.candidate_scorer = nn.Sequential(
            nn.Linear(self.consequence_embedding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.candidate_dynamics_head = nn.Sequential(
            nn.Linear(self.consequence_embedding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 4),
            nn.Tanh(),
        )

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        movement_token_mask: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        candidate_movement_context: torch.Tensor | None = None,
        actor_context: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _validate_actor_shapes(
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
            candidate_movement_mask=candidate_movement_mask,
        )
        tokens = movement_tokens.float()
        candidates = cand_feat.float()
        if int(tokens.shape[-1]) != 6:
            raise ValueError(
                "phase_centric_action_conditioned_dynamics_v1 forward requires movement_tokens last dim 6, "
                f"got {tokens.shape[-1]}."
            )
        if int(candidates.shape[-1]) < self.queue_wait_dim:
            raise ValueError(
                "phase_centric_action_conditioned_dynamics_v1 forward requires cand_feat last dim >= 4, "
                f"got {candidates.shape[-1]}."
            )
        token_mask = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
        candidate_mask = cand_mask.to(device=tokens.device, dtype=torch.bool)
        relation_mask = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)
        valid_relation = relation_mask & token_mask[:, None, :]
        valid_unserved = (~relation_mask) & token_mask[:, None, :]

        upstream_emb = self.upstream_demand_encoder(tokens[..., :4])
        downstream_emb = self.downstream_condition_encoder(tokens[..., 4:6])
        movement_semantic_emb = self.movement_semantic_fusion(torch.cat([upstream_emb, downstream_emb], dim=-1))
        served_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_relation[..., None], dim=2)
        unserved_context = _attention_masked_mean(movement_semantic_emb[:, None, :, :], valid_unserved[..., None], dim=2)
        queue_wait_candidate = self._extract_queue_wait_candidate(candidates)
        served_pressure_sum = queue_wait_candidate[..., 0] + queue_wait_candidate[..., 1]
        unserved_pressure_sum = queue_wait_candidate[..., 2] + queue_wait_candidate[..., 3]
        pressure_scalar_features = torch.cat(
            [
                queue_wait_candidate,
                served_pressure_sum.unsqueeze(-1),
                unserved_pressure_sum.unsqueeze(-1),
            ],
            dim=-1,
        )
        compact_summary = compute_compact_candidate_traffic_summary(
            movement_tokens=tokens,
            movement_token_mask=token_mask,
            candidate_movement_mask=relation_mask,
        ).to(device=served_context.device, dtype=served_context.dtype)
        candidate_consequence_features = torch.cat([pressure_scalar_features, compact_summary], dim=-1)
        consequence_parts = [served_context, unserved_context, candidate_consequence_features]
        actor_context_used = False
        actor_context_shape = "[]"
        if self.actor_context_dim > 0:
            if actor_context is None:
                actor_context_tensor = torch.zeros(
                    (int(tokens.shape[0]), int(self.actor_context_dim)),
                    device=tokens.device,
                    dtype=tokens.dtype,
                )
            else:
                actor_context_tensor = actor_context.to(device=tokens.device, dtype=tokens.dtype)
                if actor_context_tensor.shape != (int(tokens.shape[0]), int(self.actor_context_dim)):
                    raise ValueError(
                        "actor_context must have shape [N, actor_context_dim], "
                        f"got {tuple(actor_context_tensor.shape)} for N={int(tokens.shape[0])}, "
                        f"actor_context_dim={int(self.actor_context_dim)}."
                    )
                actor_context_used = True
            actor_context_tensor = torch.nan_to_num(actor_context_tensor, nan=0.0, posinf=1.0, neginf=-1.0)
            actor_context_shape = _shape(actor_context_tensor)
            consequence_parts.append(
                actor_context_tensor[:, None, :].expand(-1, int(candidate_mask.shape[1]), -1)
            )
        consequence_input = torch.cat(consequence_parts, dim=-1)
        candidate_consequence_embedding = self.candidate_consequence_encoder(consequence_input)
        residual_raw_logits = self.candidate_scorer(candidate_consequence_embedding).squeeze(-1)
        calibrated_residual_raw_logits = residual_raw_logits / float(self.residual_calibration_temperature)
        bounded_residual_logits = self.pressure_anchor_residual_cap * torch.tanh(calibrated_residual_raw_logits)
        candidate_dynamics_pred = self.candidate_dynamics_head(candidate_consequence_embedding)

        compact_release_anchor_raw = torch.nan_to_num(
            0.70 * compact_summary[..., 4]
            + 0.20 * compact_summary[..., 0]
            - 0.20 * compact_summary[..., 2],
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp(-1.0, 1.0)
        upstream_need = (
            0.30 * tokens[..., 0]
            + 0.30 * tokens[..., 1]
            + 0.20 * tokens[..., 3]
            + 0.20 * tokens[..., 2]
        ).clamp(0.0, 1.0) * token_mask.to(device=tokens.device, dtype=tokens.dtype)
        traffic_pressure_gate = upstream_need.max(dim=1).values if upstream_need.numel() else upstream_need.new_zeros((tokens.shape[0],))
        candidate_mask_f = candidate_mask.to(device=compact_release_anchor_raw.device, dtype=compact_release_anchor_raw.dtype)
        valid_candidate_count = candidate_mask_f.sum(dim=1)
        raw_min = compact_release_anchor_raw.masked_fill(~candidate_mask, float("inf")).amin(dim=1)
        raw_max = compact_release_anchor_raw.masked_fill(~candidate_mask, -float("inf")).amax(dim=1)
        compact_anchor_range = torch.nan_to_num(raw_max - raw_min, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        compact_anchor_mean = (compact_release_anchor_raw * candidate_mask_f).sum(dim=1) / valid_candidate_count.clamp_min(1.0)
        compact_anchor_active_tls = (
            (valid_candidate_count > 1.0)
            & (traffic_pressure_gate >= float(self.pressure_anchor_gate_threshold))
            & (compact_anchor_range > 1.0e-6)
        )
        compact_anchor_centered = compact_release_anchor_raw - compact_anchor_mean[:, None]
        compact_anchor_normalized = torch.nan_to_num(
            self.pressure_anchor_gain * self.pressure_anchor_cap * compact_anchor_centered / (compact_anchor_range[:, None] + 1.0e-6),
            nan=0.0,
            posinf=float(self.pressure_anchor_cap),
            neginf=-float(self.pressure_anchor_cap),
        ).clamp(-float(self.pressure_anchor_cap), float(self.pressure_anchor_cap))
        compact_anchor_active = compact_anchor_active_tls[:, None] & candidate_mask
        compact_release_anchor_logits = torch.where(compact_anchor_active, compact_anchor_normalized, torch.zeros_like(compact_anchor_normalized))
        if self.pressure_anchor_profile == PRESSURE_ANCHOR_PROFILE_SERVED_PRESSURE_SUM_V1:
            pressure_anchor_logits = self.pressure_anchor_gain * served_pressure_sum
            compact_release_anchor_logits = torch.zeros_like(pressure_anchor_logits)
            compact_anchor_active = torch.zeros_like(candidate_mask, dtype=torch.bool)
        elif self.pressure_anchor_profile == PRESSURE_ANCHOR_PROFILE_COMPACT_RELEASE_V1:
            pressure_anchor_logits = compact_release_anchor_logits
        else:
            raise ValueError(f"Unsupported pressure_anchor_profile={self.pressure_anchor_profile!r}.")
        pre_centered_logits = pressure_anchor_logits + bounded_residual_logits
        policy_logit_result = bounded_centered_softsign_policy_logits(pre_centered_logits, candidate_mask)
        logits = policy_logit_result["policy_logits"]

        compact_values = compact_summary.detach().float()
        down_risk = compact_values[..., 3] if int(compact_values.shape[-1]) > 3 else compact_values.new_zeros(candidate_mask.shape)
        release_readiness = compact_values[..., 4] if int(compact_values.shape[-1]) > 4 else compact_values.new_zeros(candidate_mask.shape)
        valid_dynamics = candidate_dynamics_pred.detach().float().masked_select(candidate_mask[..., None].expand_as(candidate_dynamics_pred))
        valid_bounded_residual = bounded_residual_logits.detach().float().masked_select(candidate_mask)
        bounded_residual_abs_mean = float(valid_bounded_residual.abs().mean().cpu().item()) if int(valid_bounded_residual.numel()) else 0.0
        residual_saturation_rate = (
            float(
                (
                    valid_bounded_residual.abs()
                    >= float(self.residual_saturation_threshold)
                ).float().mean().cpu().item()
            )
            if int(valid_bounded_residual.numel())
            else 0.0
        )
        diagnostics = {
            "actor_arch": self.actor_arch,
            "attention_direction": "phase_candidate_action_conditioned_dynamics",
            "decentralized_actor_input_only": True,
            "action_conditioned_consequence_encoder": True,
            "downstream_risk_enters_logits": True,
            "candidate_scalar_used_in_logits": True,
            "movement_token_dim": int(tokens.shape[-1]),
            "candidate_feature_dim": int(candidates.shape[-1]),
            "pressure_scalar_dim": int(self.pressure_scalar_dim),
            "consequence_feature_dim": int(self.consequence_feature_dim),
            "consequence_embedding_dim": int(self.consequence_embedding_dim),
            "queue_wait_feature_source": str(self.queue_wait_feature_source),
            "queue_wait_field_names": list(self.queue_wait_resolved_field_names),
            "queue_wait_field_indices": [int(value) for value in self.queue_wait_feature_indices],
            "candidate_feature_names": list(self.candidate_feature_names),
            "actor_context_dim": int(self.actor_context_dim),
            "actor_context_used": bool(actor_context_used),
            "actor_context_shape": actor_context_shape,
            "pressure_anchor_gain": float(self.pressure_anchor_gain),
            "pressure_anchor_residual_cap": float(self.pressure_anchor_residual_cap),
            "pressure_anchor_profile": self.pressure_anchor_profile,
            "pressure_anchor_cap": float(self.pressure_anchor_cap),
            "compact_summary_version": self.compact_summary_version,
            "residual_calibration_temperature": float(self.residual_calibration_temperature),
            "residual_saturation_threshold": float(self.residual_saturation_threshold),
            "compact_summary_enabled": True,
            "compact_summary_dim": int(self.compact_summary_full_dim),
            "movement_tokens_shape": _shape(tokens),
            "cand_feat_shape": _shape(candidates),
            "candidate_movement_mask_shape": _shape(relation_mask),
            "candidate_consequence_features_shape": _shape(candidate_consequence_features),
            "candidate_consequence_embedding_shape": _shape(candidate_consequence_embedding),
            "candidate_dynamics_pred_shape": _shape(candidate_dynamics_pred),
            "candidate_dynamics_pred_dim": 4,
            "logits_shape": _shape(logits),
            "raw_top2_margin": float(policy_logit_result["raw_top2_margin"].detach().float().mean().cpu().item()),
            "policy_top2_margin": float(policy_logit_result["policy_top2_margin"].detach().float().mean().cpu().item()),
            "raw_logit_abs_max": float(policy_logit_result["raw_logit_abs_max"]),
            "policy_logit_abs_max": float(policy_logit_result["policy_logit_abs_max"]),
            "ranking_preserved": bool(policy_logit_result["ranking_preserved"]),
            "greedy_action_preserved": bool(policy_logit_result["greedy_action_preserved"]),
            "invalid_candidate_count": int((~candidate_mask).sum().detach().cpu().item()),
            "empty_served_candidate_count": int((~valid_relation.any(dim=2)).sum().detach().cpu().item()),
            "candidate_down_risk_mean": float(down_risk.mean().cpu().item()) if int(down_risk.numel()) else 0.0,
            "candidate_down_risk_max": float(down_risk.max().cpu().item()) if int(down_risk.numel()) else 0.0,
            "release_readiness_mean": float(release_readiness.mean().cpu().item()) if int(release_readiness.numel()) else 0.0,
            "bounded_residual_abs_max": float(bounded_residual_logits.detach().float().abs().max().cpu().item()) if int(bounded_residual_logits.numel()) else 0.0,
            "bounded_residual_abs_mean": bounded_residual_abs_mean,
            "residual_saturation_rate": residual_saturation_rate,
            "pressure_anchor_logit_mean": float(pressure_anchor_logits.detach().float().mean().cpu().item()) if int(pressure_anchor_logits.numel()) else 0.0,
            "compact_anchor_active_rate": float(compact_anchor_active.detach().float().mean().cpu().item()) if int(compact_anchor_active.numel()) else 0.0,
            "candidate_dynamics_pred_valid_mean": float(valid_dynamics.mean().cpu().item()) if int(valid_dynamics.numel()) else 0.0,
            "candidate_dynamics_pred_nan_count": int(torch.isnan(candidate_dynamics_pred).sum().detach().cpu().item()),
            "candidate_dynamics_pred_inf_count": int(torch.isinf(candidate_dynamics_pred).sum().detach().cpu().item()),
            "logits_nan_count": int(torch.isnan(logits).sum().detach().cpu().item()),
            "logits_inf_count": int(torch.isinf(logits).sum().detach().cpu().item()),
        }
        return {
            "logits": logits,
            "attention_logits": logits,
            "policy_logits": logits,
            "raw_logits": policy_logit_result["raw_logits"],
            "centered_logits": policy_logit_result["centered_logits"],
            "pre_centered_logits": pre_centered_logits,
            "pressure_anchor_logits": pressure_anchor_logits,
            "compact_release_anchor_raw": compact_release_anchor_raw,
            "compact_release_anchor_logit": compact_release_anchor_logits,
            "traffic_pressure_gate": traffic_pressure_gate,
            "compact_anchor_active": compact_anchor_active.to(dtype=pressure_anchor_logits.dtype),
            "bounded_residual_logits": bounded_residual_logits,
            "calibrated_residual_logits": bounded_residual_logits,
            "residual_raw_logits": residual_raw_logits,
            "calibrated_residual_raw_logits": calibrated_residual_raw_logits,
            "residual_saturation_threshold": torch.full_like(
                bounded_residual_logits,
                float(self.residual_saturation_threshold),
            ),
            "candidate_consequence_features": candidate_consequence_features,
            "candidate_consequence_embedding": candidate_consequence_embedding,
            "candidate_dynamics_pred": candidate_dynamics_pred,
            "served_pressure_sum": served_pressure_sum,
            "unserved_pressure_sum": unserved_pressure_sum,
            "pressure_scalar_features": pressure_scalar_features,
            "movement_upstream_emb": upstream_emb,
            "movement_downstream_emb": downstream_emb,
            "movement_semantic_emb": movement_semantic_emb,
            "served_context": served_context,
            "unserved_context": unserved_context,
            "queue_wait_candidate": queue_wait_candidate,
            "compact_candidate_summary": compact_summary,
            "candidate_scorer_input": consequence_input,
            "candidate_context": served_context,
            "unserved_candidate_context": unserved_context,
            "final_attention_mask": valid_relation,
            "unserved_attention_mask": valid_unserved,
            "diagnostics": diagnostics,
        }


class M18TransformerCentralizedCritic(nn.Module):
    """Centralized critic over intersection embeddings for CTDE training."""

    def __init__(
        self,
        *,
        state_dim: int,
        movement_token_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        critic_context_dim: int = 0,
        include_candidate_summary: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.critic_context_dim = int(critic_context_dim)
        self.include_candidate_summary = bool(include_candidate_summary)
        self._branch_scale_use_agent_mask = False
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if self.critic_context_dim < 0:
            raise ValueError(f"critic_context_dim must be non-negative, got {critic_context_dim}.")
        if self.num_heads <= 0 or self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                "num_heads must be positive and divide hidden_dim, "
                f"got hidden_dim={hidden_dim}, num_heads={num_heads}."
            )
        self.state_encoder = nn.Sequential(nn.Linear(int(state_dim), self.hidden_dim), nn.ReLU())
        self.movement_encoder = nn.Sequential(
            nn.Linear(int(movement_token_dim), self.hidden_dim),
            nn.ReLU(),
        )
        self.candidate_encoder = (
            nn.Sequential(
                nn.Linear(int(candidate_feature_dim), self.hidden_dim),
                nn.ReLU(),
            )
            if self.include_candidate_summary
            else None
        )
        self.critic_context_encoder = (
            nn.Sequential(
                nn.Linear(self.critic_context_dim, self.hidden_dim),
                nn.ReLU(),
            )
            if self.critic_context_dim > 0
            else None
        )
        local_source_count = 2 + int(self.candidate_encoder is not None)
        local_source_count += int(self.critic_context_encoder is not None)
        self.local_fusion = nn.Sequential(
            nn.Linear(local_source_count * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=2 * self.hidden_dim,
            dropout=0.0,
            activation="relu",
            batch_first=True,
        )
        self.central_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.value_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(
        self,
        *,
        state_feat: torch.Tensor,
        movement_tokens: torch.Tensor,
        movement_token_mask: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_mask: torch.Tensor,
        critic_context: torch.Tensor | None = None,
        agent_mask: torch.Tensor | None = None,
        critic_wait_total_transform: str = DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM,
        critic_wait_total_clip_value: float = DEFAULT_CRITIC_WAIT_TOTAL_CLIP_VALUE,
        critic_wait_total_scale_value: float = DEFAULT_CRITIC_WAIT_TOTAL_SCALE_VALUE,
        critic_state_scale_profile: str = DEFAULT_CRITIC_STATE_SCALE_PROFILE,
        critic_time_feature_profile: str = DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
        critic_total_feature_profile: str = DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
        critic_total_stop_reference: float | None = None,
        critic_total_wait_reference: float | None = None,
        current_sim_time: float | None = None,
        episode_begin_time: float | None = None,
        episode_end_time: float | None = None,
        diagnostics_detail: str = DEFAULT_CRITIC_DIAGNOSTICS_DETAIL,
    ) -> dict[str, Any]:
        normalized_diagnostics_detail = _normalize_critic_diagnostics_detail(diagnostics_detail)
        _validate_critic_shapes(
            state_feat=state_feat,
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
        )
        state = state_feat.float()
        critic_state, state_scale_stats = apply_critic_state_feature_scaling(
            state,
            critic_state_scale_profile=critic_state_scale_profile,
            critic_time_feature_profile=critic_time_feature_profile,
            critic_total_feature_profile=critic_total_feature_profile,
            critic_total_stop_reference=critic_total_stop_reference,
            critic_total_wait_reference=critic_total_wait_reference,
            current_sim_time=current_sim_time,
            episode_begin_time=episode_begin_time,
            episode_end_time=episode_end_time,
        )
        critic_state, wait_total_scale_stats = _apply_critic_wait_total_transform(
            critic_state,
            mode=critic_wait_total_transform,
            clip_value=critic_wait_total_clip_value,
            scale_value=critic_wait_total_scale_value,
        )
        tokens = movement_tokens.float()
        candidates = cand_feat.float()
        token_mask = movement_token_mask.to(device=state.device, dtype=torch.bool)
        candidate_mask = cand_mask.to(device=state.device, dtype=torch.bool)
        agent = (
            torch.ones(state.shape[0], device=state.device, dtype=torch.bool)
            if agent_mask is None
            else agent_mask.to(device=state.device, dtype=torch.bool).reshape(-1)
        )
        if agent.shape != (state.shape[0],):
            raise ValueError(f"agent_mask must have shape [N], got {tuple(agent.shape)}.")

        state_pre_activation = self.state_encoder[0](critic_state)
        state_emb = self.state_encoder[1](state_pre_activation)
        movement_emb = self.movement_encoder(_attention_masked_mean(tokens, token_mask, dim=1))
        fusion_sources = [
            ("state_part", state_emb),
            ("movement_part", movement_emb),
        ]
        if self.candidate_encoder is not None:
            candidate_emb = self.candidate_encoder(
                _attention_masked_mean(candidates, candidate_mask, dim=1)
            )
            fusion_sources.append(("candidate_part", candidate_emb))
        pre_alignment_fusion_sources = list(fusion_sources)
        context_shape = "[]"
        if self.critic_context_encoder is not None:
            context = _prepare_critic_context(
                critic_context=critic_context,
                n=state.shape[0],
                expected_dim=self.critic_context_dim,
                device=state.device,
            )
            context_shape = _shape(context)
            fusion_sources.append(("candidate_set_summary_part", self.critic_context_encoder(context.float())))
            pre_alignment_fusion_sources = list(fusion_sources)
        fusion_sources, branch_alignment_stats = _align_critic_branch_scales(
            fusion_sources=fusion_sources,
            row_mask=agent if self._branch_scale_use_agent_mask else None,
        )
        fusion_parts = [source for _, source in fusion_sources]
        critic_input = torch.cat(fusion_parts, dim=-1)
        local_embedding = self.local_fusion(critic_input)
        central_input = local_embedding.unsqueeze(0)
        central_context = self.central_encoder(
            central_input,
            src_key_padding_mask=(~agent).unsqueeze(0),
        ).squeeze(0)
        global_context = _attention_masked_mean(central_context, agent, dim=0)
        values = self.value_head(torch.cat([local_embedding, central_context], dim=-1)).squeeze(-1)
        values = values.masked_fill(~agent, -1.0e9)
        diagnostics = {
            "critic_arch": "m18_transformer_centralized_critic",
            "critic_uses_global_context": True,
            "agent_embedding_shape": _shape(local_embedding),
            "central_context_shape": _shape(central_context),
            "global_context_shape": _shape(global_context),
            "critic_value_shape": _shape(values),
            "critic_context_dim": int(self.critic_context_dim),
            "critic_context_shape": context_shape,
            "critic_input_dim": int(self.local_fusion[0].in_features),
            "critic_candidate_summary_enabled": bool(
                self.candidate_encoder is not None
            ),
            "agent_mask_true_count": int(agent.sum().detach().cpu().item()),
            "critic_diagnostics_detail": normalized_diagnostics_detail,
        }
        diagnostics.update(state_scale_stats)
        diagnostics.update(wait_total_scale_stats)
        diagnostics.update(branch_alignment_stats)
        diagnostics.update(_critic_tensor_scale_stats("critic_input", critic_input))
        diagnostics["raw_state_stats"] = _raw_state_stats(state)
        if normalized_diagnostics_detail == CRITIC_DIAGNOSTICS_DETAIL_DETAILED:
            diagnostics["raw_state_topk_features"] = _topk_raw_state_features(state, top_k=30)
            diagnostics["state_encoder_layer_stats"] = _state_encoder_layer_stats(
                raw_state=state,
                pre_activation=state_pre_activation,
                state_part=state_emb,
            )
            diagnostics["hidden45_raw_contribution"] = _hidden45_raw_contribution(
                raw_state=critic_state,
                state_linear=self.state_encoder[0],
                pre_activation=state_pre_activation,
                state_part=state_emb,
                hidden_index=45,
                top_k=30,
            )
            diagnostics["critic_input_source_stats_pre_alignment"] = _source_scale_stats(
                fusion_sources=pre_alignment_fusion_sources,
                critic_input=torch.cat([source for _, source in pre_alignment_fusion_sources], dim=-1),
            )
            diagnostics["critic_input_source_stats"] = _source_scale_stats(
                fusion_sources=fusion_sources,
                critic_input=critic_input,
            )
            diagnostics["critic_input_topk_features"] = _topk_critic_input_features(
                fusion_sources=fusion_sources,
                critic_input=critic_input,
                top_k=20,
            )
        return {
            "values": values,
            "agent_embedding": local_embedding,
            "central_context": central_context,
            "global_context": global_context,
            "diagnostics": diagnostics,
        }


def _safe_masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    if scores.shape != mask.shape:
        raise ValueError(f"scores and mask must share shape, got {scores.shape} and {mask.shape}.")
    bool_mask = mask.to(device=scores.device, dtype=torch.bool)
    masked_scores = scores.masked_fill(~bool_mask, -1.0e9)
    weights = torch.softmax(masked_scores, dim=dim) * bool_mask.to(dtype=scores.dtype)
    normalizer = weights.sum(dim=dim, keepdim=True)
    return torch.where(
        normalizer > 0.0,
        weights / normalizer.clamp_min(1.0e-12),
        torch.zeros_like(weights),
    )


def _attention_masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    bool_mask = mask.to(device=values.device, dtype=torch.bool)
    weights = bool_mask.to(dtype=values.dtype)
    while weights.dim() < values.dim():
        weights = weights.unsqueeze(-1)
    return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)


def _validate_actor_shapes(
    *,
    movement_tokens: torch.Tensor,
    movement_token_mask: torch.Tensor,
    cand_feat: torch.Tensor,
    cand_mask: torch.Tensor,
    candidate_movement_mask: torch.Tensor,
) -> None:
    if movement_tokens.dim() != 3:
        raise ValueError(f"movement_tokens must have shape [N, T, Fm], got {tuple(movement_tokens.shape)}.")
    if cand_feat.dim() != 3:
        raise ValueError(f"cand_feat must have shape [N, K, Fp], got {tuple(cand_feat.shape)}.")
    if movement_token_mask.shape != movement_tokens.shape[:2]:
        raise ValueError("movement_token_mask must have shape [N, T].")
    if cand_mask.shape != cand_feat.shape[:2]:
        raise ValueError("cand_mask must have shape [N, K].")
    if candidate_movement_mask.shape != cand_feat.shape[:2] + movement_tokens.shape[1:2]:
        raise ValueError("candidate_movement_mask must have shape [N, K, T].")


def _validate_critic_shapes(
    *,
    state_feat: torch.Tensor,
    movement_tokens: torch.Tensor,
    movement_token_mask: torch.Tensor,
    cand_feat: torch.Tensor,
    cand_mask: torch.Tensor,
) -> None:
    if state_feat.dim() != 2:
        raise ValueError(f"state_feat must have shape [N, Fs], got {tuple(state_feat.shape)}.")
    if movement_tokens.dim() != 3:
        raise ValueError(f"movement_tokens must have shape [N, T, Fm], got {tuple(movement_tokens.shape)}.")
    if cand_feat.dim() != 3:
        raise ValueError(f"cand_feat must have shape [N, K, Fp], got {tuple(cand_feat.shape)}.")
    if movement_tokens.shape[0] != state_feat.shape[0] or cand_feat.shape[0] != state_feat.shape[0]:
        raise ValueError("state_feat, movement_tokens, and cand_feat must share N.")
    if movement_token_mask.shape != movement_tokens.shape[:2]:
        raise ValueError("movement_token_mask must have shape [N, T].")
    if cand_mask.shape != cand_feat.shape[:2]:
        raise ValueError("cand_mask must have shape [N, K].")


def _normalize_critic_diagnostics_detail(detail: str) -> str:
    normalized = str(detail or DEFAULT_CRITIC_DIAGNOSTICS_DETAIL).strip().lower()
    if normalized not in CRITIC_DIAGNOSTICS_DETAIL_MODES:
        supported = ", ".join(CRITIC_DIAGNOSTICS_DETAIL_MODES)
        raise ValueError(
            f"Unsupported critic diagnostics_detail={detail!r}. Supported: {supported}."
        )
    return normalized


def _critic_tensor_scale_stats(prefix: str, tensor: torch.Tensor) -> dict[str, float | int]:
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


def _normalize_critic_wait_total_transform(mode: str) -> str:
    normalized = str(mode or DEFAULT_CRITIC_WAIT_TOTAL_TRANSFORM).strip().lower()
    if normalized not in CRITIC_WAIT_TOTAL_TRANSFORMS:
        supported = ", ".join(CRITIC_WAIT_TOTAL_TRANSFORMS)
        raise ValueError(
            f"Unsupported critic_wait_total_transform={mode!r}. Supported: {supported}."
        )
    return normalized


def _wait_total_feature_index(feature_count: int) -> int | None:
    for index, name in enumerate(_state_feature_names(int(feature_count))):
        if str(name).strip().lower() == "wait_total":
            return int(index)
    return None


def _normalize_critic_state_scale_profile(profile: str) -> str:
    normalized = str(profile or DEFAULT_CRITIC_STATE_SCALE_PROFILE).strip().lower()
    if normalized not in CRITIC_STATE_SCALE_PROFILES:
        supported = ", ".join(CRITIC_STATE_SCALE_PROFILES)
        raise ValueError(
            f"Unsupported critic_state_scale_profile={profile!r}. Supported: {supported}."
        )
    return normalized


def _normalize_critic_time_feature_profile(profile: str) -> str:
    normalized = str(profile or DEFAULT_CRITIC_TIME_FEATURE_PROFILE).strip().lower()
    if normalized not in CRITIC_TIME_FEATURE_PROFILES:
        supported = ", ".join(CRITIC_TIME_FEATURE_PROFILES)
        raise ValueError(
            f"Unsupported critic_time_feature_profile={profile!r}. Supported: {supported}."
        )
    return normalized


def _normalize_critic_total_feature_profile(profile: str) -> str:
    normalized = str(profile or DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE).strip().lower()
    if normalized not in CRITIC_TOTAL_FEATURE_PROFILES:
        supported = ", ".join(CRITIC_TOTAL_FEATURE_PROFILES)
        raise ValueError(
            f"Unsupported critic_total_feature_profile={profile!r}. Supported: {supported}."
        )
    return normalized


def _positive_critic_total_reference(value: float | None, *, label: str) -> float:
    if value is None:
        raise ValueError(f"bounded_log requires positive {label}, got None.")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"bounded_log requires positive {label}, got {value!r}.")
    return parsed


def _feature_index_map(feature_count: int) -> dict[str, int]:
    return {str(name): int(index) for index, name in enumerate(_state_feature_names(int(feature_count)))}


def _require_scale_clean_state_indices(feature_count: int) -> dict[str, int]:
    names = _feature_index_map(int(feature_count))
    required = {
        "sim_time_norm",
        "stop_total",
        "wait_total",
        "total_halt_norm",
        "total_wait_norm",
    }
    missing = sorted(required.difference(names))
    expected_dim = len(_STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES)
    if missing or int(feature_count) != expected_dim:
        raise ValueError(
            "scale_clean_v1 requires state schema fields "
            "sim_time_norm, stop_total, wait_total, total_halt_norm, total_wait_norm "
            f"with feature_count={expected_dim}; got feature_count={feature_count}, "
            f"available={list(names)}, missing={missing}."
        )
    return {name: int(names[name]) for name in required}


def _single_feature_scale_stats_with_min(prefix: str, values: torch.Tensor) -> dict[str, float]:
    detached = values.detach().float().reshape(-1)
    finite = detached[torch.isfinite(detached)]
    if int(finite.numel()) == 0:
        min_value = max_value = mean = std = l2_norm = absmax = 0.0
    else:
        min_value = float(finite.min().cpu().item())
        max_value = float(finite.max().cpu().item())
        mean = float(finite.mean().cpu().item())
        std = float(finite.std(unbiased=False).cpu().item())
        finite_for_norm = torch.nan_to_num(finite, nan=0.0, posinf=0.0, neginf=0.0)
        l2_norm = float(torch.linalg.vector_norm(finite_for_norm, ord=2).cpu().item())
        absmax = float(finite.abs().max().cpu().item())
    return {
        f"{prefix}_min": min_value,
        f"{prefix}_max": max_value,
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_l2_norm": l2_norm,
        f"{prefix}_absmax": absmax,
    }


def _critic_state_scale_zero_stats(profile: str, *, changed_field_count: int = 0) -> dict[str, float | int | str]:
    stats: dict[str, float | int | str] = {
        "critic_state_scale_profile": str(profile),
        "critic_time_feature_profile": DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
        "critic_total_feature_profile": DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
        "critic_total_stop_reference": 0.0,
        "critic_total_wait_reference": 0.0,
        "critic_state_scale_stop_total_clip_ratio": 0.0,
        "critic_state_scale_wait_total_clip_ratio": 0.0,
        "critic_state_scale_clip_hit_count": 0,
        "critic_state_scale_changed_field_count": int(changed_field_count),
    }
    for field_name in ("sim_time", "stop_total", "wait_total"):
        stats.update(_single_feature_scale_stats_with_min(f"critic_state_scale_{field_name}_raw", torch.zeros(0)))
        stats.update(_single_feature_scale_stats_with_min(f"critic_state_scale_{field_name}_scaled", torch.zeros(0)))
    return stats


def _episode_progress_value(
    *,
    current_sim_time: float | None,
    episode_begin_time: float | None,
    episode_end_time: float | None,
) -> float:
    if current_sim_time is None or episode_begin_time is None or episode_end_time is None:
        raise ValueError(
            "episode_progress requires current_sim_time, episode_begin_time, and episode_end_time."
        )
    begin = float(episode_begin_time)
    end = float(episode_end_time)
    denom = max(1.0, end - begin)
    return max(0.0, min(1.0, (float(current_sim_time) - begin) / denom))


def apply_critic_state_feature_scaling(
    state: torch.Tensor,
    *,
    critic_state_scale_profile: str = DEFAULT_CRITIC_STATE_SCALE_PROFILE,
    critic_time_feature_profile: str = DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
    critic_total_feature_profile: str = DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
    critic_total_stop_reference: float | None = None,
    critic_total_wait_reference: float | None = None,
    current_sim_time: float | None = None,
    episode_begin_time: float | None = None,
    episode_end_time: float | None = None,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    state_profile = _normalize_critic_state_scale_profile(critic_state_scale_profile)
    if state_profile != CRITIC_STATE_SCALE_PROFILE_LEGACY:
        out, diagnostics = apply_critic_state_scale_profile(
            state,
            profile=state_profile,
            current_sim_time=current_sim_time,
            episode_begin_time=episode_begin_time,
            episode_end_time=episode_end_time,
        )
        diagnostics.update(
            {
                "critic_time_feature_profile": DEFAULT_CRITIC_TIME_FEATURE_PROFILE,
                "critic_total_feature_profile": DEFAULT_CRITIC_TOTAL_FEATURE_PROFILE,
                "critic_total_stop_reference": 0.0,
                "critic_total_wait_reference": 0.0,
                "critic_state_scale_stop_total_clip_ratio": 0.0,
                "critic_state_scale_wait_total_clip_ratio": 0.0,
                "critic_state_scale_clip_hit_count": 0,
            }
        )
        return out, diagnostics

    time_profile = _normalize_critic_time_feature_profile(critic_time_feature_profile)
    total_profile = _normalize_critic_total_feature_profile(critic_total_feature_profile)
    changes_time = time_profile == CRITIC_TIME_FEATURE_PROFILE_EPISODE_PROGRESS
    changes_totals = total_profile == CRITIC_TOTAL_FEATURE_PROFILE_BOUNDED_LOG

    if not changes_time and not changes_totals:
        rows_2d = state.reshape(state.shape[0], -1) if state.dim() >= 2 else state.reshape(1, -1)
        feature_count = int(rows_2d.shape[1]) if int(rows_2d.numel()) else 0
        try:
            indices = _require_scale_clean_state_indices(feature_count)
        except ValueError:
            diagnostics = _critic_state_scale_zero_stats(state_profile, changed_field_count=0)
        else:
            raw_rows = rows_2d.detach().float()
            raw_sim_time = raw_rows[:, indices["sim_time_norm"]]
            raw_stop_total = raw_rows[:, indices["stop_total"]]
            raw_wait_total = raw_rows[:, indices["wait_total"]]
            diagnostics = {
                "critic_state_scale_profile": state_profile,
                "critic_state_scale_changed_field_count": 0,
            }
            diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_sim_time_raw", raw_sim_time))
            diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_sim_time_scaled", raw_sim_time))
            diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_stop_total_raw", raw_stop_total))
            diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_stop_total_scaled", raw_stop_total))
            diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_wait_total_raw", raw_wait_total))
            diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_wait_total_scaled", raw_wait_total))
        diagnostics.update(
            {
                "critic_time_feature_profile": time_profile,
                "critic_total_feature_profile": total_profile,
                "critic_total_stop_reference": 0.0,
                "critic_total_wait_reference": 0.0,
                "critic_state_scale_stop_total_clip_ratio": 0.0,
                "critic_state_scale_wait_total_clip_ratio": 0.0,
                "critic_state_scale_clip_hit_count": 0,
            }
        )
        return state, diagnostics

    rows_2d = state.reshape(state.shape[0], -1) if state.dim() >= 2 else state.reshape(1, -1)
    feature_count = int(rows_2d.shape[1]) if int(rows_2d.numel()) else 0
    indices = _require_scale_clean_state_indices(feature_count)
    raw_rows = rows_2d.detach().float()
    raw_sim_time = raw_rows[:, indices["sim_time_norm"]]
    raw_stop_total = raw_rows[:, indices["stop_total"]]
    raw_wait_total = raw_rows[:, indices["wait_total"]]

    critic_state = state.clone()
    critic_rows = critic_state.reshape(critic_state.shape[0], -1)
    stop_reference = 0.0
    wait_reference = 0.0
    stop_clip_ratio = 0.0
    wait_clip_ratio = 0.0
    clip_hit_count = 0

    if changes_time:
        progress = _episode_progress_value(
            current_sim_time=current_sim_time,
            episode_begin_time=episode_begin_time,
            episode_end_time=episode_end_time,
        )
        critic_rows[:, indices["sim_time_norm"]] = torch.full_like(
            critic_rows[:, indices["sim_time_norm"]],
            fill_value=float(progress),
        )

    if changes_totals:
        stop_reference = _positive_critic_total_reference(
            critic_total_stop_reference,
            label="critic_total_stop_reference",
        )
        wait_reference = _positive_critic_total_reference(
            critic_total_wait_reference,
            label="critic_total_wait_reference",
        )
        stop_raw_for_log = torch.clamp(raw_stop_total.to(device=critic_rows.device), min=0.0)
        wait_raw_for_log = torch.clamp(raw_wait_total.to(device=critic_rows.device), min=0.0)
        stop_denominator = math.log1p(float(stop_reference))
        wait_denominator = math.log1p(float(wait_reference))
        stop_unclipped = torch.log1p(stop_raw_for_log) / max(stop_denominator, 1.0e-12)
        wait_unclipped = torch.log1p(wait_raw_for_log) / max(wait_denominator, 1.0e-12)
        stop_scaled = torch.clamp(stop_unclipped, 0.0, 1.0)
        wait_scaled = torch.clamp(wait_unclipped, 0.0, 1.0)
        critic_rows[:, indices["stop_total"]] = stop_scaled.to(dtype=critic_rows.dtype)
        critic_rows[:, indices["wait_total"]] = wait_scaled.to(dtype=critic_rows.dtype)
        stop_clip_hits = torch.count_nonzero((stop_unclipped < 0.0) | (stop_unclipped >= 1.0))
        wait_clip_hits = torch.count_nonzero((wait_unclipped < 0.0) | (wait_unclipped >= 1.0))
        stop_count = max(1, int(stop_unclipped.numel()))
        wait_count = max(1, int(wait_unclipped.numel()))
        stop_clip_ratio = float(stop_clip_hits.detach().cpu().item()) / float(stop_count)
        wait_clip_ratio = float(wait_clip_hits.detach().cpu().item()) / float(wait_count)
        clip_hit_count = int(stop_clip_hits.detach().cpu().item()) + int(wait_clip_hits.detach().cpu().item())

    scaled_rows = critic_rows.detach().float()
    diagnostics: dict[str, float | int | str] = {
        "critic_state_scale_profile": state_profile,
        "critic_time_feature_profile": time_profile,
        "critic_total_feature_profile": total_profile,
        "critic_total_stop_reference": float(stop_reference),
        "critic_total_wait_reference": float(wait_reference),
        "critic_state_scale_stop_total_clip_ratio": float(stop_clip_ratio),
        "critic_state_scale_wait_total_clip_ratio": float(wait_clip_ratio),
        "critic_state_scale_clip_hit_count": int(clip_hit_count),
        "critic_state_scale_changed_field_count": int(changes_time) + (2 if changes_totals else 0),
    }
    diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_sim_time_raw", raw_sim_time))
    diagnostics.update(
        _single_feature_scale_stats_with_min(
            "critic_state_scale_sim_time_scaled",
            scaled_rows[:, indices["sim_time_norm"]],
        )
    )
    diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_stop_total_raw", raw_stop_total))
    diagnostics.update(
        _single_feature_scale_stats_with_min(
            "critic_state_scale_stop_total_scaled",
            scaled_rows[:, indices["stop_total"]],
        )
    )
    diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_wait_total_raw", raw_wait_total))
    diagnostics.update(
        _single_feature_scale_stats_with_min(
            "critic_state_scale_wait_total_scaled",
            scaled_rows[:, indices["wait_total"]],
        )
    )
    return critic_state, diagnostics


def apply_critic_state_scale_profile(
    state: torch.Tensor,
    *,
    profile: str = DEFAULT_CRITIC_STATE_SCALE_PROFILE,
    current_sim_time: float | None = None,
    episode_begin_time: float | None = None,
    episode_end_time: float | None = None,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    normalized = _normalize_critic_state_scale_profile(profile)
    if normalized == CRITIC_STATE_SCALE_PROFILE_LEGACY:
        return state, _critic_state_scale_zero_stats(normalized, changed_field_count=0)

    rows_2d = state.reshape(state.shape[0], -1) if state.dim() >= 2 else state.reshape(1, -1)
    feature_count = int(rows_2d.shape[1]) if int(rows_2d.numel()) else 0
    indices = _require_scale_clean_state_indices(feature_count)
    if current_sim_time is None or episode_begin_time is None or episode_end_time is None:
        raise ValueError(
            "scale_clean_v1 requires current_sim_time, episode_begin_time, and episode_end_time."
        )

    begin = float(episode_begin_time)
    end = float(episode_end_time)
    denom = max(1.0, end - begin)
    progress = max(0.0, min(1.0, (float(current_sim_time) - begin) / denom))

    critic_state = state.clone()
    critic_rows = critic_state.reshape(critic_state.shape[0], -1)
    raw_rows = rows_2d.detach().float()
    raw_sim_time = raw_rows[:, indices["sim_time_norm"]]
    raw_stop_total = raw_rows[:, indices["stop_total"]]
    raw_wait_total = raw_rows[:, indices["wait_total"]]
    critic_rows[:, indices["sim_time_norm"]] = torch.full_like(
        critic_rows[:, indices["sim_time_norm"]],
        fill_value=float(progress),
    )
    critic_rows[:, indices["stop_total"]] = torch.zeros_like(critic_rows[:, indices["stop_total"]])
    critic_rows[:, indices["wait_total"]] = torch.zeros_like(critic_rows[:, indices["wait_total"]])

    scaled_rows = critic_rows.detach().float()
    diagnostics: dict[str, float | int | str] = {
        "critic_state_scale_profile": normalized,
        "critic_state_scale_changed_field_count": 3,
    }
    diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_sim_time_raw", raw_sim_time))
    diagnostics.update(
        _single_feature_scale_stats_with_min(
            "critic_state_scale_sim_time_scaled",
            scaled_rows[:, indices["sim_time_norm"]],
        )
    )
    diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_stop_total_raw", raw_stop_total))
    diagnostics.update(
        _single_feature_scale_stats_with_min(
            "critic_state_scale_stop_total_scaled",
            scaled_rows[:, indices["stop_total"]],
        )
    )
    diagnostics.update(_single_feature_scale_stats_with_min("critic_state_scale_wait_total_raw", raw_wait_total))
    diagnostics.update(
        _single_feature_scale_stats_with_min(
            "critic_state_scale_wait_total_scaled",
            scaled_rows[:, indices["wait_total"]],
        )
    )
    return critic_state, diagnostics


def _single_feature_scale_stats(prefix: str, values: torch.Tensor) -> dict[str, float]:
    detached = values.detach().float().reshape(-1)
    finite = detached[torch.isfinite(detached)]
    if int(finite.numel()) == 0:
        max_value = mean = std = l2_norm = absmax = 0.0
    else:
        max_value = float(finite.max().cpu().item())
        mean = float(finite.mean().cpu().item())
        std = float(finite.std(unbiased=False).cpu().item())
        finite_for_norm = torch.nan_to_num(finite, nan=0.0, posinf=0.0, neginf=0.0)
        l2_norm = float(torch.linalg.vector_norm(finite_for_norm, ord=2).cpu().item())
        absmax = float(finite.abs().max().cpu().item())
    return {
        f"{prefix}_max": max_value,
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_l2_norm": l2_norm,
        f"{prefix}_absmax": absmax,
    }


def _apply_critic_wait_total_transform(
    state: torch.Tensor,
    *,
    mode: str,
    clip_value: float = DEFAULT_CRITIC_WAIT_TOTAL_CLIP_VALUE,
    scale_value: float = DEFAULT_CRITIC_WAIT_TOTAL_SCALE_VALUE,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    normalized = _normalize_critic_wait_total_transform(mode)
    parsed_clip_value = float(clip_value)
    parsed_scale_value = float(scale_value)
    if normalized == CRITIC_WAIT_TOTAL_TRANSFORM_CLIP_SCALE:
        if parsed_clip_value <= 0.0:
            raise ValueError(
                "critic_wait_total_clip_value must be positive for clip_scale, "
                f"got {clip_value}."
            )
        if parsed_scale_value <= 0.0:
            raise ValueError(
                "critic_wait_total_scale_value must be positive for clip_scale, "
                f"got {scale_value}."
            )
    rows_2d = state.reshape(state.shape[0], -1) if state.dim() >= 2 else state.reshape(1, -1)
    feature_count = int(rows_2d.shape[1]) if int(rows_2d.numel()) else 0
    wait_index = _wait_total_feature_index(feature_count)
    if wait_index is None:
        warning_count = 1 if normalized != CRITIC_WAIT_TOTAL_TRANSFORM_NONE else 0
        return state, {
            "critic_wait_total_transform": normalized,
            "critic_wait_total_clip_value": parsed_clip_value,
            "critic_wait_total_scale_value": parsed_scale_value,
            "wait_total_raw_max": 0.0,
            "wait_total_raw_mean": 0.0,
            "wait_total_raw_std": 0.0,
            "wait_total_raw_l2_norm": 0.0,
            "wait_total_raw_absmax": 0.0,
            "wait_total_critic_scaled_max": 0.0,
            "wait_total_critic_scaled_mean": 0.0,
            "wait_total_critic_scaled_std": 0.0,
            "wait_total_critic_scaled_l2_norm": 0.0,
            "wait_total_critic_scaled_absmax": 0.0,
            "clip_hit_count": 0,
            "clip_hit_ratio": 0.0,
            "wait_total_nan_count": 0,
            "wait_total_inf_count": 0,
            "critic_wait_total_transform_warning_count": int(warning_count),
        }

    raw_wait = rows_2d[:, int(wait_index)]
    nan_count = int(torch.isnan(raw_wait).sum().detach().cpu().item())
    inf_count = int(torch.isinf(raw_wait).sum().detach().cpu().item())
    safe_wait = torch.nan_to_num(raw_wait.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if normalized == CRITIC_WAIT_TOTAL_TRANSFORM_LOG1P:
        scaled_wait = torch.log1p(torch.clamp(safe_wait, min=0.0))
        clip_hit_count = 0
    elif normalized == CRITIC_WAIT_TOTAL_TRANSFORM_CLIP_SCALE:
        nonnegative_wait = torch.clamp(safe_wait, min=0.0)
        clip_hit_mask = nonnegative_wait > parsed_clip_value
        clip_hit_count = int(clip_hit_mask.sum().detach().cpu().item())
        scaled_wait = torch.clamp(nonnegative_wait, max=parsed_clip_value) / parsed_scale_value
    else:
        scaled_wait = safe_wait
        clip_hit_count = 0

    critic_state = state
    if normalized != CRITIC_WAIT_TOTAL_TRANSFORM_NONE or nan_count > 0 or inf_count > 0:
        critic_state = state.clone()
        critic_rows = critic_state.reshape(critic_state.shape[0], -1)
        critic_rows[:, int(wait_index)] = scaled_wait.to(device=critic_rows.device, dtype=critic_rows.dtype)

    sample_count = int(raw_wait.numel())
    stats: dict[str, float | int | str] = {
        "critic_wait_total_transform": normalized,
        "critic_wait_total_clip_value": parsed_clip_value,
        "critic_wait_total_scale_value": parsed_scale_value,
        **_single_feature_scale_stats("wait_total_raw", raw_wait),
        **_single_feature_scale_stats("wait_total_critic_scaled", scaled_wait),
        "clip_hit_count": int(clip_hit_count),
        "clip_hit_ratio": float(clip_hit_count) / float(sample_count) if sample_count > 0 else 0.0,
        "wait_total_nan_count": int(nan_count),
        "wait_total_inf_count": int(inf_count),
        "critic_wait_total_transform_warning_count": int(nan_count + inf_count),
    }
    return critic_state, stats



def _align_critic_branch_scales(
    *,
    fusion_sources: list[tuple[str, torch.Tensor]],
    row_mask: torch.Tensor | None = None,
) -> tuple[list[tuple[str, torch.Tensor]], dict[str, float | int | str]]:
    target_l2_mean = 6.0
    if not fusion_sources:
        return [], {
            "critic_branch_scale_alignment": "branch_l2_cap_v1",
            "critic_branch_scale_target_l2_mean": target_l2_mean,
            "critic_branch_scale_source_count": 0,
            "critic_branch_scale_absmax_ratio_pre": 0.0,
            "critic_branch_scale_absmax_ratio_post": 0.0,
            "critic_branch_scale_nan_count_pre": 0,
            "critic_branch_scale_inf_count_pre": 0,
            "critic_branch_scale_nan_count_post": 0,
            "critic_branch_scale_inf_count_post": 0,
        }

    aligned_sources: list[tuple[str, torch.Tensor]] = []
    pre_absmax_values: list[float] = []
    post_absmax_values: list[float] = []
    scale_factors: list[float] = []
    pre_nan_count = 0
    pre_inf_count = 0
    post_nan_count = 0
    post_inf_count = 0
    for source_name, source in fusion_sources:
        tensor = source.float()
        pre_nan_count += int(torch.isnan(tensor).sum().detach().cpu().item())
        pre_inf_count += int(torch.isinf(tensor).sum().detach().cpu().item())
        safe_tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
        scale_tensor = safe_tensor
        if row_mask is not None:
            normalized_row_mask = row_mask.to(
                device=safe_tensor.device, dtype=torch.bool
            ).reshape(-1)
            if safe_tensor.dim() < 1 or normalized_row_mask.shape != (
                safe_tensor.shape[0],
            ):
                raise ValueError(
                    "row_mask must match the first dimension of every fusion source."
                )
            if not bool(normalized_row_mask.any().detach().cpu().item()):
                raise ValueError("row_mask must contain at least one active row.")
            scale_tensor = safe_tensor[normalized_row_mask]
        if int(safe_tensor.numel()) == 0:
            aligned = safe_tensor
            pre_absmax = 0.0
            scale_factor = 1.0
        else:
            pre_absmax = float(scale_tensor.detach().abs().max().cpu().item())
            rows = scale_tensor.reshape(scale_tensor.shape[0], -1) if scale_tensor.dim() >= 2 else scale_tensor.reshape(1, -1)
            l2_mean = float(torch.linalg.vector_norm(rows, ord=2, dim=1).mean().detach().cpu().item())
            scale_factor = max(1.0, l2_mean / target_l2_mean)
            aligned = safe_tensor / float(scale_factor)
        post_nan_count += int(torch.isnan(aligned).sum().detach().cpu().item())
        post_inf_count += int(torch.isinf(aligned).sum().detach().cpu().item())
        post_absmax = (
            float(torch.nan_to_num(aligned.detach(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().cpu().item())
            if int(aligned.numel())
            else 0.0
        )
        pre_absmax_values.append(pre_absmax)
        post_absmax_values.append(post_absmax)
        scale_factors.append(float(scale_factor))
        aligned_sources.append((source_name, aligned.to(device=source.device, dtype=source.dtype)))

    def _ratio(values: list[float]) -> float:
        positive = [float(value) for value in values if float(value) > 1.0e-12]
        if len(positive) < 2:
            return 1.0 if positive else 0.0
        return float(max(positive) / max(1.0e-12, min(positive)))

    return aligned_sources, {
        "critic_branch_scale_alignment": "branch_l2_cap_v1",
        "critic_branch_scale_target_l2_mean": float(target_l2_mean),
        "critic_branch_scale_source_count": int(len(fusion_sources)),
        "critic_branch_scale_absmax_ratio_pre": _ratio(pre_absmax_values),
        "critic_branch_scale_absmax_ratio_post": _ratio(post_absmax_values),
        "critic_branch_scale_max_downscale_factor": float(max(scale_factors) if scale_factors else 1.0),
        "critic_branch_scale_nan_count_pre": int(pre_nan_count),
        "critic_branch_scale_inf_count_pre": int(pre_inf_count),
        "critic_branch_scale_nan_count_post": int(post_nan_count),
        "critic_branch_scale_inf_count_post": int(post_inf_count),
    }


def _raw_state_stats(state: torch.Tensor) -> dict[str, float | int | str]:
    stats = _critic_tensor_scale_stats("raw_state", state)
    top_rows = _topk_raw_state_features(state, top_k=1)
    top = top_rows[0] if top_rows else {}
    return {
        "raw_state_dim": int(state.shape[1]) if state.dim() >= 2 else int(state.numel()),
        "raw_state_mean": float(stats["raw_state_mean"]),
        "raw_state_std": float(stats["raw_state_std"]),
        "raw_state_min": float(stats["raw_state_min"]),
        "raw_state_max": float(stats["raw_state_max"]),
        "raw_state_l1_norm_mean": float(stats["raw_state_l1_norm_mean"]),
        "raw_state_l2_norm_mean": float(stats["raw_state_l2_norm_mean"]),
        "raw_state_absmax": float(stats["raw_state_absmax"]),
        "raw_state_nan_count": int(stats["raw_state_nan_count"]),
        "raw_state_inf_count": int(stats["raw_state_inf_count"]),
        "raw_state_zero_ratio": _tensor_zero_ratio(state),
        "top_raw_feature_name": str(top.get("raw_feature_name", "unknown")),
        "top_raw_feature_group": str(top.get("raw_feature_group", "unknown")),
        "top_raw_feature_value": float(top.get("raw_feature_value", 0.0) or 0.0),
        "top_raw_feature_abs_value": float(top.get("raw_feature_abs_value", 0.0) or 0.0),
        "top_raw_feature_sample_index": int(top.get("sample_index", -1) or -1),
    }


def _topk_raw_state_features(
    state: torch.Tensor,
    *,
    top_k: int = 30,
) -> list[dict[str, float | int | str]]:
    detached = torch.nan_to_num(state.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if int(detached.numel()) == 0:
        return []
    rows_2d = detached.reshape(detached.shape[0], -1) if detached.dim() >= 2 else detached.reshape(1, -1)
    feature_count = int(rows_2d.shape[1])
    feature_names = _state_feature_names(feature_count)
    flat_abs = rows_2d.abs().reshape(-1)
    k = min(int(top_k), int(flat_abs.numel()))
    values, flat_indices = torch.topk(flat_abs, k=k)
    flat_values = rows_2d.reshape(-1)
    rows: list[dict[str, float | int | str]] = []
    for rank, (abs_value, flat_index) in enumerate(zip(values, flat_indices), start=1):
        flat_i = int(flat_index.detach().cpu().item())
        raw_feature_index = flat_i % max(1, feature_count)
        sample_index = flat_i // max(1, feature_count)
        raw_feature_value = float(flat_values[flat_i].detach().cpu().item())
        raw_feature_name = feature_names[raw_feature_index]
        rows.append(
            {
                "rank": int(rank),
                "raw_feature_index": int(raw_feature_index),
                "raw_feature_name": str(raw_feature_name),
                "raw_feature_group": _raw_feature_group(raw_feature_name),
                "raw_feature_value": raw_feature_value,
                "raw_feature_abs_value": float(abs_value.detach().cpu().item()),
                "sample_index": int(sample_index),
            }
        )
    return rows


def _state_encoder_layer_stats(
    *,
    raw_state: torch.Tensor,
    pre_activation: torch.Tensor,
    state_part: torch.Tensor,
) -> list[dict[str, float | int | str]]:
    return [
        _layer_scale_stat_row(
            layer_name="raw_state",
            tensor=raw_state,
            feature_names=_state_feature_names(int(raw_state.shape[1]) if raw_state.dim() >= 2 else int(raw_state.numel())),
        ),
        _layer_scale_stat_row(
            layer_name="state_encoder_pre_activation",
            tensor=pre_activation,
            feature_prefix="state_encoder_pre_activation",
        ),
        _layer_scale_stat_row(
            layer_name="state_part",
            tensor=state_part,
            feature_prefix="state_part_hidden",
        ),
    ]


def _layer_scale_stat_row(
    *,
    layer_name: str,
    tensor: torch.Tensor,
    feature_names: list[str] | None = None,
    feature_prefix: str | None = None,
) -> dict[str, float | int | str]:
    stats = _critic_tensor_scale_stats("layer", tensor)
    detached = torch.nan_to_num(tensor.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    rows_2d = detached.reshape(detached.shape[0], -1) if detached.dim() >= 2 else detached.reshape(1, -1)
    feature_count = int(rows_2d.shape[1]) if int(rows_2d.numel()) else 0
    if int(rows_2d.numel()) == 0:
        top_feature_index = -1
        top_feature_name = "unknown"
        top_feature_value = 0.0
    else:
        flat_index = int(torch.argmax(rows_2d.abs().reshape(-1)).detach().cpu().item())
        top_feature_index = flat_index % max(1, feature_count)
        top_feature_value = float(rows_2d.reshape(-1)[flat_index].detach().cpu().item())
        if feature_names is not None and 0 <= top_feature_index < len(feature_names):
            top_feature_name = str(feature_names[top_feature_index])
        else:
            top_feature_name = f"{feature_prefix or layer_name}_{top_feature_index}"
    return {
        "layer_name": str(layer_name),
        "layer_dim": int(feature_count),
        "layer_l2_norm_mean": float(stats["layer_l2_norm_mean"]),
        "layer_absmax": float(stats["layer_absmax"]),
        "top_feature_index": int(top_feature_index),
        "top_feature_name": str(top_feature_name),
        "top_feature_value": float(top_feature_value),
    }


def _hidden45_raw_contribution(
    *,
    raw_state: torch.Tensor,
    state_linear: nn.Module,
    pre_activation: torch.Tensor,
    state_part: torch.Tensor,
    hidden_index: int = 45,
    top_k: int = 30,
) -> list[dict[str, float | int | str]]:
    if not isinstance(state_linear, nn.Linear):
        return [
            {
                "attribution_available": "no",
                "reason": "state_encoder_first_layer_is_not_linear",
                "hidden_feature_name": f"state_part_hidden_{int(hidden_index)}",
            }
        ]
    hidden_dim = int(state_linear.weight.shape[0])
    if int(hidden_index) < 0 or int(hidden_index) >= hidden_dim:
        return [
            {
                "attribution_available": "no",
                "reason": "hidden_index_out_of_range",
                "hidden_feature_name": f"state_part_hidden_{int(hidden_index)}",
            }
        ]
    raw = torch.nan_to_num(raw_state.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    rows_2d = raw.reshape(raw.shape[0], -1) if raw.dim() >= 2 else raw.reshape(1, -1)
    feature_count = int(rows_2d.shape[1])
    weights = state_linear.weight[int(hidden_index)].detach().float().to(device=rows_2d.device)
    weights = weights[:feature_count]
    contributions = rows_2d[:, : int(weights.shape[0])] * weights.reshape(1, -1)
    if int(contributions.numel()) == 0:
        return []
    feature_names = _state_feature_names(feature_count)
    pre_rows = pre_activation.detach().float().reshape(pre_activation.shape[0], -1)
    post_rows = state_part.detach().float().reshape(state_part.shape[0], -1)
    flat_abs = contributions.abs().reshape(-1)
    k = min(int(top_k), int(flat_abs.numel()))
    values, flat_indices = torch.topk(flat_abs, k=k)
    flat_contributions = contributions.reshape(-1)
    flat_raw = rows_2d.reshape(-1)
    rows: list[dict[str, float | int | str]] = []
    for rank, (abs_value, flat_index) in enumerate(zip(values, flat_indices), start=1):
        flat_i = int(flat_index.detach().cpu().item())
        raw_feature_index = flat_i % max(1, feature_count)
        sample_index = flat_i // max(1, feature_count)
        raw_feature_name = feature_names[raw_feature_index]
        rows.append(
            {
                "rank": int(rank),
                "attribution_available": "yes",
                "reason": "linear_first_layer_contribution",
                "hidden_feature_name": f"state_part_hidden_{int(hidden_index)}",
                "raw_feature_index": int(raw_feature_index),
                "raw_feature_name": str(raw_feature_name),
                "raw_feature_group": _raw_feature_group(raw_feature_name),
                "raw_feature_value": float(flat_raw[flat_i].detach().cpu().item()),
                "weight_to_hidden": float(weights[raw_feature_index].detach().cpu().item()),
                "contribution_value": float(flat_contributions[flat_i].detach().cpu().item()),
                "contribution_abs_value": float(abs_value.detach().cpu().item()),
                "sample_index": int(sample_index),
                "hidden_pre_activation_value": float(pre_rows[sample_index, int(hidden_index)].detach().cpu().item()),
                "hidden_post_activation_value": float(post_rows[sample_index, int(hidden_index)].detach().cpu().item()),
            }
        )
    return rows


def _state_feature_names(feature_count: int) -> list[str]:
    if int(feature_count) == len(_STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES):
        return list(_STATE_FEATURE_V2_LOCAL_DEMAND_SUMMARY_FIELD_NAMES)
    if int(feature_count) == len(_STATE_FEATURE_V0_FIELD_NAMES):
        return list(_STATE_FEATURE_V0_FIELD_NAMES)
    return [f"raw_state_feature_{index}" for index in range(int(feature_count))]


def _raw_feature_group(feature_name: str) -> str:
    name = str(feature_name).lower()
    if "phase" in name:
        return "phase_feature"
    if "wait" in name or "waiting" in name:
        return "wait_feature"
    if "queue" in name or "halt" in name or "stop" in name or "demand" in name:
        return "queue_feature"
    if "speed" in name:
        return "speed_feature"
    if "occupancy" in name:
        return "occupancy_feature"
    if "pressure" in name:
        return "pressure_feature"
    if "completion" in name:
        return "completion_feature"
    if "candidate" in name:
        return "candidate_related_feature"
    if "time" in name or name in {"sim_time_norm"}:
        return "time_feature"
    return "unknown"


def _source_scale_stats(
    *,
    fusion_sources: list[tuple[str, torch.Tensor]],
    critic_input: torch.Tensor,
) -> list[dict[str, float | int | str]]:
    rows = [_source_scale_stat_row(name, tensor) for name, tensor in fusion_sources]
    rows.append(_source_scale_stat_row("critic_input_total", critic_input))
    return rows


def _source_scale_stat_row(source_name: str, tensor: torch.Tensor) -> dict[str, float | int | str]:
    stats = _critic_tensor_scale_stats("source", tensor)
    return {
        "source_name": str(source_name),
        "source_dim": int(tensor.shape[1]) if tensor.dim() >= 2 else int(tensor.numel()),
        "source_mean": float(stats["source_mean"]),
        "source_std": float(stats["source_std"]),
        "source_min": float(stats["source_min"]),
        "source_max": float(stats["source_max"]),
        "source_l1_norm_mean": float(stats["source_l1_norm_mean"]),
        "source_l2_norm_mean": float(stats["source_l2_norm_mean"]),
        "source_absmax": float(stats["source_absmax"]),
        "source_nan_count": int(stats["source_nan_count"]),
        "source_inf_count": int(stats["source_inf_count"]),
        "source_zero_ratio": _tensor_zero_ratio(tensor),
    }


def _tensor_zero_ratio(tensor: torch.Tensor) -> float:
    detached = tensor.detach().float()
    finite = detached[torch.isfinite(detached)]
    if int(finite.numel()) == 0:
        return 0.0
    return float((finite == 0.0).to(dtype=torch.float32).mean().cpu().item())


def _topk_critic_input_features(
    *,
    fusion_sources: list[tuple[str, torch.Tensor]],
    critic_input: torch.Tensor,
    top_k: int = 20,
) -> list[dict[str, float | int | str]]:
    detached = torch.nan_to_num(critic_input.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if int(detached.numel()) == 0:
        return []
    flat_abs = detached.abs().reshape(-1)
    k = min(int(top_k), int(flat_abs.numel()))
    values, flat_indices = torch.topk(flat_abs, k=k)
    feature_count = int(detached.shape[1]) if detached.dim() >= 2 else int(detached.numel())
    source_ranges = _source_feature_ranges(fusion_sources)
    rows: list[dict[str, float | int | str]] = []
    for rank, (abs_value, flat_index) in enumerate(zip(values, flat_indices), start=1):
        flat_i = int(flat_index.detach().cpu().item())
        feature_index = flat_i % max(1, feature_count)
        sample_index = flat_i // max(1, feature_count)
        feature_value = float(detached.reshape(-1)[flat_i].detach().cpu().item())
        source_name, source_local_index = _source_for_feature_index(feature_index, source_ranges)
        rows.append(
            {
                "rank": int(rank),
                "feature_index": int(feature_index),
                "feature_name": _source_feature_name(source_name, source_local_index),
                "feature_source": str(source_name),
                "feature_value": feature_value,
                "feature_abs_value": float(abs_value.detach().cpu().item()),
                "sample_index": int(sample_index),
            }
        )
    return rows


def _source_feature_ranges(
    fusion_sources: list[tuple[str, torch.Tensor]],
) -> list[tuple[str, int, int]]:
    ranges: list[tuple[str, int, int]] = []
    offset = 0
    for source_name, tensor in fusion_sources:
        width = int(tensor.shape[1]) if tensor.dim() >= 2 else int(tensor.numel())
        ranges.append((str(source_name), offset, offset + width))
        offset += width
    return ranges


def _source_for_feature_index(
    feature_index: int,
    source_ranges: list[tuple[str, int, int]],
) -> tuple[str, int]:
    for source_name, start, end in source_ranges:
        if int(start) <= int(feature_index) < int(end):
            return source_name, int(feature_index) - int(start)
    return "unknown", int(feature_index)


def _source_feature_name(source_name: str, source_local_index: int) -> str:
    if source_name == "candidate_set_summary_part":
        return f"candidate_set_summary_part_hidden_{int(source_local_index)}"
    if source_name == "state_part":
        return f"state_part_hidden_{int(source_local_index)}"
    if source_name == "movement_part":
        return f"movement_part_hidden_{int(source_local_index)}"
    if source_name == "candidate_part":
        return f"candidate_part_hidden_{int(source_local_index)}"
    return f"{source_name}_feature_{int(source_local_index)}"


def _prepare_critic_context(
    *,
    critic_context: torch.Tensor | None,
    n: int,
    expected_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if critic_context is None:
        return torch.zeros((int(n), int(expected_dim)), device=device, dtype=torch.float32)
    context = critic_context.to(device=device, dtype=torch.float32)
    if context.shape != (int(n), int(expected_dim)):
        raise ValueError(
            "critic_context must have shape [N, critic_context_dim], "
            f"got {tuple(context.shape)} for N={int(n)}, critic_context_dim={int(expected_dim)}."
        )
    if torch.isnan(context).any() or torch.isinf(context).any():
        raise ValueError("critic_context contains NaN or inf values.")
    return context


def _shape(value: torch.Tensor) -> str:
    return str(list(value.shape))


# ===== original module: candidate_quality_pipeline.py =====
from typing import Any, Callable, Mapping, Sequence

import torch

from formal_runtime.models.core import (
    DEFAULT_CANDIDATE_SCORING_PROFILE,
    QKV8_LOCAL_PRESSURE_PROFILE,
    QKV8_LOCAL_PRESSURE_PROFILES,
    build_quality_feature_tensors_from_release_blockage_shadow,
    qkv8_local_pressure_required_fields,
    validate_candidate_scoring_profile,
)

EMPTY_CANDIDATE_QUALITY_TENSOR_DIAGNOSTICS: dict[str, Any] = {
    "candidate_quality_tensor_missing_tls_count": 0,
    "candidate_quality_tensor_missing_field_count": 0,
    "candidate_quality_tensor_padded_candidate_count": 0,
    "candidate_quality_tensor_truncated_candidate_count": 0,
    "candidate_quality_tensor_has_unserved_pressure": False,
    "candidate_quality_tensor_has_served_time_loss_burden": False,
    "candidate_quality_tensor_served_time_loss_source_count": 0,
}


def candidate_quality_tensor_needed(
    candidate_scoring_profile: str,
    lambda_quality: float,
) -> bool:
    return (
        validate_candidate_scoring_profile(candidate_scoring_profile)
        != DEFAULT_CANDIDATE_SCORING_PROFILE
        and abs(float(lambda_quality)) > 0.0
    )


def build_candidate_quality_feature_tensors_if_needed(
    *,
    observations: list[dict[str, Any]],
    lane_metric_snapshot: dict[str, Any],
    tls_ids: list[str],
    logits,
    candidate_scoring_profile: str,
    lambda_quality: float,
    shadow_feature_builder: Callable[..., dict[str, dict[str, Any]]],
    candidate_scalar_features: Any | None = None,
    candidate_scalar_feature_names: Sequence[str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if not candidate_quality_tensor_needed(candidate_scoring_profile, lambda_quality):
        return None, dict(EMPTY_CANDIDATE_QUALITY_TENSOR_DIAGNOSTICS)

    if validate_candidate_scoring_profile(candidate_scoring_profile) in QKV8_LOCAL_PRESSURE_PROFILES:
        return build_qkv8_local_pressure_feature_tensors(
            candidate_scalar_features=candidate_scalar_features,
            candidate_scalar_feature_names=candidate_scalar_feature_names,
            logits=logits,
        )

    candidate_quality_features_by_tls = shadow_feature_builder(
        observations=observations,
        lane_metric_snapshot=lane_metric_snapshot,
    )
    candidate_quality_features, candidate_quality_tensor_diagnostics = (
        build_quality_feature_tensors_from_release_blockage_shadow(
            tls_ids=tls_ids,
            candidate_shape=tuple(logits.shape),
            candidate_quality_features_by_tls=candidate_quality_features_by_tls,
            device=logits.device,
        )
    )
    return candidate_quality_features, candidate_quality_tensor_diagnostics


_QKV8_LOCAL_PRESSURE_FIELD_ALIASES: Mapping[str, tuple[str, ...]] = {
    "q_is_current_phase": ("q_is_current_phase", "is_current_phase"),
    "q_served_queue_share": ("q_served_queue_share", "served_queue_share"),
    "q_served_wait_share": ("q_served_wait_share", "served_wait_share"),
    "q_unserved_queue_share": ("q_unserved_queue_share", "unserved_queue_share"),
    "q_unserved_wait_share": ("q_unserved_wait_share", "unserved_wait_share"),
    "q_switch_pressure_gain_01": ("q_switch_pressure_gain_01", "switch_pressure_gain_01"),
    "q_serves_top_pressure_movement": ("q_serves_top_pressure_movement", "serves_top_pressure_movement"),
}


_SELECTED_CANDIDATE_QUALITY_AUX_FIELDS = (
    "q_served_queue_share",
    "q_served_wait_share",
    "q_unserved_queue_share",
    "q_unserved_wait_share",
    "q_switch_pressure_gain_01",
    "q_serves_top_pressure_movement",
)


def build_selected_candidate_quality_aux_target(
    *,
    candidate_scalar_features: Any | None,
    candidate_scalar_feature_names: Sequence[str] | None,
    selected_action_idx: Any,
    cand_mask: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build a selected-candidate quality proxy from stable qkv8 scalar fields."""
    mask_tensor = torch.as_tensor(cand_mask, dtype=torch.bool)
    device = mask_tensor.device
    diagnostics: dict[str, Any] = {
        "selected_candidate_quality_aux_target_profile": "qkv8_selected_pressure_balance_v1",
        "selected_candidate_quality_aux_target_available": "no",
        "selected_candidate_quality_aux_target_fields": ",".join(_SELECTED_CANDIDATE_QUALITY_AUX_FIELDS),
        "selected_candidate_quality_aux_target_valid_count": 0,
        "selected_candidate_quality_aux_target_missing_field_count": 0,
        "selected_candidate_quality_aux_target_unavailable_reason": "",
    }
    if candidate_scalar_features is None:
        diagnostics["selected_candidate_quality_aux_target_missing_field_count"] = len(_SELECTED_CANDIDATE_QUALITY_AUX_FIELDS)
        diagnostics["selected_candidate_quality_aux_target_unavailable_reason"] = "candidate_scalar_features_missing"
        return torch.zeros(mask_tensor.shape[0], dtype=torch.float32, device=device), diagnostics
    features = torch.as_tensor(candidate_scalar_features, dtype=torch.float32, device=device)
    if features.dim() != 3 or tuple(features.shape[:2]) != tuple(mask_tensor.shape):
        diagnostics["selected_candidate_quality_aux_target_missing_field_count"] = len(_SELECTED_CANDIDATE_QUALITY_AUX_FIELDS)
        diagnostics["selected_candidate_quality_aux_target_unavailable_reason"] = (
            f"candidate_scalar_features_shape_mismatch:{tuple(features.shape)} vs mask:{tuple(mask_tensor.shape)}"
        )
        return torch.zeros(mask_tensor.shape[0], dtype=torch.float32, device=device), diagnostics
    names = [str(name) for name in list(candidate_scalar_feature_names or [])]
    name_to_index = {name: index for index, name in enumerate(names)}
    field_values: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    for output_name in _SELECTED_CANDIDATE_QUALITY_AUX_FIELDS:
        index = None
        for alias in _QKV8_LOCAL_PRESSURE_FIELD_ALIASES[output_name]:
            if alias in name_to_index:
                index = int(name_to_index[alias])
                break
        if index is None or index >= int(features.shape[2]):
            missing.append(output_name)
            continue
        field_values[output_name] = features[:, :, index]
    if missing:
        diagnostics["selected_candidate_quality_aux_target_missing_field_count"] = len(missing)
        diagnostics["selected_candidate_quality_aux_target_unavailable_reason"] = "missing fields: " + ",".join(missing)
        return torch.zeros(mask_tensor.shape[0], dtype=torch.float32, device=device), diagnostics
    selected = torch.as_tensor(selected_action_idx, dtype=torch.long, device=device).reshape(-1)
    if int(selected.shape[0]) < int(mask_tensor.shape[0]):
        padded = torch.full((int(mask_tensor.shape[0]),), -1, dtype=torch.long, device=device)
        padded[: int(selected.shape[0])] = selected
        selected = padded
    selected = selected[: int(mask_tensor.shape[0])]
    row_index = torch.arange(int(mask_tensor.shape[0]), device=device)
    valid_index = (selected >= 0) & (selected < int(mask_tensor.shape[1]))
    safe_index = selected.clamp(0, max(0, int(mask_tensor.shape[1]) - 1))
    valid_mask = valid_index & mask_tensor[row_index, safe_index]

    def gather(field_name: str) -> torch.Tensor:
        return field_values[field_name][row_index, safe_index]

    served_pressure = 0.5 * (gather("q_served_queue_share") + gather("q_served_wait_share"))
    unserved_pressure = 0.5 * (gather("q_unserved_queue_share") + gather("q_unserved_wait_share"))
    switch_gain_centered = (gather("q_switch_pressure_gain_01") - 0.5) * 2.0
    serves_top = gather("q_serves_top_pressure_movement")
    raw_score = served_pressure - unserved_pressure + 0.25 * switch_gain_centered + 0.10 * serves_top
    target = torch.tanh(raw_score)
    finite = torch.isfinite(target)
    valid_mask = valid_mask & finite
    target = torch.where(valid_mask, target, torch.zeros_like(target))
    valid_count = int(valid_mask.sum().detach().cpu().item())
    diagnostics.update(
        {
            "selected_candidate_quality_aux_target_available": "yes" if valid_count > 0 else "no",
            "selected_candidate_quality_aux_target_valid_count": valid_count,
            "selected_candidate_quality_aux_target_missing_field_count": 0,
            "selected_candidate_quality_aux_target_unavailable_reason": "" if valid_count > 0 else "no_valid_selected_candidate",
            "selected_candidate_quality_aux_target_mean": float(target[valid_mask].mean().detach().cpu().item()) if valid_count > 0 else 0.0,
            "selected_candidate_quality_aux_target_std": float(target[valid_mask].float().std(unbiased=False).detach().cpu().item()) if valid_count > 1 else 0.0,
        }
    )
    return target, diagnostics



_V41_QUALITY_FIELD_ALIASES: Mapping[str, tuple[str, ...]] = {
    "served_queue_share": ("served_queue_share", "q_served_queue_share"),
    "served_wait_share": ("served_waiting_burden_share", "served_wait_share", "q_served_wait_share"),
    "unserved_queue_share": ("unserved_active_queue_share", "unserved_queue_share", "q_unserved_queue_share"),
    "unserved_wait_share": ("unserved_waiting_burden_share", "unserved_wait_share", "q_unserved_wait_share"),
    "switch_pressure_gain": ("switch_pressure_gain", "switch_pressure_gain_01", "q_switch_pressure_gain_01"),
}

V41_CANDIDATE_QUALITY_RANK_TARGET_PROFILE = "v41_highq_queue_wait_release_risk_v1"
V43_PRESSURE_SUM_RANK_TARGET_PROFILE = "v43_pressure_sum_v1"
GLOBAL_CANDIDATE_Q_RANK_TARGET_PROFILE = "global_candidate_q_v1"
DEFAULT_CANDIDATE_QUALITY_RANK_TARGET_PROFILE = V41_CANDIDATE_QUALITY_RANK_TARGET_PROFILE
CANDIDATE_QUALITY_RANK_TARGET_PROFILES = (
    V41_CANDIDATE_QUALITY_RANK_TARGET_PROFILE,
    V43_PRESSURE_SUM_RANK_TARGET_PROFILE,
    GLOBAL_CANDIDATE_Q_RANK_TARGET_PROFILE,
)


def normalize_candidate_quality_rank_target_profile(value: str | None) -> str:
    normalized = str(value or DEFAULT_CANDIDATE_QUALITY_RANK_TARGET_PROFILE).strip().lower()
    if normalized not in CANDIDATE_QUALITY_RANK_TARGET_PROFILES:
        raise ValueError(
            "Unsupported candidate quality rank target profile "
            f"{value!r}; expected one of {CANDIDATE_QUALITY_RANK_TARGET_PROFILES}."
        )
    return normalized


def _candidate_feature_by_alias(
    *,
    features: torch.Tensor,
    name_to_index: Mapping[str, int],
    field_name: str,
) -> tuple[torch.Tensor, bool]:
    for alias in _V41_QUALITY_FIELD_ALIASES[field_name]:
        index = name_to_index.get(alias)
        if index is not None and int(index) < int(features.shape[2]):
            return features[:, :, int(index)], False
    return torch.zeros(tuple(features.shape[:2]), dtype=features.dtype, device=features.device), True


def build_v41_candidate_quality_rank_targets(
    *,
    candidate_scalar_features: Any | None,
    candidate_scalar_feature_names: Sequence[str] | None,
    compact_candidate_summary: Any | None,
    cand_mask: Any,
    min_quality_spread: float = 0.06,
    min_pressure_proxy: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build v41 listwise candidate-quality targets from queue/wait and compact-summary fields."""
    mask_tensor = torch.as_tensor(cand_mask, dtype=torch.bool)
    device = mask_tensor.device
    shape = tuple(mask_tensor.shape)
    diagnostics: dict[str, Any] = {
        "v41_quality_rank_target_profile": "v41_highq_queue_wait_release_risk_v1",
        "v41_quality_rank_target_available": "no",
        "v41_quality_rank_target_valid_count": 0,
        "v41_quality_rank_target_missing_field_count": 0,
        "v41_quality_rank_target_switch_gain_missing": False,
        "v41_quality_rank_target_unavailable_reason": "",
    }
    if candidate_scalar_features is None:
        diagnostics["v41_quality_rank_target_missing_field_count"] = 4
        diagnostics["v41_quality_rank_target_unavailable_reason"] = "candidate_scalar_features_missing"
        return torch.zeros(shape, dtype=torch.float32, device=device), torch.zeros(shape[0], dtype=torch.bool, device=device), diagnostics
    features = torch.as_tensor(candidate_scalar_features, dtype=torch.float32, device=device)
    if features.dim() != 3 or tuple(features.shape[:2]) != shape:
        diagnostics["v41_quality_rank_target_missing_field_count"] = 4
        diagnostics["v41_quality_rank_target_unavailable_reason"] = (
            f"candidate_scalar_features_shape_mismatch:{tuple(features.shape)} vs mask:{shape}"
        )
        return torch.zeros(shape, dtype=torch.float32, device=device), torch.zeros(shape[0], dtype=torch.bool, device=device), diagnostics
    names = [str(name) for name in list(candidate_scalar_feature_names or [])]
    name_to_index = {name: index for index, name in enumerate(names)}
    missing_required = 0
    served_queue, missing = _candidate_feature_by_alias(features=features, name_to_index=name_to_index, field_name="served_queue_share")
    missing_required += int(missing)
    served_wait, missing = _candidate_feature_by_alias(features=features, name_to_index=name_to_index, field_name="served_wait_share")
    missing_required += int(missing)
    unserved_queue, missing = _candidate_feature_by_alias(features=features, name_to_index=name_to_index, field_name="unserved_queue_share")
    missing_required += int(missing)
    unserved_wait, missing = _candidate_feature_by_alias(features=features, name_to_index=name_to_index, field_name="unserved_wait_share")
    missing_required += int(missing)
    switch_gain, switch_missing = _candidate_feature_by_alias(features=features, name_to_index=name_to_index, field_name="switch_pressure_gain")
    diagnostics["v41_quality_rank_target_switch_gain_missing"] = bool(switch_missing)
    if missing_required:
        diagnostics["v41_quality_rank_target_missing_field_count"] = int(missing_required)
        diagnostics["v41_quality_rank_target_unavailable_reason"] = "missing required queue/wait fields"
        return torch.zeros(shape, dtype=torch.float32, device=device), torch.zeros(shape[0], dtype=torch.bool, device=device), diagnostics
    compact = torch.as_tensor(compact_candidate_summary, dtype=torch.float32, device=device) if compact_candidate_summary is not None else None
    if compact is None or compact.dim() != 3 or tuple(compact.shape[:2]) != shape or int(compact.shape[2]) < 5:
        diagnostics["v41_quality_rank_target_missing_field_count"] = int(diagnostics["v41_quality_rank_target_missing_field_count"]) + 2
        diagnostics["v41_quality_rank_target_unavailable_reason"] = "compact_candidate_summary_missing_or_incomplete"
        return torch.zeros(shape, dtype=torch.float32, device=device), torch.zeros(shape[0], dtype=torch.bool, device=device), diagnostics
    candidate_down_risk = compact[:, :, 3]
    release_readiness = compact[:, :, 4]
    quality = (
        0.35 * served_queue
        + 0.20 * served_wait
        + 0.30 * release_readiness
        + 0.10 * switch_gain
        - 0.25 * unserved_wait
        - 0.15 * candidate_down_risk
        - 0.05 * unserved_queue
    )
    finite = torch.isfinite(quality)
    valid_candidate = mask_tensor & finite
    masked_quality = quality.masked_fill(~valid_candidate, -1.0e9)
    valid_counts = valid_candidate.sum(dim=1)
    best = masked_quality.max(dim=1).values
    worst = quality.masked_fill(~valid_candidate, 1.0e9).min(dim=1).values
    spread = best - worst
    pressure_proxy = torch.maximum(served_queue + unserved_queue, served_wait + unserved_wait).masked_fill(~valid_candidate, 0.0).max(dim=1).values
    row_mask = (valid_counts >= 2) & torch.isfinite(spread) & (spread >= float(min_quality_spread)) & (pressure_proxy >= float(min_pressure_proxy))
    valid_count = int(row_mask.sum().detach().cpu().item())
    safe_quality = torch.where(finite, quality, torch.zeros_like(quality))
    diagnostics.update(
        {
            "v41_quality_rank_target_available": "yes" if valid_count > 0 else "no",
            "v41_quality_rank_target_valid_count": valid_count,
            "v41_quality_rank_target_missing_field_count": 0,
            "v41_quality_rank_target_unavailable_reason": "" if valid_count > 0 else "no_rows_passing_pressure_or_spread_gate",
            "v41_quality_rank_target_spread_mean": float(spread[row_mask].mean().detach().cpu().item()) if valid_count > 0 else 0.0,
            "v41_quality_rank_target_pressure_proxy_mean": float(pressure_proxy[row_mask].mean().detach().cpu().item()) if valid_count > 0 else 0.0,
        }
    )
    return safe_quality, row_mask, diagnostics


def build_v43_pressure_sum_rank_targets(
    *,
    candidate_scalar_features: Any | None,
    candidate_scalar_feature_names: Sequence[str] | None,
    cand_mask: Any,
    min_quality_spread: float = 0.06,
    min_pressure_proxy: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build v43 listwise targets from each candidate's served queue/wait pressure proxy."""
    mask_tensor = torch.as_tensor(cand_mask, dtype=torch.bool)
    device = mask_tensor.device
    shape = tuple(mask_tensor.shape)
    diagnostics: dict[str, Any] = {
        "v43_pressure_sum_rank_target_profile": V43_PRESSURE_SUM_RANK_TARGET_PROFILE,
        "v43_pressure_sum_rank_target_available": "no",
        "v43_pressure_sum_rank_target_valid_count": 0,
        "v43_pressure_sum_rank_target_missing_field_count": 0,
        "v43_pressure_sum_rank_target_unavailable_reason": "",
    }
    if candidate_scalar_features is None:
        diagnostics["v43_pressure_sum_rank_target_missing_field_count"] = 2
        diagnostics["v43_pressure_sum_rank_target_unavailable_reason"] = "candidate_scalar_features_missing"
        return torch.zeros(shape, dtype=torch.float32, device=device), torch.zeros(shape[0], dtype=torch.bool, device=device), diagnostics
    features = torch.as_tensor(candidate_scalar_features, dtype=torch.float32, device=device)
    if features.dim() != 3 or tuple(features.shape[:2]) != shape:
        diagnostics["v43_pressure_sum_rank_target_missing_field_count"] = 2
        diagnostics["v43_pressure_sum_rank_target_unavailable_reason"] = (
            f"candidate_scalar_features_shape_mismatch:{tuple(features.shape)} vs mask:{shape}"
        )
        return torch.zeros(shape, dtype=torch.float32, device=device), torch.zeros(shape[0], dtype=torch.bool, device=device), diagnostics
    names = [str(name) for name in list(candidate_scalar_feature_names or [])]
    name_to_index = {name: index for index, name in enumerate(names)}
    missing_required = 0
    served_queue, missing = _candidate_feature_by_alias(features=features, name_to_index=name_to_index, field_name="served_queue_share")
    missing_required += int(missing)
    served_wait, missing = _candidate_feature_by_alias(features=features, name_to_index=name_to_index, field_name="served_wait_share")
    missing_required += int(missing)
    if missing_required:
        diagnostics["v43_pressure_sum_rank_target_missing_field_count"] = int(missing_required)
        diagnostics["v43_pressure_sum_rank_target_unavailable_reason"] = "missing required served queue/wait fields"
        return torch.zeros(shape, dtype=torch.float32, device=device), torch.zeros(shape[0], dtype=torch.bool, device=device), diagnostics

    pressure_sum = served_queue + served_wait
    finite = torch.isfinite(pressure_sum)
    valid_candidate = mask_tensor & finite
    masked_pressure = pressure_sum.masked_fill(~valid_candidate, -1.0e9)
    valid_counts = valid_candidate.sum(dim=1)
    best = masked_pressure.max(dim=1).values
    worst = pressure_sum.masked_fill(~valid_candidate, 1.0e9).min(dim=1).values
    spread = best - worst
    pressure_proxy = masked_pressure.max(dim=1).values
    row_mask = (valid_counts >= 2) & torch.isfinite(spread) & (spread >= float(min_quality_spread)) & (pressure_proxy >= float(min_pressure_proxy))
    valid_count = int(row_mask.sum().detach().cpu().item())
    safe_pressure = torch.where(finite, pressure_sum, torch.zeros_like(pressure_sum))
    diagnostics.update(
        {
            "v43_pressure_sum_rank_target_available": "yes" if valid_count > 0 else "no",
            "v43_pressure_sum_rank_target_valid_count": valid_count,
            "v43_pressure_sum_rank_target_missing_field_count": 0,
            "v43_pressure_sum_rank_target_unavailable_reason": "" if valid_count > 0 else "no_rows_passing_pressure_or_spread_gate",
            "v43_pressure_sum_rank_target_spread_mean": float(spread[row_mask].mean().detach().cpu().item()) if valid_count > 0 else 0.0,
            "v43_pressure_sum_rank_target_pressure_proxy_mean": float(pressure_proxy[row_mask].mean().detach().cpu().item()) if valid_count > 0 else 0.0,
        }
    )
    return safe_pressure, row_mask, diagnostics


def _with_generic_rank_target_diagnostics(
    diagnostics: dict[str, Any],
    *,
    target_profile: str,
    prefix: str,
) -> dict[str, Any]:
    output = dict(diagnostics)
    output["candidate_quality_rank_target_profile"] = target_profile
    output["candidate_quality_rank_target_available"] = str(output.get(f"{prefix}_available", "no"))
    output["candidate_quality_rank_target_valid_count"] = int(output.get(f"{prefix}_valid_count", 0) or 0)
    output["candidate_quality_rank_target_missing_field_count"] = int(output.get(f"{prefix}_missing_field_count", 0) or 0)
    output["candidate_quality_rank_target_unavailable_reason"] = str(output.get(f"{prefix}_unavailable_reason", ""))
    if f"{prefix}_spread_mean" in output:
        output["candidate_quality_rank_target_spread_mean"] = float(output.get(f"{prefix}_spread_mean", 0.0) or 0.0)
    if f"{prefix}_pressure_proxy_mean" in output:
        output["candidate_quality_rank_target_pressure_proxy_mean"] = float(
            output.get(f"{prefix}_pressure_proxy_mean", 0.0) or 0.0
        )
    return output


def build_candidate_quality_rank_targets_for_profile(
    *,
    target_profile: str | None,
    candidate_scalar_features: Any | None,
    candidate_scalar_feature_names: Sequence[str] | None,
    compact_candidate_summary: Any | None,
    cand_mask: Any,
    min_quality_spread: float = 0.06,
    min_pressure_proxy: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    normalized = normalize_candidate_quality_rank_target_profile(target_profile)
    if normalized == V43_PRESSURE_SUM_RANK_TARGET_PROFILE:
        target, row_mask, diagnostics = build_v43_pressure_sum_rank_targets(
            candidate_scalar_features=candidate_scalar_features,
            candidate_scalar_feature_names=candidate_scalar_feature_names,
            cand_mask=cand_mask,
            min_quality_spread=min_quality_spread,
            min_pressure_proxy=min_pressure_proxy,
        )
        return target, row_mask, _with_generic_rank_target_diagnostics(
            diagnostics,
            target_profile=normalized,
            prefix="v43_pressure_sum_rank_target",
        )
    target, row_mask, diagnostics = build_v41_candidate_quality_rank_targets(
        candidate_scalar_features=candidate_scalar_features,
        candidate_scalar_feature_names=candidate_scalar_feature_names,
        compact_candidate_summary=compact_candidate_summary,
        cand_mask=cand_mask,
        min_quality_spread=min_quality_spread,
        min_pressure_proxy=min_pressure_proxy,
    )
    return target, row_mask, _with_generic_rank_target_diagnostics(
        diagnostics,
        target_profile=normalized,
        prefix="v41_quality_rank_target",
    )


def build_qkv8_local_pressure_feature_tensors(
    *,
    candidate_scalar_features: Any | None,
    candidate_scalar_feature_names: Sequence[str] | None,
    logits,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    diagnostics = {
        "candidate_quality_tensor_source": "qkv8_candidate_scalar_feat",
        "candidate_quality_tensor_missing_tls_count": 0,
        "candidate_quality_tensor_missing_field_count": 0,
        "candidate_quality_tensor_padded_candidate_count": 0,
        "candidate_quality_tensor_truncated_candidate_count": 0,
        "candidate_quality_tensor_has_unserved_pressure": True,
        "candidate_quality_tensor_has_served_time_loss_burden": False,
        "candidate_quality_tensor_served_time_loss_source_count": 0,
    }
    if candidate_scalar_features is None:
        diagnostics["candidate_quality_tensor_missing_field_count"] = len(qkv8_local_pressure_required_fields())
        diagnostics["candidate_quality_tensor_unavailable_reason"] = "candidate_scalar_features_missing"
        return None, diagnostics
    tensor = torch.as_tensor(candidate_scalar_features, dtype=torch.float32, device=torch.as_tensor(logits).device)
    logits_tensor = torch.as_tensor(logits)
    if tensor.dim() != 3 or tuple(tensor.shape[:2]) != tuple(logits_tensor.shape):
        diagnostics["candidate_quality_tensor_missing_field_count"] = len(qkv8_local_pressure_required_fields())
        diagnostics["candidate_quality_tensor_unavailable_reason"] = (
            f"candidate_scalar_features_shape_mismatch:{tuple(tensor.shape)} vs logits:{tuple(logits_tensor.shape)}"
        )
        return None, diagnostics
    names = [str(name) for name in list(candidate_scalar_feature_names or [])]
    name_to_index = {name: index for index, name in enumerate(names)}
    output: dict[str, Any] = {}
    missing = []
    for output_name in qkv8_local_pressure_required_fields():
        index = None
        for alias in _QKV8_LOCAL_PRESSURE_FIELD_ALIASES[output_name]:
            if alias in name_to_index:
                index = int(name_to_index[alias])
                break
        if index is None or index >= int(tensor.shape[2]):
            missing.append(output_name)
            continue
        output[output_name] = tensor[:, :, index]
    if missing:
        diagnostics["candidate_quality_tensor_missing_field_count"] = len(missing)
        diagnostics["candidate_quality_tensor_unavailable_reason"] = "missing fields: " + ",".join(missing)
        return None, diagnostics
    diagnostics["candidate_quality_tensor_field_count"] = len(output)
    diagnostics["candidate_quality_tensor_unavailable_reason"] = ""
    return output, diagnostics


__all__ = [
    "CANDIDATE_QUALITY_RANK_TARGET_PROFILES",
    "DEFAULT_CANDIDATE_QUALITY_RANK_TARGET_PROFILE",
    "EMPTY_CANDIDATE_QUALITY_TENSOR_DIAGNOSTICS",
    "V41_CANDIDATE_QUALITY_RANK_TARGET_PROFILE",
    "V43_PRESSURE_SUM_RANK_TARGET_PROFILE",
    "GLOBAL_CANDIDATE_Q_RANK_TARGET_PROFILE",
    "build_candidate_quality_feature_tensors_if_needed",
    "build_candidate_quality_rank_targets_for_profile",
    "build_qkv8_local_pressure_feature_tensors",
    "build_selected_candidate_quality_aux_target",
    "build_v41_candidate_quality_rank_targets",
    "build_v43_pressure_sum_rank_targets",
    "candidate_quality_tensor_needed",
    "normalize_candidate_quality_rank_target_profile",
]


# ===== original module: relation_demand_aggregation.py =====
import math
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn

from formal_runtime.models.core import ServiceRoleOutput


@dataclass(frozen=True)
class DemandAggregationOutput:
    candidate_embedding: torch.Tensor
    candidate_query_seed: torch.Tensor
    served_query: torch.Tensor
    unserved_query: torch.Tensor
    served_context: torch.Tensor
    unserved_context: torch.Tensor
    served_attention_weights: torch.Tensor
    unserved_attention_weights: torch.Tensor
    global_context: torch.Tensor | None = None
    global_attention_weights: torch.Tensor | None = None
    aggregation_scope: str = "grouped"
    group_fusion_enabled: bool = True


class MovementEncoder(nn.Module):
    def __init__(self, *, movement_token_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(movement_token_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.network(tokens)


def masked_attention_pool(*, query, keys, values, mask):
    scores = (keys * query).sum(dim=-1) / math.sqrt(float(keys.shape[-1]))
    weights = torch.softmax(scores.masked_fill(~mask, -1.0e9), dim=-1)
    weights = weights * mask.to(dtype=values.dtype)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    return torch.einsum("nkt,nkth->nkh", weights, values), weights


def _relation_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask[..., None].to(dtype=values.dtype)
    result = (values * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
    return torch.where(mask.any(dim=2)[..., None], result, torch.zeros_like(result))


def _uniform_mask_weights(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    weights = mask.to(dtype=dtype)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)


def _position_baseline(tokens: torch.Tensor) -> torch.Tensor:
    """Generate a deterministic token-position signal without reading demand."""
    n, t, f = (int(tokens.shape[0]), int(tokens.shape[1]), int(tokens.shape[2]))
    time = torch.arange(t, device=tokens.device, dtype=tokens.dtype).view(1, t, 1)
    feature = torch.arange(f, device=tokens.device, dtype=tokens.dtype).view(1, 1, f)
    baseline = torch.sin(0.17 * time + 0.11 * feature) + torch.cos(0.07 * time - 0.13 * feature)
    return baseline.expand(n, -1, -1)


class RelationalDemandAttention(nn.Module):
    """Candidate-conditioned demand interaction used by the full RD path."""

    semantic_role = "candidate_conditioned_live_demand_attention"

    def __init__(self, *, movement_token_dim: int, hidden_dim: int, adaptive_attention_enabled: bool = True) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.adaptive_attention_enabled = bool(adaptive_attention_enabled)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.movement_encoder = MovementEncoder(
            movement_token_dim=int(movement_token_dim), hidden_dim=self.hidden_dim
        )
        # V165 C0 has a trainable key bias. It cancels in attention softmax,
        # but remains part of the optimizer/gradient contract.
        self.key_projection = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.value_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.query_seed = nn.Sequential(
            nn.Linear(4 * self.hidden_dim + 1, self.hidden_dim), nn.ReLU(), nn.LayerNorm(self.hidden_dim)
        )
        self.served_query_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.unserved_query_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.served_query_bias = nn.Parameter(torch.empty(self.hidden_dim))
        self.unserved_query_bias = nn.Parameter(torch.empty(self.hidden_dim))
        nn.init.normal_(self.served_query_bias, std=0.02)
        nn.init.normal_(self.unserved_query_bias, std=0.02)
        self.fusion = nn.Sequential(
            nn.Linear(4 * self.hidden_dim, self.hidden_dim), nn.ReLU(), nn.LayerNorm(self.hidden_dim)
        )

    def fuse_relation_tokens(self, movement: torch.Tensor, relation_context) -> torch.Tensor:
        mode = getattr(self, "bcj_fusion_mode", "full")
        if mode == "no_role_embedding":
            return movement
        role = relation_context.to(device=movement.device, dtype=movement.dtype)
        if mode == "concat_linear":
            return self.bcj_projection(torch.cat((movement, role), dim=-1))
        return movement + role

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return ("movement_tokens", "service_role", "current_feature")

    def forward(self, *, movement_tokens: torch.Tensor, service_role: ServiceRoleOutput,
                current_feature: torch.Tensor) -> DemandAggregationOutput:
        if movement_tokens.ndim != 3:
            raise ValueError("movement_tokens must have shape [N,T,F]")
        candidate_mask = service_role.candidate_mask.bool()
        if tuple(current_feature.shape) != tuple(candidate_mask.shape):
            raise ValueError("current_feature must have shape [N,K]")
        if service_role.relation_context is not None and tuple(service_role.relation_context.shape[:3]) != tuple(service_role.served_mask.shape):
            raise ValueError("RS relation context and masks must share [N,K,T]")
        if tuple(movement_tokens.shape[:2]) != (int(candidate_mask.shape[0]), int(service_role.served_mask.shape[2])):
            raise ValueError("movement token cardinality must match the RS output")
        movement_embedding = self.movement_encoder(movement_tokens.float())
        k = int(candidate_mask.shape[1])
        movement = movement_embedding[:, None, :, :].expand(-1, k, -1, -1)
        conditioned = self.fuse_relation_tokens(movement, service_role.relation_context)
        served_mask = service_role.served_mask.to(device=movement.device).bool()
        unserved_mask = service_role.unserved_mask.to(device=movement.device).bool()
        served_seed = _relation_masked_mean(conditioned, served_mask)
        unserved_seed = _relation_masked_mean(conditioned, unserved_mask)
        query_seed = self.query_seed(torch.cat([
            served_seed, unserved_seed, served_seed - unserved_seed, served_seed * unserved_seed,
            current_feature[..., None].to(device=movement.device, dtype=movement.dtype)
        ], dim=-1))
        served_query = (self.served_query_projection(query_seed) + self.served_query_bias)[..., None, :]
        unserved_query = (self.unserved_query_projection(query_seed) + self.unserved_query_bias)[..., None, :]
        keys = self.key_projection(conditioned)
        values = self.value_projection(conditioned)
        if self.adaptive_attention_enabled:
            served_context, served_weights = masked_attention_pool(query=served_query, keys=keys, values=values, mask=served_mask)
            unserved_context, unserved_weights = masked_attention_pool(query=unserved_query, keys=keys, values=values, mask=unserved_mask)
        else:
            # Fair lower RD: preserve live traffic, the typed service masks,
            # learned capacity, and compute surface, but remove content-based
            # selection among movements.  Every valid movement receives a
            # uniform weight.  Keys and query projections remain functional as
            # bounded post-pooling transforms, so no dormant parameters remain.
            served_weights = _uniform_mask_weights(served_mask, values.dtype)
            unserved_weights = _uniform_mask_weights(unserved_mask, values.dtype)
            transformed = values + 0.25 * torch.tanh(keys)
            served_values = transformed + 0.10 * torch.tanh(served_query)
            unserved_values = transformed + 0.10 * torch.tanh(unserved_query)
            served_context = (served_values * served_weights[..., None]).sum(dim=2)
            unserved_context = (unserved_values * unserved_weights[..., None]).sum(dim=2)
        embedding = self.fusion(torch.cat([
            served_context, unserved_context, served_context - unserved_context, served_context * unserved_context
        ], dim=-1))
        embedding = torch.where(candidate_mask[..., None].to(device=movement.device), embedding, torch.zeros_like(embedding))
        return DemandAggregationOutput(
            candidate_embedding=embedding,
            candidate_query_seed=query_seed,
            served_query=served_query.squeeze(2),
            unserved_query=unserved_query.squeeze(2),
            served_context=served_context,
            unserved_context=unserved_context,
            served_attention_weights=served_weights,
            unserved_attention_weights=unserved_weights,
        )


class StaticRoleAggregation(RelationalDemandAttention):
    """Equal-capacity uniform-pooling RD lower with live demand preserved."""

    semantic_role = "uniform_relation_aware_live_demand_pooling"

    def __init__(self, *, movement_token_dim: int = 8, hidden_dim: int) -> None:
        super().__init__(
            movement_token_dim=movement_token_dim,
            hidden_dim=hidden_dim,
            adaptive_attention_enabled=False,
        )


__all__ = [
    "DemandAggregationOutput",
    "RelationalDemandAttention",
    "StaticRoleAggregation",
]



# ===== original module: relation_assignment_aggregation.py =====
import math
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn

from formal_runtime.models.core import (
    MovementEncoder,
    RelationalDemandAttention,
    _position_baseline,
)
from formal_runtime.models.core import TypedServiceRoleRelation


@dataclass(frozen=True)
class RelationAggregationOutput:
    candidate_embedding: torch.Tensor
    candidate_query_seed: torch.Tensor
    served_query: torch.Tensor
    unserved_query: torch.Tensor
    served_context: torch.Tensor
    unserved_context: torch.Tensor
    served_attention_weights: torch.Tensor
    unserved_attention_weights: torch.Tensor
    relation_used: bool


class RoleOnlyDemandAggregation(nn.Module):
    """Demand lower: assignment remains, live movement values are absent."""

    def __init__(self, *, movement_token_dim: int, hidden_dim: int) -> None:
        super().__init__()
        # Keep the same trainable capacity as the live-demand branch, but feed
        # it a deterministic position-only token baseline. Thus every
        # parameter remains active while token values cannot leak through this
        # lower implementation.
        self.capacity = RelationalDemandAttention(
            movement_token_dim=int(movement_token_dim), hidden_dim=int(hidden_dim)
        )

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return ("service_role", "current_feature", "token_shape_only")

    def forward(self, *, movement_tokens, service_role, current_feature):
        baseline = _position_baseline(movement_tokens.float())
        return self.capacity(
            movement_tokens=baseline,
            service_role=service_role,
            current_feature=current_feature,
        )


class RelationalAssignmentAggregation(nn.Module):
    """Exact original typed service relation plus live-demand attention."""

    semantic_role = "candidate_movement_relational_assignment_and_aggregation"

    def __init__(self, *, movement_token_dim: int, hidden_dim: int, module_seed: int,
                 demand_mode: str = "live_demand") -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(module_seed) * 1000 + 16601)
            self.rs = TypedServiceRoleRelation(hidden_dim=self.hidden_dim)
        if demand_mode not in {"live_demand", "role_only"}:
            raise ValueError("invalid V169 demand mode")
        self.demand_mode = demand_mode
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(module_seed) * 1000 + 16602)
            if demand_mode == "live_demand":
                self.rd = RelationalDemandAttention(
                    movement_token_dim=int(movement_token_dim), hidden_dim=self.hidden_dim
                )
            else:
                self.role_only = RoleOnlyDemandAggregation(
                    movement_token_dim=int(movement_token_dim), hidden_dim=self.hidden_dim
                )
    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return (
            "movement_tokens",
            "token_mask",
            "candidate_mask",
            "candidate_movement_mask",
            "relation_ids",
            "current_feature",
        )

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        token_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        relation_ids: torch.Tensor,
        current_feature: torch.Tensor,
        candidate_phase_ids: torch.Tensor,
    ) -> RelationAggregationOutput:
        del candidate_phase_ids
        role = self.rs(
            relation_ids=relation_ids,
            candidate_movement_mask=candidate_movement_mask,
            token_mask=token_mask,
            candidate_mask=candidate_mask,
        )
        if self.demand_mode == "live_demand":
            output = self.rd(movement_tokens=movement_tokens, service_role=role,
                             current_feature=current_feature)
        else:
            output = self.role_only(movement_tokens=movement_tokens, service_role=role,
                                     current_feature=current_feature)
        return RelationAggregationOutput(
            candidate_embedding=output.candidate_embedding,
            candidate_query_seed=output.candidate_query_seed,
            served_query=output.served_query,
            unserved_query=output.unserved_query,
            served_context=output.served_context,
            unserved_context=output.unserved_context,
            served_attention_weights=output.served_attention_weights,
            unserved_attention_weights=output.unserved_attention_weights,
            relation_used=True,
        )


class _ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.network(value)


def _masked_moments(values: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    weights = mask[..., None].to(dtype=values.dtype)
    denominator = weights.sum(dim=1).clamp_min(1.0)
    mean = (values * weights).sum(dim=1) / denominator
    variance = ((values - mean[:, None, :]).square() * weights).sum(dim=1) / denominator
    valid = mask.any(dim=1)[..., None]
    return (
        torch.where(valid, mean, torch.zeros_like(mean)),
        torch.where(valid, torch.sqrt(variance + 1.0e-6), torch.zeros_like(variance)),
    )


def _phase_fourier(candidate_phase_ids: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    ids = candidate_phase_ids.to(dtype=dtype)
    frequencies = torch.tensor((0.25, 0.5, 1.0, 2.0), device=ids.device, dtype=dtype)
    angles = ids[..., None] * frequencies
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


class GlobalPooledCandidateBaseline(nn.Module):
    """Relation-free lower RA using conventional permutation-invariant global pooling."""

    semantic_role = "relation_free_global_traffic_candidate_baseline"

    def __init__(self, *, movement_token_dim: int, hidden_dim: int, module_seed: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        # Use the same isolated movement-encoder stream as Full RA. The lower
        # changes the relational aggregation mechanism, not shared feature
        # initialization.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(module_seed) * 1000 + 16602)
            self.movement_encoder = MovementEncoder(
                movement_token_dim=int(movement_token_dim), hidden_dim=self.hidden_dim
            )
            self.phase_encoder = nn.Sequential(
                nn.Linear(8, self.hidden_dim), nn.SiLU(), nn.LayerNorm(self.hidden_dim)
            )
            # Bias is omitted because current_feature is already binary and the
            # following fusion layer owns a bias. This also keeps the lower RA
            # within the capacity gate at the smallest smoke hidden width.
            self.current_encoder = nn.Linear(1, self.hidden_dim, bias=False)
            self.fusion = nn.Sequential(
                nn.Linear(4 * self.hidden_dim, self.hidden_dim),
                nn.GELU(),
                nn.LayerNorm(self.hidden_dim),
            )
            self.residual_blocks = nn.ModuleList(
                [_ResidualBlock(self.hidden_dim) for _ in range(2)]
            )

    @staticmethod
    def declared_input_fields() -> Tuple[str, ...]:
        return (
            "movement_tokens",
            "token_mask",
            "candidate_mask",
            "current_feature",
            "candidate_phase_ids",
        )

    def forward(
        self,
        *,
        movement_tokens: torch.Tensor,
        token_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        candidate_movement_mask: torch.Tensor,
        relation_ids: torch.Tensor,
        current_feature: torch.Tensor,
        candidate_phase_ids: torch.Tensor,
    ) -> RelationAggregationOutput:
        # These tensors remain in the common runtime API but cannot influence
        # the lower representation or score.
        del candidate_movement_mask, relation_ids
        token_mask = token_mask.to(device=movement_tokens.device, dtype=torch.bool)
        candidate_mask = candidate_mask.to(device=movement_tokens.device, dtype=torch.bool)
        if tuple(candidate_phase_ids.shape) != tuple(candidate_mask.shape):
            raise ValueError("candidate_phase_ids must match candidate_mask")
        movement = self.movement_encoder(movement_tokens.float())
        mean, dispersion = _masked_moments(movement, token_mask)
        candidate_count = int(candidate_mask.shape[1])
        mean = mean[:, None, :].expand(-1, candidate_count, -1)
        dispersion = dispersion[:, None, :].expand(-1, candidate_count, -1)
        phase = self.phase_encoder(
            _phase_fourier(candidate_phase_ids, dtype=movement.dtype).to(
                dtype=self.phase_encoder[0].weight.dtype
            )
        )
        current = self.current_encoder(
            current_feature[..., None].to(device=movement.device, dtype=movement.dtype)
        )
        candidate = self.fusion(torch.cat((mean, dispersion, phase, current), dim=-1))
        for block in self.residual_blocks:
            candidate = block(candidate)
        candidate = torch.where(candidate_mask[..., None], candidate, torch.zeros_like(candidate))
        global_weights = token_mask.to(dtype=movement.dtype)
        global_weights = global_weights / global_weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_weights = global_weights[:, None, :].expand(-1, candidate_count, -1)
        zeros = torch.zeros_like(candidate)
        return RelationAggregationOutput(
            candidate_embedding=candidate,
            candidate_query_seed=candidate,
            served_query=zeros,
            unserved_query=zeros,
            served_context=mean,
            unserved_context=dispersion,
            served_attention_weights=global_weights,
            unserved_attention_weights=global_weights,
            relation_used=False,
        )


__all__ = [
    "RelationAggregationOutput",
    "RelationalAssignmentAggregation",
    "GlobalPooledCandidateBaseline",
    "RoleOnlyDemandAggregation",
]


# ===== original module: value_critic.py =====
from functools import wraps
from typing import Any

from formal_runtime.models.core import M18TransformerCentralizedCritic


class StandaloneStateValueCritic(M18TransformerCentralizedCritic):
    """Centralized state value used by the lean Relation training path."""

    critic_arch = "standalone_state_value_critic"
    requires_behavior_policy_probabilities = False

    def __init__(self, **kwargs: Any) -> None:
        if "include_candidate_summary" in kwargs:
            raise TypeError("StandaloneStateValueCritic fixes include_candidate_summary=False")
        super().__init__(include_candidate_summary=False, **kwargs)
        self._branch_scale_use_agent_mask = True

    @wraps(M18TransformerCentralizedCritic.forward)
    def forward(self, **kwargs: Any) -> dict[str, Any]:
        output = super().forward(**kwargs)
        output["diagnostics"] = {**dict(output.get("diagnostics", {})), "critic_arch": self.critic_arch,
                                  "critic_candidate_summary_enabled": False}
        return output


__all__ = ["StandaloneStateValueCritic"]


# ===== original module: relation_actor.py =====
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from formal_runtime.models.core import bounded_centered_softsign_policy_logits
from formal_runtime.models.core import (
    GlobalPooledCandidateBaseline,
    RelationalAssignmentAggregation,
)
from formal_runtime.models.core import (
    CurrentRelativeUtility,
    FeatureBasedIndependentCandidateUtility,
    CandidateLocalUtility,
)
from formal_runtime.training.core import V136_CONTEXT_DIM
from formal_runtime.training.core import V169_VARIANTS, validate_variant_contract_v169


def _shape(value: torch.Tensor) -> str:
    return str(list(value.shape))


def _validated_actor_inputs(
    *, movement_tokens: torch.Tensor, movement_token_mask: torch.Tensor,
    cand_feat: torch.Tensor, cand_mask: torch.Tensor,
    candidate_movement_mask: torch.Tensor,
    candidate_movement_relation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if movement_tokens.ndim != 3 or movement_token_mask.shape != movement_tokens.shape[:2]:
        raise ValueError("movement_tokens must be [B,T,F] and movement_token_mask [B,T]")
    if cand_feat.ndim != 3 or cand_mask.shape != cand_feat.shape[:2]:
        raise ValueError("cand_feat must be [B,K,F] and cand_mask [B,K]")
    if cand_feat.shape[-1] != 1:
        raise ValueError(f"V169 requires candidate_feature_dim=1, got {tuple(cand_feat.shape)}")
    expected_relation_shape = (cand_feat.shape[0], cand_feat.shape[1], movement_tokens.shape[1])
    if candidate_movement_mask.shape != expected_relation_shape:
        raise ValueError("candidate_movement_mask must be [B,K,T]")
    tokens = movement_tokens.float()
    candidates = cand_feat.float()
    token_mask = movement_token_mask.to(device=tokens.device, dtype=torch.bool)
    candidate_mask = cand_mask.to(device=tokens.device, dtype=torch.bool)
    binary_relation_mask = candidate_movement_mask.to(device=tokens.device, dtype=torch.bool)
    relation_ids = candidate_movement_relation.to(device=tokens.device, dtype=torch.long)
    if relation_ids.shape != binary_relation_mask.shape:
        raise ValueError("candidate_movement_relation must match candidate_movement_mask")
    if bool(((relation_ids < 0) | (relation_ids >= 4)).any().detach().cpu().item()):
        raise ValueError("candidate_movement_relation values must be in [0, 3]")
    if not torch.equal(binary_relation_mask, relation_ids > 0):
        raise ValueError("candidate_movement_mask must equal candidate_movement_relation > 0")
    return tokens, candidates, token_mask, candidate_mask, relation_ids


class RelationFunctionalActor(nn.Module):
    actor_arch = "relation_functional_actor_v169"
    requires_full_tls_batch = True
    training_gradient_output_names = (
        "raw_candidate_utilities",
        "candidate_embedding_base",
        "candidate_embedding_conditioned",
    )
    full_batch_training_output_names = training_gradient_output_names
    policy_representation_source = "v169_relation_functional_decomposition"
    foundation_variant = "policy_only_base"
    factual_training_enabled = False
    treatment_context_enabled = False

    def __init__(self, *, movement_token_dim: int, candidate_feature_dim: int, variant: str,
                 hidden_dim: int = 64, module_seed: int = 0,
                 use_relative_scoring: Optional[bool] = None,
                 enable_phase_state_encoder: bool = False) -> None:
        super().__init__()
        if int(candidate_feature_dim) != 1:
            raise ValueError("V169 requires candidate_feature_dim=1")
        value = V169_VARIANTS.get(str(variant))
        if value is None:
            raise ValueError("variant must be canonical V169")
        validate_variant_contract_v169(value)
        self.movement_token_dim = int(movement_token_dim)
        self.candidate_feature_dim = 1
        self.hidden_dim = int(hidden_dim)
        self.module_seed = int(module_seed)
        self.variant = value.name
        self.assignment_mode, self.demand_mode, configured_rc_mode = value.modes
        self.use_relative_scoring = (configured_rc_mode == "current_relative") if use_relative_scoring is None else bool(use_relative_scoring)
        self.rc_mode = "current_relative" if self.use_relative_scoring else "independent"
        self.enable_phase_state_encoder = bool(enable_phase_state_encoder)
        self.ra_mode = self.assignment_mode
        if self.assignment_mode == "relational":
            self.ra = RelationalAssignmentAggregation(
                movement_token_dim=self.movement_token_dim,
                hidden_dim=self.hidden_dim,
                module_seed=self.module_seed,
                demand_mode=self.demand_mode,
            )
        else:
            self.ra = GlobalPooledCandidateBaseline(
                movement_token_dim=self.movement_token_dim,
                hidden_dim=self.hidden_dim,
                module_seed=self.module_seed,
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.module_seed * 1000 + 16201)
            self.execution_context_encoder = nn.Sequential(
                nn.Linear(V136_CONTEXT_DIM, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            self.execution_context_gate_raw = nn.Parameter(torch.tensor(0.10))
        if self.enable_phase_state_encoder:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.module_seed * 1000 + 16901)
                self.phase_state_encoder = PhaseStateRelationEncoder(hidden_dim=self.hidden_dim)
                self.phase_state_gate_raw = nn.Parameter(torch.tensor(0.0))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.module_seed * 1000 + 16603)
            self.rc = (
                CurrentRelativeUtility(hidden_dim=self.hidden_dim)
                if self.use_relative_scoring
                else CandidateLocalUtility(hidden_dim=self.hidden_dim)
            )
        self.v169_runtime: Dict[str, Any] = {
            "forward_call_count": 0,
            "execution_forward_count": 0,
            "candidate_embedding_std_last": 0.0,
            "candidate_tie_rate_last": 0.0,
        }

    def relation_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        groups = {
            "ra": list(self.ra.parameters()),
            "rc": list(self.rc.parameters()),
            "native_execution": list(self.execution_context_encoder.parameters())
            + [self.execution_context_gate_raw],
        }
        if self.enable_phase_state_encoder:
            groups["phase_state"] = list(self.phase_state_encoder.parameters()) + [self.phase_state_gate_raw]
        return groups

    def policy_parameters(self) -> List[nn.Parameter]:
        # ``named_parameters`` is the authoritative registration order. It
        # includes the direct execution gate, all active RA pieces, RC, and
        # native execution exactly once, while naturally excluding no
        # trainable lower replacement parameters.
        ordered = [parameter for parameter in self.parameters() if parameter.requires_grad]
        expected = {id(parameter) for parameter in self.parameters() if parameter.requires_grad}
        actual = {id(parameter) for parameter in ordered if parameter.requires_grad}
        if actual != expected or len(actual) != len(ordered):
            raise RuntimeError("V169 policy parameter order does not cover trainable Actor exactly")
        return ordered

    def update_ema(self) -> None:
        return None

    def policy_movement_encoder_parameters(self) -> List[nn.Parameter]:
        if hasattr(self.ra, "rd") and self.demand_mode == "live_demand":
            return list(self.ra.rd.movement_encoder.parameters())
        if self.assignment_mode == "relational" and self.demand_mode == "role_only":
            return list(self.ra.role_only.capacity.movement_encoder.parameters())
        if self.assignment_mode == "relational":
            return []
        return list(self.ra.movement_encoder.parameters())

    def common_candidate_scorer_parameters(self) -> List[nn.Parameter]:
        return self.policy_parameters()

    def base_policy_parameters(self) -> List[nn.Parameter]:
        return self.policy_parameters()

    def treatment_policy_parameters(self) -> List[nn.Parameter]:
        return []

    def factual_parameters(self) -> List[nn.Parameter]:
        return []

    def ema_parameters(self) -> List[nn.Parameter]:
        return []

    def declared_input_fields(self) -> Dict[str, Tuple[str, ...]]:
        return {
            "actor": (
                "movement_tokens", "movement_token_mask", "cand_feat", "cand_mask",
                "candidate_movement_mask", "candidate_movement_relation",
                "candidate_phase_ids", "native_transition_context",
            ),
            "ra": self.ra.declared_input_fields(),
            "rc": self.rc.declared_input_fields(),
            **({"phase_state": ("candidate_movement_relation", "candidate_movement_mask", "movement_token_mask", "cand_mask")} if self.enable_phase_state_encoder else {}),
        }

    def runtime_diagnostics(self) -> Dict[str, Any]:
        return {"variant": self.variant, "assignment_mode": self.assignment_mode,
                "demand_mode": self.demand_mode, "ra_mode": self.ra_mode,
                "rc_mode": self.rc_mode, "use_relative_scoring": self.use_relative_scoring,
                "phase_state_enabled": self.enable_phase_state_encoder, **self.v169_runtime}

    def _condition_execution(self, candidate: torch.Tensor, native_transition_context: Optional[torch.Tensor],
                             candidate_mask: torch.Tensor) -> torch.Tensor:
        if native_transition_context is None:
            context = candidate.new_zeros((*candidate.shape[:2], V136_CONTEXT_DIM))
        else:
            context = torch.as_tensor(native_transition_context, device=candidate.device, dtype=candidate.dtype)
        if tuple(context.shape) != (*candidate.shape[:2], V136_CONTEXT_DIM):
            raise ValueError("native_transition_context must be [B,K,5]")
        encoded = self.execution_context_encoder(context)
        gate = 0.25 * torch.tanh(self.execution_context_gate_raw)
        self.v169_runtime["execution_forward_count"] += 1
        result = candidate + gate * torch.tanh(encoded)
        return torch.where(candidate_mask[..., None], result, torch.zeros_like(result))

    def forward(self, *, movement_tokens: torch.Tensor, movement_token_mask: torch.Tensor,
                cand_feat: torch.Tensor, cand_mask: torch.Tensor,
                candidate_movement_mask: torch.Tensor, candidate_movement_relation: torch.Tensor,
                candidate_phase_ids: Optional[torch.Tensor] = None,
                native_transition_context: Optional[torch.Tensor] = None,
                **optional_runtime_kwargs: Any) -> Dict[str, Any]:
        del optional_runtime_kwargs
        self.v169_runtime["forward_call_count"] += 1
        tokens, candidates, token_mask, candidate_mask, relation_ids = _validated_actor_inputs(
            movement_tokens=movement_tokens,
            movement_token_mask=movement_token_mask,
            cand_feat=cand_feat,
            cand_mask=cand_mask,
            candidate_movement_mask=candidate_movement_mask,
            candidate_movement_relation=candidate_movement_relation,
        )
        if candidate_phase_ids is None:
            phase_ids = torch.arange(
                candidates.shape[1], device=tokens.device, dtype=torch.long
            ).reshape(1, -1).expand(candidates.shape[0], -1)
        else:
            phase_ids = torch.as_tensor(candidate_phase_ids, device=tokens.device, dtype=torch.long)
            if tuple(phase_ids.shape) != tuple(candidate_mask.shape):
                raise ValueError("candidate_phase_ids must match cand_mask [B,K]")
        current_feature = candidates[..., 0]
        aggregate = self.ra(
            movement_tokens=tokens,
            token_mask=token_mask,
            candidate_mask=candidate_mask,
            candidate_movement_mask=candidate_movement_mask,
            relation_ids=relation_ids,
            current_feature=current_feature,
            candidate_phase_ids=phase_ids,
        )
        base_candidate = aggregate.candidate_embedding
        if self.enable_phase_state_encoder:
            phase_state_embedding = self.phase_state_encoder(
                relation_ids=relation_ids, candidate_movement_mask=candidate_movement_mask,
                movement_token_mask=token_mask, candidate_mask=candidate_mask,
            )
            phase_state_gate = 0.25 * torch.tanh(self.phase_state_gate_raw)
            base_candidate = base_candidate + phase_state_gate * phase_state_embedding
            base_candidate = torch.where(candidate_mask[..., None], base_candidate, torch.zeros_like(base_candidate))
        conditioned = self._condition_execution(base_candidate, native_transition_context, candidate_mask)
        utility = self.rc(
            candidate_embedding=conditioned,
            candidate_mask=candidate_mask,
            current_feature=current_feature,
        )
        policy = bounded_centered_softsign_policy_logits(utility.raw_utility, candidate_mask)
        valid_embeddings = conditioned[candidate_mask]
        self.v169_runtime["candidate_embedding_std_last"] = (
            float(valid_embeddings.std().detach().cpu().item()) if valid_embeddings.numel() > 1 else 0.0
        )
        raw = policy["raw_logits"].detach().masked_fill(~candidate_mask, -1.0e9)
        maxima = raw.max(dim=1).values[:, None]
        ties = ((maxima - raw).abs() <= 1.0e-6) & candidate_mask
        self.v169_runtime["candidate_tie_rate_last"] = float(
            (ties.sum(dim=1) > 1).float().mean().detach().cpu().item()
        )
        n, k, token_count = candidates.shape[0], candidates.shape[1], tokens.shape[1]
        duration_logits = conditioned.new_full((n, k, 3), -20.0)
        duration_logits[..., 0] = 20.0
        duration_logits = duration_logits.masked_fill(~candidate_mask[..., None], -1.0e9)
        return {
            "policy_logits": policy["policy_logits"], "logits": policy["policy_logits"],
            "attention_logits": policy["policy_logits"], "raw_logits": policy["raw_logits"],
            "centered_logits": policy["centered_logits"],
            "raw_candidate_utilities": policy["raw_logits"],
            "candidate_embedding_base": base_candidate,
            "candidate_embedding_conditioned": conditioned,
            "candidate_embedding": conditioned,
            "current_reference_embedding": utility.current_reference_embedding,
            "current_candidate_index": utility.current_candidate_index,
            "current_relative_embedding": utility.current_relative_embedding,
            "served_attention_weights": aggregate.served_attention_weights,
            "unserved_attention_weights": aggregate.unserved_attention_weights,
            "candidate_query_seed": aggregate.candidate_query_seed,
            "served_query": aggregate.served_query,
            "unserved_query": aggregate.unserved_query,
            "event_credit_prediction": conditioned.new_zeros((n, k, 4)),
            "event_credit_rank_logits": conditioned.new_zeros((n, k)).masked_fill(~candidate_mask, -1.0e9),
            "movement_factual_pred": conditioned.new_zeros((n, k, token_count, 4)),
            "candidate_treatment_residual": torch.zeros_like(conditioned),
            "duration_logits": duration_logits, "duration_bins": (1, 2, 3),
            "candidate_phase_ids": phase_ids,
            "v169_variant": self.variant, "v169_ra_mode": self.ra_mode,
            "v169_rc_mode": self.rc_mode, "v169_relation_used": aggregate.relation_used,
            "v169_execution_context_enabled": True, "v169_credit_enabled": False,
            "v169_memory_enabled": False, "v169_hold_enabled": False,
            "candidate_dynamics_target_semantics": "v169_relation_only_smdp_gae",
            "candidate_embedding_std": self.v169_runtime["candidate_embedding_std_last"],
            "candidate_tie_rate": self.v169_runtime["candidate_tie_rate_last"],
        }


__all__ = ["RelationFunctionalActor"]

