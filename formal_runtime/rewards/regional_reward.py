from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_REGIONAL_REWARD_DELTA_SCALE = 0.15
DEFAULT_REGIONAL_V2_DELTA_SCALE = 0.15
DEFAULT_REGIONAL_V2_COST_SCALE = 0.20
DEFAULT_REGIONAL_V2_SAFE_COST_THRESHOLD = 0.15

_LOCAL_PRESSURE_WEIGHT = 0.70
_LOCAL_EFFICIENCY_WEIGHT = 0.30
_REGIONAL_LOCAL_WEIGHT = 0.75
_REGIONAL_NEIGHBOR_WEIGHT = 0.25
_V2_DELTA_WEIGHT = 0.40
_V2_EXCESS_POST_COST_WEIGHT = 0.35
_V2_RELEASE_GUARD_WEIGHT = 0.25
_QUEUE_PRESSURE_WEIGHT = 0.60
_WAITING_PRESSURE_WEIGHT = 0.40
_OCCUPANCY_WEIGHT = 0.50
_HALT_WEIGHT = 0.30
_DELAY_WEIGHT = 0.20
_DEFAULT_VEHICLE_LENGTH_METERS = 5.0
_WAITING_NORMALIZER_SECONDS = 60.0
_EPSILON = 1.0e-6


def compute_tls_regional_pressure_efficiency_cost(
    observation: dict[str, Any],
    *,
    lane_metric_snapshot: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    obs = dict(observation or {})
    lane_metrics = _resolve_lane_metrics(obs, lane_metric_snapshot)
    incoming_lanes = _unique_lane_ids(
        obs.get("controlled_lane_ids")
        or obs.get("unique_controlled_lanes")
        or _flatten_lane_groups(obs.get("movement_lane_ids"))
    )
    local_pressure, pressure_parts = _local_pressure(incoming_lanes, lane_metrics, obs)
    local_efficiency = _local_efficiency(incoming_lanes, lane_metrics, obs)
    local_cost = _bounded(_LOCAL_PRESSURE_WEIGHT * local_pressure + _LOCAL_EFFICIENCY_WEIGHT * local_efficiency)
    neighbor_cost, missing_downstream_relation_count = _neighbor_cost(obs, lane_metrics)
    regional_cost = _bounded(
        _REGIONAL_LOCAL_WEIGHT * local_cost + _REGIONAL_NEIGHBOR_WEIGHT * neighbor_cost
    )
    return {
        "regional_cost": float(regional_cost),
        "local_cost": float(local_cost),
        "neighbor_cost": float(neighbor_cost),
        "local_pressure": float(local_pressure),
        "local_efficiency": float(local_efficiency),
        "downstream_pressure": float(neighbor_cost),
        "missing_downstream_relation_count": float(missing_downstream_relation_count),
        "upstream_queue_pressure": float(pressure_parts["upstream_queue_pressure"]),
        "waiting_pressure": float(pressure_parts["waiting_pressure"]),
        "upstream_controlled_lane_count": int(len(incoming_lanes)),
    }


def compute_regional_pressure_efficiency_reward(
    *,
    before_observations: list[dict[str, Any]],
    after_observations: list[dict[str, Any]],
    reward_delta_scale: float = DEFAULT_REGIONAL_REWARD_DELTA_SCALE,
    before_lane_metric_snapshot: dict[str, dict[str, Any]] | None = None,
    after_lane_metric_snapshot: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    before_by_tls = {
        str(obs.get("tls_id", index)): dict(obs or {})
        for index, obs in enumerate(list(before_observations or []))
    }
    after_by_tls = {
        str(obs.get("tls_id", index)): dict(obs or {})
        for index, obs in enumerate(list(after_observations or []))
    }
    tls_ids = [str(obs.get("tls_id", index)) for index, obs in enumerate(list(before_observations or []))]
    if not tls_ids:
        tls_ids = sorted(after_by_tls)

    before_rows = [
        compute_tls_regional_pressure_efficiency_cost(
            before_by_tls.get(tls_id, {}),
            lane_metric_snapshot=before_lane_metric_snapshot,
        )
        for tls_id in tls_ids
    ]
    after_rows = [
        compute_tls_regional_pressure_efficiency_cost(
            after_by_tls.get(tls_id, {}),
            lane_metric_snapshot=after_lane_metric_snapshot,
        )
        for tls_id in tls_ids
    ]
    scale = max(_EPSILON, _safe_float(reward_delta_scale, DEFAULT_REGIONAL_REWARD_DELTA_SCALE))
    regional_before = _row_array(before_rows, "regional_cost")
    regional_after = _row_array(after_rows, "regional_cost")
    regional_delta = regional_before - regional_after
    reward_values = np.tanh(regional_delta / scale).astype(np.float32)
    reward_delta_scale_values = np.full(reward_values.shape, float(scale), dtype=np.float32)
    return {
        "tls_ids": tls_ids,
        "reward_values": reward_values,
        "regional_reward_values": reward_values,
        "regional_cost_before_values": regional_before,
        "regional_cost_after_values": regional_after,
        "regional_cost_delta_values": regional_delta.astype(np.float32),
        "local_cost_before_values": _row_array(before_rows, "local_cost"),
        "local_cost_after_values": _row_array(after_rows, "local_cost"),
        "neighbor_cost_before_values": _row_array(before_rows, "neighbor_cost"),
        "neighbor_cost_after_values": _row_array(after_rows, "neighbor_cost"),
        "local_pressure_before_values": _row_array(before_rows, "local_pressure"),
        "local_pressure_after_values": _row_array(after_rows, "local_pressure"),
        "local_efficiency_before_values": _row_array(before_rows, "local_efficiency"),
        "local_efficiency_after_values": _row_array(after_rows, "local_efficiency"),
        "downstream_pressure_before_values": _row_array(before_rows, "downstream_pressure"),
        "downstream_pressure_after_values": _row_array(after_rows, "downstream_pressure"),
        "missing_downstream_relation_count_values": _row_array(after_rows, "missing_downstream_relation_count"),
        "reward_delta_scale_values": reward_delta_scale_values,
        "reward_delta_scale": float(scale),
        "component_contribution_mean_abs": {
            "regional_reward": _mean_abs(reward_values),
            "local_cost_delta": _mean_abs(_row_array(before_rows, "local_cost") - _row_array(after_rows, "local_cost")),
            "neighbor_cost_delta": _mean_abs(_row_array(before_rows, "neighbor_cost") - _row_array(after_rows, "neighbor_cost")),
        },
    }


def compute_regional_pressure_efficiency_v2_reward(
    *,
    before_observations: list[dict[str, Any]],
    after_observations: list[dict[str, Any]],
    delta_scale: float = DEFAULT_REGIONAL_V2_DELTA_SCALE,
    cost_scale: float = DEFAULT_REGIONAL_V2_COST_SCALE,
    safe_cost_threshold: float = DEFAULT_REGIONAL_V2_SAFE_COST_THRESHOLD,
    before_lane_metric_snapshot: dict[str, dict[str, Any]] | None = None,
    after_lane_metric_snapshot: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    before_by_tls = {
        str(obs.get("tls_id", index)): dict(obs or {})
        for index, obs in enumerate(list(before_observations or []))
    }
    after_by_tls = {
        str(obs.get("tls_id", index)): dict(obs or {})
        for index, obs in enumerate(list(after_observations or []))
    }
    tls_ids = [str(obs.get("tls_id", index)) for index, obs in enumerate(list(before_observations or []))]
    if not tls_ids:
        tls_ids = sorted(after_by_tls)

    before_rows = [
        compute_tls_regional_pressure_efficiency_cost(
            before_by_tls.get(tls_id, {}),
            lane_metric_snapshot=before_lane_metric_snapshot,
        )
        for tls_id in tls_ids
    ]
    after_rows = [
        compute_tls_regional_pressure_efficiency_cost(
            after_by_tls.get(tls_id, {}),
            lane_metric_snapshot=after_lane_metric_snapshot,
        )
        for tls_id in tls_ids
    ]
    release_rows = []
    for index, tls_id in enumerate(tls_ids):
        after_obs = after_by_tls.get(tls_id, {})
        release_lane_metric_snapshot = (
            after_lane_metric_snapshot
            if after_lane_metric_snapshot is not None
            else dict(after_obs.get("lane_metric_snapshot", {}) or {})
        )
        release_rows.append(
            _effective_release_guard(
                before_by_tls.get(tls_id, {}),
                lane_metric_snapshot=release_lane_metric_snapshot,
                cost_row=before_rows[index] if index < len(before_rows) else {},
            )
        )

    delta_scale_value = max(_EPSILON, _safe_float(delta_scale, DEFAULT_REGIONAL_V2_DELTA_SCALE))
    cost_scale_value = max(_EPSILON, _safe_float(cost_scale, DEFAULT_REGIONAL_V2_COST_SCALE))
    safe_threshold_value = _bounded(_safe_float(safe_cost_threshold, DEFAULT_REGIONAL_V2_SAFE_COST_THRESHOLD))

    regional_before = _row_array(before_rows, "regional_cost")
    regional_after = _row_array(after_rows, "regional_cost")
    regional_delta = regional_before - regional_after
    delta_improvement = np.tanh(regional_delta / float(delta_scale_value)).astype(np.float32)
    excess_post_cost_penalty = np.clip(
        (regional_after - float(safe_threshold_value)) / float(cost_scale_value),
        0.0,
        1.0,
    ).astype(np.float32)
    effective_release_guard = _row_array(release_rows, "effective_release_guard")
    reward_raw = (
        _V2_DELTA_WEIGHT * delta_improvement
        - _V2_EXCESS_POST_COST_WEIGHT * excess_post_cost_penalty
        + _V2_RELEASE_GUARD_WEIGHT * effective_release_guard
    )
    reward_nan_count = np.asarray(~np.isfinite(reward_raw), dtype=np.float32)
    reward_inf_count = np.asarray(np.isinf(reward_raw), dtype=np.float32)
    reward_values = np.clip(np.nan_to_num(reward_raw, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)
    delta_scale_values = np.full(reward_values.shape, float(delta_scale_value), dtype=np.float32)
    cost_scale_values = np.full(reward_values.shape, float(cost_scale_value), dtype=np.float32)
    safe_cost_threshold_values = np.full(reward_values.shape, float(safe_threshold_value), dtype=np.float32)

    return {
        "tls_ids": tls_ids,
        "reward_values": reward_values,
        "regional_reward_values": reward_values,
        "regional_cost_before_values": regional_before,
        "regional_cost_after_values": regional_after,
        "regional_cost_delta_values": regional_delta.astype(np.float32),
        "local_cost_before_values": _row_array(before_rows, "local_cost"),
        "local_cost_after_values": _row_array(after_rows, "local_cost"),
        "neighbor_cost_before_values": _row_array(before_rows, "neighbor_cost"),
        "neighbor_cost_after_values": _row_array(after_rows, "neighbor_cost"),
        "local_pressure_before_values": _row_array(before_rows, "local_pressure"),
        "local_pressure_after_values": _row_array(after_rows, "local_pressure"),
        "local_efficiency_before_values": _row_array(before_rows, "local_efficiency"),
        "local_efficiency_after_values": _row_array(after_rows, "local_efficiency"),
        "downstream_pressure_before_values": _row_array(before_rows, "downstream_pressure"),
        "downstream_pressure_after_values": _row_array(after_rows, "downstream_pressure"),
        "missing_downstream_relation_count_values": _row_array(after_rows, "missing_downstream_relation_count"),
        "reward_delta_scale_values": delta_scale_values,
        "reward_delta_scale": float(delta_scale_value),
        "delta_improvement_values": delta_improvement,
        "excess_post_cost_penalty_values": excess_post_cost_penalty,
        "effective_release_guard_values": effective_release_guard,
        "served_demand_share_values": _row_array(release_rows, "served_demand_share"),
        "served_blocked_demand_ratio_values": _row_array(release_rows, "served_blocked_demand_ratio"),
        "demand_gate_values": _row_array(release_rows, "demand_gate"),
        "pressure_gate_values": _row_array(release_rows, "pressure_gate"),
        "delta_scale_values": delta_scale_values,
        "cost_scale_values": cost_scale_values,
        "safe_cost_threshold_values": safe_cost_threshold_values,
        "reward_nan_count_values": reward_nan_count,
        "reward_inf_count_values": reward_inf_count,
        "component_contribution_mean_abs": {
            "delta_improvement": _mean_abs(_V2_DELTA_WEIGHT * delta_improvement),
            "excess_post_cost_penalty": _mean_abs(_V2_EXCESS_POST_COST_WEIGHT * excess_post_cost_penalty),
            "effective_release_guard": _mean_abs(_V2_RELEASE_GUARD_WEIGHT * effective_release_guard),
        },
    }


def _resolve_lane_metrics(
    observation: dict[str, Any],
    lane_metric_snapshot: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    combined: dict[str, dict[str, Any]] = {}
    for source in (observation.get("lane_metric_snapshot"), lane_metric_snapshot):
        for lane_id, metrics in dict(source or {}).items():
            combined[str(lane_id)] = dict(metrics or {})
    return combined


def _effective_release_guard(
    observation: dict[str, Any],
    *,
    lane_metric_snapshot: dict[str, dict[str, Any]] | None,
    cost_row: dict[str, Any],
) -> dict[str, float]:
    obs = dict(observation or {})
    lane_metrics = _resolve_lane_metrics(obs, lane_metric_snapshot)
    demand = _array(obs.get("movement_incoming_demand_totals"))
    downstream_values = _array(obs.get("movement_downstream_blockage_values"))
    relation = _candidate_relation_row(obs, int(demand.size))
    receiving = list(obs.get("movement_receiving_lane_ids") or [])
    total_demand = float(np.sum(demand)) if demand.size else 0.0
    served_total = 0.0
    served_observed = 0.0
    served_blocked = 0.0
    token_count = max(int(demand.size), len(relation), len(receiving))
    for token_index in range(token_count):
        served = bool(relation[token_index]) if token_index < len(relation) else False
        token_demand = float(demand[token_index]) if token_index < demand.size else 0.0
        if not served or token_demand <= _EPSILON:
            continue
        served_total += token_demand
        lane_ids = _unique_lane_ids(receiving[token_index] if token_index < len(receiving) else [])
        if not lane_ids:
            continue
        blockage = _downstream_blockage(lane_ids, lane_metrics)
        if blockage is None and token_index < downstream_values.size:
            blockage = _bounded(float(downstream_values[token_index]))
        if blockage is None:
            continue
        served_observed += token_demand
        served_blocked += token_demand * float(blockage)
    served_demand_share = _bounded(served_total / max(total_demand, _EPSILON)) if total_demand > _EPSILON else 0.0
    observed_share = _bounded(served_observed / max(served_total, _EPSILON)) if served_total > _EPSILON else 0.0
    served_blocked_demand_ratio = (
        _bounded(served_blocked / max(served_observed, _EPSILON))
        if served_observed > _EPSILON
        else 0.0
    )
    demand_gate = _bounded(total_demand / (total_demand + 1.0)) if total_demand > _EPSILON else 0.0
    activity_gate = _bounded(
        max(
            _safe_float(cost_row.get("local_pressure"), 0.0) / 0.25,
            _safe_float(cost_row.get("local_efficiency"), 0.0) / 0.50,
        )
    )
    effective_release_guard = _bounded(
        demand_gate
        * activity_gate
        * served_demand_share
        * observed_share
        * (1.0 - served_blocked_demand_ratio)
    )
    return {
        "effective_release_guard": float(effective_release_guard),
        "served_demand_share": float(served_demand_share),
        "served_blocked_demand_ratio": float(served_blocked_demand_ratio),
        "demand_gate": float(demand_gate),
        "pressure_gate": float(activity_gate),
    }


def _local_pressure(
    incoming_lanes: list[str],
    lane_metrics: dict[str, dict[str, Any]],
    observation: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    if incoming_lanes:
        queue_equivalent = 0.0
        storage_capacity = 0.0
        waiting_total = 0.0
        vehicle_total = 0.0
        for lane_id in incoming_lanes:
            metrics = dict(lane_metrics.get(lane_id, {}) or {})
            halt_count = _safe_float(metrics.get("halt_count", metrics.get("halting_count", 0.0)))
            queue_length = _safe_float(metrics.get("queue_length_meters", metrics.get("queue_length", 0.0)))
            queue_equivalent += max(halt_count, queue_length / _DEFAULT_VEHICLE_LENGTH_METERS)
            lane_length = _safe_float(metrics.get("lane_length_meters", metrics.get("length", 0.0)), 0.0)
            storage_capacity += max(1.0, lane_length / _DEFAULT_VEHICLE_LENGTH_METERS)
            waiting_total += _safe_float(metrics.get("waiting_time_total", metrics.get("waiting_time", 0.0)))
            vehicle_total += _lane_vehicle_count(metrics)
        upstream_queue_pressure = _bounded(queue_equivalent / max(storage_capacity, 1.0))
        waiting_pressure = _bounded(waiting_total / max(vehicle_total * _WAITING_NORMALIZER_SECONDS, _WAITING_NORMALIZER_SECONDS))
    else:
        queue_values = _array(observation.get("movement_queue_storage_ratios"))
        wait_values = _array(observation.get("movement_wait_urgency_values"))
        upstream_queue_pressure = _bounded(float(np.mean(queue_values)) if queue_values.size else 0.0)
        waiting_pressure = _bounded(float(np.mean(wait_values)) if wait_values.size else 0.0)
    local_pressure = _bounded(
        _QUEUE_PRESSURE_WEIGHT * upstream_queue_pressure
        + _WAITING_PRESSURE_WEIGHT * waiting_pressure
    )
    return local_pressure, {
        "upstream_queue_pressure": upstream_queue_pressure,
        "waiting_pressure": waiting_pressure,
    }


def _local_efficiency(
    incoming_lanes: list[str],
    lane_metrics: dict[str, dict[str, Any]],
    observation: dict[str, Any],
) -> float:
    if not incoming_lanes:
        running = _array(observation.get("movement_upstream_running_ratios"))
        if running.size:
            return _bounded(float(np.mean(1.0 - np.clip(running, 0.0, 1.0))))
        return 0.0
    time_loss_total = 0.0
    time_loss_weight = 0.0
    delay_weighted = 0.0
    vehicle_total = 0.0
    for lane_id in incoming_lanes:
        metrics = dict(lane_metrics.get(lane_id, {}) or {})
        vehicles = max(0.0, _lane_vehicle_count(metrics))
        vehicle_total += vehicles
        time_loss = _time_loss_metric(metrics)
        if time_loss is not None:
            time_loss_total += max(0.0, time_loss)
            time_loss_weight += max(1.0, vehicles)
        speed_limit = max(_EPSILON, _safe_float(metrics.get("speed_limit", metrics.get("allowed_speed", 0.0)), 0.0))
        mean_speed = _safe_float(metrics.get("mean_speed", metrics.get("speed", 0.0)), 0.0)
        delay_proxy = max(0.0, 1.0 - mean_speed / speed_limit) if speed_limit > _EPSILON else 0.0
        delay_weighted += vehicles * _bounded(delay_proxy)
    if time_loss_weight > 0.0:
        return _bounded(time_loss_total / max(time_loss_weight * _WAITING_NORMALIZER_SECONDS, 1.0))
    return _bounded(delay_weighted / max(vehicle_total, 1.0))


def _neighbor_cost(observation: dict[str, Any], lane_metrics: dict[str, dict[str, Any]]) -> tuple[float, int]:
    demand = _array(observation.get("movement_incoming_demand_totals"))
    downstream_values = _array(observation.get("movement_downstream_blockage_values"))
    relation = _candidate_relation_row(observation, int(demand.size))
    receiving = list(observation.get("movement_receiving_lane_ids") or [])
    served_blocked = 0.0
    served_total = 0.0
    missing_count = 0
    token_count = max(int(demand.size), len(relation), len(receiving))
    for token_index in range(token_count):
        served = bool(relation[token_index]) if token_index < len(relation) else False
        token_demand = float(demand[token_index]) if token_index < demand.size else 0.0
        lane_ids = _unique_lane_ids(receiving[token_index] if token_index < len(receiving) else [])
        if not lane_ids:
            missing_count += 1
            continue
        if not served:
            continue
        blockage = _downstream_blockage(lane_ids, lane_metrics)
        if blockage is None and token_index < downstream_values.size:
            blockage = _bounded(float(downstream_values[token_index]))
        if blockage is None:
            missing_count += 1
            continue
        served_blocked += token_demand * float(blockage)
        served_total += token_demand
    if served_total <= _EPSILON:
        return 0.0, int(missing_count)
    return _bounded(served_blocked / max(served_total, _EPSILON)), int(missing_count)


def _candidate_relation_row(observation: dict[str, Any], fallback_length: int) -> np.ndarray:
    relation = np.asarray(observation.get("candidate_movement_mask", []), dtype=np.bool_)
    selected = _safe_int(
        observation.get(
            "selected_action_idx",
            observation.get("action_idx", observation.get("requested_action_idx", 0)),
        ),
        0,
    )
    if relation.ndim == 2 and 0 <= selected < relation.shape[0]:
        return relation[selected].astype(np.bool_, copy=False)
    if relation.ndim == 1:
        return relation.astype(np.bool_, copy=False)
    return np.ones((int(max(0, fallback_length)),), dtype=np.bool_)


def _downstream_blockage(lane_ids: list[str], lane_metrics: dict[str, dict[str, Any]]) -> float | None:
    values = []
    weights = []
    for lane_id in lane_ids:
        metrics = dict(lane_metrics.get(lane_id, {}) or {})
        if not metrics:
            continue
        lane_length = max(1.0, _safe_float(metrics.get("lane_length_meters", metrics.get("length", 0.0)), 0.0))
        storage = max(1.0, lane_length / _DEFAULT_VEHICLE_LENGTH_METERS)
        occupancy = _safe_float(metrics.get("occupancy", metrics.get("occupancy_ratio", 0.0)), 0.0)
        occupancy_ratio = occupancy / 100.0 if occupancy > 1.0 else occupancy
        halt_ratio = _safe_float(metrics.get("halt_count", metrics.get("halting_count", 0.0))) / storage
        speed_limit = max(_EPSILON, _safe_float(metrics.get("speed_limit", metrics.get("allowed_speed", 0.0)), 0.0))
        mean_speed = _safe_float(metrics.get("mean_speed", metrics.get("speed", 0.0)), 0.0)
        downstream_delay_proxy = max(0.0, 1.0 - mean_speed / speed_limit) if speed_limit > _EPSILON else 0.0
        values.append(
            _bounded(
                _OCCUPANCY_WEIGHT * _bounded(occupancy_ratio)
                + _HALT_WEIGHT * _bounded(halt_ratio)
                + _DELAY_WEIGHT * _bounded(downstream_delay_proxy)
            )
        )
        weights.append(max(1.0, _lane_vehicle_count(metrics)))
    if not values:
        return None
    return _bounded(float(np.average(np.asarray(values, dtype=np.float64), weights=np.asarray(weights, dtype=np.float64))))


def _row_array(rows: list[dict[str, float]], key: str) -> np.ndarray:
    return np.asarray([_safe_float(row.get(key)) for row in rows], dtype=np.float32)


def _flatten_lane_groups(groups: Any) -> list[str]:
    out: list[str] = []
    for group in list(groups or []):
        if isinstance(group, (list, tuple, set)):
            out.extend(str(value) for value in group if str(value))
        elif str(group):
            out.append(str(group))
    return out


def _unique_lane_ids(values: Any) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    if isinstance(values, str):
        iterable = [values]
    else:
        iterable = list(values or [])
    for value in iterable:
        lane_id = str(value)
        if lane_id and lane_id not in seen:
            seen.add(lane_id)
            out.append(lane_id)
    return out


def _time_loss_metric(metrics: dict[str, Any]) -> float | None:
    for key in ("time_loss_total", "time_loss", "timeLoss", "accumulated_time_loss"):
        if key in metrics:
            return _safe_float(metrics.get(key), 0.0)
    return None


def _lane_vehicle_count(metrics: dict[str, Any]) -> float:
    return max(0.0, _safe_float(metrics.get("vehicle_count", metrics.get("vehicle_number", metrics.get("count", 0.0)))))


def _array(values: Any) -> np.ndarray:
    try:
        array = np.asarray([] if values is None else values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return np.zeros((0,), dtype=np.float64)
    array = np.where(np.isfinite(array), array, 0.0)
    return np.maximum(0.0, array)


def _bounded(value: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed):
        return 0.0
    return float(max(0.0, min(1.0, parsed)))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(parsed):
        return float(default)
    return parsed


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _mean_abs(values: Any) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if int(array.size) <= 0:
        return 0.0
    return float(np.mean(np.abs(array)))
