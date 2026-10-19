from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_DOWNSTREAM_EFFICIENCY_LOCAL_SCALE = 0.05
DEFAULT_DOWNSTREAM_EFFICIENCY_NETWORK_SCALE = 0.03

_LOCAL_Q_WEIGHT = 0.50
_LOCAL_B_WEIGHT = 0.30
_LOCAL_W_WEIGHT = 0.20
_NETWORK_MEAN_WEIGHT = 0.70
_NETWORK_MAX_WEIGHT = 0.30
_REWARD_LOCAL_WEIGHT = 0.80
_REWARD_NETWORK_WEIGHT = 0.15
_REWARD_COMPLETION_WEIGHT = 0.05
_AFTER_COST_PENALTY = 0.10
_MAX_WAIT_SHARE = 0.15
_EPSILON = 1.0e-6


def compute_tls_downstream_efficiency_cost(observation: dict[str, Any]) -> dict[str, float]:
    demand = _array(observation.get("movement_incoming_demand_totals"))
    queue = _bounded_array(observation.get("movement_queue_storage_ratios"))
    blockage = _bounded_array(observation.get("movement_downstream_blockage_values"))
    wait = _bounded_array(observation.get("movement_wait_urgency_values"))
    length = int(max(demand.size, queue.size, blockage.size, wait.size))
    demand = _pad(demand, length)
    queue = _pad(queue, length)
    blockage = _pad(blockage, length)
    wait = _pad(wait, length)

    weights = _demand_weights(demand, length)
    q_value = _bounded(float(np.sum(weights * queue))) if length else 0.0
    b_value = _bounded(float(np.sum(weights * blockage))) if length else 0.0
    wait_weighted = _bounded(float(np.sum(weights * wait))) if length else 0.0
    wait_max = _bounded(float(np.max(wait))) if wait.size else 0.0
    w_value = _bounded((1.0 - _MAX_WAIT_SHARE) * wait_weighted + _MAX_WAIT_SHARE * wait_max)
    local_cost = _bounded(_LOCAL_Q_WEIGHT * q_value + _LOCAL_B_WEIGHT * b_value + _LOCAL_W_WEIGHT * w_value)
    return {
        "Q": q_value,
        "B": b_value,
        "W": w_value,
        "wait_max": wait_max,
        "C_local": local_cost,
        "demand_total": _safe_float(observation.get("deduped_incoming_demand_total", float(np.sum(demand)))),
    }


def compute_downstream_network_efficiency_reward(
    *,
    before_observations: list[dict[str, Any]],
    after_observations: list[dict[str, Any]],
    episode_counter_before: dict[str, Any] | None = None,
    episode_counter_after: dict[str, Any] | None = None,
    local_scale: float = DEFAULT_DOWNSTREAM_EFFICIENCY_LOCAL_SCALE,
    network_scale: float = DEFAULT_DOWNSTREAM_EFFICIENCY_NETWORK_SCALE,
    local_weight: float = _REWARD_LOCAL_WEIGHT,
    network_weight: float = _REWARD_NETWORK_WEIGHT,
    completion_weight: float = _REWARD_COMPLETION_WEIGHT,
    completion_scale: float = 1.0,
    fairness_weight: float = 0.0,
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

    before_cost_rows = [compute_tls_downstream_efficiency_cost(before_by_tls.get(tls_id, {})) for tls_id in tls_ids]
    after_cost_rows = [compute_tls_downstream_efficiency_cost(after_by_tls.get(tls_id, {})) for tls_id in tls_ids]
    cost_before = np.asarray([row["C_local"] for row in before_cost_rows], dtype=np.float32)
    cost_after = np.asarray([row["C_local"] for row in after_cost_rows], dtype=np.float32)
    q_before = np.asarray([row["Q"] for row in before_cost_rows], dtype=np.float32)
    q_after = np.asarray([row["Q"] for row in after_cost_rows], dtype=np.float32)
    b_before = np.asarray([row["B"] for row in before_cost_rows], dtype=np.float32)
    b_after = np.asarray([row["B"] for row in after_cost_rows], dtype=np.float32)
    w_before = np.asarray([row["W"] for row in before_cost_rows], dtype=np.float32)
    w_after = np.asarray([row["W"] for row in after_cost_rows], dtype=np.float32)

    local_scale_value = max(_EPSILON, _safe_float(local_scale, DEFAULT_DOWNSTREAM_EFFICIENCY_LOCAL_SCALE))
    network_scale_value = max(_EPSILON, _safe_float(network_scale, DEFAULT_DOWNSTREAM_EFFICIENCY_NETWORK_SCALE))
    local_improvement = np.tanh((cost_before - cost_after) / local_scale_value).astype(np.float32)
    local_signal = (local_improvement - _AFTER_COST_PENALTY * cost_after).astype(np.float32)
    network_before = _network_cost(cost_before)
    network_after = _network_cost(cost_after)
    network_improvement_value = float(math.tanh((network_before - network_after) / network_scale_value))
    network_improvement = np.full(cost_after.shape, network_improvement_value, dtype=np.float32)
    completion_scale_value = _safe_float(completion_scale, 1.0)
    if not math.isfinite(completion_scale_value) or completion_scale_value < 0.0:
        raise ValueError("completion_scale must be finite and non-negative")
    completion_value = _bounded(
        completion_scale_value
        * _completion_signal(
            episode_counter_before=episode_counter_before,
            episode_counter_after=episode_counter_after,
        )
    )
    completion_signal = np.full(cost_after.shape, completion_value, dtype=np.float32)
    fairness_weight_value = max(0.0, _safe_float(fairness_weight, 0.0))
    fairness_penalty = np.asarray(
        [-fairness_weight_value * row["wait_max"] for row in after_cost_rows],
        dtype=np.float32,
    )
    raw_weights = np.maximum(
        0.0,
        np.asarray([local_weight, network_weight, completion_weight], dtype=np.float64),
    )
    weight_total = float(np.sum(raw_weights))
    if not math.isfinite(weight_total) or weight_total <= _EPSILON:
        raise ValueError("downstream efficiency reward weights must have a positive finite sum")
    local_weight_value, network_weight_value, completion_weight_value = (
        raw_weights / weight_total
    ).tolist()
    reward_values = np.clip(
        local_weight_value * local_signal
        + network_weight_value * network_improvement
        + completion_weight_value * completion_signal
        + fairness_penalty,
        -1.0,
        1.0,
    ).astype(np.float32)

    local_contribution = (local_weight_value * local_signal).astype(np.float32)
    network_contribution = (network_weight_value * network_improvement).astype(np.float32)
    completion_contribution = (completion_weight_value * completion_signal).astype(np.float32)
    return {
        "tls_ids": tls_ids,
        "reward_values": reward_values,
        "local_signal_values": local_signal,
        "network_improvement_values": network_improvement,
        "completion_signal_values": completion_signal,
        "fairness_penalty_values": fairness_penalty,
        "local_cost_before_values": cost_before,
        "local_cost_after_values": cost_after,
        "local_improvement_values": local_improvement,
        "Q_before_values": q_before,
        "Q_after_values": q_after,
        "B_before_values": b_before,
        "B_after_values": b_after,
        "W_before_values": w_before,
        "W_after_values": w_after,
        "local_contribution_values": local_contribution,
        "network_contribution_values": network_contribution,
        "completion_contribution_values": completion_contribution,
        "network_cost_before": float(network_before),
        "network_cost_after": float(network_after),
        "local_scale": float(local_scale_value),
        "network_scale": float(network_scale_value),
        "completion_scale": float(completion_scale_value),
        "reward_weights": {
            "local": float(local_weight_value),
            "network": float(network_weight_value),
            "completion": float(completion_weight_value),
        },
        "component_contribution_mean_abs": {
            "local_signal": _mean_abs(local_contribution),
            "network_improvement": _mean_abs(network_contribution),
            "completion_signal": _mean_abs(completion_contribution),
            "fairness_penalty": _mean_abs(fairness_penalty),
        },
    }


def compute_v96_explicit_nonduplicated_reward(
    *,
    before_observations: list[dict[str, Any]],
    after_observations: list[dict[str, Any]],
    episode_counter_before: dict[str, Any] | None = None,
    episode_counter_after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose the V96 reward from four explicit, non-overlaid components."""

    legacy = compute_downstream_network_efficiency_reward(
        before_observations=before_observations,
        after_observations=after_observations,
        episode_counter_before=episode_counter_before,
        episode_counter_after=episode_counter_after,
    )
    local_improvement = np.asarray(
        legacy["local_improvement_values"], dtype=np.float32
    )
    network_improvement = np.asarray(
        legacy["network_improvement_values"], dtype=np.float32
    )
    completion = np.asarray(
        legacy["completion_signal_values"], dtype=np.float32
    )
    local_cost_after = np.asarray(
        legacy["local_cost_after_values"], dtype=np.float32
    )
    network_cost_after = float(legacy["network_cost_after"])
    persistent_burden = np.asarray(
        0.70 * local_cost_after + 0.30 * network_cost_after,
        dtype=np.float32,
    )
    local_contribution = np.asarray(0.80 * local_improvement, dtype=np.float32)
    network_contribution = np.asarray(
        0.15 * network_improvement, dtype=np.float32
    )
    completion_contribution = np.asarray(0.05 * completion, dtype=np.float32)
    burden_contribution = np.asarray(-0.15 * persistent_burden, dtype=np.float32)
    reward_values = np.clip(
        local_contribution
        + network_contribution
        + completion_contribution
        + burden_contribution,
        -1.0,
        1.0,
    ).astype(np.float32)
    zero_penalty = np.zeros_like(reward_values, dtype=np.float32)
    result = dict(legacy)
    result.update(
        {
            "reward_values": reward_values,
            "local_signal_values": local_improvement,
            "fairness_penalty_values": zero_penalty,
            "persistent_burden_values": persistent_burden,
            "local_improvement_contribution_values": local_contribution,
            "network_improvement_contribution_values": network_contribution,
            "completion_contribution_values": completion_contribution,
            "persistent_burden_contribution_values": burden_contribution,
            "local_contribution_values": local_contribution,
            "network_contribution_values": network_contribution,
            "reward_semantics_version": (
                "v96_local_network_improvement_completion_persistent_burden_v1"
            ),
            "reward_weights": {
                "local_improvement": 0.80,
                "network_improvement": 0.15,
                "completion": 0.05,
                "persistent_burden": 0.15,
            },
            "component_contribution_mean_abs": {
                "local_improvement": _mean_abs(local_contribution),
                "network_improvement": _mean_abs(network_contribution),
                "completion": _mean_abs(completion_contribution),
                "persistent_burden": _mean_abs(burden_contribution),
            },
        }
    )
    return result


def _network_cost(cost_values: np.ndarray) -> float:
    finite = np.asarray(cost_values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if int(finite.size) <= 0:
        return 0.0
    return _bounded(_NETWORK_MEAN_WEIGHT * float(np.mean(finite)) + _NETWORK_MAX_WEIGHT * float(np.max(finite)))


def _completion_signal(*, episode_counter_before: dict[str, Any] | None, episode_counter_after: dict[str, Any] | None) -> float:
    before = dict(episode_counter_before or {})
    after = dict(episode_counter_after or {})
    arrived_delta = max(0.0, _safe_float(after.get("arrived_vehicle_count")) - _safe_float(before.get("arrived_vehicle_count")))
    departed_total = max(_safe_float(after.get("departed_vehicle_count")), _safe_float(before.get("departed_vehicle_count")))
    active_reference = max(1.0, departed_total - _safe_float(before.get("arrived_vehicle_count")))
    return _bounded(arrived_delta / active_reference)


def _demand_weights(demand: np.ndarray, length: int) -> np.ndarray:
    if length <= 0:
        return np.zeros((0,), dtype=np.float32)
    sanitized = np.asarray(demand, dtype=np.float64).reshape(-1)
    sanitized = np.where(np.isfinite(sanitized), np.maximum(0.0, sanitized), 0.0)
    if sanitized.size != length:
        sanitized = _pad(sanitized, length)
    total = float(np.sum(sanitized))
    if total <= _EPSILON:
        return np.full((length,), 1.0 / float(length), dtype=np.float32)
    return (sanitized / total).astype(np.float32)


def _array(values: Any) -> np.ndarray:
    try:
        array = np.asarray([] if values is None else values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return np.zeros((0,), dtype=np.float64)
    array = np.where(np.isfinite(array), array, 0.0)
    return np.maximum(0.0, array)


def _bounded_array(values: Any) -> np.ndarray:
    return np.clip(_array(values), 0.0, 1.0)


def _pad(array: np.ndarray, length: int) -> np.ndarray:
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    if int(array.size) >= int(length):
        return array[: int(length)]
    result = np.zeros((int(length),), dtype=np.float64)
    if int(array.size) > 0:
        result[: int(array.size)] = array
    return result


def _bounded(value: float) -> float:
    if not math.isfinite(float(value)):
        return 0.0
    return float(max(0.0, min(1.0, float(value))))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(parsed):
        return float(default)
    return parsed


def _mean_abs(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if int(array.size) <= 0:
        return 0.0
    return float(np.mean(np.abs(array)))
