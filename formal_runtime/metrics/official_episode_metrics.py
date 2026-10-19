from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from formal_runtime.training.core import upsert_csv_row_atomic

_ALLOWED_EXTRA_FIELDS = [
    "experiment_label",
    "sumo_metric_profile",
    "reward_mode",
    "base_seed",
    "episode_seed",
    "episode_seed_mode",
    "sumo_seed",
    "sumo_steps_per_decision",
    "episode_decision_count",
    "lanearea_average_speed",
    "average_queue_length",
    "total_waiting_time",
    "halting_vehicles",
    "delay",
    "phase_switch_frequency",
    "completion_rate_valid",
    "completion_rate_status",
    "completion_rate_denominator",
    "expected_vehicle_count",
    "metric_consistency_warning",
    "libsignal_travel_time",
    "libsignal_throughput",
    "libsignal_queue",
    "libsignal_delay",
]

EPISODE_METRIC_FIELDS = list(dict.fromkeys([
    "project",
    "model",
    "simulator",
    "scenario",
    "seed",
    "episode",
    "split",
    "average_travel_time",
    "throughput",
    "average_waiting_time",
    "average_speed",
    "libsignal_travel_time",
    "libsignal_throughput",
    "libsignal_queue",
    "libsignal_delay",
    "completed_vehicle_count",
    "observed_vehicle_count",
    "unfinished_vehicle_count",
    "completion_rate",
    "completion_rate_valid",
    "completion_rate_status",
    "completion_rate_denominator",
    "metric_consistency_warning",
    "expected_vehicle_count",
    "all_tripinfo_count",
    "completed_tripinfo_count",
    "unfinished_tripinfo_count",
    "completed_average_waiting_time",
    "metric_source",
    "metric_parse_seconds",
    "episode_total_seconds",
    "training_update_seconds",
    "env_seconds",
    "notes",
    *_ALLOWED_EXTRA_FIELDS,
]))


def _normalize_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and (not math.isfinite(value)):
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def build_episode_metric_row(
    *,
    project: str,
    model: str,
    simulator: str,
    scenario: str,
    seed: int,
    episode: int,
    split: str,
    average_travel_time: float | None,
    throughput: int | float | None,
    average_waiting_time: float | None,
    average_speed: float | None,
    completed_vehicle_count: int | None,
    observed_vehicle_count: int | None,
    unfinished_vehicle_count: int | None,
    metric_source: str,
    metric_parse_seconds: float | None,
    episode_total_seconds: float | None,
    training_update_seconds: float | None,
    env_seconds: float | None,
    notes: str,
    completion_rate: float | None = None,
    all_tripinfo_count: int | None = None,
    completed_tripinfo_count: int | None = None,
    unfinished_tripinfo_count: int | None = None,
    completed_average_waiting_time: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_extra = dict(extra or {})
    unsupported = sorted(key for key in normalized_extra if key not in _ALLOWED_EXTRA_FIELDS)
    if unsupported:
        raise ValueError(
            "Unsupported episode metric extra fields: " + ", ".join(unsupported)
        )
    row = {
        "project": str(project),
        "model": str(model),
        "simulator": str(simulator),
        "scenario": str(scenario),
        "seed": int(seed),
        "episode": int(episode),
        "split": str(split),
        "average_travel_time": average_travel_time,
        "throughput": throughput,
        "average_waiting_time": average_waiting_time,
        "average_speed": average_speed,
        "libsignal_travel_time": None,
        "libsignal_throughput": None,
        "libsignal_queue": None,
        "libsignal_delay": None,
        "completed_vehicle_count": completed_vehicle_count,
        "observed_vehicle_count": observed_vehicle_count,
        "unfinished_vehicle_count": unfinished_vehicle_count,
        "completion_rate": completion_rate,
        "completion_rate_valid": None,
        "completion_rate_status": None,
        "completion_rate_denominator": None,
        "metric_consistency_warning": None,
        "expected_vehicle_count": None,
        "all_tripinfo_count": all_tripinfo_count,
        "completed_tripinfo_count": completed_tripinfo_count,
        "unfinished_tripinfo_count": unfinished_tripinfo_count,
        "completed_average_waiting_time": completed_average_waiting_time,
        "metric_source": str(metric_source),
        "metric_parse_seconds": metric_parse_seconds,
        "episode_total_seconds": episode_total_seconds,
        "training_update_seconds": training_update_seconds,
        "env_seconds": env_seconds,
        "notes": str(notes),
    }
    for key in _ALLOWED_EXTRA_FIELDS:
        row[key] = normalized_extra.get(key)
    return row


def append_episode_metric_row(csv_path: Path | str, row: dict[str, Any]) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized_row = {
        str(field): _normalize_csv_value(dict(row).get(field, ""))
        for field in EPISODE_METRIC_FIELDS
    }
    upsert_csv_row_atomic(
        path,
        EPISODE_METRIC_FIELDS,
        normalized_row,
        key_fields=["split", "scenario", "episode", "seed"],
    )


# Metric normalization helpers previously lived in metric_export.py.
def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _first_finite(payload: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = _finite_float(payload.get(key))
        if value is not None:
            return value
    return None


def normalize_completion_rate_fields(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row or {})
    completed = _first_finite(
        normalized,
        (
            "completed_vehicle_count",
            "completed_tripinfo_count",
            "throughput",
            "throughput_vehicle_count",
            "arrived_vehicle_count",
        ),
    )
    denominator = _first_finite(
        normalized,
        (
            "expected_vehicle_count",
            "departed_vehicle_count",
            "observed_vehicle_count",
            "all_tripinfo_count",
        ),
    )
    original_rate = _finite_float(normalized.get("completion_rate"))
    throughput = _first_finite(normalized, ("throughput", "throughput_vehicle_count"))
    warning = False
    if denominator is not None and denominator > 0:
        completed_value = float(completed or 0.0)
        normalized["completion_rate"] = round(completed_value / float(denominator), 6)
        normalized["completion_rate_valid"] = True
        normalized["completion_rate_status"] = "valid"
        normalized["completion_rate_denominator"] = int(denominator)
    else:
        normalized["completion_rate"] = None
        normalized["completion_rate_valid"] = False
        normalized["completion_rate_status"] = "unavailable_denominator"
        normalized["completion_rate_denominator"] = ""
        if throughput is not None and throughput > 0:
            warning = True
    if throughput is not None and throughput > 0 and original_rate == 0.0:
        warning = True
    normalized["metric_consistency_warning"] = bool(warning)
    normalized["completed_vehicle_count"] = int(completed) if completed is not None else ""
    if denominator is not None and denominator > 0:
        normalized["expected_vehicle_count"] = int(denominator)
    return normalized


V94_OFFICIAL_TRAFFIC_METRIC_SOURCES = {
    "ATT": "average_travel_time",
    "Throughput": "throughput",
    "AS": "average_speed",
    "completion_rate": "completion_rate",
    "waiting": "total_waiting_time",
    "delay": "delay",
    "Queue": "average_queue_length",
    "teleport_start": "starting_teleport_count",
    "teleport_end": "ending_teleport_count",
    "emergency_brake": "emergency_brake_vehicle_count",
}


def extract_v94_official_traffic_metrics(row: dict[str, Any]) -> dict[str, Any]:
    raw = dict(row or {})
    starting_teleport = _finite_float(raw.get("starting_teleport_count")) or 0.0
    ending_teleport = _finite_float(raw.get("ending_teleport_count")) or 0.0
    metrics: dict[str, Any] = {
        "ATT": _first_finite(raw, ("average_travel_time",)),
        "Throughput": _first_finite(raw, ("throughput", "throughput_vehicle_count")),
        "AS": _first_finite(raw, ("average_speed",)),
        "completion_rate": _first_finite(raw, ("completion_rate",)),
        "waiting": _first_finite(raw, ("total_waiting_time", "mean_total_waiting_time_sec")),
        "delay": _first_finite(raw, ("delay",)),
        "average_queue_length": _first_finite(raw, ("average_queue_length",)),
        "teleport": starting_teleport + ending_teleport,
        "emergency_brake": _first_finite(raw, ("emergency_brake_vehicle_count",)),
        "source_fields": {
            "ATT": "average_travel_time",
            "Throughput": "throughput",
            "AS": "average_speed",
            "completion_rate": "completion_rate",
            "waiting": "total_waiting_time",
            "Delay": "delay",
            "Queue": "average_queue_length",
            "teleport": "starting_teleport_count+ending_teleport_count",
            "emergency_brake": "emergency_brake_vehicle_count",
        },
    }
    return metrics


def validate_v94_metric_summary_against_raw(
    summary_row: dict[str, Any],
    raw_episode_row: dict[str, Any],
    *,
    tolerance: float = 1.0e-6,
) -> None:
    expected = extract_v94_official_traffic_metrics(raw_episode_row)
    checks = (
        ("ATT", "ATT", "average_travel_time"),
        ("Throughput", "Throughput", "throughput"),
        ("AS", "AS", "average_speed"),
        ("completion_rate", "completion_rate", "completion_rate"),
        ("waiting", "waiting", "total_waiting_time"),
        ("delay", "delay", "delay"),
        ("average_queue_length", "average_queue_length", "average_queue_length"),
        ("teleport", "teleport", "starting_teleport_count+ending_teleport_count"),
        ("emergency_brake", "emergency_brake", "emergency_brake_vehicle_count"),
    )
    for summary_key, expected_key, source_name in checks:
        got = _finite_float(summary_row.get(summary_key))
        want = _finite_float(expected.get(expected_key))
        if want is None and got is None:
            continue
        if got is None or want is None or abs(float(got) - float(want)) > float(tolerance):
            label = "Queue" if summary_key == "average_queue_length" else summary_key
            raise ValueError(
                f"{label} must be read from {source_name}; got {got!r}, expected {want!r}."
            )
