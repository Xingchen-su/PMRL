from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


LIBSIGNAL_AUXILIARY_FIELDS = (
    "libsignal_travel_time",
    "libsignal_throughput",
    "libsignal_queue",
    "libsignal_delay",
)

FORBIDDEN_LIBSIGNAL_EXPORT_FIELDS = (
    "libsignal_reward",
    "libsignal_pressure",
    "libsignal_lane_pressure",
    "libsignal_delay_real",
    "libsignal_metric_available",
    "libsignal_metric_source",
    "libsignal_metric_notes",
    "missing_outgoing_lane_count",
    "metric_role",
    "eligible_for_core3_from_libsignal",
    "reward",
    "pressure",
    "lane_pressure",
    "notes",
)


def _to_finite_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _deduplicate_lane_ids(lane_ids: Iterable[str] | None) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for lane_id in lane_ids or ():
        normalized = str(lane_id or "").strip()
        if not normalized or normalized in seen:
            continue
        ordered.append(normalized)
        seen.add(normalized)
    return tuple(ordered)


def _coalesce_metric(*values: Any) -> Any:
    for value in values:
        if value in (None, ""):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        return value
    return math.nan


def remove_forbidden_libsignal_fields(
    metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in dict(metrics or {}).items()
        if str(key) not in FORBIDDEN_LIBSIGNAL_EXPORT_FIELDS
    }


def approximate_lane_delay(
    *,
    mean_speed: Any,
    max_speed: Any,
    vehicle_count: Any,
) -> float | None:
    speed_limit = _to_finite_float(max_speed)
    if speed_limit is None or speed_limit <= 0:
        return None
    count = _to_finite_float(vehicle_count)
    if count is None or count <= 0:
        lane_avg_speed = speed_limit
    else:
        lane_avg_speed = _to_finite_float(mean_speed)
        if lane_avg_speed is None:
            lane_avg_speed = 0.0
    return 1.0 - (lane_avg_speed / speed_limit)


@dataclass
class LibSignalAuxiliaryMetricAccumulator:
    intersection_incoming_lanes: Mapping[str, Iterable[str]]
    queue_total: float = 0.0
    delay_total: float = 0.0
    decision_count: int = 0
    _lane_groups: tuple[tuple[str, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._lane_groups = tuple(
            lane_group
            for lane_group in (
                _deduplicate_lane_ids(lane_ids)
                for lane_ids in self.intersection_incoming_lanes.values()
            )
            if lane_group
        )

    @property
    def intersection_count(self) -> int:
        return len(self._lane_groups)

    def observe_decision(
        self,
        *,
        lane_waiting_counts: Mapping[str, Any] | None = None,
        lane_mean_speeds: Mapping[str, Any] | None = None,
        lane_max_speeds: Mapping[str, Any] | None = None,
        lane_vehicle_counts: Mapping[str, Any] | None = None,
    ) -> None:
        if not self._lane_groups:
            return

        waiting_counts = lane_waiting_counts or {}
        mean_speeds = lane_mean_speeds or {}
        max_speeds = lane_max_speeds or {}
        vehicle_counts = lane_vehicle_counts or {}

        queue_sample = 0.0
        delay_sample = 0.0
        for lane_group in self._lane_groups:
            for lane_id in lane_group:
                waiting = _to_finite_float(waiting_counts.get(lane_id))
                if waiting is not None:
                    queue_sample += waiting
                lane_delay = approximate_lane_delay(
                    mean_speed=mean_speeds.get(lane_id),
                    max_speed=max_speeds.get(lane_id),
                    vehicle_count=vehicle_counts.get(lane_id),
                )
                if lane_delay is not None:
                    delay_sample += lane_delay

        self.queue_total += queue_sample
        self.delay_total += delay_sample
        self.decision_count += 1

    def observe_lane_metric_snapshot(
        self,
        lane_metric_snapshot: Mapping[str, Mapping[str, Any]] | None,
    ) -> None:
        snapshot = dict(lane_metric_snapshot or {})
        self.observe_decision(
            lane_waiting_counts={
                lane_id: metrics.get("halt_count")
                for lane_id, metrics in snapshot.items()
            },
            lane_mean_speeds={
                lane_id: metrics.get("mean_speed")
                for lane_id, metrics in snapshot.items()
            },
            lane_max_speeds={
                lane_id: metrics.get("speed_limit")
                for lane_id, metrics in snapshot.items()
            },
            lane_vehicle_counts={
                lane_id: metrics.get("vehicle_count")
                for lane_id, metrics in snapshot.items()
            },
        )

    def finalize(
        self,
        *,
        travel_time: Any = math.nan,
        throughput: Any = math.nan,
    ) -> dict[str, Any]:
        if self.decision_count <= 0 or self.intersection_count <= 0:
            queue_value = math.nan
            delay_value = math.nan
        else:
            divisor = float(self.decision_count * self.intersection_count)
            queue_value = round(self.queue_total / divisor, 6)
            delay_value = round(self.delay_total / divisor, 6)
        return attach_libsignal_auxiliary_metrics(
            {
                "average_travel_time": travel_time,
                "throughput": throughput,
            },
            libsignal_queue=queue_value,
            libsignal_delay=delay_value,
        )


def attach_libsignal_auxiliary_metrics(
    metrics: Mapping[str, Any] | None,
    *,
    libsignal_queue: Any = None,
    libsignal_delay: Any = None,
) -> dict[str, Any]:
    merged = remove_forbidden_libsignal_fields(metrics)
    merged["libsignal_travel_time"] = _coalesce_metric(
        merged.get("average_travel_time"),
        merged.get("libsignal_travel_time"),
    )
    merged["libsignal_throughput"] = _coalesce_metric(
        merged.get("throughput"),
        merged.get("libsignal_throughput"),
    )
    merged["libsignal_queue"] = _coalesce_metric(
        libsignal_queue,
        merged.get("libsignal_queue"),
    )
    merged["libsignal_delay"] = _coalesce_metric(
        libsignal_delay,
        merged.get("libsignal_delay"),
    )
    return merged
