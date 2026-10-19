from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    import traci.constants as tc
except Exception:  # pragma: no cover - metrics tests may run without live traci bindings.
    tc = None


WAITING_SPEED_THRESHOLD_MPS = 0.1
_LAST_STEP_VEHICLE_NUMBER = getattr(tc, "LAST_STEP_VEHICLE_NUMBER", 0x10)
_LAST_STEP_MEAN_SPEED = getattr(tc, "LAST_STEP_MEAN_SPEED", 0x11)
_LAST_STEP_VEHICLE_HALTING_NUMBER = getattr(
    tc,
    "LAST_STEP_VEHICLE_HALTING_NUMBER",
    0x14,
)
_TL_CURRENT_PHASE = getattr(tc, "TL_CURRENT_PHASE", 0x28)
_LANEAREA_SUBSCRIPTION_ATTR = "_candidate_metric_lanearea_subscription"
_TLS_SUBSCRIPTION_ATTR = "_candidate_metric_tls_subscription"

LEGACY_SUMO_METRIC_PROFILE = "candidate_legacy_sumo_metrics_v1"
BASELINE_PORTABLE_SUMO_FOUR_METRIC_PROFILE = (
    "baseline_portable_sumo_att_as_aq_awt_v1"
)
SUMO_METRIC_PROFILES = (
    LEGACY_SUMO_METRIC_PROFILE,
    BASELINE_PORTABLE_SUMO_FOUR_METRIC_PROFILE,
)


def _to_finite_float(value: Any) -> float | None:
    if value in {None, ""}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _safe_average(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _safe_divide(total: float, weight: float) -> float | None:
    if weight <= 0:
        return None
    return round(total / weight, 6)


def phase_switch_frequency_from_count(
    phase_switches: int | float | None,
    duration_seconds: int | float | None,
) -> float | None:
    duration = _to_finite_float(duration_seconds)
    if duration is None or duration <= 0:
        return None
    return round(int(phase_switches or 0) / float(duration), 6)


def _normalize_subscription_state(
    object_ids: Iterable[str],
    variable_ids: Iterable[int],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    return (
        tuple(str(object_id) for object_id in object_ids),
        tuple(int(variable_id) for variable_id in variable_ids),
    )


def _ensure_subscription(
    *,
    connection: Any,
    domain: Any,
    object_ids: list[str],
    variable_ids: tuple[int, ...],
    cache_attr: str,
) -> bool:
    if not object_ids or not hasattr(domain, "subscribe"):
        return False
    target_state = _normalize_subscription_state(object_ids, variable_ids)
    if getattr(connection, cache_attr, None) == target_state:
        return True
    try:
        for object_id in object_ids:
            domain.subscribe(str(object_id), list(variable_ids))
    except Exception:
        return False
    setattr(connection, cache_attr, target_state)
    return True


def _collect_lanearea_subscription_snapshot(
    *,
    connection: Any,
    detector_ids: list[str],
) -> tuple[dict[str, tuple[Any, Any]], dict[str, Any]] | None:
    lanearea_domain = getattr(connection, "lanearea", None)
    if lanearea_domain is None or not detector_ids:
        return None
    if not hasattr(lanearea_domain, "getAllSubscriptionResults"):
        return None
    if not _ensure_subscription(
        connection=connection,
        domain=lanearea_domain,
        object_ids=detector_ids,
        variable_ids=(
            _LAST_STEP_MEAN_SPEED,
            _LAST_STEP_VEHICLE_NUMBER,
            _LAST_STEP_VEHICLE_HALTING_NUMBER,
        ),
        cache_attr=_LANEAREA_SUBSCRIPTION_ATTR,
    ):
        return None
    try:
        subscription_results = lanearea_domain.getAllSubscriptionResults() or {}
    except Exception:
        return None
    speed_samples: dict[str, tuple[Any, Any]] = {}
    lane_waiting_counts: dict[str, Any] = {}
    for detector_id in detector_ids:
        result = subscription_results.get(str(detector_id))
        if result is None:
            result = subscription_results.get(detector_id)
        if not result:
            continue
        detector_key = str(detector_id)
        speed_samples[detector_key] = (
            result.get(_LAST_STEP_MEAN_SPEED),
            result.get(_LAST_STEP_VEHICLE_NUMBER),
        )
        lane_waiting_counts[detector_key] = result.get(
            _LAST_STEP_VEHICLE_HALTING_NUMBER,
        )
    if not speed_samples and not lane_waiting_counts:
        return None
    return speed_samples, lane_waiting_counts


def _collect_tls_phase_snapshot(
    *,
    connection: Any,
    tls_ids: list[str],
) -> dict[str, Any]:
    if not tls_ids:
        return {}
    trafficlight_domain = connection.trafficlight
    if hasattr(trafficlight_domain, "getAllSubscriptionResults") and _ensure_subscription(
        connection=connection,
        domain=trafficlight_domain,
        object_ids=tls_ids,
        variable_ids=(_TL_CURRENT_PHASE,),
        cache_attr=_TLS_SUBSCRIPTION_ATTR,
    ):
        try:
            subscription_results = trafficlight_domain.getAllSubscriptionResults() or {}
        except Exception:
            subscription_results = {}
        phase_snapshot: dict[str, Any] = {}
        for tls_id in tls_ids:
            result = subscription_results.get(str(tls_id))
            if result is None:
                result = subscription_results.get(tls_id)
            if not result:
                continue
            phase_snapshot[str(tls_id)] = result.get(_TL_CURRENT_PHASE)
        if phase_snapshot:
            return phase_snapshot
    return {
        str(tls_id): trafficlight_domain.getPhase(tls_id)
        for tls_id in tls_ids
    }


@dataclass
class UnifiedEpisodeMetricTracker:
    default_step_seconds: float = 1.0
    waiting_speed_threshold: float = WAITING_SPEED_THRESHOLD_MPS
    duration_seconds: float | None = None
    derive_throughput_from_vehicle_presence: bool = False
    seen_vehicle_ids: set[str] = field(default_factory=set)
    active_vehicle_ids_seen: set[str] = field(default_factory=set)
    last_active_vehicle_ids: set[str] = field(default_factory=set)
    saw_vehicle_presence_snapshot: bool = False
    waiting_time_by_vehicle: dict[str, float] = field(default_factory=dict)
    speed_time_total: float = 0.0
    speed_observation_weight: float = 0.0
    queue_time_total: float = 0.0
    queue_lane_mean_time_total: float = 0.0
    queue_elapsed_seconds: float = 0.0
    arrived_total: int = 0
    saw_arrivals: bool = False
    phase_switches: int = 0
    observed_phase_seconds: float = 0.0
    _last_phase_by_tls: dict[str, str] = field(default_factory=dict)

    def observe_step(
        self,
        *,
        speed_samples: Mapping[str, tuple[Any, Any]] | None = None,
        vehicle_speeds: Mapping[str, Any] | None = None,
        lane_waiting_counts: Mapping[str, Any] | None = None,
        arrived_count: int | float | None = None,
        tls_phases: Mapping[str, Any] | None = None,
        step_seconds: float | None = None,
    ) -> None:
        delta = _to_finite_float(step_seconds)
        if delta is None or delta <= 0:
            delta = float(self.default_step_seconds)
        self._observe_vehicle_speeds(speed_samples, vehicle_speeds, delta)
        self._observe_lane_waiting_counts(lane_waiting_counts, delta)
        self._observe_arrivals(arrived_count)
        self._observe_tls_phases(tls_phases, delta)

    def _observe_vehicle_speeds(
        self,
        speed_samples: Mapping[str, tuple[Any, Any]] | None,
        vehicle_speeds: Mapping[str, Any] | None,
        step_seconds: float,
    ) -> None:
        if speed_samples is not None:
            if not speed_samples:
                return
            for sample in speed_samples.values():
                if not sample:
                    continue
                raw_speed = sample[0]
                raw_weight = sample[1] if len(sample) > 1 else None
                speed = _to_finite_float(raw_speed)
                weight = _to_finite_float(raw_weight)
                if speed is None or weight is None or weight <= 0:
                    continue
                self.speed_time_total += speed * weight * step_seconds
                self.speed_observation_weight += weight * step_seconds
            return

        if vehicle_speeds is None:
            return
        active_vehicle_ids: set[str] = set()
        if not vehicle_speeds:
            if self.derive_throughput_from_vehicle_presence:
                self.saw_vehicle_presence_snapshot = True
                self.last_active_vehicle_ids = active_vehicle_ids
            return
        for vehicle_id, raw_speed in vehicle_speeds.items():
            if not vehicle_id:
                continue
            active_vehicle_ids.add(str(vehicle_id))
            speed = _to_finite_float(raw_speed)
            if speed is None:
                continue
            vehicle_key = str(vehicle_id)
            self.seen_vehicle_ids.add(vehicle_key)
            self.speed_time_total += speed * step_seconds
            self.speed_observation_weight += step_seconds
            if speed <= self.waiting_speed_threshold:
                self.waiting_time_by_vehicle[vehicle_key] = (
                    self.waiting_time_by_vehicle.get(vehicle_key, 0.0) + step_seconds
                )
        if self.derive_throughput_from_vehicle_presence:
            self.saw_vehicle_presence_snapshot = True
            self.active_vehicle_ids_seen.update(active_vehicle_ids)
            self.last_active_vehicle_ids = active_vehicle_ids

    def _observe_lane_waiting_counts(
        self,
        lane_waiting_counts: Mapping[str, Any] | None,
        step_seconds: float,
    ) -> None:
        if not lane_waiting_counts:
            return
        queue_total = 0.0
        lane_count = 0
        for raw_count in lane_waiting_counts.values():
            count = _to_finite_float(raw_count)
            if count is None:
                continue
            queue_total += count
            lane_count += 1
        if lane_count <= 0:
            return
        self.queue_time_total += queue_total * step_seconds
        self.queue_lane_mean_time_total += (queue_total / lane_count) * step_seconds
        self.queue_elapsed_seconds += step_seconds

    def _observe_arrivals(self, arrived_count: int | float | None) -> None:
        arrived = _to_finite_float(arrived_count)
        if arrived is None:
            return
        self.arrived_total += max(0, int(arrived))
        self.saw_arrivals = True

    def _observe_tls_phases(
        self,
        tls_phases: Mapping[str, Any] | None,
        step_seconds: float,
    ) -> None:
        if not tls_phases:
            return
        self.observed_phase_seconds += step_seconds
        for tls_id, raw_phase in tls_phases.items():
            if not tls_id:
                continue
            phase = str(raw_phase)
            previous_phase = self._last_phase_by_tls.get(str(tls_id))
            if previous_phase is not None and phase != previous_phase:
                self.phase_switches += 1
            self._last_phase_by_tls[str(tls_id)] = phase

    def finalize(self) -> dict[str, Any]:
        total_waiting_time = round(sum(self.waiting_time_by_vehicle.values()), 6)
        phase_duration = (
            self.duration_seconds
            if self.duration_seconds and self.duration_seconds > 0
            else self.observed_phase_seconds
        )
        throughput = self.arrived_total if self.saw_arrivals else None
        if (
            throughput is None
            and self.derive_throughput_from_vehicle_presence
            and self.saw_vehicle_presence_snapshot
        ):
            throughput = len(self.active_vehicle_ids_seen - self.last_active_vehicle_ids)
        metrics: dict[str, Any] = {
            "average_waiting_time": _safe_divide(
                total_waiting_time,
                float(len(self.seen_vehicle_ids)),
            ),
            "average_queue_length": _safe_divide(
                self.queue_lane_mean_time_total,
                self.queue_elapsed_seconds,
            ),
            "throughput": throughput,
            "total_waiting_time": total_waiting_time,
            "halting_vehicles": _safe_divide(
                self.queue_time_total,
                self.queue_elapsed_seconds,
            ),
            "average_speed": _safe_divide(
                self.speed_time_total,
                self.speed_observation_weight,
            ),
        }
        if phase_duration and phase_duration > 0 and self._last_phase_by_tls:
            metrics["phase_switch_frequency"] = round(
                self.phase_switches / phase_duration,
                6,
            )
        return metrics


def observe_sumo_connection_step(
    tracker: UnifiedEpisodeMetricTracker,
    connection: Any,
    *,
    step_seconds: float | None = None,
    lane_ids: Iterable[str] | None = None,
    tls_ids: Iterable[str] | None = None,
) -> None:
    sampled_tls_ids = (
        list(tls_ids)
        if tls_ids is not None
        else list(connection.trafficlight.getIDList())
    )
    lanearea_domain = getattr(connection, "lanearea", None)
    if lanearea_domain is not None:
        try:
            sampled_detector_ids = list(lanearea_domain.getIDList())
        except Exception:
            sampled_detector_ids = []
        if sampled_detector_ids:
            try:
                lanearea_snapshot = _collect_lanearea_subscription_snapshot(
                    connection=connection,
                    detector_ids=[str(detector_id) for detector_id in sampled_detector_ids],
                )
                if lanearea_snapshot is not None:
                    speed_samples, lane_waiting_counts = lanearea_snapshot
                    tracker.observe_step(
                        speed_samples=speed_samples,
                        lane_waiting_counts=lane_waiting_counts,
                        arrived_count=connection.simulation.getArrivedNumber(),
                        tls_phases=_collect_tls_phase_snapshot(
                            connection=connection,
                            tls_ids=[str(tls_id) for tls_id in sampled_tls_ids],
                        ),
                        step_seconds=step_seconds,
                    )
                    return
                tracker.observe_step(
                    speed_samples={
                        str(detector_id): (
                            lanearea_domain.getLastStepMeanSpeed(detector_id),
                            lanearea_domain.getLastStepVehicleNumber(detector_id),
                        )
                        for detector_id in sampled_detector_ids
                    },
                    lane_waiting_counts={
                        str(detector_id): lanearea_domain.getLastStepHaltingNumber(detector_id)
                        for detector_id in sampled_detector_ids
                    },
                    arrived_count=connection.simulation.getArrivedNumber(),
                    tls_phases=_collect_tls_phase_snapshot(
                        connection=connection,
                        tls_ids=[str(tls_id) for tls_id in sampled_tls_ids],
                    ),
                    step_seconds=step_seconds,
                )
                return
            except Exception:
                pass

    sampled_lane_ids = (
        list(lane_ids) if lane_ids is not None else list(connection.lane.getIDList())
    )
    vehicle_ids = list(connection.vehicle.getIDList())
    tracker.observe_step(
        vehicle_speeds={
            str(vehicle_id): connection.vehicle.getSpeed(vehicle_id)
            for vehicle_id in vehicle_ids
        },
        lane_waiting_counts={
            str(lane_id): connection.lane.getLastStepHaltingNumber(lane_id)
            for lane_id in sampled_lane_ids
        },
        arrived_count=connection.simulation.getArrivedNumber(),
        tls_phases=_collect_tls_phase_snapshot(
            connection=connection,
            tls_ids=[str(tls_id) for tls_id in sampled_tls_ids],
        ),
        step_seconds=step_seconds,
    )


def controlled_incoming_lane_ids(
    connection: Any,
    tls_ids: Iterable[str],
) -> tuple[str, ...]:
    ordered_lane_ids: list[str] = []
    seen_lane_ids: set[str] = set()
    for tls_id in tls_ids:
        controlled_link_groups = connection.trafficlight.getControlledLinks(tls_id)
        for link_group in controlled_link_groups or ():
            if not link_group:
                continue
            links = (
                (link_group,)
                if isinstance(link_group[0], str)
                else link_group
            )
            for link in links:
                if not link:
                    continue
                lane_id = str(link[0])
                if lane_id and lane_id not in seen_lane_ids:
                    seen_lane_ids.add(lane_id)
                    ordered_lane_ids.append(lane_id)
    return tuple(ordered_lane_ids)


def observe_baseline_portable_queue_decision(
    tracker: UnifiedEpisodeMetricTracker,
    connection: Any,
    *,
    lane_ids: Iterable[str],
    step_seconds: float,
) -> None:
    tracker.observe_step(
        lane_waiting_counts={
            str(lane_id): connection.lane.getLastStepHaltingNumber(lane_id)
            for lane_id in lane_ids
        },
        step_seconds=step_seconds,
    )


def merge_metric_dicts(*metric_dicts: Mapping[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for metrics in metric_dicts:
        if not metrics:
            continue
        for key, value in metrics.items():
            if value is not None:
                merged[str(key)] = value
    return merged


def normalize_sumo_metric_profile(value: str | None) -> str:
    normalized = str(value or LEGACY_SUMO_METRIC_PROFILE).strip().lower()
    if normalized not in SUMO_METRIC_PROFILES:
        supported = ", ".join(SUMO_METRIC_PROFILES)
        raise ValueError(
            f"Unsupported SUMO metric profile={value!r}. Supported: {supported}."
        )
    return normalized


def compose_sumo_four_metrics(
    *,
    profile: str | None,
    tripinfo_metrics: Mapping[str, Any] | None,
    lanearea_metrics: Mapping[str, Any] | None,
    runtime_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_profile = normalize_sumo_metric_profile(profile)
    merged = merge_metric_dicts(tripinfo_metrics, lanearea_metrics)
    if normalized_profile == LEGACY_SUMO_METRIC_PROFILE:
        return merged

    tripinfo = dict(tripinfo_metrics or {})
    lanearea = dict(lanearea_metrics or {})
    runtime = dict(runtime_metrics or {})
    for key in ("average_travel_time", "average_speed", "average_waiting_time"):
        merged[key] = tripinfo.get(key)
    merged["lanearea_average_queue_length"] = lanearea.get("average_queue_length")
    merged["average_queue_length"] = runtime.get("average_queue_length")
    return merged


def collect_sumo_tripinfo_metrics(
    tripinfo_paths: Iterable[Path | str],
) -> dict[str, Any]:
    completed_durations: list[float] = []
    completed_delays: list[float] = []
    completed_waiting_times: list[float] = []
    completed_speeds: list[float] = []
    all_tripinfo_count = 0
    completed_tripinfo_count = 0
    unfinished_tripinfo_count = 0
    saw_tripinfo = False
    for tripinfo_path in tripinfo_paths:
        path = Path(tripinfo_path)
        if not path.exists():
            continue
        saw_tripinfo = True
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for tripinfo in root.findall("tripinfo"):
            all_tripinfo_count += 1
            arrival = _to_finite_float(tripinfo.attrib.get("arrival"))
            duration = _to_finite_float(tripinfo.attrib.get("duration"))
            is_completed = (
                arrival is not None
                and arrival >= 0
                and duration is not None
                and duration > 0
            )
            if is_completed:
                completed_tripinfo_count += 1
            else:
                unfinished_tripinfo_count += 1
            delay = _to_finite_float(tripinfo.attrib.get("timeLoss"))
            waiting_time = _to_finite_float(tripinfo.attrib.get("waitingTime"))
            route_length = _to_finite_float(tripinfo.attrib.get("routeLength"))
            if not is_completed:
                continue
            if duration is not None:
                completed_durations.append(duration)
                if route_length is not None and duration > 0:
                    completed_speeds.append(route_length / duration)
            if delay is not None:
                completed_delays.append(delay)
            if waiting_time is not None:
                completed_waiting_times.append(waiting_time)
    observed_vehicle_count = all_tripinfo_count if saw_tripinfo else None
    completion_rate = (
        round(completed_tripinfo_count / float(all_tripinfo_count), 6)
        if saw_tripinfo and all_tripinfo_count > 0
        else None
    )
    average_waiting_time = _safe_average(completed_waiting_times)
    return {
        "throughput": completed_tripinfo_count if saw_tripinfo else None,
        "completed_tripinfo_count": completed_tripinfo_count if saw_tripinfo else None,
        "unfinished_tripinfo_count": unfinished_tripinfo_count if saw_tripinfo else None,
        "all_tripinfo_count": all_tripinfo_count if saw_tripinfo else None,
        "observed_vehicle_count": observed_vehicle_count,
        "completion_rate": completion_rate,
        "average_travel_time": _safe_average(completed_durations),
        "average_waiting_time": average_waiting_time,
        "completed_average_waiting_time": average_waiting_time,
        "total_waiting_time": round(sum(completed_waiting_times), 6)
        if completed_waiting_times
        else None,
        "delay": _safe_average(completed_delays),
        "average_speed": _safe_average(completed_speeds),
    }


def resolve_sumo_lanearea_output_paths(sumocfg_path: Path | str) -> list[Path]:
    sumocfg = Path(sumocfg_path).resolve()
    root = ET.parse(str(sumocfg)).getroot()
    input_node = root.find("input")
    if input_node is None:
        return []
    additional_node = input_node.find("additional-files")
    if additional_node is None:
        return []
    additional_value = additional_node.attrib.get("value")
    if not additional_value:
        return []

    output_paths: list[Path] = []
    for raw_path in additional_value.split(","):
        raw_path = raw_path.strip()
        if not raw_path:
            continue
        additional_path = Path(raw_path)
        if not additional_path.is_absolute():
            additional_path = (sumocfg.parent / additional_path).resolve()
        if not additional_path.exists():
            continue
        try:
            additional_root = ET.parse(str(additional_path)).getroot()
        except ET.ParseError:
            continue
        for detector in additional_root.findall(".//laneAreaDetector"):
            output_file = detector.attrib.get("file")
            if not output_file:
                continue
            output_path = (additional_path.parent / output_file).resolve()
            if output_path not in output_paths:
                output_paths.append(output_path)
    return output_paths


def collect_sumo_lanearea_metrics(lanearea_paths: Iterable[Path | str]) -> dict[str, Any]:
    queue_samples: list[float] = []
    halting_samples: list[float] = []
    speed_samples: list[float] = []
    saw_lanearea = False
    for lanearea_path in lanearea_paths:
        path = Path(lanearea_path)
        if not path.exists():
            continue
        saw_lanearea = True
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for interval in root.findall("interval"):
            queue_value = _to_finite_float(interval.attrib.get("meanMaxJamLengthInVehicles"))
            halting_value = _to_finite_float(interval.attrib.get("meanVehicleNumber"))
            speed_value = _to_finite_float(interval.attrib.get("meanSpeed"))
            if queue_value is not None:
                queue_samples.append(queue_value)
            if halting_value is not None:
                halting_samples.append(halting_value)
            if speed_value is not None and speed_value >= 0:
                speed_samples.append(speed_value)
    return {
        "average_queue_length": _safe_average(queue_samples) if saw_lanearea else None,
        "halting_vehicles": _safe_average(halting_samples) if saw_lanearea else None,
        "lanearea_average_speed": _safe_average(speed_samples) if saw_lanearea else None,
    }
