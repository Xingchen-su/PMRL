from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from formal_runtime.env.sumo_backend import BACKEND_TRACI_PROXY as traci
from formal_runtime.env.signal_adapters import create_signal_adapter
from formal_runtime.training.core import (
    DISPATCH_POLICIES,
    DISPATCH_POLICY_DIRECT,
    apply_dispatch_safety_policy,
)
from formal_runtime.training.core import phase_state_is_transition_like


ACTION_STRATEGIES = ("first_valid_candidate",)
TRANSITION_MISMATCH = "transition_phase_observation_mismatch"
PHASE_OBSERVATION_STRICT = "strict"
PHASE_OBSERVATION_NONE = "none"
PHASE_OBSERVATION_MODES = (PHASE_OBSERVATION_STRICT, PHASE_OBSERVATION_NONE)


def _normalize_phase_observation_mode(value: str | None) -> str:
    normalized = str(value or PHASE_OBSERVATION_STRICT).strip().lower()
    if normalized not in PHASE_OBSERVATION_MODES:
        supported = ", ".join(PHASE_OBSERVATION_MODES)
        raise ValueError(
            f"Unsupported phase_observation_mode '{value}'. Supported: {supported}."
        )
    return normalized


def _adapter_manages_transitions(adapter: Any, tls_id: str) -> bool:
    manages_for = getattr(adapter, "manages_transitions_for", None)
    if callable(manages_for):
        return bool(manages_for(str(tls_id)))
    return bool(getattr(adapter, "manages_transitions", False))


def select_audit_action_indices(cand_mask, *, strategy: str = "first_valid_candidate") -> np.ndarray:
    normalized_strategy = str(strategy)
    if normalized_strategy not in ACTION_STRATEGIES:
        supported = ", ".join(ACTION_STRATEGIES)
        raise ValueError(f"Unsupported audit action strategy '{normalized_strategy}'. Supported: {supported}.")

    mask = np.asarray(cand_mask, dtype=np.bool_)
    if mask.ndim != 2:
        raise ValueError(f"cand_mask must have shape [N, Kmax], got {mask.shape}.")

    action_indices: list[int] = []
    for row_index in range(int(mask.shape[0])):
        valid_indices = np.flatnonzero(mask[row_index])
        if valid_indices.size == 0:
            action_indices.append(-1)
        else:
            action_indices.append(int(valid_indices[0]))
    return np.asarray(action_indices, dtype=np.int32)


def build_multi_control_phase_mapping(
    *,
    tls_ids: list[str],
    action_idx,
    candidate_phase_ids,
    cand_mask,
    legal_phase_ids_by_tls: dict[str, list[int]] | None = None,
) -> list[dict[str, Any]]:
    tls_id_list = [str(tls_id) for tls_id in list(tls_ids)]
    action_idx_array = np.asarray(action_idx, dtype=np.int32).reshape(-1)
    candidate_phase_id_array = np.asarray(candidate_phase_ids, dtype=np.int32)
    cand_mask_array = np.asarray(cand_mask, dtype=np.bool_)
    legal_phase_ids_by_tls = {
        str(tls_id): {int(phase_id) for phase_id in list(phase_ids)}
        for tls_id, phase_ids in dict(legal_phase_ids_by_tls or {}).items()
    }

    if candidate_phase_id_array.ndim != 2:
        raise ValueError(
            f"candidate_phase_ids must have shape [N, Kmax], got {candidate_phase_id_array.shape}."
        )
    if cand_mask_array.shape != candidate_phase_id_array.shape:
        raise ValueError(
            "cand_mask shape must match candidate_phase_ids shape, "
            f"got cand_mask={cand_mask_array.shape}, candidate_phase_ids={candidate_phase_id_array.shape}."
        )
    if len(tls_id_list) != int(candidate_phase_id_array.shape[0]):
        raise ValueError(
            f"tls_ids length must match N={candidate_phase_id_array.shape[0]}, got {len(tls_id_list)}."
        )
    if int(action_idx_array.shape[0]) != len(tls_id_list):
        raise ValueError(
            f"action_idx length must match tls_ids length {len(tls_id_list)}, got {action_idx_array.shape[0]}."
        )

    rows: list[dict[str, Any]] = []
    Kmax = int(candidate_phase_id_array.shape[1])
    for row_index, tls_id in enumerate(tls_id_list):
        selected_action_idx = int(action_idx_array[row_index])
        mismatch_types: list[str] = []
        action_idx_in_range = bool(0 <= selected_action_idx < Kmax)
        if not action_idx_in_range:
            mismatch_types.append("action_idx_out_of_range")

        selected_phase_id: int | str = ""
        cand_mask_selected = False
        phase_id_matches_candidate_phase_ids = False
        phase_id_is_legal = False
        if action_idx_in_range:
            selected_phase_id = int(candidate_phase_id_array[row_index, selected_action_idx])
            cand_mask_selected = bool(cand_mask_array[row_index, selected_action_idx])
            phase_id_matches_candidate_phase_ids = True
            legal_phase_ids = legal_phase_ids_by_tls.get(str(tls_id))
            phase_id_is_legal = (
                True
                if legal_phase_ids is None
                else int(selected_phase_id) in legal_phase_ids
            )
            if not cand_mask_selected:
                mismatch_types.append("cand_mask_false")
            if not phase_id_is_legal:
                mismatch_types.append("illegal_phase_id")

        dispatch_ready = bool(
            action_idx_in_range
            and cand_mask_selected
            and phase_id_matches_candidate_phase_ids
            and phase_id_is_legal
        )
        valid_candidate_count = int(cand_mask_array[row_index].sum())
        rows.append(
            {
                "tls_index": int(row_index),
                "tls_id": str(tls_id),
                "action_idx": int(selected_action_idx),
                "candidate_count": int(Kmax),
                "valid_candidate_count": int(valid_candidate_count),
                "selected_phase_id": selected_phase_id,
                "candidate_phase_id_at_action_idx": selected_phase_id,
                "cand_mask_selected": bool(cand_mask_selected),
                "action_idx_in_range": bool(action_idx_in_range),
                "phase_id_matches_candidate_phase_ids": bool(phase_id_matches_candidate_phase_ids),
                "phase_id_is_legal": bool(phase_id_is_legal),
                "dispatch_ready": bool(dispatch_ready),
                "mapping_success": bool(dispatch_ready),
                "mismatch_type": "|".join(mismatch_types),
            }
        )
    return rows


def apply_multi_tls_phase_ids(
    mapping_rows: list[dict[str, Any]],
    *,
    observe_immediate: bool = True,
    signal_adapter: Any | None = None,
) -> list[dict[str, Any]]:
    adapter = signal_adapter or create_signal_adapter("traci", traci_module=traci)
    dispatch_rows: list[dict[str, Any]] = []
    for mapping_row in mapping_rows:
        row = dict(mapping_row)
        mismatch_types = _split_mismatch_types(row.get("mismatch_type", ""))
        dispatched_phase_id: int | str = ""
        observed_phase_id_immediate: int | str = ""
        dispatch_error = ""
        transition_managed_by_signal_adapter = False
        if bool(row.get("dispatch_ready", False)):
            try:
                dispatch_phase_id = row.get("effective_phase_id", row.get("selected_phase_id", ""))
                dispatched_phase_id = int(dispatch_phase_id)
                if str(row.get("safety_action", "")) == "route_to_pairwise_transition":
                    begin_pairwise = getattr(adapter, "begin_pairwise_transition", None)
                    if not callable(begin_pairwise):
                        raise RuntimeError(
                            "Signal adapter does not support pairwise stable-phase transitions."
                        )
                    begin_pairwise(
                        str(row["tls_id"]),
                        source_phase_id=int(row["current_phase_id_before_dispatch"]),
                        target_phase_id=int(dispatched_phase_id),
                        yellow_state=str(row["pairwise_yellow_state"]),
                    )
                    transition_managed_by_signal_adapter = True
                else:
                    transition_managed_by_signal_adapter = _adapter_manages_transitions(
                        adapter,
                        str(row["tls_id"]),
                    )
                if (
                    str(row.get("safety_action", "")) != "route_to_pairwise_transition"
                    and not bool(row.get("skip_set_phase", False))
                ):
                    adapter.set_phase(str(row["tls_id"]), int(dispatched_phase_id))
                if observe_immediate:
                    observed_phase_id_immediate = int(adapter.get_phase(str(row["tls_id"])))
                    if (
                        not transition_managed_by_signal_adapter
                        and int(observed_phase_id_immediate) != int(dispatched_phase_id)
                    ):
                        mismatch_types.append("immediate_phase_observation_mismatch")
            except Exception as exc:  # pragma: no cover - depends on TraCI runtime.
                dispatch_error = str(exc)
                mismatch_types.append("dispatch_exception")
        else:
            mismatch_types.append("dispatch_not_ready")

        dispatch_success = bool(
            not mismatch_types
            and dispatched_phase_id != ""
            and (
                transition_managed_by_signal_adapter
                or observed_phase_id_immediate == ""
                or int(observed_phase_id_immediate) == int(dispatched_phase_id)
            )
        )
        row.update(
            {
                "dispatched_phase_id": dispatched_phase_id,
                "observed_phase_id_immediate": observed_phase_id_immediate,
                "observed_phase_id_after_step": "",
                "dispatch_error": dispatch_error,
                "dispatch_success": bool(dispatch_success),
                "post_step_observation_match": "",
                "transition_managed_by_signal_adapter": bool(transition_managed_by_signal_adapter),
                "mismatch_type": "|".join(dict.fromkeys(mismatch_types)),
            }
        )
        dispatch_rows.append(row)
    return dispatch_rows


def dispatch_multi_control_actions(
    *,
    tls_ids: list[str],
    action_idx,
    candidate_phase_ids,
    cand_mask,
    legal_phase_ids_by_tls: dict[str, list[int]] | None = None,
    step_fn: Callable[[], None] | None = None,
    step_with_phase_callback_fn: Callable[[Callable[[], None]], None] | None = None,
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
    signal_adapter: Any | None = None,
    phase_observation_mode: str = PHASE_OBSERVATION_STRICT,
) -> list[dict[str, Any]]:
    mapping_rows = build_multi_control_phase_mapping(
        tls_ids=tls_ids,
        action_idx=action_idx,
        candidate_phase_ids=candidate_phase_ids,
        cand_mask=cand_mask,
        legal_phase_ids_by_tls=legal_phase_ids_by_tls,
    )
    mapping_rows = apply_dispatch_safety_policy(
        mapping_rows,
        dispatch_policy=dispatch_policy,
        current_phase_by_tls=current_phase_by_tls,
        phase_hold_steps_by_tls=phase_hold_steps_by_tls,
        phase_states_by_tls=phase_states_by_tls,
        phase_next_by_tls=phase_next_by_tls,
        phase_min_durations_by_tls=phase_min_durations_by_tls,
        dispatch_state_by_tls=dispatch_state_by_tls,
        current_sim_time=current_sim_time,
        decision_step_seconds=decision_step_seconds,
        min_hold_decisions=min_hold_decisions,
    )
    for row in mapping_rows:
        dispatch_state = dict(row.get("dispatch_state_after") or {})
        requested_target = row.get(
            "requested_phase_id", row.get("selected_phase_id", "")
        )
        transition_entry = row.get("transition_phase_id", "")
        if transition_entry in ("", None):
            transition_entry = dispatch_state.get("transition_entry_phase", "")
        row["requested_target_phase_id"] = requested_target
        row["transition_entry_phase_id"] = transition_entry
        row["transition_target_committed"] = False
        row["target_phase_reached"] = bool(
            requested_target not in ("", None)
            and row.get("effective_phase_id", "") not in ("", None)
            and int(row["effective_phase_id"]) == int(requested_target)
            and str(row.get("safety_action", ""))
            not in {
                "transitioning_to_committed_target",
                "route_to_transition_phase",
                "route_to_pairwise_transition",
            }
        )
    observation_mode = _normalize_phase_observation_mode(phase_observation_mode)
    observe_phases = observation_mode == PHASE_OBSERVATION_STRICT
    adapter = signal_adapter or create_signal_adapter("traci", traci_module=traci)
    dispatch_rows = apply_multi_tls_phase_ids(
        mapping_rows,
        observe_immediate=observe_phases,
        signal_adapter=adapter,
    )
    if step_fn is None:
        return dispatch_rows

    try:
        has_pending_transition_target = any(
            _pending_transition_target(row) is not None for row in dispatch_rows
        )
        if (
            has_pending_transition_target
            and step_with_phase_callback_fn is not None
        ):
            step_with_phase_callback_fn(
                lambda: _commit_pending_transition_targets(
                    dispatch_rows,
                    signal_adapter=adapter,
                    phase_states_by_tls=phase_states_by_tls,
                )
            )
        else:
            step_fn()
    except Exception as exc:  # pragma: no cover - depends on SUMO runtime.
        for row in dispatch_rows:
            mismatch_types = _split_mismatch_types(row.get("mismatch_type", ""))
            mismatch_types.append("step_exception")
            row["dispatch_error"] = str(exc)
            row["dispatch_success"] = False
            row["mismatch_type"] = "|".join(dict.fromkeys(mismatch_types))
        return dispatch_rows

    for row in dispatch_rows:
        mismatch_types = _split_mismatch_types(row.get("mismatch_type", ""))
        expected_after_step: int | str = row.get("dispatched_phase_id", "")
        if bool(row.get("target_phase_reached", False)):
            expected_after_step = row.get(
                "requested_target_phase_id", expected_after_step
            )
        observed_after_step: int | str = row.get(
            "last_transition_observed_phase_id", ""
        )
        post_step_observation_match: bool | str = (
            bool(
                observed_after_step != ""
                and expected_after_step != ""
                and int(observed_after_step)
                == int(expected_after_step)
            )
            if observed_after_step != ""
            else ""
        )
        transition_managed_by_signal_adapter = bool(
            row.get("transition_managed_by_signal_adapter", False)
        )
        if observe_phases and row.get("dispatched_phase_id") != "":
            try:
                transition_managed_by_signal_adapter = (
                    transition_managed_by_signal_adapter
                    or _adapter_manages_transitions(adapter, str(row["tls_id"]))
                )
                observed_after_step = int(adapter.get_phase(str(row["tls_id"])))
                post_step_observation_match = bool(
                    int(observed_after_step) == int(expected_after_step)
                )
                if not transition_managed_by_signal_adapter and not post_step_observation_match:
                    mismatch_types.append(TRANSITION_MISMATCH)
            except Exception as exc:  # pragma: no cover - depends on TraCI runtime.
                row["dispatch_error"] = str(exc)
                mismatch_types.append("post_step_observation_exception")
        row["observed_phase_id_after_step"] = observed_after_step
        row["expected_phase_id_after_step"] = expected_after_step
        row["post_step_observation_match"] = post_step_observation_match
        row["transition_managed_by_signal_adapter"] = bool(transition_managed_by_signal_adapter)
        row["dispatch_success"] = bool(
            row.get("dispatch_error", "") == ""
            and row.get("dispatched_phase_id") != ""
            and (
                not observe_phases
                or bool(row.get("transition_managed_by_signal_adapter", False))
                or (
                    row.get("observed_phase_id_immediate") != ""
                    and int(row["observed_phase_id_immediate"]) == int(row["dispatched_phase_id"])
                )
            )
        )
        row["mismatch_type"] = "|".join(dict.fromkeys(mismatch_types))
    return dispatch_rows


def _pending_transition_target(row: dict[str, Any]) -> int | None:
    state = dict(row.get("dispatch_state_after") or {})
    safety_action = str(row.get("safety_action", ""))
    transition_state = str(state.get("transition_state", ""))
    if (
        safety_action
        not in {
            "route_to_transition_phase",
            "route_to_pairwise_transition",
            "transitioning_to_committed_target",
        }
        and transition_state != "transitioning"
    ):
        return None
    value = state.get(
        "pending_target_green_phase",
        "",
    )
    try:
        return int(value) if value not in ("", None) else None
    except (TypeError, ValueError):
        return None


def _commit_pending_transition_targets(
    rows: list[dict[str, Any]],
    *,
    signal_adapter: Any,
    phase_states_by_tls: dict[str, dict[int, str]] | None,
) -> None:
    phase_states = {
        str(tls_id): {int(phase_id): str(state) for phase_id, state in dict(states).items()}
        for tls_id, states in dict(phase_states_by_tls or {}).items()
    }
    for row in rows:
        target_phase = _pending_transition_target(row)
        if target_phase is None:
            continue
        tls_id = str(row.get("tls_id", ""))
        try:
            state = dict(row.get("dispatch_state_after") or {})
            if str(row.get("safety_action", "")) == "route_to_pairwise_transition":
                get_sim_time = getattr(signal_adapter, "get_sim_time", None)
                complete_pairwise = getattr(
                    signal_adapter, "complete_pairwise_transition", None
                )
                if not callable(get_sim_time) or not callable(complete_pairwise):
                    raise RuntimeError(
                        "Signal adapter cannot advance a pairwise transition."
                    )
                now = float(get_sim_time())
                started_raw = state.get("transition_start_sim_time", "")
                started = (
                    now
                    if started_raw in ("", None)
                    else float(started_raw)
                )
                yellow_seconds = float(
                    state.get(
                        "pairwise_yellow_seconds",
                        row.get("pairwise_yellow_seconds", 3.0),
                    )
                    or 3.0
                )
                elapsed = max(0.0, now - started)
                row["pairwise_transition_elapsed_seconds"] = float(elapsed)
                if elapsed + 1.0e-6 < yellow_seconds:
                    continue
                complete_pairwise(tls_id, target_phase_id=int(target_phase))
                _mark_transition_target_reached(
                    row,
                    target_phase=int(target_phase),
                    committed=True,
                    reached_sim_time=now,
                )
                continue

            observed_phase = int(signal_adapter.get_phase(tls_id))
            row["last_transition_observed_phase_id"] = int(observed_phase)
            if observed_phase == int(target_phase):
                _mark_transition_target_reached(
                    row,
                    target_phase=int(target_phase),
                    committed=False,
                )
                continue
            observed_state = str(
                phase_states.get(tls_id, {}).get(int(observed_phase), "")
            )
            if not observed_state or phase_state_is_transition_like(observed_state):
                continue

            # A stable green observed before the committed target is an
            # intermediate phase on the signal program's native route.  Do not
            # jump directly to the target here: doing so could bypass the
            # intermediate green's own yellow/all-red transition.  Keep the
            # target committed, suppress new Actor decisions, and let SUMO
            # advance through its native program until the target is observed.
            row["transition_waiting_for_native_target"] = True
            row["transition_intermediate_stable_observation_count"] = int(
                row.get("transition_intermediate_stable_observation_count", 0) or 0
            ) + 1
            row["last_transition_intermediate_stable_phase_id"] = int(observed_phase)
            continue
        except Exception as exc:  # pragma: no cover - runtime adapter failure.
            row["transition_target_commit_error"] = str(exc)


def _mark_transition_target_reached(
    row: dict[str, Any],
    *,
    target_phase: int,
    committed: bool,
    reached_sim_time: float | None = None,
) -> None:
    state = dict(row.get("dispatch_state_after") or {})
    state.update(
        {
            "current_stable_green_phase": int(target_phase),
            "target_green_phase": int(target_phase),
            "pending_target_green_phase": "",
            "transition_entry_phase": "",
            "transition_state": "target_green_reached",
            "green_start_sim_time": (
                float(reached_sim_time) if reached_sim_time is not None else ""
            ),
            "transition_start_sim_time": "",
            "target_green_start_sim_time": (
                float(reached_sim_time) if reached_sim_time is not None else ""
            ),
            "last_observed_phase_id": int(target_phase),
        }
    )
    row["dispatch_state_after"] = state
    row["transition_target_committed"] = bool(
        row.get("transition_target_committed", False) or committed
    )
    row["target_phase_reached"] = True
    row["last_transition_observed_phase_id"] = int(target_phase)


def has_nonfinite_dispatch_values(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        for value in row.values():
            if isinstance(value, bool) or value in ("", None):
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(numeric_value):
                return True
    return False


def _split_mismatch_types(value) -> list[str]:
    return [
        item
        for item in str(value or "").split("|")
        if item
    ]
