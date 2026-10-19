from __future__ import annotations
"""Merged training implementation: readable source sections."""

# ===== original module: phase_duration_contract.py =====
"""Separate nominal SUMO phase duration from a hard RL minimum."""
from typing import Mapping

from formal_runtime.features.core import GREEN_SIGNALS

V162_CONTROL_MIN_GREEN_SECONDS = 15.0
SUMO_STATIC_LOGIC_TYPE = 0


def _stable_green(state: str) -> bool:
    text = str(state or "")
    return bool(any(value in GREEN_SIGNALS for value in text)) and not any(
        value in {"y", "Y"} for value in text
    )


def resolve_hard_min_durations_v162(
    *,
    logic_type: int | str | None,
    phase_states_by_id: Mapping[int, str],
    phase_durations_by_id: Mapping[int, float],
    phase_min_durations_by_id: Mapping[int, float],
) -> dict[int, float]:
    """Return only explicit hard minima that the dispatcher should enforce.

    TraCI materializes a static phase's nominal ``duration`` as ``minDur``.
    That value is a scheduler duration, not an RL switching constraint.  For
    actuated/delay-based programs an explicit minDur is retained for stable
    greens.  Transition phases never define the stable-green hold floor.
    """
    try:
        normalized_type = int(logic_type) if logic_type is not None else None
    except (TypeError, ValueError):
        normalized_type = None
    output: dict[int, float] = {}
    for phase_id, state in dict(phase_states_by_id or {}).items():
        index = int(phase_id)
        if not _stable_green(state):
            output[index] = 0.0
            continue
        configured = max(
            0.0, float(dict(phase_min_durations_by_id or {}).get(index, 0.0) or 0.0)
        )
        nominal = max(
            0.0, float(dict(phase_durations_by_id or {}).get(index, 0.0) or 0.0)
        )
        if normalized_type == SUMO_STATIC_LOGIC_TYPE:
            output[index] = 0.0
        elif normalized_type is None and abs(configured - nominal) <= 1.0e-6:
            # Conservative fallback for older TraCI proxies that omit logic
            # type: equality is the static materialization signature.
            output[index] = 0.0
        else:
            output[index] = configured
    return output


__all__ = [
    "V162_CONTROL_MIN_GREEN_SECONDS",
    "resolve_hard_min_durations_v162",
]

