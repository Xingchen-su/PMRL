from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from typing import Any


@dataclass(frozen=True)
class SignalAdapterStatus:
    backend_name: str
    available: bool
    unavailable_reason: str = ""
    origin: str | None = None


class TraciSignalAdapter:
    backend_name = "traci"
    available = True
    unavailable_reason = ""
    manages_transitions = False
    supports_pairwise_transitions = True

    def __init__(self, traci_module: Any) -> None:
        self._traci = traci_module
        self._pairwise_original_program_by_tls: dict[str, str] = {}

    def set_phase(self, tls_id: str, phase_id: int) -> None:
        self._traci.trafficlight.setPhase(str(tls_id), int(phase_id))

    def get_phase(self, tls_id: str) -> int:
        return int(self._traci.trafficlight.getPhase(str(tls_id)))

    def get_sim_time(self) -> float:
        return float(self._traci.simulation.getTime())

    def begin_pairwise_transition(
        self,
        tls_id: str,
        *,
        source_phase_id: int,
        target_phase_id: int,
        yellow_state: str,
    ) -> None:
        del source_phase_id, target_phase_id
        tls_key = str(tls_id)
        if tls_key in self._pairwise_original_program_by_tls:
            raise RuntimeError(f"Pairwise transition already active for TLS {tls_key!r}.")
        original_program = str(self._traci.trafficlight.getProgram(tls_key))
        if not original_program:
            raise RuntimeError(f"TLS {tls_key!r} has no active program to restore.")
        self._pairwise_original_program_by_tls[tls_key] = original_program
        try:
            self._traci.trafficlight.setRedYellowGreenState(tls_key, str(yellow_state))
        except Exception:
            self._pairwise_original_program_by_tls.pop(tls_key, None)
            raise

    def complete_pairwise_transition(self, tls_id: str, *, target_phase_id: int) -> None:
        tls_key = str(tls_id)
        original_program = self._pairwise_original_program_by_tls.pop(tls_key, None)
        if original_program is None:
            raise RuntimeError(f"No active pairwise transition for TLS {tls_key!r}.")
        self._traci.trafficlight.setProgram(tls_key, str(original_program))
        self._traci.trafficlight.setPhase(tls_key, int(target_phase_id))


class SumoRlSignalAdapter:
    # Optional adapter for injected SUMO-RL traffic-signal controllers.
    # SUMO-RL owns yellow/min-green handling inside its TrafficSignal layer.
    backend_name = "sumo_rl"
    available = True
    unavailable_reason = ""
    manages_transitions = True

    def __init__(self, traffic_signals: Any) -> None:
        self._traffic_signals = traffic_signals

    def _resolve_signal(self, tls_id: str) -> Any:
        signals = self._traffic_signals
        if isinstance(signals, dict):
            return signals[str(tls_id)]
        if hasattr(signals, "traffic_signals"):
            return signals.traffic_signals[str(tls_id)]
        return signals[str(tls_id)]

    def manages_transitions_for(self, tls_id: str) -> bool:
        signal = self._resolve_signal(str(tls_id))
        return bool(hasattr(signal, "set_next_phase"))

    def set_phase(self, tls_id: str, phase_id: int) -> None:
        signal = self._resolve_signal(str(tls_id))
        if hasattr(signal, "set_next_phase"):
            signal.set_next_phase(int(phase_id))
            return
        if hasattr(signal, "set_phase"):
            signal.set_phase(int(phase_id))
            return
        raise RuntimeError("sumo_rl signal object does not expose set_next_phase or set_phase.")

    def get_phase(self, tls_id: str) -> int:
        signal = self._resolve_signal(str(tls_id))
        if hasattr(signal, "green_phase"):
            return int(signal.green_phase)
        if hasattr(signal, "phase"):
            return int(signal.phase)
        if hasattr(signal, "get_phase"):
            return int(signal.get_phase())
        raise RuntimeError("sumo_rl signal object does not expose a readable phase attribute.")


class UnavailableSignalAdapter:
    available = False
    manages_transitions = False

    def __init__(self, backend_name: str, unavailable_reason: str) -> None:
        self.backend_name = str(backend_name)
        self.unavailable_reason = str(unavailable_reason)

    def set_phase(self, tls_id: str, phase_id: int) -> None:
        raise RuntimeError(self.unavailable_reason)

    def get_phase(self, tls_id: str) -> int:
        raise RuntimeError(self.unavailable_reason)


def detect_sumo_rl_support() -> SignalAdapterStatus:
    spec = importlib.util.find_spec("sumo_rl")
    if spec is None:
        return SignalAdapterStatus(
            backend_name="sumo_rl",
            available=False,
            unavailable_reason="sumo_rl package is not available in the active Python environment.",
        )
    return SignalAdapterStatus(
        backend_name="sumo_rl",
        available=True,
        origin=getattr(spec, "origin", None),
    )


def create_signal_adapter(
    backend_name: str = "traci",
    *,
    traci_module: Any | None,
    sumo_rl_module: Any | None = None,
    sumo_rl_traffic_signals: Any | None = None,
):
    normalized = str(backend_name or "traci").strip().lower()
    if normalized in {"traci", "libsumo", "external_traci"}:
        if traci_module is None:
            return UnavailableSignalAdapter(
                normalized,
                f"{normalized} signal adapter is not available without a TraCI module.",
            )
        return TraciSignalAdapter(traci_module)
    if normalized == "sumo_rl":
        support = detect_sumo_rl_support()
        if sumo_rl_module is None and not support.available:
            return UnavailableSignalAdapter("sumo_rl", support.unavailable_reason)
        if sumo_rl_traffic_signals is None:
            return UnavailableSignalAdapter(
                "sumo_rl",
                "sumo_rl signal adapter requires injected traffic_signals from a SumoEnvironment.",
            )
        return SumoRlSignalAdapter(sumo_rl_traffic_signals)
    return UnavailableSignalAdapter(
        normalized,
        f"Unsupported signal adapter backend: {backend_name!r}.",
    )
