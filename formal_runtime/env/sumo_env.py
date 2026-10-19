from __future__ import annotations

import os
from pathlib import Path
import shutil

import numpy as np

from formal_runtime.features.core import (
    DEFAULT_CANDIDATE_FEATURE_VERSION,
    GREEN_SIGNALS,
    build_green_mask,
    build_phase_demand_features,
    build_tls_demand_context,
    candidate_feature_includes_demand,
    candidate_feature_uses_green_mask,
    get_candidate_feature_schema,
    validate_candidate_feature_version,
)
from formal_runtime.features.core import (
    DEFAULT_STATE_FEATURE_VERSION,
    build_tls_state_feature,
    get_state_feature_schema,
    validate_state_feature_version,
)
from formal_runtime.env.sumo_backend import (
    DEFAULT_SUMO_BACKEND,
    close_sumo,
    is_sumo_loaded,
    normalize_sumo_backend,
    start_sumo,
)
import os
import shutil
from pathlib import Path


def _candidate_names(gui: bool) -> list[str]:
    base_name = "sumo-gui" if gui else "sumo"
    if os.name == "nt":
        return [f"{base_name}.exe", base_name]
    return [base_name]


def find_sumo_binary(gui: bool = False) -> str:
    """Find the SUMO or SUMO GUI binary from PATH or SUMO_HOME/bin."""
    binary_names = _candidate_names(gui)

    for binary_name in binary_names:
        binary_path = shutil.which(binary_name)
        if binary_path:
            return str(Path(binary_path).resolve())

    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        bin_dir = Path(sumo_home).expanduser() / "bin"
        for binary_name in binary_names:
            candidate_path = bin_dir / binary_name
            if candidate_path.is_file():
                return str(candidate_path.resolve())

    if gui:
        raise FileNotFoundError(
            "sumo-gui not found. Checked PATH first and then SUMO_HOME/bin for "
            f"{', '.join(binary_names)}. Please install SUMO GUI or add SUMO_HOME/bin to PATH."
        )

    raise FileNotFoundError(
        "sumo not found. Checked PATH first and then SUMO_HOME/bin for "
        f"{', '.join(binary_names)}. Please install SUMO or add SUMO_HOME/bin to PATH."
    )


class SumoEnv:
    def __init__(
        self,
        sumo_config,
        gui: bool = False,
        state_feature_version: str = DEFAULT_STATE_FEATURE_VERSION,
        sumo_backend: str = DEFAULT_SUMO_BACKEND,
    ) -> None:
        self.sumo_config = Path(sumo_config).resolve()
        self.gui = gui
        self.state_feature_version = validate_state_feature_version(state_feature_version)
        self.sumo_backend = normalize_sumo_backend(sumo_backend)
        self._started = False
        self._tls_id: str | None = None
        self._traci = None

    def start(
        self,
        seed: int | None = None,
        tripinfo_output: str | None = None,
    ) -> None:
        sumo_binary = Path(find_sumo_binary(gui=self.gui))
        command = [
            str(sumo_binary),
            "-c",
            str(self.sumo_config),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--duration-log.disable",
            "true",
        ]
        if os.environ.get("V120_S0_SAVE_STATE_RNG", "").strip().lower() in {"1", "true", "yes", "on"}:
            command.extend(
                [
                    "--save-state.rng",
                    "true",
                    "--save-state.precision",
                    os.environ.get("V120_S0_SAVE_STATE_PRECISION", "16"),
                ]
            )
        if seed is not None:
            command.extend(["--seed", str(int(seed))])
        if tripinfo_output:
            tripinfo_path = Path(tripinfo_output).resolve()
            tripinfo_path.parent.mkdir(parents=True, exist_ok=True)
            command.extend(
                [
                    "--tripinfo-output",
                    str(tripinfo_path),
                    "--tripinfo-output.write-unfinished",
                ]
            )

        try:
            self._traci = start_sumo(command, sumo_backend=self.sumo_backend)
            self._started = True
            self._tls_id = None
        except Exception:
            self._safe_close()
            raise

    def step(self) -> None:
        self._require_started("step")
        traci = self._get_traci()
        traci.simulationStep()

    def close(self) -> None:
        self._safe_close()

    def save_state(self, path: str | Path) -> Path:
        self._require_started("save_state")
        state_path = Path(path).resolve()
        state_path.parent.mkdir(parents=True, exist_ok=True)
        self._get_traci().simulation.saveState(str(state_path))
        return state_path

    def load_state(self, path: str | Path) -> None:
        self._require_started("load_state")
        state_path = Path(path).resolve()
        if not state_path.is_file():
            raise FileNotFoundError(f"SUMO state file not found: {state_path}")
        self._get_traci().simulation.loadState(str(state_path))
        self._tls_id = None

    def get_sim_time(self) -> float:
        self._require_started("get_sim_time")
        traci = self._get_traci()
        return float(traci.simulation.getTime())

    def get_all_tls_ids(self) -> list[str]:
        self._require_started("get_all_tls_ids")
        traci = self._get_traci()

        tls_ids = list(traci.trafficlight.getIDList())
        if not tls_ids:
            raise RuntimeError("No traffic light was found in the loaded SUMO network.")
        return tls_ids

    def get_tls_id(self) -> str:
        self._require_started("get_tls_id")

        if self._tls_id is not None:
            return self._tls_id

        tls_ids = self.get_all_tls_ids()
        self._tls_id = tls_ids[0]
        return self._tls_id

    def get_state(
        self,
        state_feature_version: str | None = None,
        tls_id: str | None = None,
    ) -> np.ndarray:
        resolved_state_feature_version = (
            self.state_feature_version
            if state_feature_version is None
            else validate_state_feature_version(state_feature_version)
        )
        tls_id = str(tls_id or self.get_tls_id())
        logic = self._get_active_logic(tls_id)
        return build_tls_state_feature(
            tls_id=tls_id,
            logic=logic,
            state_feature_version=resolved_state_feature_version,
        )

    def get_state_feature_schema(self, state_feature_version: str | None = None) -> list[str]:
        return get_state_feature_schema(
            self.state_feature_version if state_feature_version is None else state_feature_version
        )

    def get_candidate_phases(
        self,
        candidate_feature_version: str = DEFAULT_CANDIDATE_FEATURE_VERSION,
        return_debug_info: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        candidate_feature_version = validate_candidate_feature_version(candidate_feature_version)
        traci = self._get_traci()
        tls_id = self.get_tls_id()
        logic = self._get_active_logic(tls_id)
        current_phase_index = int(traci.trafficlight.getPhase(tls_id))
        phases = list(logic.phases)

        if not phases:
            raise RuntimeError("The active traffic light program does not contain any phases.")

        max_state_len = max(len(str(phase.state)) for phase in phases)
        feature_schema = get_candidate_feature_schema(
            candidate_feature_version=candidate_feature_version,
            max_state_len=max_state_len,
            mode="raw",
        )
        demand_context = (
            build_tls_demand_context(tls_id)
            if candidate_feature_includes_demand(candidate_feature_version)
            else None
        )
        candidate_features: list[list[float]] = []
        phase_debug: list[dict] = []

        for phase_index, phase in enumerate(phases):
            phase_state = str(phase.state)
            green_mask = (
                build_green_mask(phase_state, max_state_len)
                if candidate_feature_uses_green_mask(candidate_feature_version)
                else []
            )

            is_current_phase = 1.0 if phase_index == current_phase_index else 0.0
            need_switch = 1.0 if phase_index != current_phase_index else 0.0
            num_green = float(sum(signal in GREEN_SIGNALS for signal in phase_state))
            duration_norm = float(getattr(phase, "duration", 0.0) or 0.0) / 100.0
            demand_features: list[float] = []
            demand_debug: dict = {}
            if candidate_feature_includes_demand(candidate_feature_version):
                demand_features, demand_debug = build_phase_demand_features(
                    phase_state=phase_state,
                    demand_context=demand_context,
                    candidate_feature_version=candidate_feature_version,
                )

            candidate_features.append(
                green_mask
                + [is_current_phase, need_switch, num_green, duration_norm]
                + demand_features
            )
            phase_debug.append(
                {
                    "phase_id": int(phase_index),
                    "state": phase_state,
                    "num_green": int(num_green),
                    "mask": True,
                    **demand_debug,
                }
            )

        candidate_phase_ids = np.arange(len(phases), dtype=np.int32)
        cand_feat = np.asarray(candidate_features, dtype=np.float32)
        cand_mask = np.ones(len(phases), dtype=np.bool_)

        if cand_feat.shape != (len(phases), len(feature_schema)):
            raise RuntimeError(
                "Raw candidate feature shape is inconsistent with the feature schema: "
                f"cand_feat={cand_feat.shape}, schema_len={len(feature_schema)}."
            )
        if not np.isfinite(cand_feat).all():
            raise RuntimeError("Raw cand_feat contains non-finite values.")

        if not return_debug_info:
            return cand_feat, cand_mask, candidate_phase_ids

        debug_info = {
            "tls_id": tls_id,
            "program_id": str(logic.programID),
            "current_phase_id": current_phase_index,
            "num_phases": len(phases),
            "max_state_len": max_state_len,
            "candidate_feature_version": candidate_feature_version,
            "feature_schema": feature_schema,
            "phase_debug": phase_debug,
        }
        return cand_feat, cand_mask, candidate_phase_ids, debug_info

    def _require_started(self, method_name: str) -> None:
        if not self._started:
            raise RuntimeError(f"SUMO is not running. Call start() before {method_name}().")

    def _get_active_logic(self, tls_id: str):
        traci = self._get_traci()
        current_program_id = traci.trafficlight.getProgram(tls_id)
        all_logics = list(traci.trafficlight.getAllProgramLogics(tls_id))

        for logic in all_logics:
            if str(logic.programID) == str(current_program_id):
                return logic

        if not all_logics:
            raise RuntimeError("No traffic light program logic was returned by SUMO.")
        return all_logics[0]

    def _get_controlled_lanes(self, tls_id: str) -> list[str]:
        traci = self._get_traci()
        return list(dict.fromkeys(traci.trafficlight.getControlledLanes(tls_id)))

    def _get_traci(self):
        if self._traci is None:
            raise RuntimeError("SUMO backend is not initialized.")
        return self._traci

    def _safe_close(self) -> None:
        traci = self._traci
        if traci is None:
            return

        try:
            if self._started or is_sumo_loaded(traci):
                close_sumo(traci)
        except Exception:
            pass
        finally:
            self._started = False
            self._tls_id = None
            self._traci = None
