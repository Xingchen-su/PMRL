from __future__ import annotations

import argparse
from pathlib import Path


INGOLSTADT21_SCENARIO = "external_gesa_ingolstadt21"
COLOGNE8_SCENARIO = "external_gesa_cologne8"
GRID_5X5_SCENARIO = "grid_network_5_5"
MONACO_SCENARIO = "monaco_network_30"
HANGZHOU_4X4_SCENARIO = "external_maclight_hangzhou_4x4_gudang_18041610_1h"
DEFAULT_SCENARIO = INGOLSTADT21_SCENARIO

_SCENARIO_SPECS = {
    INGOLSTADT21_SCENARIO: {
        "sumocfg_rel": (
            Path("scenarios")
            / INGOLSTADT21_SCENARIO
            / "ingolstadt21.sumocfg"
        ),
        "description": "Real-world RESCO Ingolstadt21 SUMO scenario copied from GESA-main.",
        "source_project": "GESA-main / RESCO",
    },
    COLOGNE8_SCENARIO: {
        "sumocfg_rel": Path("scenarios") / COLOGNE8_SCENARIO / "cologne8.sumocfg",
        "description": "Real-world RESCO Cologne8 SUMO scenario copied from GESA-main.",
        "source_project": "GESA-main / RESCO",
    },
    GRID_5X5_SCENARIO: {
        "sumocfg_rel": Path("scenarios") / GRID_5X5_SCENARIO / "grid_network_5_5.sumocfg",
        "description": "Synthetic 5x5 grid SUMO scenario included in the CSARL package.",
        "source_project": "CSARL package",
    },
    MONACO_SCENARIO: {
        "sumocfg_rel": Path("scenarios") / MONACO_SCENARIO / "monaco_network_30.sumocfg",
        "description": "Monaco SUMO network",
        "source_project": "CSARL package",
    },
    HANGZHOU_4X4_SCENARIO: {
        "sumocfg_rel": (
            Path("scenarios")
            / HANGZHOU_4X4_SCENARIO
            / "hangzhou_4x4_gudang_18041610_1h.sumocfg"
        ),
        "description": "Real-world MacLight Hangzhou 4x4 gudang SUMO scenario.",
        "source_project": "MacLight-main / 4x4",
    },
}


def list_scenarios() -> tuple[str, ...]:
    return tuple(_SCENARIO_SPECS.keys())


def add_scenario_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scenario",
        choices=list_scenarios(),
        default=DEFAULT_SCENARIO,
        help="Choose which registered SUMO scenario to run.",
    )


def get_scenario_config(scenario: str = DEFAULT_SCENARIO) -> dict:
    scenario_name = scenario or DEFAULT_SCENARIO
    if scenario_name not in _SCENARIO_SPECS:
        supported = ", ".join(list_scenarios())
        raise ValueError(
            f"Unsupported scenario '{scenario_name}'. Supported scenarios: {supported}."
        )

    # This module lives under formal_runtime/env; project assets stay at the repo root.
    project_dir = Path(__file__).resolve().parents[2]
    spec = _SCENARIO_SPECS[scenario_name]
    sumocfg = (project_dir / spec["sumocfg_rel"]).resolve()
    if not sumocfg.is_file():
        raise FileNotFoundError(
            f"Registered SUMO config does not exist for scenario '{scenario_name}': {sumocfg}"
        )

    return {
        "scenario": scenario_name,
        "sumocfg": sumocfg,
        "description": spec["description"],
        "source_project": spec["source_project"],
    }
