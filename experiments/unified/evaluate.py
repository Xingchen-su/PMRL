"""Evaluate one frozen PMRL checkpoint on one explicit-demand scenario."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

from formal_runtime.env.scenario_registry import list_scenarios

from .inputs import file_hash, staged_scenarios, write_json
from .protocol import (
    DECISION_STEPS, HORIZON_SECONDS, MIN_GREEN_SECONDS, YELLOW_SECONDS, execution_protocol,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--scenario", required=True, choices=list_scenarios())
    parser.add_argument("--traffic-seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.traffic_seed < 0:
        parser.error("--traffic-seed must be nonnegative")

    from experiments import evaluate
    from formal_runtime.env.sumo_backend import get_traci_module
    from .review_eval.recorder import Recorder

    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    api = get_traci_module("libsumo")
    original_start, original_step = api.start, api.simulationStep
    run_episode = evaluate.episode._run_eval_episode
    recorder = None
    digest = file_hash(checkpoint)
    manifest = {
        "status": "running", "scenario": args.scenario, "traffic_seed": args.traffic_seed,
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
        "decision_seconds": DECISION_STEPS, "minimum_green_seconds": MIN_GREEN_SECONDS,
        "pairwise_yellow_seconds": YELLOW_SECONDS, "phase_duration_locked": True,
        "demand_protocol": "review_fixed_demand_v1", "simulator": api.getVersion()[1],
    }

    def start(*args, **kwargs):
        nonlocal recorder
        if recorder is not None:
            raise RuntimeError("Expected one frozen-policy simulation session")
        result = original_start(*args, **kwargs)
        recorder = Recorder(api, demand, output, HORIZON_SECONDS)
        return result

    def step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        recorder.observe()
        return result

    def retain_tripinfo(**kwargs):
        kwargs.update(raw_artifact_policy="all", preserve_selected_artifacts=True)
        return run_episode(**kwargs)

    write_json(output / "manifest.json", manifest)
    try:
        with staged_scenarios([args.scenario], output, fixed_demand=True) as (_, demands):
            demand = demands[args.scenario]
            with (output / "demand.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["vehicle_id", "scheduled_depart"])
                writer.writerows(demand.items())
            with execution_protocol(), \
                    patch.object(api, "start", start), patch.object(api, "simulationStep", step), \
                    patch.object(evaluate.episode, "_run_eval_episode", retain_tripinfo):
                evaluate.evaluate(
                    checkpoints=[checkpoint], scenarios=[args.scenario], seeds=[args.traffic_seed],
                    output=output / "native", label="review", sumo_seed_offset=0,
                    min_green_seconds=MIN_GREEN_SECONDS,
                )
        if recorder is None:
            raise RuntimeError("No frozen-policy simulation was recorded")
        tripinfo = output / "native" / "episode_artifacts" / "eval_episode_0_tripinfo.xml"
        metrics = recorder.finish(tripinfo)
        manifest["model_unchanged"] = file_hash(checkpoint) == digest
        if not manifest["model_unchanged"] or not all(
            metrics[key] for key in ("conservation_valid", "schedule_validation_valid", "horizon_valid")
        ):
            raise RuntimeError("Evaluation validation failed")
        manifest["status"] = "completed"
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        if recorder is not None:
            recorder.events.close()
            recorder.system_handle.close()
        write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
