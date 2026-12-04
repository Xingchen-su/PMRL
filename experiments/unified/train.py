"""Train PMRL with the revised 5 s / 15 s / 5 s execution conditions."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from formal_runtime.env.scenario_registry import COLOGNE8_SCENARIO, GRID_5X5_SCENARIO, list_scenarios

from .inputs import staged_scenarios, write_json
from .protocol import DECISION_STEPS, MIN_GREEN_SECONDS, YELLOW_SECONDS, execution_protocol

EXPERIMENTS = (
    "full", "without_attention", "without_grouping", "without_role_embedding",
    "independent_group_scoring", "without_effective_event", "without_joint_query",
    "joint_phase_state",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="full")
    parser.add_argument("--scenario", choices=list_scenarios(), action="append")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, help="training budget (180, or 150 for PMRL-ZS)")
    parser.add_argument("--stop-after", type=int, help="stop after this many episodes for validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-signals", action="store_true")
    args = parser.parse_args()

    joint = args.experiment == "joint_phase_state"
    scenes = args.scenario
    if not scenes:
        if not joint:
            parser.error("--scenario is required for single-scene training")
        scenes = [GRID_5X5_SCENARIO, COLOGNE8_SCENARIO]
    budget = args.episodes if args.episodes is not None else (150 if joint else 180)
    stop = args.stop_after if args.stop_after is not None else budget
    if not 1 <= stop <= budget:
        parser.error("--stop-after must be in [1, episodes]")

    from experiments import train
    from .audit import audit_signals

    output = args.output.resolve()
    native = output / "native"
    config = train.build_config(
        experiment=args.experiment, scenarios=scenes, seed=args.seed,
        episodes=budget, output=native, checkpoint_interval=5,
    )
    config["sumo_steps_per_decision"] = DECISION_STEPS
    output.mkdir(parents=True, exist_ok=False)
    native.mkdir()
    write_json(output / "training_config.json", config)
    manifest = {
        "experiment": args.experiment, "status": "running", "budget": budget, "stop_after": stop,
        "seed": args.seed, "measurement": "libsumo", "decision_seconds": DECISION_STEPS,
        "minimum_green_seconds": MIN_GREEN_SECONDS, "pairwise_yellow_seconds": YELLOW_SECONDS,
        "phase_duration_locked": True, "training_source": str(Path(train.__file__).resolve()),
    }
    write_json(output / "manifest.json", manifest)
    started = perf_counter()
    episode = train.trainer.episode
    schedule = episode.build_episode_schedule

    def shortened_schedule(**kwargs):
        return schedule(**kwargs)[:stop]

    schedule_scope = (patch.object(episode, "build_episode_schedule", shortened_schedule)
                      if stop < budget else nullcontext())
    audit = audit_signals(output) if args.audit_signals else nullcontext()
    try:
        with staged_scenarios(scenes, output), execution_protocol(), audit, schedule_scope:
            with train.intervention_scope(args.experiment):
                train.trainer.run_training(
                    variant=train.EXPERIMENTS[args.experiment][0],
                    required_scenario=None if joint else scenes[0],
                    enable_phase_state_encoder=joint,
                    **config,
                )
        if not (native / "last_checkpoint.pt").is_file():
            raise RuntimeError("Training did not produce last_checkpoint.pt")
        manifest["status"] = "completed"
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        manifest["wall_seconds"] = perf_counter() - started
        write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
