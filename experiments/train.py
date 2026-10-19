"""Train single-scene, joint or ablation models without running evaluation."""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import json
from pathlib import Path
import time

from experiments.training.config import BASE_TRAINING_CONFIG
from experiments.training.scenarios import isolated_scenarios
from formal_runtime.env.scenario_registry import get_scenario_config, list_scenarios
from scripts import train as trainer

RESULT_ROOT = Path(__file__).resolve().parents[2] / "PMRL_results"
SCENE_NAMES = {
    "grid_network_5_5": "grid",
    "external_gesa_cologne8": "cologne",
    "external_gesa_ingolstadt21": "ingolstadt",
    "monaco_network_30": "monaco",
    "external_maclight_hangzhou_4x4_gudang_18041610_1h": "hangzhou",
}
EXPERIMENTS = {
    "full": ("full", None),
    "without_assignment": ("wo_assignment", None),
    "without_demand": ("wo_demand", None),
    "without_relative_scoring": ("wo_rs", None),
    "without_effective_event": ("wo_effective_event", None),
    "without_joint_query": ("full", "joint_query"),
    "without_role_embedding": ("full", "no_role_embedding"),
    "role_concat_linear": ("full", "concat_linear"),
    "without_attention": ("full", "without_attention"),
    "without_grouping": ("full", "without_grouping"),
    "independent_group_scoring": ("full", "independent_group_scoring"),
    "joint_phase_state": ("full", "joint_phase_state"),
}


def output_path(
    experiment: str,
    scenarios: list[str],
    seed: int,
    episodes: int,
    result_root: Path = RESULT_ROOT,
) -> Path:
    scenes = "_".join(SCENE_NAMES[name] for name in scenarios)
    label = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = f"{scenes}_seed{seed}_ep{episodes}_{label}"
    if experiment == "joint_phase_state":
        return result_root / "联合训练" / name
    if experiment == "full":
        return result_root / "训练" / f"full_{name}"
    return result_root / "消融" / experiment / name


def build_config(
    *,
    experiment: str,
    scenarios: list[str],
    seed: int,
    episodes: int,
    output: Path,
    checkpoint_interval: int = 20,
) -> dict:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"unknown experiment: {experiment}")
    if not scenarios or episodes < 1 or seed < 0 or checkpoint_interval < 0:
        raise ValueError(
            "provide scenes, a nonnegative seed/interval and positive episodes"
        )
    if len(scenarios) != len(set(scenarios)):
        raise ValueError("training scenarios must not be repeated")
    if experiment != "joint_phase_state" and len(scenarios) != 1:
        raise ValueError("single-scene and ablation training require one scenario")
    if experiment == "joint_phase_state" and len(scenarios) < 2:
        raise ValueError("joint training requires at least two scenarios")
    for scene in scenarios:
        get_scenario_config(scene)
    config = dict(BASE_TRAINING_CONFIG)
    config.update(
        seed=seed,
        model_init_seed=seed,
        optimizer_init_seed=seed,
        resume=False,
        episode_seed_mode="fixed",
        sumo_backend="libsumo",
        train_scenarios=list(scenarios),
        train_episodes=episodes,
        train_metrics_csv=str(output / "train_metrics.csv"),
        episode_metrics_csv=str(output / "episode_metrics.csv"),
        checkpoint=str(output / "last_checkpoint.pt"),
        checkpoint_policy="last_periodic" if checkpoint_interval else "last",
        periodic_checkpoint_interval=checkpoint_interval,
        v129_progress_csv=str(output / "progress.csv"),
        v129_diagnostics_profile="formal_lean_v1",
        v129_foundation_variant="policy_only_base",
        candidate_dynamics_aux_loss_weight=0.0,
        selected_joint_action_value_loss_weight=0.0,
        selected_candidate_advantage_loss_weight=0.0,
        checkpoint_metadata={
            "experiment": experiment,
            "seed": seed,
            "episodes": episodes,
            "train_scenarios": list(scenarios),
            "fresh_initialization": True,
        },
    )
    return config


def intervention_scope(experiment: str):
    intervention = EXPERIMENTS[experiment][1]
    if intervention == "joint_query":
        from experiments.ablations.joint_query import actor_factory_scope

        return actor_factory_scope(trainer)
    if intervention in {
        "no_role_embedding",
        "concat_linear",
        "without_attention",
        "without_grouping",
        "independent_group_scoring",
    }:
        from experiments.ablations.role_fusion import actor_variant_scope

        role = (
            intervention
            if intervention in {"no_role_embedding", "concat_linear"}
            else "full"
        )
        aggregation = {
            "without_attention": "grouped_uniform",
            "without_grouping": "ungrouped_attention",
        }.get(intervention, "grouped_attention")
        scoring = (
            "independent"
            if intervention == "independent_group_scoring"
            else "current_relative"
        )
        return actor_variant_scope(
            trainer, role, aggregation_mode=aggregation, scoring_mode=scoring
        )
    return contextlib.nullcontext()


def complete_run(output: Path, config: dict, started: float) -> None:
    payload = {
        "status": "completed",
        "wall_seconds": time.perf_counter() - started,
        "seed": config["seed"],
        "episodes": config["train_episodes"],
        "train_scenarios": config["train_scenarios"],
        "checkpoint": "last_checkpoint.pt",
    }
    (output / "RUN_COMPLETED.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def run_experiment(
    *,
    experiment: str,
    scenarios: list[str],
    seed: int,
    episodes: int,
    output: Path | None = None,
    result_root: Path = RESULT_ROOT,
    checkpoint_interval: int = 20,
):
    output = (
        output or output_path(experiment, scenarios, seed, episodes, result_root)
    ).resolve()
    config = build_config(
        experiment=experiment,
        scenarios=scenarios,
        seed=seed,
        episodes=episodes,
        output=output,
        checkpoint_interval=checkpoint_interval,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    started = time.perf_counter()
    print(f"OUTPUT {output}", flush=True)
    with isolated_scenarios(scenarios, output), intervention_scope(experiment):
        result = trainer.run_training(
            variant=EXPERIMENTS[experiment][0],
            required_scenario=(
                None if experiment == "joint_phase_state" else scenarios[0]
            ),
            enable_phase_state_encoder=experiment == "joint_phase_state",
            **config,
        )
    complete_run(output, config, started)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="full")
    parser.add_argument(
        "--scenario", action="append", choices=list_scenarios(), required=True
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=20,
        help="0 saves only the final checkpoint",
    )
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument(
        "--output", type=Path, help="optional explicit run-directory override"
    )
    args = parser.parse_args()
    run_experiment(
        experiment=args.experiment,
        scenarios=args.scenario,
        seed=args.seed,
        episodes=args.episodes,
        checkpoint_interval=args.checkpoint_interval,
        output=args.output,
        result_root=args.result_root,
    )


if __name__ == "__main__":
    main()
