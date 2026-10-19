"""Evaluate saved weights on chosen scenes, without training or model updates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import csv
from datetime import datetime
import glob
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch
from experiments.training.checkpoints import checkpoint_seed, load_checkpoint
from experiments.training.scenarios import isolated_scenarios
from formal_runtime.env.scenario_registry import get_scenario_config, list_scenarios
from formal_runtime.training import core as dispatch_safety
from scripts import core as episode
from scripts import train as trainer

METRICS = (
    "average_travel_time",
    "average_waiting_time",
    "average_queue_length",
    "average_speed",
    "throughput",
    "completion_rate",
)


def summarize(rows: list[dict]) -> dict:
    """Average checkpoints/evaluation repeats within a model seed before cross-seed statistics."""
    per_seed = defaultdict(list)
    for row in rows:
        per_seed[(row["model_group"], row["scenario"], row["model_seed"])].append(row)
    seed_rows = []
    for (group, scenario, seed), values in sorted(per_seed.items()):
        metrics = {}
        for name in METRICS:
            numbers = [
                float(v[name])
                for v in values
                if v.get(name) is not None
                and v.get(f"{name}_valid", True) is not False
                and math.isfinite(float(v[name]))
            ]
            if numbers:
                metrics[name] = {
                    "mean": statistics.mean(numbers),
                    "sample_count": len(numbers),
                }
        seed_rows.append(
            dict(
                model_group=group,
                scenario=scenario,
                model_seed=seed,
                evaluation_count=len(values),
                metrics=metrics,
            )
        )
    cross = defaultdict(list)
    for row in seed_rows:
        cross[(row["model_group"], row["scenario"])].append(row)
    aggregates = []
    for (group, scenario), values in sorted(cross.items()):
        metrics = {}
        for name in METRICS:
            numbers = [
                v["metrics"][name]["mean"] for v in values if name in v["metrics"]
            ]
            if numbers:
                metrics[name] = {
                    "mean": statistics.mean(numbers),
                    "sample_std": (
                        statistics.stdev(numbers) if len(numbers) > 1 else None
                    ),
                    "model_seed_count": len(numbers),
                }
        aggregates.append(
            dict(
                model_group=group,
                scenario=scenario,
                model_seed_count=len(values),
                metrics=metrics,
            )
        )
    return {
        "protocol": "within model seed: mean of selected checkpoints and evaluation repeats; "
        "across model seeds: mean and sample standard deviation (undefined for one seed)",
        "per_seed": seed_rows,
        "cross_seed": aggregates,
    }


def state_hash(actor) -> str:
    digest = hashlib.sha256()
    for name, value in actor.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextlib.contextmanager
def evaluation_context(scenarios: list[str], min_green_seconds: float = 10.0):
    nets = {}
    for name in scenarios:
        config = Path(get_scenario_config(name)["sumocfg"]).resolve()
        network, _ = episode._parse_sumocfg_bundle(config)
        if network is None:
            raise RuntimeError(f"no network file for {name}")
        nets[str(config)] = network
    injector = trainer.ScenarioRelationBatchInjector(nets)
    original_collect = episode.collect_multi_tls_observation_batch
    original_tensors = episode._batch_to_tensors
    original_kwargs = episode._actor_kwargs_for_tensors
    original_min_green = dispatch_safety.BASE_MIN_GREEN_SECONDS

    def collect(**kwargs):
        observations, batch = original_collect(**kwargs)
        latest = dict(getattr(kwargs["env"], "_latest_observation_runtime", {}) or {})
        return observations, injector.augment(
            observations,
            batch,
            dict(latest.get("tls_static_contexts", {}) or {}),
            scenario_key=str(Path(kwargs["env"].sumo_config).resolve()),
        )

    def actor_kwargs(actor, tensors, *, device):
        result = original_kwargs(actor, tensors, device=device)
        result["native_transition_context"] = tensors["native_transition_context"].to(
            device
        )
        result["candidate_phase_ids"] = tensors["candidate_phase_ids"].to(device)
        return result

    episode.collect_multi_tls_observation_batch = collect
    episode._batch_to_tensors = trainer.batch_to_tensors
    episode._actor_kwargs_for_tensors = actor_kwargs
    dispatch_safety.BASE_MIN_GREEN_SECONDS = min_green_seconds
    try:
        yield
    finally:
        episode.collect_multi_tls_observation_batch = original_collect
        episode._batch_to_tensors = original_tensors
        episode._actor_kwargs_for_tensors = original_kwargs
        dispatch_safety.BASE_MIN_GREEN_SECONDS = original_min_green


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(
    *,
    checkpoints: list[Path],
    scenarios: list[str],
    seeds: list[int] | None = None,
    output: Path | None = None,
    label: str | None = None,
    model_seed: int | None = None,
    sumo_seed_offset: int = 10000,
    min_green_seconds: float = 10.0,
) -> dict:
    if not checkpoints or not scenarios or len(scenarios) != len(set(scenarios)):
        raise ValueError("provide weights and distinct evaluation scenarios")
    if sumo_seed_offset < 0:
        raise ValueError("SUMO seed offset must be nonnegative")
    if not math.isfinite(min_green_seconds) or min_green_seconds <= 0:
        raise ValueError("minimum green duration must be positive and finite")
    if seeds is not None and (
        not seeds or min(seeds) < 0 or len(seeds) != len(set(seeds))
    ):
        raise ValueError("evaluation seeds must be distinct nonnegative integers")
    for scene in scenarios:
        get_scenario_config(scene)
    checkpoints = list(dict.fromkeys(p.resolve() for p in checkpoints))
    if model_seed is not None and (model_seed < 0 or len(checkpoints) != 1):
        raise ValueError(
            "an explicit model seed requires one checkpoint and a nonnegative seed"
        )
    output = (output or checkpoints[0].parent / "evaluation").resolve()
    label = label or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(label).name != label or not label or label in {".", ".."}:
        raise ValueError("label must be a plain file name")
    files = {
        key: output / f"{label}_{key}.{suffix}"
        for key, suffix in [
            ("metrics", "csv"),
            ("summary", "json"),
            ("manifest", "json"),
            ("episodes", "csv"),
        ]
    }
    if any(path.exists() for path in files.values()):
        raise FileExistsError(f"evaluation label already exists: {label}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        status="running",
        checkpoints=[str(p) for p in checkpoints],
        scenarios=scenarios,
        evaluation_seeds=seeds,
        action_mode="greedy",
        sumo_seed_offset=sumo_seed_offset,
        min_green_seconds=min_green_seconds,
    )
    files["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    trainer.configure_cpu_runtime()
    episode.configure_sumo_backend("libsumo")
    rows = []
    try:
        with isolated_scenarios(
            scenarios, output, manifest_name=f"{label}_scenarios.json"
        ), evaluation_context(scenarios, min_green_seconds):
            for checkpoint in checkpoints:
                loaded = load_checkpoint(checkpoint)
                actor = loaded["actor"]
                actor.eval()
                metadata = loaded["metadata"]
                try:
                    source_seed = checkpoint_seed(checkpoint, metadata)
                except ValueError:
                    if model_seed is None:
                        raise ValueError(
                            "cannot determine this weight's model seed; use --model-seed "
                            "for one checkpoint, independently of evaluation --seed"
                        )
                    source_seed = model_seed
                if model_seed is not None and model_seed != source_seed:
                    raise ValueError(
                        "explicit model seed disagrees with the checkpoint"
                    )
                before = state_hash(actor)
                source_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                group = json.dumps(
                    {
                        "model": loaded["model_config"],
                        "train_scenarios": metadata.get("train_scenarios", []),
                    },
                    sort_keys=True,
                )
                for scene in scenarios:
                    for seed in seeds if seeds is not None else [source_seed]:
                        with torch.no_grad():
                            result = episode._run_eval_episode(
                                scenario=scene,
                                eval_round=0,
                                at_train_episode=0,
                                eval_index=0,
                                base_seed=seed,
                                seed=seed + sumo_seed_offset,
                                episode_seed_mode="fixed",
                                episode_metrics_csv=str(files["episodes"]),
                                raw_artifact_policy="none",
                                preserve_selected_artifacts=False,
                                actor=actor,
                                reference_dims=loaded["reference_dims"],
                                candidate_feature_version="v82_current_phase_only_v1",
                                movement_feature_group="all",
                                movement_token_version="updown_traffic_v3_core8",
                                neighbor_context_mode="off",
                                candidate_scoring_profile="default",
                                lambda_quality=0.0,
                                state_feature_version="state_v2_local_demand_summary",
                                semantic_mask_mode="strict",
                                static_context_cache=True,
                                lane_metric_snapshot=True,
                                sumo_steps_per_decision=5,
                                sumo_metric_profile="baseline_portable_sumo_att_as_aq_awt_v1",
                                dispatch_policy="sumo_native_transition",
                                dispatch_min_hold_decisions=0,
                                sumo_backend="libsumo",
                                reward_mode="downstream_network_efficiency_v1",
                                reward_profile="downstream_network_efficiency_v96_explicit_nonduplicated",
                                reward_scale=10.0,
                                reward_diagnostics_mode="active_only",
                                diagnostics_accumulator_mode="streaming",
                                r2_component_weights=None,
                                pressure_component_weights=None,
                                probe_action_mode="greedy",
                                probe_sampling_temperature=1.0,
                                probe_epsilon=0.0,
                                probe_exploration_seed=seed,
                            )
                        row = dict(result[0] if isinstance(result, tuple) else result)
                        if state_hash(actor) != before:
                            raise RuntimeError("evaluation mutated model parameters")
                        row.update(
                            model_group=group,
                            model_seed=source_seed,
                            evaluation_seed=seed,
                            scenario=scene,
                            checkpoint=str(checkpoint),
                            checkpoint_sha256=source_hash,
                            checkpoint_episode=metadata.get(
                                "completed_episodes", metadata.get("next_train_episode")
                            ),
                            phase_state_encoder=loaded["model_config"][
                                "phase_state_encoder"
                            ],
                            model_unchanged=True,
                            control_min_green_seconds=min_green_seconds,
                        )
                        rows.append(row)
                        print(
                            f"[TEST] {checkpoint.name} {scene} seed={seed} "
                            f"ATT={row.get('average_travel_time')} throughput={row.get('throughput')}",
                            flush=True,
                        )
                if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != source_hash:
                    raise RuntimeError("evaluation modified the source checkpoint")
        write_csv(files["metrics"], rows)
        summary = summarize(rows)
        files["summary"].write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        manifest.update(
            status="completed", evaluation_count=len(rows), model_weights_unchanged=True
        )
        return dict(rows=rows, summary=summary, output=str(output))
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        files["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="repeat paths or use a quoted wildcard",
    )
    parser.add_argument(
        "--scenario", action="append", choices=list_scenarios(), required=True
    )
    parser.add_argument(
        "--seed", action="append", type=int, help="defaults to each model's seed"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="defaults to the first weight's run/evaluation directory",
    )
    parser.add_argument("--label", help="file prefix; an existing prefix is rejected")
    parser.add_argument(
        "--model-seed",
        type=int,
        help="explicit model seed for one weight lacking seed metadata",
    )
    parser.add_argument(
        "--sumo-seed-offset",
        type=int,
        default=10000,
        help="original standalone protocol uses 10000; use 0 for literal evaluation seeds",
    )
    parser.add_argument(
        "--min-green-seconds",
        type=float,
        default=10.0,
        help="original standalone tests used 10; the training protocol used 15",
    )
    args = parser.parse_args()
    checkpoints = []
    for pattern in args.checkpoint:
        matches = [Path(p) for p in glob.glob(pattern)]
        if not matches:
            raise FileNotFoundError(pattern)
        checkpoints.extend(matches)
    evaluate(
        checkpoints=checkpoints,
        scenarios=args.scenario,
        seeds=args.seed,
        output=args.output,
        label=args.label,
        model_seed=args.model_seed,
        sumo_seed_offset=args.sumo_seed_offset,
        min_green_seconds=args.min_green_seconds,
    )


if __name__ == "__main__":
    main()
