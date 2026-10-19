"""Warm-start single-scene training with the source model and optimizer states."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

from experiments.train import RESULT_ROOT, SCENE_NAMES, build_config, complete_run
from experiments.training.checkpoints import checkpoint_seed, load_checkpoint
from experiments.training.scenarios import isolated_scenarios
from formal_runtime.env.scenario_registry import list_scenarios
from scripts import train as trainer


def build_short_config(
    *,
    checkpoint: Path,
    scenario: str,
    seed: int | None,
    episodes: int,
    output: Path,
    checkpoint_interval: int = 0,
) -> tuple[dict, dict]:
    loaded = load_checkpoint(checkpoint)
    source_seed = checkpoint_seed(checkpoint, loaded["metadata"])
    seed = source_seed if seed is None else seed
    if seed != source_seed:
        raise ValueError(
            f"source weight belongs to seed {source_seed}; requested seed {seed}"
        )
    config = build_config(
        experiment="full",
        scenarios=[scenario],
        seed=seed,
        episodes=episodes,
        output=output,
        checkpoint_interval=checkpoint_interval,
    )
    config.update(
        hidden_dim=loaded["model_config"]["hidden_dim"],
        critic_hidden_dim=int(loaded["metadata"].get("critic_hidden_dim", 128)),
        warm_start_checkpoint=str(checkpoint.resolve()),
    )
    config["checkpoint_metadata"].update(
        experiment="short_training",
        fresh_initialization=False,
        warm_start=True,
        source_joint_checkpoint=str(checkpoint.resolve()),
        source_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        source_train_scenarios=loaded["metadata"].get("train_scenarios", []),
        model_config=loaded["model_config"],
    )
    return config, loaded["model_config"]


def run_short_training(
    *,
    checkpoint: Path,
    scenario: str,
    episodes: int,
    seed: int | None = None,
    result_root: Path = RESULT_ROOT,
    output: Path | None = None,
    checkpoint_interval: int = 0,
):
    checkpoint = checkpoint.resolve()
    loaded = load_checkpoint(checkpoint)
    source_seed = checkpoint_seed(checkpoint, loaded["metadata"])
    label = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (
        output
        or result_root
        / "联合训练后的短训练"
        / f"{SCENE_NAMES[scenario]}_seed{source_seed}_ep{episodes}_{label}"
    ).resolve()
    config, spec = build_short_config(
        checkpoint=checkpoint,
        scenario=scenario,
        seed=seed,
        episodes=episodes,
        output=output,
        checkpoint_interval=checkpoint_interval,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"SOURCE {checkpoint}\nOUTPUT {output}", flush=True)
    started = time.perf_counter()
    with isolated_scenarios([scenario], output):
        result = trainer.run_training(
            variant=spec["variant"],
            required_scenario=scenario,
            enable_phase_state_encoder=spec["phase_state_encoder"],
            **config,
        )
    complete_run(output, config, started)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario", choices=list_scenarios(), required=True)
    parser.add_argument("--seed", type=int, help="defaults to the source weight's seed")
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run_short_training(
        checkpoint=args.checkpoint,
        scenario=args.scenario,
        episodes=args.episodes,
        seed=args.seed,
        checkpoint_interval=args.checkpoint_interval,
        result_root=args.result_root,
        output=args.output,
    )


if __name__ == "__main__":
    main()
