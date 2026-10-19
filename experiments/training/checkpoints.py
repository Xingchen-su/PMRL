"""Restore the exact model and optimizer structure recorded by a checkpoint."""

from __future__ import annotations

from pathlib import Path
import re
import torch

from formal_runtime.models.core import (
    RelationFunctionalActor,
    StandaloneStateValueCritic,
)
from formal_runtime.training.optimizer import OwnedRelationOptimizer
from experiments.ablations.joint_query import IndependentQueryActor
from experiments.ablations.role_fusion import configure_actor


def checkpoint_seed(path: Path, metadata: dict) -> int:
    for key in ("seed", "model_init_seed"):
        if metadata.get(key) is not None:
            return int(metadata[key])
    match = re.search(r"seed_?(\d+)", str(path))
    if match:
        return int(match.group(1))
    raise ValueError("checkpoint has no model seed metadata or seed in its path")


def model_config(payload: dict) -> dict:
    metadata = dict(payload.get("metadata", {}))
    state = payload["actor_state_dict"]
    saved = dict(metadata.get("model_config", {}) or {})
    hidden = int(
        metadata.get("hidden_dim")
        or state["execution_context_encoder.0.weight"].shape[0]
    )
    query = state.get("ra.rd.query_seed.0.weight")
    config = {
        "variant": metadata.get("variant", "full"),
        "hidden_dim": hidden,
        "phase_state_encoder": "phase_state_gate_raw" in state,
        "joint_query_ablation": metadata.get("experiment_variant") == "wo_joint_query"
        or (query is not None and query.shape[1] == hidden + 1),
        "role_fusion": metadata.get("bcj_variant", "full"),
        "aggregation": metadata.get("aggregation_mode", "grouped_attention"),
        "scoring": metadata.get("scoring_mode", "current_relative"),
    }
    if "ra.rd.bcj_projection.weight" in state:
        config["role_fusion"] = "concat_linear"
    elif (
        "ra.rd.movement_encoder.network.0.weight" in state
        and "ra.rs.relation_embedding.weight" not in state
    ):
        config["role_fusion"] = "no_role_embedding"
    if "ra.rd.global_fusion.0.weight" in state:
        config["aggregation"] = "ungrouped_attention"
    elif (
        "ra.rd.value_projection.weight" in state
        and "ra.rd.key_projection.weight" not in state
    ):
        config["aggregation"] = "grouped_uniform"
    config.update(saved)
    if bool(config["phase_state_encoder"]) != ("phase_state_gate_raw" in state):
        raise ValueError(
            "checkpoint metadata disagrees with its phase-state parameters"
        )
    return config


def load_checkpoint(
    path: Path, *, training: bool = False, learning_rate: float | None = None
) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = dict(payload.get("metadata", {}))
    dims = dict(payload["reference_dims"])
    if int(dims["Fm"]) != 8 or int(dims["Fp"]) != 1:
        raise ValueError("this project requires the Core8/Fp1 checkpoint schema")
    config = model_config(payload)
    ctor = (
        IndependentQueryActor
        if config["joint_query_ablation"]
        else RelationFunctionalActor
    )
    actor = ctor(
        movement_token_dim=8,
        candidate_feature_dim=1,
        variant=config["variant"],
        hidden_dim=int(config["hidden_dim"]),
        module_seed=int(metadata.get("model_init_seed", 0)),
        enable_phase_state_encoder=bool(config["phase_state_encoder"]),
    )
    if (config["role_fusion"], config["aggregation"], config["scoring"]) != (
        "full",
        "grouped_attention",
        "current_relative",
    ):
        configure_actor(
            actor,
            config["role_fusion"],
            aggregation_mode=config["aggregation"],
            scoring_mode=config["scoring"],
        )
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    result = dict(
        actor=actor,
        reference_dims=dims,
        metadata=metadata,
        model_config=config,
        checkpoint=path,
    )
    if training:
        critic_hidden = int(metadata.get("critic_hidden_dim", 128))
        critic = StandaloneStateValueCritic(
            state_dim=int(dims["Fs"]),
            movement_token_dim=8,
            candidate_feature_dim=1,
            hidden_dim=critic_hidden,
            num_heads=max(1, min(4, critic_hidden // 8)),
        )
        critic.load_state_dict(payload["critic_state_dict"], strict=True)
        rate = float(
            learning_rate
            if learning_rate is not None
            else metadata.get("learning_rate", 0.001)
        )
        actor_optimizer = OwnedRelationOptimizer(
            actor, learning_rate=rate, max_grad_norm=1.0
        )
        actor_optimizer.load_state_dict(payload["actor_optimizer_state_dict"])
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=rate)
        critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
        for optimizer in (actor_optimizer, critic_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = rate
        result.update(
            critic=critic,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
        )
    return result
