from __future__ import annotations

import contextlib
import csv
import inspect
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from formal_runtime.env.scenario_registry import get_scenario_config
from formal_runtime.features.core import canonicalize_numpy_current_candidate
from formal_runtime.features.core import build_next_controlled_tls_topology_v107
from formal_runtime.models.core import StandaloneStateValueCritic
from formal_runtime.models.core import RelationFunctionalActor
from formal_runtime.training.core import atomic_torch_save
from formal_runtime.training.core import (
    V136_CONTEXT_DIM,
    V136_CONTEXT_FIELD_NAMES,
    V136_CONTEXT_VERSION,
    NativeTransitionContextBuilderV136,
)
from formal_runtime.training.phase import V162_CONTROL_MIN_GREEN_SECONDS
from formal_runtime.training.optimizer import OwnedRelationOptimizer
from formal_runtime.training.core import V169_VARIANTS, validate_variant_contract_v169
from formal_runtime.training.core import V169_RELATION_VARIANT
from experiments.ablations.effective_event import (
    VARIANT_NAME as EFFECTIVE_EVENT_ABLATION_VARIANT, training_overrides as effective_event_training_overrides,
    ordinary_step_runtime, audit_step_rollout,
)
from experiments.training.checkpoints import load_checkpoint, model_config
from formal_runtime.training import core as dispatch_safety
from scripts import core as episode

EXPERIMENT_GROUP = "relation_core_decomposition"
CONTRACT_VERSION = "relation_core_decomposition"
DIAGNOSTICS_PROFILE = "formal_lean_v1"
_CONTRACT_ONLY_ARGUMENTS = frozenset({
    "candidate_structure_variant", "policy_advantage_source",
    "selected_joint_action_value_loss_weight", "selected_candidate_advantage_loss_weight",
    "counterfactual_enabled",
})


def runtime_contract_defaults() -> Dict[str, Any]:
    return {
        "phase_execution": "exact_selected_target",
        "dispatch_policy": "sumo_native_transition",
        "learning_action_source": "guarded_executed_only",
        "return_semantics": "per_tls_actor_decision_event_smdp_gae",
        "static_duration_is_hard_min_green": False,
        "control_min_green_seconds": V162_CONTROL_MIN_GREEN_SECONDS,
        "fresh_init": True,
        "resume": False,
        "reward_changed": False,
        "action_space_changed": False,
        "ca_enabled": False,
        "cs_enabled": False,
        "memory_enabled": False,
        "network_enabled": False,
        "hold_enabled": False,
        "graph_enabled": False,
    }


def configure_cpu_runtime() -> Dict[str, int]:
    before = {
        "torch_num_threads_before": int(torch.get_num_threads()),
        "torch_num_interop_threads_before": int(torch.get_num_interop_threads()),
    }
    thread_count = int(os.environ.get("CSARL_TORCH_THREADS", "4"))
    interop_count = int(os.environ.get("CSARL_INTEROP_THREADS", "1"))
    if thread_count < 1 or interop_count < 1:
        raise ValueError("runtime thread counts must be positive")
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(interop_count)
    except RuntimeError:
        pass
    return {
        **before,
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
    }


class RelationBatchInjector:
    """Add the fixed road topology and native SUMO transition context."""

    def __init__(self, net_file: Path) -> None:
        self.net_file = net_file.resolve()
        self.native_builder = NativeTransitionContextBuilderV136()
        self.tls_ids: tuple[str, ...] = ()
        self.topology_hash: Optional[str] = None
        self.topology_diagnostics: Dict[str, Any] = {}
        self.outgoing_mask: Optional[torch.Tensor] = None
        self.incoming_mask: Optional[torch.Tensor] = None
        self.hop_count: Optional[torch.Tensor] = None

    def augment(self, observations, batch, tls_static_contexts):
        tls_ids = tuple(str(row["tls_id"]) for row in observations)
        if self.topology_hash is None:
            topology = build_next_controlled_tls_topology_v107(
                tls_ids=tls_ids, tls_static_contexts=tls_static_contexts,
                net_file=self.net_file,
            )
            self.tls_ids = tls_ids
            self.topology_hash = topology.topology_hash
            self.topology_diagnostics = dict(topology.diagnostics)
            self.outgoing_mask = topology.outgoing_mask.detach().cpu().bool()
            self.incoming_mask = topology.incoming_mask.detach().cpu().bool()
            self.hop_count = topology.hop_count.detach().cpu().long()
        elif self.tls_ids != tls_ids:
            raise RuntimeError("TLS order changed during training")
        if self.outgoing_mask is None or self.incoming_mask is None or self.hop_count is None:
            raise RuntimeError("topology was not initialized")

        augmented = dict(batch)
        augmented.update({
            "v107_outgoing_mask": self.outgoing_mask.numpy(),
            "v107_incoming_mask": self.incoming_mask.numpy(),
            "v107_hop_count": self.hop_count.numpy(),
            "v107_topology_hash": self.topology_hash,
            "v107_topology_diagnostics": dict(self.topology_diagnostics),
            "v107_tls_ids": list(tls_ids),
        })
        native = self.native_builder.build(
            observations=list(observations), batch=augmented,
            tls_static_contexts=tls_static_contexts,
        )
        augmented.update({
            "native_transition_context": native.context,
            "native_transition_context_valid_mask": native.valid_mask,
            "native_transition_context_version": V136_CONTEXT_VERSION,
            "native_transition_context_dim": V136_CONTEXT_DIM,
            "native_transition_context_field_names": list(V136_CONTEXT_FIELD_NAMES),
        })
        return augmented

    def contract(self) -> Dict[str, Any]:
        if self.topology_hash is None or self.outgoing_mask is None or self.incoming_mask is None:
            raise RuntimeError("topology was never built")
        diagnostics = dict(self.topology_diagnostics)
        diagnostics.update({
            "outgoing_active_edge_count": int(self.outgoing_mask.sum()),
            "incoming_active_edge_count": int(self.incoming_mask.sum()),
        })
        return {
            "tls_ids": list(self.tls_ids),
            "tls_count": len(self.tls_ids),
            "topology_hash": self.topology_hash,
            "outgoing_mask": self.outgoing_mask.to(torch.int8).tolist(),
            "incoming_mask": self.incoming_mask.to(torch.int8).tolist(),
            "diagnostics": diagnostics,
            "directed": True,
            "native_transition_context_version": V136_CONTEXT_VERSION,
            "native_transition_context_dim": V136_CONTEXT_DIM,
            "native_transition_context_field_names": list(V136_CONTEXT_FIELD_NAMES),
            "native_transition_context_summary": self.native_builder.summary(),
        }


class ScenarioRelationBatchInjector:
    """Route observation augmentation to an independent original injector per scene.

    Scene keys select simulator metadata only; they are never Actor inputs.
    """
    def __init__(self, net_files: Mapping[str, Path]) -> None:
        self.net_files = {str(key): Path(path).resolve() for key, path in net_files.items()}
        self.injectors: Dict[str, RelationBatchInjector] = {}
        self.active_key: Optional[str] = None

    def augment(self, observations, batch, tls_static_contexts, *, scenario_key: str):
        key = str(scenario_key)
        if key not in self.net_files:
            raise ValueError(f"unregistered simulator configuration: {key}")
        if key not in self.injectors:
            self.injectors[key] = RelationBatchInjector(self.net_files[key])
        self.active_key = key
        return self.injectors[key].augment(observations, batch, tls_static_contexts)

    def contract(self) -> Dict[str, Any]:
        if self.active_key is None:
            raise RuntimeError("no scenario observation has been collected")
        current = self.injectors[self.active_key].contract()
        return {
            **current,
            "active_scenario": self.active_key,
            "scenario_contracts": {key: item.contract() for key, item in self.injectors.items()},
        }


def batch_to_tensors(batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    candidate_mask = np.asarray(batch["cand_mask"], dtype=np.bool_)
    candidate_features, repair_count = canonicalize_numpy_current_candidate(
        batch["cand_feat"], candidate_mask,
        feature_names=batch.get("candidate_feature_names", []),
    )
    batch["inactive_current_candidate_tensor_repair_count"] = int(repair_count)
    tensors = {
        "state_feat": torch.from_numpy(np.asarray(batch["state_feat"], dtype=np.float32)).float(),
        "movement_tokens": torch.from_numpy(np.asarray(batch["movement_tokens"], dtype=np.float32)).float(),
        "movement_token_mask": torch.from_numpy(np.asarray(batch["movement_token_mask"], dtype=np.bool_)).bool(),
        "cand_feat": torch.from_numpy(candidate_features).float(),
        "cand_mask": torch.from_numpy(candidate_mask).bool(),
        "candidate_movement_mask": torch.from_numpy(np.asarray(batch["candidate_movement_mask"], dtype=np.bool_)).bool(),
        "candidate_movement_relation": torch.from_numpy(np.asarray(batch["candidate_movement_relation"], dtype=np.int64)).long(),
        "candidate_phase_ids": torch.from_numpy(np.asarray(batch["candidate_phase_ids"], dtype=np.int64)).long(),
        "v107_outgoing_mask": torch.from_numpy(np.asarray(batch["v107_outgoing_mask"], dtype=np.bool_)).bool(),
        "v107_incoming_mask": torch.from_numpy(np.asarray(batch["v107_incoming_mask"], dtype=np.bool_)).bool(),
        "v107_hop_count": torch.from_numpy(np.asarray(batch["v107_hop_count"], dtype=np.int64)).long(),
        "native_transition_context": torch.from_numpy(np.asarray(batch["native_transition_context"], dtype=np.float32)).float(),
        "native_transition_context_valid_mask": torch.from_numpy(np.asarray(batch["native_transition_context_valid_mask"], dtype=np.bool_)).bool(),
    }
    expected = (int(batch["N"]), int(batch["max_K"]), V136_CONTEXT_DIM)
    if tuple(tensors["native_transition_context"].shape) != expected:
        raise ValueError(f"native transition context shape must be {expected}")
    if not bool(torch.isfinite(tensors["native_transition_context"]).all()):
        raise ValueError("native transition context contains NaN/Inf")
    return tensors


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def _delta(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    return sum(float((current.detach() - old).abs().sum()) for old, current in zip(before, module.parameters()))


def _metric(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if row.get(name) not in (None, ""):
            return row[name]
    return ""


def _format(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{number:.{digits}f}" if math.isfinite(number) else "-"


@contextlib.contextmanager
def _progress_output(train_episodes: int, progress_csv: Path, runtime: Dict[str, Any]):
    original_train = episode._run_train_episode
    rows: list[Dict[str, Any]] = []
    episode_number = 0
    fields = [
        "episode", "scenario", "average_travel_time", "average_waiting_time",
        "average_queue_length", "throughput", "completion_rate", "episode_reward",
        "episode_wall_time_sec", "policy_gradient_step_count",
    ]
    progress_csv.parent.mkdir(parents=True, exist_ok=True)

    def train_wrapper(*args, **kwargs):
        nonlocal episode_number
        episode_number += 1
        result = original_train(*args, **kwargs)
        source = result[0]
        row = {
            "episode": episode_number,
            "scenario": source.get("scenario", ""),
            "average_travel_time": _metric(source, "average_travel_time", "libsignal_travel_time"),
            "average_waiting_time": _metric(source, "average_waiting_time", "completed_average_waiting_time"),
            "average_queue_length": _metric(source, "average_queue_length", "mean_queue_vehicle_count"),
            "throughput": _metric(source, "throughput", "throughput_vehicle_count"),
            "completion_rate": _metric(source, "completion_rate"),
            "episode_reward": _metric(source, "episode_reward", "reward_total", "total_reward"),
            "episode_wall_time_sec": _metric(source, "episode_wall_time_sec", "total_wall_time_sec"),
            "policy_gradient_step_count": int(getattr(runtime.get("actor_optimizer"), "policy_gradient_step_count", 0)),
        }
        with progress_csv.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        rows.append(row)
        print(
            f"[TRAIN {episode_number:03d}/{train_episodes:03d}] scenario={row['scenario']} "
            f"ATT={_format(row['average_travel_time'])} Wait={_format(row['average_waiting_time'])} "
            f"Queue={_format(row['average_queue_length'])} Throughput={_format(row['throughput'], 0)} "
            f"Completion={_format(row['completion_rate'], 4)} Time={_format(row['episode_wall_time_sec'], 1)}s",
            flush=True,
        )
        return result

    episode._run_train_episode = train_wrapper
    try:
        yield rows
    finally:
        episode._run_train_episode = original_train


def _flatten_phase_ids(rollout_buffer) -> torch.Tensor:
    rows = [torch.as_tensor(item["candidate_phase_ids"], dtype=torch.long) for item in rollout_buffer]
    if not rows:
        raise RuntimeError("Relation update requires a non-empty rollout")
    return torch.cat(rows, dim=0)


@contextlib.contextmanager
def _patch_actor_update(evidence: Dict[str, Any]):
    original_kwargs = episode._actor_kwargs_for_tensors
    original_update = episode._run_rollout_chunk_update
    original_clip = torch.nn.utils.clip_grad_norm_
    counters = {"generic_actor_clip_bypass_count": 0, "phase_id_update_context_count": 0}

    def actor_kwargs(actor, tensors, *, device):
        result = original_kwargs(actor, tensors, device=device)
        if not isinstance(actor, RelationFunctionalActor):
            return result
        result["native_transition_context"] = tensors["native_transition_context"].to(device)
        phase_ids = tensors.get("candidate_phase_ids", getattr(actor, "_update_candidate_phase_ids", None))
        if phase_ids is None:
            raise RuntimeError("Relation Actor lost candidate phase IDs")
        result["candidate_phase_ids"] = torch.as_tensor(phase_ids, dtype=torch.long, device=device)
        return result

    def update(*args, **kwargs):
        bound = inspect.signature(original_update).bind_partial(*args, **kwargs)
        values = dict(bound.arguments)
        values.update(values.pop("kwargs", {}) or {})
        actor = values.get("actor")
        if not isinstance(actor, RelationFunctionalActor):
            return original_update(*args, **kwargs)
        actor._update_candidate_phase_ids = _flatten_phase_ids(values["rollout_buffer"])
        counters["phase_id_update_context_count"] += 1
        try:
            if evidence.get("variant") == EFFECTIVE_EVENT_ABLATION_VARIANT:
                audit_step_rollout(episode, actor, values["rollout_buffer"], evidence)
            return original_update(*args, **kwargs)
        finally:
            del actor._update_candidate_phase_ids

    def clip(parameters, max_norm, *args, **kwargs):
        values = list(parameters)
        if values and all(hasattr(parameter, "_v169_owned_group") for parameter in values):
            counters["generic_actor_clip_bypass_count"] += 1
            norm = math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in values if p.grad is not None))
            return torch.tensor(norm, device=values[0].device, dtype=values[0].dtype)
        return original_clip(values, max_norm, *args, **kwargs)

    episode._actor_kwargs_for_tensors = actor_kwargs
    episode._run_rollout_chunk_update = update
    torch.nn.utils.clip_grad_norm_ = clip
    try:
        yield
    finally:
        episode._actor_kwargs_for_tensors = original_kwargs
        episode._run_rollout_chunk_update = original_update
        torch.nn.utils.clip_grad_norm_ = original_clip
        evidence.update(counters)


def _checkpoint_metadata(topology: Mapping[str, Any], metadata: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "checkpoint_stage": "relation_training",
        "contract_version": CONTRACT_VERSION,
        "candidate_structure_variant": V169_RELATION_VARIANT,
        "topology_hash": topology["topology_hash"],
        "scenario_topology_hashes": {key: value["topology_hash"] for key, value in topology.get("scenario_contracts", {}).items()},
        **dict(metadata),
    }


def run_training(
    *, variant: str, checkpoint_metadata: Optional[Mapping[str, Any]] = None,
    required_scenario: Optional[str] = None,
    enable_phase_state_encoder: bool = False, **kwargs: Any,
):
    name = str(variant).strip().lower()
    value = V169_VARIANTS.get(name)
    if value is None:
        raise ValueError(f"unsupported Relation variant: {variant!r}")
    validate_variant_contract_v169(value)
    is_effective_event_ablation = name == EFFECTIVE_EVENT_ABLATION_VARIANT
    event_ablation_overrides = effective_event_training_overrides() if is_effective_event_ablation else {}
    requirements = {
        "v129_foundation_variant": "policy_only_base",
        "episode_seed_mode": "fixed",
        "sumo_backend": "libsumo",
        "policy_update_mode": "ppo_clip",
    }
    for key, expected in requirements.items():
        if kwargs.get(key) != expected:
            raise ValueError(f"Relation training requires {key}={expected!r}")
    scenarios = [str(item) for item in list(kwargs.get("train_scenarios") or [])]
    if not scenarios:
        raise ValueError("at least one training scenario is required")
    if required_scenario is not None and scenarios != [required_scenario]:
        raise ValueError(f"expected training scenario {required_scenario!r}")

    evidence: Dict[str, Any] = {
        "cpu_runtime": configure_cpu_runtime(), "contract_version": CONTRACT_VERSION,
        "variant": name, "modes": value.modes,
        "effective_decision_event": bool(value.effective_decision_event),
        "event_ablation_overrides": dict(event_ablation_overrides),
        **runtime_contract_defaults(),
    }
    is_warm_start = bool(kwargs.get("warm_start_checkpoint"))
    evidence.update(resume=False, fresh_init=not is_warm_start, warm_start=is_warm_start)
    if is_effective_event_ablation:
        evidence.update(return_semantics="ordinary_step_gae", learning_action_source="actor_requested",
                        decision_eligibility_mode="off", effective_decision_event=False)
    metadata = {**dict(checkpoint_metadata or {}), **evidence}
    scenario_names = list(dict.fromkeys(scenarios + [str(item) for item in list(kwargs.get("eval_scenarios") or [])]))
    net_files: Dict[str, Path] = {}
    for scenario_name in scenario_names:
        scenario_config = get_scenario_config(scenario_name)
        sumocfg = Path(scenario_config["sumocfg"]).resolve()
        net_file, _ = episode._parse_sumocfg_bundle(sumocfg)
        if net_file is None:
            raise RuntimeError(f"scenario network file could not be resolved: {scenario_name}")
        net_files[str(sumocfg)] = net_file
    injector = ScenarioRelationBatchInjector(net_files)
    runtime: Dict[str, Any] = {}

    original_collect = episode.collect_multi_tls_observation_batch
    original_factory = episode._ensure_shared_models
    original_tensors = episode._batch_to_tensors
    original_save = episode.save_base_checkpoint
    original_warm = episode.load_m13_warm_start_state
    original_min_green = dispatch_safety.BASE_MIN_GREEN_SECONDS

    def collect(**collect_kwargs):
        observations, batch = original_collect(**collect_kwargs)
        latest = dict(getattr(collect_kwargs["env"], "_latest_observation_runtime", {}) or {})
        env_key = str(Path(collect_kwargs["env"].sumo_config).resolve())
        return observations, injector.augment(
            observations, batch, dict(latest.get("tls_static_contexts", {}) or {}),
            scenario_key=env_key,
        )

    def factory(**factory_kwargs):
        existing = tuple(factory_kwargs.get(key) for key in ("actor", "critic", "actor_optimizer", "critic_optimizer"))
        if all(item is not None for item in existing):
            # Warm-start adaptation supplies already-loaded Relation models.
            # Register them so the surrounding evidence/checkpoint path treats
            # continuation training like fresh relation training.
            if not runtime:
                register_models(*existing)
            return existing
        batch = factory_kwargs["batch"]
        if int(batch.get("Fm", 0)) != 8 or int(batch.get("Fp", 0)) != 1:
            raise ValueError("Relation training requires Core8/Fp1")
        if list(batch.get("candidate_feature_names", [])) != ["is_current_phase"]:
            raise ValueError("candidate schema must contain only is_current_phase")
        hidden_dim = int(factory_kwargs["hidden_dim"])
        critic_hidden_dim = int(factory_kwargs["critic_hidden_dim"])
        seed = int(factory_kwargs.get("model_init_seed") or 0)
        actor = RelationFunctionalActor(
            movement_token_dim=8, candidate_feature_dim=1, variant=name,
            hidden_dim=hidden_dim, module_seed=seed,
            enable_phase_state_encoder=enable_phase_state_encoder,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed * 1000 + 16604)
            critic = StandaloneStateValueCritic(
                state_dim=int(batch["Fs"]), movement_token_dim=8, candidate_feature_dim=1,
                hidden_dim=critic_hidden_dim, num_heads=max(1, min(4, critic_hidden_dim // 8)),
            )
        learning_rate = float(factory_kwargs["learning_rate"])
        actor_optimizer = OwnedRelationOptimizer(actor, learning_rate=learning_rate, max_grad_norm=1.0)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=learning_rate)
        register_models(actor, critic, actor_optimizer, critic_optimizer)
        return actor, critic, actor_optimizer, critic_optimizer

    def register_models(actor, critic, actor_optimizer, critic_optimizer):
        runtime.update(actor=actor, critic=critic, actor_optimizer=actor_optimizer,
                       actor_before=_snapshot(actor), critic_before=_snapshot(critic))
        metadata["model_config"] = model_config({"actor_state_dict": actor.state_dict(),
            "metadata": {"variant": actor.variant, "hidden_dim": actor.hidden_dim,
                         "bcj_variant": getattr(actor, "bcj_variant", "full"),
                         "aggregation_mode": getattr(actor, "aggregation_mode", "grouped_attention"),
                         "scoring_mode": getattr(actor, "scoring_mode", "current_relative")}})

    def warm_start(*, checkpoint, hidden_dim, critic_hidden_dim, learning_rate):
        loaded = load_checkpoint(Path(checkpoint), training=True, learning_rate=learning_rate)
        if loaded["actor"].hidden_dim != hidden_dim or loaded["critic"].hidden_dim != critic_hidden_dim:
            raise ValueError("warm-start model dimensions differ from the training configuration")
        if loaded["model_config"]["variant"] != name:
            raise ValueError("warm-start model variant differs from the training configuration")
        return tuple(loaded[key] for key in
                     ("actor", "critic", "actor_optimizer", "critic_optimizer", "reference_dims"))

    def save_checkpoint(*args, **save_kwargs):
        supplied = dict(save_kwargs.pop("metadata", {}) or {})
        supplied.update(_checkpoint_metadata(injector.contract(), metadata))
        return original_save(*args, metadata=supplied, **save_kwargs)

    progress_csv = Path(str(kwargs.pop("v129_progress_csv")))
    diagnostics_profile = str(kwargs.pop("v129_diagnostics_profile", DIAGNOSTICS_PROFILE))
    if diagnostics_profile != DIAGNOSTICS_PROFILE:
        raise ValueError(f"unsupported diagnostics profile: {diagnostics_profile}")
    kwargs.pop("v129_foundation_variant", None)
    forwarded = {key: value for key, value in kwargs.items() if key not in _CONTRACT_ONLY_ARGUMENTS}
    forwarded.update(
        candidate_dynamics_aux_loss_weight=0.0,
        runtime_candidate_structure_variant=event_ablation_overrides.get(
            "runtime_candidate_structure_variant", V169_RELATION_VARIANT),
        checkpoint_stage="relation_training",
    )

    if is_effective_event_ablation:
        forwarded.update({key: val for key, val in event_ablation_overrides.items()
                          if key in {"decision_eligibility_mode", "enable_decision_eligibility_mask", "learning_action_source"}})

    try:
        episode.collect_multi_tls_observation_batch = collect
        episode._ensure_shared_models = factory
        episode._batch_to_tensors = batch_to_tensors
        episode.save_base_checkpoint = save_checkpoint
        episode.load_m13_warm_start_state = warm_start
        dispatch_safety.BASE_MIN_GREEN_SECONDS = V162_CONTROL_MIN_GREEN_SECONDS
        with (ordinary_step_runtime(episode, evidence) if is_effective_event_ablation else contextlib.nullcontext()), _patch_actor_update(evidence), _progress_output(
            int(kwargs.get("train_episodes", 0) or 0), progress_csv, runtime
        ) as progress_rows:
            result = episode.run_training(**forwarded)
    finally:
        episode.collect_multi_tls_observation_batch = original_collect
        episode._ensure_shared_models = original_factory
        episode._batch_to_tensors = original_tensors
        episode.save_base_checkpoint = original_save
        episode.load_m13_warm_start_state = original_warm
        dispatch_safety.BASE_MIN_GREEN_SECONDS = original_min_green

    actor, critic, optimizer = runtime.get("actor"), runtime.get("critic"), runtime.get("actor_optimizer")
    if not isinstance(actor, RelationFunctionalActor) or not isinstance(critic, StandaloneStateValueCritic):
        raise RuntimeError("Relation models were not constructed")
    if not isinstance(optimizer, OwnedRelationOptimizer):
        raise RuntimeError("Relation optimizer was not constructed")
    topology = injector.contract()
    result.update(
        relation_topology_contract=topology,
        relation_progress_csv=str(progress_csv),
        relation_progress_rows=list(progress_rows),
        relation_parameter_deltas={
            "actor": _delta(runtime["actor_before"], actor),
            "critic": _delta(runtime["critic_before"], critic),
        },
    )
    evidence.update(
        actor_parameter_count=sum(parameter.numel() for parameter in actor.parameters()),
        critic_parameter_count=sum(parameter.numel() for parameter in critic.parameters()),
        actor_runtime=actor.runtime_diagnostics(),
        optimizer_state_element_counts=optimizer.state_element_counts(),
        optimizer_policy_gradient_step_count=optimizer.policy_gradient_step_count,
    )
    result["relation_evidence"] = evidence

    for key in ("checkpoint",):
        path = kwargs.get(key)
        if path and Path(str(path)).is_file():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                payload["metadata"] = {
                    **dict(payload.get("metadata", {}) or {}),
                    **_checkpoint_metadata(topology, metadata),
                }
                atomic_torch_save(Path(str(path)), payload)
    return result


__all__ = ["EXPERIMENT_GROUP", "CONTRACT_VERSION", "V169_VARIANTS", "run_training"]
