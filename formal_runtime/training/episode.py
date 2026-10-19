from __future__ import annotations
"""Merged training implementation: readable source sections."""

# ===== original module: episode_helpers.py =====
import csv
from importlib import import_module
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from formal_runtime.training.core import atomic_torch_save
from formal_runtime.features.core import (
    QKV8_CANDIDATE_FEATURE_NAMES,
    QKV8_CANDIDATE_V2_1_FEATURE_NAMES,
    QKV8_CANDIDATE_V2_2_FEATURE_NAMES,
    MASK_ONLY_PHASE_RELATION_FEATURE_NAMES,
)
from formal_runtime.features.core import (
    ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES,
    QKV8_MOVEMENT_TOKEN_FIELD_NAMES,
    QKV8_MOVEMENT_TOKEN_V2_1_FIELD_NAMES,
    QKV8_MOVEMENT_TOKEN_V2_2_FIELD_NAMES,
    UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_FIELD_NAMES,
    UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_FIELD_NAMES,
)
from formal_runtime.features.core import (
    build_all_candidate_downstream_movement_masks,
)
from formal_runtime.features.core import PhaseConditionedAttentionScorer
from formal_runtime.models.core import (
    COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES,
    COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION,
)
from formal_runtime.training.core import set_global_determinism
from formal_runtime.env.phase_dispatch import TRANSITION_MISMATCH
from formal_runtime.features.core import (
    collect_multi_tls_observation_batch,
    compute_local_wait_norm,
)
from formal_runtime.diagnostics.core import (
    audit_phase_execution_switch,
    summarize_phase_execution_audits,
)
from formal_runtime.env.scenario_registry import (
    HANGZHOU_4X4_SCENARIO,
    INGOLSTADT21_SCENARIO,
)

UNAVAILABLE = "unavailable"
QKV8_INTERNAL_DEBUG_VALUE_KEYS = (
    "candidate_index",
    "phase_id",
    "served_movement_indices",
    "served_queue_raw",
    "served_wait_raw",
    "unserved_queue_raw",
    "unserved_wait_raw",
    "total_queue_raw",
    "total_wait_raw",
    "green_reference",
    "candidate_pressure_score",
    "candidate_unserved_pressure_score",
    "current_pressure_score",
    "current_unserved_pressure_score",
    "release_pressure_delta",
    "unserved_reduction_delta",
    "movement_pressure_scores",
    "top_pressure_movement_index",
    "candidate_top_pressure_score",
    "candidate_top_pressure_max",
    "served_top_pressure_movement",
    "served_movement_count_norm",
    "served_incoming_group_count_norm",
    "served_outgoing_group_count_norm",
    "downstream_values",
    "served_downstream_values",
    "served_movement_pressure_scores",
    "downstream_weight_sum",
    "downstream_weighted_risk_sum",
    "downstream_risk_score_raw",
)
QKV8_INTERNAL_DEBUG_LIST_KEYS = frozenset(
    {
        "served_movement_indices",
        "movement_pressure_scores",
        "downstream_values",
        "served_downstream_values",
        "served_movement_pressure_scores",
    }
)
QKV8_INTERNAL_DEBUG_TRACE_FIELDS = tuple(
    f"debug_{name}_json" if name in QKV8_INTERNAL_DEBUG_LIST_KEYS else f"debug_{name}"
    for name in QKV8_INTERNAL_DEBUG_VALUE_KEYS
)
DEFAULT_M12_TRAIN_SCENARIOS = [INGOLSTADT21_SCENARIO, HANGZHOU_4X4_SCENARIO]
DEFAULT_M12_EVAL_SCENARIOS = list(DEFAULT_M12_TRAIN_SCENARIOS)


def _shape(x): return str(list(x.shape))

def _masked_mean(v,m,dim):
    fm=m.to(v.device,dtype=v.dtype)
    while fm.dim()<v.dim(): fm=fm.unsqueeze(-1)
    return (v*fm).sum(dim=dim)/fm.sum(dim=dim).clamp_min(1.0)

class CentralizedCriticPrototype(nn.Module):
    def __init__(self, *, state_dim:int, movement_token_dim:int, candidate_feature_dim:int, hidden_dim:int=64)->None:
        super().__init__(); self.hidden_dim=int(hidden_dim)
        if self.hidden_dim <= 0: raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        self.state_encoder=nn.Sequential(nn.Linear(int(state_dim),self.hidden_dim),nn.ReLU())
        self.movement_encoder=nn.Sequential(nn.Linear(int(movement_token_dim),self.hidden_dim),nn.ReLU())
        self.candidate_encoder=nn.Sequential(nn.Linear(int(candidate_feature_dim),self.hidden_dim),nn.ReLU())
        self.local_fusion=nn.Sequential(nn.Linear(3*self.hidden_dim,self.hidden_dim),nn.ReLU())
        self.value_head=nn.Sequential(nn.Linear(2*self.hidden_dim,self.hidden_dim),nn.ReLU(),nn.Linear(self.hidden_dim,1))
    def forward(self, *, state_feat, movement_tokens, movement_token_mask, cand_feat, cand_mask, agent_mask=None)->dict[str,Any]:
        if state_feat.dim()!=2: raise ValueError(f"state_feat must have shape [N, Fs], got {tuple(state_feat.shape)}.")
        if movement_tokens.dim()!=3: raise ValueError(f"movement_tokens must have shape [N, T, Fm], got {tuple(movement_tokens.shape)}.")
        if cand_feat.dim()!=3: raise ValueError(f"cand_feat must have shape [N, K, Fp], got {tuple(cand_feat.shape)}.")
        N=int(state_feat.shape[0]); tm=movement_token_mask.to(state_feat.device,dtype=torch.bool); cm=cand_mask.to(state_feat.device,dtype=torch.bool)
        if tm.shape!=movement_tokens.shape[:2]: raise ValueError("movement_token_mask must have shape [N, T].")
        if cm.shape!=cand_feat.shape[:2]: raise ValueError("cand_mask must have shape [N, K].")
        if movement_tokens.shape[0]!=N or cand_feat.shape[0]!=N: raise ValueError("state_feat, movement_tokens, and cand_feat must share N.")
        am=torch.ones(N,dtype=torch.bool,device=state_feat.device) if agent_mask is None else agent_mask.to(state_feat.device,dtype=torch.bool).reshape(-1)
        if am.shape!=(N,): raise ValueError(f"agent_mask must have shape [N], got {tuple(am.shape)}.")
        se=self.state_encoder(state_feat.float()); me=self.movement_encoder(_masked_mean(movement_tokens.float(),tm,1)); ce=self.candidate_encoder(_masked_mean(cand_feat.float(),cm,1))
        emb=self.local_fusion(torch.cat([se,me,ce],dim=-1)); glob=_masked_mean(emb,am,0); vals=self.value_head(torch.cat([emb,glob.unsqueeze(0).expand(N,-1)],dim=-1)).squeeze(-1).masked_fill(~am,-1e9)
        return {"values":vals,"agent_embedding":emb,"global_context":glob,"diagnostics":{"critic_uses_global_context":True,"agent_embedding_shape":_shape(emb),"global_context_shape":_shape(glob),"critic_value_shape":_shape(vals),"agent_mask_true_count":int(am.sum().item())}}

def _safe_int(value, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)

def build_trace_rows(
    *,
    scenario: str,
    observations: list[dict[str, Any]],
    next_by_tls: dict[str, dict[str, Any]],
    dispatch_rows: list[dict[str, Any]],
    action_idx: np.ndarray,
    phase_id: np.ndarray,
    rewards: np.ndarray,
    advantages: np.ndarray,
    selected_logprob: np.ndarray,
    entropy: np.ndarray,
    wait_before_by_tls: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    for index, observation in enumerate(observations):
        tls_id = str(observation["tls_id"])
        next_observation = next_by_tls.get(tls_id)
        local_wait_before = float(wait_before_by_tls.get(tls_id, math.nan))
        local_wait_after = compute_local_wait_norm(next_observation) if next_observation is not None else math.nan
        selected_idx = int(action_idx[index])
        selected_phase_id = int(phase_id[index])
        cand_mask = np.asarray(observation.get("cand_mask", []), dtype=np.bool_)
        candidate_phase_ids = np.asarray(observation.get("candidate_phase_ids", []), dtype=np.int32)
        selected_action_valid = bool(0 <= selected_idx < cand_mask.shape[0] and cand_mask[selected_idx])
        mapped_phase_id = int(candidate_phase_ids[selected_idx]) if 0 <= selected_idx < candidate_phase_ids.shape[0] else -1
        dispatch_row = dict(dispatch_rows[index]) if index < len(dispatch_rows) else {}
        requested_phase_id = _safe_int(
            dispatch_row.get("requested_phase_id", selected_phase_id),
            default=selected_phase_id,
        )
        target_phase_id = _safe_int(
            dispatch_row.get(
                "effective_phase_id",
                dispatch_row.get("selected_phase_id", selected_phase_id),
            ),
            default=selected_phase_id,
        )
        transition_guard_applied = bool(dispatch_row.get("transition_guard_applied", False))
        transition_guard_missing = (
            str(dispatch_row.get("safety_action", ""))
            == "transition_phase_missing_switch_allowed"
        )
        phase_execution_audit = audit_phase_execution_switch(
            current_phase_id=int(observation.get("current_phase_id", -1)),
            target_phase_id=target_phase_id,
            phase_states_by_id=observation.get("phase_states_by_id", {}),
        )
        rows.append(
            {
                "scenario": str(scenario),
                "decision_step": 0,
                "tls_index": int(index),
                "tls_id": tls_id,
                "action_idx": selected_idx,
                "selected_phase_id": selected_phase_id,
                "requested_phase_id": requested_phase_id,
                "effective_phase_id": target_phase_id,
                "transition_guard_applied": bool(transition_guard_applied),
                "transition_guard_missing": bool(transition_guard_missing),
                "transition_phase_id": dispatch_row.get("transition_phase_id", ""),
                "safety_action": dispatch_row.get("safety_action", ""),
                "dispatch_success": bool(dispatch_row.get("dispatch_success", False)),
                "mapping_success": bool(dispatch_row.get("mapping_success", False)),
                "selected_action_valid": bool(selected_action_valid),
                "phase_mapping_aligned": bool(mapped_phase_id == selected_phase_id),
                "next_observation_valid": bool(next_observation is not None),
                "local_wait_before_norm": round(local_wait_before, 6) if math.isfinite(local_wait_before) else "nan",
                "local_wait_after_norm": round(local_wait_after, 6) if math.isfinite(local_wait_after) else "nan",
                "reward": round(float(rewards[index]), 6) if math.isfinite(float(rewards[index])) else "nan",
                "advantage": round(float(advantages[index]), 6) if math.isfinite(float(advantages[index])) else "nan",
                "selected_logprob": round(float(selected_logprob[index]), 8),
                "entropy": round(float(entropy[index]), 8),
                "current_phase_id": int(phase_execution_audit["current_phase_id"]),
                "target_phase_id": int(phase_execution_audit["target_phase_id"]),
                "direct_green_switch": bool(phase_execution_audit["direct_green_switch"]),
                "transition_phase_available": bool(
                    phase_execution_audit["transition_phase_available"]
                ),
                "transition_phase_available_but_skipped": bool(
                    phase_execution_audit["transition_phase_available_but_skipped"]
                ),
                "transition_phase_missing": bool(
                    phase_execution_audit["transition_phase_missing"]
                ),
                "mismatch_type": dispatch_row.get("mismatch_type", ""),
            }
        )
    return rows

def summarize_trace_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    transition_count = len(rows)
    transition_mismatch_count = 0
    non_transition_mismatch_count = 0
    for row in rows:
        mismatch_items = [item for item in str(row.get("mismatch_type", "")).split("|") if item]
        if TRANSITION_MISMATCH in mismatch_items:
            transition_mismatch_count += 1
        non_transition_mismatch_count += sum(1 for item in mismatch_items if item != TRANSITION_MISMATCH)
    phase_execution_counts = summarize_phase_execution_audits(rows)
    return {
        "transition_count": int(transition_count),
        "selected_action_valid_count": sum(1 for row in rows if bool(row.get("selected_action_valid", False))),
        "phase_mapping_aligned_count": sum(1 for row in rows if bool(row.get("phase_mapping_aligned", False))),
        "dispatch_success_count": sum(1 for row in rows if bool(row.get("dispatch_success", False))),
        "next_observation_valid_count": sum(1 for row in rows if bool(row.get("next_observation_valid", False))),
        "transition_guard_applied_count": sum(1 for row in rows if bool(row.get("transition_guard_applied", False))),
        "transition_guard_missing_count": sum(1 for row in rows if bool(row.get("transition_guard_missing", False))),
        "transition_phase_observation_mismatch_count": int(transition_mismatch_count),
        "non_transition_dispatch_mismatch_count": int(non_transition_mismatch_count),
        **phase_execution_counts,
    }

def _ensure_shared_models(
    *,
    batch: dict[str, Any],
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    hidden_dim: int,
    critic_hidden_dim: int,
    learning_rate: float,
    critic_context_mode: str | None = None,
    model_init_seed: int | None = None,
    optimizer_init_seed: int | None = None,
    deterministic_algorithms: bool = False,
):
    if actor is not None and critic is not None and actor_optimizer is not None and critic_optimizer is not None:
        return actor, critic, actor_optimizer, critic_optimizer
    if model_init_seed is not None:
        set_global_determinism(
            int(model_init_seed),
            deterministic_algorithms=bool(deterministic_algorithms),
        )
    actor = PhaseConditionedAttentionScorer(
        movement_token_dim=int(batch["Fm"]),
        phase_feature_dim=int(batch["Fp"]),
        hidden_dim=int(hidden_dim),
        candidate_movement_context_dim=int(batch.get("Fc", 0) or 0),
        use_candidate_movement_context=bool(int(batch.get("Fc", 0) or 0) > 0),
    )
    critic = CentralizedCriticPrototype(
        state_dim=int(batch["Fs"]),
        movement_token_dim=int(batch["Fm"]),
        candidate_feature_dim=int(batch["Fp"]),
        hidden_dim=int(critic_hidden_dim),
    )
    if optimizer_init_seed is not None:
        set_global_determinism(
            int(optimizer_init_seed),
            deterministic_algorithms=bool(deterministic_algorithms),
        )
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=float(learning_rate))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=float(learning_rate))
    return actor, critic, actor_optimizer, critic_optimizer

def _ensure_reference_dims(batch: dict[str, Any], reference_dims: dict[str, Any] | None) -> dict[str, Any]:
    current = {key: int(batch[key]) for key in ("Fs", "Fm", "Fp")}
    if int(batch.get("Fc", 0) or 0) > 0:
        current["Fc"] = int(batch.get("Fc", 0))
    candidate_feature_names = [
        str(value) for value in list(batch.get("candidate_feature_names", []) or [])
    ]
    if candidate_feature_names:
        current["candidate_feature_names"] = candidate_feature_names
    if reference_dims is None:
        return current
    for optional_key in ("Fc",):
        if optional_key not in reference_dims and optional_key in current:
            reference_dims[optional_key] = int(current[optional_key])
        elif optional_key in reference_dims and optional_key not in current:
            current[optional_key] = 0
    mismatches = [
        key
        for key in ("Fs", "Fm", "Fp", "Fc")
        if key in reference_dims or key in current
        if int(reference_dims.get(key, 0)) != int(current.get(key, 0))
    ]
    if mismatches:
        detail = ", ".join(f"{key}: expected {reference_dims[key]}, got {current[key]}" for key in mismatches)
        raise ValueError(f"M12 shared actor/critic requires fixed dims across scenarios; {detail}.")
    if candidate_feature_names:
        reference_feature_names = [
            str(value) for value in list(reference_dims.get("candidate_feature_names", []) or [])
        ]
        if not reference_feature_names:
            reference_dims["candidate_feature_names"] = candidate_feature_names
        elif reference_feature_names != candidate_feature_names:
            raise ValueError(
                "M12 shared actor/critic requires fixed candidate feature schema across scenarios."
            )
    return reference_dims

def _batch_to_tensors(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    tensors = {
        "state_feat": torch.from_numpy(np.asarray(batch["state_feat"], dtype=np.float32)).float(),
        "movement_tokens": torch.from_numpy(np.asarray(batch["movement_tokens"], dtype=np.float32)).float(),
        "movement_token_mask": torch.from_numpy(np.asarray(batch["movement_token_mask"], dtype=np.bool_)).bool(),
        "cand_feat": torch.from_numpy(np.asarray(batch["cand_feat"], dtype=np.float32)).float(),
        "cand_mask": torch.from_numpy(np.asarray(batch["cand_mask"], dtype=np.bool_)).bool(),
        "candidate_movement_mask": torch.from_numpy(np.asarray(batch["candidate_movement_mask"], dtype=np.bool_)).bool(),
        "candidate_movement_relation": torch.from_numpy(
            np.asarray(batch["candidate_movement_relation"], dtype=np.int64)
        ).long(),
        "candidate_phase_ids": torch.from_numpy(np.asarray(batch["candidate_phase_ids"], dtype=np.int64)).long(),
    }
    if batch.get("candidate_movement_context") is not None:
        tensors["candidate_movement_context"] = torch.from_numpy(
            np.asarray(batch["candidate_movement_context"], dtype=np.float32)
        ).float()
    if batch.get("movement_receiving_lane_ids") is not None and batch.get("movement_lane_ids") is not None:
        tensors["candidate_downstream_movement_mask"] = build_all_candidate_downstream_movement_masks(
            candidate_movement_mask=tensors["candidate_movement_mask"],
            movement_receiving_lane_ids=batch["movement_receiving_lane_ids"],
            all_movement_lane_ids=batch["movement_lane_ids"],
        )
    return tensors

def _policy_diagnostics(*, logits: torch.Tensor, cand_mask: torch.Tensor, action_idx: torch.Tensor):
    mask = cand_mask.to(device=logits.device, dtype=torch.bool)
    masked_logits = logits.masked_fill(~mask, -1.0e9)
    log_probs = torch.log_softmax(masked_logits, dim=1)
    probs = torch.softmax(masked_logits, dim=1)
    selected_logprob = log_probs.gather(1, action_idx[:, None]).squeeze(1)
    entropy = -(probs * log_probs).masked_fill(~mask, 0.0).sum(dim=1)
    return selected_logprob.detach().cpu().numpy(), entropy.detach().cpu().numpy()

def load_m13_resume_state(*, checkpoint: str, resume: bool, hidden_dim: int, critic_hidden_dim: int, learning_rate: float, expected_start_step: int):
    if not resume:
        return None, None, None, None, None
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Resume requested but checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = dict(payload.get("metadata", {}))
    reference_dims = dict(payload.get("reference_dims", {}))
    if int(metadata.get("next_train_step", expected_start_step)) != int(expected_start_step):
        raise ValueError(
            f"Resume step mismatch: metrics imply start_step={expected_start_step}, checkpoint expects next_train_step={metadata.get('next_train_step')}."
        )
    saved_hidden = int(metadata.get("hidden_dim", hidden_dim))
    saved_critic_hidden = int(metadata.get("critic_hidden_dim", critic_hidden_dim))
    if saved_hidden != int(hidden_dim) or saved_critic_hidden != int(critic_hidden_dim):
        raise ValueError(
            f"Resume hidden dims mismatch: checkpoint has hidden_dim={saved_hidden}, critic_hidden_dim={saved_critic_hidden}; "
            f"requested hidden_dim={hidden_dim}, critic_hidden_dim={critic_hidden_dim}."
        )
    actor = PhaseConditionedAttentionScorer(
        movement_token_dim=int(reference_dims["Fm"]),
        phase_feature_dim=int(reference_dims["Fp"]),
        hidden_dim=saved_hidden,
        candidate_movement_context_dim=int(reference_dims.get("Fc", 0) or 0),
        use_candidate_movement_context=bool(int(reference_dims.get("Fc", 0) or 0) > 0),
    )
    critic = CentralizedCriticPrototype(
        state_dim=int(reference_dims["Fs"]),
        movement_token_dim=int(reference_dims["Fm"]),
        candidate_feature_dim=int(reference_dims["Fp"]),
        hidden_dim=saved_critic_hidden,
    )
    actor_state_dict = dict(payload.get("actor_state_dict", {}))
    critic_state_dict = dict(payload.get("critic_state_dict", {}))
    actor.load_state_dict(_normalize_phase_attention_actor_state_dict(actor_state_dict))
    critic.load_state_dict(_normalize_centralized_critic_state_dict(critic_state_dict))
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=float(learning_rate))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=float(learning_rate))
    actor_optimizer.load_state_dict(
        _normalize_optimizer_state_dict(
            payload.get("actor_optimizer_state_dict", {}),
            saved_model_state_dict=actor_state_dict,
            target_model_state_dict=actor.state_dict(),
            key_normalizer=_phase_attention_checkpoint_key,
        )
    )
    critic_optimizer.load_state_dict(
        _normalize_optimizer_state_dict(
            payload.get("critic_optimizer_state_dict", {}),
            saved_model_state_dict=critic_state_dict,
            target_model_state_dict=critic.state_dict(),
            key_normalizer=_centralized_critic_checkpoint_key,
        )
    )
    return actor, critic, actor_optimizer, critic_optimizer, reference_dims

def _reset_optimizer_lr(optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def load_m13_warm_start_state(*, checkpoint: str, hidden_dim: int, critic_hidden_dim: int, learning_rate: float):
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = dict(payload.get("metadata", {}))
    if metadata.get("stage") == "M18":
        _load_m18_warm_start_state = getattr(
            import_module("scripts.train_attention_ctde"),
            "_load_m18_warm_start_state",
        )

        return _load_m18_warm_start_state(
            checkpoint=str(path),
            hidden_dim=hidden_dim,
            critic_hidden_dim=critic_hidden_dim,
            learning_rate=learning_rate,
        )
    reference_dims = dict(payload.get("reference_dims", {}))
    saved_hidden = int(metadata.get("hidden_dim", hidden_dim))
    saved_critic_hidden = int(metadata.get("critic_hidden_dim", critic_hidden_dim))
    if saved_hidden != int(hidden_dim) or saved_critic_hidden != int(critic_hidden_dim):
        raise ValueError(
            f"Warm-start hidden dims mismatch: checkpoint has hidden_dim={saved_hidden}, "
            f"critic_hidden_dim={saved_critic_hidden}; requested hidden_dim={hidden_dim}, "
            f"critic_hidden_dim={critic_hidden_dim}."
        )
    actor = PhaseConditionedAttentionScorer(
        movement_token_dim=int(reference_dims["Fm"]),
        phase_feature_dim=int(reference_dims["Fp"]),
        hidden_dim=saved_hidden,
        candidate_movement_context_dim=int(reference_dims.get("Fc", 0) or 0),
        use_candidate_movement_context=bool(int(reference_dims.get("Fc", 0) or 0) > 0),
    )
    critic = CentralizedCriticPrototype(
        state_dim=int(reference_dims["Fs"]),
        movement_token_dim=int(reference_dims["Fm"]),
        candidate_feature_dim=int(reference_dims["Fp"]),
        hidden_dim=saved_critic_hidden,
    )
    actor_state_dict = dict(payload.get("actor_state_dict", {}))
    critic_state_dict = dict(payload.get("critic_state_dict", {}))
    actor.load_state_dict(_normalize_phase_attention_actor_state_dict(actor_state_dict))
    critic.load_state_dict(_normalize_centralized_critic_state_dict(critic_state_dict))
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=float(learning_rate))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=float(learning_rate))
    actor_optimizer.load_state_dict(
        _normalize_optimizer_state_dict(
            payload.get("actor_optimizer_state_dict", {}),
            saved_model_state_dict=actor_state_dict,
            target_model_state_dict=actor.state_dict(),
            key_normalizer=_phase_attention_checkpoint_key,
        )
    )
    critic_optimizer.load_state_dict(
        _normalize_optimizer_state_dict(
            payload.get("critic_optimizer_state_dict", {}),
            saved_model_state_dict=critic_state_dict,
            target_model_state_dict=critic.state_dict(),
            key_normalizer=_centralized_critic_checkpoint_key,
        )
    )
    _reset_optimizer_lr(actor_optimizer, float(learning_rate))
    _reset_optimizer_lr(critic_optimizer, float(learning_rate))
    return actor, critic, actor_optimizer, critic_optimizer, reference_dims


def _phase_attention_checkpoint_key(key: str) -> str | None:
    prefix_map = {
        "movement_key.": "movement_encoder.encoder.",
        "candidate_query.": "phase_encoder.encoder.",
        "logit_head.": "score_head.",
    }
    if key.startswith("movement_value."):
        return None
    for old_prefix, new_prefix in prefix_map.items():
        if key.startswith(old_prefix):
            return new_prefix + key[len(old_prefix):]
    return key

def _centralized_critic_checkpoint_key(key: str) -> str | None:
    if key.startswith("central_encoder."):
        return None
    return key

def _normalize_phase_attention_actor_state_dict(state_dict: Any) -> dict[str, Any]:
    raw = dict(state_dict or {})
    if "movement_encoder.encoder.0.weight" in raw or "movement_key.0.weight" not in raw:
        return raw
    normalized = {}
    for key, value in raw.items():
        target_key = _phase_attention_checkpoint_key(str(key))
        if target_key is not None:
            normalized[target_key] = value
    return normalized

def _normalize_centralized_critic_state_dict(state_dict: Any) -> dict[str, Any]:
    raw = dict(state_dict or {})
    normalized = {}
    for key, value in raw.items():
        target_key = _centralized_critic_checkpoint_key(str(key))
        if target_key is not None:
            normalized[target_key] = value
    return normalized

def _normalize_optimizer_state_dict(
    optimizer_state_dict: Any,
    *,
    saved_model_state_dict: dict[str, Any],
    target_model_state_dict: dict[str, Any],
    key_normalizer,
) -> dict[str, Any]:
    raw_optimizer = dict(optimizer_state_dict or {})
    raw_state = dict(raw_optimizer.get("state", {}))
    saved_names = list(dict(saved_model_state_dict or {}).keys())
    target_names = list(dict(target_model_state_dict or {}).keys())
    target_index = {name: idx for idx, name in enumerate(target_names)}
    remapped_state = {}
    for old_idx, saved_name in enumerate(saved_names):
        target_name = key_normalizer(str(saved_name))
        if target_name is None or target_name not in target_index:
            continue
        if old_idx in raw_state:
            remapped_state[target_index[target_name]] = raw_state[old_idx]
    raw_groups = list(raw_optimizer.get("param_groups") or [])
    if raw_groups:
        param_groups = []
        for group in raw_groups[:1]:
            item = dict(group)
            item["params"] = list(range(len(target_names)))
            param_groups.append(item)
    else:
        param_groups = [{"params": list(range(len(target_names)))}]
    return {"state": remapped_state, "param_groups": param_groups}

def save_base_checkpoint(
    *,
    path: str | Path,
    metadata: dict[str, Any],
    summary: dict[str, Any],
    actor_state_dict: dict[str, Any],
    critic_state_dict: dict[str, Any],
    actor_optimizer_state_dict: dict[str, Any],
    critic_optimizer_state_dict: dict[str, Any],
    reference_dims: dict[str, Any],
    rng_state: dict[str, Any] | None = None,
) -> None:
    atomic_torch_save(
        path,
        {
            "metadata": dict(metadata),
            "summary": dict(summary),
            "actor_state_dict": dict(actor_state_dict),
            "critic_state_dict": dict(critic_state_dict),
            "actor_optimizer_state_dict": dict(actor_optimizer_state_dict),
            "critic_optimizer_state_dict": dict(critic_optimizer_state_dict),
            "reference_dims": dict(reference_dims),
            **({"rng_state": dict(rng_state)} if rng_state is not None else {}),
        },
    )


QKV8_MODULE_PROBE_VERSION = "qkv8_neighbor_probe_v1"
QKV8_MODULE_CANDIDATE_FIELD_NAMES = tuple(dict.fromkeys(list(QKV8_CANDIDATE_FEATURE_NAMES) + list(QKV8_CANDIDATE_V2_1_FEATURE_NAMES) + list(QKV8_CANDIDATE_V2_2_FEATURE_NAMES) + list(MASK_ONLY_PHASE_RELATION_FEATURE_NAMES)))
QKV8_MODULE_MOVEMENT_FIELD_NAMES = tuple(dict.fromkeys(list(QKV8_MOVEMENT_TOKEN_FIELD_NAMES) + list(QKV8_MOVEMENT_TOKEN_V2_1_FIELD_NAMES) + list(QKV8_MOVEMENT_TOKEN_V2_2_FIELD_NAMES) + list(UPDOWN_TRAFFIC_V3_CORE8_MOVEMENT_TOKEN_FIELD_NAMES) + list(UPDOWN_TRAFFIC_CORE6_MOVEMENT_TOKEN_FIELD_NAMES)))
QKV8_MODULE_SELECTED_Q_FIELDS = [f"selected_q_{name}" for name in QKV8_MODULE_CANDIDATE_FIELD_NAMES]
QKV8_MODULE_TOP1_Q_FIELDS = [f"top1_q_{name}" for name in QKV8_MODULE_CANDIDATE_FIELD_NAMES]
QKV8_MODULE_SELECTED_NEIGHBOR_FIELDS = [f"selected_{name}" for name in ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES]
QKV8_MODULE_TOP1_NEIGHBOR_FIELDS = [f"top1_{name}" for name in ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES]
QKV8_MODULE_SELECTED_MOVEMENT_FIELDS = [
    f"selected_served_movement_{name}_mean" for name in QKV8_MODULE_MOVEMENT_FIELD_NAMES
]
QKV8_MODULE_TOP1_MOVEMENT_FIELDS = [
    f"top1_served_movement_{name}_mean" for name in QKV8_MODULE_MOVEMENT_FIELD_NAMES
]
QKV8_MODULE_DIAGNOSTIC_FIELDS = [
    "module_probe_version", "module_probe_applicable", "module_probe_unavailable_reason",
    "qkv8_candidate_feature_names", "qkv8_movement_token_field_names",
    "qkv8_neighbor_context_field_names", "selected_vs_top1_q_l1_gap",
    "selected_vs_top1_neighbor_l1_gap", "selected_vs_top1_served_movement_l1_gap",
]
QKV8_MODULE_FIELDS = (
    QKV8_MODULE_DIAGNOSTIC_FIELDS
    + QKV8_MODULE_SELECTED_Q_FIELDS
    + QKV8_MODULE_TOP1_Q_FIELDS
    + QKV8_MODULE_SELECTED_NEIGHBOR_FIELDS
    + QKV8_MODULE_TOP1_NEIGHBOR_FIELDS
    + QKV8_MODULE_SELECTED_MOVEMENT_FIELDS
    + QKV8_MODULE_TOP1_MOVEMENT_FIELDS
)

V38_ACTOR_INTERNAL_FIELD_NAMES = (
    "served_context_norm",
    "unserved_context_norm",
    "fusion_context_cosine",
    "fusion_context_gap_norm",
)
V44_PRESSURE_ANCHOR_FIELD_NAMES = (
    "pressure_anchor_logit",
    "bounded_residual_logit",
    "pre_centered_logit",
    "served_pressure_sum",
    "unserved_pressure_sum",
    "compact_release_anchor_raw",
    "compact_release_anchor_logit",
    "traffic_pressure_gate",
    "compact_anchor_active",
)

COMPACT_CANDIDATE_SUMMARY_SELECTED_FIELDS = [
    f"selected_{name}" for name in COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES
]
COMPACT_CANDIDATE_SUMMARY_TOP1_FIELDS = [
    f"top1_{name}" for name in COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES
]
COMPACT_CANDIDATE_SUMMARY_TRACE_FIELDS = [
    "compact_summary_version",
    "compact_summary_available",
    *COMPACT_CANDIDATE_SUMMARY_SELECTED_FIELDS,
    *COMPACT_CANDIDATE_SUMMARY_TOP1_FIELDS,
    "best_release_readiness_candidate_idx",
    "best_release_readiness",
    "selected_vs_best_release_readiness_gap",
    "selected_is_best_release_readiness",
]

CANDIDATE_DECISION_SAMPLE_FIELDS = [
    "run_id", "transform", "seed", "episode", "decision_step", "intersection_id",
    "selected_candidate_idx", "selected_phase_id", "selected_sumo_phase_id",
    "num_valid_candidates", "candidate_mask_valid_count",
    "top1_candidate_idx", "top2_candidate_idx", "top3_candidate_idx",
    "top1_logit", "top2_logit", "top3_logit",
    "top1_prob", "top2_prob", "top3_prob",
    "top1_top2_margin", "selected_candidate_logit", "selected_candidate_prob",
    "selected_candidate_rank", "candidate_logits_mean", "candidate_logits_std",
    "candidate_prob_entropy", "greedy_sample_match",
    "candidate_movement_mask_available", "movement_proxy_available",
    "movement_proxy_unavailable_reason", "candidate_served_movement_ids",
    "queue_by_movement", "wait_by_movement", "high_queue_movement_ids",
    "starvation_risk_movement_ids", "movement_pattern",
    "selected_serves_high_queue_count", "selected_ignores_high_queue_count",
    "selected_starvation_risk_count",
    "top1_serves_high_queue_count", "top1_ignores_high_queue_count",
    "top1_starvation_risk_count",
    "top2_serves_high_queue_count", "top2_ignores_high_queue_count",
    "top2_starvation_risk_count",
    "top3_serves_high_queue_count", "top3_ignores_high_queue_count",
    "top3_starvation_risk_count",
    "selected_quality_proxy", "top1_quality_proxy", "top2_quality_proxy",
    "top3_quality_proxy", "best_topk_quality_proxy",
    "selected_vs_best_topk_quality_gap", "top1_vs_best_topk_quality_gap",
    "selected_is_topk_quality_best", "top1_is_topk_quality_best",
    "candidate_feature_profile", "profile_quality_available",
    "selected_served_queue_share",
    "selected_served_demand_share", "selected_served_waiting_burden_share",
    "selected_served_time_loss_burden", "selected_served_delay_burden",
    "selected_served_blocked_demand_ratio", "selected_release_potential",
    "selected_blockage_risk", "selected_downstream_relation_coverage",
    "selected_downstream_available_ratio",
    "selected_actor_served_blocked_demand_ratio",
    "selected_actor_downstream_available_ratio",
    "actor_served_blocked_demand_ratio_range",
    "actor_downstream_available_ratio_range",
    "selected_unserved_active_queue_share",
    "selected_unserved_waiting_burden_share",
    "selected_time_loss_available", "selected_delay_available",
    "profile_duplicate_lane_reference_count",
    "profile_missing_downstream_relation_movement_count",
    "profile_unique_lane_count",
    "selected_profile_quality_score", "top1_release_potential",
    "top1_blockage_risk", "top1_profile_quality_score",
    "best_profile_candidate_idx", "best_release_potential",
    "best_blockage_risk", "best_profile_quality_score",
    "selected_vs_best_profile_quality_gap", "top1_vs_best_profile_quality_gap",
    "logit_quality_aligned",
    *COMPACT_CANDIDATE_SUMMARY_TRACE_FIELDS,
    "all_candidate_module_json",
    *QKV8_MODULE_FIELDS,
]

def append_csv_rows(path: str | Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new_file = not p.is_file() or p.stat().st_size == 0
    with p.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in fields} for row in rows])

def append_candidate_decision_sample_rows(path: str | Path, rows: list[dict[str, Any]]) -> None:
    append_csv_rows(path, CANDIDATE_DECISION_SAMPLE_FIELDS, rows)

def _np(value: Any, dtype: Any | None = None) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    return arr.astype(dtype, copy=False) if dtype is not None else arr

def _num(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        x = float(value)
        return x if math.isfinite(x) else None
    s = str(value).strip().lower()
    if s in {"", "none", "nan", "unavailable", "not_available"}:
        return None
    if s in {"true", "yes"}:
        return 1.0
    if s in {"false", "no"}:
        return 0.0
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None

def clean_number(value: Any) -> float | str:
    x = _num(value)
    if x is None:
        return UNAVAILABLE
    y = round(float(x), 12)
    return 0.0 if abs(y) <= 1e-12 else y

def _json_list(values: Any) -> str:
    if values is None:
        return "[]"
    if isinstance(values, np.ndarray):
        values = values.tolist()
    return json.dumps(list(values), ensure_ascii=True, separators=(",", ":"))

def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                return list(parsed) if isinstance(parsed, list) else [parsed]
            except Exception:
                pass
        return [part.strip() for part in s.replace("|", ";").split(";") if part.strip()]
    return [value]

def _softmax(logits: np.ndarray, valid: list[int]) -> np.ndarray:
    probs = np.zeros_like(logits, dtype=np.float64)
    if not valid:
        return probs
    vals = np.asarray([float(logits[idx]) for idx in valid], dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.any():
        return probs
    idxs = [idx for idx, keep in zip(valid, finite) if bool(keep)]
    shifted = vals[finite] - float(np.max(vals[finite]))
    exp = np.exp(shifted)
    denom = float(np.sum(exp))
    if denom <= 0 or not math.isfinite(denom):
        return probs
    for idx, prob in zip(idxs, exp / denom):
        probs[int(idx)] = float(prob)
    return probs

def compute_candidate_quality_proxy(served_high_queue_count: int | float, ignored_high_queue_count: int | float, starvation_risk_count: int | float) -> int:
    return int(served_high_queue_count) - int(ignored_high_queue_count) - int(starvation_risk_count)

def compute_selected_vs_best_topk_quality(*, selected_quality_proxy: Any, topk_quality_proxies: list[Any]) -> dict[str, Any]:
    selected = _num(selected_quality_proxy)
    values = [_num(value) for value in list(topk_quality_proxies or [])]
    available = [value for value in values if value is not None]
    if selected is None or not available:
        return {
            "best_topk_quality_proxy": UNAVAILABLE,
            "selected_vs_best_topk_quality_gap": UNAVAILABLE,
            "top1_vs_best_topk_quality_gap": UNAVAILABLE,
            "selected_is_topk_quality_best": UNAVAILABLE,
            "top1_is_topk_quality_best": UNAVAILABLE,
        }
    best = max(available)
    top1 = values[0] if values and values[0] is not None else None
    return {
        "best_topk_quality_proxy": clean_number(best),
        "selected_vs_best_topk_quality_gap": clean_number(selected - best),
        "top1_vs_best_topk_quality_gap": clean_number(top1 - best) if top1 is not None else UNAVAILABLE,
        "selected_is_topk_quality_best": "yes" if selected >= best else "no",
        "top1_is_topk_quality_best": "yes" if top1 is not None and top1 >= best else "no",
    }

def _infer_ids(movement_ids: list[str], values: list[Any]) -> list[str]:
    nums = [_num(value) for value in values]
    positives = [value for value in nums if value is not None and value > 0.0]
    if not positives:
        return []
    threshold = float(np.percentile(np.asarray(positives, dtype=np.float64), 75.0))
    return [movement_ids[idx] for idx, value in enumerate(nums) if value is not None and value > 0.0 and value >= threshold and idx < len(movement_ids)]

def _movement_stats(stats_by_tls: dict[str, Any] | None, tls_id: str, token_count: int) -> dict[str, Any]:
    stats = dict((stats_by_tls or {}).get(str(tls_id), {}) or {})
    movement_ids = [str(value) for value in _list(stats.get("movement_ids"))]
    if len(movement_ids) != int(token_count):
        movement_ids = [f"movement_{idx}" for idx in range(int(token_count))]
    queue = _list(stats.get("queue_by_movement"))
    wait = _list(stats.get("wait_by_movement"))
    ages = _list(stats.get("service_age_by_movement"))
    high = [str(value) for value in _list(stats.get("high_queue_movement_ids"))] or _infer_ids(movement_ids, queue)
    starv = [str(value) for value in _list(stats.get("starvation_risk_movement_ids"))]
    if not starv:
        starv = sorted(set(_infer_ids(movement_ids, wait)) | set(value for value in _infer_ids(movement_ids, ages) if (_num(ages[movement_ids.index(value)]) or 0) >= 3.0))
    return {"movement_ids": movement_ids, "queue_by_movement": queue, "wait_by_movement": wait, "high_queue_movement_ids": high, "starvation_risk_movement_ids": starv}

def _served_ids(relation: np.ndarray | None, token_mask: np.ndarray | None, tls_index: int, candidate_idx: Any, movement_ids: list[str]) -> list[str]:
    idx = _num(candidate_idx)
    if relation is None or idx is None:
        return []
    c = int(idx)
    if relation.ndim != 3 or tls_index >= relation.shape[0] or c < 0 or c >= relation.shape[1]:
        return []
    row = np.asarray(relation[tls_index, c], dtype=bool).reshape(-1)
    if token_mask is not None and token_mask.ndim == 2 and tls_index < token_mask.shape[0]:
        mask = np.asarray(token_mask[tls_index], dtype=bool).reshape(-1)
        row = row & mask[: row.shape[0]]
    return [movement_ids[idx] for idx in range(min(len(movement_ids), len(row))) if bool(row[idx])]


def _field_names_or_default(values: Any, defaults: list[str] | tuple[str, ...]) -> list[str]:
    names = [str(value) for value in _list(values)]
    defaults_list = [str(value) for value in list(defaults)]
    return names if names else defaults_list


def _module_probe_number(value: Any) -> float:
    return round(float(value), 6)


def _candidate_feature_values(
    *,
    features: np.ndarray | None,
    tls_index: int,
    candidate_index: Any,
    expected_names: list[str] | tuple[str, ...],
    provided_names: list[str],
) -> dict[str, float] | None:
    numeric_index = _num(candidate_index)
    expected = [str(value) for value in list(expected_names)]
    if features is None or features.ndim != 3 or numeric_index is None:
        return None
    candidate = int(numeric_index)
    if tls_index >= features.shape[0] or candidate < 0 or candidate >= features.shape[1]:
        return None
    if features.shape[2] < len(expected):
        return None
    if provided_names and provided_names[: len(expected)] != expected:
        return None
    return {name: _module_probe_number(features[tls_index, candidate, idx]) for idx, name in enumerate(expected)}


def _candidate_context_values(
    *,
    context: np.ndarray | None,
    tls_index: int,
    candidate_index: Any,
    expected_names: list[str] | tuple[str, ...],
    provided_names: list[str],
) -> dict[str, float] | None:
    numeric_index = _num(candidate_index)
    expected = [str(value) for value in list(expected_names)]
    if context is None or context.ndim != 3 or numeric_index is None:
        return None
    candidate = int(numeric_index)
    if tls_index >= context.shape[0] or candidate < 0 or candidate >= context.shape[1]:
        return None
    if context.shape[2] < len(expected):
        return None
    if provided_names and provided_names[: len(expected)] != expected:
        return None
    return {name: _module_probe_number(context[tls_index, candidate, idx]) for idx, name in enumerate(expected)}


def _served_movement_token_means(
    *,
    movement_tokens: np.ndarray | None,
    relation: np.ndarray | None,
    token_mask: np.ndarray | None,
    tls_index: int,
    candidate_index: Any,
    expected_names: list[str] | tuple[str, ...],
    provided_names: list[str],
) -> dict[str, float] | None:
    numeric_index = _num(candidate_index)
    expected = [str(value) for value in list(expected_names)]
    if movement_tokens is None or movement_tokens.ndim != 3 or relation is None or relation.ndim != 3 or numeric_index is None:
        return None
    candidate = int(numeric_index)
    if tls_index >= movement_tokens.shape[0] or tls_index >= relation.shape[0] or candidate < 0 or candidate >= relation.shape[1]:
        return None
    if movement_tokens.shape[2] < len(expected):
        return None
    if provided_names and provided_names[: len(expected)] != expected:
        return None
    served = np.asarray(relation[tls_index, candidate], dtype=bool).reshape(-1)
    if token_mask is not None and token_mask.ndim == 2 and tls_index < token_mask.shape[0]:
        mask = np.asarray(token_mask[tls_index], dtype=bool).reshape(-1)
        served = served & mask[: served.shape[0]]
    served_count = min(int(served.shape[0]), int(movement_tokens.shape[1]))
    served = served[:served_count]
    if not bool(served.any()):
        return None
    selected_tokens = np.asarray(movement_tokens[tls_index, :served_count, : len(expected)], dtype=np.float64)[served]
    means = selected_tokens.mean(axis=0)
    return {name: _module_probe_number(means[idx]) for idx, name in enumerate(expected)}



def _actor_internal_values_for_candidate(
    *,
    actor_internal_tensors: dict[str, Any] | None,
    tls_index: int,
    candidate_index: int,
) -> dict[str, float]:
    tensors = dict(actor_internal_tensors or {})
    values: dict[str, float] = {}
    compact = _np(tensors.get("compact_candidate_summary"), np.float64)
    if compact is not None and compact.ndim == 3 and tls_index < compact.shape[0] and candidate_index >= 0:
        if candidate_index < compact.shape[1] and compact.shape[2] >= len(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES):
            compact_vec = np.asarray(compact[tls_index, candidate_index], dtype=np.float64).reshape(-1)
            for idx, name in enumerate(COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES):
                values[str(name)] = _module_probe_number(float(compact_vec[idx]))
    for tensor_key, field_name in (
        ("pressure_anchor_logits", "pressure_anchor_logit"),
        ("bounded_residual_logits", "bounded_residual_logit"),
        ("pre_centered_logits", "pre_centered_logit"),
        ("served_pressure_sum", "served_pressure_sum"),
        ("unserved_pressure_sum", "unserved_pressure_sum"),
        ("compact_release_anchor_raw", "compact_release_anchor_raw"),
        ("compact_release_anchor_logit", "compact_release_anchor_logit"),
        ("compact_anchor_active", "compact_anchor_active"),
    ):
        tensor = _np(tensors.get(tensor_key), np.float64)
        if tensor is None or tensor.ndim != 2:
            continue
        if tls_index < tensor.shape[0] and 0 <= candidate_index < tensor.shape[1]:
            values[field_name] = _module_probe_number(float(tensor[tls_index, candidate_index]))
    residual = _np(tensors.get("bounded_residual_logits"), np.float64)
    threshold = _np(tensors.get("residual_saturation_threshold"), np.float64)
    if residual is not None and residual.ndim == 2:
        if tls_index < residual.shape[0] and 0 <= candidate_index < residual.shape[1]:
            residual_abs = abs(float(residual[tls_index, candidate_index]))
            values["bounded_residual_abs"] = _module_probe_number(residual_abs)
            if threshold is not None:
                if threshold.ndim == 0:
                    threshold_value = float(threshold)
                elif threshold.ndim == 1 and tls_index < threshold.shape[0]:
                    threshold_value = float(threshold[tls_index])
                elif threshold.ndim == 2 and tls_index < threshold.shape[0] and candidate_index < threshold.shape[1]:
                    threshold_value = float(threshold[tls_index, candidate_index])
                else:
                    threshold_value = math.nan
                if math.isfinite(threshold_value):
                    values["residual_saturation_threshold"] = _module_probe_number(threshold_value)
                    values["residual_saturated"] = 1.0 if residual_abs >= threshold_value else 0.0
    dynamics = _np(tensors.get("candidate_dynamics_pred"), np.float64)
    if dynamics is not None and dynamics.ndim == 3:
        if tls_index < dynamics.shape[0] and 0 <= candidate_index < dynamics.shape[1]:
            dyn_vec = np.asarray(dynamics[tls_index, candidate_index], dtype=np.float64).reshape(-1)
            for idx in range(min(4, int(dyn_vec.size))):
                values[f"candidate_dynamics_pred_{idx}"] = _module_probe_number(float(dyn_vec[idx]))
    gate = _np(tensors.get("traffic_pressure_gate"), np.float64)
    if gate is not None:
        if gate.ndim == 1 and tls_index < gate.shape[0]:
            values["traffic_pressure_gate"] = _module_probe_number(float(gate[tls_index]))
        elif gate.ndim == 2 and tls_index < gate.shape[0] and 0 <= candidate_index < gate.shape[1]:
            values["traffic_pressure_gate"] = _module_probe_number(float(gate[tls_index, candidate_index]))
    served = _np(tensors.get("served_context"), np.float64)
    unserved = _np(tensors.get("unserved_context"), np.float64)
    if served is None or unserved is None or served.ndim != 3 or unserved.ndim != 3:
        return values
    if tls_index >= served.shape[0] or tls_index >= unserved.shape[0] or candidate_index < 0:
        return values
    if candidate_index >= served.shape[1] or candidate_index >= unserved.shape[1]:
        return values
    served_vec = np.asarray(served[tls_index, candidate_index], dtype=np.float64).reshape(-1)
    unserved_vec = np.asarray(unserved[tls_index, candidate_index], dtype=np.float64).reshape(-1)
    if served_vec.size == 0 or unserved_vec.size == 0:
        return values
    gap = served_vec - unserved_vec
    denom = float(np.linalg.norm(served_vec) * np.linalg.norm(unserved_vec))
    values["served_context_norm"] = _module_probe_number(float(np.linalg.norm(served_vec)))
    values["unserved_context_norm"] = _module_probe_number(float(np.linalg.norm(unserved_vec)))
    values["fusion_context_cosine"] = (
        _module_probe_number(float(np.dot(served_vec, unserved_vec) / denom))
        if denom > 1.0e-12
        else 0.0
    )
    values["fusion_context_gap_norm"] = _module_probe_number(float(np.linalg.norm(gap)))
    return values


def _all_candidate_module_payload(
    *,
    ranked: list[int],
    selected: int,
    phase_row: np.ndarray,
    logit_row: np.ndarray,
    probs: np.ndarray,
    cand_feat_np: np.ndarray | None,
    candidate_feature_name_list: list[str],
    movement_tokens_np: np.ndarray | None,
    movement_token_field_name_list: list[str],
    relation_np: np.ndarray | None,
    token_mask_np: np.ndarray | None,
    candidate_context_np: np.ndarray | None,
    candidate_context_field_name_list: list[str],
    candidate_phase_debug_rows: list[dict[str, Any]] | None,
    actor_internal_tensors: dict[str, Any] | None,
    tls_index: int,
) -> str:
    payload: list[dict[str, Any]] = []
    for rank, candidate_index in enumerate(list(ranked or []), start=1):
        candidate = int(candidate_index)
        phase_id = int(phase_row[candidate]) if 0 <= candidate < len(phase_row) else candidate
        if candidate == int(selected):
            role = "selected"
        elif rank == 1:
            role = "top1"
        else:
            role = f"rank{rank}"
        item: dict[str, Any] = {
            "candidate_idx": candidate,
            "candidate_rank": int(rank),
            "candidate_role": role,
            "is_selected": bool(candidate == int(selected)),
            "is_top1": bool(rank == 1),
            "phase_id": phase_id,
            "sumo_phase_id": phase_id,
            "logit": clean_number(logit_row[candidate]) if 0 <= candidate < len(logit_row) else UNAVAILABLE,
            "prob": clean_number(probs[candidate]) if 0 <= candidate < len(probs) else UNAVAILABLE,
        }
        q_values = _candidate_feature_values(
            features=cand_feat_np,
            tls_index=tls_index,
            candidate_index=candidate,
            expected_names=candidate_feature_name_list,
            provided_names=candidate_feature_name_list,
        )
        for name in candidate_feature_name_list:
            if q_values is not None and str(name) in q_values:
                item[f"q_{name}"] = clean_number(q_values[str(name)])
        _write_qkv8_internal_debug_values(
            item,
            _candidate_phase_debug_values(
                candidate_phase_debug_rows,
                candidate_index=candidate,
                phase_id=phase_id,
            ),
        )
        neighbor_values = _candidate_context_values(
            context=candidate_context_np,
            tls_index=tls_index,
            candidate_index=candidate,
            expected_names=candidate_context_field_name_list,
            provided_names=candidate_context_field_name_list,
        )
        for name in candidate_context_field_name_list:
            if neighbor_values is not None and str(name) in neighbor_values:
                item[str(name)] = clean_number(neighbor_values[str(name)])
        movement_values = _served_movement_token_means(
            movement_tokens=movement_tokens_np,
            relation=relation_np,
            token_mask=token_mask_np,
            tls_index=tls_index,
            candidate_index=candidate,
            expected_names=movement_token_field_name_list,
            provided_names=movement_token_field_name_list,
        )
        for name in movement_token_field_name_list:
            if movement_values is not None and str(name) in movement_values:
                item[f"served_movement_{name}_mean"] = clean_number(movement_values[str(name)])
        actor_internal_values = _actor_internal_values_for_candidate(
            actor_internal_tensors=actor_internal_tensors,
            tls_index=tls_index,
            candidate_index=candidate,
        )
        for name, value in actor_internal_values.items():
            item[str(name)] = clean_number(value)
        payload.append(item)
    return _json_list(payload)

def _candidate_phase_debug_rows(candidate_phase_debug_by_tls: dict[str, Any] | None, tls_id: str) -> list[dict[str, Any]]:
    payload = dict(candidate_phase_debug_by_tls or {}).get(str(tls_id), [])
    return [dict(row) for row in _list(payload) if isinstance(row, dict)]


def _flatten_qkv8_candidate_debug(row: dict[str, Any]) -> dict[str, Any]:
    outer = dict(row or {})
    nested = outer.pop("qkv8_candidate_feature_debug", {})
    if not isinstance(nested, dict):
        nested = {}
    merged = {**outer, **dict(nested)}
    return merged


def _candidate_phase_debug_values(
    candidate_phase_debug_rows: list[dict[str, Any]] | None,
    *,
    candidate_index: int,
    phase_id: int,
) -> dict[str, Any] | None:
    rows = [_flatten_qkv8_candidate_debug(row) for row in list(candidate_phase_debug_rows or [])]
    for row in rows:
        if _safe_int(row.get("phase_id"), default=-999999) == int(phase_id):
            return row
    for row in rows:
        if _safe_int(row.get("candidate_index"), default=-999999) == int(candidate_index):
            return row
    return None


def _write_qkv8_internal_debug_values(item: dict[str, Any], values: dict[str, Any] | None) -> None:
    if values is None:
        return
    for name in QKV8_INTERNAL_DEBUG_VALUE_KEYS:
        if name not in values:
            continue
        field = f"debug_{name}_json" if name in QKV8_INTERNAL_DEBUG_LIST_KEYS else f"debug_{name}"
        item[field] = _json_list(values.get(name)) if name in QKV8_INTERNAL_DEBUG_LIST_KEYS else clean_number(values.get(name))


def _write_prefixed_values(row: dict[str, Any], *, prefix: str, values: dict[str, float] | None, names: list[str] | tuple[str, ...]) -> None:
    for name in list(names):
        row[f"{prefix}{name}"] = clean_number(values.get(str(name))) if values is not None and str(name) in values else UNAVAILABLE


def _write_served_movement_values(row: dict[str, Any], *, prefix: str, values: dict[str, float] | None, names: list[str] | tuple[str, ...]) -> None:
    for name in list(names):
        row[f"{prefix}{name}_mean"] = clean_number(values.get(str(name))) if values is not None and str(name) in values else UNAVAILABLE


def _l1_gap(left: dict[str, float] | None, right: dict[str, float] | None, names: list[str] | tuple[str, ...]) -> float | str:
    if left is None or right is None:
        return UNAVAILABLE
    diffs = [abs(float(left[str(name)]) - float(right[str(name)])) for name in list(names) if str(name) in left and str(name) in right]
    return clean_number(float(sum(diffs))) if diffs else UNAVAILABLE

def _quality(served_ids: list[str], high_ids: list[str], starv_ids: list[str]) -> dict[str, int]:
    served, high, starv = set(served_ids), set(high_ids), set(starv_ids)
    served_high = len(served & high)
    ignored_high = len(high - served)
    ignored_starv = len(starv - served)
    return {"serves_high_queue_count": served_high, "ignores_high_queue_count": ignored_high, "starvation_risk_count": ignored_starv, "quality_proxy": compute_candidate_quality_proxy(served_high, ignored_high, ignored_starv)}

def build_candidate_decision_sample_rows(*, run_id: str, transform: str, seed: int, episode: int, decision_step: int, tls_ids: list[str], logits: Any, cand_mask: Any, action_idx: Any, greedy_action_idx: Any | None = None, greedy_match_mask: Any | None = None, candidate_phase_ids: Any | None = None, candidate_movement_mask: Any | None = None, movement_token_mask: Any | None = None, movement_stats_by_tls: dict[str, Any] | None = None, candidate_quality_features_by_tls: dict[str, Any] | None = None, candidate_phase_debug_by_tls: dict[str, Any] | None = None, selected_sumo_phase_ids: Any | None = None, cand_feat: Any | None = None, candidate_feature_names: list[str] | None = None, movement_tokens: Any | None = None, movement_token_field_names: list[str] | None = None, candidate_movement_context: Any | None = None, candidate_movement_context_field_names: list[str] | None = None, actor_internal_tensors: dict[str, Any] | None = None, max_samples_per_episode: int = 120, top_k: int = 3) -> list[dict[str, Any]]:
    logits_np = _np(logits, np.float64)
    if logits_np is None or logits_np.ndim != 2 or int(max_samples_per_episode) <= 0:
        return []
    mask_np = _np(cand_mask, bool)
    action_np = _np(action_idx)
    greedy_np = _np(greedy_action_idx)
    greedy_match_np = _np(greedy_match_mask)
    phase_np = _np(candidate_phase_ids)
    selected_sumo_np = _np(selected_sumo_phase_ids)
    relation_np = _np(candidate_movement_mask, bool)
    token_mask_np = _np(movement_token_mask, bool)
    cand_feat_np = _np(cand_feat, np.float64)
    movement_tokens_np = _np(movement_tokens, np.float64)
    candidate_context_np = _np(candidate_movement_context, np.float64)
    candidate_feature_name_list = _field_names_or_default(candidate_feature_names, QKV8_CANDIDATE_FEATURE_NAMES)
    movement_token_field_name_list = _field_names_or_default(movement_token_field_names, QKV8_MOVEMENT_TOKEN_FIELD_NAMES)
    candidate_context_field_name_list = (
        _field_names_or_default(candidate_movement_context_field_names, ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES)
        if candidate_context_np is not None
        else []
    )
    rows: list[dict[str, Any]] = []
    tls_list = [str(value) for value in list(tls_ids or [])]
    for tls_index in range(int(logits_np.shape[0])):
        if len(rows) >= int(max_samples_per_episode):
            break
        tls_id = tls_list[tls_index] if tls_index < len(tls_list) else str(tls_index)
        candidate_phase_debug_rows = _candidate_phase_debug_rows(candidate_phase_debug_by_tls, tls_id)
        logit_row = np.asarray(logits_np[tls_index], dtype=np.float64).reshape(-1)
        k_count = int(logit_row.shape[0])
        mask_row = np.asarray(mask_np[tls_index], dtype=bool).reshape(-1) if mask_np is not None and mask_np.ndim == 2 and tls_index < mask_np.shape[0] else None
        valid = [idx for idx in range(k_count) if mask_row is None or (idx < len(mask_row) and bool(mask_row[idx]))]
        probs = _softmax(logit_row, valid)
        ranked = sorted(valid, key=lambda idx: float(logit_row[idx]) if math.isfinite(float(logit_row[idx])) else -1e300, reverse=True)
        top = ranked[: max(1, int(top_k))]
        selected = int(np.asarray(action_np).reshape(-1)[tls_index]) if action_np is not None and tls_index < np.asarray(action_np).reshape(-1).shape[0] else -1
        phase_row = np.asarray(phase_np[tls_index]).reshape(-1) if phase_np is not None and phase_np.ndim >= 2 and tls_index < phase_np.shape[0] else np.asarray([], dtype=np.int64)
        selected_phase = int(phase_row[selected]) if 0 <= selected < len(phase_row) else selected
        selected_sumo = int(np.asarray(selected_sumo_np).reshape(-1)[tls_index]) if selected_sumo_np is not None and tls_index < np.asarray(selected_sumo_np).reshape(-1).shape[0] else selected_phase
        finite_logits = np.asarray([logit_row[idx] for idx in valid if math.isfinite(float(logit_row[idx]))], dtype=np.float64)
        entropy = -float(np.sum(probs[probs > 0] * np.log(probs[probs > 0]))) if np.any(probs > 0) else 0.0
        greedy_match = UNAVAILABLE
        if greedy_match_np is not None and tls_index < np.asarray(greedy_match_np).reshape(-1).shape[0]:
            greedy_match = "yes" if bool(np.asarray(greedy_match_np).reshape(-1)[tls_index]) else "no"
        elif greedy_np is not None and tls_index < np.asarray(greedy_np).reshape(-1).shape[0]:
            greedy_match = "yes" if int(np.asarray(greedy_np).reshape(-1)[tls_index]) == selected else "no"
        token_count = int(relation_np.shape[2]) if relation_np is not None and relation_np.ndim == 3 and tls_index < relation_np.shape[0] else 0
        stats = _movement_stats(movement_stats_by_tls, tls_id, token_count)
        relation_available = relation_np is not None and relation_np.ndim == 3 and tls_index < relation_np.shape[0]
        proxy_available = bool(relation_available and stats["movement_ids"] and (stats["queue_by_movement"] or stats["wait_by_movement"] or stats["high_queue_movement_ids"] or stats["starvation_risk_movement_ids"]))
        row: dict[str, Any] = {
            "run_id": str(run_id), "transform": str(transform), "seed": int(seed), "episode": int(episode),
            "decision_step": int(decision_step), "intersection_id": tls_id,
            "selected_candidate_idx": selected, "selected_phase_id": selected_phase, "selected_sumo_phase_id": selected_sumo,
            "num_valid_candidates": len(valid), "candidate_mask_valid_count": len(valid),
            "top1_top2_margin": clean_number(logit_row[top[0]] - logit_row[top[1]]) if len(top) >= 2 else UNAVAILABLE,
            "selected_candidate_logit": clean_number(logit_row[selected]) if 0 <= selected < k_count else UNAVAILABLE,
            "selected_candidate_prob": clean_number(probs[selected]) if 0 <= selected < k_count else UNAVAILABLE,
            "selected_candidate_rank": ranked.index(selected) + 1 if selected in ranked else UNAVAILABLE,
            "candidate_logits_mean": clean_number(float(np.mean(finite_logits))) if finite_logits.size else UNAVAILABLE,
            "candidate_logits_std": clean_number(float(np.std(finite_logits))) if finite_logits.size else UNAVAILABLE,
            "candidate_prob_entropy": clean_number(entropy), "greedy_sample_match": greedy_match,
            "candidate_movement_mask_available": "yes" if relation_available else "no",
            "movement_proxy_available": "yes" if proxy_available else "no",
            "movement_proxy_unavailable_reason": "" if proxy_available else "missing candidate_movement_mask or movement queue/wait/starvation fields",
            "queue_by_movement": _json_list(stats["queue_by_movement"]), "wait_by_movement": _json_list(stats["wait_by_movement"]),
            "high_queue_movement_ids": _json_list(stats["high_queue_movement_ids"]), "starvation_risk_movement_ids": _json_list(stats["starvation_risk_movement_ids"]),
        }
        for rank in range(3):
            idx = top[rank] if rank < len(top) else ""
            row[f"top{rank + 1}_candidate_idx"] = idx
            row[f"top{rank + 1}_logit"] = clean_number(logit_row[int(idx)]) if idx != "" else ""
            row[f"top{rank + 1}_prob"] = clean_number(probs[int(idx)]) if idx != "" else ""
        labels = [("selected", selected), ("top1", row["top1_candidate_idx"]), ("top2", row["top2_candidate_idx"]), ("top3", row["top3_candidate_idx"])]
        qualities: dict[str, Any] = {}
        selected_served: list[str] = []
        if proxy_available:
            for label, cand_idx in labels:
                served = _served_ids(relation_np, token_mask_np, tls_index, cand_idx, stats["movement_ids"])
                if label == "selected":
                    selected_served = served
                q = _quality(served, stats["high_queue_movement_ids"], stats["starvation_risk_movement_ids"])
                row[f"{label}_serves_high_queue_count"] = q["serves_high_queue_count"]
                row[f"{label}_ignores_high_queue_count"] = q["ignores_high_queue_count"]
                row[f"{label}_starvation_risk_count"] = q["starvation_risk_count"]
                row[f"{label}_quality_proxy"] = q["quality_proxy"]
                qualities[label] = q["quality_proxy"]
            row.update(compute_selected_vs_best_topk_quality(selected_quality_proxy=qualities.get("selected"), topk_quality_proxies=[qualities.get("top1"), qualities.get("top2"), qualities.get("top3")]))
            row["candidate_served_movement_ids"] = _json_list(selected_served)
            row["movement_pattern"] = "|".join(selected_served) if selected_served else "none"
        else:
            row["candidate_served_movement_ids"] = "[]"
            row["movement_pattern"] = UNAVAILABLE
            for label, _ in labels:
                row[f"{label}_serves_high_queue_count"] = UNAVAILABLE
                row[f"{label}_ignores_high_queue_count"] = UNAVAILABLE
                row[f"{label}_starvation_risk_count"] = UNAVAILABLE
                row[f"{label}_quality_proxy"] = UNAVAILABLE
            row.update(compute_selected_vs_best_topk_quality(selected_quality_proxy=UNAVAILABLE, topk_quality_proxies=[]))

        def actor_candidate_scalar(candidate_index: Any, field_name: str) -> float | None:
            numeric_index = _num(candidate_index)
            if (
                numeric_index is None
                or cand_feat_np is None
                or cand_feat_np.ndim != 3
                or tls_index >= int(cand_feat_np.shape[0])
                or field_name not in candidate_feature_name_list
            ):
                return None
            resolved_index = int(numeric_index)
            feature_index = candidate_feature_name_list.index(field_name)
            if (
                resolved_index < 0
                or resolved_index >= int(cand_feat_np.shape[1])
                or feature_index >= int(cand_feat_np.shape[2])
            ):
                return None
            value = float(cand_feat_np[tls_index, resolved_index, feature_index])
            return value if math.isfinite(value) else None

        actor_blocked = actor_candidate_scalar(selected, "served_blocked_demand_ratio")
        actor_available = actor_candidate_scalar(selected, "downstream_available_ratio")
        valid_actor_blocked = [
            value
            for candidate_index in valid
            for value in [actor_candidate_scalar(candidate_index, "served_blocked_demand_ratio")]
            if value is not None
        ]
        valid_actor_available = [
            value
            for candidate_index in valid
            for value in [actor_candidate_scalar(candidate_index, "downstream_available_ratio")]
            if value is not None
        ]
        row["selected_actor_served_blocked_demand_ratio"] = clean_number(actor_blocked)
        row["selected_actor_downstream_available_ratio"] = clean_number(actor_available)
        row["actor_served_blocked_demand_ratio_range"] = (
            clean_number(max(valid_actor_blocked) - min(valid_actor_blocked))
            if valid_actor_blocked
            else UNAVAILABLE
        )
        row["actor_downstream_available_ratio_range"] = (
            clean_number(max(valid_actor_available) - min(valid_actor_available))
            if valid_actor_available
            else UNAVAILABLE
        )

        profile_payload = dict(
            (candidate_quality_features_by_tls or {}).get(tls_id, {}) or {}
        )
        profile_schema = [str(value) for value in _list(profile_payload.get("feature_schema"))]
        profile_features = _np(profile_payload.get("features"), np.float64)
        profile_available = bool(
            profile_schema
            and profile_features is not None
            and profile_features.ndim == 2
            and profile_features.shape[1] == len(profile_schema)
        )
        row["candidate_feature_profile"] = str(
            profile_payload.get("candidate_feature_profile", UNAVAILABLE)
        )
        row["profile_quality_available"] = "yes" if profile_available else "no"
        profile_names = (
            "served_queue_share",
            "served_demand_share",
            "served_waiting_burden_share",
            "served_time_loss_burden",
            "served_delay_burden",
            "served_blocked_demand_ratio",
            "candidate_release_potential",
            "candidate_blockage_risk",
            "served_time_loss_available",
            "served_delay_available",
            "downstream_relation_coverage",
            "downstream_available_ratio",
            "unserved_active_queue_share",
            "unserved_waiting_burden_share",
        )

        def profile_values(candidate_index: Any) -> dict[str, float] | None:
            numeric_index = _num(candidate_index)
            if not profile_available or numeric_index is None:
                return None
            resolved_index = int(numeric_index)
            if resolved_index < 0 or resolved_index >= int(profile_features.shape[0]):
                return None
            values = {
                name: float(profile_features[resolved_index, profile_schema.index(name)])
                for name in profile_names
                if name in profile_schema
            }
            if (
                "candidate_release_potential" in values
                and "candidate_blockage_risk" in values
            ):
                values["candidate_quality_score"] = float(
                    values["candidate_release_potential"] - values["candidate_blockage_risk"]
                )
            return values

        selected_profile = profile_values(selected)
        top1_profile = profile_values(row.get("top1_candidate_idx"))
        valid_profile_values = [
            (candidate_index, profile_values(candidate_index))
            for candidate_index in valid
        ]
        valid_profile_values = [
            (candidate_index, values)
            for candidate_index, values in valid_profile_values
            if values is not None
        ]
        quality_profile_values = [
            (candidate_index, values)
            for candidate_index, values in valid_profile_values
            if "candidate_quality_score" in values
        ]
        best_profile = (
            max(
                quality_profile_values,
                key=lambda item: float(item[1]["candidate_quality_score"]),
            )
            if quality_profile_values
            else None
        )
        if selected_profile is not None:
            row.update(
                {
                    "selected_served_queue_share": clean_number(selected_profile.get("served_queue_share")),
                    "selected_served_demand_share": clean_number(selected_profile.get("served_demand_share")),
                    "selected_served_waiting_burden_share": clean_number(selected_profile.get("served_waiting_burden_share")),
                    "selected_served_time_loss_burden": clean_number(selected_profile.get("served_time_loss_burden")),
                    "selected_served_delay_burden": clean_number(selected_profile.get("served_delay_burden")),
                    "selected_served_blocked_demand_ratio": clean_number(selected_profile.get("served_blocked_demand_ratio")),
                    "selected_release_potential": clean_number(selected_profile.get("candidate_release_potential")),
                    "selected_blockage_risk": clean_number(selected_profile.get("candidate_blockage_risk")),
                    "selected_downstream_relation_coverage": clean_number(selected_profile.get("downstream_relation_coverage")),
                    "selected_downstream_available_ratio": clean_number(selected_profile.get("downstream_available_ratio")),
                    "selected_unserved_active_queue_share": clean_number(selected_profile.get("unserved_active_queue_share")),
                    "selected_unserved_waiting_burden_share": clean_number(selected_profile.get("unserved_waiting_burden_share")),
                    "selected_time_loss_available": clean_number(selected_profile.get("served_time_loss_available")),
                    "selected_delay_available": clean_number(selected_profile.get("served_delay_available")),
                    "profile_duplicate_lane_reference_count": clean_number(
                        dict(profile_payload.get("diagnostics", {}) or {}).get("duplicate_lane_reference_count")
                    ),
                    "profile_missing_downstream_relation_movement_count": clean_number(
                        dict(profile_payload.get("diagnostics", {}) or {}).get("missing_downstream_relation_movement_count")
                    ),
                    "profile_unique_lane_count": clean_number(
                        dict(profile_payload.get("diagnostics", {}) or {}).get("unique_lane_count")
                    ),
                }
            )
        else:
            for field in (
                "selected_served_queue_share",
                "selected_served_demand_share",
                "selected_served_waiting_burden_share",
                "selected_served_time_loss_burden",
                "selected_served_delay_burden",
                "selected_served_blocked_demand_ratio",
                "selected_release_potential",
                "selected_blockage_risk",
                "selected_downstream_relation_coverage",
                "selected_downstream_available_ratio",
                "selected_unserved_active_queue_share",
                "selected_unserved_waiting_burden_share",
                "selected_time_loss_available",
                "selected_delay_available",
                "profile_duplicate_lane_reference_count",
                "profile_missing_downstream_relation_movement_count",
                "profile_unique_lane_count",
            ):
                row[field] = UNAVAILABLE
        if selected_profile is not None and top1_profile is not None and best_profile is not None:
            best_profile_index, best_profile_values = best_profile
            row.update(
                {
                    "selected_profile_quality_score": clean_number(selected_profile["candidate_quality_score"]),
                    "top1_release_potential": clean_number(top1_profile["candidate_release_potential"]),
                    "top1_blockage_risk": clean_number(top1_profile["candidate_blockage_risk"]),
                    "top1_profile_quality_score": clean_number(top1_profile["candidate_quality_score"]),
                    "best_profile_candidate_idx": int(best_profile_index),
                    "best_release_potential": clean_number(best_profile_values["candidate_release_potential"]),
                    "best_blockage_risk": clean_number(best_profile_values["candidate_blockage_risk"]),
                    "best_profile_quality_score": clean_number(best_profile_values["candidate_quality_score"]),
                    "selected_vs_best_profile_quality_gap": clean_number(
                        selected_profile["candidate_quality_score"] - best_profile_values["candidate_quality_score"]
                    ),
                    "top1_vs_best_profile_quality_gap": clean_number(
                        top1_profile["candidate_quality_score"] - best_profile_values["candidate_quality_score"]
                    ),
                    "logit_quality_aligned": "yes"
                    if int(row.get("top1_candidate_idx", -1)) == int(best_profile_index)
                    else "no",
                }
            )
        else:
            for field in (
                "selected_profile_quality_score",
                "top1_release_potential",
                "top1_blockage_risk",
                "top1_profile_quality_score",
                "best_profile_candidate_idx",
                "best_release_potential",
                "best_blockage_risk",
                "best_profile_quality_score",
                "selected_vs_best_profile_quality_gap",
                "top1_vs_best_profile_quality_gap",
                "logit_quality_aligned",
            ):
                row[field] = UNAVAILABLE

        selected_actor_values = _actor_internal_values_for_candidate(
            actor_internal_tensors=actor_internal_tensors,
            tls_index=tls_index,
            candidate_index=selected,
        )
        top1_actor_values = _actor_internal_values_for_candidate(
            actor_internal_tensors=actor_internal_tensors,
            tls_index=tls_index,
            candidate_index=int(row.get("top1_candidate_idx")) if row.get("top1_candidate_idx") != "" else -1,
        )
        selected_compact_values = {
            name: selected_actor_values[name]
            for name in COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES
            if name in selected_actor_values
        }
        top1_compact_values = {
            name: top1_actor_values[name]
            for name in COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES
            if name in top1_actor_values
        }
        compact_candidates = []
        for candidate_index in valid:
            values = _actor_internal_values_for_candidate(
                actor_internal_tensors=actor_internal_tensors,
                tls_index=tls_index,
                candidate_index=int(candidate_index),
            )
            readiness = _num(values.get("release_readiness"))
            if readiness is not None:
                compact_candidates.append((int(candidate_index), float(readiness)))
        best_compact = max(compact_candidates, key=lambda item: item[1]) if compact_candidates else None
        row["compact_summary_available"] = "yes" if selected_compact_values else "no"
        row["compact_summary_version"] = (
            COMPACT_CANDIDATE_TRAFFIC_SUMMARY_VERSION if selected_compact_values else UNAVAILABLE
        )
        _write_prefixed_values(
            row,
            prefix="selected_",
            values=selected_compact_values,
            names=COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES,
        )
        _write_prefixed_values(
            row,
            prefix="top1_",
            values=top1_compact_values,
            names=COMPACT_CANDIDATE_TRAFFIC_SUMMARY_FIELD_NAMES,
        )
        selected_readiness = _num(selected_compact_values.get("release_readiness"))
        if best_compact is not None:
            best_idx, best_readiness = best_compact
            row["best_release_readiness_candidate_idx"] = int(best_idx)
            row["best_release_readiness"] = clean_number(best_readiness)
            row["selected_vs_best_release_readiness_gap"] = (
                clean_number(float(selected_readiness) - float(best_readiness))
                if selected_readiness is not None
                else UNAVAILABLE
            )
            row["selected_is_best_release_readiness"] = "yes" if int(selected) == int(best_idx) else "no"
        else:
            row["best_release_readiness_candidate_idx"] = UNAVAILABLE
            row["best_release_readiness"] = UNAVAILABLE
            row["selected_vs_best_release_readiness_gap"] = UNAVAILABLE
            row["selected_is_best_release_readiness"] = UNAVAILABLE

        selected_q_values = _candidate_feature_values(
            features=cand_feat_np,
            tls_index=tls_index,
            candidate_index=selected,
            expected_names=candidate_feature_name_list,
            provided_names=candidate_feature_name_list,
        )
        top1_q_values = _candidate_feature_values(
            features=cand_feat_np,
            tls_index=tls_index,
            candidate_index=row.get("top1_candidate_idx"),
            expected_names=candidate_feature_name_list,
            provided_names=candidate_feature_name_list,
        )
        selected_neighbor_values = _candidate_context_values(
            context=candidate_context_np,
            tls_index=tls_index,
            candidate_index=selected,
            expected_names=ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES,
            provided_names=candidate_context_field_name_list,
        )
        top1_neighbor_values = _candidate_context_values(
            context=candidate_context_np,
            tls_index=tls_index,
            candidate_index=row.get("top1_candidate_idx"),
            expected_names=ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES,
            provided_names=candidate_context_field_name_list,
        )
        selected_movement_values = _served_movement_token_means(
            movement_tokens=movement_tokens_np,
            relation=relation_np,
            token_mask=token_mask_np,
            tls_index=tls_index,
            candidate_index=selected,
            expected_names=movement_token_field_name_list,
            provided_names=movement_token_field_name_list,
        )
        top1_movement_values = _served_movement_token_means(
            movement_tokens=movement_tokens_np,
            relation=relation_np,
            token_mask=token_mask_np,
            tls_index=tls_index,
            candidate_index=row.get("top1_candidate_idx"),
            expected_names=movement_token_field_name_list,
            provided_names=movement_token_field_name_list,
        )
        module_applicable = bool(selected_q_values is not None and selected_neighbor_values is not None and selected_movement_values is not None)
        missing_parts = []
        if selected_q_values is None:
            missing_parts.append("qkv8_candidate_features_unavailable")
        if selected_neighbor_values is None:
            missing_parts.append("neighbor_context_unavailable")
        if selected_movement_values is None:
            missing_parts.append("served_movement_tokens_unavailable")
        row["all_candidate_module_json"] = _all_candidate_module_payload(
            ranked=ranked,
            selected=selected,
            phase_row=phase_row,
            logit_row=logit_row,
            probs=probs,
            cand_feat_np=cand_feat_np,
            candidate_feature_name_list=candidate_feature_name_list,
            movement_tokens_np=movement_tokens_np,
            movement_token_field_name_list=movement_token_field_name_list,
            relation_np=relation_np,
            token_mask_np=token_mask_np,
            candidate_context_np=candidate_context_np,
            candidate_context_field_name_list=candidate_context_field_name_list,
            candidate_phase_debug_rows=candidate_phase_debug_rows,
            actor_internal_tensors=actor_internal_tensors,
            tls_index=tls_index,
        )
        row["module_probe_version"] = QKV8_MODULE_PROBE_VERSION
        row["module_probe_applicable"] = "yes" if module_applicable else "no"
        row["module_probe_unavailable_reason"] = ";".join(missing_parts)
        row["qkv8_candidate_feature_names"] = _json_list(candidate_feature_name_list)
        row["qkv8_movement_token_field_names"] = _json_list(movement_token_field_name_list)
        row["qkv8_neighbor_context_field_names"] = _json_list(candidate_context_field_name_list)
        _write_prefixed_values(row, prefix="selected_q_", values=selected_q_values, names=candidate_feature_name_list)
        _write_prefixed_values(row, prefix="top1_q_", values=top1_q_values, names=candidate_feature_name_list)
        _write_prefixed_values(row, prefix="selected_", values=selected_neighbor_values, names=ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES)
        _write_prefixed_values(row, prefix="top1_", values=top1_neighbor_values, names=ONE_HOP_NEIGHBOR_CONTEXT_FIELD_NAMES)
        _write_served_movement_values(row, prefix="selected_served_movement_", values=selected_movement_values, names=movement_token_field_name_list)
        _write_served_movement_values(row, prefix="top1_served_movement_", values=top1_movement_values, names=movement_token_field_name_list)
        row["selected_vs_top1_q_l1_gap"] = _l1_gap(selected_q_values, top1_q_values, candidate_feature_name_list)
        row["selected_vs_top1_neighbor_l1_gap"] = _l1_gap(selected_neighbor_values, top1_neighbor_values, candidate_context_field_name_list)
        row["selected_vs_top1_served_movement_l1_gap"] = _l1_gap(selected_movement_values, top1_movement_values, movement_token_field_name_list)

        rows.append({field: row.get(field, "") for field in CANDIDATE_DECISION_SAMPLE_FIELDS})
    return rows


__all__ = [
    "CANDIDATE_DECISION_SAMPLE_FIELDS",
    "QKV8_MODULE_PROBE_VERSION",
    "COMPACT_CANDIDATE_SUMMARY_TRACE_FIELDS",
    "DEFAULT_M12_EVAL_SCENARIOS",
    "DEFAULT_M12_TRAIN_SCENARIOS",
    "_batch_to_tensors",
    "_ensure_reference_dims",
    "_ensure_shared_models",
    "_policy_diagnostics",
    "append_candidate_decision_sample_rows",
    "build_candidate_decision_sample_rows",
    "QKV8_INTERNAL_DEBUG_TRACE_FIELDS",
    "build_trace_rows",
    "collect_multi_tls_observation_batch",
    "compute_local_wait_norm",
    "load_m13_resume_state",
    "save_base_checkpoint",
    "summarize_trace_rows",
]

