"""Minimal, auditable contract for the effective-decision-event ablation."""
from __future__ import annotations
from contextlib import contextmanager
import torch
from formal_runtime.training.core import V169_RELATION_VARIANT

VARIANT_NAME = "wo_effective_event"
RUNTIME_CANDIDATE_STRUCTURE_VARIANT = V169_RELATION_VARIANT


def training_overrides() -> dict[str, object]:
    return {
        "runtime_candidate_structure_variant": RUNTIME_CANDIDATE_STRUCTURE_VARIANT,
        "decision_eligibility_mode": "off",
        "enable_decision_eligibility_mask": False,
        "learning_action_source": "actor_requested",
        "effective_decision_event": False,
    }


def validate_effective_event_ablation_contract(**flags: bool) -> None:
    required = (
        "actor_architecture_unchanged",
        "candidate_schema_unchanged",
        "reward_weights_unchanged",
        "execution_unchanged",
        "hyperparameters_unchanged",
    )
    missing = [name for name in required if name not in flags]
    if missing:
        raise ValueError(f"missing contract flags: {', '.join(missing)}")
    changed = [name for name in required if not bool(flags[name])]
    if changed:
        raise ValueError(
            "effective-event ablation permits only event/update semantics changes; "
            f"changed flags: {', '.join(changed)}"
        )


__all__ = ["VARIANT_NAME", "RUNTIME_CANDIDATE_STRUCTURE_VARIANT", "training_overrides", "validate_effective_event_ablation_contract"]


@contextmanager
def ordinary_step_runtime(episode, evidence):
    """Scoped step-PPO semantics; native dispatch and legal masks are untouched.

    Execution overrides are environment dynamics, not reasons to discard a
    sampled request. Every active row is sampled, including singleton action
    distributions. The context covers evaluation too, with the same executor.
    """
    names = ("build_native_transition_actor_eligibility_mask",
             "_build_v83_clean_actor_loss_mask", "_build_unified_actor_eligibility_masks",
             "_uses_actor_decision_event", "_uses_closed_event_loss_counts")
    saved = {name: getattr(episode, name) for name in names}
    counts = {"step_sampling_rows": 0, "step_loss_rows": 0}

    def eligible(**kwargs):
        physical, diagnostics = saved[names[0]](**kwargs)
        mask = torch.ones_like(physical, dtype=torch.bool)
        counts["step_sampling_rows"] += mask.numel()
        return mask, {**diagnostics, "actor_eligible_tls_count": mask.numel(),
                      "actor_sampled_tls_count": mask.numel()}

    def step_mask(**kwargs):
        mask = kwargs["agent_mask"].bool().reshape(-1).clone()
        legal = kwargs.get("selected_action_legal_mask")
        if legal is not None and not bool(legal.bool()[mask].all()):
            raise RuntimeError("step PPO sampled an illegal candidate")
        counts["step_loss_rows"] += int(mask.sum())
        return mask, {"actor_loss_valid_count": int(mask.sum()),
                      "critic_loss_valid_count": int(mask.sum())}

    def unified(**kwargs):
        mask = kwargs["agent_mask"].bool().reshape(-1).clone()
        for name in ("clean_actor_loss_mask", "learning_action_valid_mask", "actor_eligibility_mask"):
            if not bool(kwargs[name].bool().reshape(-1)[mask].all()):
                raise RuntimeError(f"step PPO lost active samples: {name}")
        return {"actor_loss_mask": mask, "selected_candidate_advantage_loss_mask": mask,
                "actor_loss_valid_count": int(mask.sum())}

    episode.build_native_transition_actor_eligibility_mask = eligible
    episode._build_v83_clean_actor_loss_mask = step_mask
    episode._build_unified_actor_eligibility_masks = unified
    episode._uses_actor_decision_event = lambda variant: False if variant == V169_RELATION_VARIANT else saved["_uses_actor_decision_event"](variant)
    episode._uses_closed_event_loss_counts = lambda variant: False if variant == V169_RELATION_VARIANT else saved["_uses_closed_event_loss_counts"](variant)
    try:
        yield
    finally:
        for name, function in saved.items():
            setattr(episode, name, function)
        evidence.update(counts)
        evidence["step_semantics_revision"] = "r2_all_requests_dense_gae"


def audit_step_rollout(episode, actor, rollout, evidence):
    """Fail closed before any optimizer step if behavior likelihoods mismatch."""
    maximum = 0.0
    sample_count = 0
    with torch.no_grad():
        for item in rollout:
            active = item["agent_mask"].bool()
            if not torch.equal(item["learning_action_valid_mask"].bool(), active):
                raise RuntimeError("step PPO update mask differs from active step samples")
            device = next(actor.parameters()).device
            tensors = dict(item)
            tensors["cand_mask"] = item["actor_cand_mask"]
            logits = episode.extract_logits(actor(**episode._actor_kwargs_for_tensors(actor, tensors, device=device)))
            selection_mask = item["cand_mask"].to(device).bool()
            logits = logits.masked_fill(~selection_mask, float("-inf"))
            new_logp = logits.log_softmax(-1).gather(1, item["learning_action_idx"].to(device)[:, None]).squeeze(1)
            old_logp = item["rollout_selected_logprob"].to(device)
            diff = (new_logp - old_logp)[active.to(device)].abs()
            if not bool(torch.isfinite(diff).all()) or (diff.numel() and float(diff.max()) > 2e-5):
                raise RuntimeError(f"step PPO behavior/recompute mismatch: {float(diff.max())}")
            maximum = max(maximum, float(diff.max()) if diff.numel() else 0.0)
            sample_count += int(active.sum())
    evidence["step_logprob_max_abs_error"] = max(evidence.get("step_logprob_max_abs_error", 0.0), maximum)
    evidence["step_audited_rows"] = evidence.get("step_audited_rows", 0) + sample_count
    evidence["step_audited_updates"] = evidence.get("step_audited_updates", 0) + 1
