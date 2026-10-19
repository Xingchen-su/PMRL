from __future__ import annotations
"""Merged training implementation: readable source sections."""

# ===== original module: relation_optimizer.py =====
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

import torch

from formal_runtime.models.core import RelationFunctionalActor


def _gradient_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    squared = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        if not bool(torch.isfinite(gradient).all().cpu().item()):
            return float("nan")
        squared += float(gradient.double().square().sum().cpu().item())
    return math.sqrt(squared)


class OwnedRelationOptimizer:
    contract = "v169_owned_relation_optimizer_v2"

    def __init__(self, actor: RelationFunctionalActor, *, learning_rate: float,
                 max_grad_norm: float, adam_eps: float = 1.0e-8) -> None:
        self.actor = actor
        self.max_grad_norm = float(max_grad_norm)
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be finite and positive")
        raw = actor.relation_parameter_groups()
        self.groups: Dict[str, List[torch.nn.Parameter]] = {
            name: [parameter for parameter in parameters if parameter.requires_grad]
            for name, parameters in raw.items()
        }
        seen: Set[int] = set()
        for name, parameters in self.groups.items():
            ids = {id(parameter) for parameter in parameters}
            if seen & ids:
                raise ValueError("V169 optimizer groups overlap at {}".format(name))
            seen |= ids
        if seen != {id(parameter) for parameter in actor.parameters() if parameter.requires_grad}:
            raise ValueError("V169 optimizer ownership must equal trainable actor parameters")
        self.policy_parameters = list(actor.policy_parameters())
        if {id(parameter) for parameter in self.policy_parameters} != seen:
            raise ValueError("V169 policy order must cover exactly owned parameters")
        self.adam_eps = float(adam_eps)
        self.learning_rate = float(learning_rate)
        self.betas = (0.9, 0.999)
        self.weight_decay = 0.0
        self.amsgrad = False
        # V165 C0 applies one Adam optimizer and one global Actor clip to the
        # active policy parameters. RA/RC/native groups remain diagnostic
        # ownership partitions, not separate clipping/update math.
        self.optimizer = torch.optim.Adam(
            [{"params": self.policy_parameters, "name": "policy"}],
            lr=self.learning_rate,
            betas=self.betas,
            eps=self.adam_eps,
            weight_decay=self.weight_decay,
            amsgrad=self.amsgrad,
        )
        self.policy_gradient_step_count = 0
        self.factual_gradient_step_count = 0
        self.ema_update_count = 0
        self.ema_parameter_change_step_count = 0
        self.factual_updates_enabled = False
        self.ema_updates_enabled = False
        self.last_policy_gradient_abs_sum = 0.0
        self.max_policy_gradient_abs_sum = 0.0
        self.last_factual_gradient_abs_sum = 0.0
        self.max_factual_gradient_abs_sum = 0.0
        self.last_ema_parameter_delta_abs_sum = 0.0
        self.max_ema_parameter_delta_abs_sum = 0.0
        for name, parameters in self.groups.items():
            for parameter in parameters:
                setattr(parameter, "_v169_owned_group", name)

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def owned_parameter_ids(self) -> Set[int]:
        return {id(parameter) for parameters in self.groups.values() for parameter in parameters}

    def clip_owned_gradients(self) -> Dict[str, Dict[str, Any]]:
        before_by_group = {name: _gradient_norm(parameters) for name, parameters in self.groups.items()}
        before_total = _gradient_norm(self.policy_parameters)
        if not math.isfinite(before_total):
            raise FloatingPointError("non-finite V169 Actor gradient")
        with_grad = [parameter for parameter in self.policy_parameters if parameter.grad is not None]
        if with_grad:
            torch.nn.utils.clip_grad_norm_(with_grad, max_norm=self.max_grad_norm, error_if_nonfinite=True)
        report: Dict[str, Dict[str, Any]] = {}
        for name, parameters in self.groups.items():
            before = before_by_group[name]
            after = _gradient_norm(parameters)
            report[name] = {
                "norm_before": before, "norm_after": after,
                "clipped": bool(before_total > self.max_grad_norm),
                "parameters_with_grad": sum(parameter.grad is not None for parameter in parameters),
            }
        self.last_clip_scope = "all_owned_actor_parameters_once"
        self.last_clip_norm_before = before_total
        self.last_clip_norm_after = _gradient_norm(self.policy_parameters)
        return report

    def state_element_counts(self) -> Dict[str, int]:
        return {
            name: sum(
                int(value.numel()) if isinstance(value, torch.Tensor) else 1
                for parameter in parameters
                for value in self.optimizer.state.get(parameter, {}).values()
            )
            for name, parameters in self.groups.items()
        }

    def step(self, loss: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        if loss is not None:
            self.zero_grad(set_to_none=True)
            loss.backward()
        clipping = self.clip_owned_gradients()
        self.last_policy_gradient_abs_sum = sum(
            float(parameter.grad.detach().abs().sum().item())
            for parameters in self.groups.values() for parameter in parameters
            if parameter.grad is not None
        )
        self.max_policy_gradient_abs_sum = max(
            self.max_policy_gradient_abs_sum, self.last_policy_gradient_abs_sum
        )
        if self.last_policy_gradient_abs_sum > 0.0:
            self.policy_gradient_step_count += 1
        self.optimizer.step()
        states = self.state_element_counts()
        return {
            "committed": True,
            "groups": {
                name: {**clipping[name], "state_elements": states[name]}
                for name in self.groups
            },
        }

    def owned_parameter_count(self) -> int:
        return sum(parameter.numel() for parameters in self.groups.values() for parameter in parameters)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(), "contract": self.contract,
            "max_grad_norm": self.max_grad_norm, "group_names": tuple(self.groups),
            "optimizer_contract": self.optimizer_contract(),
            "gradient_evidence": {
                "policy_gradient_step_count": self.policy_gradient_step_count,
                "last_policy_gradient_abs_sum": self.last_policy_gradient_abs_sum,
                "max_policy_gradient_abs_sum": self.max_policy_gradient_abs_sum,
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if str(state.get("contract", "")) != self.contract:
            raise ValueError("V169 optimizer contract mismatch")
        if tuple(state["group_names"]) != tuple(self.groups):
            raise ValueError("V169 optimizer group names do not match checkpoint")
        self.optimizer.load_state_dict(state["optimizer"])
        evidence = dict(state.get("gradient_evidence", {}))
        self.policy_gradient_step_count = int(evidence.get("policy_gradient_step_count", 0))
        self.last_policy_gradient_abs_sum = float(evidence.get("last_policy_gradient_abs_sum", 0.0))
        self.max_policy_gradient_abs_sum = float(evidence.get("max_policy_gradient_abs_sum", 0.0))

    def optimizer_contract(self) -> Dict[str, Any]:
        return {
            "optimizer_type": type(self.optimizer).__name__,
            "learning_rate": self.learning_rate,
            "eps": self.adam_eps,
            "betas": self.betas,
            "weight_decay": self.weight_decay,
            "amsgrad": self.amsgrad,
            "parameter_group_count": len(self.optimizer.param_groups),
            "parameter_group_order": (str(self.optimizer.param_groups[0].get("name", "")),),
            "clip_scope": getattr(self, "last_clip_scope", "all_owned_actor_parameters_once"),
            "scheduler": None,
            "mixed_precision": False,
        }


__all__ = ["OwnedRelationOptimizer"]

