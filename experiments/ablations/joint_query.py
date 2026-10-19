"""A process-isolated query-input ablation; never edits the Full implementation."""
import contextlib
import copy

import torch
from torch import nn
from formal_runtime.models.core import (
    DemandAggregationOutput, RelationFunctionalActor,
    RelationalDemandAttention, _relation_masked_mean, masked_attention_pool,
)

VARIANT_NAME = 'wo_joint_query'


class IndependentGroupQueryAttention(RelationalDemandAttention):
    semantic_role = 'own_group_only_query_with_post_attention_fusion'

    @classmethod
    def from_full(cls, source, *, module_seed):
        if not source.adaptive_attention_enabled:
            raise ValueError('w/o-JQ requires the unchanged adaptive attention path')
        # Copy the entire initialized Full block before replacing its sole
        # changed input layer. No RNG drift or changes to common tensors.
        result = copy.deepcopy(source)
        result.__class__ = cls
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(module_seed) * 1000 + 16605)
            first = nn.Linear(source.hidden_dim + 1, source.hidden_dim)
        first = first.to(device=source.query_seed[0].weight.device,
                         dtype=source.query_seed[0].weight.dtype)
        with torch.no_grad():
            first.bias.copy_(source.query_seed[0].bias)
        result.query_seed[0] = first
        return result

    def forward(self, *, movement_tokens, service_role, current_feature):
        if movement_tokens.ndim != 3:
            raise ValueError('movement_tokens must have shape [N,T,F]')
        candidate_mask = service_role.candidate_mask.bool()
        if tuple(current_feature.shape) != tuple(candidate_mask.shape):
            raise ValueError('current_feature must have shape [N,K]')
        if tuple(service_role.relation_context.shape[:3]) != tuple(service_role.served_mask.shape):
            raise ValueError('relation context and masks must share [N,K,T]')
        if tuple(movement_tokens.shape[:2]) != (int(candidate_mask.shape[0]), int(service_role.served_mask.shape[2])):
            raise ValueError('movement token cardinality must match the relation output')
        movement_embedding = self.movement_encoder(movement_tokens.float())
        movement = movement_embedding[:, None].expand(-1, candidate_mask.shape[1], -1, -1)
        conditioned = movement + service_role.relation_context.to(movement)
        served_mask = service_role.served_mask.to(movement.device).bool()
        unserved_mask = service_role.unserved_mask.to(movement.device).bool()
        served_mean = _relation_masked_mean(conditioned, served_mask)
        unserved_mean = _relation_masked_mean(conditioned, unserved_mask)
        current = current_feature[..., None].to(movement)
        # These are two independent activations of the SAME MLP. Sharing
        # parameters does not transmit opposite-group live demand.
        served_seed = self.query_seed(torch.cat([served_mean, current], dim=-1))
        unserved_seed = self.query_seed(torch.cat([unserved_mean, current], dim=-1))
        served_query = (self.served_query_projection(served_seed) + self.served_query_bias)[..., None, :]
        unserved_query = (self.unserved_query_projection(unserved_seed) + self.unserved_query_bias)[..., None, :]
        keys = self.key_projection(conditioned)
        values = self.value_projection(conditioned)
        served_context, served_weights = masked_attention_pool(
            query=served_query, keys=keys, values=values, mask=served_mask)
        unserved_context, unserved_weights = masked_attention_pool(
            query=unserved_query, keys=keys, values=values, mask=unserved_mask)
        embedding = self.fusion(torch.cat([
            served_context, unserved_context, served_context - unserved_context,
            served_context * unserved_context,
        ], dim=-1))
        embedding = torch.where(candidate_mask[..., None].to(movement.device), embedding, torch.zeros_like(embedding))
        return DemandAggregationOutput(
            candidate_embedding=embedding,
            # Legacy diagnostic only; not used by the scorer or the loss.
            # In this ablation this field denotes the served branch seed.
            candidate_query_seed=served_seed,
            served_query=served_query.squeeze(2), unserved_query=unserved_query.squeeze(2),
            served_context=served_context, unserved_context=unserved_context,
            served_attention_weights=served_weights, unserved_attention_weights=unserved_weights,
        )


class IndependentQueryActor(RelationFunctionalActor):
    actor_arch = 'relation_functional_actor_v169_wo_joint_query'

    def __init__(self, **kwargs):
        if kwargs.get('variant') != 'full':
            raise ValueError('w/o-JQ cannot be combined with another ablation')
        super().__init__(**kwargs)
        self.ra.rd = IndependentGroupQueryAttention.from_full(self.ra.rd, module_seed=self.module_seed)

    def runtime_diagnostics(self):
        return {**super().runtime_diagnostics(), 'experiment_variant': VARIANT_NAME,
                'query_scope': 'own_group_only', 'post_attention_fusion': True}


@contextlib.contextmanager
def actor_factory_scope(trainer, *, enabled=True):
    """Private single-process factory switch, restored even after failure."""
    original = trainer.RelationFunctionalActor
    if enabled:
        trainer.RelationFunctionalActor = IndependentQueryActor
    try:
        yield
    finally:
        trainer.RelationFunctionalActor = original
