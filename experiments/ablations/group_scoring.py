"""Independent aggregation/scoring interventions for the three BCJ mechanism ablations."""
import math
import torch
from torch import nn
from formal_runtime.models.core import (
    DemandAggregationOutput, MovementEncoder, masked_attention_pool,
    _uniform_mask_weights, FeatureBasedIndependentCandidateUtility,
)

def _fuse(movement, relation_context, module):
    if relation_context is None:
        return movement
    role = relation_context.to(device=movement.device, dtype=movement.dtype)
    mode = getattr(module, "bcj_fusion_mode", "full")
    if mode == "no_role_embedding":
        return movement
    if mode == "concat_linear":
        return module.bcj_projection(torch.cat((movement, role), dim=-1))
    return movement + role

class UniformGroupedDemandAggregation(nn.Module):
    aggregation_scope="grouped"
    group_fusion_enabled=True
    attention_enabled=False
    def __init__(self, *, movement_token_dim:int, hidden_dim:int):
        super().__init__()
        self.hidden_dim=int(hidden_dim)
        self.movement_encoder=MovementEncoder(movement_token_dim=movement_token_dim, hidden_dim=hidden_dim)
        self.value_projection=nn.Linear(hidden_dim,hidden_dim)
        self.fusion=nn.Sequential(nn.Linear(4*hidden_dim,hidden_dim),nn.ReLU(),nn.LayerNorm(hidden_dim))
    def forward(self, *, movement_tokens, service_role, current_feature):
        n,k,t=service_role.served_mask.shape
        movement=self.movement_encoder(movement_tokens.float())[:,None,:,:].expand(-1,k,-1,-1)
        conditioned=_fuse(movement,service_role.relation_context,self)
        served=service_role.served_mask.bool()
        unserved=service_role.unserved_mask.bool()
        values=self.value_projection(conditioned)
        sw=_uniform_mask_weights(served,values.dtype)
        uw=_uniform_mask_weights(unserved,values.dtype)
        sc=(values*sw[...,None]).sum(2)
        uc=(values*uw[...,None]).sum(2)
        sc=torch.where(served.any(2)[...,None],sc,torch.zeros_like(sc))
        uc=torch.where(unserved.any(2)[...,None],uc,torch.zeros_like(uc))
        emb=self.fusion(torch.cat((sc,uc,sc-uc,sc*uc),dim=-1))
        emb=torch.where(service_role.candidate_mask[...,None],emb,torch.zeros_like(emb))
        return DemandAggregationOutput(
            candidate_embedding=emb,candidate_query_seed=(sc+uc),
            served_query=sc,unserved_query=uc,served_context=sc,unserved_context=uc,
            served_attention_weights=sw,unserved_attention_weights=uw,
            aggregation_scope="grouped",group_fusion_enabled=True,
            global_context=None,global_attention_weights=None)

class UngroupedDemandAttention(nn.Module):
    aggregation_scope="global"
    group_fusion_enabled=False
    attention_enabled=True
    def __init__(self, *, movement_token_dim:int, hidden_dim:int):
        super().__init__()
        self.hidden_dim=int(hidden_dim)
        self.movement_encoder=MovementEncoder(movement_token_dim=movement_token_dim, hidden_dim=hidden_dim)
        self.key_projection=nn.Linear(hidden_dim,hidden_dim,bias=True)
        self.value_projection=nn.Linear(hidden_dim,hidden_dim)
        self.query_projection=nn.Linear(4*hidden_dim+1,hidden_dim)
        self.query_bias=nn.Parameter(torch.zeros(hidden_dim))
        self.global_fusion=nn.Sequential(nn.Linear(hidden_dim+1,hidden_dim),nn.ReLU(),nn.LayerNorm(hidden_dim))
    def forward(self, *, movement_tokens, service_role, current_feature):
        n,k,t=service_role.served_mask.shape
        token_mask=(service_role.served_mask|service_role.unserved_mask).any(dim=1)
        movement=self.movement_encoder(movement_tokens.float())
        expanded=movement[:,None,:,:].expand(-1,k,-1,-1)
        conditioned=_fuse(expanded,service_role.relation_context,self)
        seed=(movement*token_mask[...,None].to(movement.dtype)).sum(1)/token_mask.sum(1,keepdim=True).clamp_min(1).to(movement.dtype)
        seed=seed[:,None,:].expand(-1,k,-1)
        qin=torch.cat((seed,torch.zeros_like(seed),torch.zeros_like(seed),torch.zeros_like(seed),current_feature[...,None].to(seed.dtype)),dim=-1)
        query=(self.query_projection(qin)+self.query_bias)[...,None,:]
        keys=self.key_projection(conditioned)
        values=self.value_projection(conditioned)
        mask=token_mask[:,None,:].expand(-1,k,-1)
        context,weights=masked_attention_pool(query=query,keys=keys,values=values,mask=mask)
        emb=self.global_fusion(torch.cat((context,current_feature[...,None].to(context.dtype)),dim=-1))
        emb=torch.where(service_role.candidate_mask[...,None],emb,torch.zeros_like(emb))
        return DemandAggregationOutput(
            candidate_embedding=emb,candidate_query_seed=query.squeeze(2),
            served_query=None,unserved_query=None,served_context=None,unserved_context=None,
            served_attention_weights=None,unserved_attention_weights=None,
            aggregation_scope="global",group_fusion_enabled=False,
            global_context=context,global_attention_weights=weights)

def replace_aggregation(actor, mode):
    if mode=="grouped_uniform":
        new=UniformGroupedDemandAggregation(movement_token_dim=actor.movement_token_dim,hidden_dim=actor.hidden_dim)
    elif mode=="ungrouped_attention":
        new=UngroupedDemandAttention(movement_token_dim=actor.movement_token_dim,hidden_dim=actor.hidden_dim)
    elif mode=="grouped_attention":
        return actor
    else: raise ValueError(mode)
    old=actor.ra.rd
    for name in ("bcj_fusion_mode","bcj_projection"):
        if hasattr(old,name): setattr(new,name,getattr(old,name))
    actor.ra.rd=new
    actor.aggregation_mode=mode
    return actor

def install_scoring_variant(actor, mode):
    if mode=="current_relative": return actor
    if mode!="independent": raise ValueError(mode)
    actor.rc=FeatureBasedIndependentCandidateUtility(hidden_dim=actor.hidden_dim)
    actor.scoring_mode=mode
    return actor
