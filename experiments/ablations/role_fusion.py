"""Minimal interventions on Full CSARL bcj, with common initialization preserved."""
import contextlib
import torch
from torch import nn

MODES=('full','no_role_embedding','concat_linear')
AGGREGATION_MODES=('grouped_attention','grouped_uniform','ungrouped_attention')
SCORING_MODES=('current_relative','independent')

def configure_actor(actor, mode, *, aggregation_mode='grouped_attention', scoring_mode='current_relative'):
 if mode not in MODES: raise ValueError(mode)
 if aggregation_mode not in AGGREGATION_MODES: raise ValueError(aggregation_mode)
 if scoring_mode not in SCORING_MODES: raise ValueError(scoring_mode)
 if actor.assignment_mode!='relational' or actor.demand_mode!='live_demand':
  raise ValueError('BCJ experiments require the Full live-demand relational actor')
 actor.bcj_variant=mode
 actor.ra.rd.bcj_fusion_mode=mode
 if mode=='no_role_embedding':
  actor.ra.rs.relation_embedding=None
 elif mode=='concat_linear':
  h=actor.hidden_dim
  # Isolate constructor RNG and explicitly reproduce addition at initialization.
  with torch.random.fork_rng(devices=[]):
   projection=nn.Linear(2*h,h)
  with torch.no_grad():
   identity=torch.eye(h)
   projection.weight.copy_(torch.cat((identity,identity),dim=1))
   projection.bias.zero_()
  actor.ra.rd.bcj_projection=projection
 from experiments.ablations.group_scoring import replace_aggregation, install_scoring_variant
 replace_aggregation(actor, aggregation_mode)
 install_scoring_variant(actor, scoring_mode)
 actor.aggregation_mode=aggregation_mode
 actor.scoring_mode=scoring_mode
 actor.actor_arch='csarl_bcj_'+mode+'_'+aggregation_mode+'_'+scoring_mode
 return actor

@contextlib.contextmanager
def actor_variant_scope(trainer, mode, *, aggregation_mode='grouped_attention', scoring_mode='current_relative'):
 original=trainer.RelationFunctionalActor
 class BCJActor(original):
  def __init__(self,**kwargs):
   super().__init__(**kwargs)
   configure_actor(self,mode,aggregation_mode=aggregation_mode,scoring_mode=scoring_mode)
 trainer.RelationFunctionalActor=BCJActor
 try:yield
 finally:trainer.RelationFunctionalActor=original
