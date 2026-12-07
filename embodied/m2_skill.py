"""Hierarchical skill-conditioned state policy, not end-to-end ACT."""
import numpy as np
import torch
from torch import nn
from embodied.m1 import SKILLS
from embodied.m2 import StateChunkTransformer,normalize_state,examples
from embodied.m2_diagnosis import phases

class SkillTransformer(StateChunkTransformer):
    def __init__(self):
        super().__init__();self.input=nn.Linear(34,128)

def skill_input(obs,goal,stats,skill):
    return np.concatenate((normalize_state(obs,goal,stats),np.eye(6,dtype='float32')[skill]),axis=-1)

def labelled_dataset(episodes,stats):
    x,y,mask=examples(episodes,stats)
    mapping={'approach':0,'pick':1,'lift':2,'transport':3,'release':4,'retreat':5}
    labels=[];cross=[]
    for e in episodes:
        phase=phases(e);ids=np.array([mapping[p] for p in phase])
        labels.extend(ids)
        cross.extend([bool(np.any(ids[i:min(i+8,len(ids))]!=ids[i])) for i in range(len(ids))])
    labels=torch.tensor(labels)
    return torch.cat((x,torch.eye(6)[labels]),1),y,mask,labels,np.array(cross)

class SkillOracle:
    """Only runtime simulator state and known plan; never expert phase/time."""
    def __init__(self):self.skill=0;self.skill_steps=0;self.done=False
    def reached(self,e):
        o=e.obs['observation'];goal=e.obs['desired_goal'];s=self.skill
        if s==0:return np.linalg.norm(o[:3]-(o[3:6]+[0,0,.1]))<.02
        if s==1:return bool(e.grasped())
        if s==2:return bool(e.grasped() and o[5]>e.height+.06)
        if s==3:return bool(e.grasped() and np.linalg.norm(o[3:6]-goal)<.04)
        if s==4:return bool(e.success())
        return bool(e.success() and np.linalg.norm(o[:3]-e.home)<.02)
    def after_action(self,e):
        self.skill_steps+=1
        if self.reached(e):
            old=self.skill
            if old==5:self.done=True
            else:self.skill+=1;self.skill_steps=0
            return {'event':'complete','skill':SKILLS[old],'reason':'runtime_physical_subgoal_oracle'}
        if self.skill_steps>=100:return {'event':'timeout','skill':SKILLS[self.skill],'reason':'100 step skill limit'}
        return None
