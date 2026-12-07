"""Bounded integrated M2 training; no API, no historical artifact writes."""
import numpy as np
import torch
from torch import nn
from embodied.m2 import StateChunkTransformer,normalize_state,examples

class HistoryMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(60,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,32))
    def forward(self,x):return self.net(x).reshape(-1,8,4)

def weighted_l1(pred,target,mask):
    error=(pred-target).abs()
    def part(e,m):return (e*m[:,:,None]).sum()/(m.sum()*4).clamp_min(1)
    return .7*part(error[:,:1],mask[:,:1])+.3*part(error[:,1:],mask[:,1:])

def history_features(obs,goal,stats,previous_obs,previous_goal,previous_action):
    return np.concatenate((normalize_state(obs,goal,stats),normalize_state(previous_obs,previous_goal,stats),
          ((np.asarray(previous_action,dtype=np.float64)-stats['a_mean'])/stats['a_std']).astype('float32')),axis=-1)

def dataset(episodes,stats,history=False):
    x,y,mask=examples(episodes,stats)
    if history:
        inputs=[]
        for e in episodes:
            prev_obs=np.concatenate((e['obs'][:1],e['obs'][:-1]))
            prev_goal=np.concatenate((e['goal'][:1],e['goal'][:-1]))
            prev_action=np.concatenate((np.zeros((1,4)),e['action'][:-1]))
            inputs.append(history_features(e['obs'],e['goal'],stats,prev_obs,prev_goal,prev_action))
        x=torch.from_numpy(np.concatenate(inputs))
    return x,y,mask
