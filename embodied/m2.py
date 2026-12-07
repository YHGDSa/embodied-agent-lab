"""Deterministic state-only action-chunk model; not ACT/CVAE/visual policy."""
import numpy as np
import torch
from torch import nn

K=8
class StateChunkTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(28,128)
        self.position=nn.Parameter(torch.randn(1,K,128)*.02)
        layer=nn.TransformerEncoderLayer(128,4,256,dropout=0.,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,4))
    def forward(self,x):
        return self.output(self.encoder(self.input(x)[:,None,:]+self.position))

def masked_loss(pred,target,mask):
    return ((pred-target).square()*mask[:,:,None]).sum()/(mask.sum()*pred.shape[-1]).clamp_min(1)

def statistics(episodes):
    x=np.concatenate([np.concatenate((e['obs'],e['goal']),axis=1) for e in episodes])
    a=np.concatenate([e['action'] for e in episodes])
    return {'x_mean':x.mean(0).astype('float32'),'x_std':np.maximum(x.std(0),1e-6).astype('float32'),
            'a_mean':a.mean(0).astype('float32'),'a_std':np.maximum(a.std(0),1e-6).astype('float32')}


def normalize_features(features,stats):
    """Match original saved float64 expert inputs: subtract/divide FIRST, cast LAST."""
    raw=np.asarray(features,dtype=np.float64)
    return ((raw-stats['x_mean'])/stats['x_std']).astype(np.float32)

def normalize_state(obs,goal,stats):
    return normalize_features(np.concatenate((obs,goal),axis=-1),stats)

def decode_actions(pred,stats):
    raw=pred*stats['a_std']+stats['a_mean']
    return np.clip(raw,-1,1),raw

def rollout_chunk(model,stats,obs,goal):
    x=normalize_state(obs,goal,stats)
    with torch.inference_mode():
        pred=model(torch.as_tensor(x,device=next(model.parameters()).device)[None])[0].cpu().numpy()
    action,raw=decode_actions(pred,stats)
    return action,raw,x

def examples(episodes,stats):
    xs=[]; ys=[]; masks=[]
    for e in episodes:
        x=np.concatenate((e['obs'],e['goal']),axis=1)
        actions=(e['action']-stats['a_mean'])/stats['a_std']
        for i in range(len(x)):
            length=min(K,len(x)-i)
            target=np.zeros((K,4),dtype='float32'); target[:length]=actions[i:i+length]
            mask=np.arange(K)<length
            xs.append(normalize_features(x[i],stats)); ys.append(target); masks.append(mask)
    return tuple(torch.from_numpy(np.array(v,dtype='float32')) for v in (xs,ys,masks))
