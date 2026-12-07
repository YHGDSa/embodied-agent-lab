"""Read-only fixed checkpoint diagnostics; adapters extracted from actual rollout source."""
import ast
from pathlib import Path
import numpy as np
import torch

def rollout_adapter(model,stats,obs,goal):
    # Frozen Pilot/dignosis_v1 adapter. Do not follow later source changes.
    x=(np.r_[obs,goal].astype('float32')-stats['x_mean'])/stats['x_std']
    with torch.inference_mode():pred=model(torch.tensor(x,device='cuda')[None])
    raw=pred[0,0].cpu().numpy()*stats['a_std']+stats['a_mean']
    return np.clip(raw,-1,1),raw,x


def phases(d):
    i=0;labels=[];obs=d['obs'];goal=d['goal'][0];height=obs[0,5];home=obs[0,:3]
    def move(target,grip,label):
        nonlocal i
        for _ in range(65):
            expected=np.r_[np.clip((target-obs[i,:3])*6,-1,1),grip]
            np.testing.assert_allclose(d['action'][i],expected,rtol=0,atol=1e-12)
            labels.append(label);i+=1
            if np.linalg.norm(d['next_obs'][i-1,:3]-target)<.008:return
        raise RuntimeError('expert move reconstruction failed')
    def hold(target,grip,n,label):
        nonlocal i
        for _ in range(n):
            np.testing.assert_allclose(d['action'][i],np.r_[np.clip((target-obs[i,:3])*6,-1,1),grip],rtol=0,atol=1e-12)
            labels.append(label);i+=1
    move(obs[0,3:6]+[0,0,.1],1,'approach')
    obj=obs[i,3:6].copy();move(obj,1,'pick');hold(obj,-1,18,'pick')
    move(obs[i,:3]+[0,0,.12],-1,'lift')
    move(np.array([goal[0],goal[1],height+.12]),-1,'transport');move(goal+[0,0,.008],-1,'transport')
    hold(goal+[0,0,.008],1,24,'release')
    move(obs[i,:3]+[0,0,.1],1,'retreat');move(home,1,'retreat')
    assert i==len(obs)
    return np.array(labels)

def feature_names():
    return ([f'gripper_position_{c}' for c in 'xyz']+[f'object_position_{c}' for c in 'xyz']+
            [f'object_relative_position_{c}' for c in 'xyz']+['finger_left','finger_right']+
            [f'object_rotation_{c}' for c in 'xyz']+[f'object_relative_velocity_{c}' for c in 'xyz']+
            [f'object_angular_velocity_{c}' for c in 'xyz']+[f'gripper_velocity_{c}' for c in 'xyz']+
            ['finger_velocity_left','finger_velocity_right']+[f'goal_{c}' for c in 'xyz'])
