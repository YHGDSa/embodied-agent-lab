import json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from embodied.m1 import Fetch
from embodied.m2 import StateChunkTransformer,examples
from embodied.m2_diagnosis import phases,rollout_adapter,feature_names
from scripts.collect_m2_pilot import advance,save

SOURCE=Path('artifacts/m2/pilot');OUT=Path('artifacts/m2/diagnosis_v1')
def quant(v):
    v=np.asarray(v)
    return {'mean':np.mean(v,axis=0).tolist(),'p50':np.percentile(v,50,axis=0).tolist(),
            'p90':np.percentile(v,90,axis=0).tolist(),'p95':np.percentile(v,95,axis=0).tolist(),'max':np.max(v,axis=0).tolist()}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise RuntimeError('Diagnosis started previously; refusing extra physical probes')
    torch.set_num_threads(4)
    checkpoint=torch.load(SOURCE/'training'/'checkpoint.pt',weights_only=True)
    model=StateChunkTransformer().cuda().eval();model.load_state_dict(checkpoint['model'])
    stats={k:v.numpy() for k,v in checkpoint['statistics'].items()}
    datasets={s:dict(np.load(SOURCE/f'episode_{s}'/'transitions.npz')) for s in range(100,104)}
    stage={s:phases(d) for s,d in datasets.items()}
    windows=[]
    for s,d in datasets.items():
        closing=int(np.where(d['action'][:,3]<0)[0][0])
        for label,t in [('pick',max(0,closing-2)),('lift',int(np.where(stage[s]=='lift')[0][0])),('release',int(np.where(stage[s]=='release')[0][0]))]:
            windows.append({'seed':s,'phase':label,'start':t,'max_learned_steps':20})
    save(OUT/'protocol.json',{'checkpoint':str(SOURCE/'training'/'checkpoint.pt'),'seeds':list(datasets),'windows':windows,
         'learned_steps_limit':240,'K':8,'H':1,'tolerance':1e-9,'phase_method':'offline deterministic reconstruction, validates every expert action to 1e-12; no expert re-execution for labels',
         'window_selection':'first closing command minus2; first lift step; first release step, fixed before probes'})
    comparisons=[];all_rows=[];switches=[]
    with torch.inference_mode():
        for seed,d in datasets.items():
            x,_,_=examples([d],stats)
            off=[];live=[];raws=[];norm=[]
            for i in range(len(x)):
                pred=model(x[i:i+1].cuda())[0,0].cpu().numpy()
                raw=pred*stats['a_std']+stats['a_mean'];off.append(np.clip(raw,-1,1))
                action,raw,z=rollout_adapter(model,stats,d['obs'][i],d['goal'][i])
                live.append(action);raws.append(raw);norm.append(z)
            off=np.array(off);live=np.array(live);raws=np.array(raws);norm=np.array(norm)
            delta=abs(off-live)
            comparisons.append({'seed':seed,'max_action_abs_error':float(delta.max()),'elementwise_exact':bool(np.array_equal(off,live)),
                'normalization_max_abs_error':float(abs(x.numpy()-norm).max()),'action_allclose_1e-6':bool(np.allclose(off,live,rtol=0,atol=1e-6))})
            error=abs(live-d['action'])
            changes=np.r_[0,np.where(stage[seed][1:]!=stage[seed][:-1])[0]+1]
            near=np.array([np.min(abs(changes-i))<=3 for i in range(len(x))])
            for phase in ('approach','pick','lift','transport','release','retreat'):
                idx=stage[seed]==phase
                all_rows.append({'seed':seed,'phase':phase,'frames':int(idx.sum()),'absolute_action_error_xy zg'.replace(' ',''):quant(error[idx]),
                    'xyz_l2_error':quant(np.linalg.norm(error[idx,:3],axis=1)),
                    'raw_saturation_fraction':float(np.mean(abs(raws[idx])>=1)),
                    'switch_neighborhood_error':quant(error[idx&near]) if np.any(idx&near) else None})
            expert_switch=np.where(np.diff(np.sign(d['action'][:,3]))!=0)[0]+1
            predicted_switch=np.where(np.diff(np.sign(live[:,3]))!=0)[0]+1
            for t in expert_switch:
                candidates=[int(j) for j in predicted_switch if abs(j-t)<=10 and np.sign(live[j,3])==np.sign(d['action'][t,3])]
                found=min(candidates,key=lambda j:abs(j-t)) if candidates else None
                switches.append({'seed':seed,'expert_step':int(t),'expert_sim_seconds':float(t*.04),'predicted_nearest_switch_within10':found,
                                 'lag_steps':found-int(t) if found is not None else None,
                                 'expert_gripper':float(d['action'][t,3]),'predicted_gripper':float(live[t,3]),
                                 'local_steps':list(range(max(0,t-3),min(len(x),t+4))),
                                 'local_predicted_gripper':live[max(0,t-3):t+4,3].tolist()})
            np.savez_compressed(OUT/f'expert_actions_{seed}.npz',offline_action=off,rollout_action=live,raw=raws,expert_action=d['action'],phase=stage[seed],absolute_error=error)
    save(OUT/'adapter_comparison.json',comparisons);save(OUT/'phase_errors.json',all_rows);save(OUT/'gripper_switches.json',switches)
    probes=[];names=feature_names();count=0
    for window in windows:
        seed=window['seed'];t=window['start'];d=datasets[seed];e=Fetch(seed);trace=[]
        try:
            for i in range(t):e.env.render();advance(e,d['action'][i])
            alignment=float(np.max(abs(e.obs['observation']-d['obs'][t])))
            if alignment>1e-9:raise RuntimeError('prefix alignment failed; no learned step allowed')
            for j in range(20):
                e.env.render()
                before=e.scene();contact_before=int(e.env.unwrapped.data.ncon)
                action,raw,z=rollout_adapter(model,stats,e.obs['observation'],e.obs['desired_goal'])
                k=int(np.argmax(abs(z)));ref=min(t+j,len(d['obs'])-1)
                expert_z=(np.r_[d['obs'][ref],d['goal'][ref]].astype('float32')-stats['x_mean'])/stats['x_std']
                drift=z-expert_z;kd=int(np.argmax(abs(drift)))
                term,trunc=advance(e,action);count+=1
                trace.append({'window_step':j,'expert_reference_step':ref,'action':action.tolist(),'raw_action':raw.tolist(),
                    'expert_action':d['action'][ref].tolist(),'action_abs_error':abs(action-d['action'][ref]).tolist(),
                    'saturated_dimensions':np.where(abs(raw)>=1)[0].tolist(),'before':before,'after':e.scene(),
                    'contacts_before':contact_before,'contacts_after':int(e.env.unwrapped.data.ncon),
                    'goal_distance_m':float(np.linalg.norm(e.obs['observation'][3:6]-e.obs['desired_goal'])),
                    'max_z_feature':{'index':k,'name':names[k],'value':float(z[k])},
                    'max_aligned_expert_drift_feature':{'index':kd,'name':names[kd],'value':float(drift[kd])}})
                if term or trunc:break
            record=dict(window,prefix_max_obs_error=alignment,learned_steps=len(trace),trace=trace)
            probes.append(record);save(OUT/f"probe_{seed}_{window['phase']}.json",record)
            save(OUT/'probe_summary.json',{'learned_steps':count,'windows_completed':len(probes),'probes':[{k:v for k,v in r.items() if k!='trace'} for r in probes]})
            print('PROBE',seed,window['phase'],t,len(trace),'holding',trace[0]['before']['holding'],trace[-1]['after']['holding'],flush=True)
        finally:e.close()
    assert count<=240
    print('COMPLETE',count,'learned steps',flush=True)

if __name__=='__main__':main()
