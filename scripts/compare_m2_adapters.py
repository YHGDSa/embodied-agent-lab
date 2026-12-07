import json
from pathlib import Path
import numpy as np
import torch
from embodied.m1 import Fetch
from embodied.m2 import StateChunkTransformer,examples,normalize_state,rollout_chunk,decode_actions
from embodied.m2_diagnosis import rollout_adapter as old_adapter,feature_names
from scripts.collect_m2_pilot import advance,save

PILOT=Path('artifacts/m2/pilot');OUT=Path('artifacts/m2/adapter_fix_v1')
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise RuntimeError('Existing study: no additional physical steps allowed')
    original=json.loads(Path('artifacts/m2/diagnosis_v1/protocol.json').read_text())
    save(OUT/'protocol.json',{'windows':original['windows'],'arms':['old','fixed'],'learned_steps_limit':480,
        'K':8,'H':1,'checkpoint':str(PILOT/'training'/'checkpoint.pt'),'normalization':'float64 subtract/divide, float32 last',
        'other_changes':None})
    torch.set_num_threads(4)
    ckpt=torch.load(PILOT/'training'/'checkpoint.pt',weights_only=True)
    model=StateChunkTransformer().cuda().eval();model.load_state_dict(ckpt['model'])
    snapshot={k:v.clone() for k,v in model.state_dict().items()}
    stats={k:v.numpy() for k,v in ckpt['statistics'].items()}
    split=json.loads((PILOT/'split.json').read_text());datasets={s:dict(np.load(PILOT/f'episode_{s}'/'transitions.npz')) for s in sum(split.values(),[])}
    alignment=[]
    with torch.inference_mode():
        for seed,d in datasets.items():
            # Literal original examples arithmetic, frozen BEFORE shared function adoption.
            original_x=np.array([(np.r_[o,g]-stats['x_mean'])/stats['x_std'] for o,g in zip(d['obs'],d['goal'])],dtype='float32')
            x,_,_=examples([d],stats)
            assert np.array_equal(original_x,x.numpy())
            max_input=max_action=max_raw=max_old_input=max_old_action=0.;actions=[]
            for i in range(len(x)):
                offline_pred=model(x[i:i+1].cuda())[0].cpu().numpy()
                offline_action,offline_raw=decode_actions(offline_pred,stats)
                action,raw,z=rollout_chunk(model,stats,d['obs'][i],d['goal'][i])
                old_z=(np.r_[d['obs'][i],d['goal'][i]].astype('float32')-stats['x_mean'])/stats['x_std']
                old_pred=model(torch.tensor(old_z,device='cuda')[None])[0].cpu().numpy()
                old_action,_=decode_actions(old_pred,stats)
                max_input=max(max_input,float(abs(x[i].numpy()-z).max()))
                max_action=max(max_action,float(abs(action-offline_action).max()))
                max_raw=max(max_raw,float(abs(raw-offline_raw).max()))
                max_old_input=max(max_old_input,float(abs(z-old_z).max()))
                max_old_action=max(max_old_action,float(abs(action-old_action).max()))
                actions.append(action)
            np.savez_compressed(OUT/f'forward_{seed}.npz',normalized_input=x.numpy(),fixed_action_chunk=np.array(actions))
            alignment.append({'seed':seed,'frames':len(x),'shared_vs_original_training_exact':True,'max_fixed_input_error':max_input,
                'max_fixed_action_chunk_error':max_action,'max_fixed_raw_chunk_error':max_raw,'max_old_input_error':max_old_input,'max_old_action_chunk_error':max_old_action})
    save(OUT/'alignment.json',alignment)
    print('FORWARD',sum(r['frames'] for r in alignment),'max corrected error',max(r['max_fixed_action_chunk_error'] for r in alignment),flush=True)
    count=0;names=feature_names();summaries=[]
    for w in original['windows']:
        seed=w['seed'];t=w['start'];d=datasets[seed];paired=[]
        for arm in ('old','fixed'):
            e=Fetch(seed);trace=[]
            try:
                for i in range(t):e.env.render();advance(e,d['action'][i])
                prefix_error=float(abs(e.obs['observation']-d['obs'][t]).max())
                if prefix_error>1e-9:raise RuntimeError('prefix mismatch')
                initial=e.obs['observation'].copy()
                for j in range(20):
                    e.env.render();before=e.scene()
                    old,oldraw,oldz=old_adapter(model,stats,e.obs['observation'],e.obs['desired_goal'])
                    fixed,fixedraw,z=rollout_chunk(model,stats,e.obs['observation'],e.obs['desired_goal'])
                    action,raw=(old,oldraw) if arm=='old' else (fixed[0],fixedraw[0])
                    ref=min(t+j,len(d['obs'])-1);expert_z=normalize_state(d['obs'][ref],d['goal'][ref],stats)
                    drift=z-expert_z;k=int(np.argmax(abs(drift)))
                    term,trunc=advance(e,action);count+=1
                    trace.append({'step':j,'before':before,'after':e.scene(),'action':action.tolist(),'expert_action':d['action'][ref].tolist(),
                         'action_abs_error':abs(action-d['action'][ref]).tolist(),'same_state_adapter_action_abs_delta':abs(old-fixed[0]).tolist(),
                         'saturated_dimensions':np.where(abs(raw)>=1)[0].tolist(),'normalized_drift_max':{'index':k,'feature':names[k],'value':float(drift[k])},
                         'max_abs_normalized_state':float(abs(z).max()),'goal_distance_m':float(np.linalg.norm(e.obs['observation'][3:6]-e.obs['desired_goal']))})
                    if term or trunc:break
                r=dict(w,arm=arm,initial_observation=initial.tolist(),prefix_error=prefix_error,steps=len(trace),trace=trace)
                save(OUT/f"probe_{seed}_{w['phase']}_{arm}.json",r);paired.append(r)
                print(seed,w['phase'],arm,len(trace),trace[-1]['after']['holding'],flush=True)
            finally:e.close()
        assert paired[0]['initial_observation']==paired[1]['initial_observation']
        a,b=[r['trace'] for r in paired]
        summaries.append({'seed':seed,'phase':w['phase'],'start':t,'paired_initial_exact':True,
            'first_action_old_fixed_max_delta':float(np.max(abs(np.array(a[0]['action'])-b[0]['action']))),
            'max_paired_action_delta':float(np.max(abs(np.array([r['action'] for r in a])-np.array([r['action'] for r in b])))),
            'old':summary(a),'fixed':summary(b),
            'final_object_position_delta_m':float(np.linalg.norm(np.array(a[-1]['after']['object'])-b[-1]['after']['object'])),
            'final_gripper_position_delta_m':float(np.linalg.norm(np.array(a[-1]['after']['gripper'])-b[-1]['after']['gripper']))})
        save(OUT/'physical_summary.json',{'learned_steps':count,'windows_completed':len(summaries),'windows':summaries})
    assert count<=480
    assert all(torch.equal(v,snapshot[k]) for k,v in model.state_dict().items())
    save(OUT/'invariants.json',{'weights_unchanged_in_memory':True,'checkpoint_and_statistics_not_written':True,'learned_steps':count})

def summary(trace):
    maximum=max(trace,key=lambda r:abs(r['normalized_drift_max']['value']))['normalized_drift_max']
    return {'holding_before':trace[0]['before']['holding'],'holding_final':trace[-1]['after']['holding'],
            'holding_steps':sum(r['after']['holding'] for r in trace),
            'first_z_abs_error':trace[0]['action_abs_error'][2],
            'goal_distance_m':trace[-1]['goal_distance_m'],'saturation_fraction':sum(len(r['saturated_dimensions']) for r in trace)/(4*len(trace)),
            'maximum_normalized_drift':maximum}

if __name__=='__main__':main()
