import time
import json
import numpy as np
import torch
import imageio.v2 as imageio
from embodied.m1 import Fetch
from embodied.m2 import StateChunkTransformer,normalize_state,decode_actions,rollout_chunk
from scripts.collect_m2_pilot import ROOT,save
from scripts.train_m2_pilot import gpu

def main():
    out=ROOT/'evaluation';out.mkdir(exist_ok=True)
    if (out/'report.json').exists():raise RuntimeError('Rollouts already recorded; no repeat')
    checkpoint=torch.load(ROOT/'training'/'checkpoint.pt',weights_only=True)
    model=StateChunkTransformer().cuda().eval();model.load_state_dict(checkpoint['model'])
    stats={k:v.numpy() for k,v in checkpoint['statistics'].items()}
    split=json.loads((ROOT/'split.json').read_text());selected={'train':split['train'][:4],'validation':split['validation']}
    torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats();before=gpu();total_samples=[before];reports=[]
    for group,seeds in selected.items():
        for seed in seeds:
            e=Fetch(seed);forward=[];policy=[];physics=[];saturated=0;normalized_max=0.;started=time.perf_counter()
            writer=imageio.get_writer(out/f'{group}_{seed}.mp4',fps=25) if seed==seeds[0] else None
            initial=normalize_state(e.obs['observation'],e.obs['desired_goal'],stats)
            with torch.inference_mode():
                warm=torch.tensor(initial,device='cuda')[None]
                for _ in range(20):model(warm)
                torch.cuda.synchronize()
                for i in range(600):
                    frame=e.env.render() # Match the expert's rendering/physics boundary on all rollouts.
                    if writer:writer.append_data(frame)
                    begin=time.perf_counter()
                    x=normalize_state(e.obs['observation'],e.obs['desired_goal'],stats)
                    normalized_max=max(normalized_max,float(abs(x).max()))
                    tensor=torch.tensor(x,device='cuda')[None]
                    torch.cuda.synchronize();t=time.perf_counter();pred=model(tensor);torch.cuda.synchronize()
                    forward.append(time.perf_counter()-t)
                    action,raw=decode_actions(pred[0,0].cpu().numpy(),stats)
                    saturated+=int(np.sum(abs(raw)>=1))
                    policy.append(time.perf_counter()-begin)
                    t=time.perf_counter();e.obs,_,term,trunc,_=e.env.step(action);physics.append(time.perf_counter()-t)
                    e.steps+=1;e.lift_seen=bool(e.lift_seen or (e.grasped() and e.obs['observation'][5]>e.height+.06))
                    if e.success() and np.linalg.norm(e.obs['observation'][:3]-e.home)<.02:break
                    if term or trunc:break
            home=float(np.linalg.norm(e.obs['observation'][:3]-e.home));distance=float(np.linalg.norm(e.obs['observation'][3:6]-e.obs['desired_goal']))
            success=e.success() and home<.02
            reason='' if success else 'never_lifted' if not e.lift_seen else 'object_off_goal' if distance>=.04 else 'still_holding' if e.grasped() else 'not_home' if home>=.02 else 'release_or_stability'
            r={'group':group,'seed':seed,'success':bool(success),'place_oracle':e.success(),'failure_reason':reason,'steps':e.steps,
               'goal_distance_m':distance,'home_distance_m':home,'lift_verified':e.lift_seen,'wall_seconds':time.perf_counter()-started,
               'saturated_action_fraction':saturated/(4*e.steps),'max_abs_normalized_state':normalized_max,
               'forward_seconds':forward,'policy_seconds':policy,'env_step_seconds':physics,'K':8,'H':1}
            reports.append(r);save(out/'report.json',reports)
            if writer:writer.append_data(e.env.render());writer.close()
            e.close();total_samples.append(gpu());print(group,seed,success,reason,e.steps,flush=True)
    save(out/'gpu.json',{'allocated_peak_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_peak_mib':torch.cuda.max_memory_reserved()/2**20,
                         'nvidia_before_mib':before,'nvidia_max_total_mib':max(total_samples),'nvidia_samples_mib':total_samples})

if __name__=='__main__':main()
