"""Official pretrained ACT evaluation, with separate refill/pop telemetry. No training."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import threading
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
import gymnasium as gym
import gym_aloha
import imageio
import numpy as np
import psutil
import torch
import draccus
from safetensors.torch import load_file
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import AlohaEnv
from lerobot.policies.act.modeling_act import ACTPolicy

ROOT = Path('artifacts/new_m2')

def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def stats(values):
    if not values:
        return {'n': 0}
    return {'n': len(values), **{f'p{q}':float(np.percentile(values,q)) for q in [50,95,99]}, 'mean':float(np.mean(values))}

def wilson(k,n):
    z=1.95996398454
    d=1+z*z/n; center=(k/n+z*z/(2*n))/d
    half=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/d
    return [center-half,center+half]

class Measurement:
    def __init__(self, policy, fp16):
        self.policy=policy
        self.fp16=fp16
        self.last_ms=None
        original=policy.model.forward
        def measured(batch):
            start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast('cuda', dtype=torch.float16) if self.fp16 else nullcontext():
                actions, aux=original(batch)
            end.record(); end.synchronize()
            self.last_ms=start.elapsed_time(end)
            return actions.float(), aux
        policy.model.forward=measured

def tensor_obs(obs):
    return {'observation.images.top':torch.from_numpy(obs['pixels']['top'].copy()).permute(2,0,1).unsqueeze(0).contiguous().float().div(255).cuda(),
            'observation.state':torch.from_numpy(obs['agent_pos'].copy()).unsqueeze(0).float().cuda()}

def load_policy(fp16):
    checkpoint=ROOT/'checkpoints/act_official_legacy'
    # Official from_pretrained reopens a live NamedTemporaryFile, which Windows denies.
    # Decode the identical JSON through the same registry without a temporary file.
    cfg=draccus.decode(PreTrainedConfig,json.loads((checkpoint/'config.json').read_text()))
    cfg.pretrained_backbone_weights=None  # All backbone parameters come from the checkpoint, never ImageNet download.
    policy=ACTPolicy(cfg)
    state=load_file(str(checkpoint/'model.safetensors'), device='cpu')
    policy.load_state_dict(state, strict=True)
    # LeRobot 0.3.3 stores normalization statistics in nontrainable ParameterDicts.
    buffers={n:bool(torch.isfinite(v).all() and (not n.endswith('.std') or (v>0).all())) for n,v in policy.state_dict().items() if n.startswith(('normalize_','unnormalize_')) and n.endswith(('.mean','.std'))}
    assert buffers and all(buffers.values()), 'Missing or nonfinite normalization stats'
    policy=policy.cuda().eval()
    return policy, Measurement(policy, fp16), buffers

def monitor(path, stop, resource_stop):
    process=psutil.Process()
    with path.open('w',encoding='utf-8') as f:
        while not stop.is_set():
            r=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
            row={'t':time.time(),'raw':r.stdout.strip(),'rss_mib':process.memory_info().rss/2**20,'cpu_percent':process.cpu_percent()}
            if r.returncode==0:
                used,total=map(int,r.stdout.strip().split(',')); row.update(used_mib=used,total_mib=total)
                if used>=7680: resource_stop.set()
            f.write(json.dumps(row)+'\n'); f.flush()
            stop.wait(0.5)

def run(args):
    out=ROOT/'act'/args.phase
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'started.json').exists(), 'Refusing repeated evaluation'
    started=time.time(); save(out/'started.json',vars(args)|{'epoch':started})
    budget=json.loads((ROOT/'run_started.json').read_text())
    deadline=budget['started_epoch']+budget['primary_budget_s']
    torch.set_num_threads(4); torch.manual_seed(1000); np.random.seed(1000)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    fp16=args.phase=='fp16'
    if args.phase in ['fp16','paced','micro']:
        baseline=json.loads((ROOT/'act/fp32/summary.json').read_text())
        assert baseline['successes']>=35 and baseline['episodes']==50, 'FP32 gate failed'
    stop=threading.Event(); resource_stop=threading.Event()
    thread=threading.Thread(target=monitor,args=(out/'gpu_samples.jsonl',stop,resource_stop),daemon=True); thread.start()
    try:
        policy,meter,buffers=load_policy(fp16)
        save(out/'load.json',{'normalization_buffers_finite':buffers,'parameter_count':sum(p.numel() for p in policy.parameters()),'strict_load':True,'torch':torch.__version__,'load_s':time.time()-started})
        torch.cuda.reset_peak_memory_stats()
        env_cfg=AlohaEnv(task='AlohaTransferCube-v0')
        env=gym.make('gym_aloha/AlohaTransferCube-v0',**env_cfg.gym_kwargs)
        assert env.spec.max_episode_steps==400
        save(out/'environment.json',{'task':env_cfg.task,**env_cfg.gym_kwargs,'fps':env_cfg.fps})
        from gym_aloha.constants import DT
        assert abs(DT-0.02)<1e-8
        rows=[]; cycles={'refill':[],'pop':[]}; misses={'refill':0,'pop':0}; forward=[]; decisions=[]; env_times=[]; pool=[]
        if args.phase=='smoke': seeds=list(range(9000,9010))
        elif args.phase=='paced': seeds=[1000]
        else: seeds=list(range(1000,1050))
        if args.phase=='micro':
            micro(policy,meter,out,resource_stop)
            return
        with torch.inference_mode():
            for seed in seeds:
                assert time.time()<deadline and not resource_stop.is_set(), 'Budget/resource stop'
                policy.reset(); obs,_=env.reset(seed=seed)
                writer=imageio.get_writer(out/f'seed_{seed}.mp4',fps=50,macro_block_size=1) if seed in [1000,1001] and args.phase in ['fp32','fp16'] else None
                reward_max=0.; ep_start=time.perf_counter(); step=0
                with (out/f'seed_{seed}.jsonl').open('w',encoding='utf-8') as trace:
                    try:
                        while True:
                            assert time.time()<deadline and not resource_stop.is_set(), 'Budget/resource stop'
                            t=time.perf_counter(); refill=len(policy._action_queue)==0
                            kind='refill' if refill else 'pop'
                            if refill and seed in [1000,1001] and args.phase=='fp32':
                                pool.append({'rgb':obs['pixels']['top'].copy(),'state':obs['agent_pos'].copy()})
                            batch=tensor_obs(obs); torch.cuda.synchronize(); prep_ms=(time.perf_counter()-t)*1000
                            meter.last_ms=None
                            action=policy.select_action(batch).float().cpu().numpy()[0]
                            assert action.shape==(14,) and np.isfinite(action).all()
                            decision_ms=(time.perf_counter()-t)*1000
                            if refill: decisions.append(decision_ms); forward.append(meter.last_ms)
                            s=time.perf_counter(); next_obs,reward,terminated,truncated,info=env.step(action); env_ms=(time.perf_counter()-s)*1000
                            cycle_ms=(time.perf_counter()-t)*1000
                            cycles[kind].append(cycle_ms); env_times.append(env_ms)
                            missed=cycle_ms>DT*1000; misses[kind]+=int(missed)
                            trace.write(json.dumps({'step':step,'kind':kind,'action':action.tolist(),'reward':float(reward),'decision_ms':decision_ms,'preprocess_h2d_ms':prep_ms,'forward_cuda_ms':meter.last_ms,'env_step_rgb_ms':env_ms,'cycle_work_ms':cycle_ms,'deadline_miss':missed,'action_age_steps':step%100,'observed_at_monotonic':t})+'\n')
                            if args.phase=='paced':
                                time.sleep(max(0,DT-(time.perf_counter()-t)))
                            if writer is not None: writer.append_data(obs['pixels']['top'])
                            obs=next_obs; step+=1; reward_max=max(reward_max,float(reward))
                            if terminated or truncated: break
                    finally:
                        if writer is not None: writer.close()
                row={'seed':seed,'success':bool(info['is_success']),'steps':step,'max_reward':reward_max,'wall_s':time.perf_counter()-ep_start}
                rows.append(row); save(out/'episodes.json',rows); print(args.phase,row,flush=True)
        env.close()
        successes=sum(x['success'] for x in rows)
        summary={'episodes':len(rows),'successes':successes,'wilson95':wilson(successes,len(rows)),
                 'forward_cuda_ms':stats(forward),'refill_decision_ms':stats(decisions),'cycle_work_ms':{k:stats(v) for k,v in cycles.items()},
                 'deadline_miss':{k:{'misses':misses[k],'n':len(cycles[k])} for k in cycles},'env_step_rgb_ms':stats(env_times),
                 'allocated_peak_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_peak_mib':torch.cuda.max_memory_reserved()/2**20,
                 'elapsed_s':time.time()-started,'shared_memory_paging':'not independently measured','paced':args.phase=='paced',
                 'offline_steps_per_s':sum(x['steps'] for x in rows)/sum(x['wall_s'] for x in rows)}
        if pool: np.savez_compressed(ROOT/'act/observations.npz',rgb=np.stack([x['rgb'] for x in pool]),state=np.stack([x['state'] for x in pool]))
        save(out/'summary.json',summary)
        print(summary,flush=True)
    except BaseException as exc:
        save(out/'failure.json',{'type':type(exc).__name__,'message':str(exc),'elapsed_s':time.time()-started})
        raise
    finally:
        stop.set(); thread.join(timeout=5)

def micro(policy,meter,out,resource_stop):
    data=np.load(ROOT/'act/observations.npz'); raw=[{'pixels':{'top':r},'agent_pos':s} for r,s in zip(data['rgb'],data['state'])]
    all_results={}; outputs={}
    with torch.inference_mode():
        for precision in ['fp32','fp16']:
            meter.fp16=precision=='fp16'; torch.cuda.reset_peak_memory_stats()
            values=[]; decisions=[]; chunks=[]
            for i in range(550):
                assert time.time()<json.loads((ROOT/'run_started.json').read_text())['started_epoch']+14400, 'Primary budget exceeded'
                assert not resource_stop.is_set(), 'Host GPU resource stop'
                t=time.perf_counter(); b=tensor_obs(raw[i%len(raw)]); y=policy.predict_action_chunk(b).float().cpu().numpy()
                elapsed=(time.perf_counter()-t)*1000
                if i>=50: values.append(meter.last_ms); decisions.append(elapsed); chunks.append(y)
            outputs[precision]=np.stack(chunks)
            all_results[precision]={'forward_cuda_ms':stats(values),'chunk_end_to_end_ms':stats(decisions),'allocated_peak_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_peak_mib':torch.cuda.max_memory_reserved()/2**20}
    diff=np.abs(outputs['fp16']-outputs['fp32'])
    all_results['action_error']={'mae':float(diff.mean()),'max_abs_diff':float(diff.max()),'per_dimension_mae':diff.mean(axis=(0,1,2)).tolist()}
    all_results['unique_rollout_observations']=len(raw)
    np.savez_compressed(out/'outputs.npz',**outputs)
    save(out/'summary.json',all_results)
    print(all_results,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('phase',choices=['smoke','fp32','fp16','micro','paced']); run(parser.parse_args())
