import json,time,threading,subprocess,traceback,csv
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
from embodied.m1 import Fetch,SKILLS
from embodied.m2 import normalize_state,decode_actions,statistics
from embodied.m2_integrated import StateChunkTransformer,HistoryMLP,weighted_l1,dataset,history_features
from embodied.m2_diagnosis import phases
from scripts.collect_m2_pilot import save,advance

ROOT=Path('artifacts/m2/integrated_v1');PILOT=Path('artifacts/m2/pilot')
START=None

def remaining():return 1200-(time.perf_counter()-START) if START else 1200

def gpu():return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])

def training(name,episodes,stats,history=False,max_steps=5000):
    global START
    out=ROOT/name;out.mkdir(exist_ok=True)
    torch.manual_seed(0);np.random.seed(0);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    prep=time.perf_counter();cpu=dataset(episodes,stats,history);data=tuple(t.cuda() for t in cpu)
    lift_indices=[];offset=0
    for e in episodes:
        lift_indices.append(offset+int(np.where(phases(e)=='lift')[0][0]));offset+=len(e['obs'])
    lift_indices=torch.tensor(lift_indices,device='cuda')
    model=(HistoryMLP() if history else StateChunkTransformer()).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max_steps)
    config={'attempt':name,'history':history,'input':60 if history else 28,'K':8,'H':1,'seed':0,'max_steps':max_steps,'batch':128,
        'loss':'.7 first masked L1 + .3 future masked L1, normalized action space','optimizer':'AdamW','lr':.001,'schedule':'cosine','clip':1,
        'torch':str(torch.__version__),'train_episodes':len(episodes),'parameters':sum(p.numel() for p in model.parameters())}
    save(out/'config.json',config);save(out/'statistics.json',{k:v.tolist() for k,v in stats.items()})
    samples=[];stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                entry={'elapsed':time.perf_counter()-begin,'nvidia_total_mib':gpu()};samples.append(entry)
                with (out/'gpu_samples.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
            except Exception:pass
            stop.wait(.5)
    baseline=gpu();prep_elapsed=time.perf_counter()-prep;begin=time.perf_counter();thread=threading.Thread(target=monitor,daemon=True);thread.start()
    logs=[];metrics=[];reload_error=None;status='max_steps';active_seconds=0.
    def persist():
        save(out/'telemetry.json',{'status':status,'completed_steps':len(logs),'data_loading_seconds':prep_elapsed,
            'train_and_train_checks_wall_seconds':time.perf_counter()-begin,'synchronized_optimizer_seconds':active_seconds,
            'allocated_peak_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_peak_mib':torch.cuda.max_memory_reserved()/2**20,
            'nvidia_before_mib':baseline,'nvidia_max_sampled_mib':max([baseline]+[r['nvidia_total_mib'] for r in samples]),
            'checkpoint_reload_error':reload_error,'remaining_budget_seconds':remaining()})
        save(out/'train_metrics.json',metrics)
    try:
        with (out/'loss.jsonl').open('a',buffering=1) as log:
            for step in range(max_steps):
                if remaining()<20:status='time_budget';break
                idx=torch.randint(len(data[0]),(128,),device='cuda');x,y,m=(t[idx] for t in data)
                if START is None:
                    START=time.perf_counter();save(ROOT/'budget_start.json',{'utc':time.time(),'limit_seconds':1200})
                torch.cuda.synchronize();tick=time.perf_counter();model.train();opt.zero_grad()
                loss=weighted_l1(model(x),y,m)
                if not torch.isfinite(loss):status='nonfinite_loss';raise RuntimeError(status)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();scheduler.step()
                torch.cuda.synchronize();active_seconds+=time.perf_counter()-tick
                row={'step':step+1,'loss':float(loss.detach()),'lr':opt.param_groups[0]['lr']};logs.append(row);log.write(json.dumps(row)+'\n')
                if (step+1)%50==0:persist();log.flush()
                if (step+1)%250==0:
                    model.eval()
                    with torch.inference_mode():
                        preds=torch.cat([model(b) for b in data[0].split(128)])
                        errors=(preds-data[1]).abs()*torch.tensor(stats['a_std'],device='cuda')
                        first=float(errors[:,0].mean());lift=float(errors[lift_indices,0,2].mean())
                        future=float((errors[:,1:]*data[2][:,1:,None]).sum()/(data[2][:,1:].sum()*4))
                    metric={'step':step+1,'first_raw_mae':first,'lift_first_z_mae':lift,'future_raw_mae':future};metrics.append(metric)
                    print(name,metric,flush=True);persist()
                    if first<.03 and lift<.12:status='train_only_early_stop';break
        model.eval();persist() # Durable before checkpoint/reload.
        ckpt={'model':model.state_dict(),'statistics':{k:torch.tensor(v) for k,v in stats.items()},'config':config}
        torch.save(ckpt,out/'checkpoint.pt')
        restored=(HistoryMLP() if history else StateChunkTransformer()).cuda().eval()
        restored.load_state_dict(torch.load(out/'checkpoint.pt',weights_only=True)['model'])
        with torch.inference_mode():reload_error=float((model(data[0][:16])-restored(data[0][:16])).abs().max())
        persist()
        return model,stats,history,metrics[-1] if metrics else {'first_raw_mae':float('inf')}
    finally:
        stop.set();thread.join(timeout=3);persist()


def rollouts(name,candidate,seeds,group,H=1):
    model,stats,history,_=candidate;model.eval();out=ROOT/name;reports=[]
    with torch.inference_mode():
        for seed in seeds:
            if remaining()<10:raise TimeoutError('20 minute budget stop before rollout')
            e=Fetch(seed);prevobs=e.obs['observation'].copy();prevgoal=e.obs['desired_goal'].copy();prevaction=np.zeros(4)
            begin=time.perf_counter();sat=0;forward=[];writer=imageio.get_writer(out/f'{group}_{seed}_H{H}.mp4',fps=25) if seed==seeds[0] else None
            try:
                queue=[]
                for step in range(600):
                    if remaining()<5:raise TimeoutError('20 minute budget stop inside rollout')
                    frame=e.env.render()
                    if writer:writer.append_data(frame)
                    obs=e.obs['observation'].copy();goal=e.obs['desired_goal'].copy()
                    if not queue:
                        x=history_features(obs,goal,stats,prevobs,prevgoal,prevaction) if history else normalize_state(obs,goal,stats)
                        t=torch.tensor(x,device='cuda')[None];torch.cuda.synchronize();tick=time.perf_counter();pred=model(t)[0].cpu().numpy();torch.cuda.synchronize();forward.append(time.perf_counter()-tick)
                        actions,raw=decode_actions(pred,stats);queue=[(actions[i].copy(),raw[i].copy()) for i in range(H)]
                    action,raw=queue.pop(0);sat+=int((abs(raw)>=1).sum());advance(e,action)
                    prevobs,prevgoal,prevaction=obs,goal,action.copy()
                    if e.success() and np.linalg.norm(e.obs['observation'][:3]-e.home)<.02:break
                    if e.closed:break
                goal_distance=float(np.linalg.norm(e.obs['observation'][3:6]-e.obs['desired_goal']));home=float(np.linalg.norm(e.obs['observation'][:3]-e.home))
                success=bool(e.success() and home<.02)
                reason='' if success else 'never_lifted' if not e.lift_seen else 'object_off_goal' if goal_distance>=.04 else 'not_home' if home>=.02 else 'release_or_stability'
                r={'seed':seed,'group':group,'H':H,'K':8,'success':success,'steps':e.steps,'failure_reason':reason,'goal_distance_m':goal_distance,'home_distance_m':home,
                   'wall_seconds':time.perf_counter()-begin,'saturation_fraction':sat/(4*e.steps),'forward_seconds':forward}
                reports.append(r);save(out/f'{group}_{seed}_H{H}.json',r);save(out/f'{group}_H{H}.json',reports)
                print(name,group,seed,success,reason,e.steps,flush=True)
            finally:
                if writer:writer.close()
                e.close()
    return reports


def expand():
    out=ROOT/'expanded_data';out.mkdir(exist_ok=True);episodes=[];attempts=[]
    for seed in range(300,450):
        if len(episodes)==104:break
        if remaining()<150:break
        e=Fetch(seed);rows=[];original=e.env.step
        def step(a):
            before=e.obs;e.env.render();a=np.clip(a,-1,1).copy();t=time.perf_counter();after,reward,term,trunc,info=original(a)
            rows.append((before['observation'].copy(),before['desired_goal'].copy(),a,after['observation'].copy(),term,trunc,t,time.perf_counter()))
            return after,reward,term,trunc,info
        e.env.step=step
        try:
            for skill in SKILLS:
                e.execute(skill)
                if not e.verify(skill):raise RuntimeError('skill '+skill)
            ok=bool(e.success() and np.linalg.norm(e.obs['observation'][:3]-e.home)<.02);error=None
        except Exception as ex:ok=False;error=str(ex)
        finally:e.close()
        record={'seed':seed,'success':ok,'error':error,'steps':len(rows)};attempts.append(record);save(out/'attempts.json',attempts)
        if rows:
            d={k:np.array([r[j] for r in rows]) for j,k in enumerate(['obs','goal','action','next_obs','terminated','truncated','wall_t','wall_next'])}
            d['sim_time']=np.arange(len(rows))*.04;np.savez_compressed(out/f'episode_{seed}.npz',**d)
            if ok:episodes.append(d)
    if len(episodes)!=104:raise TimeoutError('expansion incomplete: '+str(len(episodes))+'/104 new successful episodes')
    checks=[]
    for i in (0,103):
        seed=[r['seed'] for r in attempts if r['success']][i];e=Fetch(seed);error=0.
        try:
            for j,action in enumerate(episodes[i]['action']):
                e.env.render();error=max(error,float(abs(e.obs['observation']-episodes[i]['obs'][j]).max()));advance(e,action)
            checks.append({'seed':seed,'obs_error':error,'success':e.success(),'home_distance_m':float(np.linalg.norm(e.obs['observation'][:3]-e.home))})
        finally:e.close()
    save(out/'replay_checks.json',checks)
    if not all(r['obs_error']<1e-9 and r['success'] and r['home_distance_m']<.02 for r in checks):raise RuntimeError('expanded replay gate failed')
    return episodes


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'run.json').exists():raise RuntimeError('Integrated run already started; no automatic restart')
    save(ROOT/'run.json',{'training_attempt_limit':2,'budget_seconds':1200,'train':list(range(100,116)),'validation':list(range(116,120)),'unseen':list(range(200,212))})
    torch.set_num_threads(4)
    episodes=[dict(np.load(PILOT/f'episode_{s}'/'transitions.npz')) for s in range(100,116)]
    c=torch.load(PILOT/'training'/'checkpoint.pt',weights_only=True);stats={k:v.numpy() for k,v in c['statistics'].items()}
    results=[];training_attempts=0
    try:
        training_attempts+=1;A=training('A',episodes,stats)
        atrain=rollouts('A',A,list(range(100,116)),'train');aval=rollouts('A',A,list(range(116,120)),'validation')
        results.append(('A',A,atrain,aval));ns=sum(r['success'] for r in atrain);nv=sum(r['success'] for r in aval)
        if ns<12 and remaining()>90:
            training_attempts+=1;B=training('B_history',episodes,stats,True)
            btrain=rollouts('B_history',B,list(range(100,116)),'train');bval=rollouts('B_history',B,list(range(116,120)),'validation');results.append(('B_history',B,btrain,bval))
        elif ns>=12 and nv<3 and remaining()>200:
            extended=episodes+expand();training_attempts+=1;B=training('B_expanded',extended,statistics(extended),False,10000)
            btrain=rollouts('B_expanded',B,list(range(100,116)),'train');bval=rollouts('B_expanded',B,list(range(116,120)),'validation');results.append(('B_expanded',B,btrain,bval))
        selected=max(results,key=lambda r:(sum(x['success'] for x in r[2]),sum(x['success'] for x in r[3]),-r[1][3]['first_raw_mae']))
        name,model,train,val=selected;qualified=sum(r['success'] for r in train)>=12 and sum(r['success'] for r in val)>=3
        save(ROOT/'selection.json',{'selected':name,'train_successes':sum(r['success'] for r in train),'validation_successes':sum(r['success'] for r in val),'qualified_for_unseen':qualified,'rule':'train success, validation success, lower train first-action MAE; stable tie A'})
        if qualified:
            used=[]
            def inspect(obj,path):
                if isinstance(obj,dict):
                    if isinstance(obj.get('seed'),int) and 200<=obj['seed']<=211:used.append(str(path))
                    for key,value in obj.items():
                        if key in ('train_seeds','validation_seeds') and isinstance(value,list) and set(value)&set(range(200,212)):used.append(str(path))
                        inspect(value,path)
                elif isinstance(obj,list):
                    for value in obj:inspect(value,path)
            for path in Path('artifacts').rglob('*.json'):
                if ROOT in path.parents:continue
                try:inspect(json.loads(path.read_text(encoding='utf-8-sig')),path)
                except (ValueError,UnicodeError):pass
            save(ROOT/'unseen_audit.json',{'prior_usage_files':used})
            if used:raise RuntimeError('unseen seeds already used; blind test stopped')
            unseen1=rollouts(name,model,list(range(200,212)),'unseen',1)
            unseen4=rollouts(name,model,list(range(200,212)),'unseen',4)
            save(ROOT/'conclusion.json',{'engineering_gate':sum(r['success'] for r in unseen1)>=8,'unseen_H1_successes':sum(r['success'] for r in unseen1),'unseen_H4_successes':sum(r['success'] for r in unseen4)})
        else:save(ROOT/'conclusion.json',{'engineering_gate':False,'reason':'development gate failed; unseen not used'})
    except Exception as ex:
        save(ROOT/'failure.json',{'error':str(ex),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
    finally:
        save(ROOT/'budget.json',{'training_attempts':training_attempts,'limit_seconds':1200,'elapsed_from_first_optimizer':None if START is None else time.perf_counter()-START,'remaining_seconds':remaining()})

if __name__=='__main__':main()
