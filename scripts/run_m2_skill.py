import json,time,threading,traceback
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import imageio.v2 as imageio
from embodied.m1 import Fetch,SKILLS
from embodied.m2 import decode_actions
from embodied.m2_skill import SkillTransformer,SkillOracle,skill_input,labelled_dataset
from embodied.m2_integrated import weighted_l1
from scripts.collect_m2_pilot import save,advance
from scripts.train_m2_pilot import gpu

ROOT=Path('artifacts/m2/skill_conditioned_v1');PILOT=Path('artifacts/m2/pilot')
BEGIN=json.loads((ROOT/'task_start.json').read_text())['budget_start_epoch']
def remaining():return 900-(time.time()-BEGIN)

def train():
    if (ROOT/'training_started.json').exists():raise RuntimeError('Only one training attempt authorized')
    save(ROOT/'training_started.json',{'seed':0,'maximum_steps':5000})
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
    episodes=[dict(np.load(PILOT/f'episode_{s}'/'transitions.npz')) for s in range(100,116)]
    c=torch.load(PILOT/'training'/'checkpoint.pt',weights_only=True);stats={k:v.numpy() for k,v in c['statistics'].items()}
    x,y,mask,labels,cross=labelled_dataset(episodes,stats)
    np.savez_compressed(ROOT/'train_labels.npz',skill_id=labels.numpy(),future_chunk_crosses_skill=cross)
    pools=[torch.where(labels==i)[0].cuda() for i in range(6)]
    config={'model':'skill-conditioned State-Chunk Transformer','input':34,'K':8,'primary_H':1,'secondary_H':4,'seed':0,'batch':128,
       'steps':5000,'optimizer':'AdamW','lr':.001,'schedule':'cosine','grad_clip':1,
       'early_stop_train_first_raw_mae_lt':.03,'early_stop_train_lift_first_z_mae_lt':.12,'check_every':250,
       'skill_sampling':'uniform skill then uniform frame within skill, train only',
       'runtime_plan':list(SKILLS),'oracle':'M1 subgoal physical predicates, home<.02; 100 steps each; 600 task',
       'future_chunks_crossing_skill':int(cross.sum()),'train_frames':len(x),'skill_counts':Counter(labels.tolist()),
       'future_skill_input':False,'train_seeds':list(range(100,116)),'development_seeds':list(range(116,120)),
       'torch':str(torch.__version__)}
    save(ROOT/'config.json',config);save(ROOT/'statistics.json',{k:v.tolist() for k,v in stats.items()})
    model=SkillTransformer().cuda();x,y,mask=x.cuda(),y.cuda(),mask.cuda()
    # Lift start indices are training-only boundary checks, never used in rollout.
    lift_starts=[];offset=0
    for e in episodes:
        _,_,_,l,_=labelled_dataset([e],stats);lift_starts.append(offset+int(torch.where(l==2)[0][0]));offset+=len(l)
    lift_starts=torch.tensor(lift_starts,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=.001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,5000)
    torch.cuda.reset_peak_memory_stats();baseline=gpu();samples=[];stop=threading.Event();start=time.perf_counter();metrics=[];steps=0;active=0.;status='max_steps';reload_error=None
    def monitor():
        while not stop.is_set():
            try:
                row={'elapsed':time.perf_counter()-start,'nvidia_total_mib':gpu()};samples.append(row)
                with (ROOT/'gpu_samples.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            except Exception:pass
            stop.wait(.5)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    def persist():
        save(ROOT/'train_metrics.json',metrics)
        save(ROOT/'telemetry.json',{'steps':steps,'status':status,'training_and_checks_seconds':time.perf_counter()-start,
            'synchronized_optimizer_seconds':active,'allocated_peak_mib':torch.cuda.max_memory_allocated()/2**20,
            'reserved_peak_mib':torch.cuda.max_memory_reserved()/2**20,'nvidia_before_mib':baseline,
            'nvidia_max_sampled_mib':max([baseline]+[r['nvidia_total_mib'] for r in samples]),'reload_error':reload_error})
    try:
        with (ROOT/'loss.jsonl').open('a',buffering=1) as log:
            for step in range(5000):
                if remaining()<60:status='time_budget';break
                sampled=torch.randint(6,(128,),device='cuda');idx=torch.empty(128,dtype=torch.long,device='cuda')
                for skill in range(6):
                    positions=torch.where(sampled==skill)[0];pool=pools[skill];idx[positions]=pool[torch.randint(len(pool),(len(positions),),device='cuda')]
                model.train();opt.zero_grad();torch.cuda.synchronize();tick=time.perf_counter()
                loss=weighted_l1(model(x[idx]),y[idx],mask[idx])
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();scheduler.step()
                torch.cuda.synchronize();active+=time.perf_counter()-tick;steps=step+1
                log.write(json.dumps({'step':steps,'loss':float(loss.detach()),'lr':opt.param_groups[0]['lr']})+'\n')
                if steps%50==0:persist();log.flush()
                if steps%250==0:
                    model.eval()
                    with torch.inference_mode():
                        pred=torch.cat([model(b) for b in x.split(128)]);error=(pred-y).abs()*torch.tensor(stats['a_std'],device='cuda')
                        first=float(error[:,0].mean());lift=float(error[lift_starts,0,2].mean())
                        future=float((error[:,1:]*mask[:,1:,None]).sum()/(mask[:,1:].sum()*4))
                    metrics.append({'step':steps,'first_raw_mae':first,'lift_first_z_mae':lift,'future_raw_mae':future});persist();print('TRAIN',metrics[-1],flush=True)
                    if first<.03 and lift<.12:status='train_only_early_stop';break
        model.eval();persist()
        torch.save({'model':model.state_dict(),'statistics':{k:torch.tensor(v) for k,v in stats.items()},'config':config},ROOT/'checkpoint.pt')
        other=SkillTransformer().cuda().eval();other.load_state_dict(torch.load(ROOT/'checkpoint.pt',weights_only=True)['model'])
        with torch.inference_mode():reload_error=float((model(x[:16])-other(x[:16])).abs().max())
        persist();return model,stats
    finally:stop.set();thread.join(timeout=3);persist()


def run_group(model,stats,seeds,group,H):
    reports=[]
    for seed in seeds:
        if remaining()<10:raise TimeoutError('15 minute task budget')
        e=Fetch(seed);oracle=SkillOracle();trace=[];events=[];queue=[];begin=time.perf_counter();sat=0
        writer=imageio.get_writer(ROOT/f'{group}_{seed}_H{H}.mp4',fps=25) if seed==seeds[0] else None
        try:
            with torch.inference_mode():
                for step in range(600):
                    if remaining()<5:raise TimeoutError('15 minute task budget')
                    frame=e.env.render()
                    if writer:writer.append_data(frame)
                    skill=oracle.skill
                    if not queue:
                        x=skill_input(e.obs['observation'],e.obs['desired_goal'],stats,skill)
                        pred=model(torch.tensor(x,device='cuda')[None])[0].cpu().numpy();actions,raw=decode_actions(pred,stats)
                        queue=[(actions[i].copy(),raw[i].copy()) for i in range(H)]
                    action,raw=queue.pop(0);sat+=int((abs(raw)>=1).sum());advance(e,action)
                    event=oracle.after_action(e)
                    trace.append({'step':step,'skill_id':skill,'skill':SKILLS[skill],'action':action.tolist(),'scene':e.scene(),'event':event})
                    if event:
                        events.append(dict(event,step=step+1))
                        queue.clear() # Old skill actions may never survive a switch.
                        if event['event']=='timeout' or oracle.done:break
            goal=float(np.linalg.norm(e.obs['observation'][3:6]-e.obs['desired_goal']));home=float(np.linalg.norm(e.obs['observation'][:3]-e.home))
            success=bool(oracle.done and e.success() and home<.02)
            r={'seed':seed,'group':group,'H':H,'K':8,'success':success,'steps':e.steps,'events':events,
               'first_failure':None if success else SKILLS[oracle.skill],'failure_reason':None if success else 'skill_timeout' if oracle.skill_steps>=100 else 'task_budget',
               'goal_distance_m':goal,'home_distance_m':home,'saturation_fraction':sat/(4*e.steps),'wall_seconds':time.perf_counter()-begin,'trace':trace}
            reports.append(r);save(ROOT/f'{group}_{seed}_H{H}.json',r);save(ROOT/f'{group}_H{H}.json',reports)
            print('ROLLOUT',group,H,seed,success,r['first_failure'],e.steps,flush=True)
        finally:
            if writer:writer.close()
            e.close()
    return reports


def audit_unseen():
    used=[]
    def walk(obj,path):
        if isinstance(obj,dict):
            if isinstance(obj.get('seed'),int) and 200<=obj['seed']<=211:used.append(str(path))
            for k,v in obj.items():
                if k in ('train_seeds','validation_seeds','development_seeds') and isinstance(v,list) and set(v)&set(range(200,212)):used.append(str(path))
                walk(v,path)
        elif isinstance(obj,list):
            for v in obj:walk(v,path)
    for path in Path('artifacts').rglob('*.json'):
        if ROOT in path.parents:continue
        try:walk(json.loads(path.read_text(encoding='utf-8-sig')),path)
        except (ValueError,UnicodeError):pass
    save(ROOT/'unseen_audit.json',{'prior_actual_seed_usage':used})
    if used:raise RuntimeError('unseen previously used; no replacement seeds')


def main():
    if (ROOT/'run_started.json').exists():raise RuntimeError('Single training run already started')
    save(ROOT/'run_started.json',{'max_training_attempts':1,'budget_seconds':900,'task_start':BEGIN})
    try:
        model,stats=train();train_reports=run_group(model,stats,list(range(100,116)),'train',1);val=run_group(model,stats,list(range(116,120)),'validation',1)
        ns=sum(r['success'] for r in train_reports);nv=sum(r['success'] for r in val)
        save(ROOT/'selection.json',{'checkpoint':'checkpoint.pt','train_successes':ns,'validation_successes':nv,'qualified':ns>=12 and nv>=3,'main_H':1})
        if ns>=12 and nv>=3:
            audit_unseen();u1=run_group(model,stats,list(range(200,212)),'unseen',1);u4=run_group(model,stats,list(range(200,212)),'unseen',4)
            passed=sum(r['success'] for r in u1)>=8
            save(ROOT/'conclusion.json',{'engineering_gate':passed,'unseen_H1':sum(r['success'] for r in u1),'unseen_H4':sum(r['success'] for r in u4)})
        else:save(ROOT/'conclusion.json',{'engineering_gate':False,'reason':'development gate failed; simplified route sealed; unseen not opened'})
    except Exception as ex:
        save(ROOT/'failure.json',{'error':str(ex),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
    finally:save(ROOT/'budget.json',{'elapsed_task_seconds':time.time()-BEGIN,'limit_seconds':900,'training_attempts':1,'setup_charge_seconds':120})

if __name__=='__main__':main()
