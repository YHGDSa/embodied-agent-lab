import csv
import json
import random
import subprocess
import threading
import time
from pathlib import Path
import numpy as np
import torch
from embodied.m2 import StateChunkTransformer, statistics, examples, masked_loss
from scripts.collect_m2_pilot import ROOT,save

def gpu():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])

def main():
    out=ROOT/'training'; out.mkdir(exist_ok=True)
    if (out/'checkpoint.pt').exists():raise RuntimeError('Checkpoint exists; no repeat training')
    replay=json.loads((ROOT/'replay.json').read_text())
    if len(replay)!=20 or not all(r['passed'] for r in replay):raise RuntimeError('Replay gate failed')
    split=json.loads((ROOT/'split.json').read_text())
    episodes={s:dict(np.load(ROOT/f'episode_{s}'/'transitions.npz')) for s in sum(split.values(),[])}
    stats=statistics([episodes[s] for s in split['train']])
    train=examples([episodes[s] for s in split['train']],stats)
    val=examples([episodes[s] for s in split['validation']],stats)
    config={'model':'State-Chunk Transformer','input':28,'action':4,'K':8,'H':1,'layers':2,'width':128,'heads':4,
            'batch_size':128,'steps':500,'learning_rate':.001,'seed':0,'overfit_max_steps':200,
            'device':'cuda','torch':str(torch.__version__),'train_seeds':split['train'],'validation_seeds':split['validation']}
    save(out/'config.json',config);save(out/'statistics.json',{k:v.tolist() for k,v in stats.items()})
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; report before selecting authorized fallback')
    baseline=gpu(); samples=[baseline]; stop=threading.Event()
    def poll():
        while not stop.wait(.5):samples.append(gpu())
    monitor=threading.Thread(target=poll,daemon=True);monitor.start()
    torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0); random.seed(0)
    torch.cuda.reset_peak_memory_stats()
    train=tuple(t.cuda() for t in train); val=tuple(t.cuda() for t in val)
    probe=StateChunkTransformer().cuda();opt=torch.optim.AdamW(probe.parameters(),lr=.001)
    fixed=tuple(t[:128] for t in train)
    initial=float(masked_loss(probe(fixed[0]),fixed[1],fixed[2]).detach())
    begin=time.perf_counter(); curve=[]
    for i in range(200):
        opt.zero_grad(); loss=masked_loss(probe(fixed[0]),fixed[1],fixed[2]);loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in probe.parameters() if p.grad is not None):raise RuntimeError('nonfinite probe loss/gradient')
        torch.nn.utils.clip_grad_norm_(probe.parameters(),1);opt.step()
        with torch.no_grad():final=float(masked_loss(probe(fixed[0]),fixed[1],fixed[2]))
        curve.append({'step':i+1,'loss':final})
        if final<=initial*.2:break
    save(out/'overfit.json',{'initial_loss':initial,'final_loss':final,'steps':len(curve),'reduction':1-final/initial,
                           'passed':final<=initial*.2,'seconds':time.perf_counter()-begin,'curve':curve})
    del probe,opt,fixed
    torch.cuda.empty_cache();torch.manual_seed(0)
    model=StateChunkTransformer().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001)
    begin=time.perf_counter();history=[]
    for step in range(500):
        idx=torch.randint(len(train[0]),(128,),device='cuda')
        x,y,m=(t[idx] for t in train)
        opt.zero_grad();loss=masked_loss(model(x),y,m)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite main loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        row={'step':step+1,'train_loss':float(loss.detach())}
        if (step+1)%50==0 or step==0:
            with torch.no_grad():row['validation_loss']=float(masked_loss(model(val[0]),val[1],val[2]))
            print(row,flush=True)
        history.append(row)
    torch.cuda.synchronize();elapsed=time.perf_counter()-begin
    save(out/'loss.json',history)
    save(out/'pre_reload_metrics.json',{'seconds_500_steps':elapsed,'allocated_peak_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_peak_mib':torch.cuda.max_memory_reserved()/2**20,'nvidia_before_mib':baseline,'nvidia_max_total_mib':max(samples)})
    model.eval()
    test=train[0][:16]
    with torch.no_grad():reference=model(test).clone()
    torch.save({'model':model.state_dict(),'statistics':{k:torch.tensor(v) for k,v in stats.items()},'config':config},out/'checkpoint.pt')
    loaded=StateChunkTransformer().cuda();loaded.load_state_dict(torch.load(out/'checkpoint.pt',weights_only=True)['model']);loaded.eval()
    with torch.no_grad():delta=float((loaded(test)-reference).abs().max())
    stop.set();monitor.join();samples.append(gpu())
    save(out/'metrics.json',{'parameters':sum(p.numel() for p in model.parameters()),'seconds_500_steps':elapsed,
         'allocated_peak_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_peak_mib':torch.cuda.max_memory_reserved()/2**20,
         'nvidia_before_mib':baseline,'nvidia_max_total_mib':max(samples),'nvidia_delta_mib':max(samples)-baseline,
         'nvidia_samples_mib':samples,'checkpoint_max_output_error':delta,'finite_loss':all(np.isfinite(r['train_loss']) for r in history)})
    save(out/'loss.json',history)
    with (out/'loss.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['step','train_loss','validation_loss']);w.writeheader();w.writerows(history)
    print('TRAIN COMPLETE',elapsed,'reload_error',delta,flush=True)

if __name__=='__main__':main()
