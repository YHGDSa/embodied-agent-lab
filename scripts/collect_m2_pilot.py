"""M2 Pilot capture at env.step boundary; no API or learned fallback."""
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from embodied.m1 import Fetch, SKILLS

ROOT=Path('artifacts/m2/pilot')
def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')

def advance(e,action):
    e.obs,_,terminated,truncated,_=e.env.step(action)
    e.steps+=1
    e.lift_seen=bool(e.lift_seen or (e.grasped() and e.obs['observation'][5]>e.height+.06))
    return terminated,truncated

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'attempts.json').exists():
        raise RuntimeError('Attempts already recorded; refusing to repeat collection')
    attempts=[]; successes=[]
    for seed in range(100,130):
        e=Fetch(seed)
        rows=[]; rgb=[]; start=time.perf_counter()
        original=e.env.step
        def step(action):
            before=e.obs
            action=np.clip(np.asarray(action),-1,1).copy()
            rgb.append(np.asarray(Image.fromarray(e.env.render()).resize((128,128),Image.Resampling.BILINEAR)))
            wall=time.perf_counter()-start
            after,reward,term,trunc,info=original(action)
            rows.append((before['observation'].copy(),before['desired_goal'].copy(),action,
                         after['observation'].copy(),term,trunc,wall,time.perf_counter()-start))
            return after,reward,term,trunc,info
        e.env.step=step
        record={'seed':seed,'status':'started'}
        attempts.append(record); save(ROOT/'attempts.json',attempts)
        try:
            for skill in SKILLS:
                e.execute(skill)
                if not e.verify(skill): raise RuntimeError('oracle skill failed: '+skill)
            home=float(np.linalg.norm(e.obs['observation'][:3]-e.home))
            success=e.success() and home<.02
            record.update(success=bool(success),home_distance_m=home,steps=e.steps,wall_seconds=time.perf_counter()-start)
            if not success: record['error']='terminal oracle/home failed'
        except Exception as ex:
            record.update(success=False,error=str(ex),steps=e.steps)
        finally:
            folder=ROOT/f'episode_{seed}'
            folder.mkdir(exist_ok=True)
            if rows:
                np.savez_compressed(folder/'transitions.npz',obs=np.array([r[0] for r in rows]),goal=np.array([r[1] for r in rows]),
                    action=np.array([r[2] for r in rows]),next_obs=np.array([r[3] for r in rows]),
                    terminated=np.array([r[4] for r in rows]),truncated=np.array([r[5] for r in rows]),
                    step=np.arange(len(rows)),sim_time=np.arange(len(rows))*.04,
                    wall_t=np.array([r[6] for r in rows]),wall_next=np.array([r[7] for r in rows]))
                np.savez_compressed(folder/'rgb.npz',rgb=np.array(rgb),final=e.env.render())
            record['status']='completed'
            save(folder/'metadata.json',dict(record,action_dtype='float64 (actual expert env.step input)',
                 coordinates='Fetch world xyz; action xyz normalized displacement, fourth gripper command',
                 rgb='default Fetch camera, 640x480 resized bilinear to128x128; no overlays',dt=.04))
            e.close()
        if record['success']: successes.append(seed)
        save(ROOT/'attempts.json',attempts)
        print('COLLECT',seed,record['success'],len(successes),flush=True)
        if len(successes)==20: break
    split={'train':successes[:16],'validation':successes[16:20]}
    save(ROOT/'split.json',split)
    replay=[]
    for seed in successes:
        data=np.load(ROOT/f'episode_{seed}'/'transitions.npz')
        e=Fetch(seed); before_error=after_error=0.
        try:
            for i,action in enumerate(data['action']):
                e.env.render()  # Match capture's mj_forward render callback boundary.
                before_error=max(before_error,float(np.max(abs(e.obs['observation']-data['obs'][i]))))
                advance(e,action)
                after_error=max(after_error,float(np.max(abs(e.obs['observation']-data['next_obs'][i]))))
            home=float(np.linalg.norm(e.obs['observation'][:3]-e.home))
            replay.append({'seed':seed,'max_obs_error':before_error,'max_next_obs_error':after_error,
                           'tolerance':1e-9,'success':e.success(),'home_distance_m':home,
                           'passed':before_error<1e-9 and after_error<1e-9 and e.success() and home<.02})
        finally: e.close()
    save(ROOT/'replay.json',replay)
    print('REPLAY',sum(r['passed'] for r in replay),'/',len(replay))

if __name__=='__main__':main()
