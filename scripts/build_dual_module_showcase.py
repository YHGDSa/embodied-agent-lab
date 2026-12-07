"""Offline editing of existing footage and JSON only; no simulator/model imports."""
from pathlib import Path
import hashlib
import json
import subprocess
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
from build_stage_showcase import base, txt, FG, MUTED, TEAL, AMBER, RED, BG, SIZE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/dual_module_showcase'
FPS=25

def read(name): return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def card(category,title,color=TEAL):
    im=base(category,title,color)
    ImageDraw.Draw(im).rectangle((0,648,1120,699),fill=BG)
    txt(im,(32,659),'Embodied_AGENT / M1 + 新 M2 独立模块交付 / 2026.12.07',18,MUTED)
    return im

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    evidence=['artifacts/m1/deepseek/report.json','artifacts/m1/contract_v2/validation_summary.json',
              'artifacts/new_m2/summary.json','artifacts/new_m2/act/fp32/episodes.json',
              'artifacts/m2/skill_conditioned_v1/summary.json']
    footage={'m1_api':'artifacts/m1/deepseek/demo.mp4',
             'act_success':'artifacts/new_m2/act/fp32/seed_1001.mp4',
             'act_failure':'artifacts/new_m2/act/fp32/seed_1000.mp4'}
    protected=evidence+list(footage.values())+['artifacts/stage_showcase/embodied_stage_30s.mp4']
    before={p:digest(ROOT/p) for p in protected}
    m=read('artifacts/new_m2/summary.json'); c=m['configurations']; micro=c['micro']
    v2=read(evidence[1]); api=read(evidence[0]); episodes={e['seed']:e for e in read(evidence[3])}
    assert api['success'] and api['planner']=='deepseek'
    assert all(g['episodes']==g['successes']==12 and g['entered_recovery']==0 for g in v2['evaluation']['groups'])
    assert c['fp32']['successes']==c['fp16']['successes']==36 and episodes[1001]['success'] and not episodes[1000]['success']
    assert not m['optimization_engineering_gate_passed']
    frames={}; metadata={}
    for name,path in footage.items():
        r=imageio.get_reader(ROOT/path); meta=r.get_meta_data(); frames[name]=list(r.iter_data()); r.close()
        assert meta['size']==(640,480)
        metadata[name]={'fps':meta['fps'],'frames':len(frames[name]),'duration_s':len(frames[name])/meta['fps'],'size':meta['size']}

    intro=card('01 / 项目总览｜两套独立任务域','具身规划核验 · 视觉策略推理评测')
    for x,label,title,lines,color in [
        (40,'M1 / Fetch','真实 API 规划与物理核验','仿真真值状态 → DeepSeek\n脚本技能 → 独立物理 Oracle',TEAL),
        (580,'新 M2 / ALOHA','官方视觉 ACT 与推理剖析','RGB + 关节状态 → ACT\n物理闭环 → 成功率 / 时延 / 显存',AMBER)]:
        ImageDraw.Draw(intro).rounded_rectangle((x,164,x+500,440),18,fill='#1c2b39')
        txt(intro,(x+24,186),label,25,color,True); txt(intro,(x+24,238),title,27,bold=True)
        txt(intro,(x+24,307),lines,24)
    txt(intro,(56,480),'Windows 原生 · RTX 4060 8GB · MuJoCo',30,bold=True)
    txt(intro,(56,540),'模块未直连；旧简化 M2 失败路线保持封存。',25,AMBER)

    m1=card('02 / M1｜真实 API 历史原片 · 仿真真值 + 脚本执行','DeepSeek 规划 → 技能执行 → 物理核验')
    txt(m1,(704,160),'Fetch · seed 42',26,TEAL,True)
    txt(m1,(704,215),'original-v1 旧契约\n3 次请求后成功\n135 个物理步\n\n输入：仿真真值状态\n动作：脚本技能',23)
    txt(m1,(704,460),'非视觉 / 非学习控制\n此片不是 v2 评测录像\nAPI 等待未录入\n片长不代表实时性能',21,AMBER)
    txt(m1,(32,615),'源：m1/deepseek/demo.mp4 · 原速 · 640×480 原像素嵌入',18,MUTED)

    data=card('03 / M1｜v2 归档统计卡 · 无同批全量录像','独立正常场景 · 两个恢复条件')
    for x,label,g in zip([56,595],['无恢复条件','完整恢复条件'],v2['evaluation']['groups']):
        ImageDraw.Draw(data).rounded_rectangle((x,185,x+465,403),18,fill='#1c2b39')
        txt(data,(x+24,209),label,26); txt(data,(x+24,259),f"{g['successes']} / {g['episodes']}",64,TEAL,True)
        txt(data,(x+24,353),'首次计划完成',24,MUTED)
    txt(data,(56,440),'同 12 个独立初态 · 共 24 回合 · 恢复触发 0 次',28,bold=True)
    txt(data,(56,501),'本组不证明恢复收益；不外推视觉、真机或泛化。',26,AMBER)
    txt(data,(56,567),'源：m1/contract_v2/validation_summary.json → evaluation.groups',20,MUTED)

    success=card('04 / 新 M2｜官方预训练视觉 ACT · 预选成功回合','ALOHA 方块交接基准 · FP32',AMBER)
    txt(success,(704,158),'seed 1001 · 成功',27,TEAL,True)
    txt(success,(704,214),'RGB 480×640\n+ 14D 关节状态\n\n动作由 ACT 网络输出\n无专家接管\nchunk 100 / 执行 100',23)
    txt(success,(704,472),'按环境接触奖励判成功\n不代表稳定空中交接\n官方权重 · 本轮未训练',21,AMBER)
    txt(success,(32,615),'源：new_m2/act/fp32/seed_1001.mp4 · 50→25fps 时间轴采样 · 原速',17,MUTED)

    fail=card('05 / 新 M2｜同组预选失败回合 · 失败保留在分母','400 步结束仍失败 · 不用成功片替代统计',RED)
    txt(fail,(704,158),'seed 1000 · 失败',27,RED,True)
    txt(fail,(704,214),'FP32 原始回合\n400 步达到时间上限\n最大奖励 1 / 4\n\n全部固定 50 seeds\nFP32：36 / 50\nFP16：36 / 50',23)
    txt(fail,(704,500),'两种精度成败逐 seed 一致\n50 回合不等于论文全量\n不证明跨分布泛化',20,AMBER)
    txt(fail,(32,615),'源：new_m2/act/fp32/seed_1000.mp4 · 400 帧 / 50fps → 8 秒原速',17,MUTED)

    metrics=card('06 / 新 M2｜同权重 · 同 seed · 独立预热微基准','成功率—延迟—显存：保留 FP32 默认',AMBER)
    txt(metrics,(56,143),'每精度预热 50 次 + 500 次真实 chunk 预测；7 份缓存观测循环',23,MUTED)
    columns=[56,580,830]
    for x,label in zip(columns,['指标','FP32','FP16 autocast']): txt(metrics,(x,204),label,27,TEAL,True)
    rows=[('闭环成功率','36 / 50','36 / 50'),
          ('chunk 端到端 p95',f"{micro['fp32']['chunk_end_to_end_ms']['p95']:.2f} ms",f"{micro['fp16']['chunk_end_to_end_ms']['p95']:.2f} ms"),
          ('torch allocated 峰值',f"{micro['fp32']['allocated_peak_mib']:.1f} MiB",f"{micro['fp16']['allocated_peak_mib']:.1f} MiB")]
    for y,row in zip([265,326,387],rows):
        for x,label in zip(columns,row): txt(metrics,(x,y),label,26)
    txt(metrics,(56,456),'p95 改善 6.6%，显存未降；未达预设工程收益门槛。',27,AMBER,True)
    txt(metrics,(56,505),'allocated 不含驱动 / CUDA 上下文 / OpenGL；不是整机显存。',22,MUTED)
    txt(metrics,(56,544),'单回合 50Hz 节拍实测约 47.87Hz（含冷启动）；未证稳定 50Hz。',22,MUTED)
    txt(metrics,(56,587),'源：new_m2/summary.json · 微基准时延不等于闭环控制周期',19,MUTED)

    end=card('07 / 阶段结论｜现有证据交付 · 不追加实验','两个独立模块 · 能力与边界同时交付')
    txt(end,(56,156),'M1：正常场景真实 API 闭环已验证',33,TEAL,True)
    txt(end,(56,215),'恢复收益未充分验证；仿真真值与脚本技能。',25,AMBER)
    txt(end,(56,286),'新 M2：ACT 36/50；FP16 本批成功率保持',33,TEAL,True)
    txt(end,(56,346),'收益未达门槛，FP32 默认；非稳定实时或真机部署。',25,AMBER)
    ImageDraw.Draw(end).rounded_rectangle((40,419,1080,522),16,fill='#34232b')
    txt(end,(64,439),'旧简化 M2：学习闭环失败，继续封存',30,RED,True)
    txt(end,(56,553),'报告、逐回合结果、失败录像与历史缺项全部保留。',24)
    txt(end,(56,597),'本片仅剪辑现有素材；未启动新仿真 / API / 训练 / 优化。',21,MUTED)

    cards={'intro':intro,'m1_api':m1,'m1_data':data,'act_success':success,'act_failure':fail,'metrics':metrics,'conclusion':end}
    specs=[('intro',3,None),('m1_api',6,footage['m1_api']),('m1_data',6,None),('act_success',6,footage['act_success']),('act_failure',8,footage['act_failure']),('metrics',10,None),('conclusion',6,None)]
    target=OUT/'embodied_dual_modules_45s.mp4'
    writer=imageio.get_writer(target,fps=FPS,codec='libx264',quality=8,macro_block_size=None,ffmpeg_params=['-pix_fmt','yuv420p','-movflags','+faststart'])
    segments=[]; offset=0
    try:
        for name,duration,source in specs:
            cards[name].save(OUT/f'{name}_card.png')
            for i in range(duration*FPS):
                im=cards[name].copy()
                if source:
                    meta=metadata[name]; idx=int(i*meta['fps']/FPS)
                    im.paste(Image.fromarray(frames[name][min(idx,len(frames[name])-1)]),(32,132))
                    if idx>=len(frames[name]):
                        ImageDraw.Draw(im).rectangle((32,574,672,612),fill=BG)
                        txt(im,(48,579),'原片结束 · 尾帧停留',20,AMBER)
                ImageDraw.Draw(im).rectangle((32,704,32+int(1056*(offset*FPS+i+1)/(45*FPS)),709),fill=TEAL)
                writer.append_data(np.asarray(im))
                if i==min(50,duration*FPS-1): im.save(OUT/f'{name}_preview.png')
            segments.append({'name':name,'start_s':offset,'end_s':offset+duration,'source':source,'source_metadata':metadata.get(name),'speed':1 if source else None,'tail_hold_s':max(0,duration-metadata[name]['duration_s']) if source else 0})
            offset+=duration
    finally: writer.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(target),'-f','null','-'],check=True)
    r=imageio.get_reader(target); meta=r.get_meta_data(); count=sum(1 for _ in r.iter_data()); r.close()
    assert count==1125 and meta['duration']==45 and meta['size']==SIZE
    after={p:digest(ROOT/p) for p in protected}; assert before==after
    manifest={'duration_s':45,'fps':FPS,'frames':count,'canvas_size':SIZE,'footage_size':[640,480],'footage_upscaled':False,'audio':False,'source_files_unchanged':True,'source_sha256':before,'segments':segments,'new_experiments':0,'verification':'ffmpeg full decode and sequential frame count passed'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    contact=Image.new('RGB',(1120,360*4),BG)
    for i,name in enumerate(cards): contact.paste(Image.open(OUT/f'{name}_preview.png').resize((560,360)),((i%2)*560,(i//2)*360))
    contact.save(OUT/'contact_sheet.jpg')
    print(json.dumps({'video':str(target),'frames':count,'duration_s':45,'source_files_unchanged':True}))

if __name__=='__main__': main()
