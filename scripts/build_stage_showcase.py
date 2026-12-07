"""Offline media editing only. Never imports the simulation, planner or models."""
from pathlib import Path
import hashlib
import json
import subprocess

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/stage_showcase'
FPS = 25
SIZE = (1120, 720)
BG = '#101923'
FG = '#edf3f8'
MUTED = '#a6b5c5'
TEAL = '#67dfc1'
AMBER = '#ffcb79'
RED = '#ff9898'


def font(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc', size)


def txt(im, xy, s, size=24, color=FG, bold=False):
    ImageDraw.Draw(im).text(xy, s, font=font(size, bold), fill=color, spacing=12)


def base(category, title, color):
    im = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(im)
    d.rectangle((32, 32, 39, 112), fill=color)
    txt(im, (56, 29), category, 20, color, True)
    txt(im, (56, 65), title, 34, bold=True)
    d.line((32, 642, 1088, 642), fill='#344454', width=1)
    txt(im, (32, 659), 'Embodied_AGENT  /  阶段交付  /  2026.12.07', 18, MUTED)
    return im


def inventory():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('artifacts/m1', 'artifacts/m2')
            for p in sorted((ROOT / folder).rglob('*')) if p.is_file()}


def load_frames(path):
    r = imageio.get_reader(ROOT / path)
    meta = r.get_meta_data()
    frames = list(r.iter_data())
    r.close()
    assert meta['size'] == (640, 480) and meta['fps'] == FPS
    return frames, {k: meta[k] for k in ('size', 'fps', 'duration', 'codec')}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = inventory()
    v2 = json.loads((ROOT / 'artifacts/m1/contract_v2/validation_summary.json').read_text('utf-8'))
    api = json.loads((ROOT / 'artifacts/m1/deepseek/report.json').read_text('utf-8'))
    rule = json.loads((ROOT / 'artifacts/m1/drop_failure.json').read_text('utf-8'))
    m2 = json.loads((ROOT / 'artifacts/m2/skill_conditioned_v1/summary.json').read_text('utf-8'))
    assert api['success'] and api['planner'] == 'deepseek' and len(api['api_metrics']) == 3
    assert rule['planner'] == 'rule' and not rule['success']
    assert all(g['episodes'] == g['successes'] == 12 and g['entered_recovery'] == 0 for g in v2['evaluation']['groups'])
    assert [(g['episodes'], g['successes']) for g in m2] == [(16, 0), (4, 0)]

    specs = [
        ('api', 0, 200, 'artifacts/m1/deepseek/demo.mp4', 'artifacts/m1/deepseek/report.json'),
        ('v2_data', 200, 425, None, 'artifacts/m1/contract_v2/validation_summary.json'),
        ('rule_failure', 425, 525, 'artifacts/m1/drop_failure.mp4', 'artifacts/m1/drop_failure.json'),
        ('m2_failure', 525, 634, 'artifacts/m2/skill_conditioned_v1/train_100_H1.mp4', 'artifacts/m2/skill_conditioned_v1/train_100_H1.json'),
        ('sealed', 634, 750, None, 'artifacts/m2/skill_conditioned_v1/summary.json'),
    ]
    frames = {}
    metadata = {}
    for name, _, _, source, _ in specs:
        if source:
            frames[name], metadata[name] = load_frames(source)
    api_card = base('01 / 真实 API 历史契约原片｜脚本物理执行', 'DeepSeek 规划 → 脚本执行 → 物理 Oracle', TEAL)
    txt(api_card, (704, 160), 'original-v1 · seed 42', 24, TEAL, True)
    txt(api_card, (704, 214), '3 次请求后成功\n135 个物理控制步\n\n输入：仿真真值状态\n执行：脚本技能\n核验：独立物理 Oracle', 23)
    txt(api_card, (704, 472), '非学习策略、非视觉\n此片非 v2 同批实验录像\nAPI 等待未录入\n视频时长不代表实时性能', 21, AMBER)
    txt(api_card, (32, 615), '来源：m1/deepseek/demo.mp4  ·  原始画面 640×480，按原像素嵌入', 18, MUTED)

    data_card = base('02 / 离线归档统计卡｜v2 独立验证（无全量录屏）', '12 个独立正常初态 · 两个恢复条件', TEAL)
    txt(data_card, (56, 154), 'seed 16–27  /  单机械臂、单物块抓放  /  共 24 回合', 25, MUTED)
    for x, label, g in zip((56, 595), ('无恢复条件', '完整恢复条件'), v2['evaluation']['groups']):
        ImageDraw.Draw(data_card).rounded_rectangle((x, 218, x+465, 428), 18, fill='#1c2b39')
        txt(data_card, (x+28, 238), label, 27)
        txt(data_card, (x+28, 284), f"{g['successes']} / {g['episodes']}", 66, TEAL, True)
        txt(data_card, (x+28, 379), '首次计划即完成', 23, MUTED)
    txt(data_card, (56, 461), '恢复触发 0 次 · 本组不证明恢复模块收益', 30, AMBER, True)
    txt(data_card, (56, 511), '开发 4/4；总规划请求 28/60；API 等待总计 211.851 秒。', 23)
    txt(data_card, (56, 552), '上一段非本批录像；新旧 seed 不同，不称严格因果提升。', 22, MUTED)
    txt(data_card, (56, 594), '来源：m1/contract_v2/validation_summary.json → evaluation.groups', 19, MUTED)

    rule_card = base('03 / 离线规则控制原片｜planner=rule（非 API / 非学习策略）', 'M1 待验证边界示意 · 受控掉落失败', AMBER)
    txt(rule_card, (704, 159), 'seed 42 · 无恢复', 27, AMBER, True)
    txt(rule_card, (704, 218), '抬升后受控掉落\n终态物理核验失败\n\n这是规则规划演示\n执行仍为脚本技能', 24)
    txt(rule_card, (704, 420), '非 DeepSeek 线上恢复实测\n恢复收益未完成对称验证\n非 v2 独立评测录像', 21, AMBER)
    txt(rule_card, (32, 615), '来源：m1/drop_failure.mp4  ·  原始画面 640×480，按原像素嵌入', 18, MUTED)

    fail_card = base('04 / M2 简化学习策略闭环失败原片｜无专家接管', '技能条件化状态策略 · pick 超时', RED)
    txt(fail_card, (704, 158), 'train seed 100 · H=1', 24, RED, True)
    txt(fail_card, (704, 214), 'approach 完成\npick 超时，闭环失败\n\n该路线最终评测\ntrain：0 / 16\nvalidation：0 / 4', 24)
    txt(fail_card, (704, 472), '20 条数据，2630 帧对齐\n管线通过 ≠ 学习控制通过\n非端到端 ACT / CVAE\n非视觉策略', 21, AMBER)
    txt(fail_card, (32, 615), '来源：m2/skill_conditioned_v1/train_100_H1.mp4  ·  原始画面 640×480', 18, MUTED)

    end_card = base('05 / 阶段交付封存声明｜本轮收口', 'M1 正常场景闭环通过 · 保留能力边界', TEAL)
    txt(end_card, (56, 165), '真实 API 规划 + 仿真真值 + 脚本技能 + 物理核验', 30)
    txt(end_card, (56, 222), '恢复收益仍未充分验证；不外推视觉、真机或泛化能力。', 26, AMBER)
    ImageDraw.Draw(end_card).rounded_rectangle((40, 310, 1080, 510), 20, fill='#34232b')
    txt(end_card, (64, 335), 'M2 学习闭环未通过', 44, RED, True)
    txt(end_card, (64, 407), '已封存，未进入部署优化', 38, FG, True)
    txt(end_card, (56, 532), '未进入 unseen；无量化/编译加速成果；旧 Pilot 遥测缺项保留。', 23, MUTED)
    txt(end_card, (56, 570), '仅剪辑现有素材 · 无新增实验 · 不自动开启下一阶段', 23, MUTED)
    txt(end_card, (56, 598), '来源：技能条件化最终验收报告及 summary.json；完整来源表见交付文档', 19, MUTED)
    cards = dict(api=api_card, v2_data=data_card, rule_failure=rule_card, m2_failure=fail_card, sealed=end_card)

    video = OUT / 'embodied_stage_30s.mp4'
    writer = imageio.get_writer(video, fps=FPS, codec='libx264', quality=8,
                               macro_block_size=None, ffmpeg_params=['-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
    segments = []
    for name, start, stop, source, evidence in specs:
        n = len(frames.get(name, []))
        for idx in range(stop-start):
            im = cards[name].copy()
            if source:
                im.paste(Image.fromarray(frames[name][min(idx, n-1)]), (32, 132))
                if idx >= n:
                    ImageDraw.Draw(im).rectangle((32, 574, 672, 612), fill=BG)
                    txt(im, (48, 578), '原片结束 · 尾帧停留', 20, AMBER)
            ImageDraw.Draw(im).rectangle((32, 704, 32+int(1056*(start+idx+1)/750), 709), fill=TEAL)
            writer.append_data(np.asarray(im))
            if idx == min(40, stop-start-1):
                im.save(OUT / f'{name}_preview.png')
        segments.append(dict(name=name, start_seconds=start/FPS, end_seconds=stop/FPS,
                             source=source, evidence=evidence, source_metadata=metadata.get(name),
                             source_frames=n, source_range_seconds=[0, n/FPS] if source else None,
                             tail_hold_seconds=max(0, stop-start-n)/FPS if source else 0,
                             speed=1 if source else None))
    writer.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(video), '-f', 'null', '-'], check=True)
    r = imageio.get_reader(video)
    meta = r.get_meta_data()
    count = sum(1 for _ in r.iter_data())
    r.close()
    assert count == 750 and 25 <= meta['duration'] <= 35 and meta['size'] == SIZE
    after = inventory()
    assert before == after, 'Historical artifact mutation detected'
    (OUT / 'manifest.json').write_text(json.dumps(dict(duration_seconds=meta['duration'], frames=count,
        fps=FPS, canvas_size=SIZE, footage_size=[640,480], footage_upscaled=False, audio=False,
        segments=segments, historical_artifacts_unchanged=True, historical_sha256=before,
        video_sha256=hashlib.sha256(video.read_bytes()).hexdigest()), ensure_ascii=False, indent=2), 'utf-8')
    contact = Image.new('RGB', (1120, 720*5))
    for idx, name in enumerate(cards):
        contact.paste(Image.open(OUT / f'{name}_preview.png'), (0, idx*720))
    contact.resize((560,1800)).save(OUT / 'final_contact_sheet.jpg')
    print(json.dumps(dict(video=str(video), duration=meta['duration'], frames=count,
                         historical_files_unchanged=len(before)), ensure_ascii=False))


if __name__ == '__main__':
    main()
