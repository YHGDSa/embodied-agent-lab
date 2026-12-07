"""Build GitHub-inline GIFs from existing recordings, without slides or new experiments."""
from pathlib import Path
import hashlib
import json
import shutil
import imageio.v2 as imageio
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/media'

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    specs=[('m1_deepseek','artifacts/m1/deepseek/demo.mp4',2),
           ('act_success','artifacts/new_m2/act/fp32/seed_1001.mp4',5),
           ('act_failure','artifacts/new_m2/act/fp32/seed_1000.mp4',5)]
    manifest={'new_experiments':0,'presentation':'paragraph + corresponding raw-motion GIF','clips':[]}
    for name,source,stride in specs:
        src=ROOT/source; before=digest(src)
        r=imageio.get_reader(src); meta=r.get_meta_data(); frames=list(r.iter_data()); r.close()
        fps=meta['fps']; assert meta['size']==(640,480)
        indices=list(range(0,len(frames),stride))
        sampled=[Image.fromarray(frames[i]).resize((480,360),Image.Resampling.LANCZOS) for i in indices]
        durations=[round(min(stride,len(frames)-i)*1000/fps) for i in indices]
        assert all(d%10==0 for d in durations)
        atlas=Image.new('RGB',(160*10,120*((len(sampled)+9)//10)))
        for i,im in enumerate(sampled): atlas.paste(im.resize((160,120)),((i%10)*160,(i//10)*120))
        palette=atlas.quantize(colors=256)
        converted=[im.quantize(palette=palette,dither=Image.Dither.FLOYDSTEINBERG) for im in sampled]
        gif=OUT/f'{name}.gif'
        converted[0].save(gif,save_all=True,append_images=converted[1:],duration=durations,loop=0,optimize=False,disposal=2)
        shutil.copyfile(src,OUT/f'{name}.mp4')
        decoded=Image.open(gif); count=decoded.n_frames; total=0
        for i in range(count): decoded.seek(i); total+=decoded.info.get('duration',0)
        assert total==round(len(frames)*1000/fps), (name,total)
        assert gif.stat().st_size<5_000_000
        assert before==digest(src)==digest(OUT/f'{name}.mp4')
        sampled[len(sampled)//2].save(OUT/f'{name}_preview.png')
        manifest['clips'].append({'name':name,'source':source,'source_sha256':before,'source_frames':len(frames),'source_fps':fps,
                                 'gif':gif.relative_to(ROOT).as_posix(),'mp4':f'docs/media/{name}.mp4','gif_size':[480,360],
                                 'gif_frames':count,'gif_duration_ms':total,'gif_bytes':gif.stat().st_size,'source_unchanged':True,
                                 'speed':1,'loop':True,'added_slides':False,'upscaled':False})
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
