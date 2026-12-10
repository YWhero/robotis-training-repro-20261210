"""Sample native frames for episode-specific, visually checked point proposals."""
from pathlib import Path
import concurrent.futures
import json
import cv2
from PIL import Image, ImageDraw
from labeling_storage import Dataset, atomic_json

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data/lerobot/Task_000943_SH5_head_tactile_lerobot_v21'

def prepare(ep):
    ds = Dataset(DATA)
    folder = OUT / f'ep{ep:03d}'
    folder.mkdir(exist_ok=True)
    count = ds.episode(ep)['length']
    indices = list(range(0, count, 20))
    writer = cv2.VideoWriter(str(folder/'samples.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 1.5, (1280,720))
    cap = cv2.VideoCapture(str(ds.video(ep)))
    thumbs = []
    for i in range(count):
        ok, frame = cap.read()
        if not ok: raise RuntimeError((ep, i))
        if i % 20 == 0:
            writer.write(frame)
            thumbs.append(Image.fromarray(cv2.cvtColor(cv2.resize(frame,(320,180)), cv2.COLOR_BGR2RGB)))
    cap.release(); writer.release()
    sheet = Image.new('RGB',(1600,205*((len(indices)+4)//5)))
    draw = ImageDraw.Draw(sheet)
    for j,(i,im) in enumerate(zip(indices,thumbs)):
        x,y=j%5*320,j//5*205
        sheet.paste(im,(x,y+25)); draw.text((x+4,y+4),f'ep {ep} sample {j} / frame {i}',fill='white')
    sheet.save(folder/'samples.jpg',quality=92)
    atomic_json(folder/'mapping.json', {'episode':ep,'source':str(ds.video(ep)),'frames':indices,'source_length':count,'sample_scale':1})
    print(ep,len(indices),flush=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(prepare,range(1,29)))
