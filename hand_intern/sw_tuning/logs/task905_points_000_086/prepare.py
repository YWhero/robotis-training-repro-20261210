"""Native sampled frames and inspection-only contact sheets; no app edits."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, json
from PIL import Image, ImageDraw
from labeling_storage import Dataset, atomic_json

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT.parent / 'data/lerobot/Task_000905_SH5_head_tactile_lerobot_v21'

def prepare(ep):
    ds = Dataset(DATA)
    folder = OUT / f'ep{ep:03d}'
    folder.mkdir(exist_ok=True)
    n = ds.episode(ep)['length']
    indices = list(range(0,n,20))
    sheet = Image.new('RGB', (1280,280*((len(indices)+3)//4)))
    draw = ImageDraw.Draw(sheet)
    cap = cv2.VideoCapture(str(ds.video(ep)))
    cv2.setNumThreads(1)
    for f in range(n):
        ok, im = cap.read()
        assert ok, (ep,f)
        if f%20:
            continue
        cv2.imwrite(str(folder/f'frame_{f:06d}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,96])
        j = f//20
        tile = Image.fromarray(cv2.cvtColor(cv2.resize(im[:640,480:1280],(320,256)),cv2.COLOR_BGR2RGB))
        x,y = j%4*320,j//4*280
        sheet.paste(tile,(x,y+24))
        draw.text((x+3,y+4),f'ep{ep} s{j} f{f}',fill='white')
    cap.release()
    sheet.save(folder/'samples.jpg',quality=95)
    atomic_json(folder/'mapping.json',{'episode':ep,'source':str(ds.video(ep)),
                'source_length':n,'frames':indices,'inspection_scale':.4,'inspection_crop':[480,0,1280,640]})
    print(ep,len(indices),flush=True)

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=1) as pool:
        list(pool.map(prepare,range(87)))
