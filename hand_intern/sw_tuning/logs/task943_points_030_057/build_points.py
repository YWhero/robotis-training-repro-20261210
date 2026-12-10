"""Build candidates and visual QA sheets only; publishing is separate."""
from pathlib import Path
import json, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from labeling_storage import Dataset, atomic_json
from manual_points import ROWS
from corrections import FIXES

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1].parent / 'data/lerobot/Task_000943_SH5_head_tactile_lerobot_v21'

def build(ep):
    ds=Dataset(DATA); folder=OUT/f'ep{ep:03d}'
    m=json.loads((folder/'mapping.json').read_text())
    rows=[list(map(float,line.split())) for line in ROWS[ep].strip().splitlines()]
    assert len(rows)==len(m['frames']),(ep,len(rows),len(m['frames']))
    objects=[{'id':1,'name':'target_pad_package','prompts':[]},{'id':2,'name':'left_gripper','prompts':[]}]
    sheet=Image.new('RGB',(1024,280*((len(rows)+3)//4)));draw=ImageDraw.Draw(sheet)
    checks=[]
    for j,(f,row) in enumerate(zip(m['frames'],rows)):
        assert len(row)==6
        row=row.copy()
        for index,xy in FIXES.get(ep,{}).get(f,{}).items():
            row[index*2:index*2+2]=xy
        im=cv2.imread(str(folder/f'frame_{f:06d}.jpg'));assert im.shape==(720,1280,3)
        p=[[round(row[k]*2.5),round(row[k+1]*2.5)] for k in (0,2,4)]
        positive=[[p[0]],p[1:]]
        for k,obj in enumerate(objects):
            neg=[[1160,180],[800,420],[700,80],[700,650]]+positive[1-k]
            obj['prompts'].append({'frame':f,'points':positive[k]+neg,'labels':[1]*len(positive[k])+[0]*len(neg)})
            for xy in positive[k]:
                x,y=xy;gray=float(im[max(y-2,0):y+3,max(x-2,0):x+3].mean())
                if (k==0 and gray<100) or (k==1 and gray>140):
                    checks.append({'episode':ep,'frame':f,'object':obj['name'],'point':xy,'mean':round(gray,1)})
        tile=Image.fromarray(cv2.cvtColor(cv2.resize(im[:640,:640],(256,256)),cv2.COLOR_BGR2RGB));td=ImageDraw.Draw(tile)
        for pts,color in zip(positive,('#00ff44','#00ddff')):
            for x,y in pts:
                x,y=x*.4,y*.4;td.ellipse((x-2,y-2,x+2,y+2),fill=color,outline='black')
        x,y=j%4*256,j//4*280;sheet.paste(tile,(x,y+24));draw.text((x+3,y+4),f'ep{ep} s{j} f{f}',fill='white')
    seed={'schema_version':2,'episode':ep,'camera':ds.camera,'frame':0,'width':1280,'height':720,
          'instruction':ds.instruction(ep,0),'objects':objects}
    ds.validate_seed(seed);atomic_json(folder/'seed.json',seed);atomic_json(folder/'color_checks.json',checks)
    sheet.save(folder/'points.jpg',quality=95)
    print(ep,len(rows),'flags',len(checks),flush=True)

if __name__=='__main__':
    for ep in (map(int,sys.argv[1:]) if len(sys.argv)>1 else sorted(ROWS)):
        build(ep)
