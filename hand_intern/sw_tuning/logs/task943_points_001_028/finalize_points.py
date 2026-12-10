"""Prepare reviewed sparse prompts using temporary SAM proposals and visual corrections.

This script only writes candidates below this log directory. Publishing uses the
existing labeling API separately; original dataset media and source stay intact.
"""
from pathlib import Path
import json, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from labeling_storage import Dataset, atomic_json

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT.parent/'data/lerobot/Task_000943_SH5_head_tactile_lerobot_v21'

def interior(mask, image, hand=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    good = (mask > 0) & ((gray < 110) if hand else (gray > 120))
    good[:, 600:] = False
    if hand and good.any():
        ys = np.where(good)[0]
        # Avoid forearm points when the proposal includes wrist/forearm too.
        good[int(ys.min() + .65*(ys.max()-ys.min()))+1:, :] = False
    dist = cv2.distanceTransform(good.astype('uint8'), cv2.DIST_L2, 5)
    points=[]
    for _ in range(3):
        _,v,_,xy=cv2.minMaxLoc(dist)
        if v < 6:break
        points.append(list(xy))
        cv2.circle(dist,xy,max(25,int(v*.8)),0,-1)
    return points

def run(ep):
    folder=OUT/f'ep{ep:03d}'
    mapping=json.loads((folder/'mapping.json').read_text())
    fixes=json.loads((OUT/'overrides.json').read_text()).get(str(ep),{})
    ds=Dataset(DATA)
    frames=mapping['frames']
    assert frames==list(range(0,ds.episode(ep)['length'],20))
    with np.load(folder/'proposal/object_masks.npz') as z:masks={k:z[k] for k in z.files}
    objects=[{'id':1,'name':'target_pad_package','prompts':[]},{'id':2,'name':'left_gripper','prompts':[]}]
    cap=cv2.VideoCapture(str(folder/'samples.mp4'))
    sheet=Image.new('RGB',(1120,185*((len(frames)+6)//7)))
    draw=ImageDraw.Draw(sheet)
    warnings=[]
    for j,f in enumerate(frames):
        ok,im=cap.read();assert ok
        positives=[]
        for oid,key in [(1,'pad'),(2,'hand')]:
            if str(j) in fixes.get(key,{}):
                pts=[[round(x*4),round(y*4)] for x,y in fixes[key][str(j)]]
            else:pts=interior(masks[str(oid)][j],im,hand=oid==2)
            positives.append(pts)
            if not pts:warnings.append({'frame':f,'label':key,'reason':'no safe Include candidate'})
        for k,obj in enumerate(objects):
            pos=positives[k]
            neg=[[1160,180],[800,420],[600,90],[700,650]]+positives[1-k][:2]
            obj['prompts'].append({'frame':f,'points':pos+neg,'labels':[1]*len(pos)+[0]*len(neg)})
        thumb=cv2.cvtColor(cv2.resize(im,(320,180)),cv2.COLOR_BGR2RGB)
        tile=Image.fromarray(thumb[:160,:160])
        td=ImageDraw.Draw(tile)
        for pts,color in zip(positives,('#00ff44','#00ddff')):
            for x,y in pts:
                x,y=x/4,y/4
                td.ellipse((x-2,y-2,x+2,y+2),fill=color,outline='black')
        x,y=(j%7)*160,(j//7)*185
        sheet.paste(tile,(x,y+25));draw.text((x+2,y+3),f'ep{ep} s{j} f{f}',fill='white')
    cap.release()
    seed={'schema_version':2,'episode':ep,'camera':ds.camera,'frame':0,'width':1280,'height':720,'instruction':ds.instruction(ep,0),'objects':objects}
    ds.validate_seed(seed)
    atomic_json(folder/'seed.json',seed)
    atomic_json(folder/'point_warnings.json',warnings)
    sheet.save(folder/'points.jpg',quality=95)
    print(ep,len(frames),warnings,flush=True)

if __name__=='__main__':
    for ep in map(int,sys.argv[1:]):run(ep)
