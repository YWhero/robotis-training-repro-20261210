"""Temporary sampled-frame SAM proposals; never submits dataset mask generation."""
from pathlib import Path
import json, sys, time
import cv2
import numpy as np
from PIL import Image, ImageDraw
from labeling_storage import Dataset, atomic_json
from labeling_sam_client import request

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
DATA=ROOT.parent/'data/lerobot/Task_000943_SH5_head_tactile_lerobot_v21'
def run(ep):
    folder=OUT/f'ep{ep:03d}'
    spec=json.loads((OUT/'anchors.json').read_text())[str(ep)]
    mapping=json.loads((folder/'mapping.json').read_text())
    n=len(mapping['frames'])
    ds=Dataset(DATA)
    base=json.loads((ds.directory(0)/'seed.json').read_text())
    runtime=json.loads((ROOT/'configs/labeling_runtime.json').read_text())
    for key in ('source','dependencies','checkpoint'):runtime[key]=str((ROOT/runtime[key]).resolve())
    runtime.update(gpu=0,render_review_video=False)
    jobdir=folder/'proposal';jobdir.mkdir(exist_ok=True)
    objects=[]
    for oid,name,key in [(1,'target_pad_package','pad'),(2,'left_gripper','hand')]:
        prompts=[]
        for idx,xy in spec[key]:
            idx=n-1 if idx==-1 else idx
            x,y=xy
            pos=[[x*4,y*4]]
            if oid==1:
                neg=[[min(1279,max(0,(x+dx)*4)),min(719,max(0,(y+dy)*4))] for dx,dy in [(-42,0),(42,0),(0,-35),(0,35)]]
            else:
                neg=[[1160,520],[1160,200],[600,150]]
                if idx==0:
                    p=base['objects'][1]['prompts'][0];pos=p['points'];neg=[]
            prompts.append({'frame':idx,'points':pos+neg,'labels':[1]*len(pos)+[0]*len(neg)})
        objects.append({'id':oid,'name':name,'prompts':prompts})
    seed={'schema_version':2,'episode':ep,'camera':ds.camera,'frame':0,'width':1280,'height':720,'instruction':ds.instruction(ep,0),'objects':objects}
    atomic_json(jobdir/'seed.json',seed)
    job={'job_id':f'point-proposal-{ep}-{int(time.time())}','episode':ep,'directory':str(jobdir),'video':str(folder/'samples.mp4'),'frames':n,'runtime':runtime,'base_job_id':None}
    atomic_json(jobdir/'job.json',job)
    request(ROOT/'logs/labeling_sam.sock',command='submit',job=str(jobdir/'job.json'))
    while True:
        s=json.loads((jobdir/'progress.json').read_text())
        if s['status']!='running':break
        time.sleep(2)
    if s['status']=='failed':raise RuntimeError(s)
    render(ep)
    print('done',ep,flush=True)

def render(ep):
    folder=OUT/f'ep{ep:03d}'
    mapping=json.loads((folder/'mapping.json').read_text())
    frames=mapping['frames']
    sheet=Image.new('RGB',(1600,205*((len(frames)+4)//5)))
    draw=ImageDraw.Draw(sheet)
    with np.load(folder/'proposal/object_masks.npz') as z: masks={k:z[k] for k in z.files}
    cap=cv2.VideoCapture(str(folder/'samples.mp4'))
    for j,f in enumerate(frames):
        ok,im=cap.read();assert ok
        for oid,color in [('1',(30,220,50)),('2',(220,80,220))]:
            m=masks[oid][j]>0
            im[m]=(im[m]*.55+np.array(color)*.45).astype('uint8')
        im=Image.fromarray(cv2.cvtColor(cv2.resize(im,(320,180)),cv2.COLOR_BGR2RGB))
        x,y=j%5*320,j//5*205;sheet.paste(im,(x,y+25));draw.text((x+4,y+4),f'ep{ep} sample{j} frame{f}',fill='white')
    cap.release();sheet.save(folder/'proposal.jpg',quality=92)

if __name__=='__main__':
    for ep in map(int,sys.argv[1:]):run(ep)
