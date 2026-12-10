"""Prepare offline candidates. Saving to the app is separately gated on Task943."""
from pathlib import Path
import cv2, numpy as np, json, sys
from PIL import Image,ImageDraw
from labeling_storage import Dataset,atomic_json
from manual_targets import TARGETS, HANDS
P=Path(__file__).resolve().parent
DATA=P.parents[1].parent/'data/lerobot/Task_000905_SH5_head_tactile_lerobot_v21'
cv2.setNumThreads(1)

def hand_point(im, reference, frame):
    if frame == 0: return [1200,120]
    # Dark, nearly neutral hand material; exclude green screen, white packages and table.
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    difference=cv2.absdiff(im,reference).max(2)
    mask=((g<65)&(hsv[:,:,1]<140)&(difference>25)).astype('uint8')
    mask[:,:900]=0;mask[460:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,lab,stats,centroids=cv2.connectedComponentsWithStats(mask)
    valid=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>200]
    assert valid,'No right-edge hand component'
    k=max(valid,key=lambda i:stats[i,cv2.CC_STAT_AREA])
    m=(lab==k).astype('uint8');m[:5]=0;m[:,-5:]=0
    d=cv2.distanceTransform(m,cv2.DIST_L2,5)
    _,v,_,xy=cv2.minMaxLoc(d);assert v>=5
    return list(xy)

def build(ep):
    ds=Dataset(DATA);folder=P/f'ep{ep:03d}';meta=json.loads((folder/'mapping.json').read_text())
    xy=TARGETS[ep];assert len(xy)==len(meta['frames']),(ep,len(xy),len(meta['frames']))
    fixes=json.loads((P/'fixes.json').read_text()) if (P/'fixes.json').exists() else {}
    obs=[{'id':1,'name':'target_pad_package','prompts':[]},{'id':2,'name':'right_gripper','prompts':[]}]
    sheet=Image.new('RGB',(1280,280*((len(xy)+3)//4)));draw=ImageDraw.Draw(sheet)
    for j,(f,(x,y)) in enumerate(zip(meta['frames'],xy)):
        im=cv2.imread(str(folder/f'frame_{f:06d}.jpg'))
        reference=cv2.imread(str(folder/'frame_000000.jpg'))
        pts=[([round(480+x*2.5),round(y*2.5)] if x>=0 else None),([round(480+HANDS[ep][j][0]*2.5),round(HANDS[ep][j][1]*2.5)] if ep in HANDS else hand_point(im,reference,f))]
        for k,v in fixes.get(str(ep),{}).get(str(f),{}).items():pts[int(k)]=v
        assert all(0<=x<1280 and 0<=y<720 for xy in pts if xy is not None for x,y in [xy])
        for k,o in enumerate(obs):
            neg=[[600,40],[400,650],[1200,640],[100,400]]+([pts[1-k]] if pts[1-k] is not None else [])
            pos=[pts[k]] if pts[k] is not None else []
            o['prompts'].append({'frame':f,'points':pos+neg,'labels':[1]*len(pos)+[0]*len(neg)})
        tile=Image.fromarray(cv2.cvtColor(cv2.resize(im[:640,480:1280],(320,256)),cv2.COLOR_BGR2RGB));td=ImageDraw.Draw(tile)
        for point,c in zip(pts,('#00ff44','#00ddff')):
            if point is None: continue
            x,y=point
            xx,yy=(x-480)*.4,y*.4;td.ellipse((xx-2,yy-2,xx+2,yy+2),fill=c,outline='black')
        xx,yy=j%4*320,j//4*280;sheet.paste(tile,(xx,yy+24));draw.text((xx+3,yy+4),f'ep{ep} f{f}',fill='white')
    seed={'schema_version':2,'episode':ep,'camera':ds.camera,'frame':0,'width':1280,'height':720,'instruction':ds.instruction(ep,0),'objects':obs}
    ds.validate_seed(seed);atomic_json(folder/'seed.json',seed);sheet.save(folder/'points.jpg',quality=95)
    print(ep,len(xy),flush=True)
if __name__=='__main__':
    for ep in (map(int,sys.argv[1:]) if len(sys.argv)>1 else sorted(TARGETS)):build(ep)
