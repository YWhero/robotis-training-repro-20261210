"""Offline point candidates only. Human changes remain exact; API publication is separate."""
from pathlib import Path
import json,sys,copy
import cv2,numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent;OLD=P.parent/'task905_points_000_086';cv2.setNumThreads(1)
H={(r['episode'],r['id'],r['frame']):r['prompt'] for r in json.loads((P/'human_changes.json').read_text())}
def dark(im):
 b,g,r=cv2.split(im.astype(float));gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 return ((gray<70)&~((g>r*1.15+4)&(g>b*1.10+3))).astype(np.uint8)
REF=[]
for (ep,oid,f),pr in H.items():
 if oid!=2 or sum(pr['labels'])<2:continue
 im=cv2.imread(str(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg'))
 mask=cv2.resize(dark(im)[0:660,720:],(112,132),interpolation=cv2.INTER_AREA).astype(float)
 points=np.array([xy for xy,l in zip(pr['points'],pr['labels']) if l],float)
 orig=json.loads((OLD/f'ep{ep:03d}/seed.json').read_text());old=next(p for o in orig['objects'] if o['id']==2 for p in o['prompts'] if p['frame']==f)
 anchor=np.array(next(xy for xy,l in zip(old['points'],old['labels']) if l),float)
 REF.append((ep,f,mask,points,anchor))
def arm_points(im,positive,bg):
 if not positive:return [],None
 mask=dark(im);raw=mask.copy();small=cv2.resize(mask[0:660,720:],(112,132),interpolation=cv2.INTER_AREA).astype(float)
 ref=min(REF,key=lambda r:np.mean(np.abs(small-r[2]))+.00015*np.linalg.norm(np.array(positive[0])-r[4]))
 shift=np.clip(np.array(positive[0])-ref[4],-45,45)
 pts=ref[3]+shift
 env=np.zeros((720,1280),np.uint8);cv2.fillConvexPoly(env,cv2.convexHull(pts.astype(np.int32)),1);env=cv2.dilate(env,np.ones((101,101),np.uint8))
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(float)
 mask &= ((gray<bg-22)&(gray<bg*.72)).astype(np.uint8)
 mask[:,:720]=0;mask[670:]=0
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
 raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
 n,cc=cv2.connectedComponents(raw)
 ax,ay=map(int,positive[0]);crop=cc[max(0,ay-15):ay+16,max(0,ax-15):min(1280,ax+16)];ids,ct=np.unique(crop[crop>0],return_counts=True)
 connected=(cc==ids[np.argmax(ct)]) if len(ids) else np.zeros_like(mask,dtype=bool)
 yy,xx=np.indices(mask.shape)
 # Only extend from the existing hand into the wrist/arm, toward the lower right.
 # The raw component avoids stationary dark monitor panels behind the hand.
 arm_region=(yy>=ay-35)&(xx>=ax-70+np.maximum(yy-ay,0)*.45)&((xx>ax+45)|(yy>ay+55))
 mask &= (connected&arm_region).astype(np.uint8)
 dist=cv2.distanceTransform(mask,cv2.DIST_L2,5);dist[:10]=0;dist[:,-10:]=0
 yy,xx=np.indices(dist.shape)
 for x,y in positive:dist[(xx-x)**2+(yy-y)**2<45**2]=0
 new=[]
 for _ in range(9):
  _,v,_,xy=cv2.minMaxLoc(dist)
  if v<12:break
  x,y=xy;new.append([x,y]);dist[(xx-x)**2+(yy-y)**2<60**2]=0
 return new,list(ref[:2])
def render(ep,seed,name='qa'):
 objs={o['id']:{p['frame']:p for p in o['prompts']} for o in seed['objects']};frames=sorted(objs[1]);out=Image.new('RGB',(1280,312*((len(frames)+3)//4)));d=ImageDraw.Draw(out)
 for j,f in enumerate(frames):
  im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop((480,0,1280,720)).resize((320,288));td=ImageDraw.Draw(im)
  for oid in (1,2):
   pr=objs[oid][f]
   for (x,y),l in zip(pr['points'],pr['labels']):
    if oid==2 and not l:continue
    x=(x-480)*.4;y*=.4;c=('lime' if oid==1 else 'cyan') if l else 'red';td.ellipse((x-2,y-2,x+2,y+2),fill=c,outline='black')
  x,y=j%4*320,j//4*312;out.paste(im,(x,y+24));d.text((x+3,y+3),f'e{ep} f{f}',fill='white')
 out.save(P/f'{name}{ep:03d}.jpg',quality=95)
def make(ep):
 s=json.loads((P/f'before_{ep:03d}.json').read_text());pr={o['id']:{p['frame']:p for p in o['prompts']} for o in s['objects']};frames=sorted(pr[1]);ims={f:cv2.imread(str(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg')) for f in frames}
 bg=np.max([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in ims.values()],axis=0).astype(float);refs={};added=0
 for f in frames:
  im=ims[f];t=pr[1][f];h=pr[2][f];positive=[xy for xy,l in zip(h['points'],h['labels']) if l]
  if (ep,2,f) not in H:
   # Fixed floor negative is unsafe after expanding semantics to the right forearm.
   keep=[i for i,(xy,l) in enumerate(zip(h['points'],h['labels'])) if xy!=[1200,640] or l!=0]
   h['points']=[h['points'][i] for i in keep];h['labels']=[h['labels'][i] for i in keep]
   new,refs[f]=arm_points(im,positive,bg);h['points']+=new;h['labels'] += [1]*len(new);added+=len(new)
  if (ep,1,f) not in H:
   positive=[xy for xy,l in zip(t['points'],t['labels']) if l]
   if not positive:continue
   neighbors=[[600,310],[650,460],[800,250],[850,350],[920,480],[750,540],[540,510]];valid=[]
   for x,y in neighbors:
    if min(np.linalg.norm(np.array([x,y])-xy) for xy in positive)<145:continue
    patch=im[y-8:y+9,x-8:x+9].astype(float);before=ims[frames[0]][y-8:y+9,x-8:x+9].astype(float)
    if patch.mean()<135 or np.abs(patch-before).mean()>18:continue
    valid.append([x,y])
   valid.sort(key=lambda xy:min(np.linalg.norm(np.array(xy)-pt) for pt in positive));t['points']+=valid[:4];t['labels'] += [0]*len(valid[:4])
 for (he,oid,f),hp in H.items():
  if he==ep:assert pr[oid][f]==hp
 (P/f'candidate_{ep:03d}.json').write_text(json.dumps(s,indent=2));(P/f'references_{ep:03d}.json').write_text(json.dumps(refs,indent=2));render(ep,s)
 print(ep,len(frames),'arm includes added',added,flush=True)
if __name__=='__main__':
 for ep in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(87)):make(ep)
