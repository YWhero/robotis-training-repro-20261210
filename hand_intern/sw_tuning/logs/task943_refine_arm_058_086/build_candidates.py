from pathlib import Path
import json,copy,sys
import cv2,numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent; OLD=P.parent/'task943_points_058_086'
H={(r['episode'],r['id'],r['frame']) for r in json.loads((P/'human_changes.json').read_text())}


REFS=[]
for row in json.loads((P/'human_changes.json').read_text()):
 if row['id']!=2:continue
 base=json.loads((OLD/f"ep{row['episode']:03d}/seed.json").read_text())
 pr=next(p for o in base['objects'] if o['id']==2 for p in o['prompts'] if p['frame']==row['frame'])
 anchors=np.array([xy for xy,l in zip(pr['points'],pr['labels']) if l],dtype=float)[:2]
 positive=np.array([xy for xy,l in zip(row['prompt']['points'],row['prompt']['labels']) if l],dtype=float)
 REFS.append((anchors,positive,row['episode'],row['frame']))

def reference_envelope(anchors):
 a=np.array(anchors[:2],dtype=float)
 ref=min(REFS,key=lambda q:np.linalg.norm(a-q[0]))
 src,pts,ep,f=ref
 # Similarity mapping is small because references are selected by the two hand landmarks.
 sv=src[1]-src[0];av=a[1]-a[0]
 scale=np.clip(np.linalg.norm(av)/max(np.linalg.norm(sv),1),.8,1.2)
 angle=np.clip(np.arctan2(av[1],av[0])-np.arctan2(sv[1],sv[0]),-.25,.25)
 rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
 mapped=(pts-src.mean(0))@rot.T*scale+a.mean(0)
 region=np.zeros((720,1280),np.uint8)
 cv2.fillConvexPoly(region,cv2.convexHull(mapped.astype(np.int32)),1)
 region=cv2.dilate(region,np.ones((61,61),np.uint8))
 return region,(ep,f)

def arm_points(im,original,background):
 b,g,r=cv2.split(im.astype(np.float32)); gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 mask=((gray<60)&~((g>r*1.15+4)&(g>b*1.10+3))).astype(np.uint8)
 mask &= ((gray.astype(float)<background.astype(float)-25)&(gray.astype(float)<background*.65)).astype(np.uint8)
 mask[:,660:]=0
 # Trace dark components connected to the existing hand points. Small closing bridges seams.
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
 n,cc,stats,cent=cv2.connectedComponentsWithStats(mask)
 labs=set()
 for x,y in original:
  crop=cc[max(0,y-12):y+13,max(0,x-12):x+13]; ids,ct=np.unique(crop[crop>0],return_counts=True)
  if len(ids):labs.add(int(ids[np.argmax(ct)]))
 selected=np.isin(cc,list(labs)).astype(np.uint8)
 envelope,reference=reference_envelope(original)
 selected = mask & envelope
 # Interior points on broad robot surfaces, avoiding thin crate edges and image borders.
 dist=cv2.distanceTransform(selected,cv2.DIST_L2,5)
 dist[:8,:]=0;dist[-8:,:]=0;dist[:,:8]=0
 pts=[]
 yy,xx=np.indices(dist.shape)
 for x,y in original:dist[(xx-x)**2+(yy-y)**2<55**2]=0
 for _ in range(10):
  _,v,_,xy=cv2.minMaxLoc(dist)
  if v<18:break
  x,y=xy;pts.append([x,y]);dist[(xx-x)**2+(yy-y)**2<65**2]=0
 return pts

def make(ep):
 seed=json.loads((P/f'before_{ep:03d}.json').read_text());old=copy.deepcopy(seed)
 objs={o['id']:o for o in seed['objects']};pr={i:{p['frame']:p for p in o['prompts']} for i,o in objs.items()}
 frames=sorted(pr[1]); changes={}; refs={}
 images={f:cv2.imread(str(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg')) for f in frames}
 background=np.max([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images.values()],axis=0)
 for f in frames:
  im=images[f]
  target=pr[1][f]
  if (ep,1,f) not in H:
   pos=[xy for xy,l in zip(target['points'],target['labels']) if l]
   neighbors=[[360,300],[540,330],[700,380],[720,480],[320,510],[520,540]]
   valid=[]
   for x,y in neighbors:
    if min(np.linalg.norm(np.array([x,y])-xy) for xy in pos)<120:continue
    patch=im[y-8:y+9,x-8:x+9].astype(float); before=images[frames[0]][y-8:y+9,x-8:x+9].astype(float)
    if patch.mean()<135 or np.abs(patch-before).mean()>22:continue
    valid.append([x,y])
   valid.sort(key=lambda xy:min(np.linalg.norm(np.array(xy)-pt) for pt in pos))
   target['points']+=valid[:4];target['labels'] += [0]*len(valid[:4])
  hand=pr[2][f];orig=[p for p,l in zip(hand['points'],hand['labels']) if l]
  new=[]
  if (ep,2,f) not in H:
   new=arm_points(im,orig,background);hand['points']+=new;hand['labels'] += [1]*len(new)
  changes[f]=new
  _,ref=reference_envelope(orig);refs[f]=list(ref)
 (P/f'candidate_{ep:03d}.json').write_text(json.dumps(seed,indent=2))
 (P/f'references_{ep:03d}.json').write_text(json.dumps(refs,indent=2))
 for page,start in enumerate(range(0,len(frames),12)):
  sheet=Image.new('RGB',(1280,936));d=ImageDraw.Draw(sheet)
  for j,f in enumerate(frames[start:start+12]):
   im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop((0,0,800,720)).resize((320,288));td=ImageDraw.Draw(im)
   for i in (1,2):
    prompt=pr[i][f]
    for (x,y),l in zip(prompt['points'],prompt['labels']):
     if not l and i==2:continue
     x*=.4;y*=.4;c=('lime' if i==1 else 'cyan') if l else 'red';td.ellipse((x-2,y-2,x+2,y+2),fill=c,outline='black')
   x,y=j%4*320,j//4*312;sheet.paste(im,(x,y+24));d.text((x+3,y+3),f'e{ep} f{f}',fill='white')
  sheet.save(P/f'qa{ep:03d}_{page}.jpg',quality=95)
 print(ep,len(frames),'new arm points',sum(map(len,changes.values())),flush=True)
if __name__=='__main__':
 for ep in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(58,87)):make(ep)
