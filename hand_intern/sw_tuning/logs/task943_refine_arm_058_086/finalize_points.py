from pathlib import Path
import json,copy,math
from PIL import Image,ImageDraw
from labeling_storage import digest,atomic_json
P=Path(__file__).resolve().parent;OLD=P.parent/'task943_points_058_086';flags=json.loads((P/'review_flags.json').read_text());hum=json.loads((P/'human_changes.json').read_text());H={(r['episode'],r['id'],r['frame']):r['prompt'] for r in hum}
seeds={e:json.loads((P/f'candidate_{e:03d}.json').read_text()) for e in range(58,87)}
def prompt(ep,oid,f):return next(p for o in seeds[ep]['objects'] if o['id']==oid for p in o['prompts'] if p['frame']==f)
ops=[]
for i,(ep,f,x,y) in enumerate(flags['hand_recheck']):
 if i==4:continue # Native crop confirms this point lies on the wrist.
 p=prompt(ep,2,f);assert (ep,2,f) not in H
 ids=[j for j,l in enumerate(p['labels']) if l];j=min(ids,key=lambda j:math.dist(p['points'][j],[x*2.5,y*2.5]));xy=p['points'][j]
 assert math.dist(xy,[x*2.5,y*2.5])<15,(ep,f,xy,x,y)
 if i==21: # Boundary ambiguous: remove this redundant point without a negative assertion.
  p['points'].pop(j);p['labels'].pop(j)
 else:p['labels'][j]=0
 t=prompt(ep,1,f)
 if (ep,1,f) not in H:
  keep=[k for k,(q,l) in enumerate(zip(t['points'],t['labels'])) if not (q==xy and l==0)]
  t['points']=[t['points'][k] for k in keep];t['labels']=[t['labels'][k] for k in keep]
 ops.append({'episode':ep,'frame':f,'object':2,'remove_include':xy,'review':'Native crop: background, wrapper, or unsafe boundary'})
# Move old automatic points from unsafe package edges/background to the visible package interior.
moves={(59,320):[500,338],(62,320):[480,380],(67,340):[520,335],(73,340):[520,310],(73,360):[430,260],(80,620):[430,360],(82,400):[250,220]}
for (ep,f),xy in moves.items():
 p=prompt(ep,1,f);assert (ep,1,f) not in H;j=p['labels'].index(1);old=p['points'][j];p['points'][j]=xy
 h=prompt(ep,2,f)
 if (ep,2,f) not in H:
  h['points'].append(xy);h['labels'].append(0)
 ops.append({'episode':ep,'frame':f,'object':1,'move_include_from':old,'move_include_to':xy})
# Explicit forearm point verified on the broad wrist/forearm surface in the montage.
p=prompt(63,2,180);p['points'].append([75,550]);p['labels'].append(1)
ops.append({'episode':63,'frame':180,'object':2,'add_include':[75,550]})
# Visible lower wrapper flap in addition to the upper bulk of the held package.
p=prompt(82,1,400);p['points'].append([200,340]);p['labels'].append(1)
ops.append({'episode':82,'frame':400,'object':1,'add_include':[200,340]})
for row in hum:assert prompt(row['episode'],row['id'],row['frame'])==row['prompt'],row
for ep,s in seeds.items():
 for o in s['objects']:
  for p in o['prompts']:
   assert len(p['points'])==len(p['labels']) and any(p['labels'])
   assert all(0<=x<1280 and 0<=y<720 for x,y in p['points'])
   inc={tuple(x) for x,l in zip(p['points'],p['labels']) if l};exc={tuple(x) for x,l in zip(p['points'],p['labels']) if not l};assert not inc&exc,(ep,o['id'],p['frame'])
 atomic_json(P/f'final_{ep:03d}.json',s)
atomic_json(P/'review_corrections.json',ops)
# Reinspect only revised frames; all other candidate montage pages already reviewed.
frames=sorted(set((o['episode'],o['frame']) for o in ops))
for page,st in enumerate(range(0,len(frames),12)):
 sheet=Image.new('RGB',(1280,936));d=ImageDraw.Draw(sheet)
 for j,(ep,f) in enumerate(frames[st:st+12]):
  im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop((0,0,800,720)).resize((320,288));td=ImageDraw.Draw(im)
  for oid in (1,2):
   pr=prompt(ep,oid,f)
   for (x,y),l in zip(pr['points'],pr['labels']):
    if oid==2 and not l:continue
    x*=.4;y*=.4;c=('lime' if oid==1 else 'cyan') if l else 'red';td.ellipse((x-2,y-2,x+2,y+2),fill=c,outline='black')
  x,y=j%4*320,j//4*312;sheet.paste(im,(x,y+24));d.text((x+3,y+3),f'e{ep} f{f}',fill='white')
 sheet.save(P/f'final_recheck{page}.jpg',quality=95)
print('corrections',len(ops),'frames',len(frames),'all 68 human prompts exactly preserved')
