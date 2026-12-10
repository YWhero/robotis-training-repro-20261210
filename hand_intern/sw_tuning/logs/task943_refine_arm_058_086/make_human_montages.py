from pathlib import Path
from PIL import Image,ImageDraw
import json
P=Path(__file__).resolve().parent;OLD=P.parent/'task943_points_058_086'
changes=[]
for ep in range(58,87):
 s=json.loads((P/f'before_{ep:03d}.json').read_text());old=json.loads((OLD/f'ep{ep:03d}/seed.json').read_text())
 for o in s['objects']:
  prev={p['frame']:p for p in next(a for a in old['objects'] if a['id']==o['id'])['prompts']}
  for pr in o['prompts']:
   if prev.get(pr['frame'])!=pr:changes.append({'episode':ep,'id':o['id'],'frame':pr['frame'],'prompt':pr})
(P/'human_changes.json').write_text(json.dumps(changes,indent=2))
a=sorted(set((r['episode'],r['frame']) for r in changes))
for page,st in enumerate(range(0,len(a),12)):
 sheet=Image.new('RGB',(1280,936));d=ImageDraw.Draw(sheet)
 for j,(ep,f) in enumerate(a[st:st+12]):
  im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop((0,0,800,720)).resize((320,288));td=ImageDraw.Draw(im)
  for r in changes:
   if (r['episode'],r['frame'])!=(ep,f):continue
   for (x,y),l in zip(r['prompt']['points'],r['prompt']['labels']):
    x*=.4;y*=.4;c=('lime' if r['id']==1 else 'cyan') if l else 'red';td.ellipse((x-2,y-2,x+2,y+2),fill=c)
  x,y=j%4*320,j//4*312;sheet.paste(im,(x,y+24));d.text((x+3,y+3),f'e{ep} f{f}',fill='white')
 sheet.save(P/f'human{page}.jpg',quality=95)
print('human prompts',len(changes),'frames',len(a))
