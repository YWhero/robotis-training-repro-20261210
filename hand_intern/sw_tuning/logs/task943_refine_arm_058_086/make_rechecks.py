from pathlib import Path
from PIL import Image,ImageDraw
import json,math
P=Path(__file__).resolve().parent;OLD=P.parent/'task943_points_058_086';flags=json.loads((P/'review_flags.json').read_text())
for kind,rs in [('hand',flags['hand_recheck']),('target',flags['target_recheck'])]:
 for page,start in enumerate(range(0,len(rs),8)):
  sheet=Image.new('RGB',(1280,688));d=ImageDraw.Draw(sheet)
  for j,row in enumerate(rs[start:start+8]):
   ep,f=row[:2];seed=json.loads((P/f'candidate_{ep:03d}.json').read_text());pr=next(pr for o in seed['objects'] if o['id']==(2 if kind=='hand' else 1) for pr in o['prompts'] if pr['frame']==f)
   if kind=='hand':cx,cy=[v*2.5 for v in row[2:]]
   else:
    ps=[xy for xy,l in zip(pr['points'],pr['labels']) if l];cx=sum(p[0] for p in ps)/len(ps);cy=sum(p[1] for p in ps)/len(ps)
   x0=max(0,min(960,int(cx)-160));y0=max(0,min(400,int(cy)-160))
   im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop((x0,y0,x0+320,y0+320));td=ImageDraw.Draw(im)
   for k,((x,y),l) in enumerate(zip(pr['points'],pr['labels'])):
    if not l:continue
    x-=x0;y-=y0;c='cyan' if kind=='hand' else 'lime';td.ellipse((x-3,y-3,x+3,y+3),fill=c,outline='black');td.text((x+4,y-12),str(k),fill=c)
   if kind=='hand':
    x,y=cx-x0,cy-y0;td.rectangle((x-12,y-12,x+12,y+12),outline='red',width=1)
   x,y=j%4*320,j//4*344;sheet.paste(im,(x,y+24));d.text((x+3,y+3),f'#{start+j} e{ep} f{f} origin {x0},{y0}',fill='white')
  sheet.save(P/f'recheck_{kind}{page}.jpg',quality=95)
for ep,f in [(75,400),(80,680)]:
 for prefix,path in [('before',P/f'before_{ep:03d}.json'),('old',OLD/f'ep{ep:03d}/seed.json')]:
  seed=json.loads(path.read_text());pr=next(pr for o in seed['objects'] if o['id']==1 for pr in o['prompts'] if pr['frame']==f)
  print(ep,f,prefix,[(xy,l) for xy,l in zip(pr['points'],pr['labels']) if l])
