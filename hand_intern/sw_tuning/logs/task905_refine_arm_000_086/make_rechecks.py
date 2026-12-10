from pathlib import Path
from PIL import Image,ImageDraw
import json
P=Path(__file__).resolve().parent;OLD=P.parent/'task905_points_000_086'
f=json.loads((P/'review_flags.json').read_text());f['reviewed_episodes']=list(range(87))
f['hand_recheck'] += [[84,x] for x in [240,260,280,300]]+[[86,x] for x in [240,260,280]]
f['target_recheck'] += [[83,x] for x in range(200,321,20)]
for kind in ('hand','target'):
 rs=sorted(set(map(tuple,f[kind+'_recheck'])));f[kind+'_recheck']=rs
 for page,start in enumerate(range(0,len(rs),8)):
  sheet=Image.new('RGB',(1440,828));d=ImageDraw.Draw(sheet)
  for j,(ep,fr) in enumerate(rs[start:start+8]):
   s=json.loads((P/f'candidate_{ep:03d}.json').read_text());pr=next(p for o in s['objects'] if o['id']==(2 if kind=='hand' else 1) for p in o['prompts'] if p['frame']==fr)
   if kind=='hand':box=(680,0,1280,650);scale=.6
   else:
    ps=[xy for xy,l in zip(pr['points'],pr['labels']) if l];cx,cy=ps[0];x0=max(0,min(920,int(cx)-180));y0=max(0,min(330,int(cy)-195));box=(x0,y0,x0+360,y0+390);scale=1
   im=Image.open(OLD/f'ep{ep:03d}/frame_{fr:06d}.jpg').crop(box).resize((360,390));td=ImageDraw.Draw(im)
   for k,((x,y),l) in enumerate(zip(pr['points'],pr['labels'])):
    if not l:continue
    x=(x-box[0])*scale;y=(y-box[1])*scale;c='cyan' if kind=='hand' else 'lime';td.ellipse((x-2,y-2,x+2,y+2),fill=c);td.text((x+3,y-10),str(k),fill=c,stroke_width=1,stroke_fill='black')
   x,y=j%4*360,j//4*414;sheet.paste(im,(x,y+24));d.text((x+3,y+3),f'e{ep} f{fr} origin {box[0]},{box[1]}',fill='white')
  sheet.save(P/f'recheck_{kind}{page:02d}.jpg',quality=96)
(P/'review_flags.json').write_text(json.dumps(f,indent=2))
print({k:len(v) for k,v in f.items()})
