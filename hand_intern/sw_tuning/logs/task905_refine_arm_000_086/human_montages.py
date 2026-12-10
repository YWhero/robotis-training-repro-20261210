from pathlib import Path
from PIL import Image,ImageDraw
import json
P=Path(__file__).resolve().parent;OLD=P.parent/'task905_points_000_086';changes=json.loads((P/'human_changes.json').read_text());pairs=sorted({(r['episode'],r['frame']) for r in changes})
for page,start in enumerate(range(0,len(pairs),12)):
 out=Image.new('RGB',(1280,936));d=ImageDraw.Draw(out)
 for j,(ep,f) in enumerate(pairs[start:start+12]):
  im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop((480,0,1280,720)).resize((320,288));td=ImageDraw.Draw(im)
  for r in changes:
   if (r['episode'],r['frame'])!=(ep,f):continue
   for (x,y),l in zip(r['prompt']['points'],r['prompt']['labels']):
    x=(x-480)*.4;y*=.4;c=('lime' if r['id']==1 else 'cyan') if l else 'red';td.ellipse((x-2,y-2,x+2,y+2),fill=c,outline='black')
  x,y=j%4*320,j//4*312;out.paste(im,(x,y+24));d.text((x+3,y+3),f'e{ep} f{f}',fill='white')
 out.save(P/f'human{page}.jpg',quality=95)
