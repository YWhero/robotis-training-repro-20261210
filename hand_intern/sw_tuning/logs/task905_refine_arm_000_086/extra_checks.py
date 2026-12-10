from pathlib import Path
from PIL import Image,ImageDraw
import json
P=Path(__file__).resolve().parent;OLD=P.parent/'task905_points_000_086'
rows=[(29,340),(32,320),(33,280),(38,280),(46,300),(41,240)]
out=Image.new('RGB',(1050,648));d=ImageDraw.Draw(out)
for j,(ep,f) in enumerate(rows):
 s=json.loads((P/f'candidate_{ep:03d}.json').read_text());pr=next(p for o in s['objects'] if o['id']==2 for p in o['prompts'] if p['frame']==f)
 im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop((930,0,1280,300));td=ImageDraw.Draw(im)
 for k,((x,y),l) in enumerate(zip(pr['points'],pr['labels'])):
  if l:td.ellipse((x-933,y-3,x-927,y+3),fill='cyan');td.text((x-926,y-14),str(k),fill='cyan')
 x,y=j%3*350,j//3*324;out.paste(im,(x,y+24));d.text((x,y),f'e{ep} f{f}',fill='white')
out.save(P/'extra_hand.jpg',quality=97)
p=P/'overrides.json';d=json.loads(p.read_text());d['target_move']['80:160']=[870,380]
for f in range(180,361,20):d['target_move'][f'80:{f}']=[862,380]
p.write_text(json.dumps(d,indent=2))
