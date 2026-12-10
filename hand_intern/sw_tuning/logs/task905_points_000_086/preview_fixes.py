from corrections import P,F
from PIL import Image,ImageDraw
import json
(P/'fixes.json').write_text(json.dumps(F,indent=2))
a=[]
for ep,fs in sorted(F.items(),key=lambda t:int(t[0])):
 for f,ps in sorted(fs.items(),key=lambda t:int(t[0])):
  for o,xy in sorted(ps.items()):
   if xy is not None:a.append({'ep':int(ep),'frame':int(f),'object':int(o),'xy':xy})
(P/'qa/fix_records.json').write_text(json.dumps(a,indent=2))
for page,start in enumerate(range(0,len(a),42)):
 s=Image.new('RGB',(960,1260));d=ImageDraw.Draw(s)
 for j,r in enumerate(a[start:start+42]):
  x,y=r['xy'];im=Image.open(P/f'ep{r["ep"]:03d}'/f'frame_{r["frame"]:06d}.jpg').crop((x-100,y-100,x+100,y+100)).resize((160,160));td=ImageDraw.Draw(im);td.ellipse((77,77,83,83),outline='red')
  xx,yy=j%6*160,j//6*180;s.paste(im,(xx,yy+20));d.text((xx+2,yy+2),f'{start+j}:e{r["ep"]} f{r["frame"]} o{r["object"]}',fill='white')
 s.save(P/f'qa/fix{page:02d}.jpg',quality=94)
print('corrected',len(a),flush=True)
