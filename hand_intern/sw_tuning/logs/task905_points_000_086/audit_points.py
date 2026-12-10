from pathlib import Path
import json,sys
from PIL import Image,ImageDraw
import numpy as np
P=Path(__file__).resolve().parent
out=P/'qa';out.mkdir(exist_ok=True)
records=[];flags=[]
for ep in range(87):
 f=P/f'ep{ep:03d}'
 if not (f/'seed.json').exists():continue
 s=json.loads((f/'seed.json').read_text())
 for oi,o in enumerate(s['objects']):
  for pr in o['prompts']:
   positives=[p for p,l in zip(pr['points'],pr['labels']) if l==1]
   if not positives:continue
   x,y=positives[0];im=Image.open(f/f'frame_{pr["frame"]:06d}.jpg');a=np.array(im)
   rgb=a[y,x].astype(float);v=float(rgb.mean());sat=float((rgb.max()-rgb.min())/max(rgb.max(),1)*255)
   flag=(oi==0 and (v<115 or sat>150)) or (oi==1 and (v>115 or sat>150))
   record={'ep':ep,'frame':pr['frame'],'object':oi,'xy':[x,y],'gray':round(v),'flag':flag}
   if flag:flags.append(record)
   if (oi==1 and ep<=50) or flag or (oi==0 and 51<=ep<=66 and 120<=pr['frame']<=180):records.append(record)
# all early automatic hand candidates; all suspicious points; occlusion-sensitive manual target points
records.sort(key=lambda r:(r['object'],r['ep'],r['frame']))
(out/'records.json').write_text(json.dumps(records,indent=2));(out/'flags.json').write_text(json.dumps(flags,indent=2))
print('records',len(records),'flags',len(flags),flush=True)
for page,start in enumerate(range(0,len(records),42)):
 sheet=Image.new('RGB',(960,1260));d=ImageDraw.Draw(sheet)
 for i,r in enumerate(records[start:start+42]):
  x,y=r['xy'];im=Image.open(P/f'ep{r["ep"]:03d}'/f'frame_{r["frame"]:06d}.jpg')
  tile=im.crop((x-100,y-100,x+100,y+100)).resize((160,160))
  td=ImageDraw.Draw(tile);td.ellipse((77,77,83,83),outline='red',width=1)
  xx,yy=i%6*160,i//6*180;sheet.paste(tile,(xx,yy+20));d.text((xx+2,yy+2),f'{start+i}:e{r["ep"]} f{r["frame"]} o{r["object"]}',fill='yellow' if r['flag'] else 'white')
 sheet.save(out/f'page{page:02d}.jpg',quality=94)
(out/'records.json').write_text(json.dumps(records,indent=2));(out/'flags.json').write_text(json.dumps(flags,indent=2))
print('records',len(records),'pages',(len(records)+41)//42,'flags',len(flags))
