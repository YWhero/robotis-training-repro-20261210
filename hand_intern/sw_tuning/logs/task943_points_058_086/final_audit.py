from pathlib import Path
import json, cv2
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent
cases=[]
for ep in range(58,87):
    d=P/f'ep{ep:03d}';s=json.loads((d/'seed.json').read_text())
    for a,b in zip(s['objects'][0]['prompts'],s['objects'][1]['prompts']):
        f=a['frame'];im=cv2.imread(str(d/f'frame_{f:06d}.jpg'))
        for i,(x,y) in enumerate([a['points'][0],*b['points'][:2]]):
            patch=im[max(0,y-3):y+4,max(0,x-3):x+4];bb,g,r=patch.mean((0,1));mean=patch.mean()
            if (i==0 and mean<105) or (i>0 and mean>70) or g-max(bb,r)>12:
                cases.append({'ep':ep,'frame':f,'index':i,'xy':[x,y],'mean':round(float(mean),1)})
(P/'final_audit_cases.json').write_text(json.dumps(cases,indent=2))
for page in range((len(cases)+19)//20):
    group=cases[page*20:page*20+20];sheet=Image.new('RGB',(1000,220*((len(group)+4)//5)))
    for j,c in enumerate(group):
        d=P/f'ep{c["ep"]:03d}';im=Image.open(d/f'frame_{c["frame"]:06d}.jpg');x,y=c['xy']
        crop=im.crop((x-100,y-100,x+100,y+100));ImageDraw.Draw(crop).ellipse((97,97,103,103),outline='red',width=1)
        xx=j%5*200;yy=j//5*220;sheet.paste(crop,(xx,yy+20));ImageDraw.Draw(sheet).text((xx+2,yy+3),f'{page*20+j} ep{c["ep"]} f{c["frame"]} p{c["index"]}',fill='white')
    sheet.save(P/f'final_audit_{page}.jpg')
print('flagged',len(cases),'of',sum(len(json.loads((P/f'ep{ep:03d}/seed.json').read_text())['objects'][0]['prompts']) for ep in range(58,87)),flush=True)
