from pathlib import Path
from PIL import Image,ImageDraw
import json,copy,math
from labeling_storage import Dataset,atomic_json,digest
P=Path(__file__).resolve().parent;OLD=P.parent/'task905_points_000_086'
ov=json.loads((P/'overrides.json').read_text());ov['hand_move'].update({'32:320':{'0':[1130,110]},'33:280':{'0':[1110,110]}});atomic_json(P/'overrides.json',ov)
H={(h['episode'],h['id'],h['frame']):h['prompt'] for h in json.loads((P/'human_changes.json').read_text())}
state=json.loads((P/'state_before.json').read_text());ds=Dataset(state['dataset'],camera=state['camera']);frames=0;removed=0;changed=0;finals={}
for ep in range(87):
 s=json.loads((P/f'candidate_{ep:03d}.json').read_text());idx={o['id']:{p['frame']:p for p in o['prompts']} for o in s['objects']}
 for f in idx[1]:
  key=f'{ep}:{f}';t=idx[1][f];h=idx[2][f]
  rm=set(ov['hand_remove'].get(key,[]))
  if rm:
   assert (ep,2,f) not in H and all(h['labels'][i]==1 for i in rm)
   h['points']=[xy for i,xy in enumerate(h['points']) if i not in rm];h['labels']=[l for i,l in enumerate(h['labels']) if i not in rm];removed+=len(rm)
  for oid,pr,other,move in [(1,t,h,{'0':ov['target_move'][key]} if key in ov['target_move'] else {}),(2,h,t,ov['hand_move'].get(key,{}))]:
   for k,xy in move.items():
    assert not rm or oid==1,'Move indices require original prompt indices'
    assert (ep,oid,f) not in H
    k=int(k);assert pr['labels'][k]==1;old=pr['points'][k];pr['points'][k]=xy
    if (ep,3-oid,f) not in H:
     other['points']=[xy if l==0 and pt==old else pt for pt,l in zip(other['points'],other['labels'])]
  if key in ov['hand_add']:
   assert (ep,2,f) not in H;h['points']+=ov['hand_add'][key];h['labels'] += [1]*len(ov['hand_add'][key])
 for oid,prs in idx.items():
  for f,pr in prs.items():
   if (ep,oid,f) in H:assert pr==H[ep,oid,f]
   assert len(pr['points'])==len(pr['labels'])
   for (x,y),l in zip(pr['points'],pr['labels']):assert math.isfinite(x) and math.isfinite(y) and 0<=x<1280 and 0<=y<720 and l in (0,1)
 ds.validate_seed(s);atomic_json(P/f'final_{ep:03d}.json',s);finals[ep]=s;frames+=len(idx[1]);changed+=s!=json.loads((P/f'before_{ep:03d}.json').read_text())
# All repositioned/additional points receive a second visual check.
rs=[(int(k.split(':')[0]),int(k.split(':')[1]),1) for k in ov['target_move']]+[(int(k.split(':')[0]),int(k.split(':')[1]),2) for k in ov['hand_move']]
for page,start in enumerate(range(0,len(rs),8)):
 sheet=Image.new('RGB',(1440,828));d=ImageDraw.Draw(sheet)
 for j,(ep,f,oid) in enumerate(rs[start:start+8]):
  pr=next(p for o in finals[ep]['objects'] if o['id']==oid for p in o['prompts'] if p['frame']==f)
  if oid==1:
   cx,cy=next(xy for xy,l in zip(pr['points'],pr['labels']) if l);x0=max(0,min(920,int(cx)-180));y0=max(0,min(330,int(cy)-195));box=(x0,y0,x0+360,y0+390);scale=1
  else:box=(680,0,1280,650);scale=.6
  im=Image.open(OLD/f'ep{ep:03d}/frame_{f:06d}.jpg').crop(box).resize((360,390));td=ImageDraw.Draw(im)
  for (x,y),l in zip(pr['points'],pr['labels']):
   if not l:continue
   x=(x-box[0])*scale;y=(y-box[1])*scale;td.ellipse((x-3,y-3,x+3,y+3),fill='lime' if oid==1 else 'cyan',outline='black')
  x,y=j%4*360,j//4*414;sheet.paste(im,(x,y+24));d.text((x+3,y+3),f'e{ep} f{f} object {oid}',fill='white')
 sheet.save(P/f'corrected{page:02d}.jpg',quality=96)
r={'episodes':87,'changed_episodes':changed,'sampled_frames':frames,'human_prompts_preserved':len(H),'removed_false_hand_includes':removed,'target_repositioned':len(ov['target_move']),'hand_repositioned':len(ov['hand_move']),'correction_pages':(len(rs)+7)//8,'validation':'schema, bounds, labels and all human prompt exact matches passed'};atomic_json(P/'validation.json',r);print(json.dumps(r))
