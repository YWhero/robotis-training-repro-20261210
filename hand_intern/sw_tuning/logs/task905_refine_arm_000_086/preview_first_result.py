"""Read-only before/after preview of the first regenerated episode, once complete."""
from pathlib import Path
import json,time
import numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent;OLD=P.parent/'task905_points_000_086';r=json.loads((P/'publication.json').read_text());j=r['queued'][0];d=Path(j['directory'])
while True:
 progress=json.loads((d/'progress.json').read_text())
 if progress['status']=='failed':raise RuntimeError(progress)
 if progress['status']=='awaiting_review':break
 time.sleep(10)
job=json.loads((d/'job.json').read_text());frames=[0,80,160,240,320];canvas=Image.new('RGB',(1600,624));draw=ImageDraw.Draw(canvas)
for row,folder in enumerate([Path(job['base_directory']),d]):
 with np.load(folder/'object_masks.npz',allow_pickle=False) as archive:
  selected={oid:archive[str(oid)][frames,:720,480:1280].copy() for oid in (1,2)}
 for col,f in enumerate(frames):
  im=np.array(Image.open(OLD/f'ep000/frame_{f:06d}.jpg').crop((480,0,1280,720))).astype(float)
  for oid,color in [(1,np.array([30,255,50])),(2,np.array([10,190,255]))]:
   mask=selected[oid][col].astype(bool);im[mask]=im[mask]*.55+color*.45
  x,y=col*320,row*312;canvas.paste(Image.fromarray(im.astype(np.uint8)).resize((320,288)),(x,y+24));draw.text((x+3,y+3),f'{"BEFORE" if row==0 else "AFTER"} ep0 f{f}',fill='white')
canvas.save(P/'sam_first_before_after.jpg',quality=95)
print('first result preview saved',flush=True)
