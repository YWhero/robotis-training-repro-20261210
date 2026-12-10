from propose import *
from urllib.request import urlopen
import time, collections
dst=root/'data/task905_943_whitepad_target_only_reviewfix_20261203'
base='http://127.0.0.1:8780'
def get(url):
 with urlopen(base+url,timeout=45) as fp:return fp.read()
for i in range(45):
 try:
  catalog=json.loads(get('/api/catalog'))
  assert all(Path(t['dataset']).parent==dst for t in catalog['tasks'])
  break
 except (OSError,AssertionError):
  if i==44:raise
  time.sleep(.5)
for t in catalog['tasks']:
 state=json.loads(get(t['cameras'][0]['route']+'/api/state'))
 assert len(state['episodes'])==87 and state['dataset']==t['dataset']
for t,e,f in [(905,7,0),(943,39,480),(943,72,460),(943,86,140)]:
 imgs=[]
 for mode in (0,1):
  raw=get(f'/task000{t}_head/frame.png?episode={e}&frame={f}&overlay={mode}')
  imgs.append(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR))
 diff=np.any(imgs[0]!=imgs[1],axis=2)
 with np.load(out/f'{t}-{e:03}-{f:04}.npz') as z:mask=z['mask']>0
 assert not np.any(diff&~mask) and np.count_nonzero(diff&mask)/mask.sum()>.999
 print(t,e,f,int(mask.sum()))
rows=list(csv.DictReader((dst/'corrections.csv').open()))
assert len(rows)==64
print(collections.Counter(r['task'] for r in rows))
