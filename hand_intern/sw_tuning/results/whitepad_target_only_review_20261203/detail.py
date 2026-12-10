import cv2, numpy as np
from urllib.request import urlopen
rows=[]
for t,e,f in [(905,7,0),(905,59,320),(943,80,395),(943,39,480),(943,58,440)]:
 ims=[]
 for mode in (0,1):
  raw=urlopen(f'http://127.0.0.1:8780/task000{t}_head/frame.png?episode={e}&frame={f}&overlay={mode}',timeout=30).read()
  ims.append(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR))
 diff=(ims[0]!=ims[1]).any(2);y,x=np.nonzero(diff);cx=(x.min()+x.max())//2;cy=(y.min()+y.max())//2
 for i in range(2):
  xx=min(max(0,cx-256),1280-512);yy=min(max(0,cy-144),720-288)
  ims[i]=ims[i][yy:yy+288,xx:xx+512].copy()
 row=np.hstack(ims);label=f'Task {t} / ep {e} / f{f}';cv2.putText(row,label,(5,24),0,.7,(0,0,0),4);cv2.putText(row,label,(5,24),0,.7,(255,255,255),1);rows.append(row)
cv2.imwrite('review-examples.jpg',np.vstack(rows))
