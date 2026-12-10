from pathlib import Path
import cv2,numpy as np
for task in (905,943):
 for start in range(0,87,15):
  cells=[]
  for ep in range(start,min(start+15,87)):
   p=Path(f'{task}-{ep:03}.jpg')
   if not p.exists(): break
   img=cv2.imread(str(p))
   a=np.hstack([cv2.resize(img[180:,i*320:(i+1)*320],(156,88)) for i in (0,2,4,5)])
   cv2.putText(a,f'{ep}',(4,18),0,.63,(0,0,0),4);cv2.putText(a,f'{ep}',(4,18),0,.63,(0,255,255),1)
   cells.append(a)
  if cells:cv2.imwrite(f'overview-{task}-{start:02}.jpg',np.vstack(cells))
