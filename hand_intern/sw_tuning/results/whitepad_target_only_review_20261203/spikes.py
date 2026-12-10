from review import *
for t in (905,943):
 for start in (0,44):
  imgs=[]
  for e in range(start,min(start+44,87)):
   p=Path(f'context-{t}-{e:03}.jpg')
   if not p.exists():break
   imgs.append(cv2.resize(cv2.imread(str(p))[:180,320:640],(200,112)))
  if imgs:
   while len(imgs)%4:imgs.append(np.zeros_like(imgs[0]))
   cv2.imwrite(f'spikes-{t}-{start}.jpg',np.vstack([np.hstack(imgs[i:i+4]) for i in range(0,len(imgs),4)]),[cv2.IMWRITE_JPEG_QUALITY,72])
