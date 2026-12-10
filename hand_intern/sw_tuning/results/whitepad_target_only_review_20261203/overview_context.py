from review import *
for t in (905,943):
 for start in range(0,87,22):
  rows=[]
  for ep in range(start,min(start+22,87)):
   p=Path(f'context-{t}-{ep:03}.jpg')
   if not p.exists():break
   im=cv2.imread(str(p));a=np.hstack((im[:180],im[180:]));a=cv2.resize(a,(960,90));rows.append(a)
  if rows:cv2.imwrite(f'windows-{t}-{start}.jpg',np.vstack(rows))
