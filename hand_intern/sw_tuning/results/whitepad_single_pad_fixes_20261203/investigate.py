from propose import *
d=bytask[943];m=d['masks'][86];cap=cv2.VideoCapture(str(next((Path(d['input'])/'videos').glob('*/*/episode_000086.mp4'))))
with np.load(m['input_mask']) as z:a=z['arr_0']
cols=[]
for f in [0,27,80,115,125,134,137,138,139,140,141,142,143,146,152,157,162,171,190,220,275,330,390,440]:
 cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
 i=cv2.resize(panel(im,a[f]),(256,144));cv2.putText(i,str(f),(4,17),0,.55,(0,255,255),1);cols.append(i)
cv2.imwrite('detail-86.jpg',np.vstack([np.hstack(cols[k:k+4]) for k in range(0,len(cols),4)]))
