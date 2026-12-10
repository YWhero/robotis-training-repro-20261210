from review import *
import csv
def run(t,d,m):
 ep=m['episode_index'];tag=f'{t}-{ep:03}';a=np.load(OUT/(tag+'.npz'))['metrics']; 
 with zipfile.ZipFile(m['input_mask']) as z:p=read(z,'arr_0.npy')!=0
 pulse=(p[1:-1]&~p[:-2]&~p[2:]).sum((1,2))
 f=1+int(pulse.argmax());idx=[f-1,f,f+1]
 # Use closeness to hand to select an occlusion window. Ignore near-empty targets.
 close=a[:,5].copy();close[a[:,0]<max(8,np.percentile(a[:,0],90)*.08)]=0
 h=int(close.argmax());idx += [max(0,h-12),h,min(len(p)-1,h+12)]
 video=next((Path(d['input'])/'videos').glob(f'*/*/episode_{ep:06}.mp4'))
 cap=cv2.VideoCapture(str(video));imgs=[]
 for k in idx:
  cap.set(cv2.CAP_PROP_POS_FRAMES,int(k));ok,img=cap.read();assert ok
  crop=panel(img,p[k].astype('uint8'),tag,k)[180:];cv2.putText(crop,f'{ep} f{k}',(4,16),0,.52,(0,0,0),3);cv2.putText(crop,f'{ep} f{k}',(4,16),0,.52,(255,255,255),1);imgs.append(crop)
 cap.release();cv2.imwrite(f'context-{tag}.jpg',np.vstack([np.hstack(imgs[:3]),np.hstack(imgs[3:])]))
 return [t,ep,f,int(pulse.max()),h]
if __name__=='__main__':
 with open('windows.csv','w') as fp:
  w=csv.writer(fp);w.writerow(['task','episode','one_frame_spike','added_grid_points','hand_proximity_frame'])
  for d in datasets:
   t=905 if '000905' in d['input'] else 943
   for m in d['masks']:w.writerow(run(t,d,m));fp.flush()
