from pathlib import Path
import cv2,numpy as np,csv,re,json,zipfile,sys
cv2.setNumThreads(1)
out=Path(__file__).resolve().parent
root=out.parents[1];audit=root/'results/whitepad_target_only_review_20261203'
src=root/'data/task905_943_whitepad_target_only_20261202'
receipt=json.loads((src/'input_receipt.json').read_text())
bytask={int(d['input'].split('Task_')[-1][:6]):d for d in receipt['datasets']}
select={}
for row in csv.DictReader((audit/'review.csv').open(encoding='utf-8-sig')):
 fs=set()
 for obs in row['observation'].split(' / '):
  if re.search('별도 패드|뒤쪽 패드|뒤 패드 추가|트레이 패드|인접 패드',obs):fs.update(map(int,re.findall(r'f(\d+)',obs)))
 if fs:select[int(row['task']),int(row['episode'])]=sorted(fs)
# The review identifies the recurring frame in prose as well.
select[943,58]=sorted(set(select[943,58])|{420,440})
flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def warp(current, ref, mask):
 g=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
 a,b=g(current),g(ref)
 if np.array_equal(a,b):return mask.copy()
 v=flow.calc(a,b,None);y,x=np.indices(a.shape,dtype=np.float32)
 return cv2.remap(mask,x+v[:,:,0],y+v[:,:,1],cv2.INTER_NEAREST)
def panel(im,mask):
 a=im.copy();a[mask>0]=(a[mask>0]*.58+np.array([30,245,125])*.42).astype(np.uint8);return a
def proposal(t,e,fs):
 d=bytask[t];m=d['masks'][e]
 with np.load(m['input_mask']) as z:arr=z['arr_0']
 cap=cv2.VideoCapture(str(next((Path(d['input'])/'videos').glob(f'*/*/episode_{e:06}.mp4'))))
 def frame(f):
  cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok;return im
 for f in fs:
  im=frame(f);old=(arr[f]>0).astype(np.uint8)
  refs=[k for k in [f-1,f+1] if 0<=k<len(arr) and k not in fs]
  if (t,e,f)==(943,72,460):refs=[459]
  if (t,e,f)==(905,7,0):refs=[1]
  if (t,e,f)==(943,86,140):refs=[190]
  ww=[warp(im,frame(k),(arr[k]>0).astype(np.uint8)) for k in refs]
  anchor=ww[0] if len(ww)==1 else ((ww[0].astype(float)+ww[1]+old)>=2).astype(np.uint8)
  # Retain current-frame edges supported by the aligned reference object.
  near=cv2.dilate(anchor,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
  core=cv2.erode(anchor,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
  new=(old&near)|core
  if (t,e,f)==(943,86,140):
   # The two packages touch. Trace the visible front package in the native RGB crop.
   outline=np.array([(100,146),(111,140),(140,136),(166,133),(188,136),(202,141),
                     (214,151),(218,166),(218,184),(215,202),(210,218),(206,241),
                     (202,262),(197,283),(188,296),(177,296),(163,291),(143,287),
                     (124,283),(103,279),(87,275),(74,269),(69,262),(71,244),
                     (69,230),(73,216),(80,200),(86,184),(91,166)],np.int32)+[410,210]
   new=np.zeros_like(old);cv2.fillPoly(new,[outline.astype(np.int32)],1)
  name=f'{t}-{e:03}-{f:04}';np.savez_compressed(out/(name+'.npz'),mask=(new*arr[f].max()).astype(arr.dtype))
  y,x=np.nonzero(old|new)
  x0,x1=max(0,x.min()-24),min(im.shape[1],x.max()+25);y0,y1=max(0,y.min()-24),min(im.shape[0],y.max()+25)
  def thumb(a):
   crop=a[y0:y1,x0:x1];scale=min(210/crop.shape[1],112/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale);ret=np.zeros((112,210,3),np.uint8);ret[:crop.shape[0],:crop.shape[1]]=crop;return ret
  block=np.hstack([thumb(im),thumb(panel(im,old)),thumb(panel(im,new))]);cv2.putText(block,name,(4,13),0,.45,(0,0,0),3);cv2.putText(block,name,(4,13),0,.45,(255,255,255),1)
  cv2.imwrite(str(out/(name+'.jpg')),block)
 cap.release()
if __name__=='__main__':
 print(len(select),sum(map(len,select.values())),flush=True)
 for (t,e),fs in select.items():proposal(t,e,fs)
