import json, csv, zipfile, io, struct, ctypes as C, os, sys, time
from pathlib import Path
import numpy as np, cv2
cv2.setNumThreads(1)
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
datasets=json.loads((ROOT/'data/task905_943_whitepad_target_only_20261202/input_receipt.json').read_text())['datasets']
lib=C.CDLL('libdeflate.so.0')
lib.libdeflate_alloc_decompressor.restype=C.c_void_p
dec=lib.libdeflate_alloc_decompressor()
lib.libdeflate_deflate_decompress.argtypes=[C.c_void_p,C.c_char_p,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_size_t)]
buf=None
def read(z, name):
 global buf
 info=z.getinfo(name)
 fp=z.fp
 fp.seek(info.header_offset+26)
 n,e=struct.unpack('<HH',fp.read(4));fp.seek(info.header_offset+30+n+e)
 data=fp.read(info.compress_size)
 if buf is None or buf.size<info.file_size: buf=np.empty(info.file_size,np.uint8)
 size=C.c_size_t()
 assert lib.libdeflate_deflate_decompress(dec,data,len(data),buf.ctypes.data,info.file_size,C.byref(size))==0 and size.value==info.file_size
 head=io.BytesIO(buf[:512].tobytes());ver=np.lib.format.read_magic(head);shape,order,dtype=np.lib.format.read_array_header_1_0(head)
 assert dtype==np.uint8 and not order
 return buf[head.tell():size.value].reshape(shape)[:,::6,::6].copy()
def panel(image,mask,t,f):
 orig=cv2.resize(image,(320,180))
 m=cv2.resize(mask,(320,180),interpolation=cv2.INTER_NEAREST).astype(bool)
 overlay=orig.copy();overlay[m]=(.62*overlay[m]+.38*np.array([25,255,90])).astype('uint8')
 for c in cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]: cv2.drawContours(overlay,[c],-1,(45,255,100),1)
 pair=np.vstack((orig,overlay));cv2.putText(pair,f'{t} f{f}',(5,15),0,.48,(0,0,0),3);cv2.putText(pair,f'{t} f{f}',(5,15),0,.48,(255,255,255),1);return pair
def episode(task,d,m):
 ep=m['episode_index']; tag=f'{task}-{ep:03}'; targetpath=Path(m['input_mask']); source=Path(m['source_mask']); targetid=m['source_array_key']
 job=Path(d['input'])/'labels/sam2_semantic/jobs'/source.parent.parent.name/m['job_id']
 objs=json.loads((source.parent/'seed.json').read_text())['objects']
 handid=str(next(o['id'] for o in objs if o['name'] in ('left_gripper','right_gripper')))
 with zipfile.ZipFile(targetpath) as out,zipfile.ZipFile(source) as src,zipfile.ZipFile(job/'object_masks.npz') as ui:
  key=targetid+'.npy'
  assert out.namelist()==['arr_0.npy'] and ui.namelist()==[key] and ui.getinfo(key).CRC==out.getinfo('arr_0.npy').CRC==src.getinfo(key).CRC
  p=read(out,'arr_0.npy');h=read(src,handid+'.npy')
 metrics=[];last=None
 for i,(pad,hand) in enumerate(zip(p,h)):
  y,x=np.nonzero(pad);area=len(x);cx=x.mean() if area else np.nan;cy=y.mean() if area else np.nan
  n,_,stats,_=cv2.connectedComponentsWithStats(pad,8)
  areas=sorted(stats[1:,4],reverse=True)
  second=areas[1]/max(area,1) if len(areas)>1 else 0
  overlap=np.count_nonzero(pad&hand)/max(area,1)
  near=np.count_nonzero(pad&cv2.dilate(hand,np.ones((7,7),np.uint8)))/max(area,1)
  iou=1 if i==0 else np.count_nonzero(pad&last)/max(np.count_nonzero(pad|last),1)
  metrics.append([area,cx,cy,second,overlap,near,iou]);last=pad
 a=np.array(metrics);area,cx,cy,second,overlap,near,iou=a.T
 dist=np.r_[0,np.hypot(np.diff(cx),np.diff(cy))]*6
 # Consider reappearance after empty frames too.
 seen=np.flatnonzero(area>0)
 if len(seen)>1:dist[seen[1:]]=6*np.hypot(np.diff(cx[seen]),np.diff(cy[seen]))
 dist=np.nan_to_num(dist)
 # Localize discontinuities, substantial disconnected regions, hand overlap and disappearance.
 score=np.maximum.reduce([np.minimum(dist/120,2)*(1-iou),second*2.2,overlap,(area==0)*.55])
 best=int(np.argmax(score));occ=int(np.argmax(near+overlap));idx=[0,max(0,best-8),best,min(len(p)-1,best+8),occ,len(p)-1]
 video=next((Path(d['input'])/'videos').glob(f'*/*/episode_{ep:06}.mp4'))
 cap=cv2.VideoCapture(str(video));panels=[]
 for f in idx:
  cap.set(cv2.CAP_PROP_POS_FRAMES,int(f));ok,img=cap.read();assert ok
  panels.append(panel(img,p[f],tag,f))
 cap.release()
 cv2.imwrite(str(OUT/(tag+'.jpg')),np.hstack(panels),[cv2.IMWRITE_JPEG_QUALITY,85])
 np.savez_compressed(OUT/(tag+'.npz'),metrics=a,displacement_px=dist,score=score)
 return dict(task=task,episode=ep,frames=len(p),candidate_frame=best,near_hand_frame=occ,peak_score=round(score[best],3),max_jump_px=int(dist.max()),jump_frame=int(dist.argmax()),max_hand_fraction=round(overlap.max(),3),hand_frame=int(overlap.argmax()),max_second_fraction=round(second.max(),3),second_frame=int(second.argmax()),empty_frames=int((area==0).sum()))
if __name__=='__main__':
 with (OUT/'episodes.csv').open('w') as fp:
  for i in range(87):
   for d in datasets:
    task=905 if '000905' in d['input'] else 943
    r=episode(task,d,d['masks'][i])
    if i==0 and task==905:w=csv.DictWriter(fp,fieldnames=r);w.writeheader()
    w.writerow(r);fp.flush()
