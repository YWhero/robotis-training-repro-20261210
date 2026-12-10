from propose import *
import os, shutil, copy, hashlib
dst=root/'data/task905_943_whitepad_target_only_reviewfix_20261203'
def write(p,v):
 tmp=p.with_name('.'+p.name+'.tmp')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,p)
def rewrite(p,stage=None):
 obj=json.loads(p.read_text().replace(str(src),str(dst)))
 if stage:obj['stage']=stage
 write(p,obj)
def output(p,arr,key):
 tmp=p.with_name('.'+p.name+'.tmp')
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  with z.open(key+'.npy','w',force_zip64=True) as fp:np.lib.format.write_array(fp,arr,allow_pickle=False)
 os.replace(tmp,p)
def check_frames(p,original,patches,key):
 with np.load(p) as z:
  assert z.files==[key];new=z[key]
 assert original.shape==new.shape and original.dtype==new.dtype
 for i in range(len(new)):
  if i in patches:assert np.array_equal(new[i],patches[i])
  else:assert np.array_equal(new[i],original[i])
if __name__=='__main__':
 assert len(select)==62 and sum(map(len,select.values()))==64 and not dst.exists()
 dst.mkdir()
 rows=[]
 for t,d in bytask.items():
  old=Path(d['input']);ds=dst/old.name
  shutil.copytree(old,ds,symlinks=True,copy_function=os.link)
  d['input']=str(ds)
  for m in d['masks']:
   ep=m['episode_index'];oldmask=Path(m['input_mask']);mask=ds/oldmask.relative_to(old)
   m['input_mask']=str(mask)
   jobroot=ds/'labels/sam2_semantic/jobs'/Path(m['source_mask']).parent.parent.name
   job=jobroot/m['job_id'];fs=select.get((t,ep),[])
   if not fs:
    for p in [job/'job.json',jobroot/'latest.json',job/'extraction_receipt.json']:rewrite(p)
    continue
   prev=m['job_id'];m['job_id']=prev+'-reviewfix';newjob=jobroot/m['job_id'];job.rename(newjob);job=newjob
   with np.load(oldmask) as z:arr=z['arr_0']
   patches={}
   for f in fs:
    name=f'{t}-{ep:03}-{f:04}'
    with np.load(out/(name+'.npz')) as z:a=z['mask']
    b=arr[f];assert b.dtype==a.dtype and b.shape==a.shape and a.any() and np.any(a!=b)
    rows.append(dict(task=t,episode=ep,frame=f,removed=int(((b>0)&(a==0)).sum()),added=int(((a>0)&(b==0)).sum()),before_sha256=hashlib.sha256(b).hexdigest(),after_sha256=hashlib.sha256(a).hexdigest()))
    patches[f]=a;arr[f]=a
   output(mask,arr,'arr_0')
   (job/'masks.npz').unlink();os.link(mask,job/'masks.npz')
   key=m['source_array_key'];output(job/'object_masks.npz',arr,key)
   del arr
   with np.load(oldmask) as z:original=z['arr_0']
   check_frames(mask,original,patches,'arr_0');check_frames(job/'object_masks.npz',original,patches,key);del original
   m['pre_correction_payload']=m.pop('lossless_payload');m['corrected_frames']=fs;m['parent_mask']=str(oldmask)
   for p in [job/'job.json',jobroot/'latest.json',job/'progress.json']:
    obj=json.loads(p.read_text().replace(str(old),str(ds)).replace(prev,m['job_id']))
    obj.update(stage='reviewed frame corrections saved',parent_job_id=prev,corrected_frames=fs)
    write(p,obj)
   write(job/'extraction_receipt.json',m)
   print(t,ep,fs,flush=True)
 receipt.update(method='Parent pad-only export plus scoped per-frame corrections',parent=str(src),corrections='corrections.csv',corrected_episodes=len(select),corrected_frames=len(rows))
 receipt.pop('created_kst',None)
 write(dst/'input_receipt.json',receipt)
 with (dst/'corrections.csv').open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 total=sum(d['frames'] for d in receipt['datasets'])
 write(dst/'validation.json',dict(frames=total,updated=len(rows),unchanged=total-len(rows),checks='Both saved arrays checked frame by frame against original or reviewed patch for changed episodes. Unchanged episodes hardlinked.',review_directory=str(out)))
 c=json.loads((root/'logs/labeling_pad_only_20261202.json').read_text().replace(str(src),str(dst)))
 write(dst/'viewer_catalog.json',c)
 print('COMPLETE',len(rows),flush=True)
