"""Check completed SAM artifacts and create sampled previews; never approve masks."""
from pathlib import Path
from datetime import datetime, timezone
import json, time
import cv2
import numpy as np
from PIL import Image, ImageDraw
from labeling_storage import atomic_json, digest

OUT=Path(__file__).resolve().parent
DEST=OUT/'full_mask_checks'
DEST.mkdir(exist_ok=True)

def check(job):
    directory=Path(job['directory'])
    seed=json.loads((directory/'seed.json').read_text())
    assert digest(seed)==job['seed_hash']
    annotations=json.loads((directory/'annotations.json').read_text())
    assert annotations['frames']==job['frames'] and annotations['objects']==seed['objects']
    val=json.loads((directory/'seed_validation.json').read_text())
    n=job['frames'];h,w=seed['height'],seed['width']
    indices=sorted(set([0,round((n-1)*.25),round((n-1)*.5),round((n-1)*.65),round((n-1)*.75),round((n-1)*.85),n-1]+[m['frame'] for m in val['mismatches'][:2]]))
    sampled={};areas={};shapes={}
    with np.load(directory/'object_masks.npz',allow_pickle=False) as data:
        assert set(data.files)=={str(o['id']) for o in seed['objects']}
        for obj in seed['objects']:
            key=str(obj['id']);a=data[key]
            assert a.shape==(n,h,w) and a.dtype==np.uint8,(key,a.shape,a.dtype)
            sums=a.sum(axis=(1,2))
            areas[obj['name']]={'empty_frames':int((sums==0).sum()),'max_area_fraction':float(sums.max()/(h*w))}
            shapes[key]=list(a.shape)
            sampled[key]=a[indices].copy()
            assert set(np.unique(sampled[key]))<={0,1}
            del a
    with np.load(directory/'masks.npz',allow_pickle=False) as data:
        a=data['arr_0'];assert a.shape==(n,h,w)
        union=np.maximum.reduce(list(sampled.values()))
        assert np.array_equal(a[indices],union)
        del a
    cap=cv2.VideoCapture(json.loads((directory/'job.json').read_text())['video'])
    sheet=Image.new('RGB',(1280,384*((len(indices)+3)//4)))
    draw=ImageDraw.Draw(sheet)
    for j,f in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
        for key,color in [('1',(50,220,50)),('2',(220,70,220))]:
            mask=sampled[key][j]>0
            im[mask]=(im[mask]*.55+np.array(color)*.45).astype('uint8')
        # A preview crop only; all saved mask arrays retain original 1280x720 geometry.
        im=cv2.cvtColor(cv2.resize(im[:,:640],(320,360)),cv2.COLOR_BGR2RGB)
        x,y=j%4*320,j//4*384
        sheet.paste(Image.fromarray(im),(x,y+24));draw.text((x+3,y+3),f"ep{job['episode']} frame{f}",fill='white')
    cap.release()
    name=f"episode_{job['episode']:06d}"
    sheet.save(DEST/f'{name}.jpg',quality=92)
    result={'episode':job['episode'],'job_id':job['job_id'],'frames':n,'object_shapes':shapes,
            'area_summary':areas,'seed_mismatch_count':len(val['mismatches']),'warning':val['warning'],
            'sampled_union_matches_objects':True,'preview_frames':indices,'approved':False,
            'checked_utc':datetime.now(timezone.utc).isoformat()}
    atomic_json(DEST/f'{name}.json',result)
    return result

def main():
    results={};errors={}
    while True:
        batch=json.loads((OUT/'mask_batch.json').read_text())
        for job in batch['jobs']:
            ep=str(job['episode'])
            if ep in results or ep in errors:continue
            state=json.loads((Path(job['directory'])/'progress.json').read_text())
            if state['status'] in ('awaiting_review','approved'):
                try:
                    results[ep]=check(job)
                    print('checked',ep,'mismatches',results[ep]['seed_mismatch_count'],flush=True)
                except Exception as exc:
                    errors[ep]=repr(exc);print('check failed',ep,repr(exc),flush=True)
            elif state['status']=='failed':errors[ep]=state.get('error','SAM failed')
        summary={'checked':len(results),'failed_checks':errors,'total_frames_checked':sum(r['frames'] for r in results.values()),
                 'warning_episodes':[int(ep) for ep,r in results.items() if r['seed_mismatch_count']],
                 'total_seed_mismatches':sum(r['seed_mismatch_count'] for r in results.values()),
                 'episodes':results,'finished':len(results)+len(errors)==28,'auto_approved':False}
        atomic_json(DEST/'summary.json',summary)
        if summary['finished']:return
        time.sleep(20)

if __name__=='__main__':main()
