import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from common import DATA, ROOT, write

def main():
    counts={}
    for split in ('train','validation'):
        root=DATA/split
        info=json.loads((root/'meta/info.json').read_text())
        records=[json.loads(s) for s in (root/'meta/episodes.jsonl').read_text().splitlines()]
        count=0
        for ep in records:
            idx=ep['episode_index']; n=ep['length']
            frame=pd.read_parquet(root/info['data_path'].format(episode_chunk=idx//1000,episode_index=idx))
            assert len(frame)==n
            assert np.array_equal(frame['frame_index'],np.arange(n))
            assert np.array_equal(frame['time_to_goal'],np.arange(n-1,-1,-1))
            for k in ('action','observation.state','observation.tactile.left','observation.tactile.right'):
                arr=np.stack(frame[k]); assert np.isfinite(arr).all(),(idx,k)
            assert np.stack(frame['action']).shape==(n,54)
            count+=n
        assert count==info['total_frames']
        counts[split]=dict(episodes=len(records),frames=count)
    mask_records=json.loads((DATA/'mask_records.json').read_text())
    assert len(mask_records)==174
    for task in (905,943):
        selected=[r for r in mask_records if r['task']==task]
        assert len(selected)==87
        for split in ('train','validation'):
            r=next(r for r in selected if r['split']==split)
            with np.load(r['mask']) as z:
                masks=z['arr_0']
                assert masks.shape[0]==r['frames']
                for f in (0,r['frames']//2,r['frames']-1):
                    cap=cv2.VideoCapture(r['video']); cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                    ok,img=cap.read(); cap.release()
                    assert ok and img.shape[:2]==masks[f].shape
                    assert set(np.unique(masks[f])).issubset({0,1,255})
    write(DATA/'validation.json',dict(passed=True,counts=counts,numeric_finite=True,ttg_formula_checked=True,representative_rgb_mask_geometry=True))
    print(counts)
if __name__=='__main__': main()
