"""CPU-only source audit; no source modifications, no network or GPU access."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder
from common import HERO,write

TASKS=['762','773','821','822','824']
CAMERAS=['cam_left_head','cam_left_wrist','cam_right_wrist','cam_right_head']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    result={'sources':{},'records':[],'mismatches':[]};signature=None
    for task in TASKS:
        root=HERO/'data/taskset_762_824/raw'/task
        info=json.loads((root/'meta/info.json').read_text())
        assert info['codebase_version']=='v2.1' and info['fps']==15 and info['robot_type']=='ffw_sg2_rev1'
        current={k:info['features'][k] for k in ('action','observation.state')}
        if signature is None:signature=current
        assert signature==current
        assert current['action']['names'][8:16]==['arm_r_joint1','arm_r_joint2','arm_r_joint3','arm_r_joint4','arm_r_joint5','arm_r_joint6','arm_r_joint7','gripper_r_joint1']
        episodes=[json.loads(x) for x in (root/'meta/episodes.jsonl').read_text().splitlines()]
        vocabulary={x['subtask_index']:x['subtask'] for x in pq.read_table(root/'meta/subtasks.parquet').to_pylist()}
        lo=np.full(8,np.inf);hi=-lo;per_episode_max=0.;video_index={}
        for ep in episodes:
            i=ep['episode_index'];args=dict(episode_chunk=i//info['chunks_size'],episode_index=i)
            path=root/info['data_path'].format(**args);table=pq.read_table(path)
            q=np.asarray(table['observation.state'].to_pylist(),dtype=np.float32);a=np.asarray(table['action'].to_pylist(),dtype=np.float32);t=np.asarray(table['timestamp'],dtype=np.float64)
            assert q.shape==a.shape==(ep['length'],22) and len(q)>=24
            assert all(np.isfinite(v).all() for v in (q,a,t)) and np.allclose(np.diff(t),1/15,atol=2e-5)
            lo=np.minimum(lo,q[:,:8].min(0));hi=np.maximum(hi,q[:,:8].max(0));per_episode_max=max(per_episode_max,float(np.ptp(q[:,:7],axis=0).max()))
            sub=np.asarray(table['subtask_index']);bounds=[0]+(np.flatnonzero(np.diff(sub))+1).tolist()+[len(q)]
            spans=[dict(start=int(b),end=int(e),text=vocabulary[int(sub[b])],source_subtask_index=int(sub[b])) for b,e in zip(bounds[:-1],bounds[1:])]
            assert all(s['text'].strip() for s in spans)
            videos={}
            for c in CAMERAS:
                p=root/info['video_path'].format(**args,video_key='observation.images.rgb.'+c)
                d=VideoDecoder(str(p),device='cpu',dimension_order='NHWC',num_ffmpeg_threads=1)
                assert abs(d.metadata.average_fps-15)<1e-4
                videos[c]=dict(path=str(p),frames=len(d),fps=d.metadata.average_fps,sha256=sha(p))
                if len(d)!=len(q):result['mismatches'].append(dict(task=task,episode=i,camera=c,numeric_frames=len(q),video_frames=len(d)))
            record=dict(task=task,source_episode=i,length=len(q),parquet=str(path),parquet_sha256=sha(path),
                numeric_sha256=hashlib.sha256(a.tobytes()+q.tobytes()+t.tobytes()).hexdigest(),
                videos_sha256=hashlib.sha256(''.join(videos[c]['sha256'] for c in CAMERAS).encode()).hexdigest(),
                videos=videos,sub_tasks=spans,tasks=ep['tasks'])
            result['records'].append(record)
        result['sources'][task]=dict(episodes=len(episodes),frames=info['total_frames'],subtask_vocabulary=vocabulary,
            left_min=lo.tolist(),left_max=hi.tolist(),left_range=(hi-lo).tolist(),max_within_episode_left_joint_range=per_episode_max,
            manual_episode_map=json.loads((root/'meta/manual_review_episode_map.json').read_text()) if (root/'meta/manual_review_episode_map.json').exists() else None)
        write(HERO/'taskset_762_824/inspection.json',result)
        print(json.dumps({'task':task,'episodes':len(episodes),'left_joint_range_max':float((hi-lo)[:7].max()),'mismatched_streams':sum(x['task']==task for x in result['mismatches'])}),flush=True)
    assert not result['mismatches'],'Video/numeric identity requires review; do not build a guessed pairing'
    print('SOURCE_AUDIT_OK',len(result['records']),flush=True)

if __name__=='__main__':main()
