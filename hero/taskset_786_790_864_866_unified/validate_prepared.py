"""Validate unified full-task LeRobot v2.1 input and raw-gap-safe 24-step sampling."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder
from common import HERO, DATA, write

TASKS=('786','790','864','866')
CAMERAS=('cam_left_head','cam_left_wrist','cam_right_wrist','cam_right_head')
ROOT=HERO/'data/taskset_786_790_864_866'

def main():
    receipt=json.loads((DATA/'receipt.json').read_text())
    if (receipt['sources']!=[786,790,864,866] or receipt['action_chunk']!=24 or
        receipt['action_fps']!=15 or not receipt['language'].startswith('one full-task')):
        raise ValueError('Wrong prepared-data contract')
    identities={}; fingerprints={}; counts={}; video_samples=0; windows=0
    expected_features=None
    for split in ('train','validation'):
        root=DATA/split; info=json.loads((root/'meta/info.json').read_text())
        modality=json.loads((root/'meta/modality.json').read_text())
        if (info['codebase_version'],info['fps'],info['robot_type'])!=('v2.1',15,'ffw_sg2_rev1'):
            raise ValueError('Wrong LeRobot schema')
        if list(modality['video'])[:3]!=list(CAMERAS[:3]) or list(modality['state'])!=['arm_right']:
            raise ValueError('Wrong camera/state ordering')
        if list(modality['action'])!=['arm_right'] or modality['action']['arm_right']!={'start':8,'end':16}:
            raise ValueError('Wrong action slice')
        features={k:info['features'][k] for k in ('action','observation.state')}
        if expected_features is None:expected_features=features
        if features!=expected_features or features['action']['shape']!=[22]:
            raise ValueError('Original joint schema differs')
        episodes=[json.loads(x) for x in (root/'meta/episodes.jsonl').read_text().splitlines()]
        tasks=[json.loads(x) for x in (root/'meta/tasks.jsonl').read_text().splitlines()]
        if len(tasks)!=1 or tasks[0]['task']!=receipt['unified_task_instruction']:
            raise ValueError('Expected one unified task text')
        meta=receipt['splits'][split]
        if len(episodes)!=meta['episodes'] or info['total_episodes']!=len(episodes):
            raise ValueError('Episode count differs from receipt')
        if sum(x['length'] for x in episodes)!=info['total_frames'] or info['total_frames']!=meta['frames']:
            raise ValueError('Frame count differs from receipt')
        if sum(meta['source_counts'].values())!=len(episodes):raise ValueError('Source count differs')
        counts[split]=meta['source_counts']
        sample_indices=set([0,len(episodes)//2,len(episodes)-1])
        for episode in episodes:
            index=episode['episode_index']
            identity=(episode['source_task'],episode['source_episode_index'])
            if identity in identities:raise ValueError(f'Original recording in both splits: {identity}')
            identities[identity]=split
            mapping=meta['episode_map'][index]
            if (len(episode['tasks'])!=1 or episode['tasks'][0]!=receipt['unified_task_instruction'] or
                len(episode['sub_tasks'])!=1 or episode['sub_tasks'][0]['start']!=0 or
                episode['sub_tasks'][0]['end']!=episode['length'] or
                episode['sub_tasks'][0]['text']!=episode['tasks'][0]):
                raise ValueError('Episode was not unified into one full task')
            if mapping['task']!=identity[0] or mapping['source_episode']!=identity[1]:
                raise ValueError('Receipt episode mapping differs')
            for key in ('numeric_sha256','videos_sha256'):
                fingerprint=mapping[key]
                if (key,fingerprint) in fingerprints:
                    raise ValueError('Exact duplicate recording across composed dataset')
                fingerprints[(key,fingerprint)]=identity
            chunk=index//info['chunks_size']
            parquet=root/info['data_path'].format(episode_chunk=chunk,episode_index=index)
            table=pq.read_table(parquet)
            if len(table)!=episode['length']:raise ValueError('Parquet episode length differs')
            for key in ('action','observation.state'):
                values=np.asarray(table[key].to_pylist(),dtype=np.float32)
                if values.shape!=(len(table),22) or not np.isfinite(values).all():
                    raise ValueError(f'Nonfinite/wrong numeric shape: {split}/{index}/{key}')
            phases=np.asarray(table['subtask_index'],dtype=np.int64)
            if not np.all(phases==0):raise ValueError('Residual source subtask labels')
            times=np.asarray(table['timestamp'],dtype=np.float64)
            if not np.isfinite(times).all() or not np.allclose(np.diff(times),1/15,atol=2e-5):
                raise ValueError('Wrong 15Hz timestamps')
            ranges=meta['safe_starts'][str(index)]
            gaps=mapping['original_gaps_over_0p2s']
            actual=0
            for start,end in ranges:
                if not 0<=start<end<=len(table)-23:
                    raise ValueError('Unsafe start bounds')
                for step in range(start,end):
                    if any(step<gap<=step+23 for gap in gaps):
                        raise ValueError(f'24-step target crosses original raw gap: {split}/{index}/{step}')
                actual+=end-start
            if actual<1:raise ValueError('Episode has no safe windows')
            windows+=actual
            if index in sample_indices:
                for camera in CAMERAS:
                    video=root/info['video_path'].format(episode_chunk=chunk,episode_index=index,
                        video_key='observation.images.rgb.'+camera)
                    decoder=VideoDecoder(str(video),device='cpu',dimension_order='NHWC',num_ffmpeg_threads=1)
                    if len(decoder)!=len(table) or abs(decoder.metadata.average_fps-15)>1e-4:
                        raise ValueError('Video length/FPS mismatch')
                    for frame_index in (0,len(table)//2,len(table)-1):
                        frame=decoder[frame_index]
                        if frame.ndim!=3 or frame.shape[-1]!=3:
                            raise ValueError('Representative video frame failed decode')
                        video_samples+=1
        if sum(end-start for ranges in meta['safe_starts'].values() for start,end in ranges)!=meta['safe_windows']:
            raise ValueError('Receipt safe-window count differs')
    converted=sum(json.loads((ROOT/'converted'/task/'meta/info.json').read_text())['total_episodes'] for task in TASKS)
    duplicates=len(receipt['duplicate_recordings'])
    bad_timing=sum(len(v) for v in receipt['excluded_bad_timing'].values())
    if converted-bad_timing-duplicates!=sum(x['episodes'] for x in receipt['splits'].values()):
        raise ValueError('Excluded episode accounting differs')
    result={'sources':list(TASKS),'converted_episodes':converted,
            'train_episodes':receipt['splits']['train']['episodes'],
            'validation_episodes':receipt['splits']['validation']['episodes'],
            'duplicates':duplicates,'excluded_bad_timing':bad_timing,
            'safe_windows':windows,'language':'one full-task instruction',
            'representative_video_frames_decoded':video_samples,
            'source_counts':counts,'status':'pass'}
    write(DATA/'validation.json',result)
    print('PREPARED_VALIDATION_PASS',json.dumps(result),flush=True)

if __name__=='__main__':main()
