"""Compose one v2.1 view, preserving source language and whole-episode splits."""
import copy
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder
from common import HERO,DATA,write
import modality

TASKS=['762','773','821','822','824']

def main():
    if DATA.exists():raise FileExistsError('Refuse to overwrite a training input')
    audit=json.loads((HERO/'taskset_762_824/inspection.json').read_text())
    assert not audit['mismatches'] and len(audit['records'])==599
    records=audit['records'];sources=audit['sources']
    ranges=[max(v['left_max'][i] for v in sources.values())-min(v['left_min'][i] for v in sources.values()) for i in range(8)]
    assert max(ranges[:7])<.001,'Review varying left pose before dropping observation state'
    assert len({r['numeric_sha256'] for r in records})==len(records)
    assert len({r['videos_sha256'] for r in records})==len(records)
    rng=np.random.default_rng(42);selection={'train':[],'validation':[]}
    for task in TASKS:
        group=[r for r in records if r['task']==task]
        held=set(rng.permutation(len(group))[:max(1,round(.1*len(group)))].tolist())
        for i,r in enumerate(group):selection['validation' if i in held else 'train'].append(r)
    instructions=list(dict.fromkeys(s['text'] for r in records for s in r['sub_tasks']))
    tasks=list(dict.fromkeys(t for r in records for t in r['tasks']))
    info=json.loads((HERO/'data/taskset_762_824/raw/762/meta/info.json').read_text());info['chunks_size']=1000
    config=json.loads((HERO/'groot_workspace/modality_3cam_right_arm_only.json').read_text())
    config['state']={'arm_right':config['state']['arm_right']}
    config['annotation']={'human.subtask_instruction':{'original_key':'subtask_index'}}
    receipt=dict(sources=[int(t) for t in TASKS],seed=42,split_unit='whole episode stratified by source; unique numeric and four-camera recording fingerprints',
        normalization='training partition only',language='native sub_task; original one-span and three-span language annotations preserved',
        instruction_vocabulary=instructions,action_fps=15,action_chunk=24,state_dim=8,action_dim=8,
        left_arm=dict(excluded_from_state_and_action=True,global_joint_range_rad=ranges[:7],gripper_range=ranges[7],
            required_inference_condition='Left arm physically held at the same collected pose by the robot controller'),
        goal='Align3-5cm above spindle without contact, release naturally, settle, retreat; no direct insertion command added',
        source_archives=[json.loads((HERO/f'downloads/taskset_762_824/{t}_extraction_receipt.json').read_text()) for t in TASKS],splits={})
    inventory=[];decoded=[]
    for split,selected in selection.items():
        root=DATA/split;meta=root/'meta';meta.mkdir(parents=True);out_episodes=[];mapped=[];offset=0;seen=set()
        for index,record in enumerate(selected):
            table=pq.read_table(record['parquet']);origin=HERO/'data/taskset_762_824/raw'/record['task']
            vocab={x['subtask_index']:instructions.index(x['subtask']) for x in pq.read_table(origin/'meta/subtasks.parquet').to_pylist()}
            taskmap={x['task_index']:tasks.index(x['task']) for x in [json.loads(s) for s in (origin/'meta/tasks.jsonl').read_text().splitlines()]}
            for key,values in [('index',np.arange(offset,offset+len(table))),('episode_index',np.full(len(table),index)),
                ('subtask_index',[vocab[int(v)] for v in table['subtask_index'].to_pylist()]),('task_index',[taskmap[int(v)] for v in table['task_index'].to_pylist()])]:
                table=table.set_column(table.schema.get_field_index(key),key,pa.array(values,type=pa.int64()))
            path=root/info['data_path'].format(episode_chunk=index//1000,episode_index=index)
            path.parent.mkdir(parents=True,exist_ok=True);pq.write_table(table,path)
            representative=record['task'] not in seen;seen.add(record['task'])
            for camera,video in record['videos'].items():
                assert video['frames']==len(table)
                target=root/info['video_path'].format(episode_chunk=index//1000,episode_index=index,video_key='observation.images.rgb.'+camera)
                target.parent.mkdir(parents=True,exist_ok=True);os.link(video['path'],target)
                inventory.append(dict(split=split,episode=index,task=record['task'],camera=camera,expected=len(table),frames=video['frames'],fps=video['fps']))
                if representative:
                    d=VideoDecoder(str(target),device='cpu',dimension_order='NHWC',num_ffmpeg_threads=1)
                    sample=d.get_frames_at(indices=[0,len(d)//2,len(d)-1])
                    decoded.append(dict(split=split,task=record['task'],camera=camera,frames=len(d),shape=list(sample.data.shape)))
            spans=[{k:v for k,v in s.items() if k!='source_subtask_index'}|{'subtask_index':instructions.index(s['text'])} for s in record['sub_tasks']]
            out_episodes.append(dict(episode_index=index,length=len(table),tasks=record['tasks'],source_task=record['task'],source_episode_index=record['source_episode'],sub_tasks=spans))
            mapped.append({k:v for k,v in record.items() if k not in ('parquet','videos','sub_tasks','tasks')}|{'episode_index':index});offset+=len(table)
        current=copy.deepcopy(info);current.update(total_episodes=len(selected),total_frames=offset,total_tasks=len(tasks),total_videos=len(selected)*4,total_chunks=1,splits={'train':f'0:{len(selected)}'})
        write(meta/'info.json',current);write(meta/'modality.json',config)
        (meta/'episodes.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out_episodes))
        (meta/'tasks.jsonl').write_text(''.join(json.dumps({'task_index':i,'task':s})+'\n' for i,s in enumerate(tasks)))
        pq.write_table(pa.Table.from_pylist([dict(subtask_index=i,subtask=s) for i,s in enumerate(instructions)]),meta/'subtasks.parquet')
        receipt['splits'][split]=dict(episodes=len(selected),frames=offset,episode_map=mapped,source_counts={t:sum(r['task']==t for r in selected) for t in TASKS})
    from gr00t.data.stats import generate_stats,generate_rel_stats
    from gr00t.data.embodiment_tags import EmbodimentTag
    generate_stats(DATA/'train');generate_rel_stats(DATA/'train',EmbodimentTag.NEW_EMBODIMENT)
    for n in ('stats.json','relative_stats.json'):shutil.copy2(DATA/'train/meta'/n,DATA/'validation/meta'/n)
    write(DATA/'receipt.json',receipt);write(DATA/'full_video_frame_inventory.json',inventory);write(DATA/'decode_validation.json',decoded)
    print(json.dumps({s:{k:v for k,v in d.items() if k!='episode_map'} for s,d in receipt['splits'].items()},indent=2))

if __name__=='__main__':main()
