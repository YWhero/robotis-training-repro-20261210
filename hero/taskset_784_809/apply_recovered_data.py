"""Extend the active split with recovered809 without changing old membership or normalization."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder
from common import HERO, write


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old = HERO/'data/taskset_784_809/prepared_validated'
    recovered = HERO/'data/taskset_784_809/recovered_809'
    out = HERO/'data/taskset_784_809/prepared_recovered'
    if out.exists():
        raise RuntimeError('Do not overwrite an existing prepared input')
    previous = read(old/'receipt.json')
    recovery = read(recovered/'recovery_receipt.json')
    audit = read(recovered/'recovery/audit.json')
    assert recovery['episodes'] == 98 and recovery['current_training_input_changed'] is False
    selection = {s:[] for s in ('train','validation')}
    for split in selection:
        info = read(old/split/'meta/info.json')
        episodes = rows(old/split/'meta/episodes.jsonl')
        for record in previous['splits'][split]['episode_map']:
            i = record['episode_index']
            selection[split].append(dict(record=copy.deepcopy(record), root=old/split, index=i, episode=episodes[i]))
    # Only allocate newly recovered recordings; all old train/validation identities remain fixed.
    added = [r for r in recovery['mapping'] if r['source_numeric_episode'] >= 21]
    assert len(added) == 78
    held = set(np.random.default_rng(80942).permutation(78)[:8].tolist())
    recovery_episodes = rows(recovered/'meta/episodes.jsonl')
    for j, mapped in enumerate(added):
        i = mapped['episode_index']
        path = recovered/info['data_path'].format(episode_chunk=0,episode_index=i)
        table = pq.read_table(path)
        numeric = b''.join(np.asarray(table[k].to_pylist(),dtype=d).tobytes() for k,d in
                           [('action',np.float32),('observation.state',np.float32),('timestamp',np.float64)])
        video_hash = hashlib.sha256(''.join(mapped['video_sha256'][c] for c in
            ['cam_left_head','cam_left_wrist','cam_right_wrist','cam_right_head']).encode()).hexdigest()
        record = dict(task='809',source_episode=mapped['source_numeric_episode'],length=len(table),
                      numeric_sha256=hashlib.sha256(numeric).hexdigest(),videos_sha256=video_hash,
                      parquet_sha256=digest(path),recovered_episode_index=i,
                      original_recording_episode=mapped['original_recording_episode'],
                      source_video_episode=mapped['source_video_episode'])
        split = 'validation' if j in held else 'train'
        selection[split].append(dict(record=record,root=recovered,index=i,episode=recovery_episodes[i]))
    for key in ('numeric_sha256','videos_sha256'):
        train = {x['record'][key] for x in selection['train']}
        validation = {x['record'][key] for x in selection['validation']}
        assert len(train)==447 and len(validation)==50 and not train & validation, key
    probes = {(r['split'],r['episode'],r['camera']):r for r in read(old/'full_video_frame_inventory.json')}
    recovered_probes = {(r['video_episode'],r['camera']):r for r in audit['streams']}
    receipt = copy.deepcopy(previous)
    receipt['initial_quality_selection'] = receipt.pop('quality_selection')
    receipt['initial_duplicates_removed'] = receipt.pop('duplicates_removed')
    receipt['duplicates_removed'] = []
    receipt['quality_selection'] = dict(task809_included_raw_episodes=list(range(20))+list(range(21,99)),
        unrecoverable_task809_numeric_episodes=[20],unused_duplicate_task809_video=98,
        video_mapping='numeric0-19 -> video0-19; numeric21-98 -> video20-97',
        recovery_receipt_sha256=digest(recovered/'recovery_receipt.json'),source_payloads_modified=False)
    receipt['split_policy'] = 'Preserve every original split member and index; seed80942 allocates 70 newly recovered recordings to train and8 to validation.'
    receipt['validation_primary_episodes'] = len(previous['splits']['validation']['episode_map'])
    receipt['validation_secondary_episodes'] = 8
    receipt['normalization'] = 'Frozen original377-episode train-only statistics; this remains a strict subset of the expanded447 training episodes. No validation statistics used.'
    receipt['previous_dataset_receipt_sha256'] = digest(old/'receipt.json')
    receipt['splits'] = {}
    inventory, decodes = [], []
    for split, entries in selection.items():
        root=out/split;meta=root/'meta';meta.mkdir(parents=True)
        info=read(old/split/'meta/info.json');episode_rows=[];mapped_rows=[];offset=0;decoded_added=False
        for new, entry in enumerate(entries):
            origin=entry['root'];old_index=entry['index'];source_info=read(origin/'meta/info.json')
            source_args=dict(episode_chunk=old_index//source_info['chunks_size'],episode_index=old_index)
            table=pq.read_table(origin/source_info['data_path'].format(**source_args))
            for key, values in [('index',np.arange(offset,offset+len(table))),('episode_index',np.full(len(table),new))]:
                table=table.set_column(table.schema.get_field_index(key),key,pa.array(values,type=pa.int64()))
            dst=root/info['data_path'].format(episode_chunk=new//1000,episode_index=new)
            dst.parent.mkdir(parents=True,exist_ok=True);pq.write_table(table,dst)
            for key, feature in info['features'].items():
                if feature.get('dtype')!='video':continue
                c=key.rsplit('.',1)[-1]
                src=origin/source_info['video_path'].format(**source_args,video_key=key)
                dst=root/info['video_path'].format(episode_chunk=new//1000,episode_index=new,video_key=key)
                probe=probes[(split,old_index,c)] if origin!=recovered else recovered_probes[(entry['record']['source_video_episode'],c)]
                assert probe['frames']==len(table)
                dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst)
                inventory.append(dict(split=split,episode=new,task=entry['record']['task'],camera=c,
                    expected=len(table),frames=probe['frames'],fps=probe['fps']))
                if origin==recovered and not decoded_added:
                    d=VideoDecoder(str(dst),device='cpu',dimension_order='NHWC',num_ffmpeg_threads=1)
                    f=d.get_frames_at(indices=[0,len(d)-1]);decodes.append(dict(split=split,episode=new,camera=c,frames=len(d),shape=list(f.data.shape)))
            if origin==recovered:decoded_added=True
            ep=copy.deepcopy(entry['episode']);ep.update(episode_index=new,source_task=entry['record']['task'],source_episode_index=entry['record']['source_episode'])
            episode_rows.append(ep);mapped_rows.append(entry['record']|{'episode_index':new});offset+=len(table)
        info.update(total_episodes=len(entries),total_frames=offset,total_videos=len(entries)*4,total_chunks=1,splits={'train':f'0:{len(entries)}'})
        write(meta/'info.json',info)
        (meta/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in episode_rows))
        for name in ['tasks.jsonl','modality.json','subtasks.parquet','stats.json','relative_stats.json']:
            shutil.copy2(old/'train/meta'/name,meta/name)
        receipt['splits'][split] = dict(episodes=len(entries),frames=offset,episode_map=mapped_rows,
            source_counts={t:sum(r['record']['task']==t for r in entries) for t in ['784','789','790','808','809']})
        prefix=len(previous['splits'][split]['episode_map'])
        assert mapped_rows[:prefix]==previous['splits'][split]['episode_map']
        assert rows(meta/'episodes.jsonl')[:prefix]==rows(old/split/'meta/episodes.jsonl')
    write(out/'receipt.json',receipt)
    write(out/'full_video_frame_inventory.json',inventory)
    write(out/'decode_validation.json',read(old/'decode_validation.json')+decodes)
    write(out/'data_quality_report.json',dict(task809_episodes=98,recovered_added=78,missing_numeric_episode=20,
        training_episodes=447,validation_episodes=50,primary_validation_episodes=42,secondary_validation_episodes=8,
        source_recovery_receipt=str(recovered/'recovery_receipt.json'),source_audit=str(recovered/'recovery/audit.json')))
    for split in ('train','validation'):
        for name in ('stats.json','relative_stats.json'):
            assert (out/split/'meta'/name).read_bytes()==(old/'train/meta'/name).read_bytes()
    print(json.dumps({s:{k:v for k,v in r.items() if k!='episode_map'} for s,r in receipt['splits'].items()},indent=2))


if __name__=='__main__':main()
