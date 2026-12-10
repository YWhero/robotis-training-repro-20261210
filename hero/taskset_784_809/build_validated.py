"""Build a reviewed candidate excluding Task809's ambiguous post-deletion mapping."""
import copy
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import HERO,write
import modality


def main():
    source=HERO/'data/taskset_784_809/prepared'
    destination=HERO/'data/taskset_784_809/prepared_validated'
    if destination.exists():raise RuntimeError('Candidate already exists')
    receipt=json.loads((source/'receipt.json').read_text())
    records=[]
    for split,data in receipt['splits'].items():
        for record in data['episode_map']:
            if record['task']=='809' and record['source_episode']>=20:continue
            records.append(record|{'old_split':split,'old_index':record['episode_index']})
    records.sort(key=lambda r:(r['task'],r['source_episode']))
    selection={'train':[],'validation':[]};rng=np.random.default_rng(42)
    for task in ['784','789','790','808','809']:
        group=[r for r in records if r['task']==task]
        held=set(rng.permutation(len(group))[:max(1,round(len(group)*.1))].tolist())
        for i,r in enumerate(group):selection['validation' if i in held else 'train'].append(r)
    inventory=json.loads((source/'full_video_frame_inventory.json').read_text())
    actual={(r['split'],r['episode'],r['camera']):r for r in inventory}
    receipt=copy.deepcopy(receipt)
    receipt['quality_selection']={'task809_included_raw_episodes':list(range(20)),
        'task809_quarantined_raw_episodes':list(range(20,99)),
        'reason':'After source episode20 deletion, all four video streams are shifted relative to numeric/annotation files. No temporal alignment is inferred from equal lengths. All post-deletion episodes quarantined, including equal-length coincidences.',
        'source_payloads_modified':False,'full_video_inventory':'full_video_frame_inventory.json'}
    receipt['splits']={}
    validated_inventory=[]
    for split,selected in selection.items():
        root=destination/split;meta=root/'meta';meta.mkdir(parents=True)
        info=json.loads((source/'train/meta/info.json').read_text())
        episodes=[];mapped=[];frames=0
        for new,record in enumerate(selected):
            oldroot=source/record['old_split'];old=record['old_index']
            pattern=dict(episode_chunk=old//1000,episode_index=old)
            table=pq.read_table(oldroot/info['data_path'].format(**pattern))
            for name,values in [('index',np.arange(frames,frames+len(table))),('episode_index',np.full(len(table),new))]:
                table=table.set_column(table.schema.get_field_index(name),name,pa.array(values,type=pa.int64()))
            dst=root/info['data_path'].format(episode_chunk=new//1000,episode_index=new)
            dst.parent.mkdir(parents=True,exist_ok=True);pq.write_table(table,dst)
            for key,feature in info['features'].items():
                if feature.get('dtype')!='video':continue
                camera=key.rsplit('.',1)[-1]
                probe=actual[(record['old_split'],old,camera)]
                if probe['frames']!=len(table):raise ValueError('Unverified video/Parquet pairing')
                validated_inventory.append(probe|{'split':split,'episode':new})
                src=oldroot/info['video_path'].format(**pattern,video_key=key)
                dst=root/info['video_path'].format(episode_chunk=new//1000,episode_index=new,video_key=key)
                dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst)
            oldepisodes=[json.loads(s) for s in (oldroot/'meta/episodes.jsonl').read_text().splitlines()]
            ep=oldepisodes[old]|{'episode_index':new}
            episodes.append(ep)
            mapped.append({k:v for k,v in record.items() if k not in ['old_split','old_index']}|{'episode_index':new})
            frames+=len(table)
        info.update(total_episodes=len(selected),total_frames=frames,total_videos=len(selected)*4,
            total_chunks=(len(selected)+999)//1000,splits={'train':f'0:{len(selected)}'})
        write(meta/'info.json',info)
        (meta/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in episodes))
        for name in ['tasks.jsonl','modality.json','subtasks.parquet']:
            shutil.copy2(source/'train/meta'/name,meta/name)
        receipt['splits'][split]={'episodes':len(selected),'frames':frames,'episode_map':mapped,
            'source_counts':{t:sum(r['task']==t for r in selected) for t in ['784','789','790','808','809']}}
    from gr00t.data.stats import generate_stats,generate_rel_stats
    from gr00t.data.embodiment_tags import EmbodimentTag
    generate_stats(destination/'train');generate_rel_stats(destination/'train',EmbodimentTag.NEW_EMBODIMENT)
    for name in ['stats.json','relative_stats.json']:shutil.copy2(destination/'train/meta'/name,destination/'validation/meta'/name)
    write(destination/'receipt.json',receipt)
    write(destination/'full_video_frame_inventory.json',validated_inventory)
    shutil.copy2(source/'decode_validation.json',destination/'decode_validation.json')
    print(json.dumps({k:{n:v for n,v in r.items() if n!='episode_map'} for k,r in receipt['splits'].items()},indent=2))


if __name__=='__main__':main()
