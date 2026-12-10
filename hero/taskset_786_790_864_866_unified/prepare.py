"""Make a single full-task LeRobot v2.1 dataset without duplicating video payloads."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERO=Path(__file__).resolve().parents[1]
ROOT=HERO/'data/taskset_786_790_864_866'
SOURCE=ROOT/'prepared'
DEST=ROOT/'prepared_unified'
HORIZON=24


def atomic_text(path,value):
    temp=path.with_name(path.name+'.unified_writing')
    temp.write_text(value)
    temp.replace(path)


def main():
    if DEST.exists():raise FileExistsError(DEST)
    previous=json.loads((SOURCE/'receipt.json').read_text())
    if previous['action_chunk']!=HORIZON or previous['action_fps']!=15:
        raise ValueError('Source sampling contract changed')
    source_sha=hashlib.sha256((SOURCE/'receipt.json').read_bytes()).hexdigest()
    receipt=dict(previous)
    receipt['language']='one full-task instruction per original recording; no subtask conditioning'
    receipt['safe_start_rule']='24 actions may cross former subtask boundaries only where original recording gap <=0.2s; never cross larger raw gaps'
    receipt['source_prepared_receipt_sha256']=source_sha
    receipt['unified_from']=str(SOURCE)
    receipt['splits']={}
    with tempfile.TemporaryDirectory(prefix='.prepared-unified-',dir=ROOT) as temp_dir:
        stage=Path(temp_dir)/'prepared_unified'
        shutil.copytree(SOURCE,stage,copy_function=os.link)
        (stage/'validation.json').unlink(missing_ok=True)
        unified_text=None
        for split in ('train','validation'):
            meta=stage/split/'meta'
            episodes=[json.loads(line) for line in (meta/'episodes.jsonl').read_text().splitlines()]
            prior=previous['splits'][split]
            assert len(episodes)==prior['episodes']
            ranges={}
            changed_windows=0
            for ep in episodes:
                index=ep['episode_index']
                length=ep['length']
                if len(ep['tasks'])!=1:raise ValueError('Expected one task prompt per recording')
                text=ep['tasks'][0]
                if unified_text is None:unified_text=text
                if text!=unified_text:raise ValueError('Full-task prompt differs across sources')
                original_spans=ep['sub_tasks']
                if original_spans[0]['start']!=0 or original_spans[-1]['end']!=length:
                    raise ValueError('Original spans do not cover full recording')
                mapping=prior['episode_map'][index]
                large_gaps=sorted(set(mapping['original_gaps_over_0p2s']))
                former=[x['end'] for x in original_spans[:-1]]
                if not set(large_gaps).issubset(former):
                    raise ValueError('Raw gap does not align to a source boundary')
                cuts=[0]+large_gaps+[length]
                ranges[str(index)]=[[start,end-HORIZON+1]
                    for start,end in zip(cuts[:-1],cuts[1:]) if end-start>=HORIZON]
                if not ranges[str(index)]:raise ValueError('Episode has no gap-safe 24-step window')
                changed_windows+=sum(end-start for start,end in ranges[str(index)])
                ep['sub_tasks']=[{'start':0,'end':length,'text':text,'subtask_index':0}]
                data=stage/split/'data/chunk-000'/f'episode_{index:06d}.parquet'
                if not data.is_file():
                    info=json.loads((meta/'info.json').read_text())
                    data=stage/split/info['data_path'].format(episode_chunk=0,episode_index=index)
                table=pq.read_table(data)
                if len(table)!=length:raise ValueError('Parquet/episode length mismatch')
                col=table.schema.get_field_index('subtask_index')
                if col<0:raise ValueError('Missing subtask_index')
                table=table.set_column(col,'subtask_index',pa.array(np.zeros(length,dtype=np.int64)))
                temporary=data.with_suffix('.parquet.unified_writing')
                pq.write_table(table,temporary)
                temporary.replace(data)
            atomic_text(meta/'episodes.jsonl',''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in episodes))
            pq.write_table(pa.table({'subtask_index':pa.array([0],type=pa.int64()),
                                     'subtask':pa.array([unified_text])}),
                           meta/'subtasks.parquet.unified_writing')
            (meta/'subtasks.parquet.unified_writing').replace(meta/'subtasks.parquet')
            atomic_text(meta/'tasks.jsonl',json.dumps({'task_index':0,'task':unified_text},ensure_ascii=False)+'\n')
            receipt['splits'][split]=dict(prior)
            receipt['splits'][split]['safe_starts']=ranges
            receipt['splits'][split]['safe_windows']=changed_windows
            print('UNIFIED_SPLIT',split,len(episodes),changed_windows,flush=True)
        receipt['unified_task_instruction']=unified_text
        atomic_text(stage/'receipt.json',json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
        stage.rename(DEST)
    print('UNIFIED_DATA_READY',DEST,flush=True)

if __name__=='__main__':main()
