"""Apply the user's subtask/right-state contract before any training has started."""
import json
from pathlib import Path
import shutil
import numpy as np
import pyarrow.parquet as pq
from prepare import OUT,SOURCES,subtask_spans,write,rows


def main():
    receipt=json.loads((OUT/"receipt.json").read_text())
    summary={}
    for split in ["train","validation"]:
        root=OUT/split;meta=root/"meta"
        info=json.loads((meta/"info.json").read_text())
        mapping={r["episode_index"]:r for r in receipt["splits"][split]["episode_map"]}
        episodes=rows(meta/"episodes.jsonl")
        counts={}
        for episode in episodes:
            idx=episode["episode_index"]
            table=pq.read_table(root/info["data_path"].format(episode_chunk=idx//info['chunks_size'],episode_index=idx))
            source=SOURCES[mapping[idx]['task']]
            episode['sub_tasks']=subtask_spans(table,source)
            for span in episode['sub_tasks']:
                key=str(span['subtask_index']);counts[key]=counts.get(key,0)+span['end']-span['start']
        (meta/"episodes.jsonl").write_text(''.join(json.dumps(e)+"\n" for e in episodes))
        contract=json.loads((meta/'modality.json').read_text())
        contract['state']={'arm_right':contract['state']['arm_right']}
        contract['annotation']={'human.subtask_instruction':{'original_key':'subtask_index'}}
        write(meta/'modality.json',contract)
        shutil.copy2(SOURCES['784']/'meta/subtasks.parquet',meta/'subtasks.parquet')
        summary[split]={'episodes':len(episodes),'subtask_frame_counts':counts}
    receipt.update(language='source subtask instructions through native language.sub_task and episode sub_tasks spans',
        state_dim=8,left_arm='excluded from state and action; three camera inputs retained; fixed physical pose required')
    write(OUT/'receipt.json',receipt)
    write(OUT/'subtask_contract_validation.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
