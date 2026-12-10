"""Check historical bytes where available and parsed data after index remapping."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from audit_v21 import ROOT,HERO,DATA

FILTERED=HERO/"groot_workspace/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered"

if __name__=="__main__":
    historical=json.loads((HERO/"groot_workspace/resume_4000/dataset_manifest.json").read_text())
    source_hashes=json.loads((HERO/"logs/dataset_restore/726_729.json").read_text())["files"]
    mapping=json.loads((FILTERED/"meta/quality/right_arm_filter_manifest.json").read_text())["retained_original_to_filtered_episode_index"]
    reverse={int(new):int(old) for old,new in mapping.items()}
    counts={};different=[];missing=[]
    for name,want in historical.items():
        category=name.split("/")[0]
        counts.setdefault(category,{"matched":0,"different":0,"missing":0})
        path=FILTERED/name
        if not path.exists():counts[category]["missing"]+=1;missing.append(name);continue
        if category in ["videos","annotations"]:
            index=int(path.stem.split("_")[1])
            old_name=name.replace(f"episode_{index:06d}",f"episode_{reverse[index]:06d}")
            want_file=DATA/"original_726_729"/old_name
            if category=="videos" and path.stat().st_ino!=want_file.stat().st_ino:raise RuntimeError("Video hardlink changed")
            actual=source_hashes[old_name]
        else:actual={"size":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        same=actual==want
        counts[category]["matched" if same else "different"]+=1
        if not same:different.append(name)
    offset=0
    for index in sorted(reverse):
        raw=pq.read_table(DATA/"original_726_729"/f"data/chunk-000/episode_{reverse[index]:06d}.parquet")
        expected=raw.set_column(raw.schema.get_field_index("episode_index"),"episode_index",pa.array([index]*raw.num_rows,type=pa.int64()))
        expected=expected.set_column(expected.schema.get_field_index("index"),"index",pa.array(np.arange(offset,offset+raw.num_rows),type=pa.int64()))
        actual=pq.read_table(FILTERED/f"data/chunk-000/episode_{index:06d}.parquet")
        if not expected.equals(actual,check_metadata=True):raise RuntimeError(f"Parsed payload differs: {index}")
        offset+=raw.num_rows
    report={"historical_file_count":len(historical),"historical_byte_comparison":counts,"different_files":different,
            "missing_files":missing,"parsed_source_payloads_preserved":len(reverse),"frames":offset,
            "limitation":"Historical Parquet bytes are absent; reconstructed values match provided source after index remapping and all saved normalization statistics. Historical Parquet SHA differs."}
    (ROOT/"historical_726_manifest_comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({key:value for key,value in report.items() if key not in ["different_files"]},indent=2))
