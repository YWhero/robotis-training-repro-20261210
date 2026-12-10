"""Audit both original v2.1 merges without editing them or using GPU resources."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
HERO = ROOT.parents[1]
DATA = HERO / "data/paper_towel_v21"

def audit(key):
    root = DATA / f"original_{key}"
    info = json.loads((root/"meta/info.json").read_text())
    merge = json.loads((root/"merge_info.json").read_text())
    episodes = [json.loads(line) for line in (root/"meta/episodes.jsonl").read_text().splitlines()]
    labels = merge["source_datasets"]
    segment, previous, offset = 0, None, 0
    records, errors, instructions, task_indices, subtask_indices = [], [], Counter(), set(), set()
    arrays = {"action":[], "observation.state":[]}
    missing_videos = 0
    for episode in episodes:
        index = int(episode["episode_index"])
        source_index = int(episode.get("source_episode_index",index))
        if previous is not None and source_index <= previous:
            segment += 1
        if segment >= len(labels):
            raise ValueError("Source segments do not match merge provenance")
        previous = source_index
        table = pq.read_table(root/info["data_path"].format(episode_chunk=index//info["chunks_size"],episode_index=index))
        values = {name:np.asarray(table[name].to_pylist(),dtype=np.float64) for name in arrays}
        n = table.num_rows
        for name,array in values.items():
            if array.shape != (n,22) or not np.isfinite(array).all(): errors.append([index,name,"invalid numeric values"])
            arrays[name].append(array)
        if n != episode["length"]:errors.append([index,"metadata length mismatch"])
        if not np.all(np.asarray(table["episode_index"])==index):errors.append([index,"episode index mismatch"])
        if not np.array_equal(np.asarray(table["index"]),np.arange(offset,offset+n)):errors.append([index,"global index mismatch"])
        times=np.asarray(table["timestamp"])
        if len(times)>1 and not np.allclose(np.diff(times),1/info["fps"],atol=1e-5):errors.append([index,"timestamp interval mismatch"])
        task_indices.update(table["task_index"].to_pylist())
        if "subtask_index" in table.column_names:subtask_indices.update(table["subtask_index"].to_pylist())
        annotation=json.loads((root/f"annotations/chunk-{index//info['chunks_size']:03d}/episode_{index:06d}.json").read_text())
        spans=annotation["sub_task_annotation"]
        for span in spans:
            instructions[span["sub_task_instruction"]]+=1
            start,end=span["frame_duration"]
            if not 0 <= start < end <= n:errors.append([index,"invalid subtask bounds",start,end,n])
        if not spans:errors.append([index,"no instruction"])
        for cam in ["cam_left_head","cam_left_wrist","cam_right_head","cam_right_wrist"]:
            path=root/info["video_path"].format(episode_chunk=index//info["chunks_size"],episode_index=index,video_key="observation.images.rgb."+cam)
            missing_videos += not path.is_file()
        a,s=values["action"],values["observation.state"]
        gripper=a[:,15]
        high=np.flatnonzero(gripper>0.5)
        low=np.flatnonzero((gripper<0.1)&(np.arange(n)>(int(high[0]) if len(high) else n)))
        release=int(low[0]) if len(low) else None
        record={"dataset":key,"episode":index,"source_task":labels[segment],"source_episode":source_index,
                "frames":n,"duration_s":n/info["fps"],"initial_action":a[0,:16].tolist(),
                "initial_state":s[0,:16].tolist(),"gripper_range":float(np.ptp(gripper)),
                "low_gripper_frame":release,"low_gripper_fraction":release/n if release is not None else None,
                "release_action":a[release,:16].tolist() if release is not None else None,
                "release_state":s[release,:16].tolist() if release is not None else None,
                "skill_spans":[{"description":span["skill_description"],"frames":span["frame_duration"]} for span in annotation.get("skill_annotation",[])],
                "subtask_spans":len(spans),"video_path":info["video_path"].format(episode_chunk=index//info["chunks_size"],episode_index=index,video_key="observation.images.rgb.cam_left_head")}
        records.append(record)
        offset += n
    summary={"episodes":len(episodes),"frames":offset,"fps":info["fps"],"version":info["codebase_version"],
             "source_counts":dict(Counter(row["source_task"] for row in records)),"instructions":dict(instructions),
             "subtask_span_count_distribution":dict(Counter(row["subtask_spans"] for row in records)),
             "task_indices":sorted(task_indices),"subtask_indices":sorted(subtask_indices),"errors":errors,
             "missing_videos":missing_videos,"episodes_without_low_gripper_transition":sum(row["low_gripper_frame"] is None for row in records),
             "features":info["features"],"array_summaries":{}}
    for name,parts in arrays.items():
        joined=np.concatenate(parts)
        summary["array_summaries"][name]={"min":joined.min(axis=0).tolist(),"max":joined.max(axis=0).tolist(),
                                               "mean":joined.mean(axis=0).tolist(),"std":joined.std(axis=0).tolist(),
                                               "q01":np.quantile(joined,.01,axis=0).tolist(),"q99":np.quantile(joined,.99,axis=0).tolist()}
    starts=np.array([row["initial_state"] for row in records])
    summary["initial_state_peak_to_peak"]=np.ptp(starts,axis=0).tolist()
    report={"root":str(root),"summary":summary,"episodes":records}
    (ROOT/f"audit_{key}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in ["features","array_summaries"]},indent=2),flush=True)
    return report

if __name__ == "__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    for key in ["726_729","730_732_733"]:
        print(key,flush=True)
        audit(key)
