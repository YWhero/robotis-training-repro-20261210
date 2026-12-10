from pathlib import Path
from collections import Counter
import ast,json
import pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
node=next(n for n in ast.parse((ROOT/'tools/prepare_dataset.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='build_sub_tasks');ns={'pd':pd};exec(compile(ast.Module(body=[node],type_ignores=[]),'tools/prepare_dataset.py','exec'),ns)
report={'method':'Current prepare_dataset.build_sub_tasks applied to shared source Parquet; 16-frame chunks; structural eligibility, not actual sampled history','datasets':{}}
for n in ['932','934']:
 p=P/f'task{n}_meta';sub=pd.read_parquet(p/'meta/subtasks.parquet');print(n,'subtasks',sub.to_dict('records'),flush=True);mapping=dict(zip(sub.subtask_index,sub.subtask));episodes=[json.loads(x) for x in (p/'episodes.jsonl').read_text().splitlines()];trans=Counter();candidates=Counter();details=[];valid=0
 for ep in episodes:
  df=pd.read_parquet(p/f'data/chunk-000/episode_{ep["episode_index"]:06d}.parquet');segs=ns['build_sub_tasks'](df,mapping);L=len(df);assert L==ep['length'];valid+=max(0,L-15)
  bs=[]
  for a,b in zip(segs,segs[1:]):
   boundary=b['start'];key=a['text']+' -> '+b['text'];trans[key]+=1
   anchors=[t for t in range(max(a['start'],boundary-15),boundary) if t+15<L];candidates[key]+=len(anchors);bs.append({'boundary':boundary,'transition':key,'crossing_anchors':anchors,'overlap_anchors':list(range(max(a['start'],boundary-8),boundary))})
  details.append({'episode':ep['episode_index'],'frames':L,'sub_tasks':segs,'boundaries':bs})
 report['datasets'][n]={'episodes':len(episodes),'valid_chunk_starts':valid,'transition_counts':dict(trans),'crossing_chunk_candidates':dict(candidates),'episode_details':details}
 print(n,{k:v for k,v in report['datasets'][n].items() if k!='episode_details'},flush=True)
(P/'source_boundary_analysis.json').write_text(json.dumps(report,indent=2))
