"""Replay the checked-in functions with the checkpoint's saved modality config.
Synthetic boundaries establish code behavior; they do not prove historical sample membership.
"""
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,json,random,urllib.request

P=Path(__file__).resolve().parent;ROOT=P.parents[1]
repo='RobotisSW/refilling_bottles_tuned_30k';rev='77246e52d0f978f60b852cc8348e784c0e06f4fb'
for name in ['conf.yaml','config.yaml']:
 with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/experiment_cfg/{name}',timeout=30) as r:(P/name).write_bytes(r.read())
import yaml
cfg=yaml.safe_load((P/'config.yaml').read_text());mc=cfg['data']['modality_configs']['new_embodiment'];delta=mc['action']['delta_indices'];H=max(delta)-min(delta)+1
source=ROOT/'Isaac-GR00T/gr00t/data/dataset/lerobot_episode_loader.py';src=source.read_text();tree=ast.parse(src);node=next(n for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='LeRobotEpisodeLoader' for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='create_language_from_meta')
ns={'random':random};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
loader=SimpleNamespace(modality_configs={'action':SimpleNamespace(delta_indices=delta)})
ep={'sub_tasks':[{'start':0,'end':100,'text':'INSERT'},{'start':100,'end':200,'text':'GRASP_NEXT'}]}
seen={i:set() for i in range(85,102)}
for seed in range(100):
 random.seed(seed);out=ns['create_language_from_meta'](loader,ep,200,'sub_task')
 for i in seen:seen[i].add(out[i])
step_source=ROOT/'Isaac-GR00T/gr00t/data/dataset/sharded_single_step_dataset.py';step_ast=ast.parse(step_source.read_text());fn=next(n for n in step_ast.body if isinstance(n,ast.FunctionDef) and n.name=='extract_step_data')
rows=[]
for i in seen:
 actions=list(range(i,i+H));labels=sorted(seen[i]);row={'start_frame':i,'possible_instructions_observed_100_seeds':labels,'action_frames':actions,'next_subtask_action_frames':[f for f in actions if f>=100],'possible_old_instruction_with_next_actions':'INSERT' in labels and max(actions)>=100};rows.append(row)
# Evaluate the exact action-index expression without importing the ML runtime.
expr=next(n.value for n in ast.walk(fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='indices_to_load' for t in n.targets))
indices=eval(compile(ast.Expression(expr),str(step_source),'eval'),{'step_index':99,'config':SimpleNamespace(delta_indices=delta)})
assert indices==list(range(99,115))
receipt={'model_repo':repo,'model_revision':rev,'training_experiment':cfg['training']['experiment_name'],'dataset_paths':cfg['data']['datasets'][0]['dataset_paths'],'language_key':mc['language']['modality_keys'],'action_offsets':delta,'action_sample_length':H,'model_action_horizon':cfg['model']['action_horizon'],'language_overlap_frames':H//2,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'step_source_sha256':hashlib.sha256(step_source.read_bytes()).hexdigest(),'synthetic_boundary_frame':100,'boundary_crossing_anchor_count_in_synthetic_example':sum(x['possible_old_instruction_with_next_actions'] for x in rows),'exact_extract_step_data_replay':{'language_at_frame_99':'INSERT is possible','action_frames':indices},'rows':rows,'historical_training_source_verified':False,'historical_training_dataset_available':False,'limitation':'Saved checkpoint selects this loader branch. Historical source snapshot and original merged dataset are absent; actual historical membership and contamination counts cannot be certified.'}
(P/'audit.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k!='rows'},indent=2))
