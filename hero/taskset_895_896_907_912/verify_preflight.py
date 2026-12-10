"""Regression: exact save/resume path, optimizer state and real-camera action shape."""
import ast,json,sys,shutil
from pathlib import Path
import numpy as np
import torch
from common import HERO,CODE,DATA,write
from checkpoint import validate
sys.path.insert(0,str(HERO/'holder_adaptation'))
from extensions import install_local_assets

def main():
 root=CODE/'preflight';smoke=root/'smoke'
 validate(smoke/'checkpoint-2',step=2);validate(smoke/'checkpoint-3',step=3)
 complete=json.loads((smoke/'training_complete.json').read_text());assert complete['steps']==3
 recipe=json.loads((smoke/'recipe.json').read_text());assert recipe['resume_from_global_step']==2
 state=torch.load(smoke/'checkpoint-3/optimizer.pt',map_location='cpu',weights_only=True)
 steps={int(v['step']) for v in state['state'].values() if 'step' in v};assert steps=={3};del state
 tree=ast.parse((CODE/'train.py').read_text());saves=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_save_checkpoint']
 assert len(saves)==1 and not any(isinstance(n,ast.Name) and n.id=='args' for n in ast.walk(saves[0]))
 install_local_assets()
 from gr00t.policy.gr00t_policy import Gr00tPolicy
 from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
 from gr00t.data.embodiment_tags import EmbodimentTag
 policy=Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT,str(smoke/'checkpoint-3'),device='cuda',strict=True)
 cfg=policy.get_modality_config();assert cfg['action'].delta_indices==list(range(24))
 assert cfg['video'].modality_keys==['cam_left_head','cam_left_wrist','cam_right_wrist']
 assert policy.model.config.action_horizon==policy.processor.max_action_horizon==24
 loader=LeRobotEpisodeLoader(DATA/'validation',cfg,video_backend='torchcodec',video_backend_kwargs={'num_ffmpeg_threads':1})
 ep=loader[0];step=len(ep)//2
 obs={'video':{k:np.asarray(ep[f'video.{k}'].iloc[step],dtype=np.uint8)[None,None] for k in cfg['video'].modality_keys},
      'state':{'arm_right':np.asarray(ep['state.arm_right'].iloc[step],dtype=np.float32)[None,None]},
      'language':{'task':[[ep['language.task'].iloc[step]]]}}
 act,_=policy.get_action(obs);assert list(act)==['arm_right'] and act['arm_right'].shape==(1,24,8) and np.isfinite(act['arm_right']).all()
 write(root/'verified.json',{'status':'pass','save_steps':[2,3],'optimizer_step_after_resume':3,'saved_model_horizon':24,'inference_shape':list(act['arm_right'].shape),'all_actions_finite':True,'checkpoint_save_closure_has_no_args_reference':True,'peak_inference_reserved_gib':torch.cuda.max_memory_reserved()/2**30})
 print('PREFLIGHT_SAVE_RESUME_INFERENCE_PASS',flush=True)
if __name__=='__main__':main()
