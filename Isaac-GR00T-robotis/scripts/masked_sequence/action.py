"""Frozen VLM TTG/action training with one validated best full checkpoint."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO, WORK, DATA, BASE, write, digest, power2

args_parser=argparse.ArgumentParser()
args_parser.add_argument('--run',type=Path,required=True)
args_parser.add_argument('--batch',type=power2,default=128)
args_parser.add_argument('--steps',type=int,default=200000)
args_parser.add_argument('--base',type=Path,default=BASE)
args_parser.add_argument('--vlm',type=Path)
args_parser.add_argument('--latent-mode', action='store_true')
args_parser.add_argument('--attention-grounding', action='store_true')
args_parser.add_argument('--hand-points',type=Path,help='Directory with frame-aligned train and validation NPZ files')
args_parser.add_argument('--hand-margin-px',type=float,default=16)
args_parser.add_argument('--mi-weight', type=float, default=0.01)
args_parser.add_argument('--probe',action='store_true')
args_parser.add_argument('--archive-all',action='store_true',help='Save every interval, verify HF upload, then remove the local checkpoint')
args_parser.add_argument('--archive-milestone-steps',type=int)
args_parser.add_argument('--archive-index-path',default='checkpoint_index.json')
args_parser.add_argument('--save-steps',type=int,default=2000)
args_parser.add_argument('--wandb-project',default='sh5-ttg-mask-three-stage')
args_parser.add_argument('--manifest',type=Path)
args_parser.add_argument('--resume-from',type=Path)
args_parser.add_argument('--eval-steps',type=int,default=2000)
args_parser.add_argument('--keep-best',action='store_true')
args_parser.add_argument('--keep-latest-best',action='store_true',help='Retain local latest and lowest validation loss checkpoints')
args_parser.add_argument('--keep-local-best',action='store_true',help='Save and verify every evaluation checkpoint, retaining only the lowest validation loss locally')
args=args_parser.parse_args()
assert not args.keep_local_best or not (args.keep_latest_best or args.archive_all or args.keep_best)
assert not args.keep_local_best or args.save_steps == args.eval_steps
assert not (args.keep_latest_best and args.archive_all)
assert not args.attention_grounding or args.vlm or args.resume_from
if args.hand_points:
    assert args.attention_grounding and 0 < args.hand_margin_px < 128
    hand_receipt = json.loads((args.hand_points / 'receipt.json').read_text())
    if DATA.resolve() != Path(hand_receipt['data_root']):
        raise ValueError('Hand-point source does not match the selected action data')
assert not args.keep_latest_best or args.save_steps == args.eval_steps
assert args.steps > 0 and args.save_steps > 0 and args.eval_steps > 0
if args.archive_milestone_steps is not None:
    assert args.archive_all and not args.keep_best
    assert args.save_steps == args.eval_steps
    assert args.archive_milestone_steps > 0 and args.archive_milestone_steps % args.save_steps == 0
    assert os.environ.get("HF_CHECKPOINT_VISIBILITY") in ("public", "private")
os.environ.update(TTG_RUN_DIR=str(args.run),TTG_DATA_DIR=str(DATA),TTG_BATCH_SIZE=str(args.batch),TTG_PROBE_STEPS='0',TTG_MAX_STEPS=str(args.steps),TTG_USE_WANDB='0' if args.probe else '1',TTG_WANDB_PROJECT=args.wandb_project)
import train_task905_ttg as old
import torch
from transformers import TrainerCallback
from safetensors.torch import load_file
from gr00t.experiment.trainer import Gr00tTrainer
from checkpoint_integrity import verify_checkpoint
from retention import CRITERION, sync_retention
if args.latent_mode:
    CRITERION = f"action_FM + 0.1 * TTG_Huber + {args.mi_weight} * latent_recovery_NLL"

def support(name, relative):
    root=Path(os.environ.get('TTG_SUPPORT_ROOT', REPO.parent/'hand_intern/sw_tuning/Isaac-GR00T'))
    spec=importlib.util.spec_from_file_location(name,root/relative)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class Heldout:
    def __init__(self):
        self.processor=old.Gr00tN1d7Processor.from_pretrained(args.run/'processor',local_files_only=True)
        self.processor.eval()
        self.features=[]
        mods=self.processor.modality_configs['new_embodiment']
        loader=old.LeRobotEpisodeLoader(
            DATA/'validation',mods,
            grounding_hand_points_file=str(args.hand_points/'validation.npz') if args.hand_points else None,
        )
        for ep in range(len(loader)):
            episode=loader[ep]
            for idx in (0,len(episode)//2,len(episode)-1):
                row=old.extract_step_data(episode,idx,mods,old.EmbodimentTag.NEW_EMBODIMENT,allow_padding=True)
                self.features.append(self.processor([{'type':'step','content':row}]))
    def evaluate(self,model):
        self.sensitivity={}
        mode=model.training; model.eval(); terms=[]; action_terms=[]; ttg_terms=[]; mi_terms=[]
        try:
            with torch.random.fork_rng(devices=[0]),torch.no_grad():
                for start in range(0,len(self.features),2):
                    torch.manual_seed(20261120+start)
                    batch=self.processor.collator(self.features[start:start+2])
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        output=model(**batch)
                        loss=output['loss']
                    assert torch.isfinite(loss).all()
                    terms.append(float(loss))
                    action_terms.append(float(output['action_loss_scalar']))
                    ttg_terms.append(float(output['ttg_loss']))
                    if 'latent_mi_loss' in output: mi_terms.append(float(output['latent_mi_loss']))
                if args.latent_mode:
                    from copy import deepcopy
                    probes = [self.features[0], self.features[3]]
                    if args.hand_points:
                        usable = [f for f in self.features if f['grounding_hand_point'][2] > 0
                                  and max(abs(f['grounding_hand_point'][:2])) <= 1]
                        if len(usable) >= 2:
                            probes = usable[:2]
                    batch=self.processor.collator(probes)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        backbone_inputs,action_inputs=model.prepare_input(batch['inputs'])
                        backbone=model.backbone(backbone_inputs)
                        target=action_inputs.pop('action')
                        mask=action_inputs.action_mask
                        noise=torch.zeros(2,model.config.latent_mode_dim,device=target.device)
                        def predict(features,mode_noise,inputs=action_inputs):
                            torch.manual_seed(905943)
                            return model.action_head.get_action(deepcopy(features),inputs,
                                options={'mode_noise':mode_noise})['action_pred']
                        base=predict(backbone,noise)
                        other_mode=predict(backbone,torch.ones_like(noise))
                        swapped=deepcopy(backbone)
                        for key,value in swapped.items():
                            if key not in ('grounding_xy', 'grounding_valid') and torch.is_tensor(value) and value.shape[0]==2:
                                swapped[key]=value.flip(0)
                        other_vlm=predict(swapped,noise)
                        if args.attention_grounding and backbone.grounding_valid.all():
                            swapped_points = deepcopy(backbone)
                            swapped_points["grounding_xy"] = backbone.grounding_xy.flip(0)
                            other_point = predict(swapped_points, noise)
                        else:
                            other_point = None
                        without_hand = None
                        if args.hand_points and backbone.grounding_valid.any():
                            no_hand = deepcopy(action_inputs)
                            no_hand.pop('grounding_hand_point')
                            without_hand = predict(backbone, noise, no_hand)

                        def mse(a,b):
                            return float(((a.float()-b.float()).square()*mask).sum()/mask.sum())
                        self.sensitivity={'validation/rollout_action_mse':mse(base,target),
                            'validation/vlm_swap_action_rms':mse(base,other_vlm)**0.5,
                            'validation/mode_change_action_rms':mse(base,other_mode)**0.5}
                        if other_point is not None:
                            self.sensitivity["validation/point_swap_action_rms"] = mse(base, other_point)**0.5
                        if without_hand is not None:
                            self.sensitivity['validation/hand_removal_action_rms'] = mse(base,without_hand)**0.5
        finally:
            model.train(mode)
        self.last_metrics={'validation/action_loss':sum(action_terms)/len(action_terms),'validation/ttg_loss':sum(ttg_terms)/len(ttg_terms)}
        self.last_metrics.update(self.sensitivity)
        if mi_terms: self.last_metrics['validation/latent_mi_loss']=sum(mi_terms)/len(mi_terms)
        return sum(terms)/len(terms)

class Monitor(TrainerCallback):
    def __init__(self,trainer):
        self.trainer=trainer; self.best=float('inf'); self.pending=None
        self.best_saved=float('inf'); self.archive_seconds=0.0
    def on_train_begin(self,args_hf,state,control,model,**kw):
        assert not any(p.requires_grad for p in model.backbone.parameters())
        self.initial=digest(model.backbone)
        self.start_step=state.global_step
        state.save_steps=args.save_steps
        if args.resume_from:
            prior=json.loads((args.run/'freeze.json').read_text())
            assert self.initial==prior['vlm_sha256'], 'Resumed VLM differs from the frozen source'
            best=json.loads((args.run/'best.json').read_text())
            self.best=self.best_saved=best['validation_loss']
            steps=[int(v['step']) for v in self.trainer.optimizer.state.values() if 'step' in v]
            scheduler=self.trainer.lr_scheduler.state_dict()
            assert steps and min(steps)==max(steps)==state.global_step
            assert scheduler['last_epoch']==state.global_step
            for parameter,slot in self.trainer.optimizer.state.items():
                for key in ('exp_avg','exp_avg_sq'):
                    assert slot[key].shape==parameter.shape, f'Optimizer moment shape mismatch: {key}'
            write(args.run/'resume_verified.json',dict(step=state.global_step,optimizer_step_min=min(steps),optimizer_step_max=max(steps),optimizer_moment_shapes_verified=True,scheduler_last_epoch=scheduler['last_epoch'],learning_rate=self.trainer.optimizer.param_groups[0]['lr'],vlm_sha256=self.initial,save_steps=args.save_steps,eval_steps=args.eval_steps,best_step=best['step'],best_criterion=CRITERION))
        parameter_names={id(p):n for n,p in model.named_parameters()}
        for group in self.trainer.optimizer.param_groups:
            names=[parameter_names[id(p)] for p in group['params']]
            assert group.get('param_names',names)==names, 'Optimizer parameter names differ'
            group['param_names']=names
        self.validation=Heldout()
        self.started=time.monotonic()
        self.initial_action=next(p for p in model.action_head.model.parameters() if p.requires_grad).detach().cpu().clone()
        write(args.run/'freeze.json',dict(vlm_sha256=self.initial,frozen=True,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),trainable_groups=sorted({n.split('.')[0] for n,p in model.named_parameters() if p.requires_grad})))
        initial_loss=self.validation.evaluate(model)
        self.trainer.log({'validation/loss':initial_loss,**self.validation.last_metrics})
        torch.cuda.reset_peak_memory_stats()
    def on_pre_optimizer_step(self,args_hf,state,control,model,**kw):
        if state.global_step < self.start_step+4:
            evidence={}
            groups = ["ttg_", "tactile_encoder", "action_head.model"]
            if args.latent_mode:
                groups.extend(("mode_encoder", "mode_recovery"))
            if args.attention_grounding:
                groups.append("grounding_encoder")
            for group in groups:
                grads=[p.grad.detach().float().norm() for n,p in model.named_parameters() if group in n and p.grad is not None]
                assert grads, f'Disconnected {group}'
                norm=torch.stack(grads).norm()
                assert torch.isfinite(norm) and norm>0, f'Invalid {group} gradients'
                evidence[group]=float(norm)
            if args.hand_points and state.global_step >= self.start_step + 2:
                relative = model.action_head.grounding_encoder.relative_layer.weight.grad
                assert relative is not None, 'Disconnected relative-position inputs'
                norm = relative.detach().float().norm()
                assert torch.isfinite(norm) and norm > 0, 'Invalid relative-position gradients'
                evidence['grounding_relative'] = float(norm)
            write(args.run/'gradient_verification.json',dict(step=state.global_step,**evidence))
    def on_step_end(self,args_hf,state,control,model,**kw):
        step=state.global_step
        control.should_save=False
        if step%args.eval_steps==0 or ((args.probe or args.archive_all or args.keep_latest_best) and step==args.steps):
            loss=self.validation.evaluate(model)
            should_log=control.should_log
            self.trainer.log({'validation/loss':loss,**self.validation.last_metrics})
            control.should_log=should_log
            improved=loss<self.best
            if improved:
                self.best=loss; self.pending=loss; control.should_save=True
            if args.archive_all:
                self.pending=loss
                control.should_save=step%args.save_steps==0 or step==args.steps or (args.keep_best and improved)
            if args.keep_latest_best or args.keep_local_best:
                self.pending=loss
                control.should_save=True
            if args.keep_best or args.keep_latest_best or args.keep_local_best or args.archive_milestone_steps:
                write(args.run/'validation'/f'step_{step:06d}.json',dict(step=step,composite_loss=loss,criterion=CRITERION,improved=improved,**self.validation.last_metrics))
            if control.should_save and shutil.disk_usage(args.run).free < 28*2**30:
                raise RuntimeError('Need 28 GiB free to save a complete resumable checkpoint')
        if step%10==0 or step==args.steps:
            elapsed=time.monotonic()-self.started
            eta=elapsed/max(step-self.start_step,1)*(args.steps-step)
            write(args.run/'progress.json',dict(step=step,target_steps=args.steps,batch=args.batch,best_validation_loss=self.best,save_steps=args.save_steps,eval_steps=args.eval_steps,keep_best=args.keep_best or args.keep_local_best,resumed_from_step=self.start_step,elapsed_seconds=elapsed,eta_seconds=eta,archive_seconds=self.archive_seconds,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,free_gib=torch.cuda.mem_get_info()[0]/2**30))
            if args.archive_all:
                print(f'[progress] step={step}/{args.steps} ETA={eta/3600:.2f}h elapsed={elapsed/3600:.2f}h archive={self.archive_seconds/60:.1f}min',flush=True)
        if step==args.steps:
            assert digest(model.backbone)==self.initial, 'Frozen VLM changed'
            now=next(p for p in model.action_head.model.parameters() if p.requires_grad).detach().cpu()
            assert not torch.equal(now,self.initial_action),'Action weights did not update'
            write(args.run/'freeze_verified.json',dict(step=step,vlm_sha256=self.initial,frozen_unchanged=True,action_changed=True))
    def on_save(self,args_hf,state,control,**kw):
        # This callback is moved after CheckpointFormatCallback at initialization.
        target=args.run/f'checkpoint-{state.global_step}'
        if args.archive_all:
            assert digest(self.trainer.model.backbone)==self.initial, 'Frozen VLM changed before save'
        receipt=verify_checkpoint(target,state.global_step)
        receipt['validation_loss']=self.pending
        write(target/'complete.json',receipt)
        if args.archive_all:
            archive=support('ttg_checkpoint_archive','gr00t/experiment/checkpoint_archive.py')
            started=time.monotonic()
            write(args.run/'archive_status.json',dict(state='uploading',step=state.global_step))
            api=archive.archive_api()
            if args.archive_milestone_steps:
                from archive_index import archive_visibility, publish_checkpoint_index

                repo = os.environ["HF_CHECKPOINT_REPO"]
                visibility = os.environ["HF_CHECKPOINT_VISIBILITY"]
                archive_visibility(api, repo, visibility)
                archive.archive_checkpoints(args.run, state.global_step, api=api, repo=repo)
                verified = json.loads(
                    (args.run / "hf_archive" / f"checkpoint-{state.global_step}.json").read_text()
                )
                verified.update(step=state.global_step, validation_loss=self.pending)
                index, index_revision = publish_checkpoint_index(
                    archive, api, repo, args.run, verified, args.archive_milestone_steps,
                    CRITERION, visibility,
                    remote_index_path=args.archive_index_path,
                )
                result = archive.cleanup_completed_run(
                    args.run, state.global_step, remove_checkpoint=True, api=api, repo=repo
                )
                result["index_revision"] = index_revision
                result["milestones"] = sorted(map(int, index["milestones"]))
            else:
                archive.archive_checkpoints(args.run,state.global_step,api=api)
                result=archive.cleanup_completed_run(args.run,state.global_step,remove_checkpoint=True,api=api)
            self.archive_seconds+=time.monotonic()-started
            receipt.update(repo_id=result['repo_id'],revision=result['revision'],path_in_repo=f'{args.run.name}/{target.name}',local_removed=True)
            receipt.pop('path')
            write(args.run/'latest_checkpoint.json',receipt)
            if self.pending<self.best_saved:
                self.best_saved=self.pending
                write(args.run/'best.json',receipt)
            if args.keep_best:
                retained=sync_retention(args.run,args.save_steps,archive,api=api)
                import wandb
                if wandb.run is not None:
                    wandb.run.summary.update(dict(best_step=retained['best']['step'],best_composite_loss=retained['best']['validation_loss'],best_checkpoint=retained['best']['path_in_repo']))
            write(args.run/'archive_status.json',dict(state='verified_and_removed',step=state.global_step,**result))
            return
        if args.keep_latest_best:
            from local_retention import retain_latest_best
            retain_latest_best(args.run,target,receipt)
            return
        if args.keep_local_best and (args.run/'best.json').exists():
            saved = json.loads((args.run/'best.json').read_text())
            if saved['validation_loss'] <= receipt['validation_loss']:
                retained = args.run / f"checkpoint-{saved['step']}"
                assert (retained/'complete.json').is_file()
                if target != retained:
                    shutil.rmtree(target)
                return
        write(args.run/'best.json',receipt)
        for old_ckpt in args.run.glob('checkpoint-*'):
            if old_ckpt!=target and (old_ckpt/'complete.json').is_file():
                shutil.rmtree(old_ckpt)

class Trainer(Gr00tTrainer):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        global TRAINER
        TRAINER=self
        import wandb
        if wandb.run is not None:
            wandb.config.update({'method':'latent-conditioned-flow-matching' if args.latent_mode else 'ttg',
                'loss_formula':CRITERION,'latent_dim':32,'latent_std':0.25,
                'latent_mi_weight':args.mi_weight,'frozen_vlm':True,
                'attention_grounding': args.attention_grounding,
                'hand_relative_margin_px':args.hand_margin_px if args.hand_points else None,
                'checkpoint_policy':{'eval_steps':args.eval_steps,'keep_best':1,'keep_latest':int(args.keep_latest_best or args.archive_milestone_steps is not None),'criterion':CRITERION},
                'mi_note':'Fixed-variance Gaussian latent-recovery NLL on masked one-step endpoint; auxiliary surrogate, not measured mutual information'},allow_val_change=True)
            write(args.run/"wandb.json",dict(id=wandb.run.id,url=wandb.run.url))
            if args.keep_best:
                wandb.config.update({'checkpoint_policy':dict(save_steps=args.save_steps,eval_steps=args.eval_steps,keep_best=1,criterion=CRITERION)},allow_val_change=True)
                if (args.run/'best.json').exists():
                    best=json.loads((args.run/'best.json').read_text())
                    wandb.run.summary.update(dict(best_step=best['step'],best_composite_loss=best['validation_loss'],best_checkpoint=best['path_in_repo']))
        if args.vlm and not args.resume_from:
            from safetensors import safe_open
            with safe_open(args.vlm,framework='pt') as f:
                prefixed=all(k.startswith('backbone.') for k in f.keys())
            if prefixed:
                overlay=support('ttg_vision_overlay','gr00t/model/modules/vision_overlay.py')
                count=overlay.load_vlm_overlay(self.model.backbone,args.vlm)
            else:
                weights=load_file(str(args.vlm),device='cpu')
                self.model.backbone.load_state_dict(weights,strict=True)
                count=len(weights)
            write(args.run/'vlm_load.json',dict(path=str(args.vlm),tensors=count,strict=True,prefixed=prefixed))
        self.model.backbone.requires_grad_(False)
        self.monitor=Monitor(self)
    def train(self,resume_from_checkpoint=None,**kw):
        return super().train(resume_from_checkpoint=str(args.resume_from) if args.resume_from else resume_from_checkpoint,**kw)
    def _load_rng_state(self,checkpoint):
        super()._load_rng_state(checkpoint)
        if args.resume_from:
            write(args.run/'resume_rng_loaded.json',dict(step=self.state.global_step,checkpoint=str(checkpoint),restored=True))
    def add_callback(self,callback):
        super().add_callback(callback)
        if type(callback).__name__=='CheckpointFormatCallback':
            super().add_callback(self.monitor)
    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        loss,out=super().compute_loss(model,inputs,True,num_items_in_batch)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        self.loss_parts={k:float(out[k].detach()) for k in ('ttg_loss','action_loss_scalar','ttg_mae_frames','latent_mi_loss','mode_variance') if k in out}
        return (loss,out) if return_outputs else loss
    def log(self,logs,*a,**kw):
        if hasattr(self,'monitor') and hasattr(self.monitor,'started'):
            logs={**logs,'eta_hours':(time.monotonic()-self.monitor.started)/max(self.state.global_step-self.monitor.start_step,1)*(args.steps-self.state.global_step)/3600}
        return super().log({**logs,**getattr(self,'loss_parts',{})},*a,**kw)
    def create_optimizer(self):
        if args.attention_grounding:
            # Base and resume load optional modules in different registration orders.
            modules = self.model.action_head._modules
            for name in ("tactile_encoder", "ttg_decoder", "mode_encoder", "mode_recovery", "grounding_encoder"):
                if name in modules:
                    modules[name] = modules.pop(name)
        elif args.resume_from:
            # Fresh base loading attaches touch and TTG after all pretrained
            # modules. Checkpoint construction registers them earlier instead.
            # Match the original parameter traversal before restoring Adam slots.
            modules=self.model.action_head._modules
            for name in ('tactile_encoder','ttg_decoder'):
                modules[name]=modules.pop(name)
        result=super().create_optimizer()
        for group in self.optimizer.param_groups: group['foreach']=False
        self.optimizer.defaults['foreach']=False
        return result
    def save_model(self,output_dir=None,_internal_call=False):
        if output_dir is None and not _internal_call:
            assert (args.run/'best.json').is_file()
            return
        return super().save_model(output_dir,_internal_call)

if __name__=='__main__':
    if args.resume_from:
        saved_step=json.loads((args.resume_from/'trainer_state.json').read_text())['global_step']
        verify_checkpoint(args.resume_from,saved_step)
        assert 0<saved_step<args.steps and args.run.is_dir()
    else:
        if args.run.exists(): raise FileExistsError(args.run)
        args.run.mkdir(parents=True)
    if args.archive_all:
        if args.manifest is None: raise ValueError('--archive-all requires --manifest')
        shutil.copy2(args.manifest,args.run/'run_manifest.json')
    if args.archive_milestone_steps:
        from archive_index import archive_visibility

        archive = support("ttg_checkpoint_archive", "gr00t/experiment/checkpoint_archive.py")
        archive_visibility(
            archive.archive_api(), os.environ["HF_CHECKPOINT_REPO"],
            os.environ["HF_CHECKPOINT_VISIBILITY"],
        )
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing
    original=processing.build_processor
    processing.build_processor=lambda name,kwargs: original(str(old.COSMOS) if name=='nvidia/Cosmos-Reason2-2B' else name,kwargs)
    cfg=old.config(True)
    cfg.model.use_latent_mode=args.latent_mode
    cfg.model.latent_mi_weight=args.mi_weight
    cfg.model.attention_grounding_layer = 15 if args.attention_grounding else None
    if args.hand_points:
        cfg.data.grounding_hand_points_file = str((args.hand_points/'train.npz').resolve())
        cfg.model.attention_grounding_hand_margin = args.hand_margin_px / 128
        video = cfg.data.modality_configs['new_embodiment']['video']
        if video.delta_indices != [0] or video.modality_keys != ['cam_left_head']:
            raise ValueError('Hand points require one current cam_left_head RGB frame')
    cfg.training.start_from_checkpoint=str(args.resume_from or args.base)
    cfg.training.save_steps=args.save_steps
    cfg.training.save_total_limit=100000
    cfg.training.warmup_ratio=min(0.05,1000/args.steps)
    cfg.training.logging_steps=10 if not args.probe else 1
    old.experiment.Gr00tTrainer=Trainer
    try:
        old.experiment.run(cfg)
        write(args.run/'completion.json',dict(state='completed',step=TRAINER.state.global_step,best=json.loads((args.run/'best.json').read_text())))
    except BaseException as exc:
        oom=isinstance(exc,torch.cuda.OutOfMemoryError) or 'cuda out of memory' in str(exc).lower()
        write(args.run/'failure.json',dict(kind='cuda_oom' if oom else type(exc).__name__,message=str(exc)))
        raise SystemExit(42) if oom else exc
