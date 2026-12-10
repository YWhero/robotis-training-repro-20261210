"""Resumable GR00T training with fixed held-out validation and bounded retention."""
import argparse
import contextlib
import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import TrainerCallback, TrainingArguments, set_seed

from common import HERO, CODE, DATA, credentials, write
import modality

sys.path.insert(0, str(CODE/"holder_adaptation" if (CODE/"holder_adaptation").exists() else HERO/"holder_adaptation"))
from extensions import configure_images, install_local_assets, optimizer_groups, select_vision_tail, GradientAudit


def validate_resume_transition(old, recipe, resume, transition_path):
    for field in ['effective_batch','micro_batch','action_chunk','action_fps']:
        if old[field]!=recipe[field]:raise ValueError(f'Resume contract mismatch: {field}')
    if old['dataset_receipt_sha256']==recipe['dataset_receipt_sha256']:
        return None
    if not transition_path:raise ValueError('Dataset changed: an explicit verified transition receipt is required')
    transition=json.loads(transition_path.read_text())
    assert transition['old_dataset_receipt_sha256']==old['dataset_receipt_sha256']
    assert transition['new_dataset_receipt_sha256']==recipe['dataset_receipt_sha256']
    assert Path(transition['new_dataset']).resolve()==DATA
    assert transition['checkpoint_step']==json.loads((resume/'trainer_state.json').read_text())['global_step']
    assert transition['old_split_membership_preserved'] is True
    for name,digest in transition['frozen_normalization_sha256'].items():
        assert hashlib.sha256((DATA/'train/meta'/name).read_bytes()).hexdigest()==digest
    assert set(transition['frozen_normalization_sha256'])=={'stats.json','relative_stats.json'}
    return transition


def build_config(args):
    from gr00t.configs.base_config import get_default_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    tag = EmbodimentTag.NEW_EMBODIMENT.value
    cfg = get_default_config().load_dict({"data":{"datasets":[{
        "dataset_paths":[str(DATA/"train")], "embodiment_tag":tag, "mix_ratio":1.}]}})
    m, t = cfg.model, cfg.training
    m.tune_llm = False
    m.tune_top_llm_layers = 0
    m.tune_visual = True
    m.tune_projector = m.tune_diffusion_model = m.tune_vlln = True
    m.load_bf16 = m.backbone_trainable_params_fp32 = True
    m.state_dropout_prob = .2
    m.use_relative_action = True  # Per-arm modality explicitly selects ABSOLUTE joint targets.
    m.image_crop_size = m.image_target_size = None
    m.shortest_image_edge = 256
    m.crop_fraction = .95
    t.start_from_checkpoint = str(args.resume or (HERO / "models/GR00T-N1.7-3B"))
    t.output_dir = str(args.output)
    t.num_gpus = 1
    t.eval_strategy = "no"  # Native sharded factory only supports training. Validation is explicit below.
    t.transformers_local_files_only = True
    cfg.data.seed = 42
    cfg.data.episode_sampling_rate = 1.
    cfg.data.shard_size = 64
    cfg.data.num_shards_per_epoch = 256
    cfg.data.allow_padding = False
    cfg.validate()
    return cfg


def validation_features(processor, limit):
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.types import MessageType
    from gr00t.data.embodiment_tags import EmbodimentTag
    loader = LeRobotEpisodeLoader(DATA/"validation", modality.CONFIG, video_backend="torchcodec")
    processor.eval()
    features, selector = [], []
    primary_episodes=json.loads((DATA/'receipt.json').read_text()).get('validation_primary_episodes',len(loader))
    selected=[]
    for episode,meta in enumerate(loader.episodes_metadata):
        for span in meta['sub_tasks']:
            fractions=[.2,.55,.85] if len(meta['sub_tasks'])==1 else [.5]
            for fraction in fractions:selected.append((episode,span|{'sample_fraction':fraction}))
    if len(selected)>limit:
        selected=[selected[i] for i in np.linspace(0,len(selected)-1,limit).round().astype(int)]
    for episode in sorted({ep for ep,_ in selected}):
        df = loader[episode]
        for span in [span for ep,span in selected if ep==episode]:
            step = min(round(span['start']+(span['end']-span['start']-1)*span['sample_fraction']),len(df)-24)
            content = extract_step_data(df, step, modality.CONFIG, EmbodimentTag.NEW_EMBODIMENT)
            content.text=span['text']
            feature = processor([{"type":MessageType.EPISODE_STEP.value,"content":content}])
            if int(feature["action_mask"].sum()) != 24*8:
                raise ValueError("Expected exactly 24 valid 8D absolute right-arm action targets")
            features.append(feature)
            selector.append({"episode":episode,"step":step,"subtask_index":span['subtask_index'],"instruction":span['text'],
                "validation_group":"primary" if episode<primary_episodes else "recovered_809"})
        del df
    if len(features) > limit:
        indices = np.linspace(0,len(features)-1,limit).round().astype(int)
        features = [features[i] for i in indices]
        selector = [selector[i] for i in indices]
    processor.train()
    return features, selector


def make_trainer_class(processor, validation, output, smoke, selector):
    from gr00t.experiment.trainer import Gr00tTrainer

    class ResumableTrainer(Gr00tTrainer):
        def create_optimizer(self):
            if self.optimizer is None:
                groups = optimizer_groups(self.model, set(self.get_decay_parameter_names(self.model)),
                                          self.args.learning_rate, 1e-5, self.args.weight_decay)
                self.optimizer = torch.optim.AdamW(groups, betas=(.9,.999), eps=1e-8)
                write(output/"optimizer_groups.json", [{k:v for k,v in g.items() if k!="params"} |
                    {"parameters":sum(p.numel() for p in g["params"])} for g in groups])
            return self.optimizer

        def fixed_validation(self):
            """Fixed frames, eval transforms, fixed diffusion noise, restored training RNG."""
            started = time.monotonic()
            py_state, np_state = random.getstate(), np.random.get_state()
            was_training = self.model.training
            self.model.eval()
            losses,primary_losses,recovered_losses = [],[],[]
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
                    torch.manual_seed(314159)
                    torch.cuda.manual_seed_all(314159)
                    random.seed(314159)
                    np.random.seed(314159)
                    phase_losses={}
                    for index,feature in enumerate(validation):
                        inputs = self._prepare_inputs(self.data_collator([feature]))
                        with self.compute_loss_context_manager():
                            loss = self.compute_loss(self.model, inputs)
                        value = float(loss.detach().float())
                        if not math.isfinite(value):
                            raise RuntimeError("Nonfinite held-out loss")
                        losses.append(value)
                        if selector[index].get('validation_group','primary')=='primary':
                            primary_losses.append(value)
                            phase=selector[index]['subtask_index']
                            phase_losses.setdefault(phase,[]).append(value)
                        else:recovered_losses.append(value)
                        del inputs, loss
            finally:
                self.model.train(was_training)
                random.setstate(py_state)
                np.random.set_state(np_state)
            metrics = {"eval_loss":sum(primary_losses)/len(primary_losses), "eval_windows":len(primary_losses),
                       "eval_runtime":time.monotonic()-started}
            if recovered_losses:
                metrics.update(eval_expanded_loss=sum(losses)/len(losses),eval_expanded_windows=len(losses),
                    eval_recovered_809_loss=sum(recovered_losses)/len(recovered_losses),eval_recovered_809_windows=len(recovered_losses))
            metrics.update({f'eval_subtask_{phase}_loss':sum(values)/len(values) for phase,values in phase_losses.items()})
            self.log(metrics)
            record = metrics | {"step":self.state.global_step}
            with (output/"validation_history.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            print("FIXED_VALIDATION",json.dumps(record),flush=True)
            return metrics

        def _save_checkpoint(self, model, trial):
            # Preserve the HF model/optimizer/scheduler/RNG/trainer-state bundle.
            # HF rotation keeps best_model_checkpoint plus latest when limit=2.
            protected=Path(self.state.best_model_checkpoint).resolve() if self.state.best_model_checkpoint else None
            for previous in output.glob('checkpoint-*'):
                if previous.is_dir() and previous.name.split('-')[-1].isdigit() and previous.resolve()!=protected:
                    if not (previous/'complete.json').exists():
                        raise RuntimeError('Inspect incomplete checkpoint before overwriting')
                    shutil.rmtree(previous)
            if shutil.disk_usage(output).free < 28*2**30:
                raise RuntimeError("Checkpoint reserve below 28GiB; previous checkpoints preserved")
            metrics = self.fixed_validation()
            current = metrics["eval_loss"]
            if self.state.best_metric is None or current < self.state.best_metric:
                self.state.best_metric = current
                self.state.best_model_checkpoint = str(output/f"checkpoint-{self.state.global_step}")
                self.state.best_global_step = self.state.global_step
            super()._save_checkpoint(model, trial)
            checkpoint = output/f"checkpoint-{self.state.global_step}"
            processor.save_pretrained(checkpoint)
            shutil.copy2(output/"recipe.json",checkpoint/"recipe.json")
            shutil.copy2(output/'inference_contract.json',checkpoint/'inference_contract.json')
            shutil.copy2(DATA/"receipt.json",checkpoint/"dataset_receipt.json")
            for name in ["optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json"]:
                if not (checkpoint/name).is_file():
                    raise RuntimeError(f"Missing resume component {name}")
            write(checkpoint/"complete.json",{"step":self.state.global_step,"resumable":True})
            write(output/"checkpoint_status.json", {"latest":str(checkpoint),
                "best":self.state.best_model_checkpoint,"best_validation_loss":self.state.best_metric,
                "step":self.state.global_step})

    return ResumableTrainer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--micro-batch",type=int,default=2)
    p.add_argument("--effective-batch",type=int,default=32)
    p.add_argument("--max-steps",type=int,default=50000)
    p.add_argument("--save-steps",type=int,default=1000)
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--resume",type=Path)
    p.add_argument("--dataset-transition",type=Path,help="Explicit validated receipt for changing the dataset during resume")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--smoke-steps",type=int,default=2)
    args=p.parse_args()
    args.output=args.output.resolve()
    if not args.output.is_relative_to(HERO) or args.output==HERO:
        raise ValueError("Output must be inside hero")
    if args.effective_batch % args.micro_batch or min(args.max_steps,args.micro_batch)<1:
        raise ValueError("Invalid batch/steps")
    if args.output.exists() and not args.resume:
        raise ValueError("Choose a new output for a fresh run")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("One assigned GPU/MIG is required")
    if shutil.disk_usage(HERO).free < (8 if args.resume else 56)*2**30:
        raise RuntimeError("Insufficient bounded checkpoint disk reserve")
    if args.resume:
        args.resume=args.resume.resolve()
        if not (args.resume/"optimizer.pt").exists():
            raise ValueError("Resume requires a complete checkpoint")
    if args.smoke:
        args.max_steps=args.smoke_steps
        args.effective_batch=args.micro_batch
        args.save_steps=args.max_steps
    args.output.mkdir(parents=True,exist_ok=bool(args.resume))
    output=args.output
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    import torchcodec.decoders as decoders
    original_decoder=decoders.VideoDecoder
    def bounded_decoder(*a,**kw):
        kw["num_ffmpeg_threads"]=1
        return original_decoder(*a,**kw)
    decoders.VideoDecoder=bounded_decoder
    set_seed(42)
    install_local_assets()
    recipe={"sources":[762,773,821,822,824],"dataset":str(DATA),"max_steps":args.max_steps,
        "micro_batch":args.micro_batch,"effective_batch":args.effective_batch,
        "gradient_accumulation_steps":args.effective_batch//args.micro_batch,
        "action_chunk":24,"action_fps":15,"chunk_duration_seconds":1.6,
        "state_dim":8,"action_dim":8,"action_representation":"absolute right arm joints7+gripper",
        "ordered_cameras":modality.CONFIG["video"].modality_keys,"language":"native subtask-conditioned instructions",
        "left_arm":"fixed physically, omitted from both state and action",
        "vision_tail_blocks":[20,21,22,23],"main_visual_merger_trainable":True,"llm_trainable":False,
        "action_lr":1e-4,"vision_lr":1e-5,"scheduler":"cosine","warmup_ratio":.05,
        "state_dropout":.2,"image_size":256,"crop_fraction":.95,"weight_decay":1e-5,
        "checkpoint_rotation":"At most best+latest full bundles; previous nonbest is pruned before a new write; interrupted writes fall back to preserved best",
        "resource_budget":{"container_ram_gib":100,"cpu_quota":4,"working_set_pause_gib":64,"torch_threads":2,"ffmpeg_threads":1,"loader_workers":args.workers,"shard_size":64},
        "save_steps":args.save_steps,"seed":42,"workers":args.workers,"smoke":args.smoke,
        "best_metric":"fixed held-out masked normalized flow-matching loss (lower is better)",
        "resume_limit":"optimizer/scheduler/RNG retained; native iterable loader reseeds at resume, not bitwise data-order replay",
        "gr00t_commit":subprocess.check_output(["git","-C",str(HERO/"Isaac-GR00T"),"rev-parse","HEAD"],text=True).strip()}
    receipt_hash=hashlib.sha256((DATA/"receipt.json").read_bytes()).hexdigest()
    recipe["dataset_receipt_sha256"]=receipt_hash
    receipt=json.loads((DATA/'receipt.json').read_text())
    recipe['train_episodes']=receipt['splits']['train']['episodes']
    recipe['validation_episodes']=receipt['splits']['validation']['episodes']
    recipe['validation_primary_episodes']=receipt.get('validation_primary_episodes',recipe['validation_episodes'])
    if receipt.get('validation_secondary_episodes'):
        recipe['best_metric']='Fixed original42-episode/126-window held-out masked normalized flow-matching loss; expanded50-episode/150-window and recovered809 losses reported separately'
    if args.resume:
        old=json.loads((args.resume/"recipe.json").read_text())
        transition=validate_resume_transition(old,recipe,args.resume,args.dataset_transition)
        if transition:recipe['dataset_transition']=transition
        recipe['resume_from_checkpoint']=str(args.resume)
        recipe['resume_from_global_step']=json.loads((args.resume/'trainer_state.json').read_text())['global_step']
    elif args.dataset_transition:raise ValueError('A dataset transition requires --resume')
    write(output/"recipe.json",recipe)
    vocabulary=[{'text':text} for text in receipt['instruction_vocabulary']]
    write(output/'inference_contract.json',{'robot_type':'ffw_sg2_rev1','state_keys':['arm_right'],
        'state_dim':8,'action_keys':['arm_right'],'action_dim':8,'action_representation':'absolute joint7+gripper',
        'ordered_cameras':recipe['ordered_cameras'],'action_fps':15,'action_chunk':24,
        'left_arm':'Fixed by the robot controller, not predicted or observed as state by this model',
        'language_key':'sub_task','subtask_instructions':[s['text'] for s in vocabulary],
        'subtask_transition':'External supervisor/operator provides the current instruction; no phase classifier is trained',
        'execution_window':'Robot-side deployment choice; not fixed by the training chunk length'})
    cfg=build_config(args)
    exp=output/"experiment_cfg";exp.mkdir(exist_ok=True)
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline,convert_tensors_to_lists
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.data.dataset.factory import DatasetFactory

    class Pipeline(Gr00tN1d7Pipeline):
        def _create_model(self):
            model=super()._create_model()
            write(exp/"trainable_modules.json",select_vision_tail(model,4))
            return model

        def _create_dataset(self,save_cfg_dir):
            proc=Gr00tN1d7Processor.from_pretrained(cfg.training.start_from_checkpoint,
                modality_configs=cfg.data.modality_configs,state_dropout_prob=.2,
                model_name=cfg.model.model_name,model_type=cfg.model.backbone_model_type,
                max_action_horizon=cfg.model.action_horizon,use_relative_action=True,
                exclude_state=False,use_mean_std=False,
                transformers_loading_kwargs=self.transformers_loading_kwargs,**self.transformers_loading_kwargs)
            self.processor=configure_images(proc,256)
            dataset,_=DatasetFactory(cfg).build(self.processor)
            write(exp/"dataset_statistics.json",convert_tensors_to_lists(dataset.get_dataset_statistics()))
            return dataset,None

    pipeline=Pipeline(cfg,exp)
    pipeline.setup()
    processor=pipeline.return_processor()
    processor.save_pretrained(output/"processor")
    validation,selector=validation_features(processor,6 if args.smoke else 256)
    if args.dataset_transition:
        previous=json.loads((output/'validation_selector_before_recovery.json').read_text())
        anchor=[{k:v for k,v in x.items() if k!='validation_group'} for x in selector if x['validation_group']=='primary']
        assert anchor==previous,'Primary validation windows changed across dataset transition'
    write(output/"validation_selector.json",selector)
    wandb_run=None
    if not args.smoke:
        credentials()
        import wandb
        os.environ["WANDB_MODE"]="online"
        os.environ["WANDB_LOG_MODEL"]="false"
        wandb_id=hashlib.sha256(str(output).encode()).hexdigest()[:12]
        wandb_name=output.parent.name if output.name=='training' else output.name
        wandb_run=wandb.init(project="hero-groot-paper-towel",entity="donggunkim-kyung-hee-university",
            name=wandb_name,id=wandb_id,dir=os.environ["WANDB_DIR"],resume="allow",config=recipe)
        wandb_run.config.update(recipe,allow_val_change=True)
        write(output/"wandb_run.json",{"url":wandb_run.url,"id":wandb_run.id})
    training_args=TrainingArguments(output_dir=str(output),max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,gradient_accumulation_steps=args.effective_batch//args.micro_batch,
        learning_rate=1e-4,lr_scheduler_type="cosine",warmup_ratio=.05,weight_decay=1e-5,
        max_grad_norm=1.,bf16=True,tf32=True,optim="adamw_torch",
        logging_steps=1 if args.smoke else 10,save_steps=args.save_steps,save_total_limit=2,save_only_model=False,
        save_strategy="steps",eval_strategy="no",remove_unused_columns=False,
        dataloader_num_workers=args.workers,report_to="none" if args.smoke else "wandb",
        seed=42,data_seed=42,ignore_data_skip=True,disable_tqdm=True,
        ddp_find_unused_parameters=False)
    cls=make_trainer_class(processor,validation,output,args.smoke,selector)
    trainer=cls(model=pipeline.return_model(),args=training_args,train_dataset=pipeline.return_dataset()[0],
        data_collator=pipeline.return_collator(),multiprocessing_context="fork")
    trainer.add_callback(GradientAudit(output,True))
    from resources import memory_state,gpu_state,GIB
    class ResourceGuard(TrainerCallback):
        reason=None
        def on_step_end(self,_args,state,control,**kwargs):
            m=memory_state()
            if m['working_set']>64*GIB:self.reason='container_working_memory_above64GiB'
            if state.global_step%25==0:
                others=[pid for pid in gpu_state(os.environ['CUDA_VISIBLE_DEVICES'])['pids'] if pid!=os.getpid()]
                if others:self.reason='another_compute_job_started_on_assigned_MIG'
            if state.global_step<=3 or state.global_step%100==0:
                write(output/'runtime_health.json',{'step':state.global_step,'memory':m,
                    'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/GIB,
                    'gpu_peak_reserved_gib':torch.cuda.max_memory_reserved()/GIB})
            if self.reason:
                control.should_save=True;control.should_training_stop=True
                write(output/'pause_requested.json',{'reason':self.reason,'step':state.global_step})
            return control
    resource_guard=ResourceGuard();trainer.add_callback(resource_guard)
    if args.resume:
        class PortableBest(TrainerCallback):
            def on_train_begin(self,_args,state,control,**kwargs):
                if state.best_model_checkpoint and not Path(state.best_model_checkpoint).is_dir():
                    candidates=[args.resume.parent/'best_validation']
                    if getattr(state,'best_global_step',None)==state.global_step:
                        candidates.append(args.resume)
                    found=next((p for p in candidates if (p/'optimizer.pt').is_file()),None)
                    if found is None:
                        raise RuntimeError('Download best_validation as well to retain historical best during resume')
                    state.best_model_checkpoint=str(found)
        trainer.add_callback(PortableBest())
    # Check actual selected gradients before trusting a long-running visual adaptation.
    started=time.monotonic()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if trainer.state.global_step!=args.max_steps:
        if resource_guard.reason:
            for dataset in pipeline.return_dataset():
                if dataset is not None and hasattr(dataset,'close'):dataset.close()
            if wandb_run:wandb_run.finish()
            write(output/'paused.json',{'reason':resource_guard.reason,'step':trainer.state.global_step})
            raise SystemExit(75)
        raise RuntimeError("Training ended before the requested optimizer step count")
    final=output/f"checkpoint-{trainer.state.global_step}"
    best=Path(trainer.state.best_model_checkpoint)
    if not final.is_dir() or not best.is_dir():
        raise RuntimeError("Final/best checkpoint absent")
    write(output/"training_complete.json",{"final":str(final),"best":str(best),
        "best_validation_loss":trainer.state.best_metric,"steps":trainer.state.global_step,
        "elapsed_seconds":time.monotonic()-started,"peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
        "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,"smoke":args.smoke})
    if wandb_run:wandb_run.finish()
    for dataset in pipeline.return_dataset():
        if dataset is not None and hasattr(dataset,"close"):dataset.close()
    print("TRAINING_COMPLETE",str(output),flush=True)


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    main()
