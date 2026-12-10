"""GR00T N1.7 150k -> 210k low-amplitude continuation with full optimizer state."""
import argparse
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
from checkpoint import validate as validate_checkpoint
from continuation_schedule import ContinuationScheduleMixin, settings as continuation_settings, END as TARGET_STEPS
import modality
sys.path.insert(0, str(HERO / 'holder_adaptation'))
from extensions import configure_images, install_local_assets, optimizer_groups, select_vision_tail, GradientAudit

SOURCES = (895, 896, 907, 912)


def install_safe_sampler():
    """Native sharded sampler with the final receipt's original-segment-safe starts."""
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    safe = json.loads((DATA / 'receipt.json').read_text())['splits']['train']['safe_starts']
    original = ShardedSingleStepDataset.shard_dataset
    if getattr(original, '_two_view_safe_sampler', False):
        return
    def shard_dataset(self):
        original(self)
        filtered, lengths = [], []
        for shard in self.sharded_episodes:
            group = []
            for episode, steps in shard:
                mask = np.zeros(self.get_effective_episode_length(episode), dtype=bool)
                for start, end in safe[str(episode)]:
                    if not (0 <= start < end <= len(mask)):
                        raise ValueError(f'Unsafe sampler interval: {episode}: {start}:{end}')
                    mask[start:end] = True
                selected = steps[mask[steps]]
                if len(selected):
                    group.append((episode, selected))
            if group:
                filtered.append(group)
                lengths.append(sum(len(steps) for _, steps in group))
        if not filtered or sum(lengths) != sum(end-start for ranges in safe.values() for start,end in ranges):
            raise RuntimeError('Safe sharding did not cover exactly the receipt windows')
        self.sharded_episodes = filtered
        self.shard_lengths = np.asarray(lengths, dtype=int)
        print('SAFE_SHARDS', len(filtered), 'WINDOWS', sum(lengths), flush=True)
    shard_dataset._two_view_safe_sampler = True
    ShardedSingleStepDataset.shard_dataset = shard_dataset


def build_config(args):
    from gr00t.configs.base_config import get_default_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    tag = EmbodimentTag.NEW_EMBODIMENT.value
    cfg = get_default_config().load_dict({'data': {'datasets': [
        {'dataset_paths': [str(DATA/'train')], 'embodiment_tag': tag, 'mix_ratio': 1.}]}})
    m, t = cfg.model, cfg.training
    m.tune_llm = False
    m.tune_top_llm_layers = 0
    m.tune_visual = m.tune_projector = m.tune_diffusion_model = m.tune_vlln = True
    m.load_bf16 = m.backbone_trainable_params_fp32 = True
    m.state_dropout_prob = .2
    m.action_horizon = 24
    m.use_relative_action = True  # ABSOLUTE action config still controls right-arm target encoding.
    m.image_crop_size = m.image_target_size = None
    m.shortest_image_edge = 256
    m.crop_fraction = .95
    t.start_from_checkpoint = str(args.resume or (HERO/'models/GR00T-N1.7-3B'))
    t.output_dir = str(args.output)
    t.num_gpus = 1
    t.eval_strategy = 'no'  # Fixed validation is explicitly called at every save.
    t.transformers_local_files_only = True
    cfg.data.seed = 42
    cfg.data.episode_sampling_rate = 1.
    cfg.data.shard_size = 64
    cfg.data.num_shards_per_epoch = 1000
    cfg.data.allow_padding = False
    cfg.validate()
    return cfg


def validation_features(processor, limit):
    """Fixed held-out windows across each full trajectory, all with one task prompt."""
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.types import MessageType
    from gr00t.data.embodiment_tags import EmbodimentTag
    loader = LeRobotEpisodeLoader(DATA/'validation', modality.CONFIG, video_backend='torchcodec')
    safe = json.loads((DATA/'receipt.json').read_text())['splits']['validation']['safe_starts']
    selected = []
    for episode, meta in enumerate(loader.episodes_metadata):
        starts = [step for start,end in safe[str(episode)] for step in range(start,end)]
        if not starts or len(meta['tasks']) != 1:
            raise ValueError('Unified validation episode must have one task and safe windows')
        for fraction in (.15,.5,.85):
            step = starts[round((len(starts)-1)*fraction)]
            selected.append((episode,step,meta['tasks'][0],meta['source_task']))
    selected = list(dict.fromkeys(selected))
    if len(selected) > limit:
        chosen = np.linspace(0,len(selected)-1,limit).round().astype(int)
        selected = [selected[i] for i in chosen]
    features, selector = [], []
    processor.eval()
    try:
        for episode in sorted({ep for ep,_,_,_ in selected}):
            frame = loader[episode]
            for ep,step,text,task in selected:
                if ep != episode: continue
                content = extract_step_data(frame,step,modality.CONFIG,EmbodimentTag.NEW_EMBODIMENT)
                content.text = text
                feature = processor([{'type':MessageType.EPISODE_STEP.value,'content':content}])
                if int(feature['action_mask'].sum()) != 24*8:
                    raise ValueError('Validation action mask is not 24x8')
                features.append(feature)
                selector.append({'episode':episode,'step':step,'instruction':text,'source_task':task})
    finally:
        processor.train()
        if hasattr(loader, 'close'): loader.close()
    if not features: raise RuntimeError('No safe validation examples')
    return features, selector


def make_trainer_class(processor, validation, selector, output, smoke):
    from gr00t.experiment.trainer import Gr00tTrainer
    class TwoViewTrainer(ContinuationScheduleMixin, Gr00tTrainer):
        def create_optimizer(self):
            if self.optimizer is None:
                groups = optimizer_groups(self.model, set(self.get_decay_parameter_names(self.model)),
                                          self.args.learning_rate,1e-5,self.args.weight_decay)
                self.optimizer = torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8,fused=True)
                write(output/'optimizer_groups.json', [
                    {k:v for k,v in group.items() if k!='params'} |
                    {'parameters':sum(p.numel() for p in group['params'])} for group in groups])
            return self.optimizer

        def fixed_validation(self):
            started = time.monotonic()
            py_state, np_state = random.getstate(), np.random.get_state()
            was_training = self.model.training
            self.model.eval()
            task_losses, losses = {}, []
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
                    torch.manual_seed(314159); torch.cuda.manual_seed_all(314159)
                    random.seed(314159); np.random.seed(314159)
                    for index,feature in enumerate(validation):
                        batch = self._prepare_inputs(self.data_collator([feature]))
                        with self.compute_loss_context_manager():
                            loss = self.compute_loss(self.model,batch)
                        value = float(loss.detach().float())
                        if not math.isfinite(value): raise RuntimeError('Nonfinite validation action loss')
                        losses.append(value)
                        task_losses.setdefault(selector[index]['source_task'],[]).append(value)
                        del batch,loss
            finally:
                self.model.train(was_training)
                random.setstate(py_state); np.random.set_state(np_state)
            metrics = {'eval_loss':sum(losses)/len(losses),'eval_windows':len(losses),
                       'eval_runtime':time.monotonic()-started}
            metrics.update({f'eval_task_{task}_loss':sum(v)/len(v) for task,v in task_losses.items()})
            self.log(metrics)
            record = metrics | {'step':self.state.global_step}
            with (output/'validation_history.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            print('FIXED_VALIDATION',json.dumps(record),flush=True)
            return metrics

        def _save_checkpoint(self, model, trial):
            # Keep all unverified checkpoint payloads; uploader prunes verified
            # older checkpoints only after a new complete one exists.
            if shutil.disk_usage(output).free < 32*2**30:
                raise RuntimeError('Checkpoint disk reserve below 32GiB')
            metric = self.fixed_validation()['eval_loss']
            if self.state.best_metric is None or metric < self.state.best_metric:
                self.state.best_metric = metric
                self.state.best_global_step = self.state.global_step
                self.state.best_model_checkpoint = str(output/f'checkpoint-{self.state.global_step}')
            super()._save_checkpoint(model,trial)
            checkpoint = output/f'checkpoint-{self.state.global_step}'
            processor.save_pretrained(checkpoint)
            for name in ('recipe.json','inference_contract.json','validation_selector.json','runtime_packages.json','continuation_schedule.json'):
                shutil.copy2(output/name,checkpoint/name)
            shutil.copy2(DATA/'receipt.json',checkpoint/'dataset_receipt.json')
            shutil.copy2(DATA/'validation.json',checkpoint/'dataset_validation.json')
            write(checkpoint/'complete.json',{'step':self.state.global_step,'resumable':True,
                'best_action_validation_loss':self.state.best_metric})
            validate_checkpoint(checkpoint,step=self.state.global_step)
            write(output/'checkpoint_status.json',{'latest':str(checkpoint),
                'best':self.state.best_model_checkpoint,'best_validation_loss':self.state.best_metric,
                'step':self.state.global_step})
    return TwoViewTrainer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--micro-batch',type=int,default=1)
    parser.add_argument('--effective-batch',type=int,default=32)
    parser.add_argument('--max-steps',type=int,default=210000)
    parser.add_argument('--save-steps',type=int,default=30000)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--smoke-steps',type=int,default=2)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if not args.output.is_relative_to(HERO) or args.output==HERO: raise ValueError('Output must be inside hero')
    if args.micro_batch<1 or args.effective_batch%args.micro_batch or args.max_steps<1: raise ValueError('Invalid batch/steps')
    if args.output.exists() and not args.resume: raise FileExistsError(args.output)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError('One assigned MIG required')
    if shutil.disk_usage(HERO).free < 32*2**30: raise RuntimeError('32GiB checkpoint reserve required')
    if not args.resume or args.smoke or args.benchmark or args.max_steps!=TARGET_STEPS:
        raise ValueError('Use --resume from a complete >=150k checkpoint; target is exactly 210000')
    if args.resume:
        args.resume=args.resume.resolve()
        if not (args.resume/'complete.json').is_file(): raise ValueError('Complete checkpoint required for resume')
    if args.benchmark: args.smoke=True
    if args.smoke:
        args.max_steps=args.smoke_steps
        args.effective_batch=args.micro_batch
        args.save_steps=args.max_steps if not args.benchmark else args.max_steps+1
    args.output.mkdir(parents=True,exist_ok=bool(args.resume))
    output=args.output
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    import torchcodec.decoders as decoders
    original_decoder=decoders.VideoDecoder
    def bounded_decoder(*a,**kw):
        kw['num_ffmpeg_threads']=1
        return original_decoder(*a,**kw)
    decoders.VideoDecoder=bounded_decoder
    set_seed(42)
    install_local_assets()
    install_safe_sampler()
    receipt=json.loads((DATA/'receipt.json').read_text())
    recipe={'sources':list(SOURCES),'dataset':str(DATA),'max_steps':args.max_steps,'save_only_model':False,
        'micro_batch':args.micro_batch,'effective_batch':args.effective_batch,
        'gradient_accumulation_steps':args.effective_batch//args.micro_batch,
        'model_action_horizon':24,'action_chunk':24,'action_fps':15,'state_dim':8,'action_dim':8,
        'action_representation':'absolute right arm joints7+gripper',
        'ordered_cameras':modality.CONFIG['video'].modality_keys,
        'language':'one full-task instruction for every frame of an original recording',
        'left_arm':'excluded from model state and action',
        'vision_tail_blocks':[20,21,22,23],'native_model_max_action_dim':132,'llm_trainable':False,
        'action_lr':1e-4,'vision_lr':1e-5,
        'python_version':sys.version,'torch_version':torch.__version__,'scheduler':'original_150k_cosine_then_smooth_low_lr_tail','warmup_ratio':.05,'state_dropout':.2,'image_size':256,
        'crop_fraction':.95,'save_steps':args.save_steps,'seed':42,'workers':args.workers,
        'smoke':args.smoke,'benchmark':args.benchmark,'best_metric':'fixed held-out action flow loss',
        'resume_limit':'native iterable sampler reseeds on resume; exact data order not replayed',
        'gr00t_commit':subprocess.check_output(['git','-C',str(HERO/'Isaac-GR00T'),'rev-parse','HEAD'],text=True).strip(),
        'dataset_receipt_sha256':hashlib.sha256((DATA/'receipt.json').read_bytes()).hexdigest(),
        'train_episodes':receipt['splits']['train']['episodes'],
        'validation_episodes':receipt['splits']['validation']['episodes']}
    if args.resume:
        old=json.loads((args.resume/'recipe.json').read_text())
        frozen=('sources','dataset_receipt_sha256','ordered_cameras','state_dim','action_dim',
                'vision_tail_blocks','micro_batch','effective_batch','model_action_horizon')
        for key in frozen:
            if key=='dataset_receipt_sha256' and old[key]!=recipe[key]: raise ValueError(f'Resume dataset changed: {key}')
            if key!='dataset_receipt_sha256' and old[key]!=recipe[key]: raise ValueError(f'Resume contract changed: {key}')
        recipe['resume_from_checkpoint']=str(args.resume)
        recipe['resume_from_global_step']=json.loads((args.resume/'trainer_state.json').read_text())['global_step']
    recipe['continuation_schedule']=continuation_settings()
    write(output/'recipe.json',recipe)
    write(output/'continuation_schedule.json',continuation_settings())
    from importlib.metadata import distributions
    write(output/'runtime_packages.json',sorted([{'name':d.metadata.get('Name'),'version':d.version} for d in distributions()],key=lambda x:x['name'] or ''))
    task_text=json.loads((DATA/'validation/meta/episodes.jsonl').read_text().splitlines()[0])['tasks'][0]
    write(output/'inference_contract.json',{'robot_type':'ffw_sg2_rev1','state_keys':['arm_right'],'right_joint_order':[f'arm_r_joint{i}' for i in range(1,8)]+['gripper_r_joint1'],
        'state_dim':8,'action_keys':['arm_right'],'action_dim':8,'action_representation':'absolute joint7+gripper',
        'ordered_cameras':recipe['ordered_cameras'],'action_fps':15,'model_action_horizon':24,'action_chunk':24,
        'left_arm':'Fixed by robot controller; not predicted or observed',
        'termination_behavior':'Runtime must supply task completion, max runtime and post-completion hold; no autonomous stop classifier is trained.',
        'camera_rotation_deg':{'cam_left_head':0,'cam_left_wrist':270,'cam_right_wrist':270},
        'camera_transform':'Recording metadata confirms wrist rotation270 was baked into MP4 at collection; converter adds zero rotation. At inference rotate raw wrist frames270 exactly once, or preserve already oriented frames.',
        'units':'arm joints radians; gripper joint raw robot configuration units, no conversion',
        'head_lift_base':'excluded from model state and action; held by controller',
        'chunk_duration_seconds':1.6,'language_key':'task','task_instruction':task_text})
    cfg=build_config(args)
    exp=output/'experiment_cfg';exp.mkdir(exist_ok=True)
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline,convert_tensors_to_lists
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.data.dataset.factory import DatasetFactory
    class Pipeline(Gr00tN1d7Pipeline):
        def _create_model(self):
            model=super()._create_model()
            # Horizon changes no parameter shapes: the position table is max_seq_len.
            model.config.action_horizon=24
            model.action_head.config.action_horizon=24
            model.action_head.action_horizon=24
            write(exp/'final_model_config.json',model.config.to_dict())
            write(exp/'trainable_modules.json',select_vision_tail(model,4))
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
            write(exp/'dataset_statistics.json',convert_tensors_to_lists(dataset.get_dataset_statistics()))
            return dataset,None
    pipeline=Pipeline(cfg,exp)
    pipeline.setup()
    model=pipeline.return_model()
    processor=pipeline.return_processor()
    processor.save_pretrained(output/'processor')
    validation,selector=validation_features(processor,6 if args.smoke else 256)
    write(output/'validation_selector.json',selector)
    wandb_run=None
    if not args.smoke:
        credentials()
        import wandb
        os.environ['WANDB_MODE']='online';os.environ['WANDB_LOG_MODEL']='false'
        os.environ.setdefault('WANDB_DIR',str(HERO/'wandb'))
        run_id=os.environ.get('WANDB_RUN_ID') or hashlib.sha256(str(output).encode()).hexdigest()[:12]
        wandb_entity=os.environ.get('WANDB_ENTITY','youngwoong95-hanyang-university')
        wandb_run=wandb.init(project='hero-groot-paper-towel',entity=wandb_entity,
            name='paper-towel-basket-895-896-907-912-210k',id=run_id,dir=os.environ['WANDB_DIR'],
            resume='allow',config=recipe,allow_val_change=True)
        write(output/'wandb_run.json',{'url':wandb_run.url,'id':wandb_run.id})
    training_args=TrainingArguments(output_dir=str(output),max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,gradient_accumulation_steps=args.effective_batch//args.micro_batch,
        learning_rate=1e-4,lr_scheduler_type='cosine',warmup_ratio=.05,weight_decay=1e-5,
        max_grad_norm=1.,bf16=True,tf32=True,optim='adamw_torch',
        logging_steps=1 if args.smoke else 10,save_steps=args.save_steps,save_total_limit=None,
        save_only_model=False,save_strategy='no' if args.benchmark else 'steps',eval_strategy='no',remove_unused_columns=False,
        dataloader_num_workers=args.workers,report_to='none' if args.smoke else 'wandb',
        seed=42,data_seed=42,ignore_data_skip=True,disable_tqdm=True,ddp_find_unused_parameters=False)
    cls=make_trainer_class(processor,validation,selector,output,args.smoke)
    trainer=cls(model=model,args=training_args,train_dataset=pipeline.return_dataset()[0],
                data_collator=pipeline.return_collator(),multiprocessing_context='fork')
    trainer.add_callback(GradientAudit(output,True))
    if args.resume:
        class PortableBest(TrainerCallback):
            def on_train_begin(self,_args,state,control,**kwargs):
                if state.best_model_checkpoint and not Path(state.best_model_checkpoint).is_dir():
                    candidate=args.resume.parent/f'checkpoint-{state.best_global_step}'
                    if not (candidate/'complete.json').is_file():
                        raise RuntimeError('Download the historical best checkpoint alongside the resume checkpoint')
                    state.best_model_checkpoint=str(candidate)
        trainer.add_callback(PortableBest())
    class Throughput(TrainerCallback):
        def __init__(self): self.times=[];self.started=None
        def on_step_begin(self,_args,state,control,**kwargs):
            torch.cuda.synchronize();self.started=time.monotonic()
        def on_step_end(self,_args,state,control,**kwargs):
            torch.cuda.synchronize();self.times.append(time.monotonic()-self.started)
            self.times=self.times[-64:]
            if not args.smoke and state.global_step%10:return
            measured=self.times[2:] or self.times
            write(output/'throughput.json',{'step':state.global_step,'micro_batch':args.micro_batch,
                'effective_batch':args.effective_batch,'step_seconds':measured,
                'median_seconds_per_optimizer_step':float(np.median(measured)),
                'samples_per_second':args.effective_batch/float(np.median(measured)),
                'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30})
    trainer.add_callback(Throughput())
    started=time.monotonic()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if trainer.state.global_step != args.max_steps: raise RuntimeError('Training ended early')
    if args.benchmark:
        write(output/'benchmark_complete.json',{'steps':trainer.state.global_step,'elapsed_seconds':time.monotonic()-started})
        print('BENCHMARK_COMPLETE',str(output),flush=True)
        return
    final=output/f'checkpoint-{trainer.state.global_step}'
    best=Path(trainer.state.best_model_checkpoint)
    if not (final/'complete.json').is_file() or not (best/'complete.json').is_file():
        raise RuntimeError('Final/best complete checkpoint missing')
    write(output/'training_complete.json',{'final':str(final),'best':str(best),
        'best_validation_loss':trainer.state.best_metric,'steps':trainer.state.global_step,
        'elapsed_seconds':time.monotonic()-started,'continuation_schedule':continuation_settings(),
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'smoke':args.smoke})
    if wandb_run:wandb_run.finish()
    for dataset in pipeline.return_dataset():
        if dataset is not None and hasattr(dataset,'close'):dataset.close()
    print('TRAINING_COMPLETE',str(output),flush=True)

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    main()
