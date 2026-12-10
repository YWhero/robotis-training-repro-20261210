"""GR00T N1.7 50k fine-tuning with training-only frozen-VGGT Spatial Forcing."""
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
import modality
sys.path.insert(0, str(HERO / 'holder_adaptation'))
from extensions import configure_images, install_local_assets, optimizer_groups, select_vision_tail, GradientAudit
from sf import (AlignmentProjector, alignment_loss, install_processor_images,
                install_student_capture, load_teacher, sha256, teacher_features,
                STUDENT_LAYER, TEACHER_SIZE)

SOURCES = (786, 790, 864, 866)
SF_ALPHA = 0.1
TEACHER_WEIGHTS = HERO / 'models/VGGT-1B/model.pt'


def install_safe_sampler():
    """Native sharded sampler with the final receipt's original-segment-safe starts."""
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    safe = json.loads((DATA / 'receipt.json').read_text())['splits']['train']['safe_starts']
    original = ShardedSingleStepDataset.shard_dataset
    if getattr(original, '_sf_safe_sampler', False):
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
    shard_dataset._sf_safe_sampler = True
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
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.types import MessageType
    from gr00t.data.embodiment_tags import EmbodimentTag
    loader = LeRobotEpisodeLoader(DATA/'validation', modality.CONFIG, video_backend='torchcodec')
    safe = json.loads((DATA/'receipt.json').read_text())['splits']['validation']['safe_starts']
    selected = []
    for episode, meta in enumerate(loader.episodes_metadata):
        for span in meta['sub_tasks']:
            starts = [s for start,end in safe[str(episode)]
                      for s in range(max(start,span['start']), min(end,span['end']))]
            if starts:
                selected.append((episode,span,starts[len(starts)//2],meta['source_task']))
    if len(selected) > limit:
        chosen = np.linspace(0,len(selected)-1,limit).round().astype(int)
        selected = [selected[i] for i in chosen]
    features, selector = [], []
    processor.eval()
    try:
        for episode in sorted({ep for ep,_,_,_ in selected}):
            frame = loader[episode]
            for ep,span,step,task in selected:
                if ep != episode: continue
                content = extract_step_data(frame,step,modality.CONFIG,EmbodimentTag.NEW_EMBODIMENT)
                content.text = span['text']
                feature = processor([{'type':MessageType.EPISODE_STEP.value,'content':content}])
                if int(feature['action_mask'].sum()) != 24*8:
                    raise ValueError('Validation action mask is not 24x8')
                features.append(feature)
                selector.append({'episode':episode,'step':step,'subtask_index':span['subtask_index'],
                                 'instruction':span['text'],'source_task':task})
    finally:
        processor.train()
        if hasattr(loader, 'close'): loader.close()
    if not features: raise RuntimeError('No safe validation examples')
    return features, selector


def make_trainer_class(processor, validation, selector, output, teacher, projector, smoke):
    from gr00t.experiment.trainer import Gr00tTrainer
    class SFTrainer(Gr00tTrainer):
        sf_gradient_checked = False
        def create_optimizer(self):
            if self.optimizer is None:
                groups = optimizer_groups(self.model, set(self.get_decay_parameter_names(self.model)),
                                          self.args.learning_rate,1e-5,self.args.weight_decay)
                groups.append({'params':list(projector.parameters()), 'lr':self.args.learning_rate,
                               'weight_decay':self.args.weight_decay,'group_name':'sf_projector'})
                self.optimizer = torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8)
                write(output/'optimizer_groups.json', [
                    {k:v for k,v in group.items() if k!='params'} |
                    {'parameters':sum(p.numel() for p in group['params'])} for group in groups])
            return self.optimizer

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # GR00T's collator returns {'inputs': actual_model_batch}.
            actual = inputs['inputs']
            images = actual.pop('sf_images',None)
            if images is None: raise RuntimeError('SF camera tensor missing after collator')
            action_loss, outputs = super().compute_loss(model,inputs,return_outputs=True,
                                                        num_items_in_batch=num_items_in_batch)
            if not model.training:
                model._sf_student_hidden = None
                return (action_loss,outputs) if return_outputs else action_loss
            hidden = getattr(model,'_sf_student_hidden',None)
            if hidden is None: raise RuntimeError('Qwen layer capture failed')
            target = teacher_features(teacher,images)
            backbone = model.backbone.model
            sf_loss = alignment_loss(hidden,actual['input_ids'],actual['image_grid_thw'],
                                     backbone.config.image_token_id,target,projector,
                                     backbone.visual.spatial_merge_size)
            model._sf_student_hidden = None
            if smoke and not self.sf_gradient_checked:
                parameter = next(p for p in backbone.visual.merger.parameters() if p.requires_grad)
                gradient = torch.autograd.grad(sf_loss,parameter,retain_graph=True,allow_unused=True)[0]
                if gradient is None or not torch.isfinite(gradient).all() or not torch.count_nonzero(gradient):
                    raise RuntimeError('SF loss has no finite nonzero gradient to trainable vision merger')
                if any(p.grad is not None for p in teacher.parameters()):
                    raise RuntimeError('Frozen VGGT teacher accumulated gradients')
                write(output/'sf_gradient_audit.json',{'vision_merger_gradient_nonzero':True,
                    'gradient_norm':float(gradient.float().norm()),'sf_loss':float(sf_loss.detach()),
                    'action_loss':float(action_loss.detach()),'teacher_frozen':True})
                self.sf_gradient_checked = True
                del gradient
            weight = SF_ALPHA * min(1.,(self.state.global_step+1)/2000.)
            loss = action_loss + weight*sf_loss
            if self.state.global_step % self.args.logging_steps == 0:
                self.log({'train_action_loss':float(action_loss.detach()),
                          'train_sf_loss':float(sf_loss.detach()),'train_sf_weight':weight})
            return (loss,outputs) if return_outputs else loss

        def fixed_validation(self):
            started = time.monotonic()
            py_state, np_state = random.getstate(), np.random.get_state()
            was_training = self.model.training
            self.model.eval()
            phase_losses, task_losses, losses = {}, {}, []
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
                        phase_losses.setdefault(selector[index]['subtask_index'],[]).append(value)
                        task_losses.setdefault(selector[index]['source_task'],[]).append(value)
                        del batch,loss
            finally:
                self.model.train(was_training)
                random.setstate(py_state); np.random.set_state(np_state)
            metrics = {'eval_loss':sum(losses)/len(losses),'eval_windows':len(losses),
                       'eval_runtime':time.monotonic()-started}
            metrics.update({f'eval_subtask_{phase}_loss':sum(v)/len(v) for phase,v in phase_losses.items()})
            metrics.update({f'eval_task_{task}_loss':sum(v)/len(v) for task,v in task_losses.items()})
            self.log(metrics)
            record = metrics | {'step':self.state.global_step}
            with (output/'validation_history.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            print('FIXED_VALIDATION',json.dumps(record),flush=True)
            return metrics

        def _save_checkpoint(self, model, trial):
            protected = Path(self.state.best_model_checkpoint).resolve() if self.state.best_model_checkpoint else None
            for previous in output.glob('checkpoint-*'):
                if previous.is_dir() and previous.name.split('-')[-1].isdigit() and previous.resolve()!=protected:
                    if not (previous/'complete.json').is_file():
                        raise RuntimeError(f'Incomplete checkpoint requires inspection: {previous}')
                    shutil.rmtree(previous)
            if shutil.disk_usage(output).free < 28*2**30:
                raise RuntimeError('Checkpoint disk reserve below 28GiB')
            metric = self.fixed_validation()['eval_loss']
            if self.state.best_metric is None or metric < self.state.best_metric:
                self.state.best_metric = metric
                self.state.best_global_step = self.state.global_step
                self.state.best_model_checkpoint = str(output/f'checkpoint-{self.state.global_step}')
            super()._save_checkpoint(model,trial)
            checkpoint = output/f'checkpoint-{self.state.global_step}'
            processor.save_pretrained(checkpoint)
            torch.save({k:v.detach().cpu() for k,v in projector.state_dict().items()},
                       checkpoint/'sf_projector.pt')
            for source,target in [('recipe.json','recipe.json'),('inference_contract.json','inference_contract.json')]:
                shutil.copy2(output/source,checkpoint/target)
            shutil.copy2(DATA/'receipt.json',checkpoint/'dataset_receipt.json')
            required = ('config.json','model.safetensors.index.json','optimizer.pt','scheduler.pt',
                        'rng_state.pth','trainer_state.json','sf_projector.pt','statistics.json',
                        'processor_config.json','embodiment_id.json')
            if any(not (checkpoint/name).is_file() for name in required):
                raise RuntimeError('Incomplete checkpoint bundle')
            shards = set(json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
            if any(not (checkpoint/name).is_file() for name in shards):
                raise RuntimeError('Incomplete checkpoint model shards')
            write(checkpoint/'complete.json',{'step':self.state.global_step,'resumable':True,
                                              'best_action_validation_loss':self.state.best_metric})
            write(output/'checkpoint_status.json',{'latest':str(checkpoint),
                'best':self.state.best_model_checkpoint,'best_validation_loss':self.state.best_metric,
                'step':self.state.global_step})
    return SFTrainer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--micro-batch',type=int,default=1)
    parser.add_argument('--effective-batch',type=int,default=32)
    parser.add_argument('--max-steps',type=int,default=50000)
    parser.add_argument('--save-steps',type=int,default=1000)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--smoke-steps',type=int,default=2)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if not args.output.is_relative_to(HERO) or args.output==HERO: raise ValueError('Output must be inside hero')
    if args.micro_batch<1 or args.effective_batch%args.micro_batch or args.max_steps<1: raise ValueError('Invalid batch/steps')
    if args.output.exists() and not args.resume: raise FileExistsError(args.output)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError('One assigned MIG required')
    if shutil.disk_usage(HERO).free < 90*2**30: raise RuntimeError('90GiB checkpoint reserve required')
    if args.resume:
        args.resume=args.resume.resolve()
        if not (args.resume/'complete.json').is_file(): raise ValueError('Complete checkpoint required for resume')
    if args.smoke:
        args.max_steps=args.smoke_steps
        args.effective_batch=args.micro_batch
        args.save_steps=args.max_steps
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
    recipe={'sources':list(SOURCES),'dataset':str(DATA),'max_steps':args.max_steps,
        'micro_batch':args.micro_batch,'effective_batch':args.effective_batch,
        'gradient_accumulation_steps':args.effective_batch//args.micro_batch,
        'action_chunk':24,'action_fps':15,'state_dim':8,'action_dim':8,
        'action_representation':'absolute right arm joints7+gripper',
        'ordered_cameras':modality.CONFIG['video'].modality_keys,
        'language':'three original subtask-conditioned instructions',
        'left_arm':'fixed physically; excluded from state and action',
        'vision_tail_blocks':[20,21,22,23],'llm_trainable':False,
        'action_lr':1e-4,'vision_lr':1e-5,'sf_projector_lr':1e-4,
        'sf_alpha':SF_ALPHA,'sf_warmup_steps':2000,'sf_student_layer':STUDENT_LAYER,
        'sf_teacher':'facebook/VGGT-1B','sf_teacher_size':TEACHER_SIZE,
        'sf_teacher_sha256':sha256(TEACHER_WEIGHTS),
        'sf_teacher_training_only':True,'sf_loss':'cosine aligned Qwen image tokens vs frozen VGGT patches plus 2D position encoding',
        'scheduler':'cosine','warmup_ratio':.05,'state_dropout':.2,'image_size':256,
        'crop_fraction':.95,'save_steps':args.save_steps,'seed':42,'workers':args.workers,
        'smoke':args.smoke,'best_metric':'fixed held-out action flow loss; SF excluded',
        'resume_limit':'native iterable sampler reseeds on resume; exact data order not replayed',
        'gr00t_commit':subprocess.check_output(['git','-C',str(HERO/'Isaac-GR00T'),'rev-parse','HEAD'],text=True).strip(),
        'dataset_receipt_sha256':hashlib.sha256((DATA/'receipt.json').read_bytes()).hexdigest(),
        'train_episodes':receipt['splits']['train']['episodes'],
        'validation_episodes':receipt['splits']['validation']['episodes']}
    if args.resume:
        old=json.loads((args.resume/'recipe.json').read_text())
        frozen=('sources','dataset_receipt_sha256','ordered_cameras','state_dim','action_dim',
                'sf_alpha','sf_teacher_sha256','sf_student_layer','vision_tail_blocks','micro_batch')
        for key in frozen:
            if old[key]!=recipe[key]: raise ValueError(f'Resume contract changed: {key}')
        recipe['resume_from_checkpoint']=str(args.resume)
        recipe['resume_from_global_step']=json.loads((args.resume/'trainer_state.json').read_text())['global_step']
    write(output/'recipe.json',recipe)
    vocabulary=[s['text'] for s in json.loads((DATA/'validation/meta/episodes.jsonl').read_text().splitlines()[0])['sub_tasks']]
    write(output/'inference_contract.json',{'robot_type':'ffw_sg2_rev1','state_keys':['arm_right'],
        'state_dim':8,'action_keys':['arm_right'],'action_dim':8,'action_representation':'absolute joint7+gripper',
        'ordered_cameras':recipe['ordered_cameras'],'action_fps':15,'action_chunk':24,
        'left_arm':'Fixed by robot controller; not predicted or observed',
        'language_key':'sub_task','subtask_instructions':vocabulary,
        'subtask_transition':'External supervisor/operator supplies current phase; no phase classifier is trained',
        'sf_teacher_required_at_inference':False})
    cfg=build_config(args)
    exp=output/'experiment_cfg';exp.mkdir(exist_ok=True)
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline,convert_tensors_to_lists
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.data.dataset.factory import DatasetFactory
    hook=[]
    class Pipeline(Gr00tN1d7Pipeline):
        def _create_model(self):
            model=super()._create_model()
            write(exp/'trainable_modules.json',select_vision_tail(model,4))
            hook.append(install_student_capture(model))
            return model
        def _create_dataset(self,save_cfg_dir):
            proc=Gr00tN1d7Processor.from_pretrained(cfg.training.start_from_checkpoint,
                modality_configs=cfg.data.modality_configs,state_dropout_prob=.2,
                model_name=cfg.model.model_name,model_type=cfg.model.backbone_model_type,
                max_action_horizon=cfg.model.action_horizon,use_relative_action=True,
                exclude_state=False,use_mean_std=False,
                transformers_loading_kwargs=self.transformers_loading_kwargs,**self.transformers_loading_kwargs)
            self.processor=install_processor_images(configure_images(proc,256))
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
    teacher=load_teacher(TEACHER_WEIGHTS,torch.device('cuda'))
    student_dim=model.backbone.model.config.text_config.hidden_size
    projector=AlignmentProjector(student_dim).to('cuda')
    if args.resume:
        projector.load_state_dict(torch.load(args.resume/'sf_projector.pt',map_location='cpu',weights_only=True))
    if any(p.requires_grad for p in teacher.parameters()): raise RuntimeError('VGGT teacher is not frozen')
    wandb_run=None
    if not args.smoke:
        credentials()
        import wandb
        os.environ['WANDB_MODE']='online';os.environ['WANDB_LOG_MODEL']='false'
        os.environ.setdefault('WANDB_DIR',str(HERO/'wandb'))
        run_id=os.environ.get('WANDB_RUN_ID') or hashlib.sha256(str(output).encode()).hexdigest()[:12]
        wandb_entity=os.environ.get('WANDB_ENTITY','donggunkim-kyung-hee-university')
        wandb_run=wandb.init(project='hero-groot-paper-towel',entity=wandb_entity,
            name=output.parent.name,id=run_id,dir=os.environ['WANDB_DIR'],resume='allow',config=recipe)
        write(output/'wandb_run.json',{'url':wandb_run.url,'id':wandb_run.id})
    training_args=TrainingArguments(output_dir=str(output),max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,gradient_accumulation_steps=args.effective_batch//args.micro_batch,
        learning_rate=1e-4,lr_scheduler_type='cosine',warmup_ratio=.05,weight_decay=1e-5,
        max_grad_norm=1.,bf16=True,tf32=True,optim='adamw_torch',
        logging_steps=1 if args.smoke else 10,save_steps=args.save_steps,save_total_limit=2,
        save_only_model=False,save_strategy='steps',eval_strategy='no',remove_unused_columns=False,
        dataloader_num_workers=args.workers,report_to='none' if args.smoke else 'wandb',
        seed=42,data_seed=42,ignore_data_skip=True,disable_tqdm=True,ddp_find_unused_parameters=False)
    cls=make_trainer_class(processor,validation,selector,output,teacher,projector,args.smoke)
    trainer=cls(model=model,args=training_args,train_dataset=pipeline.return_dataset()[0],
                data_collator=pipeline.return_collator(),multiprocessing_context='fork')
    trainer.add_callback(GradientAudit(output,True))
    if args.resume:
        class PortableBest(TrainerCallback):
            def on_train_begin(self,_args,state,control,**kwargs):
                if state.best_model_checkpoint and not Path(state.best_model_checkpoint).is_dir():
                    candidate=args.resume.parent/'best_validation'
                    if not (candidate/'complete.json').is_file():
                        raise RuntimeError('Download best_validation/ alongside final/ for portable resume')
                    state.best_model_checkpoint=str(candidate)
        trainer.add_callback(PortableBest())
    started=time.monotonic()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if trainer.state.global_step != args.max_steps: raise RuntimeError('Training ended early')
    final=output/f'checkpoint-{trainer.state.global_step}'
    best=Path(trainer.state.best_model_checkpoint)
    if not (final/'complete.json').is_file() or not (best/'complete.json').is_file():
        raise RuntimeError('Final/best complete checkpoint missing')
    write(output/'training_complete.json',{'final':str(final),'best':str(best),
        'best_validation_loss':trainer.state.best_metric,'steps':trainer.state.global_step,
        'elapsed_seconds':time.monotonic()-started,
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'smoke':args.smoke})
    if wandb_run:wandb_run.finish()
    for dataset in pipeline.return_dataset():
        if dataset is not None and hasattr(dataset,'close'):dataset.close()
    hook[0].remove()
    print('TRAINING_COMPLETE',str(output),flush=True)

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    main()
