"""Train only the final retained language attention Q/K projections and norms.
Vision tower, embeddings, MLPs, V/O projections, other layers and action expert
remain frozen. This is multimodal self-attention, not a separate cross-attention.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import REPO, ROOT, WORK, DATA, BASE, ENTITY, PROJECT, write, digest, power2
import cv2
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from safetensors import safe_open
from transformers import AutoModel
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from attention import LanguageAttnSupervisor, mask_to_targets
import wandb

p=argparse.ArgumentParser()
p.add_argument('--base',type=Path,required=True)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--batch',type=power2,default=32)
p.add_argument('--seconds',type=float,default=43200)
p.add_argument('--probe-steps',type=int,default=0)
a=p.parse_args()

class Inputs:
    def __init__(self,processor):
        self.processor=processor
        self.records=json.loads((DATA/'mask_records.json').read_text())
        self.train=[r for r in self.records if r['split']=='train']
        self.validation=[(r,f) for r in self.records if r['split']=='validation' for f in (0,r['frames']//2,r['frames']-1)]
        self.rng=random.Random(20261120)
    @lru_cache(maxsize=2)
    def masks(self,path):
        # Cache only the small token-target geometry; never retain native 720p stacks.
        with np.load(path) as z:
            src=z['arr_0']
            return np.stack([cv2.resize(m.astype(np.float32),(256,256),interpolation=cv2.INTER_AREA) for m in src])
    def batch(self,pairs):
        features=[]; masks=[]
        for r,f in pairs:
            cap=cv2.VideoCapture(r['video'])
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                ok,img=cap.read()
                if not ok: raise RuntimeError(f'Video decode failed {r["video"]}:{f}')
            finally: cap.release()
            rgb=cv2.cvtColor(cv2.resize(img,(256,256)),cv2.COLOR_BGR2RGB)
            side='right' if r['task']==905 else 'left'
            text=f'Use the {side} hand to pick up a white sanitary pad from the box and hold it.'
            if self.processor.formalize_language: text=re.sub(r'[^\w\s]','',text.lower())
            features.append(self.processor._apply_vlm_processing(rgb.transpose(2,0,1)[None],text))
            masks.append(torch.from_numpy(self.masks(r['mask'])[f]))
        batch=self.processor.collator(features)['inputs']
        batch={k:v.cuda() for k,v in batch.items()}
        targets=mask_to_targets(masks,batch['image_grid_thw'].cpu(),2).cuda()
        return batch,targets
    def training(self):
        r=self.rng.choices(self.train,weights=[r['frames'] for r in self.train],k=1)[0]
        masks=self.masks(r['mask'])
        valid=np.flatnonzero(masks.sum((1,2))>0).tolist()
        if not valid: raise RuntimeError(f'No foreground in {r["mask"]}')
        return self.batch([(r,self.rng.choice(valid)) for _ in range(a.batch)])

def main():
    if a.run.exists(): raise FileExistsError(a.run)
    a.run.mkdir(parents=True)
    torch.manual_seed(20261120)
    # Same local tokenizer routing as action training.
    import train_task905_ttg as old
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing
    orig=processing.build_processor
    processing.build_processor=lambda name,kwargs: orig(str(old.COSMOS) if name=='nvidia/Cosmos-Reason2-2B' else name,kwargs)
    model=AutoModel.from_pretrained(a.base,local_files_only=True,transformers_loading_kwargs={'local_files_only':True},tune_llm=False,tune_visual=False).cuda()
    model.eval(); model.requires_grad_(False)
    language=model.backbone.model.model.language_model
    layer=len(language.layers)-1
    parts=('q_proj','k_proj','q_norm','k_norm')
    for name in parts: getattr(language.layers[layer].self_attn,name).requires_grad_(True)
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert params and all(f'.layers.{layer}.self_attn.' in n and any(f'.{part}.' in n for part in parts) for n in params)
    initial={n:p.detach().cpu().clone() for n,p in params.items()}
    # Hash every frozen tensor before/after the finite probe/full training.
    def frozen_digest():
        import hashlib
        h=hashlib.sha256()
        for n,p in model.named_parameters():
            if not p.requires_grad:
                h.update(n.encode()); h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    frozen=frozen_digest()
    processor=Gr00tN1d7Processor.from_pretrained(a.base,local_files_only=True)
    processor.eval()
    assert not processor.letter_box_transform
    data=Inputs(processor)
    supervisor=LanguageAttnSupervisor(language,[layer],model.backbone.model.config.image_token_id,2)
    optimizer=torch.optim.AdamW(list(params.values()),lr=1e-5,weight_decay=1e-5,foreach=False)
    def loss(batch,targets):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            supervisor.forward_qk_only(lambda inputs: model.backbone.model(**inputs, use_cache=False, output_hidden_states=True),batch)
            return supervisor.loss(targets)
    def evaluate():
        vals=[]
        for r,f in data.validation:
            batch,targets=data.batch([(r,f)])
            if targets.clamp_min(0).sum()==0: continue
            val=loss(batch,targets)
            assert torch.isfinite(val)
            vals.append(float(val.detach()))
        if not vals: raise RuntimeError('Empty validation masks')
        return sum(vals)/len(vals)
    write(a.run/'scope.json',dict(base=str(a.base),layer=layer,trainable=list(params),frozen_sha256=frozen,objective='KL(mask coverage distribution || last prompt query image-conditional attention)',mask_scope='target-and-hand',batch=a.batch,duration_seconds=a.seconds))
    run=None if a.probe_steps else wandb.init(entity=ENTITY,project=PROJECT,name='stage2-mask-qk-12h',config=json.loads((a.run/'scope.json').read_text()))
    if run: write(a.run/'wandb.json',dict(id=run.id,url=run.url))
    best=float('inf'); step=0
    torch.cuda.reset_peak_memory_stats(); started=time.monotonic()
    while True:
        batch,targets=data.training()
        optimizer.zero_grad(set_to_none=True)
        value=loss(batch,targets)
        if not torch.isfinite(value): raise RuntimeError('Nonfinite KL loss')
        value.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.0,error_if_nonfinite=True)
        assert norm>0
        optimizer.step(); step+=1
        elapsed=time.monotonic()-started
        done=step>=a.probe_steps if a.probe_steps else elapsed>=a.seconds
        metrics=dict(step=step,loss=float(value.detach()),elapsed_seconds=elapsed,batch=a.batch,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,free_gib=torch.cuda.mem_get_info()[0]/2**30)
        if step==1 or step%100==0 or done:
            val=evaluate(); metrics['validation/loss']=val
            if val<best:
                best=val
                temp=a.run/'best.pending'; temp.mkdir()
                weights={n:p.detach().cpu().contiguous() for n,p in model.backbone.state_dict().items()}
                assert all(torch.isfinite(v).all() for v in weights.values())
                save_file(weights,str(temp/'vlm.safetensors'))
                with safe_open(temp/'vlm.safetensors',framework='pt') as saved:
                    assert set(saved.keys())==set(weights)
                    for name in params:
                        key=name.removeprefix('backbone.')
                        assert torch.equal(saved.get_tensor(key),weights[key])
                torch.save(dict(optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),sampler_rng=data.rng.getstate(),step=step,elapsed_seconds=elapsed),temp/'training.pt')
                processor.save_pretrained(temp/'processor')
                write(temp/'complete.json',dict(step=step,validation_loss=val,base=str(a.base),trainable=list(params),weight_tensors=len(weights)))
                del weights
                current=a.run/'best'; previous=a.run/'best.previous'
                if current.exists(): current.rename(previous)
                temp.rename(current)
                if previous.exists(): shutil.rmtree(previous)
                write(a.run/'best.json',dict(path=str(current.resolve()),step=step,validation_loss=val))
        metrics['best_validation_loss']=best
        write(a.run/'progress.json',metrics)
        if run: run.log(metrics,step=step)
        print(json.dumps(metrics),flush=True)
        if done: break
    assert frozen_digest()==frozen,'Frozen weights changed'
    assert any(not torch.equal(initial[n],p.detach().cpu()) for n,p in params.items())
    write(a.run/'completion.json',dict(state='completed',step=step,elapsed_seconds=time.monotonic()-started,best_validation_loss=best,frozen_unchanged=True))
    supervisor.close()
    if run: run.finish()

if __name__=='__main__':
    try: main()
    except BaseException as exc:
        oom=isinstance(exc,torch.cuda.OutOfMemoryError) or 'cuda out of memory' in str(exc).lower()
        write(a.run/'failure.json',dict(kind='cuda_oom' if oom else type(exc).__name__,message=str(exc)))
        raise SystemExit(42) if oom else exc
