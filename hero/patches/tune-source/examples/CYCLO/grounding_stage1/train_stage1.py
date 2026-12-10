#!/usr/bin/env python3
"""Train a configurable range of visual blocks and a grounding head."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import tempfile
import cv2
from decord import VideoReader, cpu
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

EXPECTED_VISUAL_BLOCKS = 24

def resolve_visual_blocks(start:int,end:int,total:int=EXPECTED_VISUAL_BLOCKS):
    if not 1<=start<=end<=total:
        raise ValueError(
            f"Invalid trainable visual block range {start}-{end}; expected 1 <= start <= end <= {total}")
    numbers=tuple(range(start,end+1))
    return numbers,tuple(number-1 for number in numbers)

def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,prefix=f".{path.name}.",
        suffix=".tmp",delete=False,encoding="utf-8") as handle:
        tmp=Path(handle.name)
        json.dump(payload,handle,ensure_ascii=False,indent=2)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp,path)

def letterbox(image: np.ndarray, mask: np.ndarray, size: int):
    h,w=image.shape[:2]
    scale=min(size/w,size/h)
    nw,nh=max(1,int(round(w*scale))),max(1,int(round(h*scale)))
    resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA)
    resized_mask=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST)
    canvas=np.zeros((size,size,3),dtype=np.uint8)
    target=np.zeros((size,size),dtype=np.uint8)
    x=(size-nw)//2; y=(size-nh)//2
    canvas[y:y+nh,x:x+nw]=resized
    target[y:y+nh,x:x+nw]=resized_mask
    return canvas,target

class GroundingFrames(Dataset):
    def __init__(self,dataset:Path,rows:list[dict],image_size:int):
        self.dataset=dataset; self.rows=rows; self.image_size=image_size
        self.mask_cache={}
    def __len__(self): return len(self.rows)
    def _mask(self,path:Path):
        key=str(path)
        if key not in self.mask_cache:
            with np.load(path) as payload: self.mask_cache[key]=payload["arr_0"]
            if len(self.mask_cache)>8: self.mask_cache.pop(next(iter(self.mask_cache)))
        return self.mask_cache[key]
    def __getitem__(self,index):
        row=self.rows[index]
        video=self.dataset/row["video_path"]
        reader=VideoReader(str(video),ctx=cpu(0),num_threads=1)
        frame_index=int(row["frame_index"])
        if frame_index<0 or frame_index>=len(reader):
            raise RuntimeError(f"Decode failed: {video} frame={frame_index}")
        rgb=reader[frame_index].asnumpy()
        masks=self._mask(self.dataset/row["mask_path"])
        if len(masks)!=len(reader):
            raise RuntimeError(f"Mask/video frame mismatch: {row['mask_path']}")
        mask=masks[int(row["frame_index"])]
        if np.any(mask==255) or not np.any(mask==1):
            raise RuntimeError(f"Manifest references invalid mask: {row}")
        rgb,mask=letterbox(rgb,(mask==1).astype(np.uint8),self.image_size)
        return {"image":rgb,"mask":mask,"row":row}

def collate(batch):
    return {"images":[item["image"] for item in batch],
            "masks":torch.from_numpy(np.stack([item["mask"] for item in batch])).float(),
            "rows":[item["row"] for item in batch]}

class Stage1Grounder(nn.Module):
    def __init__(self,visual:nn.Module,spatial_merge_size:int,out_hidden_size:int):
        super().__init__(); self.visual=visual; self.spatial_merge_size=spatial_merge_size
        self.grounding_head=nn.Sequential(nn.LayerNorm(out_hidden_size),
            nn.Linear(out_hidden_size,512),nn.GELU(),nn.Linear(512,1))
    def forward(self,pixel_values,image_grid_thw):
        merged,_=self.visual(pixel_values,grid_thw=image_grid_thw)
        merge=self.spatial_merge_size
        counts=[int((t*h*w).item())//(merge*merge) for t,h,w in image_grid_thw]
        if sum(counts)!=merged.shape[0]:
            raise RuntimeError(f"image_grid_thw/spatial_merge mismatch {counts} vs {merged.shape}")
        logits=self.grounding_head(merged).squeeze(-1)
        return list(torch.split(logits,counts))

def load_visual(repo_id:str,processor_id:str,cache_dir:str|None,block_indices:tuple[int,...]):
    cfg=AutoConfig.from_pretrained(processor_id,cache_dir=cache_dir)
    cfg.vision_config._attn_implementation="sdpa"
    visual=Qwen3VLVisionModel(cfg.vision_config)
    shard=hf_hub_download(repo_id,"model-00001-of-00002.safetensors",cache_dir=cache_dir)
    prefix="backbone.model.model.visual."
    state={}
    with safe_open(shard,framework="pt",device="cpu") as handle:
        for key in handle.keys():
            if key.startswith(prefix): state[key[len(prefix):]]=handle.get_tensor(key)
    missing,unexpected=visual.load_state_dict(state,strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Visual checkpoint mismatch missing={missing} unexpected={unexpected}")
    if len(visual.blocks)!=EXPECTED_VISUAL_BLOCKS:
        raise RuntimeError(
            f"Expected {EXPECTED_VISUAL_BLOCKS} visual blocks, found {len(visual.blocks)}")
    visual.requires_grad_(False)
    for index in block_indices: visual.blocks[index].requires_grad_(True)
    return visual,cfg.vision_config,str(shard)

def targets_for_grids(masks,grids,merge,device):
    if len(masks)!=len(grids):
        raise RuntimeError(f"image token/bbox target count mismatch: {len(grids)} != {len(masks)}")
    targets=[]
    for mask,(t,h,w) in zip(masks,grids):
        t,h,w=int(t),int(h),int(w)
        if t!=1 or h%merge or w%merge:
            raise RuntimeError(f"Invalid image_grid_thw={t,h,w} merge={merge}")
        target=F.interpolate(mask[None,None].to(device),size=(h//merge,w//merge),mode="area")
        targets.append((target[0,0]>=0.20).float().reshape(-1))
    return targets

def grounding_loss(logits,targets):
    pieces=[]; dices=[]
    for pred,target in zip(logits,targets):
        if pred.numel()!=target.numel():
            raise RuntimeError(f"image token and target cells differ: {pred.numel()} != {target.numel()}")
        pos=target.sum(); neg=target.numel()-pos
        weight=(neg/(pos+1e-6)).clamp(1,20)
        bce=F.binary_cross_entropy_with_logits(pred.float(),target.float(),pos_weight=weight)
        prob=pred.float().sigmoid()
        dice=1-(2*(prob*target).sum()+1)/((prob+target).sum()+1)
        pieces.append(bce+dice); dices.append(dice)
    return torch.stack(pieces).mean(),torch.stack(dices).mean()

def iou_from_logits(pred,target):
    binary=pred.sigmoid()>=0.5; truth=target>=0.5
    inter=(binary&truth).sum().float(); union=(binary|truth).sum().float()
    return float(((inter+1e-6)/(union+1e-6)).item())

def render_prediction(image,mask,pred,grid_h,grid_w,path):
    heat=pred.sigmoid().detach().float().cpu().reshape(grid_h,grid_w).numpy()
    heat=cv2.resize(heat,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
    rgb=image.copy(); gt=mask.astype(bool); pd=heat>=0.5
    overlay=rgb.copy(); overlay[gt]=[0,255,0]; overlay[pd]=[255,0,0]; overlay[gt&pd]=[255,255,0]
    out=cv2.addWeighted(rgb,0.55,overlay,0.45,0)
    cv2.putText(out,"GT green | pred red | overlap yellow",(12,28),
        cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2,cv2.LINE_AA)
    path.parent.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(path),cv2.cvtColor(out,cv2.COLOR_RGB2BGR))

@torch.no_grad()
def validate(model,loader,processor,device,dtype,merge,output_dir,step,max_batches):
    model.eval(); ious=[]; losses=[]; overlays=defaultdict(int)
    for batch_idx,batch in enumerate(loader):
        if batch_idx>=max_batches: break
        proc=processor.image_processor(images=[Image.fromarray(x) for x in batch["images"]],
            return_tensors="pt")
        grids=proc["image_grid_thw"]
        if len(grids)!=len(batch["rows"]): raise RuntimeError("image_grid_thw batch alignment failure")
        pixels=proc["pixel_values"].to(device=device,dtype=dtype)
        grids=grids.to(device)
        logits=model(pixels,grids)
        targets=targets_for_grids(batch["masks"],grids,merge,device)
        loss,_=grounding_loss(logits,targets); losses.append(float(loss))
        for i,(pred,target,row) in enumerate(zip(logits,targets,batch["rows"])):
            ious.append(iou_from_logits(pred,target))
            camera=row["camera"]
            if overlays[camera]<2:
                gh=int(grids[i,1].item())//merge; gw=int(grids[i,2].item())//merge
                render_prediction(batch["images"][i],batch["masks"][i].numpy(),pred,gh,gw,
                    output_dir/"validation_overlays"/f"step_{step:06d}"/camera/
                    f"episode_{row['episode_index']:06d}_frame_{row['frame_index']:06d}.jpg")
                overlays[camera]+=1
    model.train()
    if not ious: raise RuntimeError("Validation produced no samples")
    return {"loss":float(np.mean(losses)),"mean_iou":float(np.mean(ious)),
            "iou_at_0_5":float(np.mean(np.asarray(ious)>=0.5)),"samples":len(ious)}

def parameter_audit(model):
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable,frozen

def gradient_audit(model,block_numbers,block_indices):
    block_norms={}
    for number,index in zip(block_numbers,block_indices):
        grads=[p.grad.detach().float().norm() for p in model.visual.blocks[index].parameters()
               if p.requires_grad and p.grad is not None]
        block_norms[str(number)]=float(torch.stack(grads).norm()) if grads else 0.0
    head=[p.grad.detach().float().norm() for p in model.grounding_head.parameters() if p.grad is not None]
    frozen_with_grad=[name for name,p in model.named_parameters() if not p.requires_grad and p.grad is not None]
    head_norm=float(torch.stack(head).norm()) if head else 0.0
    if any(value<=0 or not math.isfinite(value) for value in block_norms.values()):
        raise RuntimeError(f"Trainable visual block missing/nonfinite gradient: {block_norms}")
    if head_norm<=0 or not math.isfinite(head_norm):
        raise RuntimeError(f"Grounding head missing/nonfinite gradient: {head_norm}")
    if frozen_with_grad:
        raise RuntimeError(f"Frozen parameters received gradients: {frozen_with_grad[:10]}")
    return {"visual_block_grad_norms":block_norms,"grounding_head_grad_norm":head_norm,
            "frozen_parameters_with_grad":frozen_with_grad}

def load_resume_checkpoint(path,model,optimizer,device,block_indices):
    payload=torch.load(path,map_location="cpu",weights_only=False)
    if payload.get("stage")!="grounding_stage1":
        raise RuntimeError(f"Not a Stage-1 grounding checkpoint: {path}")
    if tuple(payload.get("visual_block_indices",()))!=block_indices:
        raise RuntimeError(f"Visual block mismatch in resume checkpoint: {path}")
    visual_state=payload["visual_state_dict"]
    for index in block_indices:
        prefix=f"visual.blocks.{index}."
        block_state={key[len(prefix):]:value for key,value in visual_state.items()
                     if key.startswith(prefix)}
        model.visual.blocks[index].load_state_dict(block_state,strict=True)
    model.grounding_head.load_state_dict(payload["grounding_head_state_dict"],strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    for state in optimizer.state.values():
        for key,value in state.items():
            if torch.is_tensor(value): state[key]=value.to(device)
    return payload

def save_checkpoint(path,model,optimizer,args,step,initial_loss,final_loss,validation,
                    grad_report,block_numbers,block_indices):
    selected={f"visual.blocks.{index}.{name}":tensor.detach().cpu()
        for index in block_indices
        for name,tensor in model.visual.blocks[index].state_dict().items()}
    payload={"stage":"grounding_stage1","step":step,
        "visual_block_numbers":list(block_numbers),
        "visual_block_indices":list(block_indices),
        "visual_state_dict":selected,
        "grounding_head_state_dict":{k:v.detach().cpu()
            for k,v in model.grounding_head.state_dict().items()},
        "optimizer_state_dict":optimizer.state_dict(),
        "config":vars(args),"initial_loss":initial_loss,"final_loss":final_loss,
        "validation":validation,"gradient_audit":grad_report}
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(f".{path.name}.tmp")
    torch.save(payload,temporary)
    os.replace(temporary,path)
    loaded=torch.load(path,map_location="cpu",weights_only=False)
    if loaded["step"]!=step: raise RuntimeError("Checkpoint round-trip failed")
    return path

def main(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for Stage 1")
    device=torch.device("cuda"); dtype=torch.bfloat16
    block_numbers,block_indices=resolve_visual_blocks(
        args.trainable_block_start,args.trainable_block_end)
    print(f"Trainable visual blocks (one-based): {block_numbers}",flush=True)
    dataset=args.dataset.resolve(); args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(line) for line in (dataset/"meta/grounding_manifest.jsonl").read_text().splitlines() if line]
    cameras=sorted({row["camera"] for row in rows})
    if cameras!=["cam_left_head","cam_left_wrist","cam_right_wrist"]:
        raise RuntimeError(f"Unexpected cameras: {cameras}")
    val_start=max(row["episode_index"] for row in rows)-args.val_episodes+1
    train_rows=[row for row in rows if row["episode_index"]<val_start]
    val_rows=sorted((row for row in rows if row["episode_index"]>=val_start), key=lambda row: (row["episode_index"], row["frame_index"], row["camera"]))
    train_ds=GroundingFrames(dataset,train_rows,args.image_size)
    val_ds=GroundingFrames(dataset,val_rows,args.image_size)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,
        num_workers=args.num_workers,collate_fn=collate,pin_memory=True,drop_last=True)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,
        num_workers=0,collate_fn=collate)
    processor=AutoProcessor.from_pretrained(args.processor_id,cache_dir=args.cache_dir)
    visual,vision_cfg,shard=load_visual(
        args.base_repo,args.processor_id,args.cache_dir,block_indices)
    model=Stage1Grounder(visual,int(vision_cfg.spatial_merge_size),
        int(vision_cfg.out_hidden_size)).to(device=device,dtype=dtype)
    trainable,frozen=parameter_audit(model)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,weight_decay=args.weight_decay)
    metrics_path=args.output_dir/"train_metrics.jsonl"
    validation_path=args.output_dir/"validation_metrics.jsonl"
    start_step=0; resume_payload=None
    if args.resume_checkpoint is not None:
        resume_payload=load_resume_checkpoint(
            args.resume_checkpoint.resolve(),model,optimizer,device,block_indices)
        start_step=int(resume_payload["step"])
        if start_step>=args.max_steps:
            raise RuntimeError(
                f"Resume step {start_step} must be below max_steps {args.max_steps}")
        print(f"Resumed {args.resume_checkpoint} at optimizer step {start_step}",flush=True)
    else:
        metrics_path.write_text("",encoding="utf-8")
        validation_path.write_text("",encoding="utf-8")
    initial_val=validate(model,val_loader,processor,device,dtype,model.spatial_merge_size,
        args.output_dir,start_step,args.val_batches)
    with validation_path.open("a",encoding="utf-8") as handle:
        handle.write(json.dumps({"step":start_step,**initial_val})+"\n")
    initial_loss=resume_payload.get("initial_loss") if resume_payload else None
    final_loss=resume_payload.get("final_loss") if resume_payload else None
    grad_report=None
    iterator=iter(train_loader)
    last_val=initial_val
    last_checkpoint=None
    for step in range(start_step+1,args.max_steps+1):
        try: batch=next(iterator)
        except StopIteration:
            iterator=iter(train_loader); batch=next(iterator)
        proc=processor.image_processor(images=[Image.fromarray(x) for x in batch["images"]],
            return_tensors="pt")
        grids=proc["image_grid_thw"]
        if len(grids)!=len(batch["rows"]): raise RuntimeError("image_grid_thw/target count mismatch")
        pixels=proc["pixel_values"].to(device=device,dtype=dtype)
        grids=grids.to(device)
        targets=targets_for_grids(batch["masks"],grids,model.spatial_merge_size,device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=dtype):
            logits=model(pixels,grids)
            loss,dice=grounding_loss(logits,targets)
        if not torch.isfinite(loss): raise RuntimeError(f"L_grounding nonfinite at step {step}: {loss}")
        loss.backward()
        if step==start_step+1:
            grad_report=gradient_audit(model,block_numbers,block_indices)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
        optimizer.step()
        final_loss=float(loss.detach())
        if initial_loss is None: initial_loss=final_loss
        record={"step":step,"L_grounding":final_loss,"dice_loss":float(dice.detach()),
                "finite":math.isfinite(final_loss),"lr":optimizer.param_groups[0]["lr"]}
        with metrics_path.open("a",encoding="utf-8") as handle:
            handle.write(json.dumps(record)+"\n")
        if step==start_step+1 or step%10==0: print(json.dumps(record),flush=True)
        should_validate=(args.validation_steps>0 and step%args.validation_steps==0) or step==args.max_steps
        if should_validate:
            last_val=validate(model,val_loader,processor,device,dtype,
                model.spatial_merge_size,args.output_dir,step,args.val_batches)
            with validation_path.open("a",encoding="utf-8") as handle:
                handle.write(json.dumps({"step":step,**last_val})+"\n")
            print(json.dumps({"step":step,"validation":last_val}),flush=True)
        should_save=(args.save_steps>0 and step%args.save_steps==0) or step==args.max_steps
        if should_save:
            last_checkpoint=save_checkpoint(
                args.output_dir/f"stage1_step_{step:06d}.pt",model,optimizer,args,step,
                initial_loss,final_loss,last_val,grad_report,block_numbers,block_indices)
            print(f"Saved checkpoint: {last_checkpoint}",flush=True)
    final_val=last_val
    checkpoint=last_checkpoint
    summary={"dataset":str(dataset),"cameras":cameras,
        "visual_blocks":list(block_numbers),"visual_block_indices":list(block_indices),
        "visual_merger_trainable":any(
            p.requires_grad for name,p in model.visual.named_parameters() if "merger" in name),
        "spatial_merge_size":model.spatial_merge_size,"trainable_parameters":trainable,
        "frozen_parameters":frozen,"initial_loss":initial_loss,"final_loss":final_loss,
        "initial_validation":initial_val,"final_validation":final_val,
        "gradient_audit":grad_report,"optimizer_steps":args.max_steps,
        "resumed_from":str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "resume_start_step":start_step,
        "checkpoint":str(checkpoint),"base_visual_shard":shard,
        "train_samples":len(train_ds),"validation_samples":len(val_ds)}
    atomic_json(args.output_dir/"stage1_summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--base-repo",default="nvidia/GR00T-N1.7-3B")
    p.add_argument("--processor-id",default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--cache-dir",default=None)
    p.add_argument("--max-steps",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--num-workers",type=int,default=2)
    p.add_argument("--image-size",type=int,default=448)
    p.add_argument("--val-episodes",type=int,default=9)
    p.add_argument("--val-batches",type=int,default=12)
    p.add_argument("--learning-rate",type=float,default=2e-5)
    p.add_argument("--weight-decay",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--trainable-block-start",type=int,default=18,
        help="First trainable visual block, one-based and inclusive")
    p.add_argument("--trainable-block-end",type=int,default=24,
        help="Last trainable visual block, one-based and inclusive")
    p.add_argument("--save-steps",type=int,default=0,
        help="Save a resumable checkpoint every N optimizer steps; 0 saves only at max_steps")
    p.add_argument("--validation-steps",type=int,default=0,
        help="Run validation/overlays every N optimizer steps; 0 runs only at max_steps")
    p.add_argument("--resume-checkpoint",type=Path,default=None,
        help="Resume model and optimizer state; max_steps is the total target step")
    return p.parse_args()
if __name__=="__main__": main(parse_args())
