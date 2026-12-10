"""Explicit, process-local extensions for the holder experiments.

The historical launchers and shared repositories are not changed. Complete
standard GR00T weights/processors are saved; no adapter-only loading is needed.
"""
import json
import os
from pathlib import Path

import torch
from transformers import TrainerCallback

def vision_parameter_ids(model):
    # Qwen3's public .visual property aliases .model.visual in the pinned version.
    # Parameter identities avoid incorrect assumptions about named-module prefixes.
    return {id(p) for p in model.backbone.model.visual.parameters()}


def install_local_assets():
    """Resolve the already restored tokenizer locally, keeping saved model IDs portable.

    The pinned Transformers tokenizer's Mistral regex check queries model_info for
    Hub IDs even in offline mode; a real local directory avoids that metadata call.
    """
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as module
    local = Path(os.environ.get("HERO_ROOT",Path(__file__).resolve().parents[1])) / "models/Cosmos-Reason2-2B"
    if not (local / "config.json").is_file():
        raise FileNotFoundError(local)
    if getattr(module.build_processor, "_holder_local_assets", False):
        return
    original = module.build_processor
    def build_processor(model_name, transformers_loading_kwargs):
        if model_name == "nvidia/Cosmos-Reason2-2B":
            model_name = str(local)
        return original(model_name, transformers_loading_kwargs)
    build_processor._holder_local_assets = True
    module.build_processor = build_processor


def configure_images(processor, image_size):
    from gr00t.model.gr00t_n1d7.image_augmentations import build_image_transformations_albumentations
    processor.image_target_size = [image_size, image_size]
    processor.image_crop_size = [round(image_size * .95)] * 2
    processor.shortest_image_edge = image_size
    processor.crop_fraction = .95
    if not processor.use_albumentations:
        raise ValueError("This experiment requires the restored Albumentations processor")
    processor.train_image_transform, processor.eval_image_transform = build_image_transformations_albumentations(
        processor.image_target_size, processor.image_crop_size,
        processor.random_rotation_angle, processor.color_jitter_params,
        processor.shortest_image_edge, processor.crop_fraction,
        extra_augmentation_config=processor.extra_augmentation_config)
    return processor


def select_vision_tail(model, last_blocks):
    backbone = model.backbone
    backbone.requires_grad_(False)
    backbone.tune_llm = False
    backbone.tune_visual = bool(last_blocks)
    visual = backbone.model.visual
    blocks = visual.blocks
    if not 0 <= last_blocks <= len(blocks):
        raise ValueError(f"Invalid vision tail: {last_blocks} of {len(blocks)}")
    selected = []
    if last_blocks:
        for index in range(len(blocks) - last_blocks, len(blocks)):
            blocks[index].requires_grad_(True)
            selected.append(index)
        visual.merger.requires_grad_(True)
        # model.train() is called repeatedly by Trainer. Keep frozen vision
        # modules in eval while retaining autograd through the frozen LLM.
        def frozen_to_eval(module, inputs):
            if not module.training:
                return
            for index, block in enumerate(module.blocks):
                if index not in selected:
                    block.eval()
            for name in ("patch_embed", "deepstack_merger_list"):
                child = getattr(module, name, None)
                if child is not None:
                    child.eval()
        visual.register_forward_pre_hook(frozen_to_eval)
    vision_ids = vision_parameter_ids(model)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if any(name.startswith("backbone.") and id(parameter) not in vision_ids
           for name, parameter in model.named_parameters() if parameter.requires_grad):
        raise ValueError("Unexpected trainable language/backbone parameters")
    return {"vision_depth": len(blocks), "trainable_vision_blocks": selected,
            "train_main_visual_merger": bool(last_blocks),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "trainable_vision_parameters": sum(p.numel() for p in model.parameters()
                                               if p.requires_grad and id(p) in vision_ids),
            "trainable_parameter_names": trainable}


def optimizer_groups(model, decay_names, action_lr, vision_lr, weight_decay):
    grouped = {}
    vision_ids = vision_parameter_ids(model)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        vision = id(parameter) in vision_ids
        decay = name in decay_names
        tag = ("vision" if vision else "action") + ("_decay" if decay else "_no_decay")
        if tag not in grouped:
            grouped[tag] = {"params": [], "lr": vision_lr if vision else action_lr,
                            "weight_decay": weight_decay if decay else 0., "group_name": tag}
        grouped[tag]["params"].append(parameter)
    if not grouped:
        raise ValueError("No trainable parameters")
    return list(grouped.values())


class GradientAudit(TrainerCallback):
    def __init__(self, output_dir, expect_vision):
        self.output_dir = Path(output_dir)
        self.expect_vision = expect_vision
        self.done = False

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if self.done:
            return
        gradients = {"vision": 0, "action": 0}
        vision_ids = vision_parameter_ids(model)
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            if not parameter.requires_grad or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Invalid gradient: {name}")
            if name.startswith("backbone.") and id(parameter) not in vision_ids:
                raise RuntimeError(f"Frozen language path has a gradient: {name}")
            if torch.count_nonzero(parameter.grad).item():
                gradients["vision" if id(parameter) in vision_ids else "action"] += 1
        if not gradients["action"] or (self.expect_vision and not gradients["vision"]):
            raise RuntimeError(f"Missing required gradient paths: {gradients}")
        (self.output_dir / "first_step_gradient_audit.json").write_text(json.dumps(
            {"optimizer_step": state.global_step, "nonzero_gradient_tensors": gradients}, indent=2) + "\n")
        self.done = True


def install_extensions(recipe, vision_lr, skip_weight_saving=False):
    """Register only in this explicitly invoked training process."""
    install_local_assets()
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.data.dataset.factory import DatasetFactory
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline, convert_tensors_to_lists
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.model.registry import MODEL_REGISTRY
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.experiment import experiment

    class HolderPipeline(Gr00tN1d7Pipeline):
        def _create_model(self):
            model = super()._create_model()
            audit = select_vision_tail(model, recipe["vision_tail_blocks"])
            (self.save_cfg_dir / "trainable_modules.json").write_text(json.dumps(audit, indent=2) + "\n")
            return model

        def _create_dataset(self, save_cfg_dir):
            processor = Gr00tN1d7Processor.from_pretrained(
                self.config.training.start_from_checkpoint,
                modality_configs=self.config.data.modality_configs,
                state_dropout_prob=recipe["state_dropout"],
                model_name=self.model_config.model_name,
                model_type=self.model_config.backbone_model_type,
                max_action_horizon=self.model_config.action_horizon,
                use_relative_action=True, exclude_state=False, use_mean_std=False,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
                **self.transformers_loading_kwargs)
            # Explicitly reconstruct transforms: image overrides are ignored by
            # the original from_pretrained whitelist. Save these actual values.
            self.processor = configure_images(processor, recipe["image_size"])
            train_dataset, evaluation = DatasetFactory(self.config).build(self.processor)
            (save_cfg_dir / "dataset_statistics.json").write_text(json.dumps(
                convert_tensors_to_lists(train_dataset.get_dataset_statistics()), indent=2) + "\n")
            (save_cfg_dir / "actual_image_settings.json").write_text(json.dumps(
                {name: getattr(processor, name) for name in
                 ["image_target_size", "image_crop_size", "shortest_image_edge", "crop_fraction",
                  "color_jitter_params", "state_dropout_prob"]}, indent=2) + "\n")
            return train_dataset, evaluation

    class HolderTrainer(Gr00tTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(GradientAudit(self.args.output_dir, bool(recipe["vision_tail_blocks"])))

        def create_optimizer(self):
            if self.optimizer is None:
                groups = optimizer_groups(self.model, set(self.get_decay_parameter_names(self.model)),
                                          self.args.learning_rate, vision_lr, self.args.weight_decay)
                self.optimizer = torch.optim.AdamW(groups,
                    betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon)
                metadata = [{key: value for key, value in group.items() if key != "params"} |
                            {"parameters": sum(p.numel() for p in group["params"])} for group in groups]
                (Path(self.args.output_dir) / "optimizer_groups.json").write_text(json.dumps(metadata, indent=2) + "\n")
            return self.optimizer

        def save_model(self, *args, **kwargs):
            if not skip_weight_saving:
                return super().save_model(*args, **kwargs)

    MODEL_REGISTRY[Gr00tN1d7Config] = HolderPipeline
    experiment.Gr00tTrainer = HolderTrainer
