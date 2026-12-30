"""SH5 three-camera action training configuration."""

import os
from pathlib import Path
from gr00t.configs.base_config import get_default_config
from gr00t.experiment.launch_finetune import load_modality_config
from common import BASE, DATA

REPO = Path(__file__).resolve().parents[1]
COSMOS = Path(os.environ["GROOT_COSMOS"])


def config(run, batch=128, steps=35000, interval=5000, probe=False):
    cfg = get_default_config()
    cfg.load_config_path = None
    cfg.load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        "dataset_paths": [str(DATA / "train")],
                        "mix_ratio": 1.0,
                        "embodiment_tag": "new_embodiment",
                    }
                ],
            }
        }
    )
    mods, touch = load_modality_config(
        str(REPO / "configs/sh5_action.py"),
        embodiment_tag="new_embodiment",
        use_tactile=True,
    )
    if mods["video"].modality_keys != [
        "cam_left_head",
        "cam_left_wrist",
        "cam_right_wrist",
    ]:
        raise ValueError("Expected head, left wrist, right wrist in that order")
    cfg.data.modality_configs = {"new_embodiment": mods}
    for key, value in {
        **touch,
        "use_ttg": True,
        "use_latent_mode": True,
        "latent_mode_dim": 32,
        "latent_mode_std": 0.25,
        "latent_mi_weight": 0.1,
        "ttg_scale": 1000.0,
        "ttg_loss_weight": 0.1,
        "ttg_huber_beta": 0.1,
        "tune_llm": False,
        "tune_visual": False,
        "tune_projector": True,
        "tune_diffusion_model": True,
        "state_dropout_prob": 0.0,
        "load_bf16": False,
        "reproject_vision": False,
        "model_name": "nvidia/Cosmos-Reason2-2B",
        "backbone_trainable_params_fp32": True,
        "use_relative_action": True,
        "use_percentiles": True,
        "color_jitter_params": {},
        "extra_augmentation_config": None,
        "action_horizon": 40,
        "image_target_size": (256, 256),
        "image_crop_size": (256, 256),
        "letter_box_transform": False,
    }.items():
        setattr(cfg.model, key, value)
    for key, value in dict(
        experiment_name=None,
        start_from_checkpoint=str(BASE),
        optim="adamw_torch",
        global_batch_size=batch,
        gradient_accumulation_steps=1,
        dataloader_num_workers=2,
        learning_rate=2e-5,
        output_dir=str(run),
        save_steps=interval,
        # Keep previous checkpoint until the new one passes integrity checks.
        save_total_limit=100000,
        num_gpus=1,
        use_wandb=False,
        max_steps=steps,
        weight_decay=1e-5,
        warmup_ratio=0.0 if probe else min(0.05, 1000 / steps),
        logging_steps=1 if probe else 10,
        warmup_steps=0,
        save_only_model=False,
        transformers_local_files_only=True,
        tf32=True,
        bf16=True,
    ).items():
        setattr(cfg.training, key, value)
    cfg.data.shard_size = max(256, batch * 2)
    cfg.data.episode_sampling_rate = 0.1
    cfg.data.allow_padding = True
    return cfg
