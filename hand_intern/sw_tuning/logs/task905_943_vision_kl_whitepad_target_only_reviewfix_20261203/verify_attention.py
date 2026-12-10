"""Score frozen LLM15 points under the previous action processor's image geometry."""

import importlib.util
import json
from pathlib import Path
import re

import cv2
import numpy as np
import torch

from gr00t.model.gr00t_n1d7.image_augmentations import build_image_transformations_albumentations
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from gr00t.model.modules.qwen3_backbone import Qwen3Backbone


RUN = Path(__file__).resolve().parent
TUNING = RUN.parents[1]
REPO = RUN.parents[3] / "Isaac-GR00T-robotis"
OUTPUTS = REPO / "outputs"
PRIOR = OUTPUTS / "whitepad_latent_mi01_35k_20261202/train"
VLM = TUNING / "checkpoints/vision" / f"{RUN.name}-vlm.safetensors"
CAMERA = "observation.images.rgb.cam_left_head"


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(grid, mask):
    height, width = grid.shape
    row, col = np.unravel_index(grid.argmax(), grid.shape)
    peak = float(grid[row, col])
    supported = grid >= max(0.5 * peak, 2.0 / grid.size)
    x, y = (col + 0.5) / width, (row + 0.5) / height
    valid = bool(supported[row, col])
    if valid:
        _, components = cv2.connectedComponents(supported.astype(np.uint8), connectivity=8)
        selected = components == components[row, col]
        ys, xs = np.nonzero(selected)
        weights = grid[selected]
        x = float(np.average(xs + 0.5, weights=weights) / width)
        y = float(np.average(ys + 0.5, weights=weights) / height)
    mask_h, mask_w = mask.shape
    pad_patch_coverage = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
    return {
        "grid_hw": [height, width],
        "peak_times_uniform": peak * grid.size,
        "visible_mask": bool(mask.any()),
        "pad_attention_mass": float(np.sum(grid * pad_patch_coverage)),
        "pad_area_fraction": float(mask.mean()),
        "argmax_on_pad": bool(mask[int((row + 0.5) * mask_h / height), int((col + 0.5) * mask_w / width)]),
        "component_point_on_pad": bool(valid and mask[int(y * mask_h), int(x * mask_w)]),
        "component_point_valid": valid,
        "component_xy": [x, y] if valid else None,
    }


def main():
    assert json.loads((RUN / "exit.json").read_text())["exit_code"] == 0
    cv2.setNumThreads(1)
    receipt = json.loads((RUN / "input_receipt.json").read_text())
    split = json.loads((OUTPUTS / "masked_sequence_20261120/data/receipt.json").read_text())
    config = json.loads((PRIOR / "experiment_cfg/final_model_config.json").read_text())
    attention = source_module(
        "vision_training_attention",
        TUNING / "Isaac-GR00T/gr00t/model/modules/attn_supervision.py",
    )
    overlay = source_module(
        "vision_overlay",
        OUTPUTS / "visionkl_ttg_20261125/runtime_support/gr00t/model/modules/vision_overlay.py",
    )
    kwargs = {"local_files_only": True, "trust_remote_code": True}
    processor = Gr00tN1d7Processor.from_pretrained(
        PRIOR / "processor", transformers_loading_kwargs=kwargs,
    )
    processor.eval()
    _, kl_eval = build_image_transformations_albumentations(
        image_target_size=None, image_crop_size=None, random_rotation_angle=0,
        color_jitter_params=None, shortest_image_edge=256, crop_fraction=0.9,
        letter_box_transform=False,
    )
    geometries = {"action_256_square": processor.eval_image_transform, "kl_short_edge_256": kl_eval}
    backbone = Qwen3Backbone(
        model_name=config["model_name"], select_layer=config["select_layer"],
        reproject_vision=config["reproject_vision"],
        use_flash_attention=config["use_flash_attention"], load_bf16=config["load_bf16"],
        transformers_loading_kwargs=kwargs,
    )
    backbone.model.config.use_cache = False
    backbone.model.language_model.config.use_cache = False
    backbone.restore_tactile_rotary_buffers()
    loaded = overlay.load_vlm_overlay(backbone, VLM)
    backbone.requires_grad_(False).to("cuda").eval()
    supervision = attention.LanguageAttnSupervisor(
        backbone.model.language_model, [15], backbone.model.config.image_token_id,
        backbone.model.visual.spatial_merge_size,
    )

    rows = []
    try:
        for task, input_data in zip(("905", "943"), receipt["datasets"], strict=True):
            root = Path(input_data["path"])
            info = json.loads((root / "meta/info.json").read_text())
            episodes = {
                item["episode_index"]: item
                for item in map(json.loads, (root / "meta/episodes.jsonl").read_text().splitlines())
            }
            for index in split[f"task{task}_validation_ids"]:
                episode = episodes[index]
                length = episode["length"]
                fields = dict(episode_chunk=index // info["chunks_size"], episode_index=index)
                video = root / info["video_path"].format(**fields, video_key=CAMERA)
                mask_path = root / info["mask_path"].format(**fields, mask_key=CAMERA)
                indices = [0, length // 4, length // 2, length - 1]
                with np.load(mask_path, allow_pickle=False) as archive:
                    masks = archive[input_data["mask_array"]][indices]
                captures = {geometry: [] for geometry in geometries}
                eval_masks = {geometry: [] for geometry in geometries}
                cap = cv2.VideoCapture(str(video))
                try:
                    for frame, mask in zip(indices, masks, strict=True):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                        decoded, bgr = cap.read()
                        assert decoded and bgr.shape[:2] == mask.shape, (video, frame)
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        instruction = episode["tasks"][0]
                        if processor.formalize_language:
                            instruction = re.sub(r"[^\w\s]", "", instruction.lower())
                        for geometry, transform in geometries.items():
                            result = transform(image=rgb, mask=mask.astype(np.uint8))
                            image = result["image"].transpose(2, 0, 1)[None]
                            captures[geometry].append(processor._apply_vlm_processing(image, instruction))
                            eval_masks[geometry].append(result["mask"] > 0)
                finally:
                    cap.release()
                for geometry, captures_for_geometry in captures.items():
                    batch = processor.collator(captures_for_geometry)["inputs"]
                    batch = {k: v.to("cuda") for k, v in batch.items()}
                    supervision.begin(batch)
                    try:
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                            backbone(batch)
                    finally:
                        supervision.end()
                    for i, (frame, mask) in enumerate(zip(indices, eval_masks[geometry], strict=True)):
                        _, gh, gw = map(int, batch["image_grid_thw"][i].tolist())
                        merge = supervision.merge_size
                        weights = supervision.received[15][i].float().cpu().numpy()
                        assert np.isfinite(weights).all() and np.isclose(weights.sum(), 1, atol=1e-4)
                        grid = weights.reshape(gh // merge, gw // merge)
                        rows.append({"task": task, "episode": index, "frame": frame,
                                     "sample_index": i, "geometry": geometry, **score(grid, mask)})
    finally:
        supervision.close()

    subsets = {}
    for geometry in geometries:
        for task in ("905", "943", "both"):
            samples = [r for r in rows if r["geometry"] == geometry and (task == "both" or r["task"] == task)]
            for phase, selected in (("all", samples), ("first_and_quarter", [r for r in samples if r["sample_index"] < 2])):
                visible = [r for r in selected if r["visible_mask"]]
                subsets[f"{geometry}/{task}/{phase}"] = {
                    "samples": len(selected), "mask_visible": len(visible),
                    "argmax_hits": sum(r["argmax_on_pad"] for r in visible),
                    "component_hits": sum(r["component_point_on_pad"] for r in visible),
                    "component_valid": sum(r["component_point_valid"] for r in selected),
                    "median_pad_attention_mass": float(np.median([r["pad_attention_mass"] for r in visible])) if visible else None,
                }
    report = {
        "scope": "Existing action-heldout episode IDs; the VLM training saw these episodes",
        "selection": "Four frames per episode: start, quarter, midpoint and final",
        "overlay_entries_loaded": loaded, "llm_layer_index": 15,
        "coordinates": "Normalized within each processor's transformed model image",
        "component_rule": "8-connected component of argmax above max(half peak, twice uniform), weighted center",
        "summary": subsets, "samples": rows,
    }
    (RUN / "attention_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(subsets, indent=2))


if __name__ == "__main__":
    main()
