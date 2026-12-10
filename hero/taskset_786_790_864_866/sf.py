"""Training-only Spatial Forcing for the local GR00T N1.7 experiment.

The frozen VGGT teacher and projection MLP are absent from the exported student.
"""

import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERO / "third_party/vggt"))
from vggt.heads.utils import create_uv_grid, position_grid_to_embed
from vggt.models.vggt import VGGT

VIEWS = 3
TEACHER_SIZE = 224  # 16x16 patches; keeps one MIG slice within memory.
TEACHER_DIM = 2048  # Concatenated frame and global VGGT features.
STUDENT_LAYER = 11  # Decoder layer 12 of the GR00T 16-layer truncated Qwen3 backbone.


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def load_teacher(weights, device):
    teacher = VGGT(enable_camera=False, enable_point=False, enable_depth=False,
                   enable_track=False)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    state = {key: value for key, value in state.items() if key.startswith("aggregator.")}
    missing, unexpected = teacher.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"VGGT aggregator mismatch: {missing}, {unexpected}")
    del state
    teacher = teacher.to(device=device, dtype=torch.bfloat16).eval()
    teacher.requires_grad_(False)
    return teacher


def install_processor_images(processor):
    """Attach the exact crop and view order used by Qwen to each training item."""
    original = processor._apply_vlm_processing

    def with_sf_images(images: np.ndarray, language: str):
        if images.shape[0] != VIEWS or images.shape[1] != 3 or images.dtype != np.uint8:
            raise ValueError(f"Unexpected SF camera tensor {images.shape} {images.dtype}")
        result = original(images, language)
        result["sf_images"] = np.ascontiguousarray(images)
        return result

    processor._apply_vlm_processing = with_sf_images
    return processor


def install_student_capture(model):
    layers = model.backbone.model.language_model.layers
    if len(layers) <= STUDENT_LAYER:
        raise ValueError(f"GR00T has only {len(layers)} decoder layers")

    def capture(_module, _inputs, output):
        model._sf_student_hidden = output[0] if isinstance(output, tuple) else output

    return layers[STUDENT_LAYER].register_forward_hook(capture)


class AlignmentProjector(nn.Module):
    def __init__(self, student_dim):
        super().__init__()
        self.norm = nn.LayerNorm(student_dim)
        self.fc1 = nn.Linear(student_dim, 2 * TEACHER_DIM)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(2 * TEACHER_DIM, TEACHER_DIM)
        for module in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(self.norm(x))))


@torch.no_grad()
def teacher_features(teacher, sf_images):
    if sf_images.ndim != 5 or sf_images.shape[1:3] != (VIEWS, 3):
        raise ValueError(f"Unexpected teacher image batch {tuple(sf_images.shape)}")
    batch, views, _, _, _ = sf_images.shape
    images = F.interpolate(sf_images.reshape(batch * views, *sf_images.shape[2:]).float() / 255.,
                           size=(TEACHER_SIZE, TEACHER_SIZE), mode="bilinear", align_corners=False)
    images = images.reshape(batch, views, 3, TEACHER_SIZE, TEACHER_SIZE)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features, first_patch = teacher.aggregator(images)
    patches = features[-1][:, :, first_patch:, :]
    side = TEACHER_SIZE // teacher.aggregator.patch_size
    if patches.shape != (batch, views, side * side, TEACHER_DIM):
        raise ValueError(f"Unexpected VGGT patch features {tuple(patches.shape)}")
    return patches.float().reshape(batch, views, side, side, TEACHER_DIM)


def alignment_loss(student_hidden, input_ids, image_grid_thw, image_token_id,
                   teacher_patches, projector, spatial_merge_size=2):
    """Match Qwen image tokens to each view's pooled VGGT geometry tokens."""
    batch = student_hidden.shape[0]
    if image_grid_thw.shape != (batch * VIEWS, 3):
        raise ValueError(f"Expected {batch * VIEWS} image grids, got {tuple(image_grid_thw.shape)}")
    if input_ids.shape[:2] != student_hidden.shape[:2]:
        raise ValueError("Qwen hidden states and input token positions disagree")
    mask = input_ids == image_token_id
    # Align image placeholders only; language projection wastes VRAM.
    projected = projector(student_hidden[mask].float())
    losses = []
    sample_offset = 0
    for sample in range(batch):
        sample_count = int(mask[sample].sum())
        student_image = projected[sample_offset:sample_offset + sample_count]
        sample_offset += sample_count
        offset = 0
        for view in range(VIEWS):
            time, height, width = (int(x) for x in image_grid_thw[sample * VIEWS + view])
            merge = spatial_merge_size
            if time != 1 or height % merge or width % merge:
                raise ValueError(f"Unsupported Qwen image grid {(time, height, width)}")
            target_h, target_w = height // merge, width // merge
            count = target_h * target_w
            student_view = student_image[offset:offset + count]
            if len(student_view) != count:
                raise ValueError("Qwen image token count disagrees with per-view grid")
            patch_map = teacher_patches[sample, view].permute(2, 0, 1).unsqueeze(0)
            target = F.interpolate(patch_map, size=(target_h, target_w), mode="bilinear",
                                   align_corners=False).squeeze(0).permute(1, 2, 0)
            uv = create_uv_grid(target_w, target_h, device=target.device, dtype=torch.float32)
            target = target + .1 * position_grid_to_embed(uv, TEACHER_DIM)
            similarity = F.cosine_similarity(student_view, target.reshape(count, TEACHER_DIM), dim=-1)
            losses.append(1 - similarity.mean())
            offset += count
        if offset != len(student_image):
            raise ValueError("Unassigned Qwen image tokens remain")
    if sample_offset != len(projected):
        raise ValueError("Unassigned projected Qwen image tokens remain")
    result = torch.stack(losses).mean()
    if not torch.isfinite(result):
        raise ValueError("Nonfinite Spatial Forcing loss")
    return result
