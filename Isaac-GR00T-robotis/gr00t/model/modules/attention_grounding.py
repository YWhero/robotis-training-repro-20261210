"""Read a target point from a frozen Qwen image-conditional attention row."""

from contextvars import ContextVar

import numpy as np
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv


_capture_scope = ContextVar("attention_grounding_capture", default=None)


def prompt_image_attention(module, hidden, position_embeddings, queries, image_keys):
    """Use the same Q/K, RoPE and per-head softmax as the MaskKL supervisor."""
    shape = (*hidden.shape[:-1], -1, module.head_dim)
    q = module.q_norm(module.q_proj(hidden).view(shape)).transpose(1, 2)
    k = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    k = repeat_kv(k, module.num_key_value_groups)
    rows = []
    for sample, keys in enumerate(image_keys):
        scores = (
            q[sample, :, queries[sample]].float().unsqueeze(1) * k[sample, :, keys].float()
        ).sum(-1) * module.scaling
        rows.append(scores.softmax(-1).mean(0))
    return rows


def point_from_attention(grid, min_peak):
    """Return centered (x, y) and validity using the peak's connected component."""
    import cv2

    if not np.isfinite(grid).all():
        return (0.0, 0.0), False
    row, col = np.unravel_index(grid.argmax(), grid.shape)
    peak = grid[row, col]
    floor = min_peak / grid.size
    if peak < floor:
        return (0.0, 0.0), False
    support = grid >= max(0.5 * peak, floor)
    _, labels = cv2.connectedComponents(support.astype(np.uint8), connectivity=8)
    selected = labels == labels[row, col]
    ys, xs = np.nonzero(selected)
    weights = grid[selected]
    h, w = grid.shape
    x = float(2 * np.average(xs + 0.5, weights=weights) / w - 1)
    y = float(2 * np.average(ys + 0.5, weights=weights) / h - 1)
    return (x, y), True


def forward_with_attention_grounding(qwen, inputs, layer, min_peak):
    ids = inputs["input_ids"]
    valid = inputs["attention_mask"].bool()
    image_mask = ids.eq(qwen.config.image_token_id) & valid
    token_indices = torch.arange(ids.shape[1], device=ids.device)
    queries = token_indices.expand_as(ids).masked_fill(~valid, -1).amax(-1)
    merge = qwen.visual.spatial_merge_size
    grids = inputs["image_grid_thw"].tolist()
    if len(grids) != len(ids):
        raise ValueError("Attention grounding requires one image per prompt")
    keys = [row.nonzero().flatten() for row in image_mask]
    shapes = []
    for (t, gh, gw), image_keys in zip(grids, keys, strict=True):
        if t != 1 or gh <= 0 or gw <= 0 or gh % merge or gw % merge:
            raise ValueError("Invalid image grid for attention grounding")
        shapes.append((gh // merge, gw // merge))
        if len(image_keys) != gh * gw // merge**2:
            raise ValueError("Image grid and image token count differ")
    if (image_mask & (token_indices >= queries[:, None])).any():
        raise ValueError("The last prompt query must follow the image")

    rows = []
    scope = object()

    @torch.no_grad()
    def capture(module, args, kwargs):
        if _capture_scope.get() is scope:
            hidden = args[0] if args else kwargs["hidden_states"]
            position_embeddings = kwargs.get(
                "position_embeddings", args[1] if len(args) > 1 else None
            )
            rows.extend(prompt_image_attention(module, hidden, position_embeddings, queries, keys))

    handle = qwen.language_model.layers[layer].self_attn.register_forward_pre_hook(
        capture, with_kwargs=True
    )
    token = _capture_scope.set(scope)
    try:
        outputs = qwen(**inputs, output_hidden_states=True, use_cache=False)
    finally:
        _capture_scope.reset(token)
        handle.remove()
    if len(rows) != len(shapes):
        raise RuntimeError("The grounding attention layer did not run once per prompt")

    sizes = [h * w for h, w in shapes]
    values = torch.cat(rows).cpu().numpy()
    points, flags = zip(
        *(
            point_from_attention(row.reshape(shape), min_peak)
            for row, shape in zip(np.split(values, np.cumsum(sizes)[:-1]), shapes, strict=True)
        ),
        strict=True,
    )
    return outputs, {
        "grounding_xy": torch.tensor(points, dtype=torch.float32, device=ids.device),
        "grounding_valid": torch.tensor(flags, dtype=torch.bool, device=ids.device),
    }
