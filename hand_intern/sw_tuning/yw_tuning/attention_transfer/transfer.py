"""Action attention transfer for an explicitly attached GR00T N1.7 model instance."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb,
    repeat_kv,
)


def important_region(teacher, image_keys, fraction):
    values, order = teacher.sort(dim=-1, descending=True, stable=True)
    selected = (values.cumsum(-1) - values) < fraction
    region = torch.zeros_like(image_keys).scatter(1, order, selected) & image_keys
    mass = (teacher * region).sum(-1).clamp(max=1)
    return region, mass


def apply_floor(scores, native, region, image_keys, mass, valid):
    """Project each eligible query/head onto the two-region mass constraint."""
    inside = region[:, None, None, :]
    outside = image_keys[:, None, None, :] & ~inside

    def conditional(mask):
        # A finite sentinel also handles an empty complement without NaN gradients.
        return (
            scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
        )

    lower = mass[:, None, None, None]
    below = (native * inside).sum(-1, keepdim=True) < lower
    adjusted = lower * conditional(inside) + (1 - lower) * conditional(outside)
    return torch.where(below & valid[:, None, :, None], adjusted, native)


class ImageProcessor:
    def __init__(self, context, mode, original=None):
        self.context = context
        self.mode = mode
        self.original = original

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None
    ):
        ctx = self.context.get()
        teacher, keys, region, mass = ctx["guide"]
        if attention_mask is None or not torch.equal(attention_mask, keys):
            raise ValueError("Action image keys and teacher image keys differ")
        if self.mode == "baseline" and not ctx["collect"]:
            return self.original(
                attn, hidden_states, encoder_hidden_states, attention_mask
            )
        batch, queries = hidden_states.shape[:2]

        def heads(x):
            return x.reshape(
                batch, -1, attn.heads, x.shape[-1] // attn.heads
            ).transpose(1, 2)

        q = heads(attn.to_q(hidden_states))
        k = heads(attn.to_k(encoder_hidden_states))
        v = heads(attn.to_v(encoder_hidden_states))
        valid = ctx["valid"]
        eligible = F.pad(valid, (queries - valid.shape[1], 0), value=False)
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-2, -1)) * attn.scale
            raw = scores.masked_fill(~keys[:, None, None], -torch.inf).softmax(-1)
            used = (
                apply_floor(scores, raw, region, keys, mass, eligible)
                if self.mode == "floor"
                else raw
            )
            if ctx["collect"]:
                raw_mean = raw[:, :, -valid.shape[1] :].mean(1)
                used_mean = used[:, :, -valid.shape[1] :].mean(1)
                weight = valid / valid.sum().clamp_min(1)

                def average(x):
                    return (x * weight).sum()

                log_t = teacher.clamp_min(1e-12).log()[:, None]
                kl = average(
                    (teacher[:, None] * (log_t - raw_mean.clamp_min(1e-12).log())).sum(
                        -1
                    )
                )
                stats = {
                    "kl": kl,
                    "raw_R": average((raw_mean * region[:, None]).sum(-1)),
                    "used_R": average((used_mean * region[:, None]).sum(-1)),
                    "teacher_R": average(mass[:, None]),
                }
                if ctx["regions"] is not None:
                    for name, coverage in zip(
                        ("pad", "hand", "background"),
                        ctx["regions"].unbind(1),
                        strict=True,
                    ):
                        for tag, prob in (
                            ("teacher", teacher[:, None]),
                            ("raw", raw_mean),
                            ("used", used_mean),
                        ):
                            stats[f"{tag}_{name}"] = average(
                                (prob * coverage[:, None]).sum(-1)
                            )
                ctx["stats"].append(stats)
        if self.mode == "baseline":
            return self.original(
                attn, hidden_states, encoder_hidden_states, attention_mask
            )
        out = (used.to(v.dtype) @ v).transpose(1, 2).reshape(batch, queries, -1)
        return attn.to_out[1](attn.to_out[0](out))


def attach(model, config):
    """Install on one instance, before training or calling model.get_action()."""
    mode = config["mode"]
    fraction = config["region_fraction"]
    if mode not in {"baseline", "kl", "floor"} or not 0 < fraction < 1:
        raise ValueError("Invalid attention transfer settings")
    head, backbone = model.action_head, model.backbone
    if hasattr(head, "_yw_transfer") or any(
        p.requires_grad for p in backbone.parameters()
    ):
        raise ValueError("Attach once, to a frozen VLM")
    dit = head.model
    if len(dit.transformer_blocks) != 32 or dit.attend_text_every_n_blocks != 2:
        raise ValueError("Expected the 32-block alternating image/text action expert")
    context = ContextVar("yw_action_attention")
    pending = ContextVar("yw_teacher_query")
    layer = 15
    vlm = backbone.model

    @torch.no_grad()
    def capture(module, args, kwargs):
        guide = pending.get()
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        shape = (*hidden.shape[:-1], -1, module.head_dim)
        q = module.q_norm(module.q_proj(hidden).view(shape)).transpose(1, 2)
        k = module.k_norm(module.k_proj(hidden).view(shape)).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *kwargs["position_embeddings"])
        k = repeat_kv(k, module.num_key_value_groups)
        rows = torch.arange(len(q), device=q.device)
        query = q.transpose(1, 2)[rows, guide["query"]]
        scores = (query.unsqueeze(2).float() * k.float()).sum(-1) * module.scaling
        teacher = (
            scores.masked_fill(~guide["keys"][:, None], -torch.inf).softmax(-1).mean(1)
        )
        guide["result"] = (
            teacher,
            guide["keys"],
            *important_region(teacher, guide["keys"], fraction),
        )

    vlm.language_model.layers[layer].self_attn.register_forward_pre_hook(
        capture, with_kwargs=True
    )
    original_backbone = backbone.forward

    @wraps(original_backbone)
    def encode(vl_input):
        ids, valid = vl_input["input_ids"], vl_input["attention_mask"].bool()
        keys = (ids == vlm.config.image_token_id) & valid
        grid = vl_input["image_grid_thw"]
        merge = vlm.config.vision_config.spatial_merge_size
        if (
            len(grid) != len(ids)
            or not (grid[:, 0] == 1).all()
            or not torch.equal(keys.sum(1), grid[:, 1:].prod(1) // merge**2)
            or not keys.any(1).all()
        ):
            raise ValueError("Expected one aligned head-camera image per prompt")
        positions = torch.arange(ids.shape[1], device=ids.device)
        query = positions.expand_as(ids).masked_fill(~valid, -1).amax(1)
        if ((positions >= query[:, None]) & keys).any():
            raise ValueError("Teacher prompt query must follow the image tokens")
        guide = {"query": query, "keys": keys}
        token = pending.set(guide)
        try:
            output = original_backbone(vl_input)
            output["yw_guide"] = guide["result"]
            return output
        finally:
            pending.reset(token)

    backbone.forward = encode

    for i in (26, 30):
        attn = dit.transformer_blocks[i].attn1
        if any(
            (
                attn.norm_q,
                attn.norm_k,
                attn.group_norm,
                attn.spatial_norm,
                attn.norm_cross,
                attn.residual_connection,
                attn.rescale_output_factor != 1,
            )
        ):
            raise ValueError("Unsupported diffusers attention configuration")
        attn.set_processor(ImageProcessor(context, mode, attn.processor))

    original_forward = head.forward

    @wraps(original_forward)
    def forward(backbone_output, action_input):
        valid = action_input.action_mask.bool().any(-1)
        guide = backbone_output["yw_guide"]
        regions = action_input.get("yw_eval_regions")
        if regions is not None:
            keys = guide[1]
            if not (keys.sum(1) == regions.shape[-1]).all():
                raise ValueError("SAM grid and action image token count differ")
            coverage = regions.new_zeros((len(keys), 3, keys.shape[1]))
            coverage.masked_scatter_(
                keys[:, None].expand_as(coverage), regions.contiguous()
            )
            regions = coverage
        ctx = {
            "guide": guide,
            "valid": valid,
            "collect": True,
            "stats": [],
            "regions": regions,
        }
        token = context.set(ctx)
        try:
            result = original_forward(backbone_output, action_input)
            first, second = ctx["stats"]
            result.update({f"yw/{k}": (v + second[k]) * 0.5 for k, v in first.items()})
            return result
        finally:
            context.reset(token)

    head.forward = forward

    original_infer = head.get_action_with_features

    @wraps(original_infer)
    def infer(
        backbone_features,
        state_features,
        embodiment_id,
        backbone_output,
        action_input,
        options=None,
    ):
        valid = torch.ones(
            (len(state_features), head.action_horizon),
            device=state_features.device,
            dtype=torch.bool,
        )
        token = context.set(
            {"guide": backbone_output["yw_guide"], "valid": valid, "collect": False}
        )
        try:
            return original_infer(
                backbone_features,
                state_features,
                embodiment_id,
                backbone_output,
                action_input,
                options,
            )
        finally:
            context.reset(token)

    head.get_action_with_features = infer
    head._yw_transfer = mode


def load_for_inference(checkpoint):
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7

    model, info = Gr00tN1d7.from_pretrained(
        checkpoint,
        local_files_only=True,
        transformers_loading_kwargs={"local_files_only": True},
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Checkpoint does not match the TTG model: {info}")
    model.backbone.restore_tactile_rotary_buffers()
    model.backbone.requires_grad_(False)
    attach(
        model,
        json.loads((Path(checkpoint) / "run_manifest.json").read_text())["attention"],
    )
    return model.eval()
