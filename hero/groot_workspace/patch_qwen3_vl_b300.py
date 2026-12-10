#!/usr/bin/env python3
"""Patch Qwen3-VL grid shape reductions for B300/Blackwell NVRTC compatibility."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path


def main() -> None:
    spec = importlib.util.find_spec("transformers.models.qwen3_vl.modeling_qwen3_vl")
    if spec is None or spec.origin is None:
        raise RuntimeError("Could not find transformers.models.qwen3_vl.modeling_qwen3_vl")

    path = Path(spec.origin)
    hero_root = Path(os.environ.get("HERO_ROOT", "/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero")).resolve()
    if not path.resolve().is_relative_to(hero_root):
        raise RuntimeError(f"Refusing to patch a Python environment outside HERO_ROOT: {path}")
    text = path.read_text()
    original = text

    replacements = {
        "        max_hw = int(grid_thw[:, 1:].max().item())\n"
        "        freq_table = self.rotary_pos_emb(max_hw)  # (max_hw, dim // 2)\n"
        "        device = freq_table.device\n"
        "\n"
        "        total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())\n"
        "        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)\n"
        "\n"
        "        offset = 0\n"
        "        for num_frames, height, width in grid_thw:\n": (
            "        # B300 / Blackwell with some PyTorch+CUDA builds can route tiny int64\n"
            "        # reductions through NVRTC with an unsupported auto-detected arch.\n"
            "        # Keep these shape-only calculations on CPU; the actual embeddings stay\n"
            "        # on the model device via freq_table/device below.\n"
            "        grid_thw_cpu = grid_thw.detach().to(\"cpu\")\n"
            "        max_hw = int(grid_thw_cpu[:, 1:].max().item())\n"
            "        freq_table = self.rotary_pos_emb(max_hw)  # (max_hw, dim // 2)\n"
            "        device = freq_table.device\n"
            "\n"
            "        total_tokens = sum(int(t) * int(h) * int(w) for t, h, w in grid_thw_cpu.tolist())\n"
            "        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)\n"
            "\n"
            "        offset = 0\n"
            "        for num_frames, height, width in grid_thw_cpu.tolist():\n"
        ),
        "        image_embeds, deepstack_image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)\n"
        "        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()\n": (
            "        image_embeds, deepstack_image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)\n"
            "        merge_area = self.visual.spatial_merge_size**2\n"
            "        split_sizes = [\n"
            "            (int(t) * int(h) * int(w)) // merge_area\n"
            "            for t, h, w in image_grid_thw.detach().to(\"cpu\").tolist()\n"
            "        ]\n"
        ),
        "                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]\n": (
            "                    lengths = [\n"
            "                        sum(int(t) * int(h) * int(w) for t, h, w in sample.detach().to(\"cpu\").tolist())\n"
            "                        for sample in samples\n"
            "                    ]\n"
        ),
    }

    for before, after in replacements.items():
        text = text.replace(before, after)

    if text != original:
        path.write_text(text)
    if text == original:
        print(f"B300 Qwen3-VL patch already present: {path}")
    else:
        print(f"Applied B300 Qwen3-VL patch: {path}")


if __name__ == "__main__":
    main()
