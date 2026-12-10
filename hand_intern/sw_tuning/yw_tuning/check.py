"""CPU checks on real 905/943 observations and the action conditioning tensors."""

import json

import torch
from transformers.feature_extraction_utils import BatchFeature

from data_io import Replay
from planner import use_local_processor
from prepare import sidecar_index
from target_condition import TargetCondition, condition_backbone


def main():
    use_local_processor()
    torch.manual_seed(905943)
    replay = Replay("validation")
    packed = []
    for index in (0, 9):
        data = replay.loader[index]
        packed.append(replay.encode(data, frame=len(data) // 2, include_action=True))
        del data
    batch = replay.processor.collator(packed)["inputs"]
    grid = batch["image_grid_thw"]
    image_id = replay.processor.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    image = batch["input_ids"] == image_id
    assert torch.equal(image.sum(-1), grid.prod(-1) // 4)
    valid = batch["attention_mask"].bool()
    expected = (2, image.shape[1], 32)
    features = torch.randn(expected, requires_grad=True)
    backbone = BatchFeature({"image_mask": image, "backbone_attention_mask": valid})
    for mode in ("B", "C"):
        module = TargetCondition(expected[-1], mode)
        if module.planner is not None:
            # Exercise all gates deterministically through their normal path.
            module.planner.network[-1].bias.data[3::4].fill_(10)
        new, masks, _ = condition_backbone(module, features, backbone, batch)
        tokens = 1 if mode == "B" else 4
        assert new.shape == (2, image.shape[1] + tokens, 32)
        assert torch.equal(masks.image_mask[:, :-tokens], image)
        assert torch.equal(masks.backbone_attention_mask[:, :-tokens], valid)
        assert masks.image_mask[:, -tokens:].all()
        assert torch.isfinite(new).all()
        new[..., -1].sum().backward()
        assert module.target_projection[0].weight.grad.norm() > 0
        if mode == "C":
            assert module.plan_projection[0].weight.grad.norm() > 0
            assert all(
                param.grad is None and not param.requires_grad
                for param in module.planner.parameters()
            )
            empty = {
                **batch,
                "yw_mask": torch.zeros_like(batch["yw_mask"]),
                "yw_status": torch.zeros_like(batch["yw_status"]),
            }
            _, missing, _ = condition_backbone(module, features, backbone, empty)
            assert not missing.backbone_attention_mask[:, -3:].any()
        disabled, orig, _ = condition_backbone(
            module, features, backbone, batch, {"disable_target_condition": True}
        )
        assert disabled is features and orig is backbone
    rows = list(sidecar_index().values())
    print(
        json.dumps(
            {
                "episodes": len(rows),
                "frames": sum(row["frames"] for row in rows),
                "visible_mask_frames": sum(row["nonempty_frames"] for row in rows),
                "visual_tokens_per_image": image.sum(-1).tolist(),
                "unmerged_grid_thw": grid.tolist(),
                "checks": [
                    "real video decode and packing",
                    "visual mask alignment",
                    "B and C gradients",
                    "frozen planner",
                    "missing-target gating",
                    "conditioning disabled parity",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
