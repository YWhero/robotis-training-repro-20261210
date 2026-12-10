"""Held-out composite score and separate pad/acting-hand attention measurements."""

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch


def semantic_anchors(record, indices, processor):
    objects = json.loads(Path(record["annotation"]).read_text())["objects"]
    hand_name = "right_gripper" if record["task"] == 905 else "left_gripper"
    with ZipFile(record["archive"]) as archive:
        channels = []
        for name in ("target_pad_package", hand_name):
            (obj,) = [item for item in objects if item["name"] == name]
            with archive.open(str(obj["id"]) + ".npy") as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("Unsupported mask format")
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                if fortran or shape != (
                    record["frames"],
                    record["height"],
                    record["width"],
                ):
                    raise ValueError("SAM shape differs from episode metadata")
                start = stream.tell()
                size = shape[1] * shape[2] * dtype.itemsize
                frames = []
                for idx in indices:
                    stream.seek(start + idx * size)
                    frames.append(
                        np.frombuffer(stream.read(size), dtype=dtype).reshape(shape[1:])
                        != 0
                    )
                channels.append(frames)
    for pad, hand in zip(*channels, strict=True):
        masks = np.stack([pad, hand, ~(pad | hand)], axis=-1).astype(np.uint8) * 255
        # Apply exactly the deterministic RGB eval resize/crop to all three masks.
        yield processor.eval_image_transform(image=masks)["image"].astype(
            np.float32
        ) / 255


class Heldout:
    def __init__(self, native, data, run, sidecar, smoke):
        self.processor = native.Gr00tN1d7Processor.from_pretrained(
            run / "processor", local_files_only=True
        )
        self.processor.eval()
        self.smoke = smoke
        mods = self.processor.modality_configs["new_embodiment"]
        loader = native.LeRobotEpisodeLoader(data / "validation", mods)
        records = [
            r
            for r in json.loads(sidecar.read_text())["episodes"]
            if r["split"] == "validation"
        ]
        records.sort(key=lambda r: r["merged_episode"])
        if len(records) != len(loader):
            raise ValueError("Validation set differs from SAM inventory")
        self.features = []
        for ep in ((0, 9) if smoke else range(len(loader))):
            record, episode = records[ep], loader[ep]
            video = next((data / "validation/videos").glob(f"*/*/episode_{ep:06}.mp4"))
            if (
                record["merged_episode"] != ep
                or not video.samefile(record["video"])
                or len(episode) != record["frames"]
            ):
                raise ValueError("SAM/video episode identity mismatch")
            indices = (
                (len(episode) // 2,)
                if smoke
                else (0, len(episode) // 2, len(episode) - 1)
            )
            for idx, mask in zip(
                indices, semantic_anchors(record, indices, self.processor), strict=True
            ):
                row = native.extract_step_data(
                    episode,
                    idx,
                    mods,
                    native.EmbodimentTag.NEW_EMBODIMENT,
                    allow_padding=True,
                )
                feature = self.processor([{"type": "step", "content": row}])
                self.features.append((feature, mask))

    def evaluate(self, model):
        mode = model.training
        model.eval()
        samples = []
        try:
            with torch.random.fork_rng(devices=[0]), torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16
            ):
                for start in range(0, len(self.features), 2):
                    torch.manual_seed(20261120 + start)
                    rows, masks = zip(*self.features[start : start + 2], strict=True)
                    batch = self.processor.collator(list(rows))
                    inputs = batch["inputs"]
                    merge = model.backbone.model.config.vision_config.spatial_merge_size
                    regions = []
                    for (_, gh, gw), mask in zip(
                        inputs["image_grid_thw"].tolist(), masks, strict=True
                    ):
                        grid = cv2.resize(
                            mask,
                            (gw // merge, gh // merge),
                            interpolation=cv2.INTER_AREA,
                        )
                        regions.append(grid.reshape(-1, 3).T)
                    inputs["yw_eval_regions"] = torch.from_numpy(np.stack(regions))
                    out = model(**batch)
                    samples.append(
                        {
                            k: float(v)
                            for k, v in out.items()
                            if k.startswith("yw/")
                            or k in ("action_loss_scalar", "ttg_loss", "loss")
                        }
                    )
                    if self.smoke:
                        pred = model.get_action(
                            inputs={
                                k: v
                                for k, v in inputs.items()
                                if k not in ("action", "action_mask", "yw_eval_regions")
                            }
                        )
                        if not torch.isfinite(pred["action_pred"]).all():
                            raise ValueError("Nonfinite actions in guided inference")
        finally:
            model.train(mode)
        means = {k: float(np.mean([r[k] for r in samples])) for k in samples[0]}
        if not all(np.isfinite(list(means.values()))):
            raise ValueError("Nonfinite held-out evaluation")
        self.last_metrics = {
            "validation/" + k: v for k, v in means.items() if k != "loss"
        }
        return means["loss"]
