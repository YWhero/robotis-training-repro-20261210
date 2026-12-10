"""Reuse the same observation packing for offline validation and deployment probes."""

import os
import shutil
import tempfile
from pathlib import Path

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

from prepare import BASELINE, DATA, WORK, condition_at


def local_data():
    root = WORK / "prepared" / "dataset"
    if root.exists():
        return root
    with tempfile.TemporaryDirectory(prefix=".dataset-view-", dir=root.parent) as temp:
        stage = Path(temp) / "dataset"
        for split in ("train", "validation"):
            dst = stage / split
            shutil.copytree(DATA / split / "meta", dst / "meta")
            for directory in ("data", "videos"):
                os.symlink(DATA / split / directory, dst / directory, target_is_directory=True)
        stage.rename(root)
    return root


class Replay:
    def __init__(self, split, processor_dir=None):
        self.split = split
        self.processor = Gr00tN1d7Processor.from_pretrained(
            processor_dir or BASELINE / "train/processor", local_files_only=True
        )
        self.processor.eval()
        self.tag = EmbodimentTag.NEW_EMBODIMENT
        self.modalities = self.processor.modality_configs[self.tag.value]
        self.loader = LeRobotEpisodeLoader(DATA / split, self.modalities)

    def encode(self, data, frame, target=True, include_action=False):
        row = extract_step_data(data, frame, self.modalities, self.tag, allow_padding=True)
        if not include_action:
            row.actions = {}
        features = self.processor([{"type": "step", "content": row}])
        if target:
            features.update(condition_at(self.split, data.attrs["yw_episode_id"], frame))
        return features
