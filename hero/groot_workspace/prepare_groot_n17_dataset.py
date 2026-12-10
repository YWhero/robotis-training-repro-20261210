#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, records: list[dict]) -> None:
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text(text, encoding="utf-8")


def annotation_to_subtasks(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    subtasks = []
    for item in payload.get("sub_task_annotation", []):
        start, end = item["frame_duration"]
        text = item["sub_task_instruction"]
        subtasks.append({"start": int(start), "end": int(end), "text": text})
    return subtasks


def contains_korean(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


def prepare_metadata(workspace: Path, dataset: Path, modality_path: Path | None = None) -> None:
    modality_src = modality_path or (workspace / "modality.json")
    modality_dst = dataset / "meta" / "modality.json"
    shutil.copyfile(modality_src, modality_dst)

    info = json.loads((dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    chunks_size = int(info["chunks_size"])
    episodes_path = dataset / "meta" / "episodes.jsonl"
    episodes = read_jsonl(episodes_path)
    changed = False
    korean_texts = []

    for episode in episodes:
        episode_index = int(episode["episode_index"])
        annotation_path = (
            dataset
            / "annotations"
            / f"chunk-{episode_index // chunks_size:03d}"
            / f"episode_{episode_index:06d}.json"
        )
        subtasks = annotation_to_subtasks(annotation_path)
        if not subtasks:
            raise ValueError(f"{annotation_path} has no subtasks")
        korean_texts.extend(s["text"] for s in subtasks if contains_korean(s["text"]))
        if episode.get("sub_tasks") != subtasks:
            episode["sub_tasks"] = subtasks
            changed = True

    if korean_texts:
        raise ValueError("Korean subtask instructions remain: " + ", ".join(sorted(set(korean_texts))))

    if changed:
        write_jsonl(episodes_path, episodes)


def load_modality_config_once(repo: Path, config_path: Path) -> None:
    sys.path.insert(0, str(repo))
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.embodiment_tags import EmbodimentTag

    if EmbodimentTag.NEW_EMBODIMENT.value in MODALITY_CONFIGS:
        return

    import importlib.util

    spec = importlib.util.spec_from_file_location(config_path.stem, config_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)


def generate_stats(repo: Path, dataset: Path, config_path: Path) -> None:
    sys.path.insert(0, str(repo))
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats, generate_stats

    load_modality_config_once(repo, config_path)
    generate_stats(dataset)
    generate_rel_stats(dataset, EmbodimentTag.NEW_EMBODIMENT)


def validate_dataset(repo: Path, dataset: Path, config_path: Path) -> None:
    sys.path.insert(0, str(repo))
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag

    load_modality_config_once(repo, config_path)
    loader = LeRobotEpisodeLoader(
        dataset,
        MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value],
        video_backend="torchcodec",
    )
    sample = loader[0]
    language = sample["language.sub_task"].dropna().unique().tolist()
    if not language:
        raise ValueError("Expected at least 1 subtask language instruction in episode 0")
    print("Dataset ready.")
    print(f"  episodes: {len(loader)}")
    print(f"  sample language: {language}")


def main() -> None:
    parser = argparse.ArgumentParser()
    hero_root = Path(os.environ.get("HERO_ROOT", "/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero"))
    workspace_root = Path(os.environ.get("WORKSPACE_DIR", str(hero_root / "groot_workspace")))
    parser.add_argument("--workspace", default=str(workspace_root))
    parser.add_argument("--repo", default=os.environ.get("GR00T_REPO", str(hero_root / "Isaac-GR00T")))
    parser.add_argument("--dataset", default=os.environ.get("DATASET_PATH", str(workspace_root / "datasets" / "Task_0025_clean_cafe_table_JC_MCAP_lerobot_v21")))
    parser.add_argument("--config", default=os.environ.get("MODALITY_CONFIG_PATH", str(workspace_root / "groot_n17_modality_config.py")))
    parser.add_argument("--modality", default=None)
    parser.add_argument("--skip-stats", action="store_true")
    parser.add_argument("--skip-validate", action="store_true")
    args = parser.parse_args()

    workspace = Path(args.workspace)
    repo = Path(args.repo)
    dataset = Path(args.dataset)
    config_path = Path(args.config)

    modality_path = Path(args.modality) if args.modality else None
    # The preparation routine writes metadata and caches. Keep those writes in
    # the new workspace even when videos/parquet link to external input storage.
    root = hero_root.resolve()
    for path in [dataset, *(dataset / suffix for suffix in (
        "meta", "meta/modality.json", "meta/episodes.jsonl", "meta/stats.json", "meta/relative_stats.json"
    ))]:
        if not path.resolve().is_relative_to(root):
            parser.error(f"Dataset metadata path resolves outside HERO_ROOT: {path}. Use a private writable dataset root under {root}.")
    prepare_metadata(workspace, dataset, modality_path)
    if not args.skip_stats:
        generate_stats(repo, dataset, config_path)
    if not args.skip_validate:
        validate_dataset(repo, dataset, config_path)


if __name__ == "__main__":
    main()
