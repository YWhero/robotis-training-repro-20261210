"""Convert the audited MCAP sources to four LeRobot v2.1 datasets."""

import json
import os
from pathlib import Path
import shutil
import subprocess

HERO = Path(__file__).resolve().parents[1]
ROOT = HERO / "data/taskset_895_896_907_912"
CODE = Path(__file__).resolve().parent
TASKS = ("895", "896", "907", "912")
EXCLUDED = {task: set() for task in TASKS}
CONVERTER = HERO.parent / "cyclo_intelligence/cyclo_data/cyclo_data/converter/scripts/convert_rosbag_to_lerobot.py"
ROBOT_CONFIG = HERO.parent / "cyclo_intelligence/shared/shared/robot_configs/ffw_sg2_rev1_config.yaml"
PYTHON = HERO / "Isaac-GR00T/.venv/bin/python"


def main():
    audit = json.loads((CODE / "raw_audit.json").read_text())
    expected_errors = set()
    actual_errors = {(e[0], e[1]) for e in audit["errors"]}
    if actual_errors != expected_errors:
        raise ValueError(f"Raw audit exclusions need review: {actual_errors}")
    binary_dir = CODE / "convert_bin"
    binary_dir.mkdir(exist_ok=True)
    for name in ("ffmpeg", "ffprobe"):
        source = HERO / "taskset_784_809/convert_bin" / name
        destination = binary_dir / name
        if not destination.exists():
            shutil.copy2(source, destination)
    env = os.environ.copy()
    env["PATH"] = f"{binary_dir}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(HERO.parent / "cyclo_intelligence/shared") + ":" + env.get("PYTHONPATH", "")
    env["PYTHONNOUSERSITE"] = "1"
    env["OMP_NUM_THREADS"] = "3"
    env["MKL_NUM_THREADS"] = "3"
    env["CYCLO_CONVERTER_INFO_LOGS"] = "0"
    env["CYCLO_CONVERSION_MAX_WORKERS"] = "2"
    env["CYCLO_FFMPEG_THREADS"] = "1"
    ROOT.joinpath("converted").mkdir(exist_ok=True)
    for task in TASKS:
        source = ROOT / "raw" / task
        paths = sorted((p for p in source.iterdir() if p.is_dir() and (p / "metadata.yaml").is_file()
                        and int(p.name) not in EXCLUDED[task]), key=lambda p: int(p.name))
        if len(paths) != audit["tasks"][task]["episodes"] - len(EXCLUDED[task]):
            raise ValueError(f"Unexpected selected source count for {task}")
        destination = ROOT / "converted" / task
        if (destination / "meta/info.json").is_file():
            print(f"Already converted {task}; reuse after separate validation", flush=True)
            continue
        if destination.exists():
            raise FileExistsError(f"Partial conversion exists: {destination}")
        (CODE / f"{task}_source_map.json").write_text(json.dumps([str(p) for p in paths], indent=2) + "\n")
        command = [str(PYTHON), str(CONVERTER), "--input", *map(str, paths),
                   "--output", str(destination), "--repo-id", f"local/paper_towel_{task}_mcap",
                   "--version", "v2.1", "--fps", "15", "--robot-type", "ffw_sg2_rev1",
                   "--robot-config", str(ROBOT_CONFIG), "--speed-profile", "fast",
                   "--h264-encoder", "libx264"]
        print(f"CONVERT_START {task}: {len(paths)} original recordings", flush=True)
        with (CODE / f"convert_{task}.log").open("w") as log:
            subprocess.run(command, cwd=HERO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"CONVERT_DONE {task}", flush=True)


if __name__ == "__main__":
    main()
