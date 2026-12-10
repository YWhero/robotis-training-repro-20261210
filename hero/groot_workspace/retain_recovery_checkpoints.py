#!/usr/bin/env python3
"""Keep the newest complete recovery checkpoint to leave room for the next save."""

import json
import shutil
import sys
import time
from pathlib import Path


WORKSPACE = Path("/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace")
OUTPUT = WORKSPACE / "checkpoints/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered-Step4000-Recovery"
STATUS = WORKSPACE / "logs/groot_n17_726_729_recovery_step4000.status"
sys.path.insert(0, str(WORKSPACE / "resume_4000"))
from validate_resume_checkpoint import validate


while True:
    if STATUS.exists() and STATUS.read_text().strip() in {"failed", "uploaded_and_verified"}:
        break
    candidates = sorted(
        (path for path in OUTPUT.glob("checkpoint-*") if path.is_dir() and not path.is_symlink()),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    if len(candidates) >= 2:
        newest = candidates[-1]
        try:
            step = int(newest.name.split("-")[-1])
            validate(newest, expected_step=step)
        except (OSError, KeyError, ValueError, AssertionError):
            pass
        else:
            for older in candidates[:-1]:
                if older.parent == OUTPUT and older.name != "checkpoint-4000":
                    print(f"Retaining verified {newest.name}; removing superseded {older.name}.", flush=True)
                    shutil.rmtree(older)
    time.sleep(15)
