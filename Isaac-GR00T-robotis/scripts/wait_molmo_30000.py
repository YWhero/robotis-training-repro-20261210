"""Stop only this authorized Molmo job, after its 30k checkpoint passes validation."""

import datetime
import json
import os
from pathlib import Path
import signal
import time

from checkpoint_integrity import verify_checkpoint


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent / "Isaac-GR00T-molmo/outputs/task905_87ep_batch128"
RUN = ROOT / "task905-molmo-87ep-b128-100k-20261109"
OUT = REPO / "outputs/task905_ttg"
OUT.mkdir(parents=True, exist_ok=True)
PID = 3778683


def command(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except FileNotFoundError:
        return ""


while True:
    if "train_task905_molmo.py" not in command(PID):
        raise RuntimeError("Authorized Molmo process exited before handover; investigate")
    checkpoint = RUN / "checkpoint-30000"
    proof = checkpoint / "complete.json"
    if proof.exists():
        assert json.loads(proof.read_text()) == {"step": 30000, "complete": True}
        receipt = verify_checkpoint(checkpoint, 30000)
        # The producer has finished copying processor and Molmo assets before complete.json.
        assert (checkpoint / "molmo").is_dir()
        receipt["sha256_verification"] = verify_checkpoint(checkpoint, 30000, hashes=True)["sha256"]
        assert "train_task905_molmo.py" in command(PID)
        children = [
            int(p.name)
            for p in Path("/proc").iterdir()
            if p.name.isdigit() and "train_task905_molmo.py" in command(int(p.name))
        ]
        # Only terminate direct data-loader descendants of the authorized training process.
        direct_children = []
        for child in children:
            try:
                if int(Path(f"/proc/{child}/stat").read_text().split()[3]) == PID:
                    direct_children.append(child)
            except FileNotFoundError:
                pass
        os.kill(PID, signal.SIGTERM)
        for child in direct_children:
            try:
                os.kill(child, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for _ in range(30):
            if not command(PID):
                break
            time.sleep(1)
        if command(PID):
            raise RuntimeError("Molmo did not exit after SIGTERM")
        receipt.update(
            stopped_pid=PID, stopped_at=datetime.datetime.now(datetime.timezone.utc).isoformat()
        )
        (OUT / "molmo_30000_verified_and_stopped.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        print("Verified 30000 checkpoint and stopped authorized Molmo training", flush=True)
        break
    progress = json.loads((RUN / "progress.json").read_text())
    print(f"Waiting for complete checkpoint-30000; current step={progress['step']}", flush=True)
    time.sleep(30)
