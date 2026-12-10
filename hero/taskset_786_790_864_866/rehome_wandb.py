"""Replay existing metrics into the new W&B account before checkpoint resume.

This script does not touch the training process. It only reads the saved W&B
history and local logs, creates one run in the authenticated target account,
and records a receipt for a controlled resume from a complete checkpoint.
"""
import argparse
import ast
import json
import math
import netrc
import os
from pathlib import Path
import uuid

import requests

TARGET_EMAIL = "heroywkim@hanyang.ac.kr"
PROJECT = "hero-groot-paper-towel"
SOURCE_URL = (
    "https://wandb.ai/donggunkim-kyung-hee-university/"
    "hero-groot-paper-towel/runs/b788c333e92b"
)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".writing")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def target_identity():
    auth = netrc.netrc(str(Path.home() / ".netrc")).authenticators("api.wandb.ai")
    if not auth:
        raise RuntimeError("No W&B login is available")
    key = auth[2]
    response = requests.post(
        "https://api.wandb.ai/graphql",
        auth=("api", key),
        json={"query": "{viewer{username email defaultEntity{name}}}"},
        timeout=20,
    )
    response.raise_for_status()
    viewer = response.json().get("data", {}).get("viewer")
    if not viewer or (viewer.get("email") or "").lower() != TARGET_EMAIL:
        raise RuntimeError("W&B login is not the requested heroywkim@hanyang.ac.kr account")
    return viewer["defaultEntity"]["name"], key


def source_rows(path, checkpoint_step):
    latest = 0
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        latest = int(row.get("train/global_step", latest))
        if latest > checkpoint_step:
            break
        payload = {k: v for k, v in row.items() if not k.startswith("_")}
        payload.setdefault("train/global_step", latest)
        if payload:
            rows.append(payload)
    return rows, latest


def local_rows(root, after_step, checkpoint_step):
    rows = []
    loss_count = 0
    recent_actions = []
    for line in (root / "training.log").open(errors="replace"):
        if line.startswith("{'train_action_loss':"):
            try:
                entry = ast.literal_eval(line)
                recent_actions.append(entry)
                recent_actions = recent_actions[-16:]
            except (SyntaxError, ValueError):
                pass
        elif line.startswith("{'loss':"):
            try:
                entry = ast.literal_eval(line)
            except (SyntaxError, ValueError):
                continue
            loss_count += 1
            step = loss_count * 10
            if after_step < step <= checkpoint_step:
                payload = {
                    "train/global_step": step,
                    "train/loss": float(entry["loss"]),
                    "train/grad_norm": float(entry["grad_norm"]),
                    "train/learning_rate": float(entry["learning_rate"]),
                }
                if recent_actions:
                    payload["train/train_action_loss"] = sum(
                        float(x["train_action_loss"]) for x in recent_actions
                    ) / len(recent_actions)
                    payload["train/train_sf_loss"] = sum(
                        float(x["train_sf_loss"]) for x in recent_actions
                    ) / len(recent_actions)
                    payload["train/train_sf_weight"] = float(
                        recent_actions[-1]["train_sf_weight"]
                    )
                rows.append((step, 0, payload))
            recent_actions = []
    history = root / "training/validation_history.jsonl"
    if history.is_file():
        for line in history.read_text().splitlines():
            entry = json.loads(line)
            step = int(entry["step"])
            if after_step < step <= checkpoint_step:
                payload = {"train/global_step": step}
                payload.update(
                    {f"eval/{k.removeprefix('eval_')}": float(v)
                     for k, v in entry.items() if k.startswith("eval_")}
                )
                rows.append((step, 1, payload))
    rows.sort(key=lambda item: (item[0], item[1]))
    for _, _, payload in rows:
        if not all(math.isfinite(v) for v in payload.values()):
            raise RuntimeError("Non-finite metric in local history")
    return [payload for _, _, payload in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.run_root.resolve()
    checkpoint = args.checkpoint.resolve()
    hero = Path(__file__).resolve().parents[1]
    if not root.is_relative_to(hero) or not checkpoint.is_relative_to(root / "training"):
        raise ValueError("Run and checkpoint must be inside hero")
    complete = json.loads((checkpoint / "complete.json").read_text())
    step = int(complete["step"])
    if not complete.get("resumable") or step < 1:
        raise ValueError("A complete resumable checkpoint is required")
    snapshot, snapshot_step = source_rows(root / "wandb_mirror_source_history.jsonl", step)
    if snapshot_step >= step:
        raise ValueError("Choose a newer checkpoint than the saved W&B snapshot")
    local = local_rows(root, snapshot_step, step)
    if not local or local[-1]["train/global_step"] < step:
        raise RuntimeError("Local logs do not reach the selected checkpoint")
    if args.dry_run:
        print(json.dumps({"checkpoint_step": step, "source_rows": len(snapshot),
                          "source_max_step": snapshot_step, "local_rows": len(local)}))
        return
    entity, key = target_identity()
    os.environ["WANDB_API_KEY"] = key
    os.environ["WANDB_MODE"] = "online"
    os.environ["WANDB_DIR"] = str(root / "wandb_rehome")
    os.environ["WANDB_CACHE_DIR"] = str(hero / ".cache/wandb")
    Path(os.environ["WANDB_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["WANDB_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    receipt = root / "wandb_rehome.json"
    pending = root / "wandb_rehome_pending.json"
    if receipt.exists():
        raise FileExistsError("W&B rehome already completed; inspect its receipt")
    if pending.exists():
        previous = json.loads(pending.read_text())
        if (previous.get("project") != PROJECT or
            previous.get("checkpoint") != str(checkpoint) or
            previous.get("checkpoint_step") != step or
            not previous.get("run_id")):
            raise RuntimeError("Pending W&B migration does not match this checkpoint")
        run_id = previous["run_id"]
    else:
        run_id = uuid.uuid4().hex[:12]
    write_json(pending, {"entity": entity, "project": PROJECT, "run_id": run_id,
                         "checkpoint": str(checkpoint), "checkpoint_step": step,
                         "source_rows": len(snapshot), "local_rows": len(local)})
    import wandb
    run = wandb.init(
        entity=entity, project=PROJECT, id=run_id,
        name=root.name, resume="allow", dir=os.environ["WANDB_DIR"],
        config={"source_run_url": SOURCE_URL,
                "replayed_through_checkpoint": step,
                "note": "Metric history replayed before GR00T checkpoint resume"},
    )
    try:
        wandb.define_metric("train/global_step")
        wandb.define_metric("*", step_metric="train/global_step", step_sync=True)
        for row in snapshot:
            run.log(row)
        for row in local:
            run.log(row)
        url = run.url
    finally:
        run.finish()
    api = wandb.Api(timeout=30)
    remote = api.run(f"{entity}/{PROJECT}/{run_id}")
    remote_step = remote.summary.get("train/global_step")
    if remote_step is None or int(remote_step) < step:
        raise RuntimeError(f"Replayed run has not reached checkpoint {step}")
    write_json(receipt, {"entity": entity, "project": PROJECT, "run_id": run_id,
                         "url": url, "source_url": SOURCE_URL,
                         "checkpoint": str(checkpoint), "checkpoint_step": step,
                         "source_rows": len(snapshot), "local_rows": len(local),
                         "local_gap_metrics": "derived from original training.log after saved source W&B history"})
    pending.unlink()
    print(json.dumps({"replayed": True, "url": url, "checkpoint_step": step}))


if __name__ == "__main__":
    main()
