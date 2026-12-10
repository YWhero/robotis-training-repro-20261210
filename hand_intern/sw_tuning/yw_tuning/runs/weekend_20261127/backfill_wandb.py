"""Publish scalar metrics from the interrupted B run as its own W&B run."""

import ast
import json
import re
from pathlib import Path

import wandb

ROOT = Path(__file__).resolve().parent
RUN_ID = "yw-weekend-20261127-b-interrupted"


def metrics(log, goal):
    progress = re.compile(rf"\b(\d+)/{goal}\s*\[")
    rows, step = {}, None
    for line in log.read_text().splitlines():
        for match in progress.finditer(line):
            step = int(match[1])
        line = line.strip()
        if step and line.startswith("{'loss':"):
            for key, value in ast.literal_eval(line).items():
                if key in ("loss", "grad_norm", "learning_rate"):
                    rows.setdefault(step, {})[f"train/{key}"] = value
    return rows, step


def main():
    receipt = ROOT / "B" / "wandb.json"
    if receipt.exists():
        print(receipt.read_text())
        return
    settings = json.loads((ROOT / "B/launch.json").read_text())
    rows, stopped_at = metrics(ROOT / "B.log", settings["steps"])
    if not rows or stopped_at is None or not max(rows) <= stopped_at < settings["steps"]:
        raise RuntimeError("Unexpected interrupted-run log")
    for path in sorted((ROOT / "B/validation").glob("step_*.json")):
        step = int(path.stem.split("_")[-1])
        value = json.loads(path.read_text())
        rows.setdefault(step, {}).update({
            "eval/loss": value["loss"], "eval/action_loss": value["action"],
            "eval/ttg_loss": value["ttg"], "eval/anchors": value["anchors"],
        })
    run = wandb.init(
        entity="youngwoong95-hanyang-university", project="sw-tuning-905-943", id=RUN_ID,
        resume="allow", name="yw-weekend-20261127-B-interrupted", group="yw-weekend_20261127_wandb",
        dir=str(ROOT / "B"), job_type="historical-metrics",
        config={key: settings[key] for key in ("mode", "steps", "batch", "effective_batch", "gradient_accumulation_steps")},
    )
    run.define_metric("train/global_step")
    run.define_metric("*", step_metric="train/global_step")
    for step, values in sorted(rows.items()):
        run.log({"train/global_step": step, **values})
    run.summary.update({"interrupted_at_step": stopped_at, "checkpoint_available": False})
    url = run.url
    run.finish(exit_code=130)
    with receipt.open("x") as out:
        json.dump({"id": RUN_ID, "url": url, "interrupted_at_step": stopped_at,
                   "logged_step_count": len(rows)}, out, indent=2)
        out.write("\n")
    print(receipt.read_text())


if __name__ == "__main__":
    main()
