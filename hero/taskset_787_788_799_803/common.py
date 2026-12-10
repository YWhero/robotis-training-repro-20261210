"""Paths and credential discovery shared only inside this experiment."""
import json
import netrc
import os
from pathlib import Path

HERO = Path(__file__).resolve().parents[1]
CODE = Path(__file__).resolve().parent
DATA = HERO / "data/taskset_787_788_799_803/prepared"


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def credentials():
    """Use configured identities without printing or saving tokens."""
    from huggingface_hub import HfApi, get_token
    tokens = [get_token()]
    for path in (Path.home() / ".cache/huggingface/token", Path.home() / ".huggingface/token"):
        if path.is_file():
            tokens.append(path.read_text().strip())
    hf_token = None
    for candidate in tokens:
        if candidate:
            try:
                if HfApi(token=candidate).whoami().get("name") == "Dongkkka":
                    hf_token = candidate
                    break
            except Exception:
                pass
    if not hf_token:
        raise RuntimeError("Existing Dongkkka Hugging Face credentials are required")
    wandb_key = os.environ.get("WANDB_API_KEY")
    if not wandb_key:
        for path in (Path.home() / ".netrc", HERO / ".netrc"):
            if path.is_file():
                auth = netrc.netrc(str(path)).authenticators("api.wandb.ai")
                if auth:
                    wandb_key = auth[2]
                    break
    if not wandb_key:
        raise RuntimeError("Existing W&B credentials are required")
    os.environ["WANDB_API_KEY"] = wandb_key
    return hf_token, wandb_key
