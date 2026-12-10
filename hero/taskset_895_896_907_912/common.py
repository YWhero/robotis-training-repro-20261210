import json
import netrc
import os
from pathlib import Path

HERO = Path(os.environ.get("HERO_ROOT",Path(__file__).resolve().parents[1])).resolve()
CODE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HERO_TRAIN_DATASET",HERO/"data/taskset_895_896_907_912/prepared")).resolve()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def credentials():
    """Read existing credentials; never persist credentials in artifacts or logs."""
    from huggingface_hub import HfApi, get_token
    tokens = [get_token()]
    for path in [Path.home()/".cache/huggingface/token", Path.home()/".huggingface/token"]:
        if path.is_file():
            tokens.append(path.read_text().strip())
    token = None
    for candidate in tokens:
        if not candidate:
            continue
        try:
            if HfApi(token=candidate).whoami().get("name") == "Dongkkka":
                token = candidate
                break
        except Exception:
            continue
    if token is None:
        raise RuntimeError("A valid existing Dongkkka Hugging Face credential is required")
    key = None  # A stale inherited key must never select the wrong account.
    if not key:
        for path in [Path.home()/".netrc", HERO/".netrc"]:
            if path.is_file():
                auth = netrc.netrc(str(path)).authenticators("api.wandb.ai")
                if auth:
                    key = auth[2]
                    break
    if not key:
        raise RuntimeError("Existing W&B credential is required")
    import requests
    response = requests.post("https://api.wandb.ai/graphql", auth=("api", key),
        json={"query": "{viewer{username email defaultEntity{name}}}"}, timeout=20)
    response.raise_for_status()
    viewer = (response.json().get("data") or {}).get("viewer") or {}
    if viewer.get("email", "").lower() != "heroywkim@hanyang.ac.kr":
        raise RuntimeError("W&B login must be heroywkim@hanyang.ac.kr; use wandb login --relogin")
    os.environ["WANDB_API_KEY"] = key
    os.environ["WANDB_ENTITY"] = viewer["defaultEntity"]["name"]
    return token, key
