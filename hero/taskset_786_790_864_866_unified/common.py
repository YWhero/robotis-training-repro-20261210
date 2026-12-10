import json
import netrc
import os
from pathlib import Path

HERO = Path(os.environ.get("HERO_ROOT",Path(__file__).resolve().parents[1])).resolve()
CODE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HERO_TRAIN_DATASET",HERO/"data/taskset_786_790_864_866/prepared_unified")).resolve()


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
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        for path in [Path.home()/".netrc", HERO/".netrc"]:
            if path.is_file():
                auth = netrc.netrc(str(path)).authenticators("api.wandb.ai")
                if auth:
                    key = auth[2]
                    break
    if not key:
        raise RuntimeError("Existing W&B credential is required")
    os.environ["WANDB_API_KEY"] = key
    return token, key
