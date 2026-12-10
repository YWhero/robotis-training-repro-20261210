import json
from pathlib import Path

CODE = Path(__file__).resolve().parent
HERO = CODE.parent
DATA = HERO / "data/taskset_784_786_789_875_876/prepared"

def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
