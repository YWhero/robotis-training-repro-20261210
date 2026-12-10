import hashlib
import json
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import get_stored_tokens


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


publication = Path(__file__).resolve().parent
run = publication.parent
completion = json.loads((run / "completion.json").read_text())
assert completion["global_step"] == 1000
weights = Path(completion["vlm"]["path"])
assert sha(weights) == completion["vlm"]["sha256"]
checkpoint = Path(completion["checkpoint"])
package = publication / "package"
target = package / "checkpoint-1000"
target.mkdir(parents=True, exist_ok=True)
destination = target / "vlm.safetensors"
if not destination.exists():
    os.link(weights, destination)
assert destination.samefile(weights)
for filename in ("config.json", "processor_config.json", "statistics.json", "embodiment_id.json"):
    shutil.copy2(checkpoint / filename, target / filename)
(target / "vlm_metadata.json").write_text(json.dumps({
    "base_model": "nvidia/GR00T-N1.7-3B", "step": 1000, "sha256": completion["vlm"]["sha256"],
    "tensor_count": completion["vlm"]["tensor_count"], "frames": 77860,
    "target_label": "target_pad_package", "llm_attention_layer_index": 15,
}, indent=2) + "\n")
(package / "README.md").write_text("""---
library_name: transformers
pipeline_tag: robotics
base_model: nvidia/GR00T-N1.7-3B
---
# WhitePad pad-only MaskKL VLM

GR00T-N1.7 VLM overlay at step 1000. The full vision tower was tuned with
last-prompt-query image attention KL on LLM layer index 15, using the
review-corrected target_pad_package mask for Tasks 905 and 943.

The overlay contains backbone-prefixed vision and language tensors. Load it
into the matching GR00T-N1.7 backbone for policy initialization.
""")
files = {p.relative_to(package).as_posix(): {"size": p.stat().st_size, "sha256": sha(p)}
         for p in sorted(package.rglob("*")) if p.is_file() and p.name != "SHA256_MANIFEST.json"}
manifest = package / "SHA256_MANIFEST.json"
manifest.write_text(json.dumps(files, indent=2) + "\n")
files[manifest.name] = {"size": manifest.stat().st_size, "sha256": sha(manifest)}
api = HfApi(token=get_stored_tokens()["ROBOTIS_Dongyun"])
assert api.whoami()["name"] == "Dongkkka"
repo = "Dongkkka/Task905-943-GR00T-WhitePad-PadOnly-MaskKL-VLM-20261203"
api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
assert not api.repo_info(repo).private
print("Uploading", repo, flush=True)
commit = api.upload_folder(repo_id=repo, folder_path=str(package),
                           commit_message="Upload Pad-only WhitePad MaskKL VLM at step 1000")
revision = commit.oid
public_api = HfApi(token=False)
remote = {f.path: f for f in public_api.list_repo_tree(repo, revision=revision, recursive=True)
          if hasattr(f, "size")}
for name, expected in files.items():
    entry = remote[name]
    assert entry.size == expected["size"], name
    actual = entry.lfs.sha256 if entry.lfs else sha(Path(hf_hub_download(
        repo, name, revision=revision, token=False, cache_dir=publication / "verify_cache"
    )))
    assert actual == expected["sha256"], name
receipt = {"repo_id": repo, "revision": revision, "steps": [1000], "private": False,
           "files": files, "all_files_verified": True}
(publication / "verified_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({k: v for k, v in receipt.items() if k != "files"}), flush=True)
