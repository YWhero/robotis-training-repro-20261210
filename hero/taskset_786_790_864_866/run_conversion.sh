#!/usr/bin/env bash
set -Eeuo pipefail
source /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/site.sh
"$PYTHON_BIN" -B - <<'PYINNER'
import hashlib,json,shutil
from pathlib import Path
root=Path('/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/data/taskset_786_790_864_866')
for task in ('786','790','864','866'):
    receipt=json.loads((root/'raw_download'/f'{task}_extraction_receipt.json').read_text())
    archive=root/'raw_download'/task/'dataset.zip'
    assert archive.is_file() and archive.stat().st_size==receipt['archive_bytes'],task
    h=hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    assert h.hexdigest()==receipt['archive_sha256'],task
    assert (root/'raw'/task).is_dir(),task
    print('SOURCE_VERIFIED',task,archive.stat().st_size,flush=True)
partial=root/'converted/786'
if partial.exists():
    assert partial.resolve()==(root/'converted/786').resolve()
    assert partial.is_dir() and not partial.is_symlink()
    assert not (partial/'meta/info.json').exists()
    shutil.rmtree(partial)
    print('REMOVED_INCOMPLETE_CONVERSION',partial,flush=True)
PYINNER
export CUDA_VISIBLE_DEVICES=""
exec "$PYTHON_BIN" -B /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/taskset_786_790_864_866/convert_all.py
