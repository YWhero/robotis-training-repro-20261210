#!/usr/bin/env bash
# Run this on the user's local PC, where Robotis_key is available.
set -euo pipefail

TARGET_HOST="59.150.32.1"
TARGET_USER="k_humanoid_3"
TARGET_PORT="34302"
TARGET_ROOT="/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero"
KEY_FILE="${HERO_SSH_KEY:-/home/hero/projects/Robotis_key}"
BUNDLE=""
SOURCE_ALIAS=""
SOURCE_BUNDLE="/root/groot_migration_plan_20261002/artifacts/hero_setup_20261002.tar.gz"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage (on the local PC):
  bash upload_hero_from_local.sh --bundle /local/path/hero_setup_20261002.tar.gz
  bash upload_hero_from_local.sh --source-alias CURRENT_SERVER_SSH_ALIAS

Options:
  --bundle PATH         Use a migration archive already downloaded to this PC.
  --source-alias ALIAS  Fetch the archive from the current server through its local SSH alias.
  --source-bundle PATH  Archive path on the current server (default printed above).
  --key PATH           Local target SSH key (default /home/hero/projects/Robotis_key).
  --dry-run            Print commands without connecting or writing files.
  --help               Print this help.

The target is 59.150.32.1:34302 as k_humanoid_3; all target writes remain inside hero.
This transfers and verifies the bundle. Restoration/download/training commands are separate.
EOF
}

while (($#)); do
    case "$1" in
        --bundle) BUNDLE="${2:?Missing bundle path}"; shift 2 ;;
        --source-alias) SOURCE_ALIAS="${2:?Missing source alias}"; shift 2 ;;
        --source-bundle) SOURCE_BUNDLE="${2:?Missing source archive path}"; shift 2 ;;
        --key) KEY_FILE="${2:?Missing local key path}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage; exit 2 ;;
    esac
done

if [[ -z "$BUNDLE" && -z "$SOURCE_ALIAS" ]]; then
    usage
    exit 2
fi
SSH_ARGS=(-p "$TARGET_PORT" -i "$KEY_FILE" -o IdentitiesOnly=yes -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no)
SCP_ARGS=(-P "$TARGET_PORT" -i "$KEY_FILE" -o IdentitiesOnly=yes -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no)
DESTINATION="${TARGET_USER}@${TARGET_HOST}"

if [[ "$DRY_RUN" == 1 ]]; then
    if [[ -n "$SOURCE_ALIAS" ]]; then
        printf 'Fetch through local PC: scp %q %q\n' "${SOURCE_ALIAS}:${SOURCE_BUNDLE}" "./hero_setup_20261002.tar.gz"
    fi
    printf 'Target: %s, port %s, key %s\n' "$DESTINATION" "$TARGET_PORT" "$KEY_FILE"
    printf 'Create target directory: %s\n' "$TARGET_ROOT"
    printf 'Upload archive: %s\n' "${BUNDLE:-./hero_setup_20261002.tar.gz}"
    printf 'Extract with --keep-old-files; verify payload hashes; do not install or train.\n'
    exit 0
fi

[[ -r "$KEY_FILE" ]] || { printf 'Local SSH key is not readable: %s\n' "$KEY_FILE" >&2; exit 2; }
if [[ -n "$SOURCE_ALIAS" ]]; then
    [[ "$SOURCE_ALIAS" =~ ^[A-Za-z0-9_.@-]+$ ]] || { printf 'Invalid source SSH alias.\n' >&2; exit 2; }
    [[ "$SOURCE_BUNDLE" =~ ^/[A-Za-z0-9_./-]+$ ]] || { printf 'Invalid source archive path.\n' >&2; exit 2; }
    BUNDLE="${BUNDLE:-$PWD/hero_setup_20261002.tar.gz}"
    [[ ! -e "$BUNDLE" ]] || { printf 'Local download path already exists: %s\n' "$BUNDLE" >&2; exit 2; }
    scp "${SOURCE_ALIAS}:${SOURCE_BUNDLE}" "$BUNDLE"
    scp "${SOURCE_ALIAS}:${SOURCE_BUNDLE}.sha256" "${BUNDLE}.sha256"
fi
[[ -f "$BUNDLE" ]] || { printf 'Bundle not found: %s\n' "$BUNDLE" >&2; exit 2; }
BUNDLE_NAME="$(basename "$BUNDLE")"
[[ "$BUNDLE_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { printf 'Use an archive filename containing only letters, digits, _, . or -.\n' >&2; exit 2; }

python3 - "$BUNDLE" <<'PY'
import hashlib
import re
import sys
import tarfile
from pathlib import Path, PurePosixPath

archive = Path(sys.argv[1])
checksum = Path(str(archive) + '.sha256')
if not checksum.exists():
    raise SystemExit('The matching .sha256 file is required next to the bundle.')
expected = checksum.read_text().split()[0]
if not re.fullmatch(r'[0-9a-fA-F]{64}', expected):
    raise SystemExit('Invalid archive checksum file.')
hasher = hashlib.sha256()
with archive.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        hasher.update(block)
if hasher.hexdigest().lower() != expected.lower():
    raise SystemExit('Archive SHA256 mismatch.')
with tarfile.open(archive) as stream:
    for member in stream:
        path = PurePosixPath(member.name)
        if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] != 'hero':
            raise SystemExit(f'Unsafe archive path: {member.name}')
        if not (member.isfile() or member.isdir()):
            raise SystemExit(f'Unsafe archive member type: {member.name}')
print('Archive checksum and extraction paths verified.')
PY

ssh "${SSH_ARGS[@]}" "$DESTINATION" bash -s -- "$TARGET_ROOT" <<'REMOTE_PREPARE'
set -euo pipefail
target_root="$1"
if [[ -e "$target_root/payload_inventory.json" ]]; then
    printf 'A hero migration bundle already exists at %s; refusing to overwrite it.\n' "$target_root" >&2
    exit 3
fi
mkdir -p -- "$target_root"
REMOTE_PREPARE
scp "${SCP_ARGS[@]}" "$BUNDLE" "${DESTINATION}:${TARGET_ROOT}/${BUNDLE_NAME}"
scp "${SCP_ARGS[@]}" "${BUNDLE}.sha256" "${DESTINATION}:${TARGET_ROOT}/${BUNDLE_NAME}.sha256"
ssh "${SSH_ARGS[@]}" "$DESTINATION" bash -s -- "$TARGET_ROOT" "$BUNDLE_NAME" <<'REMOTE_EXTRACT'
set -euo pipefail
target_root="$1"
archive_name="$2"
cd "$target_root"
python3 - "$archive_name" <<'PY'
import hashlib
import sys
from pathlib import Path
archive = Path(sys.argv[1])
expected = Path(str(archive) + '.sha256').read_text().split()[0]
hasher = hashlib.sha256()
with archive.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        hasher.update(block)
if hasher.hexdigest() != expected.lower():
    raise SystemExit('Uploaded archive SHA256 mismatch.')
PY
tar --keep-old-files -xzf "$archive_name" --strip-components=1 -C "$target_root"
python3 "$target_root/verify_hero.py" --target-root "$target_root"
printf '\nTransfer complete. Next, read %s/RESTORE_GUIDE.txt.\n' "$target_root"
REMOTE_EXTRACT
