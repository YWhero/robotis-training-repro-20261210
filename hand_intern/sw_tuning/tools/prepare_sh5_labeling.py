"""Build video-only labeling views of existing SH5 conversions; never training data."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[1]
sys.path.insert(0, str(WORK / 'cyclo_intelligence/cyclo_data'))
from cyclo_data.converter.video_sync import remux_selected_frames

CAMS = ('cam_left_head', 'cam_left_wrist', 'cam_right_wrist')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def feature(path, length):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.frames != length or float(stream.average_rate) != 30:
            raise ValueError(f'Video frame count/FPS mismatch: {path}')
        next(container.decode(video=0))
        return {'dtype': 'video', 'shape': [stream.height, stream.width, 3],
                'names': ['height', 'width', 'channels']}


def prepare_episode(job):
    task, ep, source_root, out_root, pilot_root = job
    source, out = Path(source_root), Path(out_root)
    receipt = out / '_labeling' / f'episode_{ep:06d}.json'
    if receipt.exists():
        record = json.loads(receipt.read_text())
        for cam in CAMS:
            feature(out / record['videos'][cam], record['length'])
        return record
    mapping = json.loads((source / '_conversion' / f'episode_{ep:06d}.json').read_text())
    raw = Path(mapping['source'])
    instruction = f'Use the {"right" if task == "000905" else "left"} hand to pick up a white sanitary pad from the box and hold it.'
    record = {'episode_index': ep, 'source_task': task,
              'source_episode_index': mapping['source_episode_index'], 'tasks': [instruction],
              'source_conversion': str(source), 'source_raw': str(raw),
              'source_instruction': mapping['tasks'], 'videos': {}, 'features': {}}
    if task == '000943' and ep == 0:
        # Keep the exact 540-frame grid, instructions, and pixels used by saved seeds.
        pilot = Path(pilot_root)
        metadata = json.loads((pilot / 'meta/episodes.jsonl').read_text().splitlines()[0])
        record.update(length=metadata['length'], tasks=metadata['tasks'], reused_pilot=str(pilot))
        grid_table = pq.read_table(pilot / '_conversion/episode_000000_alignment.parquet')
        for cam in CAMS:
            rel = f'videos/chunk-000/observation.images.rgb.{cam}/episode_{ep:06d}.mp4'
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.link(pilot / rel, target)
            record['videos'][cam] = rel
            record['features']['observation.images.rgb.' + cam] = feature(target, record['length'])
        record['alignment'] = 'exact existing pilot grid; saved prompt coordinates unchanged'
    else:
        table = pq.read_table(source / '_conversion' / f'episode_{ep:06d}_alignment.parquet')
        original_grid = table['grid_ns'].to_numpy()
        times, paths = {}, {}
        for cam in CAMS:
            found = list(raw.rglob(cam + '.mp4'))
            if len(found) != 1:
                raise ValueError(f'Expected one source camera video: {raw}, {cam}')
            paths[cam] = found[0]
            sidecar = pq.read_table(paths[cam].with_name(cam + '_timestamps.parquet'))
            times[cam] = sidecar['header_stamp_ns'].to_numpy()
            if not np.all(np.diff(times[cam]) > 0):
                raise ValueError(f'Nonmonotonic timestamps: {paths[cam]}')
        lo, hi = max(t[0] for t in times.values()), min(t[-1] for t in times.values())
        keep = (original_grid >= lo) & (original_grid <= hi)
        grid = original_grid[keep]
        if len(grid) < 1 or not np.all(np.diff(np.flatnonzero(keep)) == 1):
            raise ValueError(f'Invalid camera overlap: {task}/{ep}')
        rotations = yaml.safe_load((raw / 'camera_info/camera_metadata.yaml').read_text())['cameras']
        alignment = {'grid_ns': grid}
        record.update(length=len(grid), trimmed_head_grid_rows=int((~keep).sum()),
                      grid_start_ns=int(grid[0]), grid_end_ns=int(grid[-1]),
                      alignment='existing causal 30Hz grid restricted to all-three-camera overlap; previous camera sample',
                      camera_alignment={})
        for cam in CAMS:
            ids = np.searchsorted(times[cam], grid, side='right') - 1
            rel = f'videos/chunk-000/observation.images.rgb.{cam}/episode_{ep:06d}.mp4'
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(paths[cam])) as container:
                stream = container.streams.video[0]
                if stream.frames != len(times[cam]):
                    raise ValueError(f'Source video/timestamp mismatch: {paths[cam]}')
                rotation = rotations[cam].get('rotation_deg', 0) if stream.codec_context.name == 'mjpeg' else 0
            reuse = bool(cam == 'cam_left_head' and keep.all())
            if reuse and not np.array_equal(ids, table[cam + '_source_frame'].to_numpy()):
                raise ValueError(f'Head-camera alignment changed: {task}/{ep}')
            if not target.exists():
                if reuse:
                    os.link(source / rel, target)
                else:
                    temporary = target.with_name(target.stem + '.pending.mp4')
                    temporary.unlink(missing_ok=True)
                    remux_selected_frames(paths[cam], ids, temporary, 30, rotation_deg=rotation)
                    temporary.replace(target)
            record['videos'][cam] = rel
            record['features']['observation.images.rgb.' + cam] = feature(target, len(grid))
            record['camera_alignment'][cam] = {'head_video_reused': reuse, 'rotation_deg': rotation,
                                              'max_sample_age_ms': float((grid - times[cam][ids]).max() / 1e6)}
            alignment[cam + '_source_frame'] = ids
            alignment[cam + '_source_ns'] = times[cam][ids]
        grid_table = pa.table(alignment)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(grid_table, receipt.with_name(f'episode_{ep:06d}_alignment.parquet'))
    write_json(receipt, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    os.environ.update(CYCLO_H264_ENCODER='libx264', CYCLO_X264_PRESET='veryfast',
                      CYCLO_X264_CRF='18', CYCLO_X264_THREADS='2', CYCLO_FFMPEG_THREADS='2')
    pilot = ROOT.parent / 'workspaces/task000943/lerobot/Task_000943_SH5_pilot_lerobot_v21'
    for task in ('000943', '000905'):
        source = ROOT.parent / f'data/lerobot/Task_{task}_SH5_head_tactile_lerobot_v21'
        out = args.output.resolve() / ('task' + task)
        episodes = [json.loads(line)['episode_index'] for line in (source / 'meta/episodes.jsonl').read_text().splitlines()]
        jobs = [(task, ep, str(source), str(out), str(pilot)) for ep in episodes]
        records = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(prepare_episode, job) for job in jobs]
            for future in as_completed(futures):
                try:
                    record = future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise
                records.append(record)
                print(f'Task {task}: {len(records)}/{len(jobs)} episode {record["episode_index"]} ({record["length"]} frames)', flush=True)
        records.sort(key=lambda r: r['episode_index'])
        meta = out / 'meta'
        meta.mkdir(parents=True, exist_ok=True)
        write_json(meta / 'info.json', {'codebase_version': 'v2.1', 'labeling_only': True,
                   'fps': 30, 'total_episodes': len(records), 'total_frames': sum(r['length'] for r in records),
                   'chunks_size': 1000, 'features': records[0]['features'],
                   'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'})
        write_json(meta / 'modality.json', {'video': {cam: {'original_key': 'observation.images.rgb.' + cam} for cam in CAMS}})
        (meta / 'episodes.jsonl').write_text(''.join(json.dumps({k: r[k] for k in ('episode_index', 'length', 'tasks', 'source_task', 'source_episode_index')}) + '\n' for r in records))
        if task == '000943':
            jobs_dir = out / 'labels/sam2_semantic/jobs'
            jobs_dir.mkdir(parents=True, exist_ok=True)
            for cam in CAMS:
                original = pilot / 'labels/sam2_semantic/jobs' / f'episode_000000_{cam}'
                if original.exists():
                    target = jobs_dir / original.name
                    if target.is_symlink() and target.resolve() == original.resolve():
                        continue
                    if target.exists():
                        raise ValueError(f'Annotation conflict: {target}')
                    target.symlink_to(original.resolve(), target_is_directory=True)
        write_json(out / 'preparation_receipt.json', {'created_at_utc': datetime.now(timezone.utc).isoformat(),
                   'labeling_only': True, 'source_dataset': str(source), 'episodes': len(records),
                   'frames': sum(r['length'] for r in records),
                   'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'note': 'Video-only annotation workspace. No training conversion, state/action edits, or source video edits.'})


if __name__ == '__main__':
    main()
