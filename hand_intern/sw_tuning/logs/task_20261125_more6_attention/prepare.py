from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import shutil
import subprocess

repo = 'RobotisSW/Task_20261125_102704_inference_MCAP'
revision = 'e5967630a1b0d76c0ccc842483a260cc7ce53d05'
base = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/'
root = Path('data/task_20261125_attention_head_more6')
sessions = ['110723', '111249', '111640', '111955', '112441', '112926']
(root / 'meta').mkdir(parents=True, exist_ok=True)
(root / 'videos').mkdir(exist_ok=True)
with urlopen(f'https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000', timeout=25) as response:
    inventory = {item['path']: item for item in json.load(response) if item['type'] == 'file'}

def fetch(source, destination):
    properties = inventory[source]
    expected = properties.get('lfs', {}).get('oid')
    def validated(path):
        if not path.is_file() or path.stat().st_size != properties['size']:
            return False
        with path.open('rb') as f:
            return not expected or hashlib.file_digest(f, 'sha256').hexdigest() == expected
    if not validated(destination):
        temp = destination.with_suffix('.part')
        with urlopen(base + source, timeout=60) as response, temp.open('wb') as output:
            shutil.copyfileobj(response, output)
        if not validated(temp):
            raise ValueError(f'Incomplete download: {source}')
        temp.replace(destination)

def prepare(item):
    index, time = item
    session = f'Task_20261125_{time}_inference_MCAP'
    prefix = f'{session}/0'
    metadata = root / 'meta' / f'source_episode_{index:06}.json'
    video = root / 'videos' / f'episode_{index:06}.mp4'
    fetch(f'{prefix}/episode_info.json', metadata)
    video_source = f'{prefix}/videos/0_0/cam_left_head.mp4'
    fetch(video_source, video)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames',
        '-of', 'json', str(video),
    ]))['streams'][0]
    instruction = json.loads(metadata.read_text())['task_instruction']
    row = {'episode_index': index, 'length': int(probe['nb_read_frames']),
           'tasks': [instruction], 'source_session': session, 'source_video': video_source,
           'source_video_bytes': video.stat().st_size, 'fps': probe['avg_frame_rate']}
    print(json.dumps(row), flush=True)
    return row

with ThreadPoolExecutor(max_workers=3) as pool:
    rows = list(pool.map(prepare, enumerate(sessions, 1)))
(root / 'meta/info.json').write_text(json.dumps({
    'video_path': 'videos/episode_{episode_index:06d}.mp4', 'total_episodes': len(rows),
    'total_frames': sum(row['length'] for row in rows), 'source_repo': repo,
    'source_revision': revision, 'purpose': 'video-only attention visualization',
}, indent=2) + '\n')
(root / 'meta/episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
