"""Publish reviewed Task943 points with concurrent-edit checks and API readback."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import urllib.request
from labeling_storage import atomic_json, digest

OUT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:8770/task000943_head'
CAMERA = 'observation.images.rgb.cam_left_head'

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as response:
        return json.load(response)

def main():
    state = get('/api/state')
    assert Path(state['dataset']).name == 'Task_000943_SH5_head_tactile_lerobot_v21'
    assert state['camera'] == CAMERA
    episodes = {e['episode']: e for e in state['episodes']}
    reference = json.loads((OUT / 'reference_episode29.json').read_text())
    assert get('/api/seed?episode=29') == reference, 'Episode29 reference changed'
    reference_hashes = {ep: digest(get(f'/api/seed?episode={ep}')) for ep in range(30)}
    candidates = []
    for ep in range(30, 58):
        seed = json.loads((OUT / f'ep{ep:03d}/seed.json').read_text())
        expected = list(range(0, episodes[ep]['length'], 20))
        assert seed['schema_version'] == 2 and seed['episode'] == ep
        assert seed['camera'] == CAMERA and (seed['width'], seed['height']) == (1280, 720)
        assert [(o['id'], o['name']) for o in seed['objects']] == [(1, 'target_pad_package'), (2, 'left_gripper')]
        for obj in seed['objects']:
            assert [p['frame'] for p in obj['prompts']] == expected
            for prompt in obj['prompts']:
                assert len(prompt['points']) == len(prompt['labels'])
                assert set(prompt['labels']) == {0, 1}
                assert all(0 <= x < 1280 and 0 <= y < 720 for x, y in prompt['points'])
                includes = {tuple(xy) for xy, label in zip(prompt['points'], prompt['labels']) if label == 1}
                excludes = {tuple(xy) for xy, label in zip(prompt['points'], prompt['labels']) if label == 0}
                assert not includes & excludes
        for a, b in zip(seed['objects'][0]['prompts'], seed['objects'][1]['prompts']):
            pa = {tuple(xy) for xy, label in zip(a['points'], a['labels']) if label}
            pb = {tuple(xy) for xy, label in zip(b['points'], b['labels']) if label}
            assert not pa & pb
        current = get(f'/api/seed?episode={ep}')
        assert current == {} or current == seed, f'Preserve concurrent user annotations: episode {ep}'
        assert get(f'/api/job?episode={ep}')['status'] in ('unlabelled', 'seed_selected')
        candidates.append((ep, seed))
    assert sum(len(s['objects'][0]['prompts']) for _, s in candidates) == 771
    receipt = {
        'started_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        'dataset': state['dataset'], 'camera': CAMERA, 'reference_episode': 29,
        'reference_seed_hashes': reference_hashes, 'frame_step': 20,
        'review': 'All 771 sampled original frames and point overlays visually reviewed; native crops used to correct gripper/package boundary points. Episode29 supplies label semantics, with coordinates individually chosen for each episode.',
        'source_code_modified': False, 'dataset_sam_generation_started': False,
        'episodes': [], 'complete': False,
    }
    atomic_json(OUT / 'receipt.json', receipt)
    token = get('/api/server')['token']
    for ep, seed in candidates:
        current = get(f'/api/seed?episode={ep}')
        assert current == {} or current == seed, f'Concurrent user edits: episode {ep}'
        job = get(f'/api/job?episode={ep}')
        assert job['status'] in ('unlabelled', 'seed_selected'), (ep, job['status'])
        if current != seed:
            request = urllib.request.Request(
                BASE + '/api/seed', method='POST', data=json.dumps(seed).encode(),
                headers={'Content-Type': 'application/json', 'X-Label-Token': token},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                job = json.load(response)
        assert job['status'] == 'seed_selected'
        assert get(f'/api/seed?episode={ep}') == seed
        receipt['episodes'].append({
            'episode': ep, 'source_frames': episodes[ep]['length'],
            'sampled_frames': len(seed['objects'][0]['prompts']),
            'include_points': sum(sum(p['labels']) for o in seed['objects'] for p in o['prompts']),
            'exclude_points': sum(p['labels'].count(0) for o in seed['objects'] for p in o['prompts']),
            'seed_hash': digest(seed), 'status': job['status'], 'readback_verified': True,
        })
        atomic_json(OUT / 'receipt.json', receipt)
        print(f'saved episode {ep}', flush=True)
    assert all(digest(get(f'/api/seed?episode={ep}')) == h for ep, h in reference_hashes.items())
    receipt.update({
        'complete': True, 'finished_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        'total_sampled_frames': sum(e['sampled_frames'] for e in receipt['episodes']),
        'total_include_points': sum(e['include_points'] for e in receipt['episodes']),
        'total_exclude_points': sum(e['exclude_points'] for e in receipt['episodes']),
        'reference_seeds_unchanged': True,
    })
    atomic_json(OUT / 'receipt.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k.startswith('total_') or k == 'complete'}), flush=True)

if __name__ == '__main__':
    main()
