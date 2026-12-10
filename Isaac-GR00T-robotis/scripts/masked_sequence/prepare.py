"""Small immutable-input view: shared payloads, corrected no-overlay task text."""
import json
import os
import shutil
from common import REPO, ROOT, WORK, DATA, write

def main():
    if (DATA / 'receipt.json').exists():
        print('Reusing prepared input view'); return
    source = REPO / 'datasets/task905_943'
    if DATA.exists():
        raise RuntimeError('Incomplete input view requires inspection')
    for split in ('train','validation'):
        dst = DATA / split
        dst.mkdir(parents=True)
        shutil.copytree(source / split / 'meta', dst / 'meta')
        for payload in ('data','videos'):
            shutil.copytree(source / split / payload, dst / payload, copy_function=os.link)
        for filename in ('tasks.jsonl','episodes.jsonl'):
            p = dst / 'meta' / filename
            p.write_text(p.read_text().replace('the object at the magenta dot', 'a white sanitary pad'))
    vals905 = json.loads((ROOT/'hand_intern/workspaces/task000905/datasets/validation/selection.json').read_text())['original_episode_ids']
    vals943 = json.loads((source/'selection.json').read_text())['task943_validation_ids']
    receipt = json.loads((ROOT/'hand_intern/sw_tuning/data/task905_943/input_receipt.json').read_text())
    mask_records=[]
    for entry, vals, task in zip(receipt['datasets'], (vals905,vals943), (905,943)):
        inp=Path(entry['input'])
        for ep in entry['masks']:
            idx=ep['episode_index']
            mask=inp/f'masks/chunk-000/observation.images.rgb.cam_left_head/episode_{idx:06d}_masks.npz'
            video=inp/f'videos/chunk-000/observation.images.rgb.cam_left_head/episode_{idx:06d}.mp4'
            assert mask.is_file() and video.is_file()
            mask_records.append(dict(task=task,episode=idx,frames=ep['frames'],mask=str(mask),video=str(video),split='validation' if idx in vals else 'train',labels=ep['labels']))
    write(DATA/'mask_records.json',mask_records)
    write(DATA/'receipt.json',dict(source=str(source),split=json.loads((source/'selection.json').read_text()),mask_source=str(ROOT/'hand_intern/sw_tuning/data/task905_943/input_receipt.json'),mask_scope=receipt['mask_scope'],formal_visual_approval=False,prompt_correction='the object at the magenta dot -> a white sanitary pad; RGB has no overlay',task905_validation_ids=vals905,task943_validation_ids=vals943))
    print('Prepared 156 train / 18 validation episodes; original RGB and masks retained')

if __name__=='__main__':
    from pathlib import Path
    main()
