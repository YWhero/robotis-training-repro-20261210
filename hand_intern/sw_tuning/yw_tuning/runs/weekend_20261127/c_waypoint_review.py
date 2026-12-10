"""Build contact sheets and hand-closure cues for the weekend C planner labels."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN.parents[1]))
from prepare import DATA, load_episode, sidecar_index

EPISODES = {
    905: (14, 27, 34, 36, 41, 51, 52, 54, 55, 67),
    943: (15, 29, 39, 43, 58, 60, 67, 71, 73, 85),
}


def review(row):
    task, episode, split = row['task'], row['source_episode'], row['split']
    merged, length = row['merged_episode'], row['frames']
    frame_data = pd.read_parquet(DATA / split / f'data/chunk-000/episode_{merged:06d}.parquet')
    hand_joints = slice(34, 54) if task == 905 else slice(14, 34)
    actions = np.stack(frame_data['action'])[:, hand_joints]
    tactile_side = 'right' if task == 905 else 'left'
    touch = np.percentile(np.stack(frame_data[f'observation.tactile.{tactile_side}']), 95, axis=1)
    touch = pd.Series(touch).rolling(7, center=True, min_periods=1).median().to_numpy()
    finger_diff = np.r_[np.zeros(5), np.linalg.norm(actions[5:] - actions[:-5], axis=1)]
    baseline = np.median(touch[:max(20, int(length * .2))])
    threshold = baseline + max(8, .28 * (np.percentile(touch, 85) - baseline))
    sustained = np.convolve((touch > threshold).astype(int), np.ones(7), mode='same') >= 6
    candidates = np.flatnonzero(sustained & (np.arange(length) > length * .32))
    contact = int(candidates[0]) if len(candidates) else int(length * .63)
    bounds = np.arange(max(int(length * .3), contact - 32), min(length, contact + 8))
    close = int(bounds[np.argmax(finger_diff[bounds])]) if len(bounds) else contact
    selected = sorted(set(np.clip(
        [0, int(.36 * length), close - 55, close - 28, close - 12, close, contact + 10,
         contact + 38, contact + 68, contact + 98, int(.88 * length), int(.95 * length)],
        0, length - 1)))
    cap = cv2.VideoCapture(row['video'])
    masks, _, _ = load_episode(split, merged)
    # Keep a full view for stationary-background checks and use the frame-native normalized coordinates.
    panel = np.zeros(((len(selected) + 3) // 4 * 156, 960, 3), dtype=np.uint8)
    try:
        for i, frame in enumerate(selected):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f'{task}/{episode}/{frame}: video unavailable')
            small = cv2.resize(image, (240, 135), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(masks[frame], (240, 135)) > 60
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(small, contours, -1, (80, 170, 0), 1)
            y, x = i // 4 * 156, i % 4 * 240
            panel[y + 21:y + 156, x:x + 240] = small
            cv2.putText(panel, f'{frame} T{touch[frame]:.0f} D{finger_diff[frame]:.2f}',
                        (x + 4, y + 14), 0, .39, (255, 255, 255), 1, cv2.LINE_AA)
    finally:
        cap.release()
    cv2.imwrite(str(RUN / 'c_review' / f'{task}_{episode:03d}.jpg'), panel)
    return {'task': task, 'episode': episode, 'split': split, 'length': length,
            'frames': [int(x) for x in selected], 'estimated_contact': contact, 'closure_motion_peak': close}


if __name__ == '__main__':
    cv2.setNumThreads(1)
    (RUN / 'c_review').mkdir(exist_ok=True)
    rows = [r for r in sidecar_index().values() if r['source_episode'] in EPISODES[r['task']]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        reviewed = list(pool.map(review, rows))
    (RUN / 'c_review' / 'cues.json').write_text(json.dumps(reviewed, indent=2) + '\n')
