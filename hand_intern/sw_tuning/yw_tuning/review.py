"""Export head-camera contact sheets for waypoint annotation and mask review."""

import argparse
import json

import cv2
import numpy as np

from prepare import WORK, condition_at, sidecar_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=(905, 943))
    parser.add_argument("episode", type=int, help="Original episode ID")
    parser.add_argument("--frames", type=int, nargs="+", help="Original frame indices")
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--overlay", action="store_true")
    args = parser.parse_args()
    row = next(
        row
        for row in sidecar_index().values()
        if (row["task"], row["source_episode"]) == (args.task, args.episode)
    )
    frames = args.frames or list(range(0, row["frames"], args.stride))
    if any(not 0 <= frame < row["frames"] for frame in frames):
        raise ValueError("Frame outside episode")
    out = WORK / "review" / f"{args.task}_{args.episode:03d}"
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(row["video"])
    try:
        for start in range(0, len(frames), 12):
            selected = frames[start : start + 12]
            panel = np.zeros(((len(selected) + 2) // 3 * 200, 960, 3), dtype=np.uint8)
            for i, frame in enumerate(selected):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, native = cap.read()
                if not ok or native.shape[:2] != (row["height"], row["width"]):
                    raise ValueError(f"Video/mask frame mismatch at {frame}")
                thumb = cv2.resize(native, (320, 180), interpolation=cv2.INTER_AREA)
                if args.overlay:
                    condition = condition_at(row["split"], row["merged_episode"], frame)
                    region = cv2.resize(condition["yw_mask"], (320, 180)) > 0.2
                    thumb[region] = 0.55 * thumb[region] + np.array([15, 90, 15])
                y, x = i // 3 * 200, i % 3 * 320
                panel[y + 20 : y + 200, x : x + 320] = thumb
                cv2.putText(panel, f"frame {frame}", (x + 6, y + 16), 0, 0.5, (255, 255, 255), 1)
            path = out / f"frames_{selected[0]:06d}_{selected[-1]:06d}.jpg"
            if not cv2.imwrite(str(path), panel):
                raise OSError(path)
            print(path)
    finally:
        cap.release()
    record = {
        "task": args.task,
        "episode": args.episode,
        "split": row["split"],
        "width": row["width"],
        "height": row["height"],
        "fps": row["fps"],
    }
    (out / "episode.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
