"""Render real head frames with the historical deterministic evaluation transform."""
import json
import cv2
from PIL import Image, ImageDraw
from gr00t.model.gr00t_n1d7.image_augmentations import build_image_transformations_albumentations
from audit_v21 import ROOT, DATA


if __name__ == "__main__":
    cv2.setNumThreads(1)
    keys = ["image_target_size", "image_crop_size", "random_rotation_angle",
            "color_jitter_params", "shortest_image_edge", "crop_fraction"]
    canvas = Image.new("RGB", (1280, 640), "white")
    rows = []
    settings = {}
    for column, key in enumerate(["726_729", "730_732_733"]):
        config = json.loads((ROOT / "historical_metadata" / key / "processor_config.json").read_text())["processor_kwargs"]
        selected = {name: config[name] for name in keys}
        settings[key] = selected
        _, evaluation = build_image_transformations_albumentations(**selected)
        audit = json.loads((ROOT / f"audit_{key}.json").read_text())
        video = DATA / f"original_{key}" / audit["episodes"][0]["video_path"]
        capture = cv2.VideoCapture(str(video))
        ok, bgr = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Cannot decode {video}")
        raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed = evaluation(image=raw)["image"]
        if processed.shape != (256, 256, 3):
            raise RuntimeError(f"Unexpected processed shape: {processed.shape}")
        Image.fromarray(processed).save(ROOT / "frames" / f"{key}_actual_eval_256.png")
        canvas.paste(Image.fromarray(cv2.resize(raw, (640, 360))), (column * 640, 25))
        canvas.paste(Image.fromarray(processed), (column * 640 + 192, 384))
        ImageDraw.Draw(canvas).text((column * 640 + 4, 4),
            f"{key}: raw resized preview above; actual eval 256x256 below", fill="black")
        rows.append({"dataset": key, "original_shape": list(raw.shape),
                     "processed_shape": list(processed.shape)})
    canvas.save(ROOT / "actual_preprocessing_comparison.png")
    (ROOT / "actual_preprocessing.json").write_text(json.dumps(
        {"saved_processor_settings_by_dataset": settings, "samples": rows}, indent=2) + "\n")
    print(json.dumps(rows))
