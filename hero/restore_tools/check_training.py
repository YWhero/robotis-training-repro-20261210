#!/usr/bin/env python3
"""Offline training-entrypoint and tiny-kernel checks; no dataset or training run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if Path(sys.prefix).resolve() != root / "Isaac-GR00T/.venv":
        raise RuntimeError("Use hero/groot_workspace/run_python.sh to run this check")
    report = {"checks": {}, "failures": [], "scope": "No dataset, model weights, or training loaded"}

    def check(name, function):
        try:
            report["checks"][name] = function()
        except Exception as error:
            report["failures"].append(f"{name}: {type(error).__name__}: {error}")

    for relative in ("Isaac-GR00T", "grootn1.7_tune/Isaac-GR00T"):
        repo = root / relative
        def entrypoint(repo=repo):
            env = dict(os.environ, PYTHONPATH=str(repo) + os.pathsep + str(root / "groot_workspace"),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
            command = [sys.executable, str(repo / "gr00t/experiment/launch_finetune.py"), "--help"]
            result = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=120)
            filename = "main" if repo == root / "Isaac-GR00T" else "tune"
            (root / f"logs/{filename}_launcher_help.txt").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(f"exit={result.returncode}; see logs/{filename}_launcher_help.txt")
            return "passed"
        check(relative + " --help", entrypoint)

    def processor():
        from transformers import AutoProcessor
        value = AutoProcessor.from_pretrained(root / "models/Cosmos-Reason2-2B", local_files_only=True)
        return type(value).__name__
    check("offline_cosmos_processor", processor)

    def decoder():
        from torchcodec.decoders import VideoDecoder
        sample = root / "tmp/hero_decoder_smoke.mp4"
        if not sample.resolve().is_relative_to(root):
            raise RuntimeError("Decoder sample path escapes hero")
        encoder_env = os.environ.copy()
        encoder_env.pop("LD_LIBRARY_PATH", None)
        subprocess.run(["/usr/bin/ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "color=c=blue:s=64x48:r=10", "-frames:v", "4", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(sample)], env=encoder_env, check=True, timeout=30)
        video = VideoDecoder(str(sample), device="cpu")
        if len(video) != 4 or tuple(video[0].shape) != (3, 48, 64):
            raise RuntimeError("Decoded frame count or shape differs")
        return {"frames": len(video), "shape": list(video[0].shape)}
    check("video_decode", decoder)

    if args.gpu:
        def kernels():
            import torch
            from flash_attn import flash_attn_func
            q = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn_like(q, requires_grad=True)
            v = torch.randn_like(q, requires_grad=True)
            result = flash_attn_func(q, k, v)
            result.float().square().mean().backward()
            torch.cuda.synchronize()
            if not all(torch.isfinite(t).all().item() for t in (result, q.grad, k.grad, v.grad)):
                raise RuntimeError("Nonfinite attention output/gradient")
            props = torch.cuda.get_device_properties(0)
            return {"flash_attention_forward_backward": "passed", "name": props.name,
                    "capability": [props.major, props.minor], "sm_count": props.multi_processor_count,
                    "total_memory_bytes": props.total_memory}
        check("gpu_kernels", kernels)
    (root / "logs/training_readiness.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return bool(report["failures"])


if __name__ == "__main__":
    raise SystemExit(main())
