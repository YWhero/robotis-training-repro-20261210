"""Copy the small TTG source into this workspace and apply the local integration."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from prepare import BASELINE, REPO, WORK, sha256


def replace(root, path, original, new):
    file = root / path
    text = file.read_text()
    if text.count(original) != 1:
        raise RuntimeError(f"TTG source changed near {original!r} in {path}")
    file.write_text(text.replace(original, new))


def install(root):
    model = "gr00t/model/gr00t_n1d7/gr00t_n1d7.py"
    setup = "gr00t/model/gr00t_n1d7/setup.py"
    config = "gr00t/configs/model/gr00t_n1d7.py"
    loader = "gr00t/data/dataset/lerobot_episode_loader.py"
    dataset = "gr00t/data/dataset/sharded_single_step_dataset.py"
    replace(
        root,
        config,
        "    use_ttg: bool",
        '    yw_target_mode: str = field(default="off", kw_only=True)\n    use_ttg: bool',
    )
    replace(
        root,
        model,
        "\n\nlogger =",
        "\nfrom target_condition import TargetCondition, condition_backbone\n\n\nlogger =",
    )
    replace(
        root,
        model,
        "    def enable_ttg(self, config):",
        """        self.yw_target = None
        if config.yw_target_mode != "off":
            self.enable_yw_target(config.yw_target_mode)

    def enable_yw_target(self, mode):
        if mode not in ("B", "C") or not self.config.use_alternate_vl_dit:
            raise ValueError("Target conditioning requires mode B/C and AlternateVLDiT")
        reference = next(self.model.parameters())
        # Preserve the training RNG used by the original action expert and loader.
        with torch.random.fork_rng(devices=[]):
            self.yw_target = TargetCondition(self.config.backbone_embedding_dim, mode)
        self.yw_target.to(device=reference.device, dtype=reference.dtype)
        self.config.yw_target_mode = mode

    def enable_ttg(self, config):""",
    )
    replace(
        root,
        model,
        "        if not tune_projector:\n",
        """        if getattr(self, "yw_target", None) is not None and self.yw_target.planner is not None:
            self.yw_target.planner.requires_grad_(False)
        if not tune_projector:
""",
    )
    replace(
        root,
        model,
        "        vl_embeds = backbone_output.backbone_features\n        device",
        """        vl_embeds, backbone_output, plan = condition_backbone(
            self.yw_target, backbone_output.backbone_features, backbone_output, action_input
        )
        device""",
    )
    replace(
        root,
        model,
        '            **extras,\n            "loss": loss,',
        """            **extras,
            **({"yw_plan": plan} if plan is not None else {}),
            "loss": loss,""",
    )
    replace(
        root,
        model,
        "        vl_embeds = backbone_features\n",
        """        vl_embeds, backbone_output, plan = condition_backbone(
            self.yw_target, backbone_features, backbone_output, action_input, options
        )
""",
    )
    replace(
        root,
        model,
        '                "action_pred": actions,',
        """                **({"yw_plan": plan} if plan is not None else {}),
                "action_pred": actions,""",
    )
    replace(
        root,
        setup,
        '        logging.debug(f"Model Config: {model.config}")',
        """        if requested.yw_target_mode != model.config.yw_target_mode:
            if model.config.yw_target_mode != "off":
                raise ValueError("Target condition mode differs from checkpoint")
            model.action_head.enable_yw_target(requested.yw_target_mode)
        logging.debug(f"Model Config: {model.config}")""",
    )
    replace(
        root,
        loader,
        "        return df\n\n    def get_initial_actions",
        """        df.attrs["yw_episode_id"] = episode_id
        return df

    def get_initial_actions""",
    )
    replace(
        root,
        dataset,
        "        return self.processor(messages)",
        """        result = self.processor(messages)
        if __import__("os").environ.get("YW_TARGET_TRAIN") == "1":
            from prepare import condition_at

            result.update(condition_at(
                Path(self.dataset_path).name, episode_data.attrs["yw_episode_id"], step_index
            ))
        return result""",
    )


def main():
    runtime = WORK / ".runtime"
    fingerprint = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if runtime.is_dir():
        manifest = json.loads((runtime / "source.json").read_text())
        if manifest["bootstrap_sha256"] == fingerprint:
            return
        raise SystemExit(
            "Existing .runtime uses a different bootstrap; move it aside before rebuilding."
        )
    with tempfile.TemporaryDirectory(prefix=".runtime-build-", dir=WORK) as staging:
        root = Path(staging) / "runtime"
        shutil.copytree(
            REPO / "gr00t", root / "gr00t", ignore=shutil.ignore_patterns("__pycache__")
        )
        example = Path("examples/CYCLO/ffw_sh5_rev1")
        shutil.copytree(
            REPO / example, root / example, ignore=shutil.ignore_patterns("__pycache__")
        )
        for name in ("train_task905_ttg.py", "checkpoint_integrity.py", "ttg_stability_guard.py"):
            dest = root / "scripts" / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(REPO / "scripts" / name, dest)
        overlay = "gr00t/model/modules/vision_overlay.py"
        shutil.copy2(BASELINE / "runtime_support" / overlay, root / overlay)
        before = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))}
        install(root)
        after = {name: sha256(root / name) for name in before}
        manifest = {
            "origin": str(REPO),
            "git_head": subprocess.check_output(
                ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
            ).strip(),
            "bootstrap_sha256": fingerprint,
            "before": before,
            "patched": {key: value for key, value in after.items() if value != before[key]},
        }
        (root / "source.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(runtime)
    print(f"Created isolated source: {runtime}")


if __name__ == "__main__":
    main()
