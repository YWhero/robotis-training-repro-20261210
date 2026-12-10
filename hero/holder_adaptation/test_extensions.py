"""Focused CPU tests on real Qwen3-VL gradients and saved native processors."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

from extensions import configure_images, optimizer_groups, select_vision_tail, GradientAudit, install_local_assets
from prepare_data import HERO
from train import parser, plan, build_config
from evaluate import first_low_command, replay_metrics


def tiny_model():
    from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
    config = Qwen3VLConfig(text_config={"vocab_size": 16, "hidden_size": 32,
        "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 8,
        "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
        vision_config={"depth": 4, "hidden_size": 32, "intermediate_size": 64,
        "num_heads": 4, "out_hidden_size": 32, "patch_size": 16, "spatial_merge_size": 2,
        "temporal_patch_size": 2, "num_position_embeddings": 16,
        "deepstack_visual_indexes": [0, 1]}, image_token_id=2, video_token_id=3,
        vision_start_token_id=4, vision_end_token_id=5, tie_word_embeddings=False)
    config._attn_implementation = "sdpa"
    backbone = Qwen3Backbone.__new__(Qwen3Backbone)
    torch.nn.Module.__init__(backbone)
    backbone.model = Qwen3VLForConditionalGeneration(config)
    backbone.tune_visual = backbone.tune_llm = False
    model = torch.nn.Module()
    model.backbone = backbone
    model.action_head = torch.nn.Linear(32, 8)
    return model


class AdaptationTests(unittest.TestCase):
    def test_native_flow_matching_loss_reaches_vision(self):
        from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
        from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
        from transformers.feature_extraction_utils import BatchFeature
        torch.manual_seed(42)
        model = tiny_model()
        config = Gr00tN1d7Config(backbone_embedding_dim=32, input_embedding_dim=32,
            hidden_size=32, max_state_dim=16, max_action_dim=8, action_horizon=24,
            max_seq_len=64, max_num_embodiments=1, state_dropout_prob=.3, attn_dropout=0.,
            diffusion_model_cfg={"num_layers": 2, "num_attention_heads": 2,
                "attention_head_dim": 16, "norm_type": "ada_norm", "dropout": 0.,
                "final_dropout": False, "output_dim": 32, "interleave_self_attention": True})
        model.action_head = Gr00tN1d7ActionHead(config)
        select_vision_tail(model, 2)
        inputs = {"input_ids": torch.tensor([[4, 2, 2, 2, 2, 5, 6]]),
                  "attention_mask": torch.ones(1, 7, dtype=torch.long),
                  "pixel_values": torch.randn(16, 1536),
                  "image_grid_thw": torch.tensor([[1, 4, 4]])}
        action = BatchFeature(data={"state": torch.randn(1, 1, 16),
            "action": torch.randn(1, 24, 8), "action_mask": torch.ones(1, 24, 8),
            "embodiment_id": torch.zeros(1, dtype=torch.long)})
        loss = model.action_head(model.backbone(inputs), action)["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.backbone.model.visual.blocks[3].parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.model.language_model.parameters()))

    def test_replay_separates_arm_and_gripper_metrics(self):
        truth = np.zeros((8, 8))
        truth[:4, 7] = 1.1
        predicted = truth.copy()
        predicted[:, :7] += .2
        predicted[2:4, 7] = 0.
        result = replay_metrics(predicted, truth)
        np.testing.assert_allclose(result["arm_mae_source_units"], [.2] * 7)
        self.assertEqual(result["low_command_timing_delta_frames"], -2)
        self.assertAlmostEqual(result["gripper_mae_source_units"], .275)
        self.assertIsNone(first_low_command(np.zeros(4)))

    def test_gradients_reach_selected_vision_through_frozen_language(self):
        torch.manual_seed(42)
        model = tiny_model()
        audit = select_vision_tail(model, 2)
        self.assertEqual(audit["trainable_vision_blocks"], [2, 3])
        model.train()
        data = {"input_ids": torch.tensor([[4, 2, 2, 2, 2, 5, 6]]),
                "attention_mask": torch.ones(1, 7, dtype=torch.long),
                "pixel_values": torch.randn(16, 1536),
                "image_grid_thw": torch.tensor([[1, 4, 4]])}
        features = model.backbone(data)["backbone_features"]
        model.action_head(features[:, -1]).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.backbone.model.visual.blocks[3].parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.model.language_model.parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.model.visual.blocks[0].parameters()))
        self.assertFalse(model.backbone.model.language_model.training)
        self.assertFalse(model.backbone.model.visual.blocks[0].training)
        self.assertTrue(model.backbone.model.visual.blocks[3].training)
        with tempfile.TemporaryDirectory(dir=HERO / "tmp") as output:
            callback = GradientAudit(output, True)
            callback.on_pre_optimizer_step(None, type("State", (), {"global_step": 0})(), None, model=model)
            self.assertTrue((Path(output) / "first_step_gradient_audit.json").is_file())
        frozen_before = next(model.backbone.model.language_model.parameters()).detach().clone()
        selected_parameter = next(p for p in model.backbone.model.visual.blocks[3].parameters()
                                  if p.grad is not None and p.grad.abs().sum() > 0)
        selected_before = selected_parameter.detach().clone()
        decay = {name for name, p in model.named_parameters() if p.ndim > 1}
        optimizer = torch.optim.AdamW(optimizer_groups(model, decay, 1e-4, 1e-5, 1e-5))
        optimizer.step()
        self.assertTrue(torch.equal(frozen_before, next(model.backbone.model.language_model.parameters())))
        self.assertFalse(torch.equal(selected_before, selected_parameter))

    def test_optimizer_rates_and_frozen_parameter_exclusion(self):
        model = tiny_model()
        select_vision_tail(model, 2)
        decay = {n for n, p in model.named_parameters() if p.ndim > 1}
        groups = optimizer_groups(model, decay, 1e-4, 1e-5, 1e-5)
        ids = [id(p) for group in groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        for group in groups:
            self.assertEqual(group["lr"], 1e-5 if group["group_name"].startswith("vision") else 1e-4)
            self.assertEqual(group["weight_decay"], 0. if group["group_name"].endswith("no_decay") else 1e-5)

    def test_baseline_freezes_entire_backbone_and_invalid_tail_fails(self):
        model = tiny_model()
        select_vision_tail(model, 0)
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.action_head.parameters()))
        with self.assertRaises(ValueError):
            select_vision_tail(model, 5)

    def test_actual_resolution_tokens_and_processor_roundtrip(self):
        install_local_assets()
        sys.path.insert(0, str(HERO / "groot_workspace"))
        contract = importlib.import_module("groot_n17_modality_config_3cam_right_arm_only")
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
        processor = Gr00tN1d7Processor.from_pretrained(HERO / "models/GR00T-N1.7-3B",
            modality_configs={"new_embodiment": contract.groot_n17_config},
            state_dropout_prob=.3, local_files_only=True,
            transformers_loading_kwargs={"local_files_only": True})
        raw_path = HERO / "data/paper_towel_v21/original_730_732_733/videos/chunk-000/observation.images.rgb.cam_left_head/episode_000000.mp4"
        capture = cv2.VideoCapture(str(raw_path))
        ok, frame = capture.read()
        capture.release()
        self.assertTrue(ok)
        raw = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for size in (256, 384):
            configure_images(processor, size)
            image = processor.eval_image_transform(image=raw)["image"]
            self.assertEqual(image.shape, (size, size, 3))
            patches = processor.collator.processor.image_processor(images=[Image.fromarray(image)], return_tensors="pt")
            self.assertEqual(patches["image_grid_thw"].tolist(), [[1, size // 16, size // 16]])
        with tempfile.TemporaryDirectory(dir=HERO / "tmp") as output:
            processor.save_pretrained(output)
            restored = Gr00tN1d7Processor.from_pretrained(output, local_files_only=True,
                transformers_loading_kwargs={"local_files_only": True})
            self.assertEqual(restored.shortest_image_edge, 384)
            self.assertEqual(restored.crop_fraction, .95)
            self.assertEqual(restored.state_dropout_prob, .3)
            self.assertEqual(restored.eval_image_transform(image=raw)["image"].shape, (384, 384, 3))

    def test_all_recipe_configs_keep_horizon_and_effective_batch(self):
        for profile in ("baseline", "state_dropout", "vision_tail", "vision_tail_384"):
            args = parser().parse_args(["--profile", profile, "--dataset", "730_732_733"])
            resolved = plan(args)
            config = build_config(args, resolved)
            self.assertEqual(config.training.global_batch_size * config.training.gradient_accumulation_steps, 32)
            self.assertEqual(config.data.modality_configs["new_embodiment"]["action"].delta_indices, list(range(24)))
            self.assertEqual(config.training.eval_strategy, "no")
            self.assertFalse(config.model.tune_llm)
            self.assertFalse(config.data.allow_padding)
        for cli in (["--micro-batch", "3"], ["--effective-batch", "0"], ["--min-free-gib", "0"]):
            with self.assertRaises(ValueError):
                plan(parser().parse_args(cli))
        with self.assertRaises(ValueError):
            plan(parser().parse_args(["--output", str(HERO.parent / "outside_hero")]))
        args = parser().parse_args(["--smoke"])
        smoke = plan(args)
        config = build_config(args, smoke)
        self.assertEqual(config.training.max_steps, 2)
        self.assertEqual(config.training.global_batch_size * config.training.gradient_accumulation_steps, 1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    unittest.main(verbosity=2)
