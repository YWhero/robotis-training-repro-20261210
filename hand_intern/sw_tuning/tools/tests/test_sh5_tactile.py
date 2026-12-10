"""CPU integration checks for the reused hand_intern finger_mlp contract."""
from copy import deepcopy
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from gr00t.configs.base_config import Config
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.types import ModalityConfig
from gr00t.model.gr00t_n1d7 import gr00t_n1d7 as modeling, processing_gr00t_n1d7 as processing
from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline


def config(tactile=True, **overrides):
    values = dict(use_tactile=tactile, tactile_state_keys=["tactile_left", "tactile_right"] if tactile else [],
                  backbone_embedding_dim=32, hidden_size=32, input_embedding_dim=32,
                  max_num_embodiments=1, action_horizon=4, num_inference_timesteps=2, max_seq_len=16,
                  use_alternate_vl_dit=False, use_flash_attention=False, state_dropout_prob=0.0,
                  diffusion_model_cfg=dict(positional_embeddings=None, num_layers=2, num_attention_heads=2,
                                           attention_head_dim=16, norm_type="ada_norm", dropout=0.0,
                                           final_dropout=False, output_dim=32, interleave_self_attention=True))
    values.update(overrides)
    return Gr00tN1d7Config(**values)


@pytest.mark.parametrize("history", [1, 2])
def test_tactile_action_gradient_inference_and_exact_weight_restore(history):
    cfg = config(state_history_length=history)
    head = modeling.Gr00tN1d7ActionHead(cfg)
    state = torch.zeros(2, history, 132)
    state[..., :54] = torch.randn(2, history, 54)
    mask = torch.zeros(2, 4, 132)
    mask[..., :54] = 1
    data = BatchFeature(dict(state=state, tactile=torch.randn(2, history, 2, 5, 9),
                             action=torch.randn_like(mask), action_mask=mask,
                             embodiment_id=torch.zeros(2, dtype=torch.long)))
    backbone = BatchFeature(dict(backbone_features=torch.randn(2, 4, 32),
                                backbone_attention_mask=torch.ones(2, 4, dtype=torch.bool),
                                image_mask=torch.ones(2, 4, dtype=torch.bool)))
    loss = head(deepcopy(backbone), data)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    grad = head.tactile_encoder.finger[0].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    restored = modeling.Gr00tN1d7ActionHead(cfg)
    restored.load_state_dict(head.state_dict(), strict=True)
    head.eval()
    restored.eval()
    del data["action"]
    torch.manual_seed(7)
    prediction = head.get_action(deepcopy(backbone), deepcopy(data))["action_pred"]
    torch.manual_seed(7)
    other = restored.get_action(deepcopy(backbone), deepcopy(data))["action_pred"]
    assert prediction.shape == (2, 4, 132) and torch.isfinite(prediction).all()
    torch.testing.assert_close(prediction, other, rtol=0, atol=0)


def test_processor_reserves_latent_slots_and_saves_tactile_contract(monkeypatch, tmp_path):
    monkeypatch.setattr(processing, "build_processor", lambda *a, **k: MagicMock())
    monkeypatch.setattr(processing.Gr00tN1d7Processor, "data_collator_class", lambda *a, **k: None)
    keys = {"left_arm": 7, "right_arm": 7, "left_hand": 20, "right_hand": 20,
            "tactile_left": 45, "tactile_right": 45}
    modality = {"state": ModalityConfig(delta_indices=[0], modality_keys=list(keys)),
                "action": ModalityConfig(delta_indices=[0, 1, 2, 3], modality_keys=list(keys)[:4]),
                "video": ModalityConfig(delta_indices=[0], modality_keys=["cam_left_head"]),
                "language": ModalityConfig(delta_indices=[0], modality_keys=["task"])}
    proc = processing.Gr00tN1d7Processor(
        {"new_embodiment": modality}, use_tactile=True, tactile_state_keys=list(keys)[4:],
        max_state_dim=132, max_action_dim=132, max_action_horizon=4,
        image_crop_size=(8, 8), image_target_size=(8, 8))
    values = {k: np.full((1, n), 0.2, dtype=np.float32) for k, n in keys.items()}
    packed = proc._pack_state(values, list(keys))
    assert packed["state"].shape == (1, 132) and packed["state"][..., 54:].count_nonzero() == 0
    assert packed["tactile"].shape == (1, 2, 5, 9)
    dropped = proc._pack_state(values, list(keys), drop_state=True)
    assert all(v.count_nonzero() == 0 for v in dropped.values())
    proc.save_pretrained(tmp_path)
    restored = processing.Gr00tN1d7Processor.from_pretrained(tmp_path)
    assert restored.use_tactile and restored.tactile_embed_dim == 32
    assert restored.tactile_state_keys == list(keys)[4:]
    for key, tensor in restored._pack_state(values, list(keys)).items():
        torch.testing.assert_close(tensor, packed[key], rtol=0, atol=0)


def test_base_load_preserves_weights_and_tactile_checkpoint_reloads(monkeypatch, tmp_path):
    class TinyBackbone(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.projection = nn.Linear(1, 32)

    monkeypatch.setattr(modeling, "get_backbone_cls", lambda config: TinyBackbone)
    monkeypatch.setattr(processing, "Gr00tN1d7DataCollator", lambda **k: None)
    base = modeling.Gr00tN1d7(config(False))
    base.save_pretrained(tmp_path / "base")
    cfg = Config(model=config())
    cfg.training.start_from_checkpoint = str(tmp_path / "base")
    loaded = Gr00tN1d7Pipeline(cfg, tmp_path)._create_model()
    assert loaded.config.use_tactile
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[key], rtol=0, atol=0)
    loaded.save_pretrained(tmp_path / "touch")
    cfg.training.start_from_checkpoint = str(tmp_path / "touch")
    restored = Gr00tN1d7Pipeline(cfg, tmp_path)._create_model()
    for key, value in loaded.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    cfg.model.tactile_embed_dim = 16
    with pytest.raises(ValueError, match="tactile_embed_dim differs"):
        Gr00tN1d7Pipeline(cfg, tmp_path)._create_model()
