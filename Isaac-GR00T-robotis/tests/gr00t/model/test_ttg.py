"""TTG endpoint, expert gradients, disabled compatibility and serialization contracts."""

from copy import deepcopy

from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.types import EmbodimentTag, ModalityConfig
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
import numpy as np
import pandas as pd
import pytest
from tests.gr00t.model.test_tactile import (
    backbone_output,
    inputs,
    make_processor,
    no_vlm as no_vlm,
    sample,
    small_config,
)
import torch


@pytest.mark.parametrize("n", [1, 2, 151])
def test_episode_boundaries(n):
    episode = pd.DataFrame(
        {"language.task": ["task"] * n, "time_to_goal": np.arange(n - 1, -1, -1)}
    )
    mods = {"language": ModalityConfig(delta_indices=[0], modality_keys=["task"])}
    values = [
        extract_step_data(episode, i, mods, EmbodimentTag.NEW_EMBODIMENT).metadata["time_to_goal"]
        for i in range(n)
    ]
    assert values[0] == n - 1 and values[-1] == 0
    assert np.array_equal(values, np.arange(n - 1, -1, -1))


@pytest.mark.parametrize("alternate", [False, True])
def test_ttg_loss_gradients_and_inference(alternate):
    config = small_config(True, use_ttg=True, use_alternate_vl_dit=alternate)
    head = Gr00tN1d7ActionHead(config)
    data = inputs(config)
    data["time_to_goal"] = torch.tensor([[300.0], [0.0]])
    out = head(backbone_output(), data)
    assert torch.isfinite(out["loss"])
    torch.testing.assert_close(out["loss"], out["action_loss_scalar"] + 0.1 * out["ttg_loss"])
    out["loss"].backward()
    assert head.ttg_token.grad.abs().sum() > 0
    assert head.ttg_decoder[-1].weight.grad.abs().sum() > 0
    assert next(head.tactile_encoder.parameters()).grad.abs().sum() > 0
    head.eval()
    del data["time_to_goal"], data["action"]
    pred = head.get_action(backbone_output(), data)
    assert pred["ttg_pred"].shape == (2, 1)
    assert torch.isfinite(pred["ttg_pred"]).all() and (pred["ttg_pred"] >= 0).all()
    assert pred["action_pred"].shape == (2, 4, config.max_action_dim)
    off = head.get_action(backbone_output(), data, options={"use_ttg": False})
    assert "ttg_pred" not in off
    restored = Gr00tN1d7ActionHead(config)
    restored.load_state_dict(head.state_dict(), strict=True)
    torch.testing.assert_close(restored.ttg_token, head.ttg_token)


def test_no_label_leak_and_required_targets():
    config = small_config(use_ttg=True)
    head = Gr00tN1d7ActionHead(config)
    data = inputs(config)
    with pytest.raises(ValueError, match="time_to_goal"):
        head(backbone_output(), data)
    del data["action"]
    backbone = backbone_output()
    data["time_to_goal"] = torch.tensor([[999.0], [999.0]])
    torch.manual_seed(17)
    first = head.get_action(deepcopy(backbone), data)
    data["time_to_goal"] = torch.zeros(2, 1)
    torch.manual_seed(17)
    second = head.get_action(deepcopy(backbone), data)
    torch.testing.assert_close(first["ttg_pred"], second["ttg_pred"])
    torch.testing.assert_close(first["action_pred"], second["action_pred"])


def test_disabled_has_no_extra_weights_or_loss():
    head = Gr00tN1d7ActionHead(small_config())
    assert not any("ttg" in k for k in head.state_dict())
    result = head(backbone_output(), inputs(head.config))
    assert "ttg_loss" not in result
    data = inputs(head.config)
    del data["action"]
    with pytest.raises(ValueError, match="checkpoint"):
        head.get_action(backbone_output(), data, options={"use_ttg": True})


def test_processor_target_and_roundtrip(no_vlm, tmp_path):
    processor = make_processor(True)
    processor.use_ttg = True
    row = sample(True)
    row.metadata["time_to_goal"] = 42
    processed = processor([{"type": "step", "content": row}])
    assert processed["time_to_goal"].tolist() == [42.0]
    processor.save_pretrained(tmp_path)
    restored = type(processor).from_pretrained(tmp_path)
    assert restored.use_ttg
    del row.metadata["time_to_goal"]
    with pytest.raises(ValueError, match="time_to_goal"):
        processor([{"type": "step", "content": row}])
    row.actions = {}
    processor.eval()
    assert "time_to_goal" not in processor([{"type": "step", "content": row}])


def test_terminal_padding_masks_actions(no_vlm):
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset

    processor = make_processor(True)
    processor.use_ttg = True
    row = sample(True)
    row.metadata.update(time_to_goal=0, action_valid_mask=[True, False, False, False])
    processed = processor([{"type": "step", "content": row}])
    assert processed["action_mask"][0].sum() == 54
    assert processed["action_mask"][1:].sum() == 0
    dataset = object.__new__(ShardedSingleStepDataset)
    from unittest.mock import Mock

    dataset.episode_loader = Mock()
    dataset.episode_loader.get_episode_length.return_value = 7
    dataset.action_horizon = 4
    dataset.allow_padding = True
    assert dataset.get_effective_episode_length(0) == 7
    dataset.allow_padding = False
    assert dataset.get_effective_episode_length(0) == 4


@pytest.mark.parametrize("latent", [False, True])
def test_full_model_transfer_checkpoint_and_policy(no_vlm, tmp_path, load_hf_model_weights, latent):
    from gr00t.configs.base_config import Config
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from tests.gr00t.model.test_tactile import modality_config

    with load_hf_model_weights():
        base = Gr00tN1d7(small_config())
        base.save_pretrained(tmp_path / "base")
        cfg = Config(model=small_config(True, use_ttg=True, use_latent_mode=latent))
        cfg.training.start_from_checkpoint = str(tmp_path / "base")
        model = Gr00tN1d7Pipeline(cfg, tmp_path)._create_model()
        for key, value in base.state_dict().items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        data = inputs(model.config)
        data["time_to_goal"] = torch.tensor([[0.0], [100.0]])
        model(dict(data))["loss"].backward()
        target = tmp_path / "ttg"
        model.save_pretrained(target)
        processor = make_processor(True)
        processor.use_ttg = True
        processor.save_pretrained(target)
        cfg.training.start_from_checkpoint = str(target)
        restored = Gr00tN1d7Pipeline(cfg, tmp_path)._create_model()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
        policy = Gr00tPolicy("new_embodiment", str(target), device="cpu", use_tactile=True)
        row = sample(True)
        observation = {
            "state": {k: v[None] for k, v in row.states.items()},
            "video": {
                k: np.zeros((1, 1, 8, 8, 3), dtype=np.uint8)
                for k in modality_config()[0]["video"].modality_keys
            },
            "language": {"annotation.human.task_description": [["hold the objects"]]},
        }
        actions, info = policy.get_action(observation)
        assert sum(v.shape[-1] for v in actions.values()) == 54
        assert info["time_to_goal"].shape == (1, 1)
        assert np.isfinite(info["time_to_goal"]).all()
        _, off = policy.get_action(observation, options={"use_ttg": False})
        assert "time_to_goal" not in off
        cfg.model.ttg_scale = 10
        with pytest.raises(ValueError, match="ttg_scale differs"):
            Gr00tN1d7Pipeline(cfg, tmp_path)._create_model()
