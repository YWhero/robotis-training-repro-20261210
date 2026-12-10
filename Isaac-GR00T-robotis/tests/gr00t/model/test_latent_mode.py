"""Mode conditioning must affect real actions and receive action-only recovery gradients."""

from copy import deepcopy

from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
import pytest
from tests.gr00t.model.test_tactile import backbone_output, inputs, small_config
import torch


@pytest.mark.parametrize("alternate", [False, True])
def test_losses_gradients_roundtrip_and_modes(alternate):
    cfg = small_config(
        True, use_ttg=True, use_latent_mode=True, latent_mode_dim=8, use_alternate_vl_dit=alternate
    )
    head = Gr00tN1d7ActionHead(cfg)
    data = inputs(cfg)
    data["time_to_goal"] = torch.tensor([[20.0], [0.0]])
    output = head(backbone_output(), data)
    torch.testing.assert_close(
        output["loss"],
        output["action_loss_scalar"]
        + cfg.ttg_loss_weight * output["ttg_loss"]
        + cfg.latent_mi_weight * output["latent_mi_loss"],
    )
    output["latent_mi_loss"].backward()
    for module in (head.mode_encoder, head.mode_recovery, head.action_decoder, head.model):
        assert sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None) > 0
    assert not head.mode_projection.requires_grad
    restored = Gr00tN1d7ActionHead(cfg)
    restored.load_state_dict(head.state_dict(), strict=True)
    head.eval()
    del data["action"]
    bb = backbone_output()

    def predict(noise, features):
        torch.manual_seed(15)
        return head.get_action(deepcopy(features), data, options={"mode_noise": noise})[
            "action_pred"
        ]

    zeros = torch.zeros(2, 8)
    a = predict(zeros, bb)
    torch.testing.assert_close(a, predict(zeros, bb))
    assert not torch.allclose(a, predict(torch.ones(2, 8), bb))
    changed = deepcopy(bb)
    changed["backbone_features"] = torch.randn_like(changed.backbone_features)
    assert not torch.allclose(a, predict(zeros, changed))
    with pytest.raises(ValueError, match="mode_noise"):
        predict(torch.zeros(2, 7), bb)


def test_mode_pooling_ignores_padding_and_disabled_compatibility():
    head = Gr00tN1d7ActionHead(small_config(use_latent_mode=True, latent_mode_dim=8))
    features = torch.randn(2, 4, 32)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]])
    noise = torch.zeros(2, 8)
    a = head.sample_mode(features, mask, noise)
    features[:, 2:] = 1000
    torch.testing.assert_close(a, head.sample_mode(features, mask, noise))
    plain = Gr00tN1d7ActionHead(small_config())
    assert not any("mode_" in key for key in plain.state_dict())
