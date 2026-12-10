"""Keep attention-grounded action training compatible with the baseline."""

from copy import deepcopy

from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
from gr00t.model.modules.attention_grounding import point_from_attention
import numpy as np
import pytest
from tests.gr00t.model.test_tactile import backbone_output, inputs, small_config
import torch


def test_peak_component_and_invalid_maps():
    grid = np.zeros((8, 8), dtype=np.float32)
    grid[2, 5:7] = (0.5, 0.3)
    grid[6, 0] = 0.2
    xy, valid = point_from_attention(grid, 2)
    assert valid
    np.testing.assert_allclose(xy, (2 * (5.5 * 0.5 + 6.5 * 0.3) / 0.8 / 8 - 1, -0.375))
    assert point_from_attention(np.full((8, 8), 1 / 64), 2) == ((0, 0), False)
    grid[2, 5] = np.nan
    assert point_from_attention(grid, 2) == ((0, 0), False)


@pytest.mark.parametrize("alternate", [False, True])
def test_zero_start_trainable_and_inference(alternate):
    cfg = small_config(
        True,
        use_ttg=True,
        use_latent_mode=True,
        latent_mode_dim=8,
        latent_mi_weight=0.1,
        use_alternate_vl_dit=alternate,
    )
    baseline = Gr00tN1d7ActionHead(cfg).eval()
    grounded_cfg = deepcopy(cfg)
    grounded_cfg.attention_grounding_layer = 15
    grounded = Gr00tN1d7ActionHead(grounded_cfg).eval()
    missing, unexpected = grounded.load_state_dict(baseline.state_dict(), strict=False)
    assert len(missing) == 4 and all(k.startswith("grounding_encoder.") for k in missing)
    assert not unexpected

    features = backbone_output()
    features["grounding_xy"] = torch.tensor([[-0.8, -0.3], [0.1, 0.7]])
    features["grounding_valid"] = torch.tensor([True, False])
    data = inputs(cfg)
    data["time_to_goal"] = torch.tensor([[30.0], [10.0]])
    torch.manual_seed(14)
    plain = baseline(deepcopy(features), data)
    torch.manual_seed(14)
    spatial = grounded(deepcopy(features), data)
    torch.testing.assert_close(spatial["loss"], plain["loss"], rtol=0, atol=0)
    torch.testing.assert_close(
        spatial["loss"],
        spatial["action_loss_scalar"] + 0.1 * spatial["ttg_loss"] + 0.1 * spatial["latent_mi_loss"],
    )
    spatial["loss"].backward()
    assert grounded.grounding_encoder.layer2.weight.grad.abs().sum() > 0
    assert grounded.grounding_encoder.layer1.weight.grad.abs().sum() == 0

    with torch.no_grad():
        grounded.grounding_encoder.layer2.weight.normal_(std=0.1)
        grounded.grounding_encoder.layer2.bias.fill_(0.1)
    assert torch.count_nonzero(grounded.encode_grounding(features)[1]) == 0
    features["grounding_xy"][1] = torch.nan
    restored = Gr00tN1d7ActionHead(grounded_cfg).eval()
    restored.load_state_dict(grounded.state_dict(), strict=True)
    del data["action"]

    def predict(model, observation):
        torch.manual_seed(17)
        return model.get_action(
            deepcopy(observation), data, options={"mode_noise": torch.zeros(2, 8)}
        )["action_pred"]

    prediction = predict(grounded, features)
    assert torch.isfinite(prediction).all()
    torch.testing.assert_close(prediction, predict(restored, features))
    changed = deepcopy(features)
    changed["grounding_xy"][0] *= -1
    alternative = predict(grounded, changed)
    assert not torch.allclose(prediction[0], alternative[0])
    torch.testing.assert_close(prediction[1], alternative[1])
