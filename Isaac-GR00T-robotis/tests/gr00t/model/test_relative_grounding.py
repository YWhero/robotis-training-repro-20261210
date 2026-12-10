from copy import deepcopy

from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead, RelativeGroundingMLP
from tests.gr00t.model.test_tactile import backbone_output, inputs, small_config
import torch


def test_four_coordinate_encoding_and_smooth_fallback():
    torch.manual_seed(21)
    encoder = RelativeGroundingMLP(8, 16, 16 / 128)
    with torch.no_grad():
        encoder.relative_layer.weight.normal_()
        encoder.relative_layer.bias.normal_()
    pad = torch.tensor([[0.4, -0.3]]).repeat(6, 1)
    hand = torch.tensor(
        [
            [0.2, -0.3, 1],
            [1, 0, 1],
            [1.0625, 0, 1],
            [1.125, 0, 1],
            [float("nan"), float("nan"), 0],
            [0.4, -0.3, 1],
        ]
    )
    expected_weights = torch.tensor([1, 1, 0.5, 0, 0, 1.0])[:, None]
    torch.testing.assert_close(encoder.hand_weight(hand), expected_weights)

    fallback = encoder(pad)
    actual = encoder(pad, hand)
    packed_weight = torch.cat((encoder.layer1.weight, encoder.relative_layer.weight), dim=1)
    packed_bias = encoder.layer1.bias + encoder.relative_layer.bias
    packed_input = torch.cat((pad, pad - hand[:, :2].nan_to_num()), dim=1)
    full = encoder.layer2(
        torch.nn.functional.linear(packed_input, packed_weight, packed_bias).relu()
    )
    torch.testing.assert_close(actual, torch.lerp(fallback, full, expected_weights))
    assert torch.equal(actual[4], fallback[4])
    assert not torch.equal(actual[5], fallback[5])


def test_invalid_coordinates_do_not_update_the_relative_branch():
    encoder = RelativeGroundingMLP(4, 8, 16 / 128)
    with torch.no_grad():
        encoder.layer1.bias.fill_(1)
    pad = torch.zeros((2, 2))
    hand = torch.tensor([[1.2, 0, 1], [float("nan"), 0, 0]])
    encoder(pad, hand).sum().backward()
    assert torch.count_nonzero(encoder.relative_layer.weight.grad) == 0
    assert torch.count_nonzero(encoder.relative_layer.bias.grad) == 0

    encoder.zero_grad(set_to_none=True)
    hand[0] = torch.tensor([0.4, 0, 1])
    encoder(pad, hand).sum().backward()
    assert torch.count_nonzero(encoder.relative_layer.weight.grad) > 0


def test_relative_condition_reaches_training_and_reloaded_inference():
    torch.manual_seed(35)
    cfg = small_config(
        True,
        use_ttg=True,
        use_latent_mode=True,
        latent_mode_dim=8,
        latent_mi_weight=0.1,
        attention_grounding_layer=15,
        attention_grounding_hand_margin=16 / 128,
    )
    head = Gr00tN1d7ActionHead(cfg).eval()
    with torch.no_grad():
        head.grounding_encoder.layer2.weight.normal_(std=0.1)
        head.grounding_encoder.relative_layer.weight.normal_(std=0.1)
    features = backbone_output()
    features["grounding_xy"] = torch.tensor([[0.5, -0.3], [0.3, 0.2]])
    features["grounding_valid"] = torch.tensor([True, True])
    data = inputs(cfg)
    data["time_to_goal"] = torch.tensor([[30.0], [10.0]])
    data["grounding_hand_point"] = torch.tensor([[-0.4, 0.4, 1.0], [1.2, 1.2, 1.0]])
    result = head(deepcopy(features), data)
    expected = result["action_loss_scalar"] + 0.1 * (result["ttg_loss"] + result["latent_mi_loss"])
    torch.testing.assert_close(result["loss"], expected)
    result["loss"].backward()
    assert torch.count_nonzero(head.grounding_encoder.relative_layer.weight.grad) > 0

    reloaded = Gr00tN1d7ActionHead(cfg).eval()
    reloaded.load_state_dict(head.state_dict(), strict=True)
    del data["action"]

    def predict(model, action_input):
        torch.manual_seed(17)
        return model.get_action(
            deepcopy(features), action_input, options={"mode_noise": torch.zeros(2, 8)}
        )["action_pred"]

    result = predict(head, data)
    torch.testing.assert_close(result, predict(reloaded, data))
    del data["grounding_hand_point"]
    fallback = predict(reloaded, data)
    assert not torch.allclose(result[0], fallback[0])
    torch.testing.assert_close(result[1], fallback[1])
