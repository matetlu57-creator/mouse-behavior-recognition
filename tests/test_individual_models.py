"""Behavioral contracts for individual models; no model-accuracy claims.

These tests exercise missing observations, time padding, shared mouse weights,
and differentiable outputs. They use synthetic features because an Attack-only
sample cannot validate supervised grooming or rear/climb classification.
"""

import pytest
import torch

from mouse_behavior.models.individual import (
    IndividualBiLSTM,
    IndividualTCN,
    IndividualTransformer,
    build_individual_model,
)


MODEL_NAMES = ("tcn", "multiscale_tcn", "bilstm", "transformer")
INPUT_DIM = 53
NUM_CLASSES = 2


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workload():
    """Avoid starting many CPU threads for tiny tensors; restore caller settings."""
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original_threads)


@pytest.fixture(params=MODEL_NAMES)
def model(request):
    torch.manual_seed(1701)
    return build_individual_model(request.param, INPUT_DIM, NUM_CLASSES)


def test_observed_predictions_support_finite_gradients(model):
    features = torch.randn(2, 3, 17, INPUT_DIM)
    mask = torch.ones(2, 3, 17, dtype=torch.bool)
    mask[0, 2] = False
    mask[0, 1, 5:8] = False
    mask[1, 0, :3] = False
    mask[1, 0, -4:] = False
    features[~mask] = float("nan")

    model.train()
    logits = model(features, mask)
    assert logits.shape == (2, 3, 17, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    assert torch.count_nonzero(logits[~mask]) == 0

    logits[mask].square().mean().backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients and all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g) > 0 for g in gradients)


def test_external_time_padding_does_not_change_predictions(model):
    model.eval()
    features = torch.randn(1, 1, 11, INPUT_DIM)
    mask = torch.ones(1, 1, 11, dtype=torch.bool)
    mask[..., 4:6] = False
    padded = torch.full((1, 1, 19, INPUT_DIM), float("nan"))
    padded[:, :, 3:14] = features
    padded_mask = torch.zeros(1, 1, 19, dtype=torch.bool)
    padded_mask[:, :, 3:14] = mask

    with torch.no_grad():
        expected = model(features, mask)
        actual = model(padded, padded_mask)[:, :, 3:14]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)


def test_masked_feature_values_are_ignored(model):
    model.eval()
    features = torch.randn(1, 2, 13, INPUT_DIM)
    mask = torch.ones(1, 2, 13, dtype=torch.bool)
    mask[:, 0, 3:7] = False
    mask[:, 1, :2] = False
    changed = features.clone()
    changed[~mask] = float("nan")

    with torch.no_grad():
        expected = model(features, mask)
        actual = model(changed, mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_mouse_permutation_and_added_missing_mice_preserve_outputs(model):
    model.eval()
    features = torch.randn(1, 3, 9, INPUT_DIM)
    mask = torch.ones(1, 3, 9, dtype=torch.bool)
    mask[:, 1, 2:4] = False
    permutation = torch.tensor([2, 0, 1])
    padded = torch.cat(
        [features, torch.full((1, 2, 9, INPUT_DIM), float("nan"))], dim=1
    )
    padded_mask = torch.cat([mask, torch.zeros(1, 2, 9, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        expected = model(features, mask)
        permuted = model(features[:, permutation], mask[:, permutation])
        expanded = model(padded, padded_mask)
    torch.testing.assert_close(permuted, expected[:, permutation], rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(expanded[:, :3], expected, rtol=1e-5, atol=3e-6)
    assert torch.count_nonzero(expanded[:, 3:]) == 0


def test_entirely_missing_batch_returns_finite_masked_logits(model):
    features = torch.full((2, 4, 7, INPUT_DIM), float("nan"))
    mask = torch.zeros(2, 4, 7, dtype=torch.bool)
    logits = model(features, mask)
    assert logits.shape == (2, 4, 7, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    assert torch.count_nonzero(logits) == 0


def test_single_time_point_is_supported(model):
    model.eval()
    features = torch.randn(1, 2, 1, INPUT_DIM)
    mask = torch.tensor([[[True], [False]]])
    with torch.no_grad():
        logits = model(features, mask)
    assert logits.shape == (1, 2, 1, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    assert torch.count_nonzero(logits[:, 1]) == 0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_input_dimension_is_configured_not_hardcoded(name):
    model = build_individual_model(name, input_dim=11, num_classes=3).eval()
    with torch.no_grad():
        logits = model(torch.randn(1, 2, 5, 11), torch.ones(1, 2, 5, dtype=torch.bool))
    assert logits.shape == (1, 2, 5, 3)


def test_bilstm_retains_internal_missing_time_steps():
    model = IndividualBiLSTM(INPUT_DIM, NUM_CLASSES).eval()
    packed_lengths = []

    def record_packed_length(module, inputs):
        packed_lengths.append(inputs[0].data.shape[0])

    handle = model.recurrent.register_forward_pre_hook(record_packed_length)
    try:
        # The two interior missing frames consume time. External padding does not.
        mask = torch.tensor([[[False, True, False, False, True, False]]])
        with torch.no_grad():
            model(torch.randn(1, 1, 6, INPUT_DIM), mask)
    finally:
        handle.remove()
    assert packed_lengths == [4]


@pytest.mark.parametrize(
    "features,mask,error",
    [
        (torch.zeros(1, 1, 3, 52), torch.ones(1, 1, 3, dtype=torch.bool), ValueError),
        (torch.zeros(1, 1, 3, 53), torch.ones(1, 1, 3), TypeError),
        (torch.zeros(1, 1, 0, 53), torch.ones(1, 1, 0, dtype=torch.bool), ValueError),
        (torch.zeros(1, 1, 3, 53), torch.ones(1, 2, 3, dtype=torch.bool), ValueError),
        (torch.ones(1, 1, 3, 53, dtype=torch.int64), torch.ones(1, 1, 3, dtype=torch.bool), TypeError),
        (torch.full((1, 1, 3, 53), float("nan")), torch.ones(1, 1, 3, dtype=torch.bool), ValueError),
    ],
)
def test_invalid_input_is_rejected(features, mask, error):
    model = IndividualTCN(INPUT_DIM, NUM_CLASSES)
    with pytest.raises(error):
        model(features, mask)


def test_invalid_transformer_configuration_is_rejected():
    with pytest.raises(ValueError, match="divisible"):
        IndividualTransformer(INPUT_DIM, NUM_CLASSES, hidden_dim=63, num_heads=4)


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError, match="Unknown individual model"):
        build_individual_model("unavailable_model", INPUT_DIM, NUM_CLASSES)
