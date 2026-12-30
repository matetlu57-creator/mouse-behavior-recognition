"""Group-model contracts on synthetic inputs, not recognition-accuracy tests.

These tests exercise evidence masks, locally consistent mouse slots, actual
window lengths, and differentiable set predictions.  They do not establish
that a model recognizes any group behavior or improves on another variant.
"""

import pytest
import torch

from mouse_behavior.models.group import GroupBehaviorModel, GroupModelConfig


LOGIT_KEYS = ("presence_logits", "member_logits", "behavior_logits")


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workload():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original_threads)


@pytest.fixture(params=[False, True], ids=["baseline", "relative_geometry"])
def model(request):
    torch.manual_seed(2701)
    return GroupBehaviorModel(GroupModelConfig(
        relative_geometry=request.param, dropout=0.0,
    ))


def inputs(batch=1, mice=3, frames=19):
    generator = torch.Generator().manual_seed(14)
    return {
        "xy": torch.rand(batch, mice, frames, 7, 2, generator=generator),
        "confidence": 0.3 + 0.7 * torch.rand(batch, mice, frames, 7, generator=generator),
        "point_mask": torch.rand(batch, mice, frames, 7, generator=generator) > 0.1,
        "time": (torch.arange(frames, dtype=torch.float64) / 30)[None].repeat(batch, 1),
        "animal_mask": torch.ones(batch, mice, dtype=torch.bool),
    }


def activate_geometry_bias(model):
    """Exercise a learned nonzero bias, beyond its zero initial state."""
    if model.geometry_bias is not None:
        with torch.no_grad():
            model.geometry_bias.network[-1].weight.normal_(std=0.025)


@pytest.mark.parametrize("mice", [3, 6, 20])
def test_variable_mouse_count_produces_group_set_outputs(model, mice):
    model.eval()
    with torch.no_grad():
        result = model(**inputs(mice=mice, frames=60))
    assert result["presence_logits"].shape == (1, 6)
    assert result["member_logits"].shape == (1, 6, mice)
    assert result["behavior_logits"].shape == (1, 6, 4)
    assert result["query_mask"].shape == (1, 6)
    assert result["mouse_mask"].shape == (1, mice)
    assert result["query_mask"].dtype == result["mouse_mask"].dtype == torch.bool
    assert all(torch.isfinite(result[key]).all() for key in LOGIT_KEYS)


def test_observed_group_outputs_support_finite_gradients(model):
    data = inputs(batch=2, frames=38)
    # A nine-frame gap remains on the timeline; a different sample is missing.
    data["point_mask"][0, 1, 12:21] = False
    data["point_mask"][1] = False
    data["xy"][~data["point_mask"]] = float("nan")
    result = model(**data)
    assert result["query_mask"][0].all()
    assert not result["query_mask"][1].any()
    for key in LOGIT_KEYS:
        assert torch.isfinite(result[key]).all()
        assert torch.count_nonzero(result[key][1]) == 0
    sum(result[key][0].square().mean() for key in LOGIT_KEYS).backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert gradients and all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) > 0 for gradient in gradients)
    if model.geometry_bias is not None:
        assert model.geometry_bias.network[-1].weight.grad.abs().sum() > 0


def test_mouse_permutation_preserves_group_outputs_and_permutes_members(model):
    model.eval()
    activate_geometry_bias(model)
    data = inputs(mice=6)
    permutation = torch.tensor([4, 1, 5, 0, 3, 2])
    reordered = {
        key: value[:, permutation] if key != "time" else value
        for key, value in data.items()
    }
    with torch.no_grad():
        expected, actual = model(**data), model(**reordered)
    for key in ("presence_logits", "behavior_logits"):
        torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=3e-6)
    torch.testing.assert_close(
        actual["member_logits"], expected["member_logits"][:, :, permutation],
        rtol=2e-5, atol=3e-6,
    )
    assert torch.equal(actual["mouse_mask"], expected["mouse_mask"][:, permutation])


def test_added_padding_mouse_slots_are_ignored_even_with_invalid_payloads(model):
    model.eval()
    activate_geometry_bias(model)
    data = inputs()
    extra, frames = 3, data["xy"].shape[2]
    padded = {
        "xy": torch.cat((data["xy"], torch.full((1, extra, frames, 7, 2), float("nan"))), 1),
        "confidence": torch.cat((data["confidence"], torch.full((1, extra, frames, 7), float("inf"))), 1),
        # Explicit slot validity must override even a wrongly populated point mask.
        "point_mask": torch.cat((data["point_mask"], torch.ones(1, extra, frames, 7, dtype=torch.bool)), 1),
        "time": data["time"],
        "animal_mask": torch.cat((data["animal_mask"], torch.zeros(1, extra, dtype=torch.bool)), 1),
    }
    with torch.no_grad():
        expected, actual = model(**data), model(**padded)
    for key in ("presence_logits", "behavior_logits"):
        torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=3e-6)
    torch.testing.assert_close(actual["member_logits"][:, :, :3], expected["member_logits"], rtol=2e-5, atol=3e-6)
    assert torch.count_nonzero(actual["member_logits"][:, :, 3:]) == 0
    assert not actual["mouse_mask"][:, 3:].any()


def test_masked_coordinate_and_confidence_payloads_do_not_change_predictions(model):
    model.eval()
    data = inputs()
    data["point_mask"][:, 1, 5:10] = False
    altered = {key: value.clone() for key, value in data.items()}
    altered["xy"][~altered["point_mask"]] = float("nan")
    altered["confidence"][~altered["point_mask"]] = float("inf")
    with torch.no_grad():
        expected, actual = model(**data), model(**altered)
    for key in LOGIT_KEYS:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_nonfinite_observations_are_unavailable_not_propagated(model):
    model.eval()
    data = inputs()
    data["xy"][0, 0, 3, 0] = float("nan")
    data["confidence"][0, 1, 5, 2] = float("inf")
    explicit = {key: value.clone() for key, value in data.items()}
    explicit["point_mask"][0, 0, 3, 0] = False
    explicit["point_mask"][0, 1, 5, 2] = False
    with torch.no_grad():
        implicit_result, explicit_result = model(**data), model(**explicit)
    for key in LOGIT_KEYS:
        assert torch.isfinite(implicit_result[key]).all()
        torch.testing.assert_close(implicit_result[key], explicit_result[key], rtol=0, atol=0)


def test_time_right_padding_does_not_move_center_or_change_predictions(model):
    model.eval()
    data = inputs(frames=38)
    padded = {
        "xy": torch.cat((data["xy"], torch.full((1, 3, 17, 7, 2), float("nan"))), 2),
        "confidence": torch.cat((data["confidence"], torch.full((1, 3, 17, 7), float("nan"))), 2),
        "point_mask": torch.cat((data["point_mask"], torch.ones(1, 3, 17, 7, dtype=torch.bool)), 2),
        "time": torch.cat((data["time"], torch.full((1, 17), float("nan"), dtype=torch.float64)), 1),
        "animal_mask": data["animal_mask"],
        "time_mask": torch.arange(55)[None] < 38,
    }
    with torch.no_grad():
        expected, actual = model(**data), model(**padded)
    for key in LOGIT_KEYS:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_mixed_real_lengths_match_separate_windows_with_internal_gaps(model):
    model.eval()
    data = inputs(batch=3, frames=38)
    data["point_mask"][1, :, 4:7] = False
    data["time_mask"] = torch.arange(38)[None] < torch.tensor([[38], [12], [0]])
    with torch.no_grad():
        combined = model(**data)
        for index, length in enumerate((38, 12)):
            cropped = {
                "xy": data["xy"][index:index + 1, :, :length],
                "confidence": data["confidence"][index:index + 1, :, :length],
                "point_mask": data["point_mask"][index:index + 1, :, :length],
                "time": data["time"][index:index + 1, :length],
                "animal_mask": data["animal_mask"][index:index + 1],
            }
            separate = model(**cropped)
            for key in LOGIT_KEYS:
                torch.testing.assert_close(combined[key][index:index + 1], separate[key], rtol=0, atol=0)
    assert not combined["query_mask"][2].any()
    assert not combined["mouse_mask"][2].any()
    assert all(torch.count_nonzero(combined[key][2]) == 0 for key in LOGIT_KEYS)


def test_entirely_missing_batch_is_finite_zero_with_safe_backward(model):
    data = inputs(batch=2)
    data["point_mask"][:] = False
    data["xy"][:] = float("nan")
    data["confidence"][:] = float("nan")
    result = model(**data)
    assert not result["query_mask"].any()
    assert not result["mouse_mask"].any()
    for key in LOGIT_KEYS:
        assert torch.isfinite(result[key]).all()
        assert torch.count_nonzero(result[key]) == 0
    sum(result[key].sum() for key in LOGIT_KEYS).backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) == 0


def test_single_frame_window_and_missing_mouse_are_supported(model):
    data = inputs(frames=1)
    data["point_mask"][:, 1] = False
    result = model(**data)
    assert all(torch.isfinite(result[key]).all() for key in LOGIT_KEYS)
    assert torch.count_nonzero(result["member_logits"][:, :, 1]) == 0
    assert not result["mouse_mask"][:, 1].any()


def test_time_mask_cannot_delete_internal_missing_frames(model):
    data = inputs(frames=5)
    data["time_mask"] = torch.tensor([[True, True, False, True, True]])
    with pytest.raises(ValueError, match="right padding only"):
        model(**data)


def capture_motion_inputs(model, data):
    """Inspect the actual pose stem and optional relational-bias inputs."""
    captured = {}

    def pose_hook(module, arguments):
        captured["pose"] = arguments[0].detach().clone()

    def geometry_hook(module, arguments):
        captured["geometry"] = arguments[0].detach().clone()

    handles = [model.pose_projection.register_forward_pre_hook(pose_hook)]
    if model.geometry_bias is not None:
        handles.append(model.geometry_bias.register_forward_pre_hook(geometry_hook))
    try:
        model.eval()
        with torch.no_grad():
            result = model(**data)
        assert all(torch.isfinite(result[key]).all() for key in LOGIT_KEYS)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def stationary_posture():
    # Asymmetric enough that removing one hip changes the observed centre.
    return torch.tensor([
        [0.2, 0.1], [0.1, 0.2], [0.3, 0.2], [0.2, 0.3],
        [0.1, 0.5], [0.3, 0.5], [0.2, 0.6],
    ])


def test_stationary_mouse_occlusion_does_not_create_pose_or_center_velocity(model):
    data = inputs(mice=3, frames=5)
    data["xy"] = stationary_posture()[None, None, None].repeat(1, 3, 5, 1, 1)
    data["point_mask"][:] = True
    # Mouse 0 loses one hip, mouse 1 switches to the no-torso fallback, and
    # mouse 2 changes its fallback support while its torso stays unavailable.
    data["point_mask"][0, 0, 2:4, 4] = False
    data["point_mask"][0, 1, 2:4, 3:6] = False
    data["point_mask"][0, 2, :, 3:6] = False
    data["point_mask"][0, 2, 2:4, 0] = False
    data["confidence"] = data["point_mask"].float()
    original_xy = data["xy"].clone()

    captured = capture_motion_inputs(model, data)
    # Both disappearance and reappearance change the centre support.  Neither
    # is evidence of motion; all genuinely observed coordinates are static.
    assert torch.count_nonzero(captured["pose"][..., 2:4]) == 0
    if "geometry" in captured:
        assert torch.count_nonzero(captured["geometry"][..., 2:4]) == 0
    # The repair must not freeze the position estimate or alter raw inputs.
    assert not torch.equal(captured["pose"][0, 0, 1, 0, :2], captured["pose"][0, 0, 2, 0, :2])
    torch.testing.assert_close(data["xy"], original_xy, rtol=0, atol=0)


def test_motion_remains_available_when_only_non_anchor_points_disappear(model):
    data = inputs(mice=1, frames=5)
    data["xy"] = stationary_posture()[None, None, None].repeat(1, 1, 5, 1, 1)
    # Translation is 0.3 cage units/s; the nose also moves 0.6 units/s relative
    # to the torso.  Ear visibility changes without changing the centre anchor.
    data["xy"][..., 0] += (torch.arange(5) * 0.01)[None, None, :, None]
    data["xy"][0, 0, :, 0, 1] += torch.arange(5) * 0.02
    data["point_mask"][:] = True
    data["point_mask"][0, 0, 2:4, 1] = False
    data["confidence"] = data["point_mask"].float()

    captured = capture_motion_inputs(model, data)
    torch.testing.assert_close(
        captured["pose"][0, 0, 1:, 0, 3], torch.full((4,), 0.6),
        rtol=1e-5, atol=3e-6,
    )
    if "geometry" in captured:
        # A five-frame window has one temporal token per frame, following the
        # global token.  Check every derivative after the initial unavailable one.
        torch.testing.assert_close(
            captured["geometry"][0, 2:6, 2:4],
            torch.tensor([[0.3, 0.0]]).repeat(4, 1), rtol=1e-5, atol=3e-6,
        )
