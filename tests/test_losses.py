import pytest
import torch
from torch.nn import functional as F

from mouse_behavior.losses import group_set_loss, masked_bce_with_logits, masked_temporal_max


def outputs(batch=1, queries=3, mice=4, classes=4):
    generator = torch.Generator().manual_seed(21)
    return {
        "presence_logits": torch.randn(batch, queries, generator=generator, requires_grad=True),
        "member_logits": torch.randn(batch, queries, mice, generator=generator, requires_grad=True),
        "behavior_logits": torch.randn(batch, queries, classes, generator=generator, requires_grad=True),
    }


def target(members, behaviors, *, complete=False, sample_valid=True):
    members = torch.as_tensor(members, dtype=torch.float32)
    behaviors = torch.as_tensor(behaviors, dtype=torch.float32)
    return {
        "members": members, "member_mask": torch.ones_like(members, dtype=torch.bool),
        "behaviors": behaviors, "behavior_mask": torch.ones_like(behaviors, dtype=torch.bool),
        "complete": complete, "sample_valid": sample_valid,
    }


def test_masked_bce_ignores_unknown_nan_values_and_their_gradients():
    logits = torch.tensor([[1.0, float("nan"), -2.0]], requires_grad=True)
    truth = torch.tensor([[1.0, float("nan"), 0.0]])
    mask = torch.tensor([[True, False, True]])
    loss, count = masked_bce_with_logits(logits, truth, mask)
    expected = F.binary_cross_entropy_with_logits(torch.tensor([1.0, -2.0]), torch.tensor([1.0, 0.0]))
    assert count == 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad[0, 1].item() == 0.0
    assert torch.isfinite(logits.grad).all()


def test_masked_bce_no_supervision_is_exact_differentiable_zero():
    logits = torch.full((2, 3), float("nan"), requires_grad=True)
    loss, count = masked_bce_with_logits(logits, torch.full_like(logits, float("nan")), torch.zeros_like(logits, dtype=torch.bool))
    assert loss.item() == 0.0 and count == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_masked_bce_broadcasts_class_pos_weight_before_masking():
    logits = torch.tensor([[0.2, 0.4], [-0.1, 0.7]], requires_grad=True)
    truth = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    mask = torch.tensor([[True, False], [True, True]])
    weight = torch.tensor([2.0, 5.0])
    loss, count = masked_bce_with_logits(logits, truth, mask, pos_weight=weight)
    expected = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=weight, reduction="none")[mask].mean()
    assert count == 3
    torch.testing.assert_close(loss, expected)


def test_masked_bce_rejects_bad_shapes_and_known_invalid_targets():
    with pytest.raises(ValueError, match="identical shapes"):
        masked_bce_with_logits(torch.zeros(2, 3), torch.zeros(2, 3), torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="between 0 and 1"):
        masked_bce_with_logits(torch.zeros(1), torch.tensor([2.0]), torch.tensor([True]))


def test_temporal_pooling_ignores_missing_frames_and_all_missing_mice():
    logits = torch.tensor([[[[1.0, -2.0], [100.0, 100.0], [3.0, -3.0]],
                            [[float("nan"), float("nan")], [7.0, 9.0], [4.0, 8.0]]]], requires_grad=True)
    mask = torch.tensor([[[True, False, True], [False, False, False]]])
    pooled, valid = masked_temporal_max(logits, mask)
    torch.testing.assert_close(pooled, torch.tensor([[[3.0, -2.0], [0.0, 0.0]]]))
    assert valid.tolist() == [[True, False]]
    pooled.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[0, 1]).item() == 0
    assert torch.count_nonzero(logits.grad[0, 0, 1]).item() == 0


def test_temporal_pooling_handles_zero_length_axis():
    logits = torch.empty(2, 3, 0, 4, requires_grad=True)
    pooled, valid = masked_temporal_max(logits, torch.empty(2, 3, 0, dtype=torch.bool))
    assert pooled.shape == (2, 3, 4)
    assert not valid.any()
    assert pooled.sum().item() == 0.0
    pooled.sum().backward()


def test_invalid_group_sample_returns_zero_and_zero_gradients():
    prediction = outputs()
    loss, stats = group_set_loss(prediction, [{"sample_valid": False}])
    assert loss.item() == 0.0 and stats["supervised_count"] == 0
    assert stats["skipped_samples"] == 1
    loss.backward()
    for tensor in prediction.values():
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))


def test_incomplete_annotations_do_not_punish_unmatched_presence_or_semantics():
    prediction = {
        "presence_logits": torch.tensor([[0.0, 12.0]], requires_grad=True),
        "member_logits": torch.tensor([[[10.0, 10.0, 10.0], [-10.0, -10.0, -10.0]]], requires_grad=True),
        "behavior_logits": torch.tensor([[[10.0], [-10.0]]], requires_grad=True),
    }
    truth = target([[1, 1, 1]], [[1]])
    loss, stats = group_set_loss(prediction, [truth])
    alternate = {key: tensor.detach().clone().requires_grad_() for key, tensor in prediction.items()}
    with torch.no_grad():
        alternate["presence_logits"][0, 1] = -12.0
    other, _ = group_set_loss(alternate, [truth])
    torch.testing.assert_close(loss, other)
    assert stats["presence_count"] == 1 and stats["ignored_unmatched_queries"] == 1
    loss.backward()
    assert prediction["presence_logits"].grad[0, 1].item() == 0.0
    assert prediction["member_logits"].grad[0, 1].abs().sum().item() == 0.0
    assert prediction["behavior_logits"].grad[0, 1].abs().sum().item() == 0.0


def test_complete_empty_group_frame_supervises_only_absence():
    prediction = outputs(queries=3, mice=4)
    truth = target(torch.empty(0, 4), torch.empty(0, 4), complete=True)
    loss, stats = group_set_loss(prediction, [truth])
    expected = F.binary_cross_entropy_with_logits(prediction["presence_logits"], torch.zeros_like(prediction["presence_logits"]))
    torch.testing.assert_close(loss, expected)
    assert stats["presence_count"] == 3
    assert stats["member_count"] == stats["behavior_count"] == 0
    loss.backward()
    assert torch.all(prediction["presence_logits"].grad > 0)
    assert prediction["member_logits"].grad.abs().sum().item() == 0


def test_incomplete_empty_group_frame_is_not_a_negative_example():
    prediction = outputs()
    truth = target(torch.empty(0, 4), torch.empty(0, 4))
    loss, stats = group_set_loss(prediction, [truth])
    assert loss.item() == 0 and stats["supervised_count"] == 0
    assert stats["ignored_unmatched_queries"] == 3


def test_entirely_unknown_group_does_not_generate_arbitrary_presence_labels():
    prediction = outputs()
    truth = target(torch.full((1, 4), float("nan")), torch.full((1, 4), float("nan")), complete=True)
    truth["member_mask"][:] = False
    truth["behavior_mask"][:] = False
    loss, stats = group_set_loss(prediction, [truth])
    assert loss.item() == 0 and stats["supervised_count"] == 0
    assert stats["skipped_unknown_groups"] == 1
    assert stats["complete_samples"] == 0


def test_unknown_members_do_not_affect_assignment_when_behavior_is_known():
    prediction = {
        "presence_logits": torch.zeros(1, 2, requires_grad=True),
        "member_logits": torch.full((1, 2, 3), float("nan"), requires_grad=True),
        "behavior_logits": torch.tensor([[[-4.0, float("nan")], [4.0, float("nan")]]], requires_grad=True),
    }
    truth = target(torch.full((1, 3), float("nan")), [[1, float("nan")]])
    truth["member_mask"][:] = False
    truth["behavior_mask"][0, 1] = False
    loss, stats = group_set_loss(prediction, [truth])
    assert torch.isfinite(loss)
    assert stats["member_count"] == 0 and stats["behavior_count"] == 1
    loss.backward()
    torch.testing.assert_close(prediction["member_logits"].grad, torch.zeros_like(prediction["member_logits"]))
    assert prediction["presence_logits"].grad[0, 0] == 0
    assert prediction["presence_logits"].grad[0, 1] < 0
    assert prediction["behavior_logits"].grad[0, :, 1].abs().sum().item() == 0


def test_group_target_order_does_not_change_loss():
    prediction = outputs(queries=4, mice=5)
    truth = target([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], [[1, 0, 0, 1], [0, 1, 0, 0]], complete=True)
    truth["behavior_mask"][0, 2] = False
    reversed_truth = {key: value.flip(0) if isinstance(value, torch.Tensor) else value for key, value in truth.items()}
    first, first_stats = group_set_loss(prediction, [truth])
    second, second_stats = group_set_loss(prediction, [reversed_truth])
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert first_stats == second_stats


def test_query_permutation_does_not_change_loss_even_with_tied_matching_cost():
    prediction = {
        "presence_logits": torch.tensor([[-3.0, 3.0]], requires_grad=True),
        "member_logits": torch.zeros(1, 2, 3, requires_grad=True),
        "behavior_logits": torch.zeros(1, 2, 1, requires_grad=True),
    }
    truth = target([[1, 1, 1]], [[1]])
    first, stats = group_set_loss(prediction, [truth])
    permuted = {key: value.flip(1) for key, value in prediction.items()}
    second, other_stats = group_set_loss(permuted, [truth])
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert stats == other_stats


def test_mouse_order_permutation_with_corresponding_target_is_equivalent():
    prediction = outputs(queries=4, mice=5)
    truth = target([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], [[1, 0, 0, 0], [0, 1, 0, 0]], complete=True)
    permutation = torch.tensor([3, 0, 4, 2, 1])
    first, _ = group_set_loss(prediction, [truth])
    permuted_prediction = dict(prediction)
    permuted_prediction["member_logits"] = prediction["member_logits"][:, :, permutation]
    permuted_target = dict(truth)
    for key in ("members", "member_mask"):
        permuted_target[key] = truth[key][:, permutation]
    second, _ = group_set_loss(permuted_prediction, [permuted_target])
    torch.testing.assert_close(first, second)


@pytest.mark.parametrize("mice", [3, 7, 20])
def test_variable_mouse_count_and_mixed_validity(mice):
    prediction = outputs(batch=2, queries=3, mice=mice)
    members = torch.zeros(1, mice)
    members[:, :3] = 1
    truth = target(members, [[1, 0, 0, 0]], complete=True)
    loss, stats = group_set_loss(prediction, [truth, {"sample_valid": False}])
    assert torch.isfinite(loss)
    assert stats["member_count"] == mice
    assert stats["presence_count"] == 3 and stats["matched_groups"] == 1
    loss.backward()
    for tensor in prediction.values():
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad[1].abs().sum().item() == 0


def test_more_targets_than_queries_fails_instead_of_dropping_groups():
    prediction = outputs(queries=1)
    truth = target([[1, 1, 1, 0], [0, 1, 1, 1]], [[1, 0, 0, 0], [0, 1, 0, 0]])
    with pytest.raises(ValueError, match="G=2.*Q=1"):
        group_set_loss(prediction, [truth])


def test_group_target_shape_mismatch_is_reported():
    prediction = outputs(mice=4)
    truth = target([[1, 1, 1]], [[1, 0, 0, 0]])
    with pytest.raises(ValueError, match=r"members must have shape \[G,4\]"):
        group_set_loss(prediction, [truth])


def test_false_queries_are_excluded_from_matching_presence_and_gradients():
    prediction = {
        "presence_logits": torch.tensor([[float("nan"), 0.0, 1.0]], requires_grad=True),
        "member_logits": torch.tensor([[[float("nan")] * 3, [4.0] * 3, [-4.0] * 3]], requires_grad=True),
        "behavior_logits": torch.tensor([[[float("nan")], [4.0], [-4.0]]], requires_grad=True),
        "query_mask": torch.tensor([[False, True, True]]),
    }
    truth = target([[1, 1, 1]], [[1]], complete=True)
    loss, stats = group_set_loss(prediction, [truth])
    assert torch.isfinite(loss)
    assert stats["presence_count"] == 2 and stats["matched_groups"] == 1
    loss.backward()
    for key in ("presence_logits", "member_logits", "behavior_logits"):
        gradient = prediction[key].grad
        assert torch.isfinite(gradient).all()
        assert gradient[0, 0].abs().sum().item() == 0
    assert prediction["presence_logits"].grad[0, 1] < 0
    assert prediction["presence_logits"].grad[0, 2] > 0


def test_output_mouse_mask_excludes_unknown_slots_from_cost_counts_and_gradients():
    prediction = outputs(queries=2, mice=5)
    prediction["mouse_mask"] = torch.tensor([[True, True, True, False, False]])
    with torch.no_grad():
        prediction["member_logits"][0, :, 3:] = float("nan")
    truth = target([[1, 1, 1, float("nan"), float("nan")]], [[1, 0, 0, 0]])
    # Annotation mask alone claims all IDs; output availability must still win.
    loss, stats = group_set_loss(prediction, [truth])
    assert torch.isfinite(loss)
    assert stats["member_count"] == 3
    loss.backward()
    assert torch.isfinite(prediction["member_logits"].grad).all()
    assert prediction["member_logits"].grad[0, :, 3:].abs().sum().item() == 0


def test_all_false_queries_skip_even_explicitly_valid_target():
    prediction = outputs(queries=2)
    prediction["query_mask"] = torch.zeros(1, 2, dtype=torch.bool)
    for key in ("presence_logits", "member_logits", "behavior_logits"):
        with torch.no_grad():
            prediction[key][:] = float("nan")
    # The target need not be parsed when the model has no valid group queries.
    loss, stats = group_set_loss(prediction, [{"sample_valid": True, "complete": True}])
    assert loss.item() == 0.0 and stats["supervised_count"] == 0
    assert stats["skipped_samples"] == 1 and stats["valid_samples"] == 0
    loss.backward()
    for key in ("presence_logits", "member_logits", "behavior_logits"):
        torch.testing.assert_close(prediction[key].grad, torch.zeros_like(prediction[key]))


def test_group_capacity_is_number_of_valid_queries_not_allocated_queries():
    prediction = outputs(queries=4)
    prediction["query_mask"] = torch.tensor([[False, True, False, False]])
    truth = target([[1, 1, 1, 0], [0, 1, 1, 1]], [[1, 0, 0, 0], [0, 1, 0, 0]])
    with pytest.raises(ValueError, match=r"G=2.*valid Q=1.*total Q=4"):
        group_set_loss(prediction, [truth])


def test_complete_empty_frame_only_counts_valid_queries():
    prediction = outputs(queries=4)
    prediction["query_mask"] = torch.tensor([[True, False, True, False]])
    truth = target(torch.empty(0, 4), torch.empty(0, 4), complete=True)
    loss, stats = group_set_loss(prediction, [truth])
    expected = F.binary_cross_entropy_with_logits(
        prediction["presence_logits"][prediction["query_mask"]], torch.zeros(2)
    )
    torch.testing.assert_close(loss, expected)
    assert stats["presence_count"] == 2
    loss.backward()
    assert prediction["presence_logits"].grad[~prediction["query_mask"]].abs().sum().item() == 0
