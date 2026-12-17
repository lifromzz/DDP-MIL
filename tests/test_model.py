import math

import torch

from model import DualBranchPrototypeMIL, FrequencyTransform


def test_frequency_transform_shape() -> None:
    transform = FrequencyTransform(32, "real_imag")
    assert transform(torch.randn(7, 32)).shape == (7, 34)
    band_transform = FrequencyTransform(2048, "band_magnitude", num_bands=256)
    assert band_transform(torch.randn(5, 2048)).shape == (5, 257)


def test_paper_defaults() -> None:
    model = DualBranchPrototypeMIL(input_dim=64, num_classes=3)
    assert model.feature_branch.num_prototypes == 8
    assert math.isclose(model.feature_branch.topk_ratio, 0.75)
    assert model.feature_branch.use_bag_attention is True
    assert math.isclose(model.fusion_temperature, 0.01)
    assert math.isclose(model.fusion_min_weight, 0.01)
    assert torch.allclose(
        model.pathway_fusion_weights,
        torch.tensor([0.25, 0.25, 0.25, 0.25]),
    )


def test_four_pathway_calibration_and_fusion() -> None:
    model = DualBranchPrototypeMIL(input_dim=32, num_classes=3, embed_dim=16, attention_dim=8)
    scores = {
        "feature_bag": 0.99,
        "feature_proto": 0.95,
        "frequency_bag": 0.96,
        "frequency_proto": 0.92,
    }
    weights = model.calibrate_fusion_weights(scores, temperature=0.01, min_weight=0.01)
    assert weights.shape == (4,)
    assert math.isclose(float(weights.sum()), 1.0, abs_tol=1e-6)
    assert float(weights.min()) >= 0.01 - 1e-6
    assert float(weights[0]) > float(weights[2]) > float(weights[1]) > float(weights[3])

    x = torch.randn(10, 32)
    batch = torch.zeros(10, dtype=torch.long)
    out = model(x, batch)
    expected_probs = (
        weights[0] * out["feature"]["bag_probs"]
        + weights[1] * out["feature"]["proto_probs"]
        + weights[2] * out["frequency"]["bag_probs"]
        + weights[3] * out["frequency"]["proto_probs"]
    )
    assert torch.allclose(out["probs"], expected_probs, atol=1e-6)
    assert torch.allclose(
        out["fusion_weights"][0, :, 0],
        torch.tensor([weights[0] + weights[1], weights[2] + weights[3]]),
        atol=1e-6,
    )


def _run_once(
    use_feature_bag=True,
    use_feature_proto=True,
    use_frequency_bag=True,
    use_frequency_proto=True,
) -> None:
    model = DualBranchPrototypeMIL(
        input_dim=32,
        num_classes=3,
        embed_dim=16,
        attention_dim=8,
        num_prototypes=2,
        single_bag=False,
        use_feature_bag=use_feature_bag,
        use_feature_proto=use_feature_proto,
        use_frequency_bag=use_frequency_bag,
        use_frequency_proto=use_frequency_proto,
    )
    x = torch.randn(12, 32)
    batch = torch.tensor([0] * 5 + [1] * 7)
    labels = torch.tensor([1, 2])
    output = model(x, batch)
    assert output["logits"].shape == (2, 3)
    assert output["pathway_fusion_weights"].shape == (2, 4)
    loss = torch.nn.functional.cross_entropy(output["logits"], labels)
    if use_feature_proto or use_frequency_proto:
        loss = loss + model.prototype_diversity_loss()
    loss.backward()


def test_forward_and_backward() -> None:
    _run_once(True, True, True, True)


def test_four_path_switches() -> None:
    # feature only
    _run_once(True, True, False, False)
    # frequency only
    _run_once(False, False, True, True)
    # feature bag + frequency proto
    _run_once(True, False, False, True)
    # single path
    _run_once(True, False, False, False)
    try:
        DualBranchPrototypeMIL(
            input_dim=32,
            num_classes=3,
            embed_dim=16,
            attention_dim=8,
            use_feature_bag=False,
            use_feature_proto=False,
            use_frequency_bag=False,
            use_frequency_proto=False,
        )
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
