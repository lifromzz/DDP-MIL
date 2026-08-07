import torch

from model import DualBranchPrototypeMIL, FrequencyTransform


def test_frequency_transform_shape() -> None:
    transform = FrequencyTransform(32, "real_imag")
    assert transform(torch.randn(7, 32)).shape == (7, 34)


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
