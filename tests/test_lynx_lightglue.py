"""Geometry truth, split isolation and differentiable native matcher training."""

from dataclasses import replace

import numpy as np
import pandas as pd
from PIL import Image
import torch

from lynx_lightglue.core import (
    Config,
    assignment_nll,
    assignment_scores,
    configure_trainable,
)
from lynx_lightglue.data import ground_truth, project, sampled_rows, synthetic_pair


def test_known_homography_produces_bijective_true_correspondences():
    p = np.array([[10.0, 10.0], [30.0, 20.0], [45.0, 40.0]])
    h = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]])
    q = project(p, h)[[2, 0, 1]]
    mask = np.ones((80, 80), dtype=bool)
    m0, m1 = ground_truth(p, q, h, mask, mask)
    np.testing.assert_array_equal(m0, [1, 2, 0])
    np.testing.assert_array_equal(m1, [2, 0, 1])
    np.testing.assert_allclose(project(project(p, h), np.linalg.inv(h)), p)


def test_background_ignored_and_occluded_foreground_is_unmatched():
    p = np.array([[10.0, 10.0], [30.0, 20.0], [45.0, 40.0]])
    mask0 = np.ones((80, 80), dtype=bool)
    mask1 = mask0.copy()
    mask0[10, 10] = False
    mask1[20, 30] = False
    m0, m1 = ground_truth(p, p, np.eye(3), mask0, mask1)
    assert m0.tolist() == [-2, -1, 2] and m1.tolist() == [-1, -2, 2]


def test_uncertain_reprojection_band_is_ignored():
    p = np.array([[20.0, 20.0]])
    q = np.array([[24.0, 20.0]])
    mask = np.ones((80, 80), dtype=bool)
    m0, m1 = ground_truth(p, q, np.eye(3), mask, mask)
    assert m0.tolist() == m1.tolist() == [-2]
    m0, m1 = ground_truth(p, q + 10, np.eye(3), mask, mask)
    assert m0.tolist() == m1.tolist() == [-1]


def test_sampler_uses_only_gallery_and_balances_identities():
    data = pd.DataFrame(
        {
            "role": [
                "gallery",
                "gallery",
                "gallery",
                "tuning",
                "holdout",
                "competition_test",
            ],
            "split": ["train"] * 5 + ["test"],
            "identity": ["a", "a", "b", "c", "d", ""],
        }
    )
    cfg = replace(Config(), pairs_per_epoch=31)
    first = sampled_rows(data, 1, cfg)
    again = sampled_rows(data, 1, cfg)
    np.testing.assert_array_equal(first, again)
    assert set(first).issubset({0, 1, 2})
    counts = data.loc[first, "identity"].value_counts()
    assert counts.max() - counts.min() <= 1
    data.loc[3:, "identity"] = "CHANGED"
    np.testing.assert_array_equal(first, sampled_rows(data, 1, cfg))


def test_pair_augmentation_is_deterministic_and_does_not_change_source(tmp_path):
    path = tmp_path / "source.png"
    image = Image.new("RGB", (80, 120), (60, 100, 140))
    image.save(path)
    before = path.read_bytes()
    a = synthetic_pair(path, 2026)
    b = synthetic_pair(path, 2026)
    for i in range(5):
        np.testing.assert_array_equal(np.asarray(a[i]), np.asarray(b[i]))
    assert path.read_bytes() == before and a[0].size == a[1].size == (512, 512)
    assert np.linalg.det(a[2]) != 0


def test_assignment_nll_uses_positive_dustbin_and_ignores_minus_two():
    scores = torch.full((1, 4, 4), -9.0, requires_grad=True)
    m0 = torch.tensor([[1, -1, -2]])
    m1 = torch.tensor([[-1, 0, -2]])
    loss = assignment_nll(scores, m0, m1)
    loss.backward()
    assert loss.item() == 9.0
    assert (
        scores.grad[0, 0, 1] < 0
        and scores.grad[0, 1, 3] < 0
        and scores.grad[0, 3, 0] < 0
    )
    assert not scores.grad[0, 2].any() and not scores.grad[0, :, 2].any()


def test_native_final_assignment_hook_retains_gradients_only_in_selected_layers():
    from lightglue import LightGlue

    torch.set_num_threads(2)
    torch.manual_seed(15)
    model = LightGlue(
        features="aliked",
        depth_confidence=-1,
        width_confidence=-1,
        mp=False,
        flash=False,
    )
    configure_trainable(model)
    first = {
        "keypoints": torch.rand(1, 12, 2) * 100,
        "descriptors": torch.rand(1, 12, 128),
        "image_size": torch.tensor([[128.0, 128.0]]),
    }
    second = {k: v.clone() for k, v in first.items()}
    scores = assignment_scores(model, first, second)
    labels = torch.arange(12)[None]
    loss = assignment_nll(scores, labels, labels)
    loss.backward()
    assert torch.isfinite(loss) and scores.shape == (1, 13, 13)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.parameters()
        if p.requires_grad
    )
