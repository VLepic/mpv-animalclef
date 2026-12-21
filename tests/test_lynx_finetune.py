"""Protect validation isolation, balanced sampling and the frozen backbone."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from lynx_finetune.core import (BalancedBatches, Images, configure_trainable, frozen_digest,
    load_trainable, save_checkpoint, training_mode)
from lynx_finetune.pipeline import tune
from lynx_finetune.final_fit import final_training_rows


def test_balancing_keeps_multiple_views_and_handles_singletons():
    labels = [0] + [1]*20 + [2]*6 + [3]*3
    sampler = BalancedBatches(labels, 8, 2, 2026, 1)
    first = list(sampler)
    assert first == list(BalancedBatches(labels, 8, 2, 2026, 1))
    assert first != list(BalancedBatches(labels, 8, 2, 2026, 2))
    for batch in first:
        values, counts = np.unique(np.asarray(labels)[batch], return_counts=True)
        assert len(values) == 4 and (counts == 2).all()
        for identity in [1, 2, 3]:
            selected = [i for i in batch if labels[i] == identity]
            assert len(set(selected)) == 2


def test_training_refuses_validation_images_even_for_known_identity():
    data = pd.DataFrame({"identity": ["a", "a", "b", ""], "role": ["gallery", "tuning", "holdout", "competition_test"]})
    paths = ["unused.png"]*4
    Images(data, paths, [0], training=True, classes={"a": 0})
    for index in [1, 2, 3]:
        with pytest.raises(ValueError, match="Only frozen gallery"):
            Images(data, paths, [0, index], training=True, classes={"a": 0, "b": 1, "": 2})


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(4):
            stage = nn.Module()
            stage.blocks = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
            self.layers.append(stage)
        self.norm = nn.LayerNorm(4)

    def forward(self, x):
        for stage in self.layers:
            x = stage.blocks(x)
        return self.norm(x)


def test_optimizer_updates_only_last_blocks_and_final_norm():
    torch.manual_seed(2)
    model = TinyBackbone()
    names = configure_trainable(model)
    assert all(name.startswith(("layers.3.blocks.", "norm.")) for name in names)
    training_mode(model)
    assert not model.layers[0].blocks.training and model.layers[-1].blocks.training
    before = frozen_digest(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01)
    old = model.norm.bias.detach().clone()
    loss = (model(torch.randn(5, 4))-torch.randn(5, 4)).square().mean()
    loss.backward()
    optimizer.step()
    assert not torch.equal(old, model.norm.bias)
    assert frozen_digest(model) == before
    assert all(p.grad is None for name, p in model.named_parameters() if name not in names)


def test_checkpoint_roundtrip_cannot_overwrite_frozen_parameters(tmp_path):
    model = TinyBackbone()
    configure_trainable(model)
    save_checkpoint(tmp_path/"best.pt", model, metadata={"signature": "test"})
    saved = torch.load(tmp_path/"best.pt", weights_only=True)
    with torch.no_grad():
        model.norm.bias.add_(1)
    load_trainable(model, saved)
    torch.testing.assert_close(model.norm.bias, saved["weights"]["norm.bias"])
    saved["weights"]["layers.0.blocks.0.weight"] = model.layers[0].blocks[0].weight.detach().clone()
    with pytest.raises(ValueError, match="trainable parameter set"):
        load_trainable(model, saved)


def test_epoch_selection_cannot_read_holdout_or_test_labels(tmp_path):
    data = pd.DataFrame({"image_id": [str(i) for i in range(9)], "dataset": ["LynxID2025"]*9,
        "identity": ["a", "b", "a", "u", "u", "a", "v", "v", ""],
        "path": ["unused"]*9, "role": ["gallery", "gallery", "tuning", "tuning", "tuning", "holdout", "holdout", "holdout", "competition_test"]})
    vectors = np.full((9, 1536), np.nan, dtype="float32")
    for row, coordinate in [(0, 0), (1, 1), (2, 0), (3, 2), (4, 2)]:
        vectors[row] = 0
        vectors[row, coordinate] = 1
    score, parameters, _ = tune(data, vectors, tmp_path, 1)
    data.loc[data.role.isin(["holdout", "competition_test"]), "identity"] = "CHANGED"
    second, second_parameters, _ = tune(data, vectors, tmp_path, 2)
    assert score == second == 1
    assert parameters == second_parameters


def test_final_refit_includes_all_labelled_rows_and_excludes_hidden_test():
    original = pd.DataFrame({"identity": ["a", "b", "c", ""],
        "split": ["train", "train", "train", "test"],
        "role": ["gallery", "tuning", "holdout", "competition_test"]})
    final = final_training_rows(original)
    assert final.role.tolist() == ["gallery", "gallery", "gallery", "competition_test"]
    assert original.role.tolist() == ["gallery", "tuning", "holdout", "competition_test"]
    Images(final, ["unused"]*4, [0, 1, 2], training=True, classes={"a": 0, "b": 1, "c": 2})
    with pytest.raises(ValueError, match="Only frozen gallery"):
        Images(final, ["unused"]*4, [3], training=True, classes={"": 0})
