# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.embedding`."""

import dataclasses

import pytest
import torch

from mokit.nn.modules.embedding import Embedding

# ==============================================================================
# Embedding
# ==============================================================================


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_binds_its_config() -> None:
    """Test that the config is bound to Embedding."""
    assert Embedding.Config._owner is Embedding


def test_config_defaults() -> None:
    """Test the default config values."""
    config = Embedding.Config(num_embeddings=7, embedding_features=4)

    assert config.padding_idx is None
    assert config.max_norm is None
    assert config.norm_type == 2.0
    assert config.scale_grad_by_freq is False
    assert config.sparse is False
    assert config.freeze is False
    assert config.dtype is None
    assert config.device is None


def test_config_is_frozen_and_slotted() -> None:
    """Test that the config is a frozen, slotted dataclass."""
    config = Embedding.Config(num_embeddings=7, embedding_features=4)
    attribute = "freeze"

    assert dataclasses.is_dataclass(Embedding.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, True)


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def test_init_builds_weight_with_configured_shape() -> None:
    """Test that __init__ allocates a weight with the configured shape."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4).build()

    assert isinstance(module, Embedding)
    assert module.weight.shape == (7, 4)


def test_init_respects_dtype() -> None:
    """Test that __init__ uses the configured parameter dtype."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4, dtype=torch.float64).build()

    assert module.weight.dtype is torch.float64


def test_init_zeroes_padding_idx_row() -> None:
    """Test that the padding_idx row is initialized to zeros."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4, padding_idx=2).build()

    assert torch.equal(module.weight[2], torch.zeros(4))


def test_init_passes_config_options_to_torch() -> None:
    """Test that Torch-facing config options are stored on the module."""
    module = Embedding.Config(
        num_embeddings=7,
        embedding_features=4,
        padding_idx=1,
        max_norm=1.5,
        norm_type=3.0,
        scale_grad_by_freq=True,
        sparse=True,
        freeze=True,
    ).build()

    assert module.padding_idx == 1
    assert module.max_norm == 1.5
    assert module.norm_type == 3.0
    assert module.scale_grad_by_freq is True
    assert module.sparse is True
    assert module.weight.requires_grad is False


@pytest.mark.parametrize("freeze", [False, True], ids=["trainable", "frozen"])
def test_init_freeze_sets_requires_grad(freeze: bool) -> None:
    """Test that freeze controls the weight's requires_grad flag."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4, freeze=freeze).build()

    assert module.weight.requires_grad is not freeze


def test_init_accepts_weight_without_reinitialization_and_shares_storage() -> None:
    """Test that a supplied weight is used directly and shares storage."""
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    module = Embedding.Config(num_embeddings=3, embedding_features=4).build(weight=weight)

    assert module.weight.data_ptr() == weight.data_ptr()
    assert torch.equal(module.weight, weight)


def test_init_weight_parameter_is_wrapped_but_shares_storage() -> None:
    """Test that a supplied Parameter is wrapped in a new Parameter with shared storage."""
    parameter = torch.nn.Parameter(torch.randn(3, 4))
    module = Embedding.Config(num_embeddings=3, embedding_features=4).build(weight=parameter)

    assert module.weight is not parameter
    assert module.weight.data_ptr() == parameter.data_ptr()


def test_init_weight_with_freeze_sets_requires_grad() -> None:
    """Test that freeze applies when a weight tensor is supplied."""
    module = Embedding.Config(num_embeddings=3, embedding_features=4, freeze=True).build(weight=torch.randn(3, 4))

    assert module.weight.requires_grad is False


def test_init_weight_does_not_zero_padding_idx_row() -> None:
    """Test that Torch's supplied-weight path does not zero the padding row."""
    module = Embedding.Config(num_embeddings=3, embedding_features=4, padding_idx=0).build(weight=torch.ones(3, 4))

    assert torch.equal(module.weight[0], torch.ones(4))


def test_init_rejects_weight_dtype_mismatch() -> None:
    """Test that an explicitly configured dtype must match the supplied weight."""
    config = Embedding.Config(num_embeddings=3, embedding_features=4, dtype=torch.float64)

    with pytest.raises(ValueError, match="weight dtype"):
        config.build(weight=torch.randn(3, 4))


def test_init_rejects_weight_device_mismatch() -> None:
    """Test that an explicitly configured device must match the supplied weight."""
    config = Embedding.Config(num_embeddings=3, embedding_features=4, device="meta")

    with pytest.raises(ValueError, match="weight device"):
        config.build(weight=torch.randn(3, 4))


def test_init_rejects_mismatched_weight_shape() -> None:
    """Test that Torch rejects a weight with the wrong shape."""
    config = Embedding.Config(num_embeddings=3, embedding_features=4)

    with pytest.raises(AssertionError, match="Shape of weight"):
        config.build(weight=torch.randn(2, 4))


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ids_shape",
    [(3,), (2, 3), (2, 3, 5)],
    ids=["1d", "2d", "3d"],
)
def test_forward_matches_torch_nn_embedding(ids_shape: tuple[int, ...]) -> None:
    """Test that forward matches torch.nn.Embedding exactly."""
    torch.manual_seed(0)
    module = Embedding.Config(num_embeddings=7, embedding_features=4).build()
    reference = torch.nn.Embedding(7, 4)
    reference.load_state_dict(module.state_dict())
    ids = torch.randint(0, 7, ids_shape)

    output = module(ids)
    expected = reference(ids)

    assert output.shape == (*ids_shape, 4)
    assert torch.equal(output, expected)


def test_forward_zeroes_padding_idx_output() -> None:
    """Test that the padding index returns a zero vector."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4, padding_idx=0).build()

    output = module(torch.tensor([0, 2]))

    assert torch.equal(output[0], torch.zeros(4))


def test_forward_backward_computes_weight_gradients() -> None:
    """Test that forward supports autograd for the embedding weight."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4).build()

    output = module(torch.tensor([1, 1, 3]))
    output.sum().backward()

    assert module.weight.grad is not None
    assert torch.equal(module.weight.grad[1], torch.full((4,), 2.0))
    assert torch.equal(module.weight.grad[3], torch.ones(4))
    assert torch.count_nonzero(module.weight.grad[[0, 2, 4, 5, 6]]) == 0


def test_forward_backward_zeroes_padding_idx_gradient() -> None:
    """Test that the padding index receives no gradient from lookup."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4, padding_idx=0).build()

    output = module(torch.tensor([0, 1]))
    output.sum().backward()

    assert module.weight.grad is not None
    assert torch.equal(module.weight.grad[0], torch.zeros(4))
    assert torch.equal(module.weight.grad[1], torch.ones(4))


def test_forward_with_sparse_gradients() -> None:
    """Test that sparse=True produces a sparse weight gradient."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4, sparse=True).build()

    output = module(torch.tensor([0, 2]))
    output.sum().backward()

    assert module.weight.grad is not None
    assert module.weight.grad.is_sparse


def test_forward_renormalizes_with_max_norm() -> None:
    """Test that max_norm renormalizes looked-up rows."""
    module = Embedding.Config(num_embeddings=3, embedding_features=2, max_norm=1.0).build()
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]]))

    output = module(torch.tensor([0]))

    torch.testing.assert_close(output[0], torch.tensor([0.6, 0.8]))


def test_forward_frozen_weight_has_no_grad() -> None:
    """Test that a frozen embedding produces outputs without gradients."""
    module = Embedding.Config(num_embeddings=7, embedding_features=4, freeze=True).build()

    output = module(torch.tensor([1, 2]))

    assert output.requires_grad is False


# ------------------------------------------------------------------------------
# from_pretrained
# ------------------------------------------------------------------------------


def test_from_pretrained_shares_weight_and_respects_freeze() -> None:
    """Test that from_pretrained constructs an embedding with shared storage."""
    embeddings = torch.randn(7, 4)
    config = Embedding.Config(num_embeddings=7, embedding_features=4, freeze=True)

    module = Embedding.from_pretrained(embeddings, config)

    assert isinstance(module, Embedding)
    assert module.weight.data_ptr() == embeddings.data_ptr()
    assert module.weight.requires_grad is False
    ids = torch.tensor([0, 3, 6])
    assert torch.equal(module(ids), embeddings[ids])


def test_from_pretrained_rejects_dtype_mismatch() -> None:
    """Test that from_pretrained validates an explicitly configured dtype."""
    config = Embedding.Config(num_embeddings=7, embedding_features=4, dtype=torch.float64)

    with pytest.raises(ValueError, match="weight dtype"):
        Embedding.from_pretrained(torch.randn(7, 4), config)


def test_from_pretrained_rejects_mismatched_shape() -> None:
    """Test that from_pretrained rejects a weight with the wrong shape."""
    config = Embedding.Config(num_embeddings=7, embedding_features=4)

    with pytest.raises(AssertionError, match="Shape of weight"):
        Embedding.from_pretrained(torch.randn(6, 4), config)
