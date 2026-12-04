# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.normalization`."""

import dataclasses

import pytest
import torch

from mokit.nn.modules.normalization import RMSNorm

# ==============================================================================
# RMSNorm
# ==============================================================================


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_binds_its_config() -> None:
    """Test that the config is bound to RMSNorm."""
    assert RMSNorm.Config._owner is RMSNorm


def test_config_is_frozen_and_slotted() -> None:
    """Test that the config is a frozen, slotted dataclass."""
    config = RMSNorm.Config(normalized_shape=4)
    attribute = "eps"

    assert dataclasses.is_dataclass(RMSNorm.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, 1e-3)


def test_default_config() -> None:
    """Test the default config values."""
    config = RMSNorm.Config(normalized_shape=4)

    assert config.eps is None
    assert config.elementwise_affine is True
    assert config.device is None
    assert config.dtype is None


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def test_builds_an_rms_norm_module() -> None:
    """Test that the config builds an RMSNorm module."""
    module = RMSNorm.Config(normalized_shape=4).build()

    assert isinstance(module, RMSNorm)
    assert isinstance(module, torch.nn.RMSNorm)


@pytest.mark.parametrize(
    ("normalized_shape", "expected"),
    [
        pytest.param(4, (4,), id="int"),
        pytest.param([2, 3], (2, 3), id="list"),
        pytest.param(torch.Size([2, 3]), (2, 3), id="size"),
    ],
)
def test_init_stores_normalized_shape_as_tuple(
    normalized_shape: int | list[int] | torch.Size,
    expected: tuple[int, ...],
) -> None:
    """Test that the normalized shape is stored as a tuple."""
    module = RMSNorm.Config(normalized_shape=normalized_shape).build()

    assert module.normalized_shape == expected


def test_init_initializes_weight_to_ones() -> None:
    """Test that the elementwise scale is initialized to ones."""
    module = RMSNorm.Config(normalized_shape=[2, 3]).build()

    assert module.weight is not None
    assert isinstance(module.weight, torch.nn.Parameter)
    assert module.weight.shape == (2, 3)
    assert torch.equal(module.weight, torch.ones_like(module.weight))


def test_init_without_affine_registers_no_weight() -> None:
    """Test that elementwise_affine=False leaves the weight unset."""
    module = RMSNorm.Config(normalized_shape=4, elementwise_affine=False).build()

    assert module.weight is None
    assert not list(module.parameters())


def test_init_stores_eps() -> None:
    """Test that the configured eps reaches the module."""
    module = RMSNorm.Config(normalized_shape=4, eps=1e-3).build()

    assert module.eps == 1e-3


def test_init_respects_dtype() -> None:
    """Test that the configured dtype reaches the weight."""
    module = RMSNorm.Config(normalized_shape=4, dtype=torch.float64).build()

    assert module.weight is not None
    assert module.weight.dtype is torch.float64


def test_init_respects_device() -> None:
    """Test that the configured device reaches the weight."""
    module = RMSNorm.Config(normalized_shape=4, device=torch.device("meta")).build()

    assert module.weight is not None
    assert module.weight.device.type == "meta"


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.parametrize("elementwise_affine", [True, False], ids=["affine", "no_affine"])
@pytest.mark.parametrize(
    ("normalized_shape", "input_shape"),
    [
        pytest.param(16, (8, 16), id="1d"),
        pytest.param(16, (2, 8, 16), id="1d_leading_dims"),
        pytest.param([4, 16], (2, 4, 16), id="2d"),
    ],
)
def test_forward_matches_torch_nn_rms_norm_exactly(
    normalized_shape: int | list[int],
    input_shape: tuple[int, ...],
    elementwise_affine: bool,
) -> None:
    """Test that forward is exactly equal to torch.nn.RMSNorm."""
    torch.manual_seed(0)
    module = RMSNorm.Config(
        normalized_shape=normalized_shape,
        eps=1e-5,
        elementwise_affine=elementwise_affine,
    ).build()
    reference = torch.nn.RMSNorm(
        normalized_shape=normalized_shape,
        eps=1e-5,
        elementwise_affine=elementwise_affine,
    )
    if module.weight is not None:
        assert reference.weight is not None
        with torch.no_grad():
            module.weight.copy_(torch.randn_like(module.weight))
            reference.weight.copy_(module.weight)
    input = torch.randn(input_shape)

    assert torch.equal(module(input), reference(input))


def test_forward_preserves_dtype() -> None:
    """Test that forward preserves the parameter dtype."""
    module = RMSNorm.Config(normalized_shape=4, dtype=torch.float64).build()
    input = torch.randn(2, 4, dtype=torch.float64)

    assert module(input).dtype is torch.float64


@pytest.mark.parametrize("elementwise_affine", [True, False], ids=["affine", "no_affine"])
def test_forward_backward_computes_gradients(elementwise_affine: bool) -> None:
    """Test that forward supports autograd for the input and optional weight."""
    module = RMSNorm.Config(normalized_shape=4, elementwise_affine=elementwise_affine).build()
    input = torch.randn(2, 4, requires_grad=True)

    module(input).sum().backward()

    assert input.grad is not None
    assert input.grad.shape == input.shape
    if elementwise_affine:
        assert module.weight is not None
        assert module.weight.grad is not None
        assert module.weight.grad.shape == module.weight.shape
    else:
        assert module.weight is None
