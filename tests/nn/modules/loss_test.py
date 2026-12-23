# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.loss`."""

import dataclasses
from typing import Any, Literal, cast

import pytest
import torch
import torch.nn.functional as F

from mokit.nn.modules.loss import MSELoss

# ==============================================================================
# MSELoss
# ==============================================================================


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_binds_its_config() -> None:
    """Test that the config is bound to MSELoss."""
    assert MSELoss.Config._owner is MSELoss


def test_config_is_frozen_and_slotted() -> None:
    """Test that the config is a frozen, slotted dataclass."""
    config = MSELoss.Config()
    attribute = "reduction"

    assert dataclasses.is_dataclass(MSELoss.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, "sum")


def test_default_config() -> None:
    """Test the default config values."""
    assert MSELoss.Config().reduction == "mean"


@pytest.mark.parametrize(
    "reduction",
    ["none", "mean", "sum"],
    ids=["none", "mean", "sum"],
)
def test_config_accepts_valid_reduction(reduction: Literal["none", "mean", "sum"]) -> None:
    """Test that all supported reductions are accepted."""
    assert MSELoss.Config(reduction=reduction).reduction == reduction


def test_config_rejects_invalid_reduction() -> None:
    """Test that an unsupported reduction is rejected during config construction."""
    with pytest.raises(ValueError, match="reduction must be one of"):
        MSELoss.Config(reduction=cast(Any, "invalid"))


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def test_init_builds_an_mse_loss_module() -> None:
    """Test that the config builds an MSELoss module."""
    module = MSELoss.Config().build()

    assert isinstance(module, MSELoss)
    assert isinstance(module, torch.nn.MSELoss)
    assert module.reduction == "mean"


@pytest.mark.parametrize(
    "reduction",
    ["none", "mean", "sum"],
    ids=["none", "mean", "sum"],
)
def test_init_stores_reduction(reduction: Literal["none", "mean", "sum"]) -> None:
    """Test that the configured reduction is stored on the module."""
    assert MSELoss.Config(reduction=reduction).build().reduction == reduction


def test_init_registers_no_parameters_or_buffers() -> None:
    """Test that the module stores no learnable parameters or buffers."""
    module = MSELoss.Config().build()

    assert dict(module.named_parameters()) == {}
    assert dict(module.named_buffers()) == {}
    assert module.state_dict() == {}


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reduction",
    ["none", "mean", "sum"],
    ids=["none", "mean", "sum"],
)
def test_forward_matches_functional(reduction: Literal["none", "mean", "sum"]) -> None:
    """Test that forward matches torch.nn.functional.mse_loss."""
    torch.manual_seed(0)
    module = MSELoss.Config(reduction=reduction).build()
    input = torch.randn(2, 3, 4)
    target = torch.randn(2, 3, 4)

    output = module(input, target)
    expected = F.mse_loss(input, target, reduction=reduction)

    assert output.shape == expected.shape
    assert torch.equal(output, expected)


@pytest.mark.parametrize(
    "reduction",
    ["none", "mean", "sum"],
    ids=["none", "mean", "sum"],
)
def test_forward_matches_functional_with_weight(reduction: Literal["none", "mean", "sum"]) -> None:
    """Test that forward matches torch.nn.functional.mse_loss with weight."""
    torch.manual_seed(0)
    module = MSELoss.Config(reduction=reduction).build()
    input = torch.randn(2, 3, 4)
    target = torch.randn(2, 3, 4)
    weight = torch.rand(2, 3, 4)

    output = module(input, target, weight=weight)
    expected = F.mse_loss(input, target, reduction=reduction, weight=weight)

    assert output.shape == expected.shape
    assert torch.equal(output, expected)


@pytest.mark.parametrize(
    ("reduction", "expected_shape"),
    [
        ("none", (2, 3, 4)),
        ("mean", ()),
        ("sum", ()),
    ],
    ids=["none", "mean", "sum"],
)
def test_forward_output_shape(
    reduction: Literal["none", "mean", "sum"],
    expected_shape: tuple[int, ...],
) -> None:
    """Test that unreduced output keeps the input shape and reduced outputs are scalar."""
    module = MSELoss.Config(reduction=reduction).build()
    input = torch.randn(2, 3, 4)
    target = torch.randn(2, 3, 4)

    assert module(input, target).shape == expected_shape


def test_forward_supports_input_target_broadcasting() -> None:
    """Test that broadcasting follows torch.nn.functional.mse_loss."""
    module = MSELoss.Config(reduction="none").build()
    input = torch.randn(2, 3)
    target = torch.randn(3)

    with pytest.warns(UserWarning, match="target size"):
        output = module(input, target)
        expected = F.mse_loss(input, target, reduction="none")

    assert output.shape == (2, 3)
    assert torch.equal(output, expected)


def test_forward_supports_arbitrary_input_shapes() -> None:
    """Test that forward accepts arbitrary input and target shapes."""
    module = MSELoss.Config(reduction="mean").build()
    input = torch.randn(2, 3, 4, 5)
    target = torch.randn(2, 3, 4, 5)

    output = module(input, target)
    expected = F.mse_loss(input, target, reduction="mean")

    assert output.shape == ()
    assert torch.equal(output, expected)


def test_forward_backward_computes_gradients() -> None:
    """Test that backward differentiates with respect to input and weight."""
    torch.manual_seed(0)
    module = MSELoss.Config(reduction="none").build()
    input = torch.randn(2, 3, requires_grad=True)
    target = torch.randn(2, 3)
    weight = torch.rand(2, 3, requires_grad=True)
    reference_input = input.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()

    output = module(input, target, weight=weight)
    expected = F.mse_loss(reference_input, target, reduction="none", weight=reference_weight)
    output.sum().backward()
    expected.sum().backward()

    assert input.grad is not None
    assert weight.grad is not None
    assert reference_input.grad is not None
    assert reference_weight.grad is not None
    assert torch.equal(input.grad, reference_input.grad)
    assert torch.equal(weight.grad, reference_weight.grad)
