# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.activation`."""

import dataclasses

import pytest
import torch

from mokit.nn.modules.activation import PReLU, SiLU

# ==============================================================================
# SiLU
# ==============================================================================


def test_binds_its_config() -> None:
    """Test that the config is bound to SiLU."""
    assert SiLU.Config._owner is SiLU


def test_config_is_frozen_and_slotted() -> None:
    """Test that the config is a frozen, slotted dataclass."""
    config = SiLU.Config()
    attribute = "inplace"

    assert dataclasses.is_dataclass(SiLU.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, True)


def test_default_config_is_out_of_place() -> None:
    """Test that the default config disables in-place activation."""
    assert SiLU.Config().inplace is False


def test_builds_an_out_of_place_module() -> None:
    """Test that the config builds a SiLU module."""
    module = SiLU.Config().build()

    assert isinstance(module, SiLU)
    assert isinstance(module, torch.nn.SiLU)
    assert module.inplace is False


def test_builds_an_inplace_module() -> None:
    """Test that inplace=True reaches the torch module."""
    module = SiLU.Config(inplace=True).build()

    assert module.inplace is True


@pytest.mark.parametrize("inplace", [False, True], ids=["out_of_place", "inplace"])
def test_forward_matches_torch_silu(inplace: bool) -> None:
    """Test that forward matches torch.nn.functional.silu."""
    module = SiLU.Config(inplace=inplace).build()
    input = torch.randn(2, 3)

    expected = torch.nn.functional.silu(input.clone(), inplace=inplace)
    torch.testing.assert_close(module(input.clone()), expected)


def test_inplace_forward_overwrites_the_input() -> None:
    """Test that inplace=True writes the result into the input tensor."""
    module = SiLU.Config(inplace=True).build()
    input = torch.randn(2, 3)
    original = input.clone()

    output = module(input)

    assert output is input
    assert not torch.equal(input, original)


def test_out_of_place_forward_keeps_the_input() -> None:
    """Test that inplace=False leaves the input tensor unchanged."""
    module = SiLU.Config().build()
    input = torch.randn(2, 3)
    original = input.clone()

    output = module(input)

    assert output is not input
    torch.testing.assert_close(input, original)


# ==============================================================================
# PReLU
# ==============================================================================


def test_prelu_binds_its_config() -> None:
    """Test that the config is bound to PReLU."""
    assert PReLU.Config._owner is PReLU


def test_prelu_config_is_frozen_and_slotted() -> None:
    """Test that the PReLU config is frozen and slotted."""
    config = PReLU.Config()
    attribute = "init"

    assert dataclasses.is_dataclass(PReLU.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, 0.5)


def test_prelu_default_config() -> None:
    """Test the PReLU config defaults."""
    config = PReLU.Config()

    assert config.num_parameters == 1
    assert config.init == 0.25


def test_prelu_builds_a_prelu_module() -> None:
    """Test that the config builds a PReLU module."""
    module = PReLU.Config().build()

    assert isinstance(module, PReLU)
    assert isinstance(module, torch.nn.PReLU)
    assert tuple(module.weight.shape) == (1,)
    assert module.weight.item() == pytest.approx(0.25)


def test_prelu_builds_multiple_parameters() -> None:
    """Test that num_parameters and init reach the torch module."""
    module = PReLU.Config(num_parameters=5, init=0.3).build()

    assert tuple(module.weight.shape) == (5,)
    assert torch.allclose(module.weight, torch.full((5,), 0.3))


def test_prelu_respects_dtype() -> None:
    """Test that the config dtype reaches the parameter."""
    module = PReLU.Config(dtype=torch.float64).build()

    assert module.weight.dtype is torch.float64


def test_prelu_forward_matches_torch_prelu() -> None:
    """Test that forward matches torch.nn.functional.prelu."""
    torch.manual_seed(0)
    module = PReLU.Config(num_parameters=5).build()
    input = torch.randn(2, 5)

    expected = torch.nn.functional.prelu(input, module.weight)
    torch.testing.assert_close(module(input), expected)


def test_prelu_parameter_receives_gradients() -> None:
    """Test that backward reaches the PReLU parameter."""
    module = PReLU.Config(num_parameters=5).build()
    input = torch.randn(2, 5, requires_grad=True)

    module(input).sum().backward()

    assert module.weight.grad is not None
    assert module.weight.grad.shape == module.weight.shape
    assert input.grad is not None
