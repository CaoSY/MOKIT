# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.feed_forward`."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import pytest
import torch
import torch.nn.functional as F

from mokit.core.configurable import Configurable
from mokit.nn.modules.activation import PReLU, SiLU
from mokit.nn.modules.feed_forward import (
    DispatchedFeedForward,
    DispatchedFeedForwardBase,
    FeedForward,
    FeedForwardBase,
    GatedDispatchedFeedForward,
    GatedFeedForward,
    GatedGroupedFeedForward,
    GroupedFeedForward,
    GroupedFeedForwardBase,
    MixtureOfFeedForwards,
    RoutedFeedForward,
)
from mokit.nn.modules.linear import GroupedLinear, Linear
from mokit.nn.modules.token_routing import (
    LocalTokenDispatcher,
    TokenDispatcherBase,
    TokenDispatchState,
    TopKGroupSelector,
    TopKTokenRouter,
)
from mokit.types import DType

# ==============================================================================
# FeedForward
# ==============================================================================


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def _build_feed_forward(
    in_features: int = 3,
    hidden_features: int = 5,
    out_features: int = 4,
    *,
    activation: Configurable.Config | None = None,
    up_bias: bool = True,
    down_bias: bool = True,
    dtype: DType = None,
) -> FeedForward:
    """Build a feed-forward network from per-projection configs."""
    up_proj = Linear.Config(in_features=in_features, out_features=hidden_features, bias=up_bias, dtype=dtype)
    down_proj = Linear.Config(in_features=hidden_features, out_features=out_features, bias=down_bias, dtype=dtype)
    if activation is None:
        return FeedForward.Config(up_proj=up_proj, down_proj=down_proj).build()
    return FeedForward.Config(up_proj=up_proj, activation=activation, down_proj=down_proj).build()


def test_feed_forward_init_builds_projections() -> None:
    """Test that __init__ builds both projections from their configs."""
    module = _build_feed_forward()

    assert isinstance(module.up_proj, Linear)
    assert module.up_proj.in_features == 3
    assert module.up_proj.out_features == 5
    assert isinstance(module.down_proj, Linear)
    assert module.down_proj.in_features == 5
    assert module.down_proj.out_features == 4


def test_feed_forward_init_registers_default_activation() -> None:
    """Test that the default activation is a registered SiLU module."""
    module = _build_feed_forward()

    assert isinstance(module.activation, SiLU)
    assert dict(module.named_modules())["activation"] is module.activation


def test_feed_forward_init_creates_distinct_default_activations() -> None:
    """Test that each module owns its activation instance."""
    first = _build_feed_forward()
    second = _build_feed_forward()

    assert first.activation is not second.activation


def test_feed_forward_init_builds_activation_from_config() -> None:
    """Test that a configured activation is built and registered."""
    module = _build_feed_forward(activation=SiLU.Config(inplace=True))

    assert isinstance(module.activation, SiLU)
    assert module.activation.inplace


def test_feed_forward_init_default_bias_applies_to_both_projections() -> None:
    """Test that the default bias appears on both projections."""
    module = _build_feed_forward()

    assert module.up_proj.bias is not None
    assert module.down_proj.bias is not None


def test_feed_forward_init_no_bias_removes_both_projection_biases() -> None:
    """Test that bias=False removes the bias from both projections."""
    module = _build_feed_forward(up_bias=False, down_bias=False)

    assert module.up_proj.bias is None
    assert module.down_proj.bias is None
    assert sorted(module.state_dict()) == ["down_proj.weight", "up_proj.weight"]


@pytest.mark.parametrize(
    ("up_bias", "down_bias"),
    [(True, False), (False, True), (False, False)],
    ids=["up_only", "down_only", "neither"],
)
def test_feed_forward_init_applies_bias_per_projection(up_bias: bool, down_bias: bool) -> None:
    """Test that each projection's bias follows its own config."""
    module = _build_feed_forward(up_bias=up_bias, down_bias=down_bias)

    assert (module.up_proj.bias is not None) is up_bias
    assert (module.down_proj.bias is not None) is down_bias
    assert ("down_proj.bias" in module.state_dict()) is down_bias


def test_feed_forward_init_rejects_mismatched_projection_widths() -> None:
    """Test that the projections must agree on the hidden width."""
    with pytest.raises(ValueError, match="must equal"):
        FeedForward.Config(
            up_proj=Linear.Config(in_features=3, out_features=5),
            down_proj=Linear.Config(in_features=4, out_features=4),
        )


def test_feed_forward_init_respects_dtype() -> None:
    """Test that __init__ uses the requested parameter dtype."""
    module = _build_feed_forward(dtype=torch.float64)

    assert module.up_proj.weight.dtype is torch.float64
    assert module.down_proj.weight.dtype is torch.float64


def test_feed_forward_init_uses_linear_initialization_bounds() -> None:
    """Test that each projection uses its own nn.Linear initialization bound."""
    module = _build_feed_forward(8, 16, 4)

    assert module.up_proj.weight.abs().max().item() <= 1 / math.sqrt(8)
    assert module.down_proj.weight.abs().max().item() <= 1 / math.sqrt(16)


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


def _reference_forward(
    module: FeedForward,
    input: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute the expected result with F.linear and a functional activation."""
    hidden = activation(F.linear(input, module.up_proj.weight, module.up_proj.bias))
    return F.linear(hidden, module.down_proj.weight, module.down_proj.bias)


def _assert_projection_gradients(projection: torch.nn.Linear, learn_bias: bool) -> None:
    """Assert that a projection received gradients matching its parameters."""
    assert projection.weight.grad is not None
    assert projection.weight.grad.shape == projection.weight.shape
    if learn_bias:
        assert projection.bias is not None
        assert projection.bias.grad is not None
        assert projection.bias.grad.shape == projection.bias.shape
    else:
        assert projection.bias is None


@pytest.mark.parametrize("input_shape", [(3,), (2, 3), (2, 5, 3)], ids=["1d", "2d", "3d"])
def test_feed_forward_forward_matches_reference(input_shape: tuple[int, ...]) -> None:
    """Test that forward matches linear projections and SiLU."""
    torch.manual_seed(0)
    module = _build_feed_forward()
    input = torch.randn(input_shape)

    output = module(input)
    expected = _reference_forward(module, input, F.silu)

    assert output.shape == (*input_shape[:-1], 4)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "bias",
    [True, False, (True, False), (False, True)],
    ids=["both", "neither", "up_only", "down_only"],
)
def test_feed_forward_forward_matches_reference_for_bias_configuration(bias: bool | tuple[bool, bool]) -> None:
    """Test that forward matches the reference for every bias configuration."""
    torch.manual_seed(0)
    up_bias, down_bias = (bias, bias) if isinstance(bias, bool) else bias
    module = _build_feed_forward(up_bias=up_bias, down_bias=down_bias)
    input = torch.randn(2, 3)

    torch.testing.assert_close(module(input), _reference_forward(module, input, F.silu))


@pytest.mark.parametrize("inplace", [False, True], ids=["silu", "inplace_silu"])
def test_feed_forward_forward_uses_configured_activation(inplace: bool) -> None:
    """Test that forward applies the configured activation."""
    torch.manual_seed(0)
    module = _build_feed_forward(activation=SiLU.Config(inplace=inplace))
    input = torch.randn(2, 3)

    torch.testing.assert_close(module(input), _reference_forward(module, input, F.silu))


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.bfloat16],
    ids=["fp32", "fp64", "bf16"],
)
def test_feed_forward_forward_preserves_dtype(dtype: torch.dtype) -> None:
    """Test that forward preserves the parameter dtype."""
    module = _build_feed_forward(dtype=dtype)
    input = torch.randn(2, 3, dtype=dtype)

    assert module(input).dtype is dtype


def test_feed_forward_forward_handles_empty_batch() -> None:
    """Test that an empty input produces an empty output."""
    module = _build_feed_forward()

    assert module(torch.empty(0, 3)).shape == (0, 4)


def test_feed_forward_forward_rejects_wrong_input_width() -> None:
    """Test that up_proj rejects an input whose last dimension is not in_features."""
    module = _build_feed_forward()

    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        module(torch.randn(2, 7))


@pytest.mark.parametrize(
    "bias",
    [True, False, (True, False), (False, True)],
    ids=["both", "neither", "up_only", "down_only"],
)
def test_feed_forward_forward_backward_computes_gradients(bias: bool | tuple[bool, bool]) -> None:
    """Test that forward supports autograd for the input and both projections."""
    torch.manual_seed(0)
    up_bias, down_bias = (bias, bias) if isinstance(bias, bool) else bias
    module = _build_feed_forward(up_bias=up_bias, down_bias=down_bias)
    input = torch.randn(2, 3, requires_grad=True)

    output = module(input)
    output.backward(torch.ones_like(output))

    assert input.grad is not None
    assert input.grad.shape == input.shape
    _assert_projection_gradients(module.up_proj, up_bias)
    _assert_projection_gradients(module.down_proj, down_bias)


def test_feed_forward_forward_backward_reaches_activation_parameters() -> None:
    """Test that autograd reaches parameters of a parameterized activation."""
    torch.manual_seed(0)
    module = _build_feed_forward(activation=PReLU.Config(num_parameters=5))
    activation = module.activation
    assert isinstance(activation, PReLU)

    output = module(torch.randn(2, 3))
    output.backward(torch.ones_like(output))

    assert activation.weight.grad is not None
    assert activation.weight.grad.shape == activation.weight.shape


# ==============================================================================
# GatedFeedForward
# ==============================================================================


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def _build_gated_feed_forward(
    in_features: int = 3,
    hidden_features: int = 5,
    out_features: int = 4,
    *,
    activation: Configurable.Config | None = None,
    gate_up_bias: bool = True,
    down_bias: bool = True,
    dtype: DType = None,
) -> GatedFeedForward:
    """Build a gated feed-forward network from per-projection configs."""
    gate_up_proj = Linear.Config(
        in_features=in_features,
        out_features=2 * hidden_features,
        bias=gate_up_bias,
        dtype=dtype,
    )
    down_proj = Linear.Config(in_features=hidden_features, out_features=out_features, bias=down_bias, dtype=dtype)
    if activation is None:
        return GatedFeedForward.Config(gate_up_proj=gate_up_proj, down_proj=down_proj).build()
    return GatedFeedForward.Config(gate_up_proj=gate_up_proj, activation=activation, down_proj=down_proj).build()


def test_gated_feed_forward_init_builds_projections() -> None:
    """Test that __init__ builds both projections from their configs."""
    module = _build_gated_feed_forward()

    assert isinstance(module.gate_up_proj, Linear)
    assert module.gate_up_proj.in_features == 3
    assert module.gate_up_proj.out_features == 10
    assert isinstance(module.down_proj, Linear)
    assert module.down_proj.in_features == 5
    assert module.down_proj.out_features == 4


def test_gated_feed_forward_init_registers_default_activation() -> None:
    """Test that the default activation is a registered SiLU module."""
    module = _build_gated_feed_forward()

    assert isinstance(module.activation, SiLU)
    assert dict(module.named_modules())["activation"] is module.activation


def test_gated_feed_forward_init_creates_distinct_default_activations() -> None:
    """Test that each module owns its activation instance."""
    first = _build_gated_feed_forward()
    second = _build_gated_feed_forward()

    assert first.activation is not second.activation


def test_gated_feed_forward_init_builds_activation_from_config() -> None:
    """Test that a configured activation is built and registered."""
    module = _build_gated_feed_forward(activation=SiLU.Config(inplace=True))

    assert isinstance(module.activation, SiLU)
    assert module.activation.inplace


def test_gated_feed_forward_init_default_bias_applies_to_both_projections() -> None:
    """Test that the default bias appears on both projections."""
    module = _build_gated_feed_forward()

    assert module.gate_up_proj.bias is not None
    assert module.gate_up_proj.bias.shape == (10,)
    assert module.down_proj.bias is not None


def test_gated_feed_forward_init_no_bias_removes_both_projection_biases() -> None:
    """Test that bias=False removes the bias from both projections."""
    module = _build_gated_feed_forward(gate_up_bias=False, down_bias=False)

    assert module.gate_up_proj.bias is None
    assert module.down_proj.bias is None
    assert sorted(module.state_dict()) == ["down_proj.weight", "gate_up_proj.weight"]


@pytest.mark.parametrize(
    ("gate_up_bias", "down_bias"),
    [(True, False), (False, True), (False, False)],
    ids=["gate_up_only", "down_only", "neither"],
)
def test_gated_feed_forward_init_applies_bias_per_projection(gate_up_bias: bool, down_bias: bool) -> None:
    """Test that each projection's bias follows its own config."""
    module = _build_gated_feed_forward(gate_up_bias=gate_up_bias, down_bias=down_bias)

    assert (module.gate_up_proj.bias is not None) is gate_up_bias
    assert (module.down_proj.bias is not None) is down_bias


def test_gated_feed_forward_init_rejects_mismatched_projection_widths() -> None:
    """Test that the fused projection must emit twice the hidden width."""
    with pytest.raises(ValueError, match="must equal"):
        GatedFeedForward.Config(
            gate_up_proj=Linear.Config(in_features=3, out_features=8),
            down_proj=Linear.Config(in_features=5, out_features=4),
        )


def test_gated_feed_forward_init_respects_dtype() -> None:
    """Test that __init__ uses the requested parameter dtype."""
    module = _build_gated_feed_forward(dtype=torch.float64)

    assert module.gate_up_proj.weight.dtype is torch.float64
    assert module.down_proj.weight.dtype is torch.float64


def test_gated_feed_forward_init_uses_linear_initialization_bounds() -> None:
    """Test that each projection uses its own nn.Linear initialization bound."""
    module = _build_gated_feed_forward(8, 16, 4)

    assert module.gate_up_proj.weight.abs().max().item() <= 1 / math.sqrt(8)
    assert module.down_proj.weight.abs().max().item() <= 1 / math.sqrt(16)


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


def _reference_gated_forward(
    module: GatedFeedForward,
    input: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute the expected result by splitting the fused projection."""
    hidden = module.down_proj.in_features
    weight = module.gate_up_proj.weight
    bias = module.gate_up_proj.bias
    gate = F.linear(input, weight[:hidden], None if bias is None else bias[:hidden])
    up = F.linear(input, weight[hidden:], None if bias is None else bias[hidden:])
    return F.linear(activation(gate) * up, module.down_proj.weight, module.down_proj.bias)


@pytest.mark.parametrize("input_shape", [(3,), (2, 3), (2, 5, 3)], ids=["1d", "2d", "3d"])
def test_gated_feed_forward_forward_matches_reference(input_shape: tuple[int, ...]) -> None:
    """Test that forward matches separate gate and up projections."""
    torch.manual_seed(0)
    module = _build_gated_feed_forward()
    input = torch.randn(input_shape)

    output = module(input)
    expected = _reference_gated_forward(module, input, F.silu)

    assert output.shape == (*input_shape[:-1], 4)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "bias",
    [True, False, (True, False), (False, True)],
    ids=["both", "neither", "gate_up_only", "down_only"],
)
def test_gated_feed_forward_forward_matches_reference_for_bias_configuration(
    bias: bool | tuple[bool, bool],
) -> None:
    """Test that forward matches the reference for every bias configuration."""
    torch.manual_seed(0)
    gate_up_bias, down_bias = (bias, bias) if isinstance(bias, bool) else bias
    module = _build_gated_feed_forward(gate_up_bias=gate_up_bias, down_bias=down_bias)
    input = torch.randn(2, 3)

    torch.testing.assert_close(module(input), _reference_gated_forward(module, input, F.silu))


@pytest.mark.parametrize("inplace", [False, True], ids=["silu", "inplace_silu"])
def test_gated_feed_forward_forward_uses_configured_activation(inplace: bool) -> None:
    """Test that forward applies the configured activation to the gate half."""
    torch.manual_seed(0)
    module = _build_gated_feed_forward(activation=SiLU.Config(inplace=inplace))
    input = torch.randn(2, 3)

    torch.testing.assert_close(module(input), _reference_gated_forward(module, input, F.silu))


def test_gated_feed_forward_forward_activates_the_first_half() -> None:
    """Test that the activation applies to the first half of the fused output."""
    module = _build_gated_feed_forward(1, 1, 1, gate_up_bias=False, down_bias=False)
    with torch.no_grad():
        module.gate_up_proj.weight.copy_(torch.tensor([[1.0], [2.0]]))
        module.down_proj.weight.fill_(1.0)

    output = module(torch.ones(1, 1))

    expected = F.silu(torch.ones(1, 1)) * 2.0
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.bfloat16],
    ids=["fp32", "fp64", "bf16"],
)
def test_gated_feed_forward_forward_preserves_dtype(dtype: torch.dtype) -> None:
    """Test that forward preserves the parameter dtype."""
    module = _build_gated_feed_forward(dtype=dtype)
    input = torch.randn(2, 3, dtype=dtype)

    assert module(input).dtype is dtype


def test_gated_feed_forward_forward_handles_empty_batch() -> None:
    """Test that an empty input produces an empty output."""
    module = _build_gated_feed_forward()

    assert module(torch.empty(0, 3)).shape == (0, 4)


def test_gated_feed_forward_forward_rejects_wrong_input_width() -> None:
    """Test that the fused projection rejects an input whose last dimension is not in_features."""
    module = _build_gated_feed_forward()

    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        module(torch.randn(2, 7))


@pytest.mark.parametrize(
    "bias",
    [True, False, (True, False), (False, True)],
    ids=["both", "neither", "gate_up_only", "down_only"],
)
def test_gated_feed_forward_forward_backward_computes_gradients(bias: bool | tuple[bool, bool]) -> None:
    """Test that forward supports autograd for the input and both projections."""
    torch.manual_seed(0)
    gate_up_bias, down_bias = (bias, bias) if isinstance(bias, bool) else bias
    module = _build_gated_feed_forward(gate_up_bias=gate_up_bias, down_bias=down_bias)
    input = torch.randn(2, 3, requires_grad=True)

    output = module(input)
    output.backward(torch.ones_like(output))

    assert input.grad is not None
    assert input.grad.shape == input.shape
    assert module.gate_up_proj.weight.grad is not None
    assert module.gate_up_proj.weight.grad.shape == module.gate_up_proj.weight.shape
    assert module.down_proj.weight.grad is not None
    assert module.down_proj.weight.grad.shape == module.down_proj.weight.shape
    if gate_up_bias:
        assert module.gate_up_proj.bias is not None
        assert module.gate_up_proj.bias.grad is not None
        assert module.gate_up_proj.bias.grad.shape == module.gate_up_proj.bias.shape
    else:
        assert module.gate_up_proj.bias is None
    if down_bias:
        assert module.down_proj.bias is not None
        assert module.down_proj.bias.grad is not None
        assert module.down_proj.bias.grad.shape == module.down_proj.bias.shape
    else:
        assert module.down_proj.bias is None


def test_gated_feed_forward_forward_backward_reaches_activation_parameters() -> None:
    """Test that autograd reaches parameters of a parameterized activation."""
    torch.manual_seed(0)
    module = _build_gated_feed_forward(activation=PReLU.Config(num_parameters=5))
    activation = module.activation
    assert isinstance(activation, PReLU)

    output = module(torch.randn(2, 3))
    output.backward(torch.ones_like(output))

    assert activation.weight.grad is not None
    assert activation.weight.grad.shape == activation.weight.shape


# ==============================================================================
# GroupedFeedForward
# ==============================================================================


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def _build_grouped_feed_forward(
    num_groups: int = 3,
    in_features: int = 8,
    hidden_features: int = 16,
    out_features: int = 4,
    *,
    activation: Configurable.Config | None = None,
    up_bias: bool = True,
    down_bias: bool = True,
    dtype: DType = None,
    out_dtype: DType | tuple[DType, DType] = None,
) -> GroupedFeedForward:
    """Build a grouped feed-forward network from per-projection configs."""
    if isinstance(out_dtype, tuple):
        up_out_dtype, down_out_dtype = out_dtype
    else:
        up_out_dtype = down_out_dtype = out_dtype
    up_proj = GroupedLinear.Config(
        num_groups=num_groups,
        in_features=in_features,
        out_features=hidden_features,
        bias=up_bias,
        dtype=dtype,
        out_dtype=up_out_dtype,
    )
    down_proj = GroupedLinear.Config(
        num_groups=num_groups,
        in_features=hidden_features,
        out_features=out_features,
        bias=down_bias,
        dtype=dtype,
        out_dtype=down_out_dtype,
    )
    if activation is None:
        return GroupedFeedForward.Config(up_proj=up_proj, down_proj=down_proj).build()
    return GroupedFeedForward.Config(up_proj=up_proj, activation=activation, down_proj=down_proj).build()


def test_grouped_feed_forward_init_builds_projections() -> None:
    """Test that __init__ builds both projections from their configs."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    assert isinstance(module.up_proj, GroupedLinear)
    assert module.up_proj.num_groups == 3
    assert module.up_proj.in_features == 8
    assert module.up_proj.out_features == 16
    assert isinstance(module.down_proj, GroupedLinear)
    assert module.down_proj.num_groups == 3
    assert module.down_proj.in_features == 16
    assert module.down_proj.out_features == 4


def test_grouped_feed_forward_init_registers_default_activation() -> None:
    """Test that the default activation is a registered SiLU module."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    assert isinstance(module.activation, SiLU)
    assert dict(module.named_modules())["activation"] is module.activation


def test_grouped_feed_forward_init_creates_distinct_default_activations() -> None:
    """Test that each module owns its activation instance."""
    first = _build_grouped_feed_forward(3, 8, 16, 4)
    second = _build_grouped_feed_forward(3, 8, 16, 4)

    assert first.activation is not second.activation


def test_grouped_feed_forward_init_builds_activation_from_config() -> None:
    """Test that a configured activation is built and registered."""
    module = _build_grouped_feed_forward(3, 8, 16, 4, activation=SiLU.Config(inplace=True))

    assert isinstance(module.activation, SiLU)
    assert module.activation.inplace


def test_grouped_feed_forward_init_default_bias_applies_to_both_projections() -> None:
    """Test that the default bias appears on both projections."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    assert module.up_proj.bias is not None
    assert module.up_proj.bias.shape == (48,)
    assert module.down_proj.bias is not None
    assert module.down_proj.bias.shape == (12,)


def test_grouped_feed_forward_init_no_bias_removes_both_projection_biases() -> None:
    """Test that bias=False removes the bias from both projections."""
    module = _build_grouped_feed_forward(3, 8, 16, 4, up_bias=False, down_bias=False)

    assert module.up_proj.bias is None
    assert module.down_proj.bias is None
    assert sorted(module.state_dict()) == ["down_proj.weight", "up_proj.weight"]


@pytest.mark.parametrize(
    ("up_bias", "down_bias"),
    [(True, False), (False, True), (False, False)],
    ids=["up_only", "down_only", "neither"],
)
def test_grouped_feed_forward_init_applies_bias_per_projection(up_bias: bool, down_bias: bool) -> None:
    """Test that each projection's bias follows its own config."""
    module = _build_grouped_feed_forward(3, 8, 16, 4, up_bias=up_bias, down_bias=down_bias)

    assert (module.up_proj.bias is not None) is up_bias
    assert (module.down_proj.bias is not None) is down_bias
    assert ("down_proj.bias" in module.state_dict()) is down_bias


def test_grouped_feed_forward_init_rejects_mismatched_num_groups() -> None:
    """Test that both projections must use the same number of groups."""
    with pytest.raises(ValueError, match="num_groups"):
        GroupedFeedForward.Config(
            up_proj=GroupedLinear.Config(num_groups=3, in_features=8, out_features=16),
            down_proj=GroupedLinear.Config(num_groups=2, in_features=16, out_features=4),
        )


def test_grouped_feed_forward_init_rejects_mismatched_projection_widths() -> None:
    """Test that the projections must agree on the hidden width."""
    with pytest.raises(ValueError, match="must equal"):
        GroupedFeedForward.Config(
            up_proj=GroupedLinear.Config(num_groups=3, in_features=8, out_features=16),
            down_proj=GroupedLinear.Config(num_groups=3, in_features=15, out_features=4),
        )


def test_grouped_feed_forward_init_respects_dtype() -> None:
    """Test that __init__ uses the requested parameter dtype."""
    module = _build_grouped_feed_forward(3, 8, 16, 4, dtype=torch.float64)

    assert module.up_proj.weight.dtype is torch.float64
    assert module.down_proj.weight.dtype is torch.float64


def test_grouped_feed_forward_init_uses_linear_initialization_bounds() -> None:
    """Test that each projection uses its own initialization bound."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    assert module.up_proj.weight.abs().max().item() <= 1 / math.sqrt(8)
    assert module.down_proj.weight.abs().max().item() <= 1 / math.sqrt(16)


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


def _reference_grouped_feed_forward(
    module: GroupedFeedForward,
    input: torch.Tensor,
    offs: torch.Tensor | None,
    activation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute the expected result with independent per-group F.linear calls."""
    num_groups = module.up_proj.num_groups
    in_features = module.up_proj.in_features
    hidden_features = module.down_proj.in_features
    out_features = module.down_proj.out_features
    up_weight = module.up_proj.weight.reshape(num_groups, hidden_features, in_features)
    up_bias = None if module.up_proj.bias is None else module.up_proj.bias.reshape(num_groups, hidden_features)
    down_weight = module.down_proj.weight.reshape(num_groups, out_features, hidden_features)
    down_bias = None if module.down_proj.bias is None else module.down_proj.bias.reshape(num_groups, out_features)

    def run(x_group: torch.Tensor, group: int) -> torch.Tensor:
        hidden = activation(F.linear(x_group, up_weight[group], None if up_bias is None else up_bias[group]))
        return F.linear(hidden, down_weight[group], None if down_bias is None else down_bias[group])

    if input.ndim == 3:
        return torch.stack([run(input[group], group) for group in range(num_groups)])

    assert offs is not None
    starts = [0, *offs[:-1].tolist()]
    return torch.cat(
        [run(input[start:end], group) for group, (start, end) in enumerate(zip(starts, offs.tolist(), strict=True))]
    )


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_grouped_feed_forward_forward_2d_matches_reference(bias: bool) -> None:
    """Test that 2D forward matches independent per-group feed-forward blocks."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4, up_bias=bias, down_bias=bias)
    input = torch.randn(10, 8)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(input, offs=offs)
    expected = _reference_grouped_feed_forward(module, input, offs, F.silu)

    assert output.shape == (10, 4)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_grouped_feed_forward_forward_3d_matches_reference(bias: bool) -> None:
    """Test that 3D forward matches independent per-group feed-forward blocks."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4, up_bias=bias, down_bias=bias)
    input = torch.randn(3, 4, 8)

    output = module(input)
    expected = _reference_grouped_feed_forward(module, input, None, F.silu)

    assert output.shape == (3, 4, 4)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "bias",
    [(True, False), (False, True)],
    ids=["up_only", "down_only"],
)
def test_grouped_feed_forward_forward_matches_reference_for_bias_configuration(bias: tuple[bool, bool]) -> None:
    """Test that forward matches the reference for mixed bias configurations."""
    torch.manual_seed(0)
    up_bias, down_bias = bias
    module = _build_grouped_feed_forward(3, 8, 16, 4, up_bias=up_bias, down_bias=down_bias)
    input = torch.randn(10, 8)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    torch.testing.assert_close(
        module(input, offs=offs),
        _reference_grouped_feed_forward(module, input, offs, F.silu),
    )


@pytest.mark.parametrize("inplace", [False, True], ids=["silu", "inplace_silu"])
def test_grouped_feed_forward_forward_uses_configured_activation(inplace: bool) -> None:
    """Test that forward applies the configured activation."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4, activation=SiLU.Config(inplace=inplace))
    input = torch.randn(10, 8)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    torch.testing.assert_close(
        module(input, offs=offs),
        _reference_grouped_feed_forward(module, input, offs, F.silu),
    )


@pytest.mark.parametrize(
    "offs_values",
    [[0, 5, 10], [2, 2, 10], [2, 10, 10]],
    ids=["first_empty", "middle_empty", "last_empty"],
)
def test_grouped_feed_forward_forward_supports_empty_groups(offs_values: list[int]) -> None:
    """Test that groups with no rows are handled correctly."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(10, 8)
    offs = torch.tensor(offs_values, dtype=torch.int32)

    torch.testing.assert_close(
        module(input, offs=offs),
        _reference_grouped_feed_forward(module, input, offs, F.silu),
    )


def test_grouped_feed_forward_forward_handles_zero_rows_per_group() -> None:
    """Test that 3D input with zero rows per group produces an empty output."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    output = module(torch.empty(3, 0, 8))

    assert output.shape == (3, 0, 4)


def test_grouped_feed_forward_forward_handles_empty_input() -> None:
    """Test that an empty 2D input produces an empty output."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)
    offs = torch.tensor([0, 0, 0], dtype=torch.int32)

    output = module(torch.empty(0, 8), offs=offs)

    assert output.shape == (0, 4)


@pytest.mark.parametrize(
    "offs_values",
    [[2, 5, 8], [2, 5, 5]],
    ids=["normal_tail", "empty_last_group"],
)
def test_grouped_feed_forward_forward_matches_reference_before_tail(offs_values: list[int]) -> None:
    """Test that rows before offs[-1] match the per-group reference."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(10, 8)
    offs = torch.tensor(offs_values, dtype=torch.int32)

    output = module(input, offs=offs)
    expected = _reference_grouped_feed_forward(module, input, offs, F.silu)

    assert output.shape == (10, 4)
    torch.testing.assert_close(output[: offs[-1].item()], expected)


def test_grouped_feed_forward_forward_handles_all_rows_as_tail() -> None:
    """Test that offsets ending at zero leave every output row unspecified."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(10, 8)
    offs = torch.tensor([0, 0, 0], dtype=torch.int32)

    output = module(input, offs=offs)

    assert output.shape == (10, 4)


@pytest.mark.parametrize(
    ("dtype", "in_features", "hidden_features"),
    [
        pytest.param(torch.float32, 8, 16, id="fp32"),
        pytest.param(torch.bfloat16, 8, 16, id="bf16"),
    ],
)
def test_grouped_feed_forward_forward_preserves_dtype(
    dtype: torch.dtype,
    in_features: int,
    hidden_features: int,
) -> None:
    """Test that forward preserves the parameter dtype."""
    module = _build_grouped_feed_forward(3, in_features, hidden_features, 4, dtype=dtype)
    input = torch.randn(10, in_features, dtype=dtype)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    assert module(input, offs=offs).dtype is dtype


@pytest.mark.parametrize(
    "out_dtype",
    [
        pytest.param(torch.bfloat16, id="scalar"),
        pytest.param((torch.bfloat16, torch.bfloat16), id="pair"),
        pytest.param((torch.bfloat16, None), id="down_none"),
        pytest.param((None, torch.bfloat16), id="up_none"),
    ],
)
def test_grouped_feed_forward_forward_accepts_valid_out_dtype(out_dtype: DType | tuple[DType, DType]) -> None:
    """Test that a configured out_dtype preserves the output dtype and values."""
    module = _build_grouped_feed_forward(3, 8, 16, 4, dtype=torch.bfloat16, out_dtype=out_dtype)
    reference = _build_grouped_feed_forward(3, 8, 16, 4, dtype=torch.bfloat16)
    reference.load_state_dict(module.state_dict())
    input = torch.randn(10, 8, dtype=torch.bfloat16)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(input, offs=offs)
    expected = reference(input, offs=offs)

    assert output.dtype is torch.bfloat16
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "out_dtype",
    [
        pytest.param((torch.float32, torch.bfloat16), id="up_mismatch"),
        pytest.param((torch.bfloat16, torch.float32), id="down_mismatch"),
    ],
)
def test_grouped_feed_forward_forward_rejects_mismatched_out_dtype(
    out_dtype: DType | tuple[DType, DType],
) -> None:
    """
    Test that a mismatched configured out_dtype is rejected by the current GEMM kernels.

    This is a known constraint of the grouped GEMM kernels. If the constraint
    is relaxed in the future, this test will fail and the parameter should be
    moved to ``test_grouped_feed_forward_forward_accepts_valid_out_dtype``.
    """
    module = _build_grouped_feed_forward(3, 8, 16, 4, dtype=torch.bfloat16, out_dtype=out_dtype)
    input = torch.randn(10, 8, dtype=torch.bfloat16)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="output dtype must match"):
        module(input, offs=offs)


def test_grouped_feed_forward_forward_rejects_wrong_input_width() -> None:
    """Test that the up projection rejects an input whose last dimension is not in_features."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="contraction dimension"):
        module(torch.randn(10, 12), offs=offs)


def test_grouped_feed_forward_forward_rejects_2d_input_without_offs() -> None:
    """Test that 2D input requires offsets."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    with pytest.raises(RuntimeError, match="provide offsets"):
        module(torch.randn(10, 8))


def test_grouped_feed_forward_forward_rejects_3d_input_with_offs() -> None:
    """Test that 3D input forbids offsets."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    with pytest.raises(RuntimeError, match="no offset"):
        module(torch.randn(3, 4, 8), offs=torch.tensor([4, 8, 12], dtype=torch.int32))


def test_grouped_feed_forward_forward_rejects_int64_offsets() -> None:
    """Test that int64 offsets are rejected."""
    module = _build_grouped_feed_forward(3, 8, 16, 4)

    with pytest.raises(RuntimeError, match="int32"):
        module(torch.randn(10, 8), offs=torch.tensor([2, 5, 10], dtype=torch.int64))


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_grouped_feed_forward_forward_backward_computes_gradients_2d(bias: bool) -> None:
    """Test that 2D forward supports autograd for all parameters."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4, up_bias=bias, down_bias=bias)
    input = torch.randn(10, 8, requires_grad=True)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(input, offs=offs)
    output.backward(torch.ones_like(output))

    assert input.grad is not None
    assert input.grad.shape == input.shape
    assert module.up_proj.weight.grad is not None
    assert module.up_proj.weight.grad.shape == module.up_proj.weight.shape
    assert module.down_proj.weight.grad is not None
    assert module.down_proj.weight.grad.shape == module.down_proj.weight.shape
    if bias:
        assert module.up_proj.bias is not None
        assert module.up_proj.bias.grad is not None
        assert module.down_proj.bias is not None
        assert module.down_proj.bias.grad is not None
    else:
        assert module.up_proj.bias is None
        assert module.down_proj.bias is None


def test_grouped_feed_forward_forward_backward_computes_gradients_3d() -> None:
    """Test that 3D forward supports autograd for all parameters."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(3, 4, 8, requires_grad=True)

    output = module(input)
    output.backward(torch.ones_like(output))

    assert input.grad is not None
    assert input.grad.shape == input.shape
    assert module.up_proj.weight.grad is not None
    assert module.down_proj.weight.grad is not None
    assert module.up_proj.bias is not None
    assert module.up_proj.bias.grad is not None
    assert module.down_proj.bias is not None
    assert module.down_proj.bias.grad is not None


def test_grouped_feed_forward_forward_backward_reaches_activation_parameters() -> None:
    """Test that autograd reaches parameters of a parameterized activation."""
    torch.manual_seed(0)
    module = _build_grouped_feed_forward(3, 8, 16, 4, activation=PReLU.Config(num_parameters=16))
    activation = module.activation
    assert isinstance(activation, PReLU)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(torch.randn(10, 8), offs=offs)
    output.backward(torch.ones_like(output))

    assert activation.weight.grad is not None
    assert activation.weight.grad.shape == activation.weight.shape


# ==============================================================================
# GatedGroupedFeedForward
# ==============================================================================


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def _build_gated_grouped_feed_forward(
    num_groups: int = 3,
    in_features: int = 8,
    hidden_features: int = 16,
    out_features: int = 4,
    *,
    activation: Configurable.Config | None = None,
    gate_up_bias: bool = True,
    down_bias: bool = True,
    dtype: DType = None,
    out_dtype: DType | tuple[DType, DType] = None,
) -> GatedGroupedFeedForward:
    """Build a gated grouped feed-forward network from per-projection configs."""
    if isinstance(out_dtype, tuple):
        gate_up_out_dtype, down_out_dtype = out_dtype
    else:
        gate_up_out_dtype = down_out_dtype = out_dtype
    gate_up_proj = GroupedLinear.Config(
        num_groups=num_groups,
        in_features=in_features,
        out_features=2 * hidden_features,
        bias=gate_up_bias,
        dtype=dtype,
        out_dtype=gate_up_out_dtype,
    )
    down_proj = GroupedLinear.Config(
        num_groups=num_groups,
        in_features=hidden_features,
        out_features=out_features,
        bias=down_bias,
        dtype=dtype,
        out_dtype=down_out_dtype,
    )
    if activation is None:
        return GatedGroupedFeedForward.Config(gate_up_proj=gate_up_proj, down_proj=down_proj).build()
    return GatedGroupedFeedForward.Config(
        gate_up_proj=gate_up_proj,
        activation=activation,
        down_proj=down_proj,
    ).build()


def test_gated_grouped_feed_forward_init_builds_projections() -> None:
    """Test that __init__ builds both projections from their configs."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    assert isinstance(module.gate_up_proj, GroupedLinear)
    assert module.gate_up_proj.num_groups == 3
    assert module.gate_up_proj.in_features == 8
    assert module.gate_up_proj.out_features == 32
    assert isinstance(module.down_proj, GroupedLinear)
    assert module.down_proj.num_groups == 3
    assert module.down_proj.in_features == 16
    assert module.down_proj.out_features == 4


def test_gated_grouped_feed_forward_init_registers_default_activation() -> None:
    """Test that the default activation is a registered SiLU module."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    assert isinstance(module.activation, SiLU)
    assert dict(module.named_modules())["activation"] is module.activation


def test_gated_grouped_feed_forward_init_creates_distinct_default_activations() -> None:
    """Test that each module owns its activation instance."""
    first = _build_gated_grouped_feed_forward(3, 8, 16, 4)
    second = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    assert first.activation is not second.activation


def test_gated_grouped_feed_forward_init_builds_activation_from_config() -> None:
    """Test that a configured activation is built and registered."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, activation=SiLU.Config(inplace=True))

    assert isinstance(module.activation, SiLU)
    assert module.activation.inplace


def test_gated_grouped_feed_forward_init_default_bias_applies_to_both_projections() -> None:
    """Test that the default bias appears on both projections."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    assert module.gate_up_proj.bias is not None
    assert module.gate_up_proj.bias.shape == (96,)
    assert module.down_proj.bias is not None
    assert module.down_proj.bias.shape == (12,)


def test_gated_grouped_feed_forward_init_no_bias_removes_both_projection_biases() -> None:
    """Test that bias=False removes the bias from both projections."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, gate_up_bias=False, down_bias=False)

    assert module.gate_up_proj.bias is None
    assert module.down_proj.bias is None
    assert sorted(module.state_dict()) == ["down_proj.weight", "gate_up_proj.weight"]


@pytest.mark.parametrize(
    ("gate_up_bias", "down_bias"),
    [(True, False), (False, True), (False, False)],
    ids=["gate_up_only", "down_only", "neither"],
)
def test_gated_grouped_feed_forward_init_applies_bias_per_projection(
    gate_up_bias: bool,
    down_bias: bool,
) -> None:
    """Test that each projection's bias follows its own config."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, gate_up_bias=gate_up_bias, down_bias=down_bias)

    assert (module.gate_up_proj.bias is not None) is gate_up_bias
    assert (module.down_proj.bias is not None) is down_bias
    assert ("down_proj.bias" in module.state_dict()) is down_bias


def test_gated_grouped_feed_forward_init_rejects_mismatched_num_groups() -> None:
    """Test that both projections must use the same number of groups."""
    with pytest.raises(ValueError, match="num_groups"):
        GatedGroupedFeedForward.Config(
            gate_up_proj=GroupedLinear.Config(num_groups=3, in_features=8, out_features=32),
            down_proj=GroupedLinear.Config(num_groups=2, in_features=16, out_features=4),
        )


def test_gated_grouped_feed_forward_init_rejects_mismatched_projection_widths() -> None:
    """Test that the fused projection must emit twice the hidden width."""
    with pytest.raises(ValueError, match="must equal"):
        GatedGroupedFeedForward.Config(
            gate_up_proj=GroupedLinear.Config(num_groups=3, in_features=8, out_features=30),
            down_proj=GroupedLinear.Config(num_groups=3, in_features=16, out_features=4),
        )


def test_gated_grouped_feed_forward_init_respects_dtype() -> None:
    """Test that __init__ uses the requested parameter dtype."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, dtype=torch.float64)

    assert module.gate_up_proj.weight.dtype is torch.float64
    assert module.down_proj.weight.dtype is torch.float64


def test_gated_grouped_feed_forward_init_uses_linear_initialization_bounds() -> None:
    """Test that each projection uses its own initialization bound."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    assert module.gate_up_proj.weight.abs().max().item() <= 1 / math.sqrt(8)
    assert module.down_proj.weight.abs().max().item() <= 1 / math.sqrt(16)


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


def _reference_gated_grouped_feed_forward(
    module: GatedGroupedFeedForward,
    input: torch.Tensor,
    offs: torch.Tensor | None,
    activation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute the expected result with independent per-group projections."""
    num_groups = module.gate_up_proj.num_groups
    in_features = module.gate_up_proj.in_features
    hidden = module.down_proj.in_features
    out_features = module.down_proj.out_features
    gate_up_weight = module.gate_up_proj.weight.reshape(num_groups, 2 * hidden, in_features)
    gate_up_bias = (
        None if module.gate_up_proj.bias is None else module.gate_up_proj.bias.reshape(num_groups, 2 * hidden)
    )
    down_weight = module.down_proj.weight.reshape(num_groups, out_features, hidden)
    down_bias = None if module.down_proj.bias is None else module.down_proj.bias.reshape(num_groups, out_features)

    def run(x_group: torch.Tensor, group: int) -> torch.Tensor:
        fused = F.linear(x_group, gate_up_weight[group], None if gate_up_bias is None else gate_up_bias[group])
        gate, up = fused.tensor_split(2, dim=-1)
        return F.linear(
            activation(gate) * up,
            down_weight[group],
            None if down_bias is None else down_bias[group],
        )

    if input.ndim == 3:
        return torch.stack([run(input[group], group) for group in range(num_groups)])

    assert offs is not None
    starts = [0, *offs[:-1].tolist()]
    return torch.cat(
        [run(input[start:end], group) for group, (start, end) in enumerate(zip(starts, offs.tolist(), strict=True))]
    )


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_gated_grouped_feed_forward_forward_2d_matches_reference(bias: bool) -> None:
    """Test that 2D forward matches independent per-group gated blocks."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, gate_up_bias=bias, down_bias=bias)
    input = torch.randn(10, 8)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(input, offs=offs)
    expected = _reference_gated_grouped_feed_forward(module, input, offs, F.silu)

    assert output.shape == (10, 4)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_gated_grouped_feed_forward_forward_3d_matches_reference(bias: bool) -> None:
    """Test that 3D forward matches independent per-group gated blocks."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, gate_up_bias=bias, down_bias=bias)
    input = torch.randn(3, 4, 8)

    output = module(input)
    expected = _reference_gated_grouped_feed_forward(module, input, None, F.silu)

    assert output.shape == (3, 4, 4)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "bias",
    [(True, False), (False, True)],
    ids=["gate_up_only", "down_only"],
)
def test_gated_grouped_feed_forward_forward_matches_reference_for_bias_configuration(
    bias: tuple[bool, bool],
) -> None:
    """Test that forward matches the reference for mixed bias configurations."""
    torch.manual_seed(0)
    gate_up_bias, down_bias = bias
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, gate_up_bias=gate_up_bias, down_bias=down_bias)
    input = torch.randn(10, 8)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    torch.testing.assert_close(
        module(input, offs=offs),
        _reference_gated_grouped_feed_forward(module, input, offs, F.silu),
    )


@pytest.mark.parametrize("inplace", [False, True], ids=["silu", "inplace_silu"])
def test_gated_grouped_feed_forward_forward_uses_configured_activation(inplace: bool) -> None:
    """Test that forward applies the configured activation to the gate half."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, activation=SiLU.Config(inplace=inplace))
    input = torch.randn(10, 8)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    torch.testing.assert_close(
        module(input, offs=offs),
        _reference_gated_grouped_feed_forward(module, input, offs, F.silu),
    )


def test_gated_grouped_feed_forward_forward_activates_the_first_half() -> None:
    """Test that the activation applies to the first half of the fused output."""
    module = _build_gated_grouped_feed_forward(1, 4, 4, 1, gate_up_bias=False, down_bias=False)
    with torch.no_grad():
        module.gate_up_proj.weight[:4].fill_(0.25)
        module.gate_up_proj.weight[4:].fill_(0.5)
        module.down_proj.weight.zero_()
        module.down_proj.weight[:, 0].fill_(1.0)

    output = module(torch.ones(1, 4), offs=torch.tensor([1], dtype=torch.int32))

    expected = F.silu(torch.ones(1, 1)) * 2.0
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "offs_values",
    [[0, 5, 10], [2, 2, 10], [2, 10, 10]],
    ids=["first_empty", "middle_empty", "last_empty"],
)
def test_gated_grouped_feed_forward_forward_supports_empty_groups(offs_values: list[int]) -> None:
    """Test that groups with no rows are handled correctly."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(10, 8)
    offs = torch.tensor(offs_values, dtype=torch.int32)

    torch.testing.assert_close(
        module(input, offs=offs),
        _reference_gated_grouped_feed_forward(module, input, offs, F.silu),
    )


def test_gated_grouped_feed_forward_forward_handles_zero_rows_per_group() -> None:
    """Test that 3D input with zero rows per group produces an empty output."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    output = module(torch.empty(3, 0, 8))

    assert output.shape == (3, 0, 4)


def test_gated_grouped_feed_forward_forward_handles_empty_input() -> None:
    """Test that an empty 2D input produces an empty output."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)
    offs = torch.tensor([0, 0, 0], dtype=torch.int32)

    output = module(torch.empty(0, 8), offs=offs)

    assert output.shape == (0, 4)


@pytest.mark.parametrize(
    "offs_values",
    [[2, 5, 8], [2, 5, 5]],
    ids=["normal_tail", "empty_last_group"],
)
def test_gated_grouped_feed_forward_forward_matches_reference_before_tail(offs_values: list[int]) -> None:
    """Test that rows before offs[-1] match the per-group reference."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(10, 8)
    offs = torch.tensor(offs_values, dtype=torch.int32)

    output = module(input, offs=offs)
    expected = _reference_gated_grouped_feed_forward(module, input, offs, F.silu)

    assert output.shape == (10, 4)
    torch.testing.assert_close(output[: offs[-1].item()], expected)


def test_gated_grouped_feed_forward_forward_handles_all_rows_as_tail() -> None:
    """Test that offsets ending at zero leave every output row unspecified."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(10, 8)
    offs = torch.tensor([0, 0, 0], dtype=torch.int32)

    output = module(input, offs=offs)

    assert output.shape == (10, 4)


@pytest.mark.parametrize(
    ("dtype", "in_features", "hidden_features"),
    [
        pytest.param(torch.float32, 8, 16, id="fp32"),
        pytest.param(torch.bfloat16, 8, 16, id="bf16"),
    ],
)
def test_gated_grouped_feed_forward_forward_preserves_dtype(
    dtype: torch.dtype,
    in_features: int,
    hidden_features: int,
) -> None:
    """Test that forward preserves the parameter dtype."""
    module = _build_gated_grouped_feed_forward(3, in_features, hidden_features, 4, dtype=dtype)
    input = torch.randn(10, in_features, dtype=dtype)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    assert module(input, offs=offs).dtype is dtype


@pytest.mark.parametrize(
    "out_dtype",
    [
        pytest.param(torch.bfloat16, id="scalar"),
        pytest.param((torch.bfloat16, torch.bfloat16), id="pair"),
        pytest.param((torch.bfloat16, None), id="down_none"),
        pytest.param((None, torch.bfloat16), id="gate_up_none"),
    ],
)
def test_gated_grouped_feed_forward_forward_accepts_valid_out_dtype(out_dtype: DType | tuple[DType, DType]) -> None:
    """Test that a configured out_dtype preserves the output dtype and values."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, dtype=torch.bfloat16, out_dtype=out_dtype)
    reference = _build_gated_grouped_feed_forward(3, 8, 16, 4, dtype=torch.bfloat16)
    reference.load_state_dict(module.state_dict())
    input = torch.randn(10, 8, dtype=torch.bfloat16)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(input, offs=offs)
    expected = reference(input, offs=offs)

    assert output.dtype is torch.bfloat16
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "out_dtype",
    [
        pytest.param((torch.float32, torch.bfloat16), id="gate_up_mismatch"),
        pytest.param((torch.bfloat16, torch.float32), id="down_mismatch"),
    ],
)
def test_gated_grouped_feed_forward_forward_rejects_mismatched_out_dtype(
    out_dtype: DType | tuple[DType, DType],
) -> None:
    """
    Test that a mismatched configured out_dtype is rejected by the current GEMM kernels.

    This is a known constraint of the grouped GEMM kernels. If the constraint
    is relaxed in the future, this test will fail and the parameter should be
    moved to ``test_gated_grouped_feed_forward_forward_accepts_valid_out_dtype``.
    """
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, dtype=torch.bfloat16, out_dtype=out_dtype)
    input = torch.randn(10, 8, dtype=torch.bfloat16)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="output dtype must match"):
        module(input, offs=offs)


def test_gated_grouped_feed_forward_forward_rejects_wrong_input_width() -> None:
    """Test that the fused projection rejects an input whose last dimension is not in_features."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="contraction dimension"):
        module(torch.randn(10, 12), offs=offs)


def test_gated_grouped_feed_forward_forward_rejects_2d_input_without_offs() -> None:
    """Test that 2D input requires offsets."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    with pytest.raises(RuntimeError, match="provide offsets"):
        module(torch.randn(10, 8))


def test_gated_grouped_feed_forward_forward_rejects_3d_input_with_offs() -> None:
    """Test that 3D input forbids offsets."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    with pytest.raises(RuntimeError, match="no offset"):
        module(torch.randn(3, 4, 8), offs=torch.tensor([4, 8, 12], dtype=torch.int32))


def test_gated_grouped_feed_forward_forward_rejects_int64_offsets() -> None:
    """Test that int64 offsets are rejected."""
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)

    with pytest.raises(RuntimeError, match="int32"):
        module(torch.randn(10, 8), offs=torch.tensor([2, 5, 10], dtype=torch.int64))


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_gated_grouped_feed_forward_forward_backward_computes_gradients_2d(bias: bool) -> None:
    """Test that 2D forward supports autograd for all parameters."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, gate_up_bias=bias, down_bias=bias)
    input = torch.randn(10, 8, requires_grad=True)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(input, offs=offs)
    output.backward(torch.ones_like(output))

    assert input.grad is not None
    assert input.grad.shape == input.shape
    assert module.gate_up_proj.weight.grad is not None
    assert module.gate_up_proj.weight.grad.shape == module.gate_up_proj.weight.shape
    assert module.down_proj.weight.grad is not None
    assert module.down_proj.weight.grad.shape == module.down_proj.weight.shape
    if bias:
        assert module.gate_up_proj.bias is not None
        assert module.gate_up_proj.bias.grad is not None
        assert module.down_proj.bias is not None
        assert module.down_proj.bias.grad is not None
    else:
        assert module.gate_up_proj.bias is None
        assert module.down_proj.bias is None


def test_gated_grouped_feed_forward_forward_backward_computes_gradients_3d() -> None:
    """Test that 3D forward supports autograd for all parameters."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4)
    input = torch.randn(3, 4, 8, requires_grad=True)

    output = module(input)
    output.backward(torch.ones_like(output))

    assert input.grad is not None
    assert input.grad.shape == input.shape
    assert module.gate_up_proj.weight.grad is not None
    assert module.down_proj.weight.grad is not None
    assert module.gate_up_proj.bias is not None
    assert module.gate_up_proj.bias.grad is not None
    assert module.down_proj.bias is not None
    assert module.down_proj.bias.grad is not None


def test_gated_grouped_feed_forward_forward_backward_reaches_activation_parameters() -> None:
    """Test that autograd reaches parameters of a parameterized activation."""
    torch.manual_seed(0)
    module = _build_gated_grouped_feed_forward(3, 8, 16, 4, activation=PReLU.Config(num_parameters=16))
    activation = module.activation
    assert isinstance(activation, PReLU)
    offs = torch.tensor([2, 5, 10], dtype=torch.int32)

    output = module(torch.randn(10, 8), offs=offs)
    output.backward(torch.ones_like(output))

    assert activation.weight.grad is not None
    assert activation.weight.grad.shape == activation.weight.shape


# ==============================================================================
# DispatchedFeedForwardBase
# ==============================================================================


class _PassThroughDispatcher(TokenDispatcherBase):
    """A token dispatcher that passes tokens through unchanged."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(TokenDispatcherBase.Config["_PassThroughDispatcher"]):
        """The config of ``_PassThroughDispatcher``."""

        @property
        def num_local_groups(self: Self) -> int:
            """Return the number of local groups."""
            return self.num_groups

    def dispatch(
        self: Self,
        tokens: torch.Tensor,
        group_scores: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, TokenDispatchState]:
        """Return flattened tokens and identity dispatch metadata."""
        _ = group_indices
        flat_tokens = tokens.reshape(-1, tokens.size(-1))
        row_count = flat_tokens.size(0)
        state = TokenDispatchState(
            group_scores=group_scores.reshape(-1),
            token_indices=torch.arange(row_count, dtype=torch.int32, device=tokens.device),
            input_leading_dims=tokens.shape[:-1],
        )
        offs = torch.full((self.num_groups,), row_count, dtype=torch.int32, device=tokens.device)
        return flat_tokens, offs, state

    @property
    def num_local_groups(self: Self) -> int:
        """Return the number of local groups."""
        return self.num_groups

    def combine(self: Self, tokens: torch.Tensor, state: TokenDispatchState) -> torch.Tensor:
        """Restore the original leading dimensions."""
        return tokens.reshape(*state.input_leading_dims, tokens.size(-1))


class _TestDispatchedFeedForward(DispatchedFeedForwardBase):
    """A plain grouped dispatched feed-forward used to test the base class."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(DispatchedFeedForwardBase.Config["_TestDispatchedFeedForward"]):
        """The config of ``_TestDispatchedFeedForward``."""

        up_proj: GroupedLinear.Config

        def __post_init__(self: Self) -> None:
            """Validate the plain projection against the down projection."""
            super().__post_init__()
            if self.up_proj.num_groups != self.down_proj.num_groups:
                raise ValueError
            if self.up_proj.out_features != self.down_proj.in_features:
                raise ValueError

        @property
        def in_features(self: Self) -> int:
            """Return the size of each input sample."""
            return self.up_proj.in_features

    def __init__(self: Self, config: _TestDispatchedFeedForward.Config) -> None:
        """Initialize the test dispatched feed-forward from its config."""
        super().__init__(config)
        self.up_proj = config.up_proj.build()

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.up_proj.in_features

    def _hidden_project_then_activate(
        self: Self,
        input: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project and activate the input before the down projection."""
        return self.activation(self.up_proj(input, offs=offs))


def _build_base_test_dispatched_feed_forward(
    *,
    score_absorption: bool = False,
    down_bias: bool = False,
    dispatcher_groups: int = 1,
    down_groups: int = 1,
) -> _TestDispatchedFeedForward:
    """Build the test dispatched feed-forward from its config."""
    return _TestDispatchedFeedForward.Config(
        dispatcher=_PassThroughDispatcher.Config(num_groups=dispatcher_groups),
        activation=SiLU.Config(),
        up_proj=GroupedLinear.Config(num_groups=down_groups, in_features=8, out_features=16),
        down_proj=GroupedLinear.Config(
            num_groups=down_groups,
            in_features=16,
            out_features=4,
            bias=down_bias,
        ),
        score_absorption=score_absorption,
    ).build()


def test_dispatched_feed_forward_base_rejects_mismatched_local_groups() -> None:
    """Test that the dispatcher's local groups must match the down projection."""
    with pytest.raises(ValueError, match="num_local_groups"):
        _build_base_test_dispatched_feed_forward(dispatcher_groups=2, down_groups=1)


def test_dispatched_feed_forward_base_rejects_absorption_with_down_bias() -> None:
    """Test that score absorption requires a bias-free down projection."""
    with pytest.raises(ValueError, match="score_absorption"):
        _build_base_test_dispatched_feed_forward(score_absorption=True, down_bias=True)


def test_dispatched_feed_forward_base_init_builds_modules() -> None:
    """Test that __init__ builds the dispatcher, projections, and activation."""
    module = _build_base_test_dispatched_feed_forward()

    assert isinstance(module.dispatcher, _PassThroughDispatcher)
    assert isinstance(module.up_proj, GroupedLinear)
    assert isinstance(module.down_proj, GroupedLinear)
    assert isinstance(module.activation, SiLU)
    assert module.in_features == 8
    assert module.out_features == 4
    assert module.score_absorption is False


def test_dispatched_feed_forward_base_config_defaults_to_silu() -> None:
    """Test that the base config defaults to a SiLU activation."""
    config = _TestDispatchedFeedForward.Config(
        dispatcher=_PassThroughDispatcher.Config(num_groups=1),
        up_proj=GroupedLinear.Config(num_groups=1, in_features=8, out_features=16),
        down_proj=GroupedLinear.Config(num_groups=1, in_features=16, out_features=4),
    )

    assert isinstance(config.activation, SiLU.Config)


def test_dispatched_feed_forward_base_forward_applies_scores_after_down() -> None:
    """Test that non-absorbed forward weights the down-projection output."""
    module = _build_base_test_dispatched_feed_forward(down_bias=True)
    tokens = torch.randn(4, 8)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]])
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    output = module(tokens, group_scores, group_indices)

    dispatched, offs, state = module.dispatcher.dispatch(tokens, group_scores, group_indices)
    hidden = module._hidden_project_then_activate(dispatched, offs=offs)
    expected = module.down_proj(hidden, offs=offs)
    expected = (expected * state.group_scores.unsqueeze(-1)).to(expected.dtype)
    assert output.shape == (4, 4)
    torch.testing.assert_close(output, expected)


def test_dispatched_feed_forward_base_score_absorption_matches_post_weighting() -> None:
    """Test that absorbed and post-down weighting produce the same result."""
    plain = _build_base_test_dispatched_feed_forward(score_absorption=False)
    absorbed = _build_base_test_dispatched_feed_forward(score_absorption=True)
    absorbed.load_state_dict(plain.state_dict())
    tokens = torch.randn(4, 8)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]])
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    plain_output = plain(tokens, group_scores, group_indices)
    absorbed_output = absorbed(tokens, group_scores, group_indices)

    assert absorbed_output.shape == (4, 4)
    torch.testing.assert_close(absorbed_output, plain_output)


# ==============================================================================
# DispatchedFeedForward
# ==============================================================================


def _build_dispatched_feed_forward_config(
    num_groups: int = 3,
    in_features: int = 8,
    hidden_features: int = 16,
    out_features: int = 4,
    *,
    device: torch.device | None = None,
    gated: bool = False,
) -> DispatchedFeedForwardBase.Config:
    """Build a dispatched feed-forward config."""
    if gated:
        return GatedDispatchedFeedForward.Config(
            dispatcher=LocalTokenDispatcher.Config(num_groups=num_groups, stable_permutation=True),
            activation=SiLU.Config(),
            gate_up_proj=GroupedLinear.Config(
                num_groups=num_groups,
                in_features=in_features,
                out_features=2 * hidden_features,
                device=device,
            ),
            down_proj=GroupedLinear.Config(
                num_groups=num_groups,
                in_features=hidden_features,
                out_features=out_features,
                device=device,
            ),
        )

    return DispatchedFeedForward.Config(
        dispatcher=LocalTokenDispatcher.Config(num_groups=num_groups, stable_permutation=True),
        activation=SiLU.Config(),
        up_proj=GroupedLinear.Config(
            num_groups=num_groups,
            in_features=in_features,
            out_features=hidden_features,
            device=device,
        ),
        down_proj=GroupedLinear.Config(
            num_groups=num_groups,
            in_features=hidden_features,
            out_features=out_features,
            device=device,
        ),
    )


def _build_dispatched_feed_forward(
    num_groups: int = 3,
    in_features: int = 8,
    hidden_features: int = 16,
    out_features: int = 4,
    *,
    device: torch.device | None = None,
) -> DispatchedFeedForward:
    """Build a dispatched feed-forward network from its config."""
    return _build_dispatched_feed_forward_config(
        num_groups,
        in_features,
        hidden_features,
        out_features,
        device=device,
    ).build()


def _build_test_dispatched_feed_forward(
    *,
    score_absorption: bool = False,
    down_bias: bool = False,
) -> DispatchedFeedForward:
    """Build a dispatched feed-forward with a pass-through dispatcher."""
    return DispatchedFeedForward.Config(
        dispatcher=_PassThroughDispatcher.Config(num_groups=1),
        activation=SiLU.Config(),
        up_proj=GroupedLinear.Config(num_groups=1, in_features=8, out_features=16),
        down_proj=GroupedLinear.Config(num_groups=1, in_features=16, out_features=4, bias=down_bias),
        score_absorption=score_absorption,
    ).build()


def test_dispatched_feed_forward_binds_its_config() -> None:
    """Test that the config is bound to DispatchedFeedForward."""
    assert DispatchedFeedForward.Config._owner is DispatchedFeedForward


def test_dispatched_feed_forward_config_rejects_mismatched_group_counts() -> None:
    """Test that the dispatcher and up-projection group counts must agree."""
    with pytest.raises(ValueError, match=r"up_proj\.num_groups"):
        DispatchedFeedForward.Config(
            dispatcher=LocalTokenDispatcher.Config(num_groups=3),
            activation=SiLU.Config(),
            up_proj=GroupedLinear.Config(num_groups=4, in_features=8, out_features=16),
            down_proj=GroupedLinear.Config(num_groups=3, in_features=16, out_features=4),
        )


def test_dispatched_feed_forward_init_builds_modules() -> None:
    """Test that __init__ builds the dispatcher, activation, and projections."""
    module = _build_test_dispatched_feed_forward()

    assert isinstance(module.dispatcher, _PassThroughDispatcher)
    assert isinstance(module.activation, SiLU)
    assert isinstance(module.up_proj, GroupedLinear)
    assert isinstance(module.down_proj, GroupedLinear)
    assert module.in_features == 8
    assert module.out_features == 4


def test_dispatched_feed_forward_forward_applies_scores_after_down() -> None:
    """Test that non-absorbed forward weights the down-projection output."""
    module = _build_test_dispatched_feed_forward(down_bias=True)
    tokens = torch.randn(4, 8)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]])
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    output = module(tokens, group_scores, group_indices)

    dispatched, offs, state = module.dispatcher.dispatch(tokens, group_scores, group_indices)
    hidden = module._hidden_project_then_activate(dispatched, offs=offs)
    expected = module.down_proj(hidden, offs=offs)
    expected = (expected * state.group_scores.unsqueeze(-1)).to(expected.dtype)
    assert output.shape == (4, 4)
    torch.testing.assert_close(output, expected)


def test_dispatched_feed_forward_score_absorption_matches_post_weighting() -> None:
    """Test that absorbed and post-down weighting produce the same result."""
    plain = _build_test_dispatched_feed_forward(score_absorption=False)
    absorbed = _build_test_dispatched_feed_forward(score_absorption=True)
    absorbed.load_state_dict(plain.state_dict())
    tokens = torch.randn(4, 8)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]])
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    plain_output = plain(tokens, group_scores, group_indices)
    absorbed_output = absorbed(tokens, group_scores, group_indices)

    assert absorbed_output.shape == (4, 4)
    torch.testing.assert_close(absorbed_output, plain_output)


@pytest.mark.parametrize("score_absorption", [False, True], ids=["post_down", "absorbed"])
def test_dispatched_feed_forward_forward_backward_reaches_parameters(score_absorption: bool) -> None:
    """Test that forward propagates gradients to inputs and projections."""
    module = _build_test_dispatched_feed_forward(score_absorption=score_absorption)
    tokens = torch.randn(4, 8, requires_grad=True)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]], requires_grad=True)
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    output = module(tokens, group_scores, group_indices)
    output.backward(torch.ones_like(output))

    assert tokens.grad is not None
    assert group_scores.grad is not None
    assert module.up_proj.weight.grad is not None
    assert module.down_proj.weight.grad is not None


# ==============================================================================
# GatedDispatchedFeedForward
# ==============================================================================


def _build_test_gated_dispatched_feed_forward(
    *,
    score_absorption: bool = False,
    down_bias: bool = False,
) -> GatedDispatchedFeedForward:
    """Build a gated dispatched feed-forward with a pass-through dispatcher."""
    return GatedDispatchedFeedForward.Config(
        dispatcher=_PassThroughDispatcher.Config(num_groups=1),
        activation=SiLU.Config(),
        gate_up_proj=GroupedLinear.Config(num_groups=1, in_features=8, out_features=32),
        down_proj=GroupedLinear.Config(num_groups=1, in_features=16, out_features=4, bias=down_bias),
        score_absorption=score_absorption,
    ).build()


def test_gated_dispatched_feed_forward_binds_its_config() -> None:
    """Test that the config is bound to GatedDispatchedFeedForward."""
    assert GatedDispatchedFeedForward.Config._owner is GatedDispatchedFeedForward


def test_gated_dispatched_feed_forward_config_rejects_mismatched_group_counts() -> None:
    """Test that the dispatcher and fused projection group counts must agree."""
    with pytest.raises(ValueError, match=r"gate_up_proj\.num_groups"):
        GatedDispatchedFeedForward.Config(
            dispatcher=LocalTokenDispatcher.Config(num_groups=3),
            activation=SiLU.Config(),
            gate_up_proj=GroupedLinear.Config(num_groups=4, in_features=8, out_features=32),
            down_proj=GroupedLinear.Config(num_groups=3, in_features=16, out_features=4),
        )


def test_gated_dispatched_feed_forward_config_rejects_mismatched_hidden_width() -> None:
    """Test that the fused projection must emit twice the down-projection width."""
    with pytest.raises(ValueError, match=r"twice down_proj\.in_features"):
        GatedDispatchedFeedForward.Config(
            dispatcher=LocalTokenDispatcher.Config(num_groups=3),
            activation=SiLU.Config(),
            gate_up_proj=GroupedLinear.Config(num_groups=3, in_features=8, out_features=30),
            down_proj=GroupedLinear.Config(num_groups=3, in_features=16, out_features=4),
        )


def test_gated_dispatched_feed_forward_init_builds_modules() -> None:
    """Test that __init__ builds the dispatcher, activation, and projections."""
    module = _build_test_gated_dispatched_feed_forward()

    assert isinstance(module.dispatcher, _PassThroughDispatcher)
    assert isinstance(module.activation, SiLU)
    assert isinstance(module.gate_up_proj, GroupedLinear)
    assert isinstance(module.down_proj, GroupedLinear)
    assert module.in_features == 8
    assert module.out_features == 4


def test_gated_dispatched_feed_forward_forward_applies_scores_after_down() -> None:
    """Test that non-absorbed forward weights the down-projection output."""
    module = _build_test_gated_dispatched_feed_forward(down_bias=True)
    tokens = torch.randn(4, 8)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]])
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    output = module(tokens, group_scores, group_indices)

    dispatched, offs, state = module.dispatcher.dispatch(tokens, group_scores, group_indices)
    hidden = module._hidden_project_then_activate(dispatched, offs=offs)
    expected = module.down_proj(hidden, offs=offs)
    expected = (expected * state.group_scores.unsqueeze(-1)).to(expected.dtype)
    assert output.shape == (4, 4)
    torch.testing.assert_close(output, expected)


def test_gated_dispatched_feed_forward_score_absorption_matches_post_weighting() -> None:
    """Test that absorbed and post-down weighting produce the same result."""
    plain = _build_test_gated_dispatched_feed_forward(score_absorption=False)
    absorbed = _build_test_gated_dispatched_feed_forward(score_absorption=True)
    absorbed.load_state_dict(plain.state_dict())
    tokens = torch.randn(4, 8)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]])
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    plain_output = plain(tokens, group_scores, group_indices)
    absorbed_output = absorbed(tokens, group_scores, group_indices)

    assert absorbed_output.shape == (4, 4)
    torch.testing.assert_close(absorbed_output, plain_output)


@pytest.mark.parametrize("score_absorption", [False, True], ids=["post_down", "absorbed"])
def test_gated_dispatched_feed_forward_forward_backward_reaches_parameters(
    score_absorption: bool,
) -> None:
    """Test that forward propagates gradients to inputs and projections."""
    module = _build_test_gated_dispatched_feed_forward(score_absorption=score_absorption)
    tokens = torch.randn(4, 8, requires_grad=True)
    group_scores = torch.tensor([[0.5], [0.25], [1.0], [0.0]], requires_grad=True)
    group_indices = torch.zeros(4, 1, dtype=torch.int64)

    output = module(tokens, group_scores, group_indices)
    output.backward(torch.ones_like(output))

    assert tokens.grad is not None
    assert group_scores.grad is not None
    assert module.gate_up_proj.weight.grad is not None
    assert module.down_proj.weight.grad is not None


# ==============================================================================
# RoutedFeedForward
# ==============================================================================


def _build_routed_feed_forward_config(
    num_groups: int = 3,
    in_features: int = 8,
    hidden_features: int = 16,
    out_features: int = 4,
    *,
    device: torch.device | None = None,
    router_num_groups: int | None = None,
    gated_dispatched: bool = False,
) -> RoutedFeedForward.Config:
    """Build a routed feed-forward config."""
    router_groups = num_groups if router_num_groups is None else router_num_groups
    return RoutedFeedForward.Config(
        router=TopKTokenRouter.Config(
            gate_proj=Linear.Config(
                in_features=in_features,
                out_features=router_groups,
                device=device,
            ),
            selector=TopKGroupSelector.Config(top_k=2, num_groups=router_groups),
        ),
        dispatched_feed_forward=_build_dispatched_feed_forward_config(
            num_groups,
            in_features,
            hidden_features,
            out_features,
            device=device,
            gated=gated_dispatched,
        ),
    )


def _build_routed_feed_forward(
    num_groups: int = 3,
    in_features: int = 8,
    hidden_features: int = 16,
    out_features: int = 4,
    *,
    device: torch.device | None = None,
    router_num_groups: int | None = None,
    gated_dispatched: bool = False,
) -> RoutedFeedForward:
    """Build a routed feed-forward network from its config."""
    return _build_routed_feed_forward_config(
        num_groups,
        in_features,
        hidden_features,
        out_features,
        device=device,
        router_num_groups=router_num_groups,
        gated_dispatched=gated_dispatched,
    ).build()


def test_routed_feed_forward_binds_its_config() -> None:
    """Test that the config is bound to RoutedFeedForward."""
    assert RoutedFeedForward.Config._owner is RoutedFeedForward


def test_routed_feed_forward_config_rejects_mismatched_group_counts() -> None:
    """Test that the router and dispatched feed-forward group counts must agree."""
    with pytest.raises(ValueError, match="must equal"):
        _build_routed_feed_forward(num_groups=3, router_num_groups=4)


@pytest.mark.parametrize("gated_dispatched", [False, True], ids=["plain", "gated"])
def test_routed_feed_forward_init_builds_modules(gated_dispatched: bool) -> None:
    """Test that __init__ builds the router and dispatched feed-forward network."""
    module = _build_routed_feed_forward(gated_dispatched=gated_dispatched)

    assert isinstance(module.router, TopKTokenRouter)
    if gated_dispatched:
        assert isinstance(module.dispatched_feed_forward, GatedDispatchedFeedForward)
    else:
        assert isinstance(module.dispatched_feed_forward, DispatchedFeedForward)
    assert module.router.num_groups == 3
    assert module.dispatched_feed_forward.dispatcher.num_local_groups == 3


@pytest.mark.requires_accelerator
@pytest.mark.parametrize("gated_dispatched", [False, True], ids=["plain", "gated"])
def test_routed_feed_forward_forward_matches_manual_composition(
    gated_dispatched: bool,
    device: torch.device,
) -> None:
    """Test that forward routes tokens and then dispatches them through the experts."""
    module = _build_routed_feed_forward(device=device, gated_dispatched=gated_dispatched)
    input = torch.randn(5, 8, device=device)

    output = module(input)

    group_scores, group_indices = module.router(input)
    expected = module.dispatched_feed_forward(input, group_scores, group_indices)
    assert output.shape == (5, 4)
    assert output.dtype is torch.float32
    torch.testing.assert_close(output, expected)


@pytest.mark.requires_accelerator
@pytest.mark.parametrize("gated_dispatched", [False, True], ids=["plain", "gated"])
def test_routed_feed_forward_forward_backward_reaches_parameters(
    gated_dispatched: bool,
    device: torch.device,
) -> None:
    """Test that forward propagates gradients to the input, router, and experts."""
    module = _build_routed_feed_forward(device=device, gated_dispatched=gated_dispatched)
    input = torch.randn(5, 8, device=device, requires_grad=True)

    output = module(input)
    output.backward(torch.ones_like(output))

    dispatched = module.dispatched_feed_forward
    assert input.grad is not None
    assert module.router.gate_proj.weight.grad is not None
    assert dispatched.down_proj.weight.grad is not None
    if isinstance(dispatched, GatedDispatchedFeedForward):
        assert dispatched.gate_up_proj.weight.grad is not None
    else:
        assert isinstance(dispatched, DispatchedFeedForward)
        assert dispatched.up_proj.weight.grad is not None


# ==============================================================================
# MixtureOfFeedForwards
# ==============================================================================


def _build_mixture_of_feed_forwards_config(
    *,
    with_shared: bool = True,
    shared_in_features: int = 8,
    shared_out_features: int = 4,
    device: torch.device | None = None,
) -> MixtureOfFeedForwards.Config:
    """Build a mixture-of-feed-forwards config."""
    shared_feed_forward = None
    if with_shared:
        shared_feed_forward = FeedForward.Config(
            up_proj=Linear.Config(
                in_features=shared_in_features,
                out_features=16,
                device=device,
            ),
            down_proj=Linear.Config(
                in_features=16,
                out_features=shared_out_features,
                device=device,
            ),
        )

    return MixtureOfFeedForwards.Config(
        routed_feed_forward=_build_routed_feed_forward_config(device=device),
        shared_feed_forward=shared_feed_forward,
    )


def _build_mixture_of_feed_forwards(
    *,
    with_shared: bool = True,
    shared_in_features: int = 8,
    shared_out_features: int = 4,
    device: torch.device | None = None,
) -> MixtureOfFeedForwards:
    """Build a mixture of feed-forward networks from its config."""
    return _build_mixture_of_feed_forwards_config(
        with_shared=with_shared,
        shared_in_features=shared_in_features,
        shared_out_features=shared_out_features,
        device=device,
    ).build()


def test_mixture_of_feed_forwards_binds_its_config() -> None:
    """Test that the config is bound to MixtureOfFeedForwards."""
    assert MixtureOfFeedForwards.Config._owner is MixtureOfFeedForwards


@pytest.mark.parametrize(
    ("shared_in_features", "shared_out_features", "match"),
    [
        pytest.param(7, 4, "in_features", id="input"),
        pytest.param(8, 5, "out_features", id="output"),
    ],
)
def test_mixture_of_feed_forwards_config_rejects_mismatched_shared_shape(
    shared_in_features: int,
    shared_out_features: int,
    match: str,
) -> None:
    """Test that the shared feed-forward must match the routed input and output widths."""
    with pytest.raises(ValueError, match=match):
        _build_mixture_of_feed_forwards_config(
            shared_in_features=shared_in_features,
            shared_out_features=shared_out_features,
        )


def test_mixture_of_feed_forwards_init_builds_modules() -> None:
    """Test that __init__ builds the routed and optional shared networks."""
    module = _build_mixture_of_feed_forwards()
    assert isinstance(module.routed_feed_forward, RoutedFeedForward)
    assert isinstance(module.shared_feed_forward, FeedForward)

    no_shared = _build_mixture_of_feed_forwards(with_shared=False)
    assert isinstance(no_shared.routed_feed_forward, RoutedFeedForward)
    assert no_shared.shared_feed_forward is None


@pytest.mark.requires_accelerator
def test_mixture_of_feed_forwards_forward_without_shared_matches_routed(device: torch.device) -> None:
    """Test that forward without a shared network returns the routed output."""
    module = _build_mixture_of_feed_forwards(with_shared=False, device=device)
    input = torch.randn(5, 8, device=device)

    output = module(input)

    expected = module.routed_feed_forward(input)
    assert output.shape == (5, 4)
    torch.testing.assert_close(output, expected)


@pytest.mark.requires_accelerator
def test_mixture_of_feed_forwards_forward_with_shared_adds_outputs(device: torch.device) -> None:
    """Test that forward adds the shared output and backward reaches all parameters."""
    module = _build_mixture_of_feed_forwards(device=device)
    shared = module.shared_feed_forward
    assert isinstance(shared, FeedForward)
    input = torch.randn(5, 8, device=device, requires_grad=True)

    output = module(input)

    expected = module.routed_feed_forward(input) + shared(input)
    assert output.shape == (5, 4)
    torch.testing.assert_close(output, expected)

    output.sum().backward()
    assert input.grad is not None
    assert module.routed_feed_forward.router.gate_proj.weight.grad is not None
    assert module.routed_feed_forward.dispatched_feed_forward.down_proj.weight.grad is not None
    assert shared.up_proj.weight.grad is not None
    assert shared.down_proj.weight.grad is not None


# ==============================================================================
# in_features and out_features
# ==============================================================================


@pytest.mark.parametrize(
    ("config", "expected_in_features", "expected_out_features"),
    [
        pytest.param(
            FeedForward.Config(
                up_proj=Linear.Config(in_features=8, out_features=16),
                down_proj=Linear.Config(in_features=16, out_features=4),
            ),
            8,
            4,
            id="feed_forward",
        ),
        pytest.param(
            GatedFeedForward.Config(
                gate_up_proj=Linear.Config(in_features=8, out_features=32),
                down_proj=Linear.Config(in_features=16, out_features=4),
            ),
            8,
            4,
            id="gated_feed_forward",
        ),
        pytest.param(
            GroupedFeedForward.Config(
                up_proj=GroupedLinear.Config(num_groups=3, in_features=8, out_features=16),
                down_proj=GroupedLinear.Config(num_groups=3, in_features=16, out_features=4),
            ),
            8,
            4,
            id="grouped_feed_forward",
        ),
        pytest.param(
            GatedGroupedFeedForward.Config(
                gate_up_proj=GroupedLinear.Config(num_groups=3, in_features=8, out_features=32),
                down_proj=GroupedLinear.Config(num_groups=3, in_features=16, out_features=4),
            ),
            8,
            4,
            id="gated_grouped_feed_forward",
        ),
        pytest.param(_build_dispatched_feed_forward_config(), 8, 4, id="dispatched_feed_forward"),
        pytest.param(
            _build_dispatched_feed_forward_config(gated=True),
            8,
            4,
            id="gated_dispatched_feed_forward",
        ),
        pytest.param(_build_routed_feed_forward_config(), 8, 4, id="routed_feed_forward"),
        pytest.param(
            _build_routed_feed_forward_config(gated_dispatched=True),
            8,
            4,
            id="gated_routed_feed_forward",
        ),
        pytest.param(_build_mixture_of_feed_forwards_config(), 8, 4, id="mixture_of_feed_forwards"),
    ],
)
def test_feed_forward_shape_properties(
    config: FeedForwardBase.Config
    | GroupedFeedForwardBase.Config
    | DispatchedFeedForwardBase.Config
    | RoutedFeedForward.Config
    | MixtureOfFeedForwards.Config,
    expected_in_features: int,
    expected_out_features: int,
) -> None:
    """Test that configs and modules report their input and output widths."""
    assert config.in_features == expected_in_features
    assert config.out_features == expected_out_features

    module = config.build()
    assert module.in_features == expected_in_features
    assert module.out_features == expected_out_features
