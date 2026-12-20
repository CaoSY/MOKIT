# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.position_embedding`."""

import dataclasses
from typing import Any, Literal, cast

import pytest
import torch

from mokit.nn.modules.position_embedding import (
    PartialRotaryPositionEmbedding,
    PositionEmbedding,
    RotaryPositionEmbedding,
)

# ==============================================================================
# PositionEmbedding
# ==============================================================================


def test_position_embedding_hierarchy() -> None:
    """Test that rotary variants inherit the position embedding base."""
    assert PositionEmbedding.Config._owner is PositionEmbedding
    assert issubclass(RotaryPositionEmbedding, PositionEmbedding)
    assert issubclass(PartialRotaryPositionEmbedding, PositionEmbedding)
    assert issubclass(RotaryPositionEmbedding.Config, PositionEmbedding.Config)
    assert issubclass(PartialRotaryPositionEmbedding.Config, PositionEmbedding.Config)


# ==============================================================================
# RotaryPositionEmbedding
# ==============================================================================


def _reference_tables(
    base: float,
    rotary_dim: int,
    max_context_length: int,
    *,
    device: torch.device,
    cache_build_dtype: torch.dtype = torch.float64,
    cache_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the expected cos and sin tables independently."""
    half = rotary_dim // 2
    exponent = -torch.arange(half, dtype=cache_build_dtype, device=device) / half
    freq = torch.pow(base, exponent)
    indices = torch.arange(max_context_length, dtype=cache_build_dtype, device=device).unsqueeze(-1)
    theta = (indices * freq).unsqueeze(1)
    return torch.cos(theta).to(cache_dtype), torch.sin(theta).to(cache_dtype)


def _reference_forward(
    input: torch.Tensor,
    *,
    base: float,
    rotary_dim: int,
    max_context_length: int,
    positions: torch.Tensor | None,
    interleaved: bool,
    cache_build_dtype: torch.dtype = torch.float64,
    cache_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute the expected RoPE output independently."""
    cos_theta, sin_theta = _reference_tables(
        base,
        rotary_dim,
        max_context_length,
        device=input.device,
        cache_build_dtype=cache_build_dtype,
        cache_dtype=cache_dtype,
    )
    if positions is None:
        cos_theta = cos_theta[: input.size(-3)]
        sin_theta = sin_theta[: input.size(-3)]
    else:
        cos_theta = cos_theta[positions]
        sin_theta = sin_theta[positions]

    if interleaved:
        first = input[..., 0::2]
        second = input[..., 1::2]
        rotated_first = (first * cos_theta - second * sin_theta).to(input.dtype)
        rotated_second = (first * sin_theta + second * cos_theta).to(input.dtype)
        return torch.stack((rotated_first, rotated_second), dim=-1).flatten(-2)

    first, second = input.tensor_split(2, dim=-1)
    rotated_first = (first * cos_theta - second * sin_theta).to(input.dtype)
    rotated_second = (first * sin_theta + second * cos_theta).to(input.dtype)
    return torch.cat((rotated_first, rotated_second), dim=-1)


def _reference_partial_forward(
    input: torch.Tensor,
    *,
    base: float,
    rotary_dim: int,
    max_context_length: int,
    positions: torch.Tensor | None,
    interleaved: bool,
    rotary_part: Literal["leading", "trailing"],
    cache_build_dtype: torch.dtype = torch.float64,
    cache_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute the expected partial RoPE output independently."""
    if rotary_part == "leading":
        rotated_part = input[..., :rotary_dim]
        untouched_part = input[..., rotary_dim:]
        rotated_part = _reference_forward(
            rotated_part,
            base=base,
            rotary_dim=rotary_dim,
            max_context_length=max_context_length,
            positions=positions,
            interleaved=interleaved,
            cache_build_dtype=cache_build_dtype,
            cache_dtype=cache_dtype,
        )
        return torch.cat((rotated_part, untouched_part), dim=-1)

    untouched_part = input[..., :-rotary_dim]
    rotated_part = input[..., -rotary_dim:]
    rotated_part = _reference_forward(
        rotated_part,
        base=base,
        rotary_dim=rotary_dim,
        max_context_length=max_context_length,
        positions=positions,
        interleaved=interleaved,
        cache_build_dtype=cache_build_dtype,
        cache_dtype=cache_dtype,
    )
    return torch.cat((untouched_part, rotated_part), dim=-1)


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_binds_its_config() -> None:
    """Test that the config is bound to RotaryPositionEmbedding."""
    assert RotaryPositionEmbedding.Config._owner is RotaryPositionEmbedding


def test_config_is_frozen_and_slotted() -> None:
    """Test that the config is a frozen, slotted dataclass."""
    config = RotaryPositionEmbedding.Config(base=10000.0, rotary_dim=8, max_context_length=16)
    attribute = "base"

    assert dataclasses.is_dataclass(RotaryPositionEmbedding.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, 1.0)


def test_default_config() -> None:
    """Test the default config values."""
    config = RotaryPositionEmbedding.Config(base=10000.0, rotary_dim=8, max_context_length=16)

    assert config.interleaved is True
    assert config.cache_dtype is torch.get_default_dtype()
    assert config.cache_build_dtype is None
    assert config.device is None


@pytest.mark.parametrize(
    ("rotary_dim", "base", "max_context_length", "match"),
    [
        pytest.param(0, 10000.0, 16, "rotary_dim must be > 0", id="zero_rotary_dim"),
        pytest.param(-2, 10000.0, 16, "rotary_dim must be > 0", id="negative_rotary_dim"),
        pytest.param(3, 10000.0, 16, "rotary_dim must be even", id="odd_rotary_dim"),
        pytest.param(8, 0.0, 16, "base must be > 0", id="zero_base"),
        pytest.param(8, -1.0, 16, "base must be > 0", id="negative_base"),
        pytest.param(8, 10000.0, 0, "max_context_length must be > 0", id="zero_max_length"),
        pytest.param(8, 10000.0, -1, "max_context_length must be > 0", id="negative_max_length"),
    ],
)
def test_config_rejects_invalid_values(
    rotary_dim: int,
    base: float,
    max_context_length: int,
    match: str,
) -> None:
    """Test that invalid config values raise ValueError."""
    with pytest.raises(ValueError, match=match):
        RotaryPositionEmbedding.Config(
            base=base,
            rotary_dim=rotary_dim,
            max_context_length=max_context_length,
        )


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def _build_module(
    *,
    base: float = 10000.0,
    rotary_dim: int = 8,
    max_context_length: int = 16,
    interleaved: bool = True,
    cache_dtype: torch.dtype = torch.float32,
    cache_build_dtype: torch.dtype | None = torch.float64,
    device: torch.device | None = None,
) -> RotaryPositionEmbedding:
    """Build a module with deterministic cache precision."""
    return RotaryPositionEmbedding.Config(
        base=base,
        rotary_dim=rotary_dim,
        max_context_length=max_context_length,
        interleaved=interleaved,
        cache_dtype=cache_dtype,
        cache_build_dtype=cache_build_dtype,
        device=device,
    ).build()


def test_init_registers_non_persistent_cache() -> None:
    """Test that the cache is registered as a non-persistent buffer."""
    module = _build_module()
    buffers = dict(module.named_buffers())

    assert "cos_sin_theta" in buffers
    assert buffers["cos_sin_theta"] is module.cos_sin_theta
    assert module.state_dict() == {}
    assert module.cos_sin_theta.requires_grad is False
    assert module.cos_sin_theta.shape == (16, 1, 8)


def test_init_cache_contains_cos_then_sin() -> None:
    """Test that the cache stores cosine followed by sine along the last dimension."""
    module = _build_module()
    cos_theta, sin_theta = _reference_tables(
        10000.0,
        8,
        16,
        device=module.cos_sin_theta.device,
    )

    torch.testing.assert_close(module.cos_sin_theta[..., :4], cos_theta)
    torch.testing.assert_close(module.cos_sin_theta[..., 4:], sin_theta)


@pytest.mark.parametrize(
    "cache_dtype",
    [torch.float32, torch.float64, torch.bfloat16],
    ids=["fp32", "fp64", "bf16"],
)
def test_init_respects_cache_dtype(cache_dtype: torch.dtype) -> None:
    """Test that the cache uses the configured dtype."""
    module = _build_module(cache_dtype=cache_dtype)

    assert module.cos_sin_theta.dtype is cache_dtype


def test_init_respects_cache_build_dtype() -> None:
    """Test that cache_build_dtype controls construction precision before casting."""
    module = _build_module(cache_dtype=torch.float32, cache_build_dtype=torch.float64)
    cos_theta, sin_theta = _reference_tables(
        10000.0,
        8,
        16,
        device=module.cos_sin_theta.device,
        cache_build_dtype=torch.float64,
        cache_dtype=torch.float32,
    )

    torch.testing.assert_close(module.cos_sin_theta, torch.cat((cos_theta, sin_theta), dim=-1))


def test_init_respects_device() -> None:
    """Test that the configured device reaches the cache."""
    module = _build_module(device=torch.device("meta"))

    assert module.cos_sin_theta.device.type == "meta"


# ------------------------------------------------------------------------------
# _get_cached_cos_sin
# ------------------------------------------------------------------------------


def test_get_cached_cos_sin_with_int_returns_prefix() -> None:
    """Test that an integer positions argument returns a cache prefix."""
    module = _build_module()
    cos_theta, sin_theta = module._get_cached_cos_sin(5)

    assert cos_theta.shape == (5, 1, 4)
    assert sin_theta.shape == (5, 1, 4)
    torch.testing.assert_close(cos_theta, module.cos_sin_theta[:5, ..., :4])
    torch.testing.assert_close(sin_theta, module.cos_sin_theta[:5, ..., 4:])


def test_get_cached_cos_sin_with_tensor_gathers_positions() -> None:
    """Test that tensor positions gather the requested cache rows."""
    module = _build_module()
    positions = torch.tensor([[0, 2], [3, 1]], device=module.cos_sin_theta.device)
    cos_theta, sin_theta = module._get_cached_cos_sin(positions)

    assert cos_theta.shape == (2, 2, 1, 4)
    assert sin_theta.shape == (2, 2, 1, 4)
    torch.testing.assert_close(cos_theta, module.cos_sin_theta[positions, ..., :4])
    torch.testing.assert_close(sin_theta, module.cos_sin_theta[positions, ..., 4:])


def test_get_cached_cos_sin_rejects_invalid_positions() -> None:
    """Test that unsupported positions types raise TypeError."""
    module = _build_module()

    with pytest.raises(TypeError, match=r"positions must be int, torch\.SymInt, or torch\.Tensor"):
        module._get_cached_cos_sin(cast(Any, "invalid"))


# ------------------------------------------------------------------------------
# _rotate
# ------------------------------------------------------------------------------


def test_rotate_matches_reference() -> None:
    """Test that _rotate applies the expected formulas and dtype."""
    module = _build_module()
    first = torch.randn(4, 2, 4)
    second = torch.randn(4, 2, 4)
    cos_theta = torch.rand(4, 1, 4)
    sin_theta = torch.rand(4, 1, 4)

    rotated_first, rotated_second = module._rotate(
        first,
        second,
        cos_theta,
        sin_theta,
        torch.float32,
    )

    torch.testing.assert_close(rotated_first, first * cos_theta - second * sin_theta)
    torch.testing.assert_close(rotated_second, first * sin_theta + second * cos_theta)
    assert rotated_first.dtype is torch.float32
    assert rotated_second.dtype is torch.float32


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.parametrize("interleaved", [True, False], ids=["interleaved", "split_half"])
def test_forward_matches_reference_without_positions(interleaved: bool) -> None:
    """Test that forward matches an independent reference without positions."""
    module = _build_module(interleaved=interleaved)
    input = torch.randn(6, 4, 8)

    output = module(input)

    expected = _reference_forward(
        input,
        base=10000.0,
        rotary_dim=8,
        max_context_length=16,
        positions=None,
        interleaved=interleaved,
    )
    assert output.shape == input.shape
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("interleaved", [True, False], ids=["interleaved", "split_half"])
def test_forward_matches_reference_with_positions(interleaved: bool) -> None:
    """Test that forward matches an independent reference with explicit positions."""
    module = _build_module(interleaved=interleaved)
    input = torch.randn(6, 4, 8)
    positions = torch.tensor([0, 2, 5, 1, 4, 3])

    output = module(input, positions=positions)

    expected = _reference_forward(
        input,
        base=10000.0,
        rotary_dim=8,
        max_context_length=16,
        positions=positions,
        interleaved=interleaved,
    )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("input_shape", "positions_shape"),
    [
        pytest.param((2, 6, 4, 8), (6,), id="batched_shared"),
        pytest.param((2, 6, 4, 8), (2, 6), id="batched_per_batch"),
        pytest.param((2, 3, 6, 4, 8), (6,), id="two_batch_dims_shared"),
        pytest.param((2, 3, 6, 4, 8), (3, 6), id="two_batch_dims_suffix"),
    ],
)
def test_forward_supports_batched_leading_dimensions(
    input_shape: tuple[int, ...],
    positions_shape: tuple[int, ...],
) -> None:
    """Test that forward supports leading batch dimensions and matching positions."""
    module = _build_module()
    input = torch.randn(input_shape)
    positions = torch.randint(0, 16, positions_shape, device=input.device)

    output = module(input, positions=positions)

    expected = _reference_forward(
        input,
        base=10000.0,
        rotary_dim=8,
        max_context_length=16,
        positions=positions,
        interleaved=True,
    )
    assert output.shape == input.shape
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("interleaved", [True, False], ids=["interleaved", "split_half"])
def test_forward_supports_multiple_inputs(interleaved: bool) -> None:
    """Test that forward rotates multiple inputs with different head counts."""
    module = _build_module(interleaved=interleaved)
    query = torch.randn(6, 4, 8)
    key = torch.randn(6, 2, 8)

    output = module(query, key)

    assert isinstance(output, (list, tuple))
    assert len(output) == 2
    assert output[0].shape == query.shape
    assert output[1].shape == key.shape
    for tensor, result in ((query, output[0]), (key, output[1])):
        expected = _reference_forward(
            tensor,
            base=10000.0,
            rotary_dim=8,
            max_context_length=16,
            positions=None,
            interleaved=interleaved,
        )
        torch.testing.assert_close(result, expected)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.bfloat16],
    ids=["fp32", "fp64", "bf16"],
)
def test_forward_preserves_dtype(dtype: torch.dtype) -> None:
    """Test that forward preserves the input dtype."""
    module = _build_module(cache_dtype=dtype)
    input = torch.randn(4, 2, 8, dtype=dtype)

    output = module(input)

    assert output.dtype is dtype
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("interleaved", [True, False], ids=["interleaved", "split_half"])
def test_forward_backward_computes_gradients(interleaved: bool) -> None:
    """Test that forward supports autograd for all inputs."""
    module = _build_module(interleaved=interleaved)
    query = torch.randn(6, 4, 8, requires_grad=True)
    key = torch.randn(6, 2, 8, requires_grad=True)

    output = module(query, key)
    (output[0].sum() + output[1].sum()).backward()

    assert query.grad is not None
    assert query.grad.shape == query.shape
    assert key.grad is not None
    assert key.grad.shape == key.shape


def test_forward_validation_errors() -> None:
    """Test that forward raises clear errors for invalid inputs and positions."""
    module = _build_module()
    input = torch.randn(6, 4, 8)

    with pytest.raises(ValueError, match="last dimension equal to rotary_dim"):
        module(torch.randn(6, 4, 7))

    with pytest.raises(ValueError, match="same sequence length"):
        module(input, torch.randn(5, 4, 8))

    with pytest.raises(ValueError, match="positions must have at least one dimension"):
        module(input, positions=torch.tensor(0))

    with pytest.raises(ValueError, match="positions shape"):
        module(input, positions=torch.arange(5))

    with pytest.raises(ValueError, match="positions shape"):
        module(torch.randn(2, 6, 4, 8), positions=torch.arange(5))


# ==============================================================================
# PartialRotaryPositionEmbedding
# ==============================================================================


def _build_partial_module(
    *,
    base: float = 10000.0,
    rotary_dim: int = 4,
    max_context_length: int = 16,
    rotary_part: Literal["leading", "trailing"] = "leading",
    interleaved: bool = True,
    cache_dtype: torch.dtype = torch.float32,
    cache_build_dtype: torch.dtype | None = torch.float64,
    device: torch.device | None = None,
) -> PartialRotaryPositionEmbedding:
    """Build a partial RoPE module with deterministic cache precision."""
    return PartialRotaryPositionEmbedding.Config(
        base=base,
        rotary_dim=rotary_dim,
        max_context_length=max_context_length,
        rotary_part=rotary_part,
        interleaved=interleaved,
        cache_dtype=cache_dtype,
        cache_build_dtype=cache_build_dtype,
        device=device,
    ).build()


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_partial_binds_its_config() -> None:
    """Test that the config is bound to PartialRotaryPositionEmbedding."""
    assert PartialRotaryPositionEmbedding.Config._owner is PartialRotaryPositionEmbedding


def test_partial_config_is_frozen_and_slotted() -> None:
    """Test that the partial config is a frozen, slotted dataclass."""
    config = PartialRotaryPositionEmbedding.Config(
        base=10000.0,
        rotary_dim=4,
        max_context_length=16,
        rotary_part="leading",
    )
    attribute = "rotary_part"

    assert dataclasses.is_dataclass(PartialRotaryPositionEmbedding.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, "trailing")


def test_partial_config_rejects_invalid_rotary_part() -> None:
    """Test that an invalid rotary_part value raises ValueError."""
    with pytest.raises(ValueError, match="rotary_part must be 'leading' or 'trailing'"):
        _build_partial_module(rotary_part=cast(Any, "middle"))


def test_partial_config_rejects_invalid_inherited_values() -> None:
    """Test that inherited config validation still runs."""
    with pytest.raises(ValueError, match="rotary_dim must be even"):
        _build_partial_module(rotary_dim=3)


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def test_partial_init_stores_rotary_part_and_cache() -> None:
    """Test that __init__ stores the rotary part and builds a partial cache."""
    module = _build_partial_module(rotary_dim=4, rotary_part="trailing")

    assert module.rotary_dim == 4
    assert module.rotary_part == "trailing"
    assert module.cos_sin_theta.shape == (16, 1, 4)
    assert module.state_dict() == {}


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.parametrize("rotary_part", ["leading", "trailing"], ids=["leading", "trailing"])
@pytest.mark.parametrize("interleaved", [True, False], ids=["interleaved", "split_half"])
@pytest.mark.parametrize("use_positions", [False, True], ids=["no_positions", "positions"])
def test_partial_forward_matches_reference(
    rotary_part: Literal["leading", "trailing"],
    interleaved: bool,
    use_positions: bool,
) -> None:
    """Test that partial forward matches an independent reference."""
    module = _build_partial_module(
        rotary_dim=4,
        rotary_part=rotary_part,
        interleaved=interleaved,
    )
    input = torch.randn(6, 4, 8)
    positions = torch.tensor([0, 2, 5, 1, 4, 3]) if use_positions else None

    output = module(input, positions=positions)

    expected = _reference_partial_forward(
        input,
        base=10000.0,
        rotary_dim=4,
        max_context_length=16,
        positions=positions,
        interleaved=interleaved,
        rotary_part=rotary_part,
    )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("rotary_part", ["leading", "trailing"], ids=["leading", "trailing"])
@pytest.mark.parametrize(
    ("input_shape", "positions_shape"),
    [
        pytest.param((2, 6, 4, 8), (2, 6), id="batch_dim"),
        pytest.param((2, 3, 6, 4, 8), (3, 6), id="two_batch_dims"),
    ],
)
def test_partial_forward_supports_batched_inputs(
    rotary_part: Literal["leading", "trailing"],
    input_shape: tuple[int, ...],
    positions_shape: tuple[int, ...],
) -> None:
    """Test that partial forward supports batched inputs and positions."""
    module = _build_partial_module(rotary_dim=4, rotary_part=rotary_part)
    input = torch.randn(input_shape)
    positions = torch.randint(0, 16, positions_shape, device=input.device)

    output = module(input, positions=positions)

    expected = _reference_partial_forward(
        input,
        base=10000.0,
        rotary_dim=4,
        max_context_length=16,
        positions=positions,
        interleaved=True,
        rotary_part=rotary_part,
    )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("rotary_part", ["leading", "trailing"], ids=["leading", "trailing"])
def test_partial_forward_supports_multiple_inputs_with_different_last_dims(
    rotary_part: Literal["leading", "trailing"],
) -> None:
    """Test that partial forward accepts inputs with different last dimensions."""
    module = _build_partial_module(rotary_dim=4, rotary_part=rotary_part)
    query = torch.randn(6, 4, 8)
    key = torch.randn(6, 2, 6)

    output = module(query, key)

    assert isinstance(output, (list, tuple))
    assert len(output) == 2
    assert output[0].shape == query.shape
    assert output[1].shape == key.shape
    for tensor, result in ((query, output[0]), (key, output[1])):
        expected = _reference_partial_forward(
            tensor,
            base=10000.0,
            rotary_dim=4,
            max_context_length=16,
            positions=None,
            interleaved=True,
            rotary_part=rotary_part,
        )
        torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("rotary_part", ["leading", "trailing"], ids=["leading", "trailing"])
def test_partial_forward_supports_full_rotary_dim(
    rotary_part: Literal["leading", "trailing"],
) -> None:
    """Test that partial forward handles rotary_dim equal to the head dimension."""
    module = _build_partial_module(rotary_dim=8, rotary_part=rotary_part)
    input = torch.randn(6, 4, 8)

    output = module(input)

    expected = _reference_partial_forward(
        input,
        base=10000.0,
        rotary_dim=8,
        max_context_length=16,
        positions=None,
        interleaved=True,
        rotary_part=rotary_part,
    )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.bfloat16],
    ids=["fp32", "fp64", "bf16"],
)
def test_partial_forward_preserves_dtype(dtype: torch.dtype) -> None:
    """Test that partial forward preserves the input dtype."""
    module = _build_partial_module(cache_dtype=dtype)
    input = torch.randn(4, 2, 8, dtype=dtype)

    output = module(input)

    assert output.dtype is dtype
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("rotary_part", ["leading", "trailing"], ids=["leading", "trailing"])
def test_partial_forward_backward_computes_gradients(
    rotary_part: Literal["leading", "trailing"],
) -> None:
    """Test that partial forward supports autograd for all inputs."""
    module = _build_partial_module(rotary_dim=4, rotary_part=rotary_part)
    query = torch.randn(6, 4, 8, requires_grad=True)
    key = torch.randn(6, 2, 6, requires_grad=True)

    output = module(query, key)
    (output[0].sum() + output[1].sum()).backward()

    assert query.grad is not None
    assert query.grad.shape == query.shape
    assert key.grad is not None
    assert key.grad.shape == key.shape


def test_partial_forward_validation_errors() -> None:
    """Test that partial forward raises clear errors for invalid inputs and positions."""
    module = _build_partial_module(rotary_dim=4)

    with pytest.raises(ValueError, match="last dimension >= rotary_dim"):
        module(torch.randn(4, 2, 3))

    with pytest.raises(ValueError, match="same sequence length"):
        module(torch.randn(4, 2, 8), torch.randn(5, 2, 8))

    with pytest.raises(ValueError, match="positions shape"):
        module(torch.randn(4, 2, 8), positions=torch.arange(3))
