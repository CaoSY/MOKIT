# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.attention`."""

import dataclasses
import math
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from mokit.nn.modules.attention import (
    Attention,
    FullAttention,
    InnerAttention,
    ScaledDotProductAttention,
)
from mokit.nn.modules.linear import Linear
from mokit.nn.modules.position_embedding import (
    PartialRotaryPositionEmbedding,
    RotaryPositionEmbedding,
)

# ==============================================================================
# Attention hierarchy
# ==============================================================================


def test_attention_hierarchy() -> None:
    """Test that concrete attention classes and configs inherit their bases."""
    assert issubclass(FullAttention, Attention)
    assert issubclass(ScaledDotProductAttention, InnerAttention)
    assert issubclass(FullAttention.Config, Attention.Config)
    assert issubclass(ScaledDotProductAttention.Config, InnerAttention.Config)


# ==============================================================================
# ScaledDotProductAttention
# ==============================================================================


def _reference_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute TND scaled dot-product attention manually."""
    query = query.transpose(-3, -2)
    key = key.transpose(-3, -2)
    value = value.transpose(-3, -2)

    if query.size(-3) != key.size(-3):
        group_size = query.size(-3) // key.size(-3)
        key = key.repeat_interleave(group_size, dim=-3)
        value = value.repeat_interleave(group_size, dim=-3)

    scores = query @ key.transpose(-2, -1)
    scores = scores * (1 / math.sqrt(query.size(-1)) if scale is None else scale)

    if is_causal:
        length, source_length = query.size(-2), key.size(-2)
        causal_mask = torch.ones((length, source_length), dtype=torch.bool, device=query.device).tril()
        scores = scores.masked_fill(~causal_mask, float("-inf"))

    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype is torch.bool else scores + attn_mask

    weights = torch.softmax(scores, dim=-1)
    return (weights @ value).transpose(-3, -2)


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_scaled_dot_product_attention_default_config() -> None:
    """Test the default config values."""
    config = ScaledDotProductAttention.Config()

    assert config.is_causal is False
    assert config.dropout_p == 0.0
    assert config.scale is None


def test_scaled_dot_product_attention_config_is_frozen_and_slotted() -> None:
    """Test that the config is a frozen, slotted dataclass."""
    config = ScaledDotProductAttention.Config()
    attribute = "is_causal"

    assert dataclasses.is_dataclass(ScaledDotProductAttention.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, True)


@pytest.mark.parametrize("dropout_p", [-0.1, 1.1], ids=["negative", "too_large"])
def test_scaled_dot_product_attention_config_rejects_invalid_dropout(dropout_p: float) -> None:
    """Test that dropout_p must be between 0 and 1."""
    with pytest.raises(ValueError, match="dropout_p must be between 0 and 1"):
        ScaledDotProductAttention.Config(dropout_p=dropout_p)


@pytest.mark.parametrize("scale", [0.0, -0.5], ids=["zero", "negative"])
def test_scaled_dot_product_attention_config_rejects_nonpositive_scale(scale: float) -> None:
    """Test that an explicitly provided scale must be positive."""
    with pytest.raises(ValueError, match="scale must be > 0"):
        ScaledDotProductAttention.Config(scale=scale)


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def test_scaled_dot_product_attention_init_binds_config() -> None:
    """Test that __init__ stores config values."""
    config = ScaledDotProductAttention.Config(is_causal=True, dropout_p=0.25, scale=0.5)
    module = config.build()

    assert isinstance(module, ScaledDotProductAttention)
    assert module.is_causal is True
    assert module.dropout_p == 0.25
    assert module.scale == 0.5


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_query_heads", "num_key_value_heads"),
    [(2, 2), (4, 2), (4, 1)],
    ids=["mha", "gqa", "mqa"],
)
def test_scaled_dot_product_attention_forward_matches_reference(
    num_query_heads: int,
    num_key_value_heads: int,
) -> None:
    """Test that forward matches the manual TND attention calculation."""
    torch.manual_seed(0)
    query = torch.randn(2, 3, num_query_heads, 8)
    key = torch.randn(2, 5, num_key_value_heads, 8)
    value = torch.randn(2, 5, num_key_value_heads, 8)
    module = ScaledDotProductAttention.Config().build()

    output = module(query, key, value)
    expected = _reference_scaled_dot_product_attention(query, key, value)

    assert output.shape == (2, 3, num_query_heads, 8)
    torch.testing.assert_close(output, expected)


def test_scaled_dot_product_attention_forward_supports_different_value_dimension() -> None:
    """Test that the value head dimension may differ from the query/key head dimension."""
    torch.manual_seed(0)
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    value = torch.randn(2, 3, 2, 6)
    module = ScaledDotProductAttention.Config().build()

    output = module(query, key, value)
    expected = _reference_scaled_dot_product_attention(query, key, value)

    assert output.shape == (2, 3, 4, 6)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("is_causal", [False, True], ids=["bidirectional", "causal"])
def test_scaled_dot_product_attention_forward_respects_is_causal(is_causal: bool) -> None:
    """Test causal and bidirectional attention against the reference."""
    torch.manual_seed(0)
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    value = torch.randn(2, 3, 2, 8)
    module = ScaledDotProductAttention.Config(is_causal=is_causal).build()

    output = module(query, key, value)
    expected = _reference_scaled_dot_product_attention(query, key, value, is_causal=is_causal)

    torch.testing.assert_close(output, expected)


def test_scaled_dot_product_attention_forward_respects_custom_scale() -> None:
    """Test that a custom scale is applied to attention scores."""
    torch.manual_seed(0)
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    value = torch.randn(2, 3, 2, 8)
    module = ScaledDotProductAttention.Config(scale=0.25).build()

    output = module(query, key, value)
    expected = _reference_scaled_dot_product_attention(query, key, value, scale=0.25)

    torch.testing.assert_close(output, expected)


def test_scaled_dot_product_attention_forward_supports_boolean_mask() -> None:
    """Test that a boolean mask marks values that participate in attention."""
    torch.manual_seed(0)
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    value = torch.randn(2, 3, 2, 8)
    attn_mask = torch.ones(3, 3, dtype=torch.bool)
    attn_mask[0, 2] = False
    attn_mask[1, 1] = False
    module = ScaledDotProductAttention.Config().build()

    output = module(query, key, value, attn_mask=attn_mask)
    expected = _reference_scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)

    torch.testing.assert_close(output, expected)


def test_scaled_dot_product_attention_forward_supports_float_mask() -> None:
    """Test that a float mask is added to attention scores."""
    torch.manual_seed(0)
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    value = torch.randn(2, 3, 2, 8)
    attn_mask = torch.randn(3, 3)
    module = ScaledDotProductAttention.Config().build()

    output = module(query, key, value, attn_mask=attn_mask)
    expected = _reference_scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)

    torch.testing.assert_close(output, expected)


def test_scaled_dot_product_attention_forward_supports_leading_batch_dimensions() -> None:
    """Test that leading batch dimensions are preserved and may broadcast."""
    torch.manual_seed(0)
    query = torch.randn(2, 1, 3, 4, 8)
    key = torch.randn(1, 2, 3, 2, 8)
    value = torch.randn(1, 2, 3, 2, 8)
    module = ScaledDotProductAttention.Config().build()

    output = module(query, key, value)
    expected = _reference_scaled_dot_product_attention(query, key, value)

    assert output.shape == (2, 2, 3, 4, 8)
    torch.testing.assert_close(output, expected)


def test_scaled_dot_product_attention_forward_backward_computes_gradients() -> None:
    """Test that gradients flow to query, key, and value."""
    torch.manual_seed(0)
    query = torch.randn(2, 3, 4, 8, requires_grad=True)
    key = torch.randn(2, 3, 2, 8, requires_grad=True)
    value = torch.randn(2, 3, 2, 8, requires_grad=True)
    module = ScaledDotProductAttention.Config().build()

    output = module(query, key, value)
    output.sum().backward()

    assert query.grad is not None
    assert query.grad.shape == query.shape
    assert key.grad is not None
    assert key.grad.shape == key.shape
    assert value.grad is not None
    assert value.grad.shape == value.shape


def test_scaled_dot_product_attention_forward_rejects_low_ndim() -> None:
    """Test that inputs must have at least three dimensions."""
    module = ScaledDotProductAttention.Config().build()
    tensor = torch.randn(3, 8)

    with pytest.raises(ValueError, match="at least 3 dimensions"):
        module(tensor, tensor, tensor)


def test_scaled_dot_product_attention_forward_rejects_mismatched_kv_sequence_length() -> None:
    """Test that key and value must have the same sequence length."""
    module = ScaledDotProductAttention.Config().build()
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    value = torch.randn(2, 2, 2, 8)

    with pytest.raises(ValueError, match="same sequence length"):
        module(query, key, value)


def test_scaled_dot_product_attention_forward_rejects_mismatched_kv_heads() -> None:
    """Test that key and value must have the same number of heads."""
    module = ScaledDotProductAttention.Config().build()
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 2, 8)
    value = torch.randn(2, 3, 4, 8)

    with pytest.raises(ValueError, match="same number of heads"):
        module(query, key, value)


def test_scaled_dot_product_attention_forward_rejects_mismatched_head_dimensions() -> None:
    """Test that query and key must have the same head dimension."""
    module = ScaledDotProductAttention.Config().build()
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 4, 4)
    value = torch.randn(2, 3, 4, 8)

    with pytest.raises(ValueError, match="same head dimension"):
        module(query, key, value)


def test_scaled_dot_product_attention_forward_rejects_indivisible_query_heads() -> None:
    """Test that query head count must be divisible by key head count."""
    module = ScaledDotProductAttention.Config().build()
    query = torch.randn(2, 3, 6, 8)
    key = torch.randn(2, 3, 4, 8)
    value = torch.randn(2, 3, 4, 8)

    with pytest.raises(ValueError, match="must be divisible"):
        module(query, key, value)


# ==============================================================================
# FullAttention
# ==============================================================================


def _reference_full_attention(
    module: FullAttention,
    input: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute a FullAttention forward pass independently of its module call."""
    query = F.linear(input, module.query_proj.weight, module.query_proj.bias).unflatten(
        -1, (module.num_query_heads, module.query_head_features)
    )
    key = F.linear(input, module.key_proj.weight, module.key_proj.bias).unflatten(
        -1, (module.num_key_value_heads, module.query_head_features)
    )
    value = F.linear(input, module.value_proj.weight, module.value_proj.bias).unflatten(
        -1, (module.num_key_value_heads, module.value_head_features)
    )
    if module.query_rope is not None:
        query = module.query_rope(query, positions=positions)
    if module.key_rope is not None:
        key = module.key_rope(key, positions=positions)

    output = _reference_scaled_dot_product_attention(
        query,
        key,
        value,
        is_causal=is_causal,
        scale=scale,
        attn_mask=attention_mask,
    )
    return F.linear(output.flatten(-2), module.output_proj.weight, module.output_proj.bias)


def _build_full_attention(
    in_features: int = 8,
    out_features: int = 8,
    num_query_heads: int = 2,
    num_key_value_heads: int = 2,
    query_head_features: int = 4,
    value_head_features: int = 4,
    *,
    bias: bool = True,
    query_rope: RotaryPositionEmbedding.Config | None = None,
    key_rope: RotaryPositionEmbedding.Config | None = None,
    inner_attention: InnerAttention.Config | None = None,
) -> FullAttention:
    """Build a FullAttention from model-level config values."""
    if inner_attention is None:
        return FullAttention.Config(
            in_features=in_features,
            out_features=out_features,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            query_head_features=query_head_features,
            value_head_features=value_head_features,
            bias=bias,
            query_rope=query_rope,
            key_rope=key_rope,
        ).build()
    return FullAttention.Config(
        in_features=in_features,
        out_features=out_features,
        num_query_heads=num_query_heads,
        num_key_value_heads=num_key_value_heads,
        query_head_features=query_head_features,
        value_head_features=value_head_features,
        bias=bias,
        query_rope=query_rope,
        key_rope=key_rope,
        inner_attention=inner_attention,
    ).build()


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_full_attention_config_resolves_defaults() -> None:
    """Test that optional config values resolve to concrete defaults."""
    config = FullAttention.Config(in_features=8, num_query_heads=2, query_head_features=4)

    assert config.out_features == 8
    assert config.num_key_value_heads == 2
    assert config.value_head_features == 4
    assert config.key_rope is None


def test_full_attention_config_defaults_key_rope_to_query_rope() -> None:
    """Test that key_rope defaults to query_rope."""
    rope = RotaryPositionEmbedding.Config(base=10000.0, rotary_dim=4, max_context_length=16)
    config = FullAttention.Config(in_features=8, num_query_heads=2, query_head_features=4, query_rope=rope)

    assert config.key_rope is rope


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        pytest.param(
            lambda: FullAttention.Config(in_features=0, num_query_heads=2, query_head_features=4),
            "in_features must be > 0",
            id="in_features",
        ),
        pytest.param(
            lambda: FullAttention.Config(in_features=8, out_features=0, num_query_heads=2, query_head_features=4),
            "out_features must be > 0",
            id="out_features",
        ),
        pytest.param(
            lambda: FullAttention.Config(in_features=8, num_query_heads=0, query_head_features=4),
            "num_query_heads must be > 0",
            id="num_query_heads",
        ),
        pytest.param(
            lambda: FullAttention.Config(
                in_features=8, num_query_heads=2, num_key_value_heads=0, query_head_features=4
            ),
            "num_key_value_heads must be > 0",
            id="num_key_value_heads",
        ),
        pytest.param(
            lambda: FullAttention.Config(in_features=8, num_query_heads=2, query_head_features=0),
            "query_head_features must be > 0",
            id="query_head_features",
        ),
        pytest.param(
            lambda: FullAttention.Config(
                in_features=8, num_query_heads=2, query_head_features=4, value_head_features=0
            ),
            "value_head_features must be > 0",
            id="value_head_features",
        ),
        pytest.param(
            lambda: FullAttention.Config(
                in_features=8, num_query_heads=4, num_key_value_heads=3, query_head_features=4
            ),
            "must be divisible",
            id="divisibility",
        ),
    ],
)
def test_full_attention_config_rejects_invalid_values(factory: Callable[[], FullAttention.Config], match: str) -> None:
    """Test invalid dimensions and head counts are rejected."""
    with pytest.raises(ValueError, match=match):
        factory()


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def test_full_attention_init_builds_projections() -> None:
    """Test that __init__ builds projections with the derived shapes."""
    module = _build_full_attention(
        in_features=8,
        out_features=12,
        num_query_heads=4,
        num_key_value_heads=2,
        query_head_features=4,
        value_head_features=6,
    )

    assert isinstance(module.query_proj, Linear)
    assert module.query_proj.in_features == 8
    assert module.query_proj.out_features == 16
    assert isinstance(module.key_proj, Linear)
    assert module.key_proj.in_features == 8
    assert module.key_proj.out_features == 8
    assert isinstance(module.value_proj, Linear)
    assert module.value_proj.in_features == 8
    assert module.value_proj.out_features == 12
    assert isinstance(module.output_proj, Linear)
    assert module.output_proj.in_features == 24
    assert module.output_proj.out_features == 12
    assert module.in_features == 8
    assert module.out_features == 12
    assert isinstance(module.inner_attention, ScaledDotProductAttention)


def test_full_attention_init_builds_position_embeddings() -> None:
    """Test that query and key position embeddings are built independently."""
    query_rope = RotaryPositionEmbedding.Config(base=10000.0, rotary_dim=4, max_context_length=16)
    key_rope = PartialRotaryPositionEmbedding.Config(
        base=10000.0,
        rotary_dim=2,
        max_context_length=16,
        rotary_part="leading",
    )
    module = _build_full_attention(
        query_rope=query_rope,
        key_rope=key_rope,
    )

    assert isinstance(module.query_rope, RotaryPositionEmbedding)
    assert isinstance(module.key_rope, PartialRotaryPositionEmbedding)


def test_full_attention_init_respects_bias_false() -> None:
    """Test that bias=False removes biases from all projections."""
    module = _build_full_attention(bias=False)

    assert module.query_proj.bias is None
    assert module.key_proj.bias is None
    assert module.value_proj.bias is None
    assert module.output_proj.bias is None
    assert sorted(module.state_dict()) == [
        "key_proj.weight",
        "output_proj.weight",
        "query_proj.weight",
        "value_proj.weight",
    ]


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_query_heads", "num_key_value_heads", "query_head_features", "value_head_features"),
    [
        (2, 2, 4, 4),
        (4, 2, 4, 4),
        (4, 1, 4, 4),
        (4, 2, 4, 6),
    ],
    ids=["mha", "gqa", "mqa", "different_value_dimension"],
)
def test_full_attention_forward_matches_reference(
    num_query_heads: int,
    num_key_value_heads: int,
    query_head_features: int,
    value_head_features: int,
) -> None:
    """Test that forward matches the manual projection and attention calculation."""
    torch.manual_seed(0)
    module = _build_full_attention(
        num_query_heads=num_query_heads,
        num_key_value_heads=num_key_value_heads,
        query_head_features=query_head_features,
        value_head_features=value_head_features,
    )
    input = torch.randn(2, 3, 8)

    output = module(input)
    expected = _reference_full_attention(module, input)

    assert output.shape == (2, 3, 8)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_full_attention_forward_matches_reference_for_bias(bias: bool) -> None:
    """Test that forward matches the reference with and without projection biases."""
    torch.manual_seed(0)
    module = _build_full_attention(bias=bias)
    input = torch.randn(2, 3, 8)

    torch.testing.assert_close(module(input), _reference_full_attention(module, input))


def test_full_attention_forward_supports_leading_batch_dimensions() -> None:
    """Test that leading batch dimensions are preserved."""
    torch.manual_seed(0)
    module = _build_full_attention()
    input = torch.randn(2, 3, 4, 8)

    output = module(input)
    expected = _reference_full_attention(module, input)

    assert output.shape == (2, 3, 4, 8)
    torch.testing.assert_close(output, expected)


def test_full_attention_forward_uses_attention_mask() -> None:
    """Test that the attention mask is passed to the inner attention."""
    torch.manual_seed(0)
    module = _build_full_attention()
    input = torch.randn(3, 8)
    attention_mask = torch.ones(3, 3, dtype=torch.bool)
    attention_mask[:, 2] = False

    output = module(input, attention_mask=attention_mask)
    expected = _reference_full_attention(module, input, attention_mask=attention_mask)

    torch.testing.assert_close(output, expected)


def test_full_attention_forward_uses_causal_inner_attention() -> None:
    """Test that the configured causal inner attention is used."""
    torch.manual_seed(0)
    inner = ScaledDotProductAttention.Config(is_causal=True)
    module = _build_full_attention(inner_attention=inner)
    input = torch.randn(3, 8)

    output = module(input)
    expected = _reference_full_attention(module, input, is_causal=True)

    torch.testing.assert_close(output, expected)


def test_full_attention_forward_applies_position_embeddings() -> None:
    """Test that positions are passed to configured position embeddings."""
    torch.manual_seed(0)
    query_rope = RotaryPositionEmbedding.Config(base=10000.0, rotary_dim=4, max_context_length=16)
    key_rope = PartialRotaryPositionEmbedding.Config(
        base=10000.0,
        rotary_dim=2,
        max_context_length=16,
        rotary_part="leading",
    )
    module = _build_full_attention(query_rope=query_rope, key_rope=key_rope)
    input = torch.randn(3, 8)
    positions = torch.arange(3)

    output = module(input, positions=positions)
    expected = _reference_full_attention(module, input, positions=positions)

    torch.testing.assert_close(output, expected)


def test_full_attention_forward_backward_reaches_parameters() -> None:
    """Test that gradients flow to the input and all projections."""
    torch.manual_seed(0)
    module = _build_full_attention()
    input = torch.randn(2, 3, 8, requires_grad=True)

    output = module(input)
    output.sum().backward()

    assert input.grad is not None
    assert input.grad.shape == input.shape
    assert module.query_proj.weight.grad is not None
    assert module.key_proj.weight.grad is not None
    assert module.value_proj.weight.grad is not None
    assert module.output_proj.weight.grad is not None


def test_full_attention_forward_rejects_low_ndim() -> None:
    """Test that input must have at least two dimensions."""
    module = _build_full_attention()

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        module(torch.randn(8))


def test_full_attention_forward_rejects_wrong_input_width() -> None:
    """Test that the input last dimension must equal in_features."""
    module = _build_full_attention()

    with pytest.raises(ValueError, match="must equal in_features"):
        module(torch.randn(3, 7))


def test_full_attention_forward_rejects_positions_without_position_embeddings() -> None:
    """Test that positions require a configured position embedding."""
    module = _build_full_attention()
    input = torch.randn(3, 8)

    with pytest.raises(ValueError, match="no position embedding is configured"):
        module(input, positions=torch.arange(3))
