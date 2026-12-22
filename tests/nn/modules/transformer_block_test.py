# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.nn.modules.transformer_block`."""

import dataclasses
from collections.abc import Callable

import pytest
import torch

from mokit.nn.modules.attention import FullAttention, ScaledDotProductAttention
from mokit.nn.modules.feed_forward import PlainDispatchedFeedForward, RoutedFeedForward
from mokit.nn.modules.linear import Linear
from mokit.nn.modules.normalization import RMSNorm
from mokit.nn.modules.position_embedding import RotaryPositionEmbedding
from mokit.nn.modules.token_routing import (
    LocalTokenDispatcher,
    TopKGroupSelector,
    TopKTokenRouter,
)
from mokit.nn.modules.transformer_block import TransformerBlock

# ==============================================================================
# TransformerBlock
# ==============================================================================


def _build_attention_config(
    width: int = 8,
    *,
    with_rope: bool = False,
    causal: bool = False,
    device: torch.device | None = None,
) -> FullAttention.Config:
    """Build a full attention config matching the block width."""
    query_rope = None
    if with_rope:
        query_rope = RotaryPositionEmbedding.Config(
            base=10000.0,
            rotary_dim=4,
            max_context_length=16,
            device=device,
        )
    return FullAttention.Config(
        in_features=width,
        num_query_heads=2,
        query_head_features=4,
        query_rope=query_rope,
        inner_attention=ScaledDotProductAttention.Config(is_causal=causal),
        device=device,
    )


def _build_routed_feed_forward_config(
    in_features: int = 8,
    out_features: int = 8,
    hidden_features: int = 16,
    *,
    num_groups: int = 2,
    top_k: int = 1,
    device: torch.device | None = None,
) -> RoutedFeedForward.Config:
    """Build a routed feed-forward config with the requested widths."""
    return RoutedFeedForward.Config(
        router=TopKTokenRouter.Config(
            gate_proj=Linear.Config(
                in_features=in_features,
                out_features=num_groups,
                device=device,
            ),
            selector=TopKGroupSelector.Config(top_k=top_k, num_groups=num_groups),
        ),
        dispatched_feed_forward=PlainDispatchedFeedForward.Config(
            dispatcher=LocalTokenDispatcher.Config(num_groups=num_groups, stable_permutation=True),
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            device=device,
        ),
    )


def _build_config(
    width: int = 8,
    hidden_features: int = 16,
    *,
    num_groups: int = 2,
    top_k: int = 1,
    with_rope: bool = False,
    causal: bool = False,
    device: torch.device | None = None,
) -> TransformerBlock.Config:
    """Build a valid transformer block config."""
    return TransformerBlock.Config(
        pre_attention_norm=RMSNorm.Config(normalized_shape=width, device=device),
        attention=_build_attention_config(width, with_rope=with_rope, causal=causal, device=device),
        pre_ffn_norm=RMSNorm.Config(normalized_shape=width, device=device),
        feed_forward=_build_routed_feed_forward_config(
            in_features=width,
            out_features=width,
            hidden_features=hidden_features,
            num_groups=num_groups,
            top_k=top_k,
            device=device,
        ),
    )


def _reference_transformer_block(
    module: TransformerBlock,
    input: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the pre-norm residual block calculation manually."""
    hidden = input + module.attention(
        module.pre_attention_norm(input),
        positions=positions,
        attention_mask=attention_mask,
    )
    return hidden + module.feed_forward(module.pre_ffn_norm(hidden))


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


def test_binds_its_config() -> None:
    """Test that the config is bound to TransformerBlock."""
    assert TransformerBlock.Config._owner is TransformerBlock


def test_config_is_frozen_and_slotted() -> None:
    """Test that the config is a frozen, slotted dataclass."""
    config = _build_config()
    attribute = "attention"

    assert dataclasses.is_dataclass(TransformerBlock.Config)
    assert not hasattr(config, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, config.attention)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        pytest.param(
            lambda: dataclasses.replace(
                _build_config(),
                attention=dataclasses.replace(_build_config().attention, out_features=7),
            ),
            r"attention\.out_features \(7\) must equal attention\.in_features \(8\)\.",
            id="attention_out_features",
        ),
        pytest.param(
            lambda: dataclasses.replace(
                _build_config(),
                pre_attention_norm=RMSNorm.Config(normalized_shape=7),
            ),
            r"pre_attention_norm\.normalized_shape \(7,\) must equal \(8,\)\.",
            id="pre_attention_norm_width",
        ),
        pytest.param(
            lambda: dataclasses.replace(
                _build_config(),
                pre_attention_norm=RMSNorm.Config(normalized_shape=[2, 4]),
            ),
            r"pre_attention_norm\.normalized_shape \(2, 4\) must equal \(8,\)\.",
            id="pre_attention_norm_multidimensional",
        ),
        pytest.param(
            lambda: dataclasses.replace(
                _build_config(),
                pre_ffn_norm=RMSNorm.Config(normalized_shape=7),
            ),
            r"pre_ffn_norm\.normalized_shape \(7,\) must equal \(8,\)\.",
            id="pre_ffn_norm_width",
        ),
        pytest.param(
            lambda: dataclasses.replace(
                _build_config(),
                pre_ffn_norm=RMSNorm.Config(normalized_shape=[2, 4]),
            ),
            r"pre_ffn_norm\.normalized_shape \(2, 4\) must equal \(8,\)\.",
            id="pre_ffn_norm_multidimensional",
        ),
        pytest.param(
            lambda: dataclasses.replace(
                _build_config(),
                feed_forward=_build_routed_feed_forward_config(in_features=7, out_features=8),
            ),
            r"feed_forward\.in_features \(7\) must equal attention\.in_features \(8\)\.",
            id="feed_forward_in_features",
        ),
        pytest.param(
            lambda: dataclasses.replace(
                _build_config(),
                feed_forward=_build_routed_feed_forward_config(in_features=8, out_features=7),
            ),
            r"feed_forward\.out_features \(7\) must equal attention\.in_features \(8\)\.",
            id="feed_forward_out_features",
        ),
    ],
)
def test_config_rejects_mismatched_widths(factory: Callable[[], TransformerBlock.Config], match: str) -> None:
    """Test that block widths and one-dimensional norm shapes must agree."""
    with pytest.raises(ValueError, match=match):
        factory()


# ------------------------------------------------------------------------------
# __init__
# ------------------------------------------------------------------------------


def test_init_builds_submodules() -> None:
    """Test that __init__ builds and registers the norms, attention, and routed feed-forward network."""
    module = _build_config(width=8, hidden_features=16, num_groups=2, top_k=1).build()

    assert isinstance(module, TransformerBlock)
    assert isinstance(module.pre_attention_norm, RMSNorm)
    assert isinstance(module.attention, FullAttention)
    assert isinstance(module.pre_ffn_norm, RMSNorm)
    assert isinstance(module.feed_forward, RoutedFeedForward)
    assert dict(module.named_children()) == {
        "pre_attention_norm": module.pre_attention_norm,
        "attention": module.attention,
        "pre_ffn_norm": module.pre_ffn_norm,
        "feed_forward": module.feed_forward,
    }
    assert module.pre_attention_norm.normalized_shape == (8,)
    assert module.attention.in_features == 8
    assert module.attention.out_features == 8
    assert module.pre_ffn_norm.normalized_shape == (8,)
    assert module.feed_forward.in_features == 8
    assert module.feed_forward.out_features == 8
    assert isinstance(module.feed_forward.router, TopKTokenRouter)
    assert isinstance(module.feed_forward.dispatched_feed_forward, PlainDispatchedFeedForward)
    assert module.feed_forward.dispatched_feed_forward.hidden_features == 16


# ------------------------------------------------------------------------------
# forward
# ------------------------------------------------------------------------------


@pytest.mark.requires_accelerator
def test_forward_without_optional_arguments_matches_reference(device: torch.device) -> None:
    """Test that forward matches the pre-norm residual reference without optional arguments."""
    torch.manual_seed(0)
    module = _build_config(device=device).build()
    input = torch.randn(3, 8, device=device)

    output = module(input)
    expected = _reference_transformer_block(module, input)

    assert output.shape == input.shape
    torch.testing.assert_close(output, expected)


@pytest.mark.requires_accelerator
def test_forward_forwards_positions_and_attention_mask(device: torch.device) -> None:
    """Test that positions and attention masks are forwarded through leading dimensions."""
    torch.manual_seed(0)
    module = _build_config(with_rope=True, device=device).build()
    input = torch.randn(2, 4, 8, device=device)
    positions = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], device=device)
    attention_mask = torch.ones(4, 4, dtype=torch.bool, device=device)
    attention_mask[:, -1] = False

    output = module(input, positions=positions, attention_mask=attention_mask)
    expected = _reference_transformer_block(
        module,
        input,
        positions=positions,
        attention_mask=attention_mask,
    )

    assert output.shape == input.shape
    torch.testing.assert_close(output, expected)


@pytest.mark.requires_accelerator
def test_forward_supports_leading_batch_dimensions(device: torch.device) -> None:
    """Test that leading batch dimensions are preserved."""
    torch.manual_seed(0)
    module = _build_config(device=device).build()
    input = torch.randn(2, 3, 8, device=device)

    output = module(input)
    expected = _reference_transformer_block(module, input)

    assert output.shape == (2, 3, 8)
    torch.testing.assert_close(output, expected)


@pytest.mark.requires_accelerator
def test_forward_respects_causal_inner_attention(device: torch.device) -> None:
    """Test that causal attention prevents future tokens from affecting earlier outputs."""
    torch.manual_seed(0)
    module = _build_config(causal=True, device=device).build()
    input = torch.randn(4, 8, device=device)
    modified = input.clone()
    modified[-1] += 1.0

    output = module(input)
    modified_output = module(modified)

    torch.testing.assert_close(output[:-1], modified_output[:-1])


@pytest.mark.requires_accelerator
def test_forward_backward_reaches_input_and_parameters(device: torch.device) -> None:
    """Test that gradients flow to the input, norms, attention, and feed-forward network."""
    torch.manual_seed(0)
    module = _build_config(device=device).build()
    input = torch.randn(3, 8, device=device, requires_grad=True)

    output = module(input)
    output.sum().backward()

    assert input.grad is not None
    assert input.grad.shape == input.shape
    assert module.pre_attention_norm.weight is not None
    assert module.pre_attention_norm.weight.grad is not None
    assert module.pre_ffn_norm.weight is not None
    assert module.pre_ffn_norm.weight.grad is not None
    assert module.attention.query_proj.weight.grad is not None
    assert module.attention.key_proj.weight.grad is not None
    assert module.attention.value_proj.weight.grad is not None
    assert module.attention.output_proj.weight.grad is not None
    assert module.feed_forward.router.gate_proj.weight.grad is not None
    dispatched = module.feed_forward.dispatched_feed_forward
    assert isinstance(dispatched, PlainDispatchedFeedForward)
    assert dispatched.up_proj.weight.grad is not None
    assert dispatched.down_proj.weight.grad is not None
