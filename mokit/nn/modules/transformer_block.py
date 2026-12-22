# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable transformer block modules."""

from dataclasses import dataclass
from typing import Self

import torch

from mokit.nn.modules.attention import FullAttention
from mokit.nn.modules.feed_forward import RoutedFeedForward
from mokit.nn.modules.module import Module
from mokit.nn.modules.normalization import RMSNorm


class TransformerBlock(Module):
    r"""
    A transformer block with residual connections.

    Applies pre-attention normalization and attention, adds the attention
    output to the input, then applies pre-feed-forward normalization and the
    feed-forward network and adds its output to the residual stream.

    Args:
        config: The config of ``TransformerBlock``.

    Shape:
        - Input: ``(..., T, H)``.
        - Output: ``(..., T, H)``.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Module.Config["TransformerBlock"]):
        """
        The config of ``TransformerBlock``.

        Attributes:
            pre_attention_norm: Normalization applied before attention.
            attention: The full attention module config.
            pre_ffn_norm: Normalization applied before the feed-forward network.
            feed_forward: The routed feed-forward network config.

        Raises:
            ValueError: If any of the following holds:
                - ``attention.out_features`` does not equal
                  ``attention.in_features``;
                - either norm's ``normalized_shape`` is not the hidden width as
                  a one-dimensional shape;
                - ``feed_forward.in_features`` or
                  ``feed_forward.out_features`` does not equal the hidden width.

        """

        pre_attention_norm: RMSNorm.Config
        attention: FullAttention.Config
        pre_ffn_norm: RMSNorm.Config
        feed_forward: RoutedFeedForward.Config

        def __post_init__(self: Self) -> None:
            """Validate that norm, attention, and feed-forward widths agree."""
            width = self.attention.in_features
            # The attention output is added to the input residual stream, so
            # both must have the same width.
            if self.attention.out_features != width:
                raise ValueError(
                    f"attention.out_features ({self.attention.out_features}) must equal "
                    f"attention.in_features ({width})."
                )

            # Both pre-norms receive the residual stream of width ``width``.
            # They must normalize only the trailing hidden dimension (not
            # multiple dimensions such as T and H, which would mix tokens).
            for name, norm in (
                ("pre_attention_norm", self.pre_attention_norm),
                ("pre_ffn_norm", self.pre_ffn_norm),
            ):
                shape = norm.normalized_shape
                normalized_shape = (shape,) if isinstance(shape, int) else tuple(shape)
                if normalized_shape != (width,):
                    raise ValueError(f"{name}.normalized_shape {normalized_shape} must equal ({width},).")

            # The feed-forward input is the residual stream after attention,
            # so its input width must match the block width.
            if self.feed_forward.in_features != width:
                raise ValueError(
                    f"feed_forward.in_features ({self.feed_forward.in_features}) must equal "
                    f"attention.in_features ({width})."
                )
            # The feed-forward output is added to the residual stream, so its
            # output width must also match the block width.
            if self.feed_forward.out_features != width:
                raise ValueError(
                    f"feed_forward.out_features ({self.feed_forward.out_features}) must equal "
                    f"attention.in_features ({width})."
                )

    def __init__(self: Self, config: TransformerBlock.Config) -> None:
        """
        Initialize the transformer block from its config.

        Args:
            config: The config of ``TransformerBlock``.

        """
        super().__init__()
        self.pre_attention_norm = config.pre_attention_norm.build()
        self.attention = config.attention.build()
        self.pre_ffn_norm = config.pre_ffn_norm.build()
        self.feed_forward = config.feed_forward.build()

    def forward(
        self: Self,
        input: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the forward pass.

        Args:
            input: Input hidden states of shape ``(..., T, H)``.
            positions: Optional position indices passed to attention.
            attention_mask: Optional attention mask passed to attention.

        Returns:
            The output hidden states with the same shape as ``input``.

        """
        input = input + self.attention(
            self.pre_attention_norm(input),
            positions=positions,
            attention_mask=attention_mask,
        )
        input = input + self.feed_forward(self.pre_ffn_norm(input))
        return input
