# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable self-attention modules."""

import abc
from dataclasses import dataclass, field
from typing import Self, cast

import torch
import torch.nn.functional as F
from torch.types import Device

from mokit.nn.modules.linear import Linear
from mokit.nn.modules.module import Module
from mokit.nn.modules.position_embedding import PositionEmbedding
from mokit.types import DType


class InnerAttention(Module, abc.ABC):
    """The base class for inner attention kernels."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: InnerAttention = InnerAttention](Module.Config[OwnerType]):
        """The base config of ``InnerAttention``."""


class ScaledDotProductAttention(InnerAttention):
    """
    A scaled dot-product attention kernel.

    Note:
        ``dropout_p`` is passed directly to
        :func:`torch.nn.functional.scaled_dot_product_attention`, which applies
        dropout whenever ``dropout_p > 0`` regardless of the module's training
        mode. Set ``dropout_p=0.0`` during evaluation when dropout should be
        disabled.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(InnerAttention.Config["ScaledDotProductAttention"]):
        """
        The config of ``ScaledDotProductAttention``.

        Attributes:
            is_causal: Whether to apply a causal attention mask.
            dropout_p: Dropout probability applied to attention weights.
            scale: Optional scaling factor for attention scores. Defaults to
                ``1 / sqrt(head_dim)`` when ``None``.

        Raises:
            ValueError: If ``dropout_p`` is not in ``[0, 1]`` or ``scale`` is
                not positive when provided.

        """

        is_causal: bool = False
        dropout_p: float = 0.0
        scale: float | None = None

        def __post_init__(self: Self) -> None:
            """Validate the config values."""
            if not (0.0 <= self.dropout_p <= 1.0):
                raise ValueError(f"dropout_p must be between 0 and 1, but got {self.dropout_p}.")

            if self.scale is not None and self.scale <= 0:
                raise ValueError(f"scale must be > 0 when provided, but got {self.scale}.")

    def __init__(self: Self, config: ScaledDotProductAttention.Config) -> None:
        """
        Initialize the scaled dot-product attention kernel from its config.

        Args:
            config: The config of ``ScaledDotProductAttention``.

        """
        super().__init__()
        self.is_causal = config.is_causal
        self.dropout_p = config.dropout_p
        self.scale = config.scale

    def forward(
        self: Self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute scaled dot-product attention in TND layout.

        Grouped-query attention is enabled automatically when the query and
        key head counts differ.

        Args:
            query: Query tensor of shape ``(..., L, Hq, D)``.
            key: Key tensor of shape ``(..., S, Hkv, D)``.
            value: Value tensor of shape ``(..., S, Hkv, Dv)``.
            attn_mask: Optional attention mask broadcastable to the attention
                scores.

        Returns:
            The attention output tensor of shape ``(..., L, Hq, Dv)``.

        Raises:
            ValueError: If any of the following holds:
                - any input tensor has fewer than 3 dimensions;
                - key and value have different sequence lengths or head counts;
                - query and key have different head dimensions;
                - query head count is not divisible by key head count.

        """
        for name, tensor in (("query", query), ("key", key), ("value", value)):
            if tensor.ndim < 3:
                raise ValueError(
                    f"{name} must have at least 3 dimensions (..., T, H, D), but got shape {tuple(tensor.shape)}."
                )

        if key.size(-3) != value.size(-3):
            raise ValueError(
                f"key and value must have the same sequence length, but got {key.size(-3)} and {value.size(-3)}."
            )
        if key.size(-2) != value.size(-2):
            raise ValueError(
                f"key and value must have the same number of heads, but got {key.size(-2)} and {value.size(-2)}."
            )
        if query.size(-1) != key.size(-1):
            raise ValueError(
                f"query and key must have the same head dimension, but got {query.size(-1)} and {key.size(-1)}."
            )
        if query.size(-2) % key.size(-2) != 0:
            raise ValueError(
                f"query head count ({query.size(-2)}) must be divisible by key head count ({key.size(-2)})."
            )

        enable_gqa = query.size(-2) != key.size(-2)
        query = query.transpose(-3, -2)
        key = key.transpose(-3, -2)
        value = value.transpose(-3, -2)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p,
            is_causal=self.is_causal,
            scale=self.scale,
            enable_gqa=enable_gqa,
        )
        return output.transpose(-3, -2)

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return f"is_causal={self.is_causal}, dropout_p={self.dropout_p}, scale={self.scale}"


class Attention(Module, abc.ABC):
    """The base class for attention modules."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: Attention = Attention](Module.Config[OwnerType]):
        """The base config of ``Attention``."""


class FullAttention(Attention):
    """A full self-attention module with Q/K/V/O projections and optional position embeddings."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Attention.Config["FullAttention"]):
        """
        The config of ``FullAttention``.

        Attributes:
            in_features: Size of each input sample.
            out_features: Size of each output sample. Defaults to
                ``in_features``.
            num_query_heads: Number of query heads.
            num_key_value_heads: Number of key and value heads. Defaults to
                ``num_query_heads``.
            query_head_features: Head size for queries and keys.
            value_head_features: Head size for values. Defaults to
                ``query_head_features``.
            bias: Whether the projections learn additive biases. Defaults to
                ``True``.
            device: The device of the parameters. Defaults to ``None``.
            dtype: The dtype of the parameters. Defaults to ``None``.
            query_rope: Optional position embedding config for queries.
            key_rope: Optional position embedding config for keys. Defaults to
                ``query_rope``.
            inner_attention: The inner attention kernel config.

        Raises:
            ValueError: If any of the following holds:
                - any dimension or head count is not positive;
                - ``num_query_heads`` is not divisible by ``num_key_value_heads``.

        """

        in_features: int
        out_features: int = cast(int, None)  # Must be normalized in __post_init__.
        num_query_heads: int
        num_key_value_heads: int = cast(int, None)  # Must be normalized in __post_init__.
        query_head_features: int
        value_head_features: int = cast(int, None)  # Must be normalized in __post_init__.
        bias: bool = True
        device: Device = None
        dtype: DType = None
        query_rope: PositionEmbedding.Config | None = None
        key_rope: PositionEmbedding.Config | None = None
        inner_attention: InnerAttention.Config = field(default_factory=ScaledDotProductAttention.Config)

        def __post_init__(self: Self) -> None:
            """Resolve optional config values, defaults, and validate dimensions."""
            if self.out_features is None:
                object.__setattr__(self, "out_features", self.in_features)
            if self.num_key_value_heads is None:
                object.__setattr__(self, "num_key_value_heads", self.num_query_heads)
            if self.value_head_features is None:
                object.__setattr__(self, "value_head_features", self.query_head_features)
            if self.key_rope is None:
                object.__setattr__(self, "key_rope", self.query_rope)

            if self.in_features <= 0:
                raise ValueError(f"in_features must be > 0, but got {self.in_features}.")
            if self.out_features <= 0:
                raise ValueError(f"out_features must be > 0, but got {self.out_features}.")
            if self.num_query_heads <= 0:
                raise ValueError(f"num_query_heads must be > 0, but got {self.num_query_heads}.")
            if self.num_key_value_heads <= 0:
                raise ValueError(f"num_key_value_heads must be > 0, but got {self.num_key_value_heads}.")
            if self.query_head_features <= 0:
                raise ValueError(f"query_head_features must be > 0, but got {self.query_head_features}.")
            if self.value_head_features <= 0:
                raise ValueError(f"value_head_features must be > 0, but got {self.value_head_features}.")
            if self.num_query_heads % self.num_key_value_heads != 0:
                raise ValueError(
                    f"num_query_heads ({self.num_query_heads}) must be divisible by "
                    f"num_key_value_heads ({self.num_key_value_heads})."
                )

    def __init__(self: Self, config: FullAttention.Config) -> None:
        """
        Initialize the attention module from its config.

        Args:
            config: The config of ``FullAttention``.

        """
        super().__init__()
        self.in_features = config.in_features
        self.out_features = config.out_features
        self.num_query_heads = config.num_query_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.query_head_features = config.query_head_features
        self.value_head_features = config.value_head_features

        factory_kwargs = {"device": config.device, "dtype": config.dtype, "bias": config.bias}
        self.query_proj = Linear.Config(
            in_features=self.in_features,
            out_features=config.num_query_heads * config.query_head_features,
            **factory_kwargs,
        ).build()
        self.key_proj = Linear.Config(
            in_features=self.in_features,
            out_features=self.num_key_value_heads * self.query_head_features,
            **factory_kwargs,
        ).build()
        self.value_proj = Linear.Config(
            in_features=self.in_features,
            out_features=self.num_key_value_heads * self.value_head_features,
            **factory_kwargs,
        ).build()
        self.output_proj = Linear.Config(
            in_features=self.num_query_heads * self.value_head_features,
            out_features=self.out_features,
            **factory_kwargs,
        ).build()
        self.query_rope = None if config.query_rope is None else config.query_rope.build()
        self.key_rope = None if config.key_rope is None else config.key_rope.build()
        self.inner_attention = config.inner_attention.build()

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
            input: The input tensor of shape ``(..., T, in_features)``.
            positions: Optional position indices passed to position embeddings.
            attention_mask: Optional attention mask passed to the inner kernel.

        Returns:
            The output tensor of shape ``(..., T, out_features)``.

        Raises:
            ValueError: If any of the following holds:
                - ``input`` has fewer than 2 dimensions;
                - the last dimension of ``input`` is not ``in_features``;
                - ``positions`` is provided without a configured position
                  embedding.

        """
        if input.ndim < 2:
            raise ValueError(
                f"input must have at least 2 dimensions (..., T, in_features), but got shape {tuple(input.shape)}."
            )
        if input.size(-1) != self.in_features:
            raise ValueError(f"input last dimension ({input.size(-1)}) must equal in_features ({self.in_features}).")
        if positions is not None and self.query_rope is None and self.key_rope is None:
            raise ValueError("positions cannot be provided when no position embedding is configured.")

        query = self.query_proj(input).unflatten(-1, (self.num_query_heads, self.query_head_features))
        key = self.key_proj(input).unflatten(-1, (self.num_key_value_heads, self.query_head_features))
        value = self.value_proj(input).unflatten(-1, (self.num_key_value_heads, self.value_head_features))

        if self.query_rope is not None:
            query = self.query_rope(query, positions=positions)

        if self.key_rope is not None:
            key = self.key_rope(key, positions=positions)

        output = self.inner_attention(query, key, value, attn_mask=attention_mask)
        output = self.output_proj(output.flatten(-2))

        return output

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"num_query_heads={self.num_query_heads}, num_key_value_heads={self.num_key_value_heads}, "
            f"query_head_features={self.query_head_features}, value_head_features={self.value_head_features}, "
            f"bias={self.query_proj.bias is not None}"
        )
