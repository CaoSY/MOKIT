# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable position embeddings."""

import abc
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Self

import torch
from torch.types import Device

from mokit.nn.modules.module import Module
from mokit.types import DType


class PositionEmbedding(Module, abc.ABC):
    """The base class for position embeddings."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: PositionEmbedding = PositionEmbedding](Module.Config[OwnerType]):
        """The base config of ``PositionEmbedding``."""


class RotaryPositionEmbedding(PositionEmbedding):
    r"""
    Apply rotary position embeddings to one or more tensors.

    Inputs use the trailing TND layout ``(..., T, N, D)``, where ``T`` is the
    token dimension, ``N`` is the number of heads, and ``D`` equals
    ``rotary_dim``. Leading batch dimensions are allowed and broadcast with the
    cached cosine and sine tables. The last dimension is rotated in pairs:
    adjacent pairs when ``interleaved`` is ``True``, and the leading and
    trailing halves when it is ``False``.

    The cache covers positions ``0`` through ``max_context_length - 1``. It is
    not saved in checkpoints.

    Args:
        config: The config of ``RotaryPositionEmbedding``.

    Shape:
        - Input: ``(..., T, N, D)``, where ``D = rotary_dim``.
        - Output: Same shape as the input.
        - Positions, when provided: a suffix of the input's leading dimensions,
          for example ``(T,)`` or ``(..., T)``.

    Attributes:
        base: Base of the geometric progression used to compute the
            per-pair angular frequencies.
        rotary_dim: Number of trailing channels rotated by this module.
        interleaved: Whether adjacent channel pairs are rotated.
        cos_sin_theta: Non-persistent cache of shape
            ``(max_context_length, 1, rotary_dim)``. The first half of the last
            dimension contains cosine values and the second half sine values.

    Note:
        TODO: share ``cos_sin_theta`` across layers with equal configs at the
        model level to avoid duplicating the cache at long contexts.

    References:
        - https://arxiv.org/pdf/2104.09864
        - https://kexue.fm/archives/8265
        - https://blog.eleuther.ai/rotary-embeddings/

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: RotaryPositionEmbedding = RotaryPositionEmbedding](PositionEmbedding.Config[OwnerType]):
        """
        The config of ``RotaryPositionEmbedding``.

        Attributes:
            base: Base of the geometric progression used to compute the
                per-pair angular frequencies.
            rotary_dim: Number of trailing channels to rotate. Must be positive
                and even.
            max_context_length: Number of positions in the cached tables. Must
                be positive.
            interleaved: Whether adjacent channel pairs are rotated. If
                ``False``, the first and second halves are rotated. Defaults to
                ``True``.
            cache_dtype: Dtype of the cached cosine and sine tables. Defaults to
                the default dtype at config creation.
            cache_build_dtype: Dtype used to build the angles and tables before
                casting to ``cache_dtype``. Defaults to ``None``, which uses the
                default floating dtype.
            device: The device of the cached tables. Defaults to ``None``.

        Raises:
            ValueError: If any of the following holds:
                - ``rotary_dim`` is not positive;
                - ``rotary_dim`` is not even;
                - ``base`` is not positive;
                - ``max_context_length`` is not positive.

        """

        base: float
        rotary_dim: int
        max_context_length: int
        interleaved: bool = True
        cache_dtype: torch.dtype = field(default_factory=torch.get_default_dtype)
        cache_build_dtype: DType = None
        device: Device = None

        def __post_init__(self: Self) -> None:
            """Validate the config values."""
            if self.rotary_dim <= 0:
                raise ValueError(f"rotary_dim must be > 0, but got {self.rotary_dim}.")

            if self.rotary_dim % 2 != 0:
                raise ValueError(f"rotary_dim must be even, but got {self.rotary_dim}.")

            if self.base <= 0:
                raise ValueError(f"base must be > 0, but got {self.base}.")

            if self.max_context_length <= 0:
                raise ValueError(f"max_context_length must be > 0, but got {self.max_context_length}.")

    def __init__(self: Self, config: RotaryPositionEmbedding.Config) -> None:
        """
        Initialize the rotary position embedding from its config.

        Args:
            config: The config of ``RotaryPositionEmbedding``.

        """
        super().__init__()
        self.base = config.base
        self.rotary_dim = config.rotary_dim
        self.interleaved = config.interleaved

        half_rotary_dim = config.rotary_dim // 2
        exponent = -torch.arange(half_rotary_dim, device=config.device).to(config.cache_build_dtype) / half_rotary_dim
        freq = torch.pow(config.base, exponent)
        indices = torch.arange(config.max_context_length, device=config.device).unsqueeze(-1)
        theta = indices * freq
        theta = theta.unsqueeze(1)
        cos_theta = torch.cos(theta).to(config.cache_dtype)
        sin_theta = torch.sin(theta).to(config.cache_dtype)
        self.register_buffer(
            "cos_sin_theta",
            torch.cat((cos_theta, sin_theta), dim=-1),
            persistent=False,
        )

    def _get_cached_cos_sin(
        self: Self,
        positions: int | torch.SymInt | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the cosine and sine tables for the requested positions.

        Args:
            positions: Number of leading rows to use, or a tensor of position
                indices into the cache.

        Returns:
            The cosine and sine tables, broadcastable to the inputs' leading
            dimensions.

        Raises:
            TypeError: If ``positions`` is not an int, ``torch.SymInt``, or
                ``torch.Tensor``.

        """
        if isinstance(positions, (int, torch.SymInt)):
            cached = self.cos_sin_theta[:positions, ...]
        elif isinstance(positions, torch.Tensor):
            cached = self.cos_sin_theta[positions, ...]
        else:
            raise TypeError(
                f"positions must be int, torch.SymInt, or torch.Tensor, but got {type(positions).__name__}."
            )

        cos_theta, sin_theta = torch.tensor_split(cached, 2, dim=-1)
        return cos_theta, sin_theta

    def _rotate(
        self: Self,
        first: torch.Tensor,
        second: torch.Tensor,
        cos_theta: torch.Tensor,
        sin_theta: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Rotate two channel groups using the cosine and sine tables.

        Args:
            first: The first group of channels.
            second: The second group of channels.
            cos_theta: Cosine table broadcastable to ``first`` and ``second``.
            sin_theta: Sine table broadcastable to ``first`` and ``second``.
            dtype: Output dtype.

        Returns:
            The rotated first and second channel groups in ``dtype``.

        """
        rotated_first = first * cos_theta - second * sin_theta
        rotated_second = first * sin_theta + second * cos_theta
        return rotated_first.to(dtype), rotated_second.to(dtype)

    def forward(
        self: Self,
        input: torch.Tensor,
        *rest_input: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor | Sequence[torch.Tensor]:
        """
        Apply rotary position embeddings to the input tensors.

        Args:
            input: The first input tensor with trailing TND shape
                ``(..., T, N, D)``, where ``D = rotary_dim``.
            *rest_input: Additional input tensors to rotate with the same
                positions and cache. They must share the last dimension and
                token sequence length with ``input``. Head counts may differ, and
                leading batch dimensions may differ when positions are shared or
                ``None``.
            positions: Optional position indices. If ``None``, positions
                ``0 .. T - 1`` are used. Otherwise ``positions`` must match a
                suffix of each input's dimensions before ``N`` and ``D``, for
                example ``(T,)`` or ``(..., T)``.

        Returns:
            The rotated ``input`` when no additional inputs are provided, or a
            sequence of rotated tensors in input order.

        Raises:
            ValueError: If any of the following holds:
                - an input's last dimension is not ``rotary_dim``;
                - inputs do not share a token sequence length when ``positions`` is
                  ``None``;
                - ``positions`` is zero-dimensional or does not match the
                  inputs' leading dimensions.

        """
        all_input = (input, *rest_input)
        if any(tensor.size(-1) != self.rotary_dim for tensor in all_input):
            shapes = [tuple(tensor.shape) for tensor in all_input]
            raise ValueError(
                f"all inputs must have last dimension equal to rotary_dim ({self.rotary_dim}), but got shapes {shapes}."
            )

        if positions is None:
            if any(input.size(-3) != rest.size(-3) for rest in rest_input):
                shapes = [tuple(tensor.shape) for tensor in all_input]
                raise ValueError(f"all inputs must have the same sequence length, but got shapes {shapes}.")
            cos_theta, sin_theta = self._get_cached_cos_sin(input.size(-3))
        elif positions.dim() > 0:
            positions_ndim_shifted = positions.dim() + 2
            if any(
                positions_ndim_shifted > tensor.dim() or positions.shape != tensor.shape[-positions_ndim_shifted:-2]
                for tensor in all_input
            ):
                shapes = [tuple(tensor.shape) for tensor in all_input]
                raise ValueError(
                    f"positions shape {tuple(positions.shape)} must match the trailing "
                    f"non-head dimensions of all inputs, but got shapes {shapes}."
                )

            cos_theta, sin_theta = self._get_cached_cos_sin(positions)
        else:
            raise ValueError(f"positions must have at least one dimension, but got shape {tuple(positions.shape)}.")

        rotated_input = []
        if self.interleaved:
            for tensor in all_input:
                input_even, input_odd = tensor[..., 0::2], tensor[..., 1::2]
                rotated_even, rotated_odd = self._rotate(input_even, input_odd, cos_theta, sin_theta, tensor.dtype)
                rotated_tensor = torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)
                rotated_input.append(rotated_tensor)
        else:
            for tensor in all_input:
                input_leading, input_trailing = tensor.tensor_split(2, dim=-1)
                rotated_leading, rotated_trailing = self._rotate(
                    input_leading, input_trailing, cos_theta, sin_theta, tensor.dtype
                )
                rotated_tensor = torch.cat((rotated_leading, rotated_trailing), dim=-1)
                rotated_input.append(rotated_tensor)

        return rotated_input[0] if len(rotated_input) == 1 else rotated_input

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"base={self.base}, rotary_dim={self.rotary_dim}, "
            f"max_context_length={self.cos_sin_theta.size(0)}, interleaved={self.interleaved}"
        )


class PartialRotaryPositionEmbedding(RotaryPositionEmbedding):
    r"""
    Apply rotary position embeddings to a leading or trailing slice.

    The inputs use the trailing TND layout ``(..., T, N, D)``, where ``D`` must
    be larger than or equal to ``rotary_dim``. Only the configured leading or
    trailing ``rotary_dim`` channels are rotated; the remaining channels are
    passed through unchanged. The cache and cache configuration are inherited
    from ``RotaryPositionEmbedding``.

    Args:
        config: The config of ``PartialRotaryPositionEmbedding``.

    Shape:
        - Input: ``(..., T, N, D)``, where ``D >= rotary_dim``.
        - Output: Same shape as the input.
        - Positions: Same as ``RotaryPositionEmbedding``.

    Attributes:
        rotary_part: Whether the leading or trailing channels are rotated.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(RotaryPositionEmbedding.Config["PartialRotaryPositionEmbedding"]):
        """
        The config of ``PartialRotaryPositionEmbedding``.

        Attributes:
            rotary_part: Which end of the last dimension is rotated, either
                ``"leading"`` or ``"trailing"``.

        Raises:
            ValueError: If any inherited config value is invalid or
                ``rotary_part`` is not ``"leading"`` or ``"trailing"``.

        """

        rotary_part: Literal["leading", "trailing"]

        def __post_init__(self: Self) -> None:
            """Validate the config values."""
            super().__post_init__()

            if self.rotary_part not in ("leading", "trailing"):
                raise ValueError(f"rotary_part must be 'leading' or 'trailing', but got {self.rotary_part!r}.")

    def __init__(self: Self, config: PartialRotaryPositionEmbedding.Config) -> None:
        """
        Initialize the partial rotary position embedding from its config.

        Args:
            config: The config of ``PartialRotaryPositionEmbedding``.

        """
        super().__init__(config)
        self.rotary_part = config.rotary_part

    def forward(
        self: Self,
        input: torch.Tensor,
        *rest_input: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor | Sequence[torch.Tensor]:
        """
        Rotate the leading or trailing slice of each input tensor.

        Args:
            input: The first input tensor with trailing TND shape
                ``(..., T, N, D)``, where ``D >= rotary_dim``.
            *rest_input: Additional input tensors to rotate with the same
                positions and cache. They must share the token sequence length
                with ``input``; their last dimensions may differ but each must
                be at least ``rotary_dim``.
            positions: Optional position indices. If ``None``, positions
                ``0 .. T - 1`` are used. Otherwise ``positions`` must match a
                suffix of each input's dimensions before ``N`` and ``D``.

        Returns:
            The partially rotated ``input`` when no additional inputs are
            provided, or a sequence of rotated tensors in input order.

        Raises:
            ValueError: If any input's last dimension is smaller than
                ``rotary_dim``, or if validation in
                ``RotaryPositionEmbedding.forward`` fails.

        """
        all_input = (input, *rest_input)
        if any(tensor.size(-1) < self.rotary_dim for tensor in all_input):
            shapes = [tuple(tensor.shape) for tensor in all_input]
            raise ValueError(
                f"all inputs must have last dimension >= rotary_dim ({self.rotary_dim}), but got shapes {shapes}."
            )

        split_indices = [self.rotary_dim] if self.rotary_part == "leading" else [-self.rotary_dim]

        leading_parts = []
        trailing_parts = []
        for tensor in all_input:
            leading, trailing = torch.tensor_split(tensor, split_indices, dim=-1)
            leading_parts.append(leading)
            trailing_parts.append(trailing)

        if self.rotary_part == "leading":
            rotated_leading_parts = super().forward(*leading_parts, positions=positions)
            leading_parts = (
                rotated_leading_parts if isinstance(rotated_leading_parts, Sequence) else [rotated_leading_parts]
            )
        else:
            rotated_trailing_parts = super().forward(*trailing_parts, positions=positions)
            trailing_parts = (
                rotated_trailing_parts if isinstance(rotated_trailing_parts, Sequence) else [rotated_trailing_parts]
            )

        partial_rotated_input = [
            torch.cat((leading, trailing), dim=-1)
            for leading, trailing in zip(leading_parts, trailing_parts, strict=True)
        ]

        return partial_rotated_input[0] if len(partial_rotated_input) == 1 else partial_rotated_input

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return f"{super().extra_repr()}, rotary_part={self.rotary_part}"
