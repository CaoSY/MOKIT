# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable normalization modules."""

from dataclasses import dataclass
from typing import Self

import torch
from torch.types import Device

from mokit.core.configurable import Configurable
from mokit.nn.modules.module import Module
from mokit.types import DType


class RMSNorm(torch.nn.RMSNorm, Module):
    r"""
    A configurable root mean square layer normalization.

    It matches ``torch.nn.RMSNorm`` and normalizes over the trailing
    ``normalized_shape`` dimensions without subtracting the mean from the
    input.

    Args:
        config: The config of ``RMSNorm``.

    Shape:
        - Input: :math:`(N, *)`, where the trailing dimensions match
          ``normalized_shape``.
        - Output: Same shape as the input.

    Attributes:
        weight: The learnable per-element scale of shape
            ``normalized_shape``, initialized to ones, or ``None`` when
            ``elementwise_affine`` is ``False``.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["RMSNorm"]):
        """
        The config of ``RMSNorm``.

        Attributes:
            normalized_shape: Shape of the trailing dimensions to normalize.
            eps: Value added to the mean square for numerical stability.
                Defaults to ``None``, which uses the machine epsilon of the
                computation type.
            elementwise_affine: Whether to learn a per-element scale.
                Defaults to ``True``.
            device: The device of the parameters. Defaults to ``None``.
            dtype: The dtype of the parameters. Defaults to ``None``.

        """

        normalized_shape: int | list[int] | torch.Size
        eps: float | None = None
        elementwise_affine: bool = True
        device: Device = None
        dtype: DType = None

    def __init__(self: Self, config: RMSNorm.Config) -> None:
        """
        Initialize the RMS normalization layer from its config.

        Args:
            config: The config of ``RMSNorm``.

        """
        super().__init__(
            normalized_shape=config.normalized_shape,
            eps=config.eps,
            elementwise_affine=config.elementwise_affine,
            device=config.device,
            dtype=config.dtype,
        )
