# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable activation modules."""

from dataclasses import dataclass
from typing import Self

import torch
import torch.nn.functional as F
from torch.types import Device

from mokit.core.configurable import Configurable
from mokit.nn.modules.module import Module
from mokit.types import DType


class SiLU(torch.nn.SiLU, Module):
    """A configurable version of ``torch.nn.SiLU``."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["SiLU"]):
        """
        The config of ``SiLU``.

        Attributes:
            inplace: Whether to apply the activation in place. Defaults to ``False``.

        """

        inplace: bool = False

    def __init__(self: Self, config: SiLU.Config) -> None:
        """
        Initialize the SiLU activation from its config.

        Args:
            config: The config of ``SiLU``.

        """
        super().__init__(inplace=config.inplace)


class PReLU(torch.nn.PReLU, Module):
    """A configurable version of ``torch.nn.PReLU``."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["PReLU"]):
        """
        The config of ``PReLU``.

        Attributes:
            num_parameters: Number of learnable parameters. Defaults to ``1``.
            init: Initial value of the parameters. Defaults to ``0.25``.
            device: The device of the parameters. Defaults to ``None``.
            dtype: The dtype of the parameters. Defaults to ``None``.

        """

        num_parameters: int = 1
        init: float = 0.25
        device: Device = None
        dtype: DType = None

    def __init__(self: Self, config: PReLU.Config) -> None:
        """
        Initialize the PReLU activation from its config.

        Args:
            config: The config of ``PReLU``.

        """
        super().__init__(
            num_parameters=config.num_parameters,
            init=config.init,
            device=config.device,
            dtype=config.dtype,
        )


class Softmax(torch.nn.Softmax, Module):
    """
    A configurable softmax activation.

    It matches ``torch.nn.Softmax`` and additionally casts the input to the
    configured ``dtype`` before the operation if ``self.dtype`` is set.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["Softmax"]):
        """
        The config of ``Softmax``.

        Attributes:
            dim: The dimension along which the softmax is computed.
            dtype: The dtype of the input and output. Defaults to ``None``, which
                keeps the input dtype.

        """

        dim: int
        dtype: DType = None

    def __init__(self: Self, config: Softmax.Config) -> None:
        """
        Initialize the softmax activation from its config.

        Args:
            config: The config of ``Softmax``.

        """
        super().__init__(config.dim)
        self.dtype = config.dtype

    def forward(self: Self, input: torch.Tensor) -> torch.Tensor:
        """
        Apply a softmax over the configured dimension.

        Args:
            input: The input tensor.

        Returns:
            The softmax scores in the configured dtype, or in the input dtype
            when the configured dtype is ``None``.

        """
        return F.softmax(input, dim=self.dim, dtype=self.dtype)

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return f"dim={self.dim}, dtype={self.dtype}"
