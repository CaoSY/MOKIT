# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable loss modules."""

from dataclasses import dataclass
from typing import Literal, Self

import torch
import torch.nn.functional as F

from mokit.nn.modules.module import Module


class MSELoss(torch.nn.MSELoss, Module):
    r"""
    A configurable mean squared error loss.

    This module wraps :class:`torch.nn.MSELoss` and forwards to
    :func:`torch.nn.functional.mse_loss`, additionally supporting the
    functional call-time ``weight`` argument. Shape handling, broadcasting,
    weighting semantics, and error behavior follow the functional.

    Args:
        config: The config of ``MSELoss``.

    Shape:
        - Input: ``(*)``, any shape.
        - Target: ``(*)``, broadcastable to ``input`` and normally the same
          shape as ``input``.
        - Weight, when provided: same shape as ``input``.
        - Output: the broadcast shape when ``reduction`` is ``"none"``;
          otherwise a scalar tensor.

    Attributes:
        reduction: Reduction applied to the element-wise losses.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Module.Config["MSELoss"]):
        """
        The config of ``MSELoss``.

        Attributes:
            reduction: Reduction applied to the element-wise losses. One of
                ``"none"``, ``"mean"``, or ``"sum"``. Defaults to ``"mean"``.

        Raises:
            ValueError: If ``reduction`` is not one of ``"none"``, ``"mean"``,
                or ``"sum"``.

        """

        reduction: Literal["none", "mean", "sum"] = "mean"

        def __post_init__(self: Self) -> None:
            """Validate the config values."""
            if self.reduction not in ("none", "mean", "sum"):
                raise ValueError(f"reduction must be one of ('none', 'mean', 'sum'), but got {self.reduction!r}.")

    def __init__(self: Self, config: MSELoss.Config) -> None:
        """
        Initialize the MSE loss module from its config.

        Args:
            config: The config of ``MSELoss``.

        """
        super().__init__(reduction=config.reduction)

    def forward(
        self: Self,
        input: torch.Tensor,
        target: torch.Tensor,
        *,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute the mean squared error loss.

        Args:
            input: The predicted tensor.
            target: The target tensor.
            weight: Optional element-wise weights with the same shape as
                ``input``. When provided and ``self.reduction`` is ``"mean"``,
                the weighted sum is divided by the sum of weights.

        Returns:
            The computed loss tensor, with the broadcast shape when
            ``self.reduction`` is ``"none"`` and a scalar otherwise.

        """
        return F.mse_loss(input, target, reduction=self.reduction, weight=weight)
