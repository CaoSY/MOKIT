# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable token embedding modules."""

from dataclasses import dataclass
from typing import Self

import torch
from torch.types import Device

from mokit.nn.modules.module import Module
from mokit.types import DType


class Embedding(torch.nn.Embedding, Module):
    r"""
    A configurable version of ``torch.nn.Embedding``.

    Args:
        config: The config of ``Embedding``.

    Shape:
        - Input: ``(...,)`` integer token IDs.
        - Output: ``(..., embedding_features)``.

    Attributes:
        weight: The learnable embedding table of shape
            :math:`(\text{num\_embeddings}, \text{embedding\_features})`.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Module.Config["Embedding"]):
        """
        The config of ``Embedding``.

        Attributes:
            num_embeddings: Size of the embedding vocabulary.
            embedding_features: Size of each embedding vector.
            padding_idx: Optional index whose embedding and gradient are
                ignored. Defaults to ``None``.
            max_norm: Optional maximum norm for embeddings. Defaults to
                ``None``.
            norm_type: Exponent used for the :math:`p`-norm when ``max_norm``
                is set. Defaults to ``2.0``.
            scale_grad_by_freq: Whether to scale gradients by the inverse
                frequency of token IDs in the batch. Defaults to ``False``.
            sparse: Whether to return a sparse gradient with respect to
                ``weight``. Defaults to ``False``.
            freeze: Whether to freeze the embedding weight by disabling
                gradients. Defaults to ``False``.
            dtype: The dtype of the parameters. Defaults to ``None``.
            device: The device of the parameters. Defaults to ``None``.

        """

        num_embeddings: int
        embedding_features: int
        padding_idx: int | None = None
        max_norm: float | None = None
        norm_type: float = 2.0
        scale_grad_by_freq: bool = False
        sparse: bool = False
        freeze: bool = False
        dtype: DType = None
        device: Device = None

    def __init__(self: Self, config: Embedding.Config, *, weight: torch.Tensor | None = None) -> None:
        """
        Initialize the embedding from its config.

        Args:
            config: The config of ``Embedding``.
            weight: Optional initial weight tensor of shape
                ``(num_embeddings, embedding_features)``. When provided, Torch
                uses its storage directly without reinitialization, and the
                tensor's device and dtype are used unless the corresponding
                config fields are set, in which case they must match. Defaults
                to ``None``.

        Raises:
            ValueError: If ``weight`` has a device or dtype that conflicts
                with an explicitly configured ``device`` or ``dtype``.

        """
        if weight is not None:
            if config.device is not None:
                configured_device = torch.device(config.device)
                # An unindexed configured device such as "cuda" matches a
                # concrete device such as "cuda:0" when their types agree.
                if configured_device != weight.device and not (
                    configured_device.index is None and configured_device.type == weight.device.type
                ):
                    raise ValueError(f"weight device ({weight.device}) must match config.device ({config.device}).")
            if config.dtype is not None and weight.dtype != config.dtype:
                raise ValueError(f"weight dtype ({weight.dtype}) must match config.dtype ({config.dtype}).")

        super().__init__(
            config.num_embeddings,
            config.embedding_features,
            padding_idx=config.padding_idx,
            max_norm=config.max_norm,
            norm_type=config.norm_type,
            scale_grad_by_freq=config.scale_grad_by_freq,
            sparse=config.sparse,
            _weight=weight,
            _freeze=config.freeze,
            device=config.device,
            dtype=config.dtype,
        )

    @classmethod
    def from_pretrained(  # pyrefly: ignore[bad-override]
        cls: type[Self],
        embeddings: torch.Tensor,
        config: Embedding.Config,
    ) -> Self:
        """
        Construct an embedding from an existing weight tensor and config.

        Args:
            cls: The class to construct.
            embeddings: Initial embedding weight tensor of shape
                ``(num_embeddings, embedding_features)``.
            config: The config of ``Embedding``.

        Returns:
            An embedding whose weight shares storage with ``embeddings``.

        """
        return cls(config, weight=embeddings)
