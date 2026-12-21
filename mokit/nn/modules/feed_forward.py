# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Feed-forward network implementations."""

import abc
from dataclasses import dataclass, field
from typing import Self

import torch
from torch.types import Device

from mokit.nn.modules.activation import SiLU
from mokit.nn.modules.linear import GroupedLinear, Linear
from mokit.nn.modules.module import Module
from mokit.nn.modules.token_routing import TokenDispatcher, TopKTokenRouter
from mokit.types import DType


class FeedForward(Module, abc.ABC):
    """The base class for feed-forward networks."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: FeedForward = FeedForward](Module.Config[OwnerType]):
        """
        The base config of ``FeedForward``.

        Attributes:
            in_features: Size of each input sample.
            hidden_features: Size of the hidden projection.
            out_features: Size of each output sample.
            activation: The activation module applied between the projections.
                Defaults to ``SiLU.Config``.
            bias: Whether the projections learn additive biases. Defaults to
                ``True``.
            device: The device of the parameters. Defaults to ``None``.
            dtype: The dtype of the parameters. Defaults to ``None``.
            out_dtype: The dtype of the output. Defaults to ``None``, which
                leaves the output dtype unchanged.

        """

        in_features: int
        hidden_features: int
        out_features: int
        activation: Module.Config = field(default_factory=SiLU.Config)
        bias: bool = True
        device: Device = None
        dtype: DType = None
        out_dtype: DType = None

    @property
    @abc.abstractmethod
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""

    @property
    @abc.abstractmethod
    def hidden_features(self: Self) -> int:
        """Return the size of the hidden projection."""

    @property
    @abc.abstractmethod
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""

    @property
    @abc.abstractmethod
    def bias(self: Self) -> bool:
        """Return whether the projections learn additive biases."""


class DenseFeedForward(FeedForward, abc.ABC):
    """The base class for dense feed-forward networks."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: DenseFeedForward = DenseFeedForward](FeedForward.Config[OwnerType]):
        """
        The base config of ``DenseFeedForward``.

        It inherits the projection dimensions, activation, bias, device, dtype,
        and output dtype from ``FeedForward.Config``.

        """

    down_proj: Linear

    @property
    def bias(self: Self) -> bool:
        """Return whether the projections learn additive biases."""
        return self.down_proj.bias is not None

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"in_features={self.in_features}, hidden_features={self.hidden_features}, "
            f"out_features={self.out_features}, bias={self.bias}"
        )


class PlainDenseFeedForward(DenseFeedForward):
    r"""
    A dense feed-forward network with an activation between two linear projections.

    This module computes
    :math:`y = W_\text{down} \phi(W_\text{up} x + b_\text{up}) + b_\text{down}`,
    where :math:`\phi` is the activation.

    Args:
        config: The config of ``PlainDenseFeedForward``.

    Shape:
        - Input: :math:`(*, H_\text{in})`, where :math:`H_\text{in} =
          \text{in\_features}`.
        - Output: :math:`(*, H_\text{out})`, where all dimensions except the
          last match the input and :math:`H_\text{out} =
          \text{out\_features}`.

    Attributes:
        up_proj: The projection from the input width to the hidden width.
            Its weight is initialized from
            :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = 1 / \text{in\_features}`, and its bias, when present,
            is initialized in the same range.
        activation: The activation module applied between the projections.
        down_proj: The projection from the hidden width to the output width.
            Its weight is initialized from
            :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = 1 / \text{hidden\_features}`, and its bias, when
            present, is initialized in the same range.

    Examples::

        >>> m = PlainDenseFeedForward.Config(
        ...     in_features=20,
        ...     hidden_features=64,
        ...     out_features=30,
        ... ).build()
        >>> input = torch.randn(8, 20)
        >>> output = m(input)
        >>> print(output.size())
        torch.Size([8, 30])

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(DenseFeedForward.Config["PlainDenseFeedForward"]):
        """
        The config of ``PlainDenseFeedForward``.

        It inherits the projection dimensions, activation, bias, device, dtype,
        and output dtype from ``DenseFeedForward.Config``.

        """

    def __init__(self: Self, config: PlainDenseFeedForward.Config) -> None:
        """
        Initialize the feed-forward network from its config.

        Args:
            config: The config of this network.

        """
        super().__init__()
        self.up_proj = Linear.Config(
            in_features=config.in_features,
            out_features=config.hidden_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
        ).build()
        self.activation = config.activation.build()
        self.down_proj = Linear.Config(
            in_features=config.hidden_features,
            out_features=config.out_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
        ).build()
        self.out_dtype = config.out_dtype

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.up_proj.in_features

    @property
    def hidden_features(self: Self) -> int:
        """Return the size of the hidden projection."""
        return self.up_proj.out_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.down_proj.out_features

    def forward(self: Self, input: torch.Tensor) -> torch.Tensor:
        """
        Run the forward pass.

        Args:
            input: The input tensor of shape ``(..., in_features)``.

        Returns:
            The output tensor of shape ``(..., out_features)``, cast to
            ``out_dtype`` when provided.

        """
        output = self.down_proj(self.activation(self.up_proj(input)))
        return output.to(self.out_dtype)


class GatedFeedForward(FeedForward, abc.ABC):
    """The base class for gated feed-forward networks."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: GatedFeedForward = GatedFeedForward](FeedForward.Config[OwnerType]):
        """
        The base config of ``GatedFeedForward``.

        It inherits the projection dimensions, activation, bias, device, dtype,
        and output dtype from ``FeedForward.Config``.

        """


class GatedDenseFeedForward(DenseFeedForward, GatedFeedForward):
    r"""
    A gated dense feed-forward network with a fused gate and up projection.

    This module computes
    :math:`y = W_\text{down} (\phi(W_\text{gate} x + b_\text{gate}) \odot
    (W_\text{up} x + b_\text{up})) + b_\text{down}`,
    where :math:`\phi` is the activation. The gate and up projections are
    stored as one weight of shape :math:`(2 H_\text{hidden}, H_\text{in})`, so
    a single matrix multiplication produces both halves.

    Args:
        config: The config of ``GatedDenseFeedForward``.

    Shape:
        - Input: :math:`(*, H_\text{in})`, where :math:`H_\text{in} =
          \text{in\_features}`.
        - Output: :math:`(*, H_\text{out})`, where all dimensions except the
          last match the input and :math:`H_\text{out} =
          \text{out\_features}`.

    Attributes:
        gate_up_proj: The fused projection from the input width to twice the
            hidden width. The first half of the outputs is the gate half and
            the second half is the up half. Its weight is initialized from
            :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = 1 / \text{in\_features}`, and its bias, when present,
            is initialized in the same range.
        activation: The activation module applied to the gate half.
        down_proj: The projection from the hidden width to the output width.
            Its weight is initialized from
            :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = 1 / \text{hidden\_features}`, and its bias, when
            present, is initialized in the same range.

    Note:
        TODO: Add serialization support that concatenates ``gate_proj`` and
        ``up_proj`` into ``gate_up_proj`` when loading and splits it when
        saving.

    Examples::

        >>> m = GatedDenseFeedForward.Config(
        ...     in_features=20,
        ...     hidden_features=64,
        ...     out_features=30,
        ... ).build()
        >>> input = torch.randn(8, 20)
        >>> output = m(input)
        >>> print(output.size())
        torch.Size([8, 30])

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(
        DenseFeedForward.Config["GatedDenseFeedForward"],
        GatedFeedForward.Config["GatedDenseFeedForward"],
    ):
        """
        The config of ``GatedDenseFeedForward``.

        It inherits the projection dimensions, activation, bias, device, dtype,
        and output dtype from ``DenseFeedForward.Config`` and
        ``GatedFeedForward.Config``.

        """

    def __init__(self: Self, config: GatedDenseFeedForward.Config) -> None:
        """
        Initialize the gated feed-forward network from its config.

        Args:
            config: The config of this network.

        """
        super().__init__()
        self.gate_up_proj = Linear.Config(
            in_features=config.in_features,
            out_features=2 * config.hidden_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
        ).build()
        self.activation = config.activation.build()
        self.down_proj = Linear.Config(
            in_features=config.hidden_features,
            out_features=config.out_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
        ).build()
        self.out_dtype = config.out_dtype

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.gate_up_proj.in_features

    @property
    def hidden_features(self: Self) -> int:
        """Return the size of the hidden projection."""
        return self.down_proj.in_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.down_proj.out_features

    def forward(self: Self, input: torch.Tensor) -> torch.Tensor:
        """
        Run the forward pass.

        Args:
            input: The input tensor of shape ``(..., in_features)``.

        Returns:
            The output tensor of shape ``(..., out_features)``, cast to
            ``out_dtype`` when provided.

        """
        gate, up = self.gate_up_proj(input).tensor_split(2, dim=-1)
        output = self.down_proj(self.activation(gate) * up)
        return output.to(self.out_dtype)


class GroupedFeedForward(FeedForward, abc.ABC):
    """The base class for feed-forward networks that apply one set of weights per group."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: GroupedFeedForward = GroupedFeedForward](FeedForward.Config[OwnerType]):
        """
        The base config of ``GroupedFeedForward``.

        It inherits the projection dimensions, activation, bias, device, dtype,
        and output dtype from ``FeedForward.Config``.

        Attributes:
            num_groups: Number of groups (independent weight sets).

        """

        num_groups: int

    @property
    @abc.abstractmethod
    def num_groups(self: Self) -> int:
        """Return the number of groups."""

    down_proj: GroupedLinear

    @property
    def bias(self: Self) -> bool:
        """Return whether the projections learn additive biases."""
        return self.down_proj.bias is not None

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"num_groups={self.num_groups}, in_features={self.in_features}, "
            f"hidden_features={self.hidden_features}, out_features={self.out_features}, "
            f"bias={self.bias}"
        )


class PlainGroupedFeedForward(GroupedFeedForward):
    r"""
    A grouped feed-forward network with a separate weight per group.

    This module computes
    :math:`y_g = W_\text{down}^{(g)} \phi(W_\text{up}^{(g)} x_g + b_\text{up}^{(g)}) + b_\text{down}^{(g)}`
    for each group :math:`g`, where :math:`\phi` is the activation.

    Args:
        config: The config of ``PlainGroupedFeedForward``.

    Shape:
        - Input, 2D: :math:`(M, H_\text{in})` together with ``offs`` of shape
          :math:`(G,)`, where :math:`M` is the total number of rows and
          :math:`G = \text{num\_groups}`. Group ``g`` owns rows
          ``[offs[g - 1], offs[g])``, with the lower bound of group 0 equal to
          0.
        - Input, 3D: :math:`(G, M_g, H_\text{in})`, where every group has the
          same number of rows and ``offs`` must be ``None``.
        - Output: :math:`(M, H_\text{out})` for 2D input, or
          :math:`(G, M_g, H_\text{out})` for 3D input, where
          :math:`H_\text{in} = \text{in\_features}` and
          :math:`H_\text{out} = \text{out\_features}`.

    Attributes:
        up_proj: The ``GroupedLinear`` projection from the input width to the
            hidden width.
        activation: The activation module applied to the hidden projection.
            It does not receive ``offs``.
        down_proj: The ``GroupedLinear`` projection from the hidden width to
            the output width.

    Note:
        For 2D input, rows past ``offs[-1]`` are left uninitialized. The
        activation is applied to the entire tensor produced by ``up_proj``,
        including those tail rows, because it does not receive ``offs`` and
        therefore cannot skip them. Callers must mask or discard the tail rows.

    Warning:
        The grouped GEMM kernels used by the two projections have alignment
        and stride requirements. Since the intermediate tensor produced by
        ``up_proj`` is passed directly to ``down_proj``, choose the dimension
        sizes so that both projections satisfy those requirements, and consult
        the kernel's documentation for the exact constraints.

    Examples::

        >>> m = PlainGroupedFeedForward.Config(
        ...     num_groups=3,
        ...     in_features=20,
        ...     hidden_features=64,
        ...     out_features=30,
        ... ).build()
        >>> input = torch.randn(10, 20)
        >>> offs = torch.tensor([2, 5, 10], dtype=torch.int32)
        >>> output = m(input, offs=offs)
        >>> print(output.size())
        torch.Size([10, 30])

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(GroupedFeedForward.Config["PlainGroupedFeedForward"]):
        """
        The config of ``PlainGroupedFeedForward``.

        It inherits the group count, projection dimensions, activation, bias,
        device, dtype, and output dtype from ``GroupedFeedForward.Config``.

        """

    def __init__(self: Self, config: PlainGroupedFeedForward.Config) -> None:
        """
        Initialize the grouped feed-forward network from its config.

        Args:
            config: The config of this network.

        """
        super().__init__()
        self.up_proj = GroupedLinear.Config(
            num_groups=config.num_groups,
            in_features=config.in_features,
            out_features=config.hidden_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
            out_dtype=config.out_dtype,
        ).build()
        self.activation = config.activation.build()
        self.down_proj = GroupedLinear.Config(
            num_groups=config.num_groups,
            in_features=config.hidden_features,
            out_features=config.out_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
            out_dtype=config.out_dtype,
        ).build()

    @property
    def num_groups(self: Self) -> int:
        """Return the number of groups."""
        return self.up_proj.num_groups

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.up_proj.in_features

    @property
    def hidden_features(self: Self) -> int:
        """Return the size of the hidden projection."""
        return self.up_proj.out_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.down_proj.out_features

    def forward(
        self: Self,
        input: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the forward pass.

        Args:
            input: The input tensor. A 2D input of shape
                ``(M, in_features)`` requires ``offs``. A 3D input of shape
                ``(num_groups, M_g, in_features)`` requires ``offs`` to be
                ``None``.
            offs: Optional offsets of shape ``(num_groups,)``. Required for
                2D input and forbidden for 3D input.

        Returns:
            The output tensor of shape ``(M, out_features)`` for 2D input, or
            ``(num_groups, M_g, out_features)`` for 3D input. The output dtype
            is the configured ``out_dtype`` when provided; otherwise
            it is the dtype produced by the activation. For 2D input, rows
            past ``offs[-1]`` are left uninitialized; callers must mask or
            discard them.

        """
        hidden = self.activation(self.up_proj(input, offs=offs))
        return self.down_proj(hidden, offs=offs)


class GatedGroupedFeedForward(GroupedFeedForward, GatedFeedForward):
    r"""
    A gated grouped feed-forward network with a separate fused weight per group.

    This module computes
    :math:`y_g = W_\text{down}^{(g)} (\phi(W_\text{gate}^{(g)} x_g + b_\text{gate}^{(g)}) \odot
    (W_\text{up}^{(g)} x_g + b_\text{up}^{(g)})) + b_\text{down}^{(g)}`
    for each group :math:`g`, where :math:`\phi` is the activation. The gate
    and up projections are stored as one weight per group, so a single grouped
    matrix multiplication produces both halves.

    Args:
        config: The config of ``GatedGroupedFeedForward``.

    Shape:
        - Input, 2D: :math:`(M, H_\text{in})` together with ``offs`` of shape
          :math:`(G,)`, where :math:`M` is the total number of rows and
          :math:`G = \text{num\_groups}`. Group ``g`` owns rows
          ``[offs[g - 1], offs[g])``, with the lower bound of group 0 equal to
          0.
        - Input, 3D: :math:`(G, M_g, H_\text{in})`, where every group has the
          same number of rows and ``offs`` must be ``None``.
        - Output: :math:`(M, H_\text{out})` for 2D input, or
          :math:`(G, M_g, H_\text{out})` for 3D input, where
          :math:`H_\text{in} = \text{in\_features}` and
          :math:`H_\text{out} = \text{out\_features}`.

    Attributes:
        gate_up_proj: The fused projection from the input width to twice the
            hidden width per group. The first half of each group's outputs is
            the gate half and the second half is the up half.
        activation: The activation module applied to the gate half. It does
            not receive ``offs``.
        down_proj: The projection from the hidden width to the output width.

    Note:
        For 2D input, rows past ``offs[-1]`` are left uninitialized. The
        activation is applied to the gate half of the tensor produced by
        ``gate_up_proj``, including those tail rows, because it does not
        receive ``offs`` and therefore cannot skip them. Callers must mask or
        discard the tail rows.

    Warning:
        The grouped GEMM kernels used by the two projections have alignment
        and stride requirements. Since the intermediate tensor produced by
        ``gate_up_proj`` is passed directly to ``down_proj``, choose the
        dimension sizes so that both projections satisfy those requirements,
        and consult the kernel's documentation for the exact constraints.

    Examples::

        >>> m = GatedGroupedFeedForward.Config(
        ...     num_groups=3,
        ...     in_features=20,
        ...     hidden_features=64,
        ...     out_features=30,
        ... ).build()
        >>> input = torch.randn(10, 20)
        >>> offs = torch.tensor([2, 5, 10], dtype=torch.int32)
        >>> output = m(input, offs=offs)
        >>> print(output.size())
        torch.Size([10, 30])

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(
        GroupedFeedForward.Config["GatedGroupedFeedForward"],
        GatedFeedForward.Config["GatedGroupedFeedForward"],
    ):
        """
        The config of ``GatedGroupedFeedForward``.

        It inherits the group count, projection dimensions, activation, bias,
        device, dtype, and output dtype from ``GroupedFeedForward.Config`` and
        ``GatedFeedForward.Config``.

        """

    def __init__(self: Self, config: GatedGroupedFeedForward.Config) -> None:
        """
        Initialize the gated grouped feed-forward network from its config.

        Args:
            config: The config of this network.

        """
        super().__init__()
        self.gate_up_proj = GroupedLinear.Config(
            num_groups=config.num_groups,
            in_features=config.in_features,
            out_features=2 * config.hidden_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
            out_dtype=config.out_dtype,
        ).build()
        self.activation = config.activation.build()
        self.down_proj = GroupedLinear.Config(
            num_groups=config.num_groups,
            in_features=config.hidden_features,
            out_features=config.out_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
            out_dtype=config.out_dtype,
        ).build()

    @property
    def num_groups(self: Self) -> int:
        """Return the number of groups."""
        return self.gate_up_proj.num_groups

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.gate_up_proj.in_features

    @property
    def hidden_features(self: Self) -> int:
        """Return the size of the hidden projection."""
        return self.down_proj.in_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.down_proj.out_features

    def forward(
        self: Self,
        input: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the forward pass.

        Args:
            input: The input tensor. A 2D input of shape
                ``(M, in_features)`` requires ``offs``. A 3D input of shape
                ``(num_groups, M_g, in_features)`` requires ``offs`` to be
                ``None``.
            offs: Optional offsets of shape ``(num_groups,)``. Required for
                2D input and forbidden for 3D input.

        Returns:
            The output tensor of shape ``(M, out_features)`` for 2D input, or
            ``(num_groups, M_g, out_features)`` for 3D input. The output dtype
            is the configured ``out_dtype`` when provided; otherwise
            it is the dtype produced by the activation. For 2D input, rows
            past ``offs[-1]`` are left uninitialized; callers must mask or
            discard them.

        """
        gate, up = self.gate_up_proj(input, offs=offs).tensor_split(2, dim=-1)
        return self.down_proj(self.activation(gate) * up, offs=offs)


class DispatchedFeedForward(FeedForward, abc.ABC):
    """
    The base class for dispatched feed-forward networks.

    The dispatcher gathers routed tokens by group, the subclass projects each
    group to a hidden state, and ``down_proj`` produces the expert outputs.
    Routing scores are applied before or after ``down_proj`` depending on
    ``score_absorption``.

    Args:
        config: The config of the dispatched feed-forward network.

    Attributes:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        dispatcher: The token dispatcher.
        activation: The activation applied to the hidden projection.
        down_proj: The grouped output projection.
        score_absorption: Whether routing scores are applied before ``down_proj``.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: DispatchedFeedForward = DispatchedFeedForward](FeedForward.Config[OwnerType]):
        """
        The base config of ``DispatchedFeedForward``.

        It inherits the projection dimensions, activation, bias, device, dtype,
        and output dtype from ``FeedForward.Config``.

        Attributes:
            dispatcher: The token dispatcher config.
            score_absorption: Whether to apply routing scores before
                ``down_proj`` instead of after it. Defaults to ``False``.

        Raises:
            ValueError: If ``score_absorption`` is enabled while ``bias`` is
                enabled.

        """

        dispatcher: TokenDispatcher.Config
        score_absorption: bool = False

        def __post_init__(self: Self) -> None:
            """Validate that score absorption is compatible with the down-projection bias."""
            if self.score_absorption is True and self.bias is True:
                raise ValueError("score_absorption=True requires bias=False.")

    def __init__(self: Self, config: DispatchedFeedForward.Config) -> None:
        """
        Initialize the dispatched feed-forward network from its config.

        Args:
            config: The config of this network.

        """
        super().__init__()
        self.dispatcher = config.dispatcher.build()
        self.activation = config.activation.build()
        self.down_proj = GroupedLinear.Config(
            num_groups=config.dispatcher.num_groups,
            in_features=config.hidden_features,
            out_features=config.out_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
            out_dtype=config.out_dtype,
        ).build()
        self.score_absorption = config.score_absorption

    @abc.abstractmethod
    def _hidden_project_then_activate(
        self: Self,
        input: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Project and activate dispatched rows into the hidden state before ``down_proj``.

        Args:
            input: Dispatched rows of shape ``(*, in_features)``.
            offs: Optional grouped offsets.

        Returns:
            The hidden state of shape ``(*, hidden_features)``.

        """

    def forward(
        self: Self,
        tokens: torch.Tensor,
        group_scores: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Dispatch, transform, and combine routed tokens.

        Args:
            tokens: Token tensor of shape ``(*, in_features)``.
            group_scores: Selected group scores of shape ``(*, k)``.
            group_indices: Selected group indices of shape ``(*, k)``.

        Returns:
            The combined tensor of shape ``(*, out_features)``.

        """
        dispatched_tokens, offs, dispatch_state = self.dispatcher.dispatch(tokens, group_scores, group_indices)
        hidden_tokens = self._hidden_project_then_activate(dispatched_tokens, offs=offs)

        if self.score_absorption is True:
            hidden_tokens = (hidden_tokens * dispatch_state.group_scores.unsqueeze(-1)).to(hidden_tokens.dtype)

        output_tokens = self.down_proj(hidden_tokens, offs=offs)

        if self.score_absorption is False:
            output_tokens = (output_tokens * dispatch_state.group_scores.unsqueeze(-1)).to(output_tokens.dtype)

        combine_tokens = self.dispatcher.combine(output_tokens, dispatch_state)
        return combine_tokens

    @property
    def bias(self: Self) -> bool:
        """Return whether the projections learn additive biases."""
        return self.down_proj.bias is not None

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"num_groups={self.dispatcher.num_groups}, in_features={self.in_features}, "
            f"hidden_features={self.hidden_features}, out_features={self.out_features}, "
            f"bias={self.bias}, score_absorption={self.score_absorption}"
        )


class PlainDispatchedFeedForward(DispatchedFeedForward):
    """
    A dispatched feed-forward network with a plain grouped projection.

    The dispatcher gathers routed tokens by group, ``up_proj`` and the
    activation project them to a hidden state, and ``down_proj`` produces the
    final outputs. Routing scores are applied before or after ``down_proj``
    depending on ``score_absorption``.

    Args:
        config: The config of ``PlainDispatchedFeedForward``.

    Attributes:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        dispatcher: The token dispatcher.
        activation: The activation applied to the hidden projection.
        up_proj: The projection from the input width to the hidden width.
        down_proj: The grouped output projection.
        score_absorption: Whether routing scores are applied before ``down_proj``.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(DispatchedFeedForward.Config["PlainDispatchedFeedForward"]):
        """
        The config of ``PlainDispatchedFeedForward``.

        It inherits the dispatcher, projection dimensions, activation, bias,
        device, dtype, output dtype, and score-absorption settings from
        ``DispatchedFeedForward.Config``.

        """

    def __init__(self: Self, config: PlainDispatchedFeedForward.Config) -> None:
        """
        Initialize the dispatched feed-forward network from its config.

        Args:
            config: The config of ``PlainDispatchedFeedForward``.

        """
        super().__init__(config)
        self.up_proj = GroupedLinear.Config(
            num_groups=config.dispatcher.num_groups,
            in_features=config.in_features,
            out_features=config.hidden_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
            out_dtype=config.out_dtype,
        ).build()

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.up_proj.in_features

    @property
    def hidden_features(self: Self) -> int:
        """Return the size of the hidden projection."""
        return self.down_proj.in_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.down_proj.out_features

    def _hidden_project_then_activate(
        self: Self,
        input: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Project and activate dispatched rows into the hidden state.

        Args:
            input: Dispatched rows of shape ``(*, in_features)``.
            offs: Optional grouped offsets.

        Returns:
            The hidden state of shape ``(*, hidden_features)``.

        """
        return self.activation(self.up_proj(input, offs=offs))


class GatedDispatchedFeedForward(DispatchedFeedForward, GatedFeedForward):
    """
    A dispatched feed-forward network with a gated grouped projection.

    The dispatcher gathers routed tokens by group, ``gate_up_proj`` and the
    activation produce the hidden state as ``activation(gate) * up``, and
    ``down_proj`` produces the final outputs. Routing scores are applied before
    or after ``down_proj`` depending on ``score_absorption``.

    Args:
        config: The config of ``GatedDispatchedFeedForward``.

    Attributes:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        dispatcher: The token dispatcher.
        activation: The activation applied to the gate half.
        gate_up_proj: The fused projection from the input width to twice the
            hidden width.
        down_proj: The grouped output projection.
        score_absorption: Whether routing scores are applied before ``down_proj``.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(
        DispatchedFeedForward.Config["GatedDispatchedFeedForward"],
        GatedFeedForward.Config["GatedDispatchedFeedForward"],
    ):
        """
        The config of ``GatedDispatchedFeedForward``.

        It inherits the dispatcher, projection dimensions, activation, bias,
        device, dtype, output dtype, and score-absorption settings from
        ``DispatchedFeedForward.Config`` and ``GatedFeedForward.Config``.

        """

    def __init__(self: Self, config: GatedDispatchedFeedForward.Config) -> None:
        """
        Initialize the gated dispatched feed-forward network from its config.

        Args:
            config: The config of ``GatedDispatchedFeedForward``.

        """
        super().__init__(config)
        self.gate_up_proj = GroupedLinear.Config(
            num_groups=config.dispatcher.num_groups,
            in_features=config.in_features,
            out_features=2 * config.hidden_features,
            bias=config.bias,
            device=config.device,
            dtype=config.dtype,
            out_dtype=config.out_dtype,
        ).build()

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.gate_up_proj.in_features

    @property
    def hidden_features(self: Self) -> int:
        """Return the size of the hidden projection."""
        return self.down_proj.in_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.down_proj.out_features

    def _hidden_project_then_activate(
        self: Self,
        input: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Project and activate dispatched rows into the hidden state.

        Args:
            input: Dispatched rows of shape ``(*, in_features)``.
            offs: Optional grouped offsets.

        Returns:
            The hidden state of shape ``(*, hidden_features)``.

        """
        gate, up = self.gate_up_proj(input, offs=offs).tensor_split(2, dim=-1)
        return self.activation(gate) * up


class RoutedFeedForward(Module):
    """
    A routed feed-forward network.

    The router selects the top-k groups for each token, and the dispatched
    feed-forward network transforms the routed tokens and combines the group
    outputs back into token order. The dispatched network may be plain or gated;
    both share the same config contract.

    Args:
        config: The config of ``RoutedFeedForward``.

    Attributes:
        router: The top-k token router.
        dispatched_feed_forward: The dispatched feed-forward network.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Module.Config["RoutedFeedForward"]):
        """
        The config of ``RoutedFeedForward``.

        Attributes:
            router: The top-k token router config.
            dispatched_feed_forward: The dispatched feed-forward config, either
                plain or gated. Its dispatcher's ``num_groups`` must equal
                ``router.num_groups``.

        Raises:
            ValueError: If ``router.num_groups`` does not equal
                ``dispatched_feed_forward.dispatcher.num_groups``.

        """

        router: TopKTokenRouter.Config
        dispatched_feed_forward: DispatchedFeedForward.Config

        def __post_init__(self: Self) -> None:
            """Validate that the router and dispatched feed-forward group counts agree."""
            if self.router.num_groups != self.dispatched_feed_forward.dispatcher.num_groups:
                raise ValueError(
                    f"router.num_groups ({self.router.num_groups}) must equal "
                    f"dispatched_feed_forward.dispatcher.num_groups "
                    f"({self.dispatched_feed_forward.dispatcher.num_groups})."
                )

        @property
        def in_features(self: Self) -> int:
            """Return the size of each input sample."""
            return self.router.gate_proj.in_features

        @property
        def out_features(self: Self) -> int:
            """Return the size of each output sample."""
            return self.dispatched_feed_forward.out_features

    def __init__(self: Self, config: RoutedFeedForward.Config) -> None:
        """
        Initialize the routed feed-forward network from its config.

        Args:
            config: The config of ``RoutedFeedForward``.

        """
        super().__init__()
        self.router = config.router.build()
        self.dispatched_feed_forward = config.dispatched_feed_forward.build()

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.router.gate_proj.in_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.dispatched_feed_forward.out_features

    def forward(self: Self, input: torch.Tensor) -> torch.Tensor:
        """
        Route each token, then transform and combine its selected groups.

        Args:
            input: The input tensor of shape ``(*, in_features)``.

        Returns:
            The output tensor of shape ``(*, out_features)``.

        """
        group_scores, group_indices = self.router(input)
        return self.dispatched_feed_forward(input, group_scores, group_indices)

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"num_groups={self.router.num_groups}, top_k={self.router.top_k}, "
            f"in_features={self.in_features}, out_features={self.out_features}"
        )


class MixtureOfFeedForwards(Module):
    """
    A mixture of routed and optional shared feed-forward networks.

    The routed feed-forward network handles the top-k routed groups for each
    token. When a shared feed-forward network is configured, its output is added
    to the routed output.

    Args:
        config: The config of ``MixtureOfFeedForwards``.

    Attributes:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        routed_feed_forward: The routed feed-forward network.
        shared_feed_forward: The optional shared feed-forward network, or ``None``.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Module.Config["MixtureOfFeedForwards"]):
        """
        The config of ``MixtureOfFeedForwards``.

        Attributes:
            routed_feed_forward: The routed feed-forward config.
            shared_feed_forward: The optional shared feed-forward config. Its
                input and output widths must match the routed network. Defaults
                to ``None``.

        Raises:
            ValueError: If either of the following holds:
                - ``shared_feed_forward.in_features`` does not equal
                  ``routed_feed_forward.in_features``;
                - ``shared_feed_forward.out_features`` does not equal
                  ``routed_feed_forward.out_features``.

        """

        routed_feed_forward: RoutedFeedForward.Config
        shared_feed_forward: FeedForward.Config | None = None

        def __post_init__(self: Self) -> None:
            """Validate that the shared feed-forward matches the routed shape."""
            if self.shared_feed_forward is None:
                return

            if self.shared_feed_forward.in_features != self.routed_feed_forward.in_features:
                raise ValueError(
                    f"shared_feed_forward.in_features ({self.shared_feed_forward.in_features}) must equal "
                    f"routed_feed_forward.in_features ({self.routed_feed_forward.in_features})."
                )

            if self.shared_feed_forward.out_features != self.routed_feed_forward.out_features:
                raise ValueError(
                    f"shared_feed_forward.out_features ({self.shared_feed_forward.out_features}) must equal "
                    f"routed_feed_forward.out_features ({self.routed_feed_forward.out_features})."
                )

        @property
        def in_features(self: Self) -> int:
            """Return the size of each input sample."""
            return self.routed_feed_forward.in_features

        @property
        def out_features(self: Self) -> int:
            """Return the size of each output sample."""
            return self.routed_feed_forward.out_features

    def __init__(self: Self, config: MixtureOfFeedForwards.Config) -> None:
        """
        Initialize the mixture of feed-forward networks from its config.

        Args:
            config: The config of ``MixtureOfFeedForwards``.

        """
        super().__init__()
        self.routed_feed_forward = config.routed_feed_forward.build()
        self.shared_feed_forward = None if config.shared_feed_forward is None else config.shared_feed_forward.build()

    @property
    def in_features(self: Self) -> int:
        """Return the size of each input sample."""
        return self.routed_feed_forward.in_features

    @property
    def out_features(self: Self) -> int:
        """Return the size of each output sample."""
        return self.routed_feed_forward.out_features

    def forward(self: Self, input: torch.Tensor) -> torch.Tensor:
        """
        Run the routed feed-forward network and add the shared output when enabled.

        Args:
            input: The input tensor of shape ``(*, in_features)``.

        Returns:
            The output tensor of shape ``(*, out_features)``.

        """
        routed_output = self.routed_feed_forward(input)

        if self.shared_feed_forward is None:
            return routed_output

        return routed_output + self.shared_feed_forward(input)

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"shared_feed_forward={self.shared_feed_forward is not None}"
        )
