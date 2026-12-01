# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Token routing components."""

import abc
from dataclasses import dataclass, field
from functools import partial
from typing import Self, cast

import torch
from torch.types import Device

from mokit.core import MokitConfigBase
from mokit.core.configurable import Configurable
from mokit.nn.modules.activation import Softmax
from mokit.nn.modules.linear import Identity, Linear
from mokit.nn.modules.module import Module
from mokit.utils import smallest_int_dtype_for


class TopKGroupSelector(Module):
    r"""
    Select the top-k groups from a score matrix.

    The groups may represent experts in a mixture-of-experts layer, but the
    selector itself is role-agnostic. The selector operates on scores, not
    logits; scoring and normalization are handled by the caller. When a
    selection bias is enabled, it is added only to the scores used for
    selection. Returned scores are always gathered from the unbiased ``scores``.

    Args:
        config: The config of ``TopKGroupSelector``.

    Shape:
        - Input: ``scores`` of shape ``(*, num_groups)``.
        - Output: ``(topk_scores, topk_indices)``, both of shape
          ``(*, top_k)``.

    Attributes:
        top_k: Number of groups selected for each token.
        num_groups: Number of groups in the score dimension.
        stable_tie: Whether selection uses a stable descending sort.
        bias: Selection-only bias buffer of shape ``(num_groups,)`` and
            dtype ``bias_dtype``, or ``None`` when disabled.
        group_count: Non-persistent group-count buffer of shape
            ``(num_groups,)`` and dtype ``count_dtype``, or ``None`` when
            disabled.

    Note:
        ``group_count`` is accumulated during every forward with gradients
        enabled. Evaluation and inference must run under
        ``torch.inference_mode()`` or ``torch.no_grad()`` to avoid polluting the
        training counts and to skip the unnecessary group-count computation.

        The group-count reduction, bias update, and reset are not implemented
        here. TODO: add the optimizer-step hook that reduces the group counts
        across ranks and updates the selection bias.

        Registered buffers are visible to distributed wrappers. Vanilla DDP
        broadcasts buffers by default, including non-persistent buffers;
        exclude ``group_count`` from that broadcast or disable buffer
        broadcasting. Megatron-style DDP and FSDP2 do not broadcast registered
        buffers on every forward.

        TODO: add group capacity control, capacity-based token dropping, and
        token masking. Until then, every score row is treated as a valid token,
        and every selected index is assumed to be a real group. Padding rows
        from token masking and ``-1`` entries in dense routing or top-k index
        tensors from capacity/drop layouts are unsupported.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["TopKGroupSelector"]):
        """
        The config of ``TopKGroupSelector``.

        Attributes:
            top_k: Number of groups selected for each token.
            num_groups: Number of groups in the score dimension.
            stable_tie: Whether to use a stable descending sort. If ``True``, the
                indices are returned in descending selection-score order and ties
                favor the lower group index. If ``False``, ``torch.topk`` is used
                with ``sorted=False``: selection is faster, but index order and tie
                behavior are unspecified.
            bias: Whether to create a selection-only bias and a group-count
                buffer. The bias is applied here but is updated by an
                optimizer-step hook, not by this module.
            bias_dtype: The dtype of the selection bias. Defaults to
                ``torch.float32``.
            count_dtype: The dtype of the group-count buffer. Defaults to
                ``torch.int64``.
            device: The device of the bias and group-count buffers. Defaults to
                ``None``.

        Raises:
            ValueError: If ``top_k`` is not between 1 and ``num_groups``.

        """

        top_k: int
        num_groups: int
        stable_tie: bool = True
        bias: bool = False
        bias_dtype: torch.dtype = torch.float32
        count_dtype: torch.dtype = torch.int64
        device: Device = None

        def __post_init__(self: Self) -> None:
            """Validate that ``top_k`` is between 1 and ``num_groups``."""
            if not (0 < self.top_k <= self.num_groups):
                raise ValueError(f"top_k must be between 1 and num_groups ({self.num_groups}), got {self.top_k}")

    def __init__(self: Self, config: TopKGroupSelector.Config) -> None:
        """
        Initialize the top-k group selector from its config.

        Args:
            config: The config of ``TopKGroupSelector``.

        """
        super().__init__()
        self.top_k = config.top_k
        self.num_groups = config.num_groups
        if config.bias:
            self.register_buffer("bias", torch.zeros(config.num_groups, device=config.device, dtype=config.bias_dtype))
            self.register_buffer(
                "group_count",
                torch.zeros_like(cast(torch.Tensor, self.bias), dtype=config.count_dtype),
                persistent=False,
            )
        else:
            self.register_buffer("bias", None)
            self.register_buffer("group_count", None, persistent=False)
        self.stable_tie = config.stable_tie

    def forward(self: Self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Select the top-k groups for each token.

        When the instance attribute ``self.stable_tie`` is ``True`` and a
        selection bias is enabled, the indices follow descending biased-score
        order, with ties favoring the lower group index. The selected scores
        are gathered from the unbiased ``scores`` in that same index order, so
        they may not be descending by their own values. Without a bias,
        ``self.stable_tie=True`` returns scores in descending order.

        When ``self.stable_tie`` is ``False``, the selector uses
        ``torch.topk`` with ``sorted=False``. Selection is faster, but the
        outputs are not sorted, their order is unspecified, and tie selection
        is not guaranteed to be stable across invocations.

        Args:
            scores: The score matrix of shape ``(*, num_groups)``.

        Returns:
            A tuple ``(topk_scores, topk_indices)``, both of shape
            ``(*, top_k)``. The scores are gathered from the unbiased scores.

        Side Effects:
            When ``self.group_count`` is not ``None`` and gradients are
            enabled, the selected group counts are accumulated into that
            buffer in place. This side effect does not affect the returned
            tensors.

        """
        if self.stable_tie:
            selection_scores = scores if self.bias is None else scores + self.bias
            topk_indices = torch.argsort(selection_scores, dim=-1, descending=True, stable=True)[..., : self.top_k]
            topk_scores = torch.gather(scores, -1, topk_indices)
        elif self.bias is None:
            topk_scores, topk_indices = torch.topk(scores, self.top_k, dim=-1, largest=True, sorted=False)
        else:
            selection_scores = scores + self.bias
            _, topk_indices = torch.topk(selection_scores, self.top_k, dim=-1, largest=True, sorted=False)
            topk_scores = torch.gather(scores, -1, topk_indices)

        if self.group_count is not None and torch.is_grad_enabled():
            with torch.no_grad():
                flattened_topk_indices = topk_indices.flatten()
                self.group_count.scatter_add_(
                    0,
                    flattened_topk_indices,
                    torch.ones_like(flattened_topk_indices, dtype=self.group_count.dtype),
                )

        return topk_scores, topk_indices

    def extra_repr(self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return (
            f"top_k={self.top_k}, num_groups={self.num_groups}, "
            f"bias={self.bias is not None}, stable_tie={self.stable_tie}"
        )


class TopKTokenRouter(Module):
    r"""
    A token-choice top-k router.

    The router projects tokens through a gate, computes scores, selects the top-k
    groups, normalizes the selected scores, and returns the ``topk_scores`` and
    ``topk_indices``. The default normalization is a no-op. ``topk_scores`` serve
    as the weighting scores for the combine stage. Scoring, selection, and
    normalization are separate modules.

    Args:
        config: The config of ``TopKTokenRouter``.

    Shape:
        - Input: :math:`(*, H_\text{in})`, where :math:`H_\text{in} =
          \text{in\_features}`.
        - Output: a tuple ``(topk_scores, topk_indices)``, both of shape
          :math:`(*, k)`, where :math:`k = \text{top\_k}`.

    Attributes:
        num_groups: Number of groups, taken from the gate projection width.
        top_k: Number of groups selected for each token.
        gate_proj: The projection from the input width to ``num_groups``.
        score: The score module applied to the gate logits.
        selector: The module that selects the top-k groups and returns their scores.
        normalization: The module applied to the selected scores.

    Note:
        The gate projection's output width must equal the selector's
        ``num_groups``. Score dtype, index order, and tie handling depend on
        the configured score, selector, and normalization modules; see
        :class:`TopKGroupSelector` for the default selection semantics.

        TODO: add auxiliary-loss support. The router currently discards the
        full score matrix and routing map needed for load balancing.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["TopKTokenRouter"]):
        """
        The config of ``TopKTokenRouter``.

        Attributes:
            gate_proj: The projection from the input width to ``num_groups``.
            score: The score module applied to the gate logits. Defaults to
                ``Softmax.Config(dim=-1, dtype=torch.float32)``.
            selector: The top-k group selector. Its ``num_groups`` must equal
                ``gate_proj.out_features``.
            normalization: The normalization module applied to the selected
                top-k scores. Defaults to ``Identity.Config``.

        Raises:
            ValueError: If ``gate_proj.out_features`` does not equal
                ``selector.num_groups``.

        """

        gate_proj: Linear.Config
        score: Module.Config = field(default_factory=partial(Softmax.Config, dim=-1, dtype=torch.float32))
        selector: TopKGroupSelector.Config
        normalization: Module.Config = field(default_factory=Identity.Config)

        def __post_init__(self: Self) -> None:
            """Validate that the gate width equals the selector's group count."""
            if self.gate_proj.out_features != self.selector.num_groups:
                raise ValueError(
                    f"gate_proj.out_features ({self.gate_proj.out_features}) must equal "
                    f"selector.num_groups ({self.selector.num_groups})."
                )

        @property
        def num_groups(self: Self) -> int:
            """Return the number of groups, taken from the gate projection width."""
            return self.gate_proj.out_features

    def __init__(self: Self, config: TopKTokenRouter.Config) -> None:
        """
        Initialize the top-k token router from its config.

        Args:
            config: The config of ``TopKTokenRouter``.

        """
        super().__init__()
        self.gate_proj = config.gate_proj.build()
        self.score = config.score.build()
        self.selector = config.selector.build()
        self.normalization = config.normalization.build()

    @property
    def num_groups(self: Self) -> int:
        """Return the number of groups, taken from the gate projection width."""
        return self.gate_proj.out_features

    @property
    def top_k(self: Self) -> int:
        """Return the number of groups selected for each token."""
        return self.selector.top_k

    def forward(self: Self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Select the top-k groups for each token.

        Args:
            input: The input tensor of shape ``(*, in_features)``.

        Returns:
            A tuple ``(topk_scores, topk_indices)``. Both tensors have shape
            ``(*, top_k)``. Score dtype follows the score and normalization
            modules; the defaults produce float32. Index order and tie handling
            depend on the selector's ``stable_tie`` option.

        """
        logits = self.gate_proj(input)
        scores = self.score(logits)
        topk_scores, topk_indices = self.selector(scores)
        topk_scores = self.normalization(topk_scores)
        return topk_scores, topk_indices

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return f"num_groups={self.num_groups}, top_k={self.top_k}"


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenDispatchState(MokitConfigBase):
    """
    State produced by :meth:`TokenDispatcherBase.dispatch`.

    ``N`` is the number of dispatched rows.

    Attributes:
        group_scores: Selected group scores in dispatched order, shape ``(N,)``.
        token_indices: Source token index for each dispatched row, shape ``(N,)``.
        input_leading_dims: Leading dimensions of the original token tensor.

    """

    group_scores: torch.Tensor
    token_indices: torch.Tensor
    input_leading_dims: torch.Size


class TokenDispatcherBase(Module, abc.ABC):
    """The base class for token dispatcher implementations."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: TokenDispatcherBase](Configurable.Config[OwnerType], abc.ABC):
        """
        The base config of ``TokenDispatcherBase``.

        Attributes:
            num_groups: Number of groups in the routing space. Must be positive.
            stable_permutation: Whether ``dispatch`` uses a stable group-major
                sort. ``None`` follows
                ``torch.are_deterministic_algorithms_enabled()`` at construction
                time. Defaults to ``None``.

        Raises:
            ValueError: If ``num_groups`` is not positive.

        """

        num_groups: int
        stable_permutation: bool | None = None

        def __post_init__(self: Self) -> None:
            """Validate that ``num_groups`` is positive."""
            if self.num_groups <= 0:
                raise ValueError(f"num_groups must be positive, got {self.num_groups}.")

        @property
        @abc.abstractmethod
        def num_local_groups(self: Self) -> int:
            """Return the number of groups hosted on the current rank."""

    def __init__(self: Self, config: TokenDispatcherBase.Config) -> None:
        """Initialize the common dispatcher state from its config."""
        super().__init__()
        self.num_groups = config.num_groups
        self.stable_permutation = (
            torch.are_deterministic_algorithms_enabled()
            if config.stable_permutation is None
            else config.stable_permutation
        )

    @property
    @abc.abstractmethod
    def num_local_groups(self: Self) -> int:
        """Return the number of groups hosted on the current rank."""

    @abc.abstractmethod
    def dispatch(
        self: Self,
        tokens: torch.Tensor,
        group_scores: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, TokenDispatchState]:
        """
        Aggregate routed tokens by group and return the dispatch state.

        Args:
            tokens: Token tensor of shape ``(*, H)``.
            group_scores: Selected group scores of shape ``(*, k)``.
            group_indices: Selected group indices of shape ``(*, k)``.

        Returns:
            A tuple ``(dispatched_tokens, offs, state)``.

        """

    @abc.abstractmethod
    def combine(self: Self, tokens: torch.Tensor, state: TokenDispatchState) -> torch.Tensor:
        """
        Combine group outputs back into token order.

        Args:
            tokens: Group outputs in dispatched order.
            state: The dispatch state returned by the matching :meth:`dispatch`.

        Returns:
            The token-aligned combined tensor.

        """


class LocalTokenDispatcher(TokenDispatcherBase):
    """
    A local, dropless token dispatcher.

    ``dispatch`` aggregates routed tokens by group and records the state needed
    to reverse the permutation. ``combine`` weights group outputs by their
    routing scores and sums them back to token order.

    Args:
        config: The config of ``LocalTokenDispatcher``.

    Shape:
        - ``dispatch`` input: ``tokens`` of shape ``(*, H)``, with
          ``group_scores`` and ``group_indices`` of shape ``(*, k)``.
        - ``dispatch`` output: dispatched tokens of shape ``(N, H)`` and
          offsets of shape ``(num_local_groups,)``, where ``N = M * k`` and
          ``M = prod(*)`` is the number of input tokens.
        - ``combine`` input: group outputs of shape ``(N, H_out)``.
        - ``combine`` output: ``(*, H_out)``, restoring the leading dimensions
          of ``tokens``.

    Attributes:
        num_groups: Number of groups.
        num_local_groups: Number of groups hosted on the current rank. Always
            equals ``num_groups``.
        stable_permutation: Whether the group-major permutation is stable.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config(TokenDispatcherBase.Config["LocalTokenDispatcher"]):
        """
        The config of ``LocalTokenDispatcher``.

        It inherits ``num_groups`` and ``stable_permutation`` from
        ``TokenDispatcherBase.Config``, and ``num_local_groups`` always equals
        ``num_groups``.

        """

        @property
        def num_local_groups(self: Self) -> int:
            """Return the number of local groups, which equals ``num_groups``."""
            return self.num_groups

    def __init__(self: Self, config: LocalTokenDispatcher.Config) -> None:
        """
        Initialize the local token dispatcher from its config.

        Args:
            config: The config of ``LocalTokenDispatcher``.

        """
        super().__init__(config)
        # Group IDs are in [0, num_groups), so the largest ID is num_groups - 1.
        # Use the narrowest dtype that can represent it as the argsort key. The
        # original int64 group_indices is still needed for the offset histogram.
        self._group_indices_sort_dtype = smallest_int_dtype_for(self.num_groups - 1)

    @property
    def num_local_groups(self: Self) -> int:
        """Return the number of local groups, which equals ``num_groups``."""
        return self.num_groups

    def forward(self: Self) -> None:
        """
        Disable ``forward`` on purpose.

        The dispatcher exposes separate :meth:`dispatch` and :meth:`combine`
        operations and must not be called as a single forward module.

        Raises:
            NotImplementedError: Always.

        """
        raise NotImplementedError("LocalTokenDispatcher.forward is disabled; use dispatch() and combine() instead.")

    def dispatch(
        self: Self,
        tokens: torch.Tensor,
        group_scores: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, TokenDispatchState]:
        """
        Aggregate routed tokens by group and return the dispatch state.

        Args:
            tokens: Token tensor of shape ``(*, H)``.
            group_scores: Selected group scores of shape ``(*, k)``, with the
                same leading dimensions as ``tokens``.
            group_indices: Selected group indices of shape ``(*, k)``, with
                the same leading dimensions as ``tokens``.

        Returns:
            A tuple ``(dispatched_tokens, offs, state)``.
            ``dispatched_tokens`` has shape ``(N, H)`` and is ordered by group,
            where ``N`` is the number of routed rows. ``offs`` is an int32
            cumulative end offset per group, shape ``(num_local_groups,)``.
            Group 0 owns the half-open rows ``[0, offs[0])``; group
            ``g > 0`` owns ``[offs[g - 1], offs[g])``. The final entry is
            ``N``. This is the end-offset layout expected by
            :func:`torch.nn.functional.grouped_mm`. ``state`` is the
            :class:`TokenDispatchState` consumed by :meth:`combine`.

        """
        input_leading_dims = tokens.shape[:-1]
        tokens = tokens.reshape(-1, tokens.size(-1))
        tokens_per_group = group_indices.size(-1)

        group_scores = group_scores.reshape(-1)
        group_indices = group_indices.reshape(-1)

        # Sort the narrow key, not the int64 group_indices, for better performance.
        perm_indices = torch.argsort(group_indices.to(self._group_indices_sort_dtype), stable=self.stable_permutation)
        # Write int32 token indices directly to save bandwidth and memory.
        # index_select and scatter_add_ accept int32.
        token_indices = torch.empty_like(perm_indices, dtype=torch.int32)
        torch.floor_divide(perm_indices, tokens_per_group, out=token_indices)
        repeated_tokens = tokens.index_select(0, token_indices)

        # Permute the scores instead of unpermuting the group outputs in combine
        # before weighting: this permutes an (N,) tensor, while the latter would
        # permute an (N, H_out) tensor.
        permuted_group_scores = group_scores[perm_indices]

        # Fixed-bin histc computes group counts without a host sync;
        # cumsum(dtype=int32) matches the end-offset contract above.
        offs = torch.histc(group_indices, self.num_groups, 0, self.num_groups).cumsum(0, dtype=torch.int32)

        token_dispatch_state = TokenDispatchState(
            group_scores=permuted_group_scores,
            token_indices=token_indices,
            input_leading_dims=input_leading_dims,
        )

        return repeated_tokens, offs, token_dispatch_state

    def combine(self: Self, tokens: torch.Tensor, state: TokenDispatchState) -> torch.Tensor:
        """
        Weight group outputs by their scores and sum them back to token order.

        The element-wise multiplication of the routing scores and the group
        outputs uses both operands' original dtypes; no extra cast is inserted.
        The product is then cast to ``tokens.dtype``. The reduction therefore
        adds ``tokens.dtype`` values, but the intermediate dtype used inside the
        reduction kernel is unspecified and subject to other controls.

        Args:
            tokens: Group outputs in dispatched order, shape ``(N, H_out)``.
            state: The state returned by the matching :meth:`dispatch` call.

        Returns:
            The combined tensor of shape ``(*input_leading_dims, H_out)`` and
            dtype ``tokens.dtype``. Each token is the sum of its selected group
            outputs weighted by the corresponding routing scores.

        """
        weighted_tokens = state.group_scores.unsqueeze(-1) * tokens
        weighted_tokens = weighted_tokens.to(tokens.dtype)

        reduced_tokens = weighted_tokens.new_zeros((state.input_leading_dims.numel(), weighted_tokens.size(-1)))
        reduced_tokens.scatter_add_(
            0,
            state.token_indices.unsqueeze(1).expand(-1, weighted_tokens.size(-1)),
            weighted_tokens,
        )

        reduced_tokens = reduced_tokens.reshape(*state.input_leading_dims, weighted_tokens.size(-1))

        return reduced_tokens

    def extra_repr(self: Self) -> str:
        """
        Return the extra representation of the module.

        Returns:
            A string describing the module configuration.

        """
        return f"num_groups={self.num_groups}, stable_permutation={self.stable_permutation}"
