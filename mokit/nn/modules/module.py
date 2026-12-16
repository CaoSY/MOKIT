# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable base module built on ``torch.nn.Module``."""

from dataclasses import dataclass

from torch.nn import Module as TorchModule

from mokit.core.configurable import Configurable


class Module(TorchModule, Configurable):
    """
    The base class for configurable neural network modules.

    It extends ``torch.nn.Module`` with the ``Configurable`` construction
    mechanism. A subclass declares its own nested ``Config`` and implements
    ``__init__(self, config)``, reading its fields there and calling
    ``super().__init__()`` to initialize the module state. Otherwise it behaves
    like a regular ``torch.nn.Module``, including the inherited ``forward``
    method.

    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config[OwnerType: Module = Module](Configurable.Config[OwnerType]):
        """The base config of ``Module``."""
