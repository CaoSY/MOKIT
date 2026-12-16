# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Configurable component base classes and config-binding mechanism."""

import abc
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any, ClassVar, Self, cast

import torch

from mokit.core import MokitConfigBase


def _config_to_json_dict(item: object, fqn: str) -> Any:
    """
    Convert a value to plain, JSON-compatible data.

    Subclasses of ``Configurable.Config`` use their own ``to_json_dict`` method.
    Other values are handled recursively: dataclasses and string-keyed dicts
    become dicts, lists and tuples keep their type, enums become their values,
    ``torch.dtype`` and ``torch.device`` values become strings, and ``None``,
    ``str``, ``int``, ``float``, and ``bool`` are kept as is.

    Args:
        item: The value to convert.
        fqn: The path of the value in the config tree, used in error messages.

    Returns:
        The converted value.

    Raises:
        TypeError: If conversion encounters:
            - a value that matches none of the supported cases above;
            - a dict key that is not an instance of ``str``.

    """
    if isinstance(item, Configurable.Config):
        return item.to_json_dict(fqn)

    if not isinstance(item, type) and is_dataclass(item):
        return {
            field.name: _config_to_json_dict(getattr(item, field.name), f"{fqn}.{field.name}") for field in fields(item)
        }

    if isinstance(item, list):
        return [_config_to_json_dict(element, f"{fqn}[{index}]") for index, element in enumerate(item)]

    if isinstance(item, tuple):
        return tuple(_config_to_json_dict(element, f"{fqn}[{index}]") for index, element in enumerate(item))

    if isinstance(item, dict):
        bad_keys = tuple(key for key in item if not isinstance(key, str))
        if bad_keys:
            raise TypeError(f"to_json_dict: non-string dict keys {bad_keys!r} at '{fqn or '<root>'}'.")
        return {key: _config_to_json_dict(value, f"{fqn}[{key!r}]") for key, value in item.items()}

    if isinstance(item, Enum):
        return _config_to_json_dict(item.value, f"{fqn}.value")

    if item is None or isinstance(item, (str, int, float, bool)):
        return item

    if isinstance(item, (torch.dtype, torch.device)):
        return str(item)

    raise TypeError(f"to_json_dict: unsupported value of type {type(item).__qualname__} at '{fqn or '<root>'}'.")


class Configurable(abc.ABC):
    """
    The base class for components constructed from a nested config.

    A subclass declares a nested ``Config`` dataclass and implements
    ``__init__``::

        class RMSNorm(torch.nn.Module, Configurable):
            @dataclass(frozen=True, slots=True, kw_only=True)
            class Config(Configurable.Config["RMSNorm"]):
                normalized_shape: int
                eps: float = 1e-5

            def __init__(self, config: Config) -> None:
                super().__init__()
                self.normalized_shape = config.normalized_shape
                self.eps = config.eps

        norm = RMSNorm.Config(normalized_shape=16).build()

    The string ``"RMSNorm"`` in the config's base list is required because a class
    name is not bound while its own body is being defined. It is a forward
    reference for type checkers only; Python does not resolve it at runtime.

    Each ``Config`` class declared by a component is bound to that component, and
    ``build()`` uses that binding to construct the component. A subclass that does
    not declare its own ``Config`` inherits the parent's class unchanged, so the
    inherited config remains bound to the parent and ``build()`` still constructs
    the parent. To build the subclass, declare a ``Config`` in it, typically a
    subclass of the parent config so its fields are reused.

    A nested ``Config`` is bound to its outer class only when it is declared
    directly in the class body and subclasses ``Configurable.Config``. It must be
    decorated with ``@dataclass(frozen=True, slots=True, kw_only=True)``.
    Dataclasses enforces ``frozen=True``; the ``@dataclass`` decoration,
    ``slots=True``, and keyword-only fields are checked before binding.

    ``slots=True`` is checked on the declared class only. It does not guarantee
    that instances have no ``__dict__``: a non-slotted class in the MRO still
    gives them one, which no ``__slots__`` declaration in a subclass can remove.

    """

    @dataclass(frozen=True, kw_only=True, slots=True)
    class Config[OwnerType: Configurable = Configurable](MokitConfigBase):
        """
        The base class for the configs of configurable components.

        Declare a subclass as a nested class of its component, specializing the
        owner type::

            @dataclass(frozen=True, slots=True, kw_only=True)
            class Config(Configurable.Config["MyComponent"]):
                ...

        The owning component binds the subclass when the component class is
        created. ``_owner`` is a class variable and is not part of the serialized
        data.

        """

        _owner: ClassVar[type[Configurable] | None] = None

        def build(self: Self, **kwargs: Any) -> OwnerType:
            """
            Build the owning component.

            The component is constructed as ``owner(config=self, **kwargs)``.

            Args:
                **kwargs: Constructor arguments for runtime objects that are not
                    config fields. Names that overlap with config fields are
                    rejected. The owning class's constructor must accept these
                    arguments; unexpected names raise ``TypeError``.

            Returns:
                The component constructed by the owning class.

            Raises:
                NotImplementedError: If this config class is not bound to a component
                    class.
                ValueError: If any keyword argument is also a config field.

            """
            owner = type(self)._owner
            if owner is None:
                raise NotImplementedError(f"{type(self).__qualname__} is not bound to a component class.")

            overlap = {f.name for f in fields(self)} & kwargs.keys()
            if overlap:
                raise ValueError(
                    f"build() kwargs overlap with config fields: {sorted(overlap)}. "
                    "Set these values in the config instead."
                )

            return cast(OwnerType, owner(config=self, **kwargs))

        def to_json_dict(self: Self, fqn: str = "") -> dict[str, Any]:
            """
            Convert the config to a plain, JSON-compatible dict.

            All fields are included, including private fields. ``_owner`` is a
            class variable, so it is not included. Values are converted as follows:

            - ``None``, ``str``, ``int``, ``float``, and ``bool`` are kept as is;
            - nested configs and other dataclasses become dicts;
            - ``list`` and ``tuple`` become the same container with converted
              elements;
            - ``dict`` values are converted recursively; keys must be ``str``;
            - enums become their values;
            - ``torch.dtype`` and ``torch.device`` become strings.

            Values that do not match any of these cases are not supported.

            A subclass may override this method to customize the output. The
            override must keep the ``fqn`` parameter.

            Args:
                fqn: The path prefix used in error messages. Callers normally leave
                    it empty; nested configs pass the path of their field.

            Returns:
                The converted config. ``json.dumps`` accepts it without a
                ``default`` hook.

            Raises:
                TypeError: If conversion encounters:
                    - a value that matches none of the supported cases above;
                    - a dict key that is not an instance of ``str``.

            """
            prefix = fqn + "." if fqn else ""
            return {
                field.name: _config_to_json_dict(getattr(self, field.name), f"{prefix}{field.name}")
                for field in fields(self)
            }

        @classmethod
        def from_json_dict(cls: type[Self], json_dict: Mapping[str, Any], fqn: str = "") -> Self:
            """
            TODO: Reconstruct a config from a dict produced by ``to_json_dict``.

            Args:
                json_dict: The mapping produced by ``to_json_dict``.
                fqn: The path prefix used in error messages.

            Returns:
                A new config reconstructed from ``json_dict``.

            Raises:
                NotImplementedError: This method is not implemented yet.

            """
            raise NotImplementedError

        def traverse(self: Self) -> None:
            """
            TODO: Traverse the config tree for a requested config type.

            Raises:
                NotImplementedError: This method is not implemented yet.

            """
            raise NotImplementedError

    @abc.abstractmethod
    def __init__(self: Self, config: Configurable.Config[Configurable]) -> None:
        """
        Initialize the component from its config.

        Args:
            config: The config of this component.

        """

    def __init_subclass__(cls: type[Self], **kwargs: Any) -> None:
        """
        Validate and bind a directly declared nested config.

        A nested attribute named ``Config`` that is not a ``Configurable.Config``
        subclass is ignored. A config class that has already been bound to a class
        cannot be reused; declare a new class instead.

        Args:
            **kwargs: Class keyword arguments forwarded to the next base class.

        Raises:
            TypeError: If the declared ``Config``:
                - has already been bound to a class;
                - is not decorated with ``@dataclass``;
                - is not declared with ``slots=True``;
                - has fields that are not keyword-only.

        """
        super().__init_subclass__(**kwargs)
        if "Config" in cls.__dict__:
            config_cls = cls.__dict__["Config"]
            if isinstance(config_cls, type) and issubclass(config_cls, Configurable.Config):
                if "_owner" in config_cls.__dict__:
                    # Use the class's own namespace, not `_owner is None`: a class
                    # that subclasses a bound config class inherits a non-None
                    # `_owner`, while `Configurable.Config`'s own default is None.
                    # Only an own entry distinguishes a class that has its own
                    # `_owner` from one that merely inherits it.
                    owner = config_cls.__dict__["_owner"]
                    target = f" to {getattr(owner, '__qualname__', repr(owner))}" if owner is not None else ""
                    raise TypeError(f"{config_cls.__qualname__} has already been bound{target}.")

                if "__dataclass_fields__" not in config_cls.__dict__:
                    raise TypeError(f"{cls.__qualname__}.Config must be decorated with @dataclass.")

                # No frozen check is needed: this class is decorated and subclasses
                # the frozen Configurable.Config, so dataclasses itself requires
                # frozen=True.

                params = getattr(config_cls, "__dataclass_params__", None)
                if params is None or not params.slots:
                    raise TypeError(f"{cls.__qualname__}.Config must be declared with slots=True.")

                positional = tuple(f.name for f in fields(config_cls) if f.init and not f.kw_only)
                if positional:
                    raise TypeError(f"{cls.__qualname__}.Config fields must be keyword-only: {positional}.")

                config_cls._owner = cls
