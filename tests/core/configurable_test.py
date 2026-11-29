# SPDX-FileCopyrightText: 2026 CaoSY
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`mokit.core.configurable`."""

import dataclasses
import enum
import json
from collections import namedtuple
from typing import Any, get_origin

import pytest
import torch

from mokit.core import Configurable
from mokit.core.configurable import _config_to_json_dict

# ==============================================================================
# _config_to_json_dict
# ==============================================================================


class _Mode(enum.Enum):
    """A plain enum."""

    FAST = "fast"
    SLOW = "slow"


class _Level(enum.IntEnum):
    """An integer enum."""

    LOW = 1
    HIGH = 2


class _Label(enum.StrEnum):
    """A string enum."""

    ALPHA = "alpha"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Plain:
    """A plain dataclass used as a value."""

    value: int = 1


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _PrivatePlain:
    """A plain dataclass with a private field."""

    _hidden: int = 1
    visible: int = 2


_Point = namedtuple("_Point", ["x", "y"])


def test_returns_primitives_unchanged() -> None:
    """Test that JSON primitives are returned unchanged."""
    for value in (None, "text", 1, 1.5, True):
        assert _config_to_json_dict(value, "root") is value


def test_converts_a_plain_dataclass() -> None:
    """Test that a plain dataclass becomes a dict."""
    assert _config_to_json_dict(_Plain(value=3), "plain") == {"value": 3}


def test_converts_private_fields_of_a_plain_dataclass() -> None:
    """Test that private fields of a plain dataclass are included."""
    assert _config_to_json_dict(_PrivatePlain(), "plain") == {"_hidden": 1, "visible": 2}


def test_ignores_to_json_dict_on_a_plain_dataclass() -> None:
    """Test that only Configurable.Config subclasses use to_json_dict."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class _Custom:
        """A plain dataclass with a custom serializer."""

        value: int = 1

        def to_json_dict(self) -> dict[str, int]:
            """Return a custom representation."""
            return {"custom": self.value}

    assert _config_to_json_dict(_Custom(value=2), "custom") == {"value": 2}


def test_converts_nested_containers() -> None:
    """Test that lists, tuples, and dicts are converted recursively."""
    value = {"items": [_Plain(value=1), (2, _Plain(value=3))]}
    assert _config_to_json_dict(value, "root") == {"items": [{"value": 1}, (2, {"value": 3})]}


def test_converts_namedtuple_to_plain_tuple() -> None:
    """Test that a namedtuple becomes a plain tuple."""
    result = _config_to_json_dict(_Point(1, 2), "point")
    assert result == (1, 2)
    assert type(result) is tuple


def test_converts_torch_size_to_plain_tuple() -> None:
    """Test that torch.Size becomes a plain tuple."""
    result = _config_to_json_dict(torch.Size([1, 2]), "size")
    assert result == (1, 2)
    assert type(result) is tuple


def test_accepts_an_empty_dict() -> None:
    """Test that an empty dict is converted."""
    assert _config_to_json_dict({}, "mapping") == {}


def test_rejects_non_string_dict_keys() -> None:
    """Test that dict keys must be strings."""
    with pytest.raises(TypeError, match="non-string dict keys"):
        _config_to_json_dict({1: "value"}, "mapping")


def test_accepts_str_enum_dict_keys() -> None:
    """Test that StrEnum keys are accepted as str subclasses."""
    result = _config_to_json_dict({_Label.ALPHA: 1}, "mapping")

    assert result == {_Label.ALPHA: 1}
    assert next(iter(result)) is _Label.ALPHA
    assert json.loads(json.dumps(result)) == {"alpha": 1}


def test_converts_enum_values() -> None:
    """Test that enum members become plain values."""
    mode = _config_to_json_dict(_Mode.FAST, "mode")
    level = _config_to_json_dict(_Level.LOW, "level")
    label = _config_to_json_dict(_Label.ALPHA, "label")

    assert mode == "fast"
    assert type(mode) is str
    assert level == 1
    assert type(level) is int
    assert label == "alpha"
    assert type(label) is str


def test_converts_torch_dtype_and_device_to_strings() -> None:
    """Test that dtype and device values become strings."""
    assert _config_to_json_dict(torch.float32, "dtype") == "torch.float32"
    assert _config_to_json_dict(torch.device("cpu"), "device") == "cpu"


def test_rejects_an_unsupported_value() -> None:
    """Test that an unsupported value reports its type and path."""
    with pytest.raises(TypeError, match="unsupported value of type object at 'value'"):
        _config_to_json_dict(object(), "value")


def test_rejects_a_dataclass_class() -> None:
    """Test that a dataclass class object is not converted."""
    with pytest.raises(TypeError, match="unsupported value of type type"):
        _config_to_json_dict(_Plain, "plain")


# ==============================================================================
# Configurable
# ==============================================================================


class _Component(torch.nn.Module, Configurable):
    """A component with a single config value."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_Component"]):
        """The component config."""

        value: int = 1

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        super().__init__()
        self.config = config
        self.value = config.value


class _SubclassWithConfig(_Component):
    """A component that declares its own config."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(_Component.Config):
        """The subclass config."""

    def __init__(self, config: Config) -> None:
        """Initialize the subclass."""
        super().__init__(config)


class _Inheriting(_Component):
    """A component that inherits the parent config."""


class _KwargComponent(Configurable):
    """A component with a runtime constructor argument."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_KwargComponent"]):
        """The component config."""

        value: int = 1

    def __init__(self, config: Config, tokenizer: object | None = None) -> None:
        """Initialize the component."""
        self.config = config
        self.tokenizer = tokenizer


def test_configurable_is_abstract_without_an_initializer() -> None:
    """Test that Configurable requires a config initializer."""
    assert Configurable.__abstractmethods__ == frozenset({"__init__"})


def test_binds_a_directly_declared_config() -> None:
    """Test that a directly declared config is bound to its component."""
    assert _Component.Config._owner is _Component
    assert _SubclassWithConfig.Config._owner is _SubclassWithConfig


def test_inherited_config_keeps_the_declarer_binding() -> None:
    """Test that inheriting a config does not rebind it."""
    assert _Inheriting.Config is _Component.Config
    assert _Inheriting.Config._owner is _Component
    assert type(_Inheriting.Config().build()) is _Component


def test_own_config_is_bound_to_the_subclass() -> None:
    """Test that a subclass with its own config binds it to itself."""
    assert _SubclassWithConfig.Config is not _Component.Config
    assert _SubclassWithConfig.Config._owner is _SubclassWithConfig
    assert type(_SubclassWithConfig.Config().build()) is _SubclassWithConfig


def test_ignores_a_non_class_config() -> None:
    """Test that a non-class Config attribute is ignored."""

    class _Ignored(Configurable):
        """A component with a non-class Config attribute."""

        Config = 42  # pyrefly: ignore[bad-override]

        def __init__(self, config: Configurable.Config[Configurable]) -> None:
            """Initialize the component."""

    assert _Ignored.Config == 42


def test_ignores_an_unrelated_class_config() -> None:
    """Test that a Config class outside the hierarchy is ignored."""

    class _Ignored(Configurable):
        """A component with an unrelated Config class."""

        Config = object  # pyrefly: ignore[bad-override]

        def __init__(self, config: Configurable.Config[Configurable]) -> None:
            """Initialize the component."""

    assert _Ignored.Config is object


def test_ignores_a_parameterized_config_alias() -> None:
    """Test that a parameterized Configurable.Config alias is not a config class."""

    class _Ignored(Configurable):
        """A component with a parameterized Config alias."""

        Config = Configurable.Config[Configurable]  # pyrefly: ignore[bad-override]

        def __init__(self, config: Configurable.Config[Configurable]) -> None:
            """Initialize the component."""

    assert get_origin(_Ignored.Config) is Configurable.Config
    assert not isinstance(_Ignored.Config, type)

    with pytest.raises(NotImplementedError):
        _Ignored.Config().build()


def test_rejects_an_undecorated_config() -> None:
    """Test that a config must be decorated with @dataclass."""
    with pytest.raises(TypeError, match="must be decorated with @dataclass"):

        class _Bad(Configurable):
            """A component with an undecorated config."""

            class Config(Configurable.Config["_Bad"]):
                """The undecorated config."""

                value: int = 1

            def __init__(self, config: Config) -> None:
                """Initialize the component."""


def test_rejects_a_config_without_slots() -> None:
    """Test that a config must be declared with slots=True."""
    with pytest.raises(TypeError, match="must be declared with slots=True"):

        class _Bad(Configurable):
            """A component with a non-slotted config."""

            @dataclasses.dataclass(frozen=True, kw_only=True)
            class Config(Configurable.Config["_Bad"]):
                """The config without slots."""

                value: int = 1

            def __init__(self, config: Config) -> None:
                """Initialize the component."""


def test_rejects_positional_config_fields() -> None:
    """Test that config fields must be keyword-only."""
    with pytest.raises(TypeError, match="must be keyword-only"):

        class _Bad(Configurable):
            """A component with a positional config field."""

            @dataclasses.dataclass(frozen=True, slots=True)
            class Config(Configurable.Config["_Bad"]):
                """The config with a positional field."""

                value: int = 1

            def __init__(self, config: Config) -> None:
                """Initialize the component."""


def test_rejects_a_non_frozen_config() -> None:
    """Test that a config cannot drop the frozen setting."""
    with pytest.raises(TypeError, match="non-frozen dataclass"):

        class _Bad(Configurable):
            """A component with a non-frozen config."""

            @dataclasses.dataclass(slots=True, kw_only=True)
            class Config(Configurable.Config["_Bad"]):  # pyrefly: ignore[invalid-inheritance]
                """The non-frozen config."""

                value: int = 1

            def __init__(self, config: Config) -> None:
                """Initialize the component."""


def test_rejects_an_already_bound_config() -> None:
    """Test that an already bound config cannot be reused."""
    with pytest.raises(TypeError, match="has already been bound to _Component"):

        class _Alias(Configurable):
            """A component that reuses another component's config."""

            Config = _Component.Config

            def __init__(self, config: Config) -> None:
                """Initialize the component."""


def test_rejects_the_base_config() -> None:
    """Test that the base config cannot be reused."""
    with pytest.raises(TypeError, match=r"Configurable\.Config has already been bound"):

        class _Alias(Configurable):
            """A component that reuses the base config."""

            Config = Configurable.Config

            def __init__(self, config: Config) -> None:
                """Initialize the component."""


def test_adopts_an_unbound_config() -> None:
    """Test that an unbound config can be adopted by one component."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class _Shared(Configurable.Config[Configurable]):
        """An unbound config defined outside a component."""

        value: int = 1

    class _Adopter(Configurable):
        """A component that adopts the shared config."""

        Config = _Shared

        def __init__(self, config: _Shared) -> None:
            """Initialize the component."""
            self.config = config

    assert _Shared._owner is _Adopter
    assert type(_Shared().build()) is _Adopter

    with pytest.raises(TypeError, match="has already been bound"):

        class _Second(Configurable):
            """A second component that tries to reuse the config."""

            Config = _Shared

            def __init__(self, config: _Shared) -> None:
                """Initialize the component."""


# ==============================================================================
# Configurable.Config
# ==============================================================================


@dataclasses.dataclass(frozen=True, kw_only=True)
class _UnslottedConfig(Configurable.Config[Configurable]):
    """An unslotted config base that gives instances a __dict__."""

    value: int = 1


class _Shadowed(Configurable):
    """A component whose config instances have a __dict__."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(_UnslottedConfig):
        """The config with an unslotted ancestor."""

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _Rich(Configurable):
    """A component covering every supported value kind."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_Rich"]):
        """The rich config."""

        name: str = "name"
        count: int = 1
        ratio: float = 1.5
        flag: bool = True
        optional: object | None = None
        items: tuple[int, ...] = (1, 2)
        mapping: dict = dataclasses.field(default_factory=lambda: {"a": 1})
        mode: _Mode = _Mode.FAST
        dtype: torch.dtype = torch.float32
        device: torch.device = dataclasses.field(default_factory=lambda: torch.device("cpu"))
        plain: _Plain = dataclasses.field(default_factory=_Plain)
        child: _SubclassWithConfig.Config = dataclasses.field(default_factory=_SubclassWithConfig.Config)

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _Private(Configurable):
    """A component with a private config field."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_Private"]):
        """The private config."""

        _hidden: int = 1
        visible: int = 2

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _Custom(Configurable):
    """A component with a custom json serializer."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_Custom"]):
        """The custom config."""

        value: int = 1

        def to_json_dict(self, fqn: str = "") -> dict[str, Any]:
            """Return a custom representation."""
            return {"custom": self.value, "fqn": fqn}

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _Parent(Configurable):
    """A component containing a custom config."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_Parent"]):
        """The parent config."""

        child: _Custom.Config = dataclasses.field(default_factory=_Custom.Config)

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _Leaf(Configurable):
    """A leaf component."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_Leaf"]):
        """The leaf config."""

        value: int = 1

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _ConfigHolder:
    """A plain dataclass holding a config."""

    config: _Leaf.Config = dataclasses.field(default_factory=_Leaf.Config)


class _Container(Configurable):
    """A component containing configs in containers."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_Container"]):
        """The container config."""

        children: list[_Leaf.Config] = dataclasses.field(default_factory=list)
        mapping: dict[str, _Leaf.Config] = dataclasses.field(default_factory=dict)

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _FqnLeaf(Configurable):
    """A leaf whose serializer returns its fqn."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_FqnLeaf"]):
        """The leaf config."""

        value: int = 1

        def to_json_dict(self, fqn: str = "") -> dict[str, Any]:
            """Return the value and its fqn."""
            return {"value": self.value, "fqn": fqn}

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _FqnMiddle(Configurable):
    """A config containing a fqn leaf."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_FqnMiddle"]):
        """The middle config."""

        child: _FqnLeaf.Config = dataclasses.field(default_factory=_FqnLeaf.Config)

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _FqnRoot(Configurable):
    """A config containing a fqn middle config."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_FqnRoot"]):
        """The root config."""

        child: _FqnMiddle.Config = dataclasses.field(default_factory=_FqnMiddle.Config)

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _FqnContainer(Configurable):
    """A config containing fqn leaves in containers."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_FqnContainer"]):
        """The container config."""

        children: list[_FqnLeaf.Config] = dataclasses.field(default_factory=list)
        mapping: dict[str, _FqnLeaf.Config] = dataclasses.field(default_factory=dict)

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _BadLeaf(Configurable):
    """A config with an unsupported field."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_BadLeaf"]):
        """The leaf config."""

        bad: object | None = None

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


class _BadParent(Configurable):
    """A config with unsupported values in a field and a list."""

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Config(Configurable.Config["_BadParent"]):
        """The parent config."""

        child: _BadLeaf.Config = dataclasses.field(default_factory=_BadLeaf.Config)
        children: list[_BadLeaf.Config] = dataclasses.field(default_factory=list)

    def __init__(self, config: Config) -> None:
        """Initialize the component."""
        self.config = config


def test_config_is_a_frozen_slotted_dataclass() -> None:
    """Test that configs are frozen, slotted dataclasses."""
    assert dataclasses.is_dataclass(Configurable.Config)
    assert dataclasses.fields(Configurable.Config) == ()
    assert not hasattr(Configurable.Config(), "__dict__")

    config = _Component.Config()
    attribute = "value"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(config, attribute, 2)


def test_build_constructs_the_owner() -> None:
    """Test that build constructs the bound component."""
    config = _Component.Config(value=3)
    component = config.build()

    assert type(component) is _Component
    assert component.config is config
    assert component.value == 3


def test_build_forwards_runtime_arguments() -> None:
    """Test that build forwards extra constructor arguments."""
    component = _KwargComponent.Config().build(tokenizer="tokenizer")

    assert isinstance(component, _KwargComponent)
    assert component.tokenizer == "tokenizer"


def test_build_rejects_config_field_arguments() -> None:
    """Test that build rejects arguments overlapping config fields."""
    with pytest.raises(ValueError, match=r"overlap with config fields: \['value'\]"):
        _KwargComponent.Config().build(value=2)


def test_build_of_an_unbound_config_raises() -> None:
    """Test that build raises when the config is not bound."""
    with pytest.raises(NotImplementedError, match="not bound to a component class"):
        Configurable.Config().build()


def test_build_reads_the_owner_from_the_class() -> None:
    """Test that an instance-level _owner shadow does not affect build."""
    config = _Shadowed.Config()
    object.__setattr__(config, "_owner", "shadow")
    assert object.__getattribute__(config, "_owner") == "shadow"
    assert type(config.build()) is _Shadowed


def test_to_json_dict_of_an_empty_config() -> None:
    """Test that a config with no fields becomes an empty dict."""
    assert Configurable.Config().to_json_dict() == {}


def test_to_json_dict_converts_supported_values() -> None:
    """Test that to_json_dict converts supported values."""
    result = _Rich.Config().to_json_dict()

    assert result == {
        "name": "name",
        "count": 1,
        "ratio": 1.5,
        "flag": True,
        "optional": None,
        "items": (1, 2),
        "mapping": {"a": 1},
        "mode": "fast",
        "dtype": "torch.float32",
        "device": "cpu",
        "plain": {"value": 1},
        "child": {"value": 1},
    }


def test_to_json_dict_includes_private_fields() -> None:
    """Test that private fields are included and _owner is excluded."""
    result = _Private.Config().to_json_dict()

    assert result == {"_hidden": 1, "visible": 2}
    assert "_owner" not in result


def test_to_json_dict_uses_a_custom_override() -> None:
    """Test that nested configs use their own to_json_dict."""
    result = _Parent.Config().to_json_dict()

    assert result == {"child": {"custom": 1, "fqn": "child"}}


def test_to_json_dict_recurses_through_containers() -> None:
    """Test that configs inside containers are converted recursively."""
    leaf = _Leaf.Config(value=3)
    config = _Container.Config(children=[leaf], mapping={"leaf": leaf})

    assert config.to_json_dict() == {
        "children": [{"value": 3}],
        "mapping": {"leaf": {"value": 3}},
    }


def test_converts_a_config_inside_a_plain_dataclass() -> None:
    """Test that a config inside a plain dataclass uses its own serializer."""
    holder = _ConfigHolder(config=_Leaf.Config(value=4))

    assert _config_to_json_dict(holder, "holder") == {"config": {"value": 4}}


def test_to_json_dict_recurses_through_three_config_levels() -> None:
    """Test that to_json_dict recurses through three config levels."""
    config = _FqnRoot.Config(child=_FqnMiddle.Config(child=_FqnLeaf.Config(value=7)))

    assert config.to_json_dict() == {"child": {"child": {"value": 7, "fqn": "child.child"}}}


def test_to_json_dict_reports_fqn_for_container_elements() -> None:
    """Test that list and dict elements extend the fqn."""
    config = _FqnContainer.Config(
        children=[_FqnLeaf.Config(value=1)],
        mapping={"leaf": _FqnLeaf.Config(value=2)},
    )

    assert config.to_json_dict() == {
        "children": [{"value": 1, "fqn": "children[0]"}],
        "mapping": {"leaf": {"value": 2, "fqn": "mapping['leaf']"}},
    }


def test_to_json_dict_reports_the_path_of_an_unsupported_value() -> None:
    """Test that an unsupported value reports its path."""
    with pytest.raises(TypeError, match="unsupported value of type object at 'optional'"):
        _Rich.Config(optional=object()).to_json_dict()


def test_to_json_dict_reports_a_nested_fqn() -> None:
    """Test that nested and container errors report the full fqn."""
    with pytest.raises(TypeError, match=r"at 'child\.bad'"):
        _BadParent.Config(child=_BadLeaf.Config(bad=object())).to_json_dict()

    with pytest.raises(TypeError, match=r"at 'children\[0\]\.bad'"):
        _BadParent.Config(children=[_BadLeaf.Config(bad=object())]).to_json_dict()


def test_to_json_dict_rejects_non_string_dict_keys() -> None:
    """Test that dict keys must be strings."""
    with pytest.raises(TypeError, match="non-string dict keys"):
        _Rich.Config(mapping={1: "value"}).to_json_dict()


def test_to_json_dict_is_json_serializable() -> None:
    """Test that the result is serializable with json.dumps."""
    assert isinstance(json.dumps(_Rich.Config().to_json_dict()), str)


def test_from_json_dict_is_not_implemented() -> None:
    """Test that from_json_dict is a placeholder."""
    with pytest.raises(NotImplementedError):
        Configurable.Config.from_json_dict({})


def test_traverse_is_not_implemented() -> None:
    """Test that traverse is a placeholder."""
    with pytest.raises(NotImplementedError):
        _Component.Config().traverse()
