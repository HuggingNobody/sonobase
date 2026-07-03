import pytest

from sonobase.registry import Registry


def test_register_and_create():
    reg: Registry[str] = Registry("things")

    @reg.register("upper")
    def _upper(text):
        return text.upper()

    assert "upper" in reg
    assert reg.create("upper", "hi") == "HI"


def test_register_direct():
    reg: Registry[int] = Registry("nums")
    reg.register("one", lambda: 1)
    assert reg.get("one")() == 1
    assert len(reg) == 1


def test_duplicate_raises():
    reg: Registry[int] = Registry("nums")
    reg.register("x", lambda: 1)
    with pytest.raises(KeyError):
        reg.register("x", lambda: 2)


def test_unknown_raises_with_hint():
    reg: Registry[int] = Registry("nums")
    reg.register("known", lambda: 1)
    with pytest.raises(KeyError, match="known"):
        reg.get("missing")


def test_iteration_and_keys():
    reg: Registry[int] = Registry("nums")
    reg.register("a", lambda: 1)
    reg.register("b", lambda: 2)
    assert sorted(reg.keys()) == ["a", "b"]
    assert set(reg) == {"a", "b"}
