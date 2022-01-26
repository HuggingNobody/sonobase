"""A tiny ``name -> factory`` registry.

Used to look up model backbones (and other pluggable components) by string, so
configs and the CLI can refer to ``"spectrogram_transformer"`` without importing
the class directly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Maps string names to zero-argument-ish factory callables."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._factories: dict[str, Callable[..., T]] = {}

    def register(
        self,
        name: str,
        factory: Callable[..., T] | None = None,
    ) -> Callable[..., T] | Callable[[Callable[..., T]], Callable[..., T]]:
        """Register ``factory`` under ``name``.

        Usable directly (``reg.register("x", f)``) or as a decorator
        (``@reg.register("x")``).
        """
        if factory is not None:
            self._add(name, factory)
            return factory

        def decorator(func: Callable[..., T]) -> Callable[..., T]:
            self._add(name, func)
            return func

        return decorator

    def _add(self, name: str, factory: Callable[..., T]) -> None:
        if name in self._factories:
            raise KeyError(f"{name!r} is already registered in {self._name!r}")
        self._factories[name] = factory

    def get(self, name: str) -> Callable[..., T]:
        try:
            return self._factories[name]
        except KeyError:
            raise KeyError(
                f"unknown {self._name} entry {name!r}; available: {sorted(self._factories)}"
            ) from None

    def create(self, name: str, *args: object, **kwargs: object) -> T:
        return self.get(name)(*args, **kwargs)

    def keys(self) -> list[str]:
        return list(self._factories)

    def __contains__(self, name: object) -> bool:
        return name in self._factories

    def __iter__(self) -> Iterator[str]:
        return iter(self._factories)

    def __len__(self) -> int:
        return len(self._factories)

    def __repr__(self) -> str:
        return f"Registry({self._name!r}, entries={sorted(self._factories)})"


__all__ = ["Registry"]
