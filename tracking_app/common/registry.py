"""Named, replaceable implementations of one contract."""
from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """New implementations register themselves by name, so the code that uses them never changes."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T) -> None:
        if name in self._items:
            raise ValueError(f"{self.kind} already registered: {name}")
        self._items[name] = item

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError as exc:
            raise ValueError(f"Unknown {self.kind}: {name}") from exc
