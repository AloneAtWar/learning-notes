"""Generic plugin registry supporting named providers, priorities, and discovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Iterator, TypeVar

from .errors import ConfigOrAuthError

T = TypeVar("T")


@dataclass
class _Entry(Generic[T]):
    name: str
    factory: Callable[..., T]
    priority: int = 100
    description: str = ""


class PluginRegistry(Generic[T]):
    """Lightweight registry for swappable adapters, engines, backends, and sinks."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, _Entry[T]] = {}

    def register(
        self,
        name: str,
        factory: Callable[..., T] | None = None,
        *,
        priority: int = 100,
        description: str = "",
    ) -> Callable[[Callable[..., T]], Callable[..., T]] | Callable[..., T]:
        """Register a factory or class under ``name`` (supports decorator form)."""

        def _decorator(fn: Callable[..., T]) -> Callable[..., T]:
            self._entries[name] = _Entry(
                name=name,
                factory=fn,
                priority=priority,
                description=description or (fn.__doc__ or "").strip().splitlines()[0]
                if (fn.__doc__ or "").strip()
                else "",
            )
            return fn

        if factory is not None:
            return _decorator(factory)
        return _decorator

    def get_factory(self, name: str) -> Callable[..., T]:
        if name not in self._entries:
            available = ", ".join(self.names()) or "(none)"
            raise ConfigOrAuthError(
                f"Unknown {self.kind} plugin: '{name}'. Available: {available}",
                code=f"UNKNOWN_{self.kind.upper()}",
                suggested_action=f"Choose one of: {available}",
            )
        return self._entries[name].factory

    def create(self, name: str, *args, **kwargs) -> T:
        return self.get_factory(name)(*args, **kwargs)

    def names(self) -> list[str]:
        return [
            e.name
            for e in sorted(self._entries.values(), key=lambda x: (x.priority, x.name))
        ]

    def describe(self) -> list[dict[str, object]]:
        return [
            {
                "name": e.name,
                "priority": e.priority,
                "description": e.description,
            }
            for e in sorted(self._entries.values(), key=lambda x: (x.priority, x.name))
        ]

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())
