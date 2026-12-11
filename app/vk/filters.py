"""Фильтры апдейтов: команды, текст, вложения, callback."""

from __future__ import annotations

from typing import Any


def _command_name(text: str | None) -> str | None:
    if not text or not text.startswith("/"):
        return None
    token = text.split(maxsplit=1)[0][1:]
    if "@" in token:
        token = token.split("@", 1)[0]
    return token.casefold() or None


class Command:
    def __init__(self, *names: str) -> None:
        self.names = {name.casefold().lstrip("/") for name in names}

    def match(self, event: object, _raw_state: str | None) -> bool:
        name = _command_name(getattr(event, "text", None))
        return name in self.names


class CommandStart(Command):
    def __init__(self) -> None:
        super().__init__("start")


class _Filter:
    def match(self, event: object, raw_state: str | None) -> bool:
        raise NotImplementedError

    def __and__(self, other: _Filter) -> _And:
        return _And(self, other)

    def __or__(self, other: _Filter) -> _Or:
        return _Or(self, other)

    def __invert__(self) -> _Not:
        return _Not(self)


class _And(_Filter):
    def __init__(self, left: _Filter, right: _Filter) -> None:
        self.left = left
        self.right = right

    def match(self, event: object, raw_state: str | None) -> bool:
        return self.left.match(event, raw_state) and self.right.match(event, raw_state)


class _Or(_Filter):
    def __init__(self, left: _Filter, right: _Filter) -> None:
        self.left = left
        self.right = right

    def match(self, event: object, raw_state: str | None) -> bool:
        return self.left.match(event, raw_state) or self.right.match(event, raw_state)


class _Not(_Filter):
    def __init__(self, inner: _Filter) -> None:
        self.inner = inner

    def match(self, event: object, raw_state: str | None) -> bool:
        return not self.inner.match(event, raw_state)


class Magic(_Filter):
    """``F.text``, ``F.data == ...``, ``F.voice``, ``F.text.startswith``."""

    def __init__(self, name: str, op: str = "truthy", arg: object = None) -> None:
        self.name = name
        self.op = op
        self.arg = arg

    def startswith(self, prefix: str) -> Magic:
        return Magic(self.name, "startswith", prefix)

    def __eq__(self, other: object) -> Magic:  # type: ignore[override]
        return Magic(self.name, "eq", other)

    def match(self, event: object, _raw_state: str | None) -> bool:
        value = getattr(event, self.name, None)
        if self.op == "truthy":
            if value is None or value is False:
                return False
            if value == "" or value == []:
                return False
            return True
        if self.op == "startswith":
            return isinstance(value, str) and value.startswith(str(self.arg))
        if self.op == "eq":
            return value == self.arg
        return False


class _F:
    def __getattr__(self, name: str) -> Magic:
        return Magic(name)


F = _F()


def matches(item: Any, event: object, raw_state: str | None) -> bool:
    match = getattr(item, "match", None)
    if not callable(match):
        return False
    return bool(match(event, raw_state))
