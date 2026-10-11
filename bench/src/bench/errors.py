"""Errors the CLI reports to the user, and one formatter for pydantic validation errors."""

from pydantic import ValidationError


class BenchError(Exception):
    """A problem the user can fix (bad file, unknown name, ...). The CLI prints it."""


def exception_text(error: BaseException, limit: int | None = None) -> str:
    """`TypeName: message`, optionally cut to `limit` characters (so logs can't fill up with prompt text)."""
    text = f"{type(error).__name__}: {error}"
    return text[:limit] if limit else text


def invalid_message(source: str, what: str, problems: list[tuple[str, str]]) -> str:
    lines = [f"{source}: invalid {what}"]
    lines += [f"  {field}: {msg}" for field, msg in problems]
    return "\n".join(lines)


def problems_of(error: ValidationError) -> list[tuple[str, str]]:
    return [
        (".".join(str(part) for part in item["loc"]) or "(file)", item["msg"])
        for item in error.errors()
    ]
