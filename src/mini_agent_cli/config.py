"""Explicit configuration for model requests."""

import os
from dataclasses import dataclass, field
from typing import Self
from urllib.parse import urlsplit


class ConfigError(ValueError):
    """A required setting is missing or invalid."""


def _validate_base_url(url: str) -> None:
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise ConfigError("Invalid OPENAI_BASE_URL host or port.") from None

    if (
        parts.scheme not in {"http", "https"}
        or not host
        or parts.username is not None
        or port == 0
        or parts.netloc.endswith(":")
        or any(c.isspace() or ord(c) < 32 for c in url)
        or any(c in url for c in "?#\\")
    ):
        raise ConfigError(
            "OPENAI_BASE_URL must be an HTTP(S) URL without credentials, "
            "query parameters or fragments."
        )
    if parts.scheme == "http" and host not in {"localhost", "127.0.0.1", "::1"}:
        raise ConfigError("Use HTTPS for non-local OPENAI_BASE_URL endpoints.")


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)
    model: str
    base_url: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "api_key", self.api_key.strip())
        object.__setattr__(self, "model", self.model.strip())
        if not self.api_key:
            raise ConfigError("OPENAI_API_KEY is required.")
        if (
            not self.api_key.isascii()
            or not self.api_key.isprintable()
            or " " in self.api_key
        ):
            raise ConfigError(
                "OPENAI_API_KEY must contain only visible ASCII characters."
            )
        if not self.model:
            raise ConfigError("OPENAI_MODEL is required.")
        if self.base_url is not None:
            object.__setattr__(self, "base_url", self.base_url.strip())
            _validate_base_url(self.base_url)

    @classmethod
    def from_env(cls) -> Self:
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model=os.getenv("OPENAI_MODEL", ""),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
