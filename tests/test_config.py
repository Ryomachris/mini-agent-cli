import pytest

from mini_agent_cli.config import Config, ConfigError


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", " test-placeholder ")
    monkeypatch.setenv("OPENAI_MODEL", " test-model ")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)


def test_load_config_from_env() -> None:
    config = Config.from_env()
    assert config == Config("test-placeholder", "test-model")
    assert "test-placeholder" not in repr(config)


@pytest.mark.parametrize("name", ["OPENAI_API_KEY", "OPENAI_MODEL"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_required_setting(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=name):
        Config.from_env()


@pytest.mark.parametrize("key", ["test\nplaceholder", "test placeholder", "测试"])
def test_invalid_key(key: str) -> None:
    with pytest.raises(ConfigError, match="OPENAI_API_KEY") as error:
        Config(key, "test-model")
    assert key not in str(error.value)


@pytest.mark.parametrize(
    "url", ["https://example.org/v1", "http://localhost:8080", "http://[::1]/v1"]
)
def test_custom_base_url(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", f" {url} ")
    assert Config.from_env().base_url == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        " ",
        "example.org",
        "ftp://example.org",
        "https:///v1",
        "http://example.org",
        "https://user:test-placeholder@example.org",
        "https://example.org:65536",
        "https://example.org:abc",
        "https://[",
        "https://example.org?key=test-placeholder",
        "https://example.org#fragment",
        "https://bad host",
    ],
)
def test_invalid_base_url(url: str) -> None:
    with pytest.raises(ConfigError, match="OPENAI_BASE_URL") as error:
        Config("test-placeholder", "test-model", url)
    assert "test-placeholder" not in str(error.value)
