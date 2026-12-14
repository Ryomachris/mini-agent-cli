from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_session_storage(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Keep every test isolated from the user's real local session directory."""
    data_dir = tmp_path_factory.mktemp("mini-agent-data")
    monkeypatch.setenv("MINI_AGENT_DATA_DIR", str(data_dir))
    return data_dir
