from typer.testing import CliRunner

from mini_agent_cli.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Usage" in result.output


def test_cli_runs() -> None:
    result = runner.invoke(app, [])

    assert result.exit_code == 0
    assert "mini-agent" in result.output
