# Contributing

## Workflow

Start with an issue that explains the desired behavior and acceptance criteria.
The maintainer defines requirements and makes architecture decisions. The coding
agent proposes an implementation plan and waits for approval before editing.

Keep each change focused on the approved issue. Once local checks pass, share
the changes, test results and any remaining risks with the maintainer. The
maintainer handles commits, pushes, pull requests, final review and merging
after CI passes.

## Local development

Install uv and run `uv sync --locked` from the repository root. This installs
the package and development tools into `.venv`. Use `uv run` to run commands
without activating the environment.

Keep application code under `src/mini_agent_cli/` and tests under `tests/`.
Annotate parameters and return values, including those in tests. Keep terminal
output in the CLI layer. Use the standard library where practical.

Use `uv add <package>` for runtime dependencies and `uv add --dev <package>`
for development tools. Explain why each dependency is needed. Include the
updated `pyproject.toml` and generated `uv.lock` together.

## Verification and review

Add a focused test for each behavior change. Keep tests offline and use
synthetic data. Never include credentials in code, fixtures, logs or PRs.

Run the [development checks](README.md#development) before review. Use
`uv run pytest tests/test_cli.py` to run the CLI tests in isolation.
For packaging changes, run `uv build` and verify the installed command.

Use the [PR template](.github/pull_request_template.md) to link the issue,
describe behavior changes and record checks, limitations and risks.
