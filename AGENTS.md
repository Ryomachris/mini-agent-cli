# Coding agent instructions

## Scope and ownership

This is a learning project for building a Python coding agent from scratch.
The maintainer defines requirements, decides architecture and performs final
review. Propose a plan and wait for approval before implementing an issue.
If an approved plan needs a significant design change, discuss it first.

- Stay within the issue scope. Preserve existing user changes.
- Only commit, push or create a PR when explicitly asked by the maintainer.
  Leave merges to the maintainer.
- Never include secrets or personal credentials in code, tests, logs or reports.

## Implementation

- Use Python 3.12+, uv, Typer and Rich. Do not introduce an agent framework.
- Keep code in `src/mini_agent_cli/` and tests in `tests/`.
- Keep CLI parsing and display separate from application logic.
- Prefer simple functions and the standard library. Add abstractions and
  dependencies only when the current issue needs them.
- Annotate function parameters and return values. Keep strict Mypy checks
  enabled and avoid broad suppressions.
- Use uv to manage dependencies. Never edit `uv.lock` by hand.
- Test changed behavior without live APIs or real credentials.

## Verification and handoff

Run `uv sync --locked` and the [development checks](README.md#development)
from the repository root. Run `uv build` for packaging changes. Check the
working tree for unrelated edits and review new files as well as tracked diffs.

Report what changed, which checks ran and their results. Identify any skipped
checks, blockers and remaining risks. Distinguish local results from remote CI.
