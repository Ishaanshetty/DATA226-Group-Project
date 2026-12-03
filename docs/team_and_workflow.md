# Git workflow

The repository was created on 2026-11-29, and the code developed so far was imported on 2026-12-02. This workflow
applies to every change from then on.

## Workflow

1. Open an issue (template: *Task*) for each piece of work and assign yourself.
2. Branch from `main`: `feat/<module>-<short-name>`, e.g. `feat/serving-health-check`.
3. Keep PRs small. `make test` and `make lint` must pass. CI runs both, plus a check that all DAGs import.
4. At least one teammate reviews and approves before merge. Use "Squash and merge".
5. Link the PR to its issue (`Closes #12`).

Set branch protection on `main` (Settings → Branches): require a pull request, 1 approval,
and passing `test` and `dags` checks.

## Open work

Open work is tracked in GitHub Issues.
