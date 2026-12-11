# Working rules for Claude

These rules apply to every task in this repo. They override defaults.

## 1. Plan first, then wait

- Every task starts in plan mode (`/plan`; `.claude/settings.json` sets `defaultMode: "plan"`).
- Read the code, then present the plan with ExitPlanMode. Do not edit files, create branches or
  worktrees, or commit before the plan is approved.
- The plan names: the branch, its base branch, the worktree path, the commits in order (one line
  each), the tests to run, and the documentation files the final commit will update.
- Once the plan is approved, work in auto mode until every commit is done. Do not stop to ask for
  confirmation between commits; stop only if you are blocked on a decision that is genuinely the
  user's, or if tests fail in a way the plan did not foresee.

## 2. One branch per prompt, in its own worktree

- Each prompt has a file named after its branch in `docs/plans/`, with `/` replaced by `-`
  (branch `docs/state-pages` → `docs/plans/docs-state-pages.md`). `docs/plans/pr-plan.md` is the
  index: branch order, dependencies, definition of done.
- Never `git checkout` / `git switch` in the main working tree; it stays on `main`.
- Create a worktree for the branch and do all edits, tests and commits there:

  ```bash
  git worktree add -b <branch> .claude/worktrees/<branch-with-dashes> <base>
  ```

- `<base>` is `main`, unless the branch depends on a branch that is not merged yet (see the
  "Depends on" column in `docs/plans/pr-plan.md`): then build on top of that branch. The user
  merges the pull requests later, in order.
- Run Python through uv: `uv run python -m pytest -q` from the worktree.

## 3. Commits

- Never commit to `main` (or `master`). Commits go on the task's branch only.
- Small commits, one logical change each, with a clear imperative message.
- Commits are authored by the user's git identity only. **No** `Co-Authored-By` trailer, no
  "Generated with Claude Code" line, no mention of Claude or Anthropic in commit messages or PR
  text. (`attribution` in `.claude/settings.json` is empty, and a hook rejects such commits.)
- Never pass `--no-verify`, `--author`, or change `user.name` / `user.email`.

## 4. Finishing a branch

1. All planned commits are in, and the tests pass (see "Definition of done" in
   `docs/plans/pr-plan.md`).
2. **Final commit: documentation.** Update the docs the change touches (`README.md` tables,
   `docs/*.md`, `docs/decisions/`, `docs/roadmap.md`) and tick the branch in the
   `docs/plans/pr-plan.md` checklist. Check every `file:line` reference you wrote.
   If the branch changes actions, the observation, config keys, game constants or metrics
   (`docs/metrics.md`), re-run `make system-docs` (`uv run python scripts/build_system_docs.py`)
   and commit `docs/system/`; CI fails when it is out of date.
3. Push the branch: `git push -u origin <branch>`. Do not open or merge the pull request; the
   user does that.
4. Report: branch, base, commit list, test result, and the worktree path. Leave the worktree in
   place; the user removes it after merging (`git worktree remove <path>`).
