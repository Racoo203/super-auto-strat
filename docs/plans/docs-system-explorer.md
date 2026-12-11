## 21. Visual system documentation — `docs/system-explorer`

Depends on: nothing. Can start now; its generator and CI check keep it current as PRs 11–20 land.

```text
Add one self-contained HTML page that shows how the whole system fits together and how each part works: docs/system/index.html. The Markdown docs stay the reference; this page is the map that links into them. It must not drift from the code, so the facts in it are generated, not hand-written.

1. Generator: scripts/build_system_docs.py writes docs/system/data.json from the code itself: the action table (sap/env/actions.py ACTIONS with describe_action labels, grouped by kind, with counts), the observation layout (sap/env/observation.py observation_layout() plus the per-block fields and sizes), every config key with default and comment (agents/ppo/config.py dataclasses, grouped run/ppo/selfplay/eval/env), the metric keys (from docs/metrics.md tables), ENGINE_VERSION and fingerprint (sap/version.py), the package tree of sap/ and agents/ with each module's first docstring line, and the git commit. The HTML loads data.json inlined at build time (one file, opens from disk with no server).
2. Page sections, each with a diagram plus short prose and links to the matching docs/*.md and source files (GitHub links pinned to the commit):
   a. System map: engine (sap/) -> env (sap/env) -> rollout/PPO (agents/ppo/core) -> self-play and ghost pool (agents/ppo/selfplay, sap/ghosts.py) -> evaluation, benchmark, league (agents/ppo/evaluation) -> tuning/PBT and the server (compose.yaml, Makefile). Clicking a box scrolls to its section.
   b. One game, step by step: an animated or steppable timeline of a round: shop actions (mask, counter vs max_shop_actions), end_turn or forced end, opponent picked (ghost / random / benchmark), battle, reward, next round, game end (lives / WIN_TARGET / max_rounds). Show where rewards and discounting apply.
   c. Action space explorer: the 132 actions as a grid by kind; hovering shows the label and legality rule (sap/env/masking.py).
   d. Observation explorer: the vector as a strip of blocks (globals, team, shop pets, items) with sizes; clicking a block lists its fields and scaling.
   e. Training loop: rollout -> GAE -> PPO epochs -> eval -> checkpoint/best.pt -> ghosts added to the pool, with the config keys that control each arrow.
   f. Self-play and evaluation: ghost pool sampling (uniform / PFSP when PR 11 is merged), the fixed benchmark, ratings league (Bradley-Terry anchored on greedy = 1000).
   g. Config reference: searchable table from data.json with the precedence chain (dataclass defaults < defaults: files < experiment file < --from-trial < overrides).
   h. Decisions: list of docs/decisions/*.md with one-line summaries.
3. Diagrams: Mermaid, vendored as a pinned file under docs/system/vendor/ (no CDN, so the page works offline and doesn't change under us). Plain HTML/CSS/JS, no build step or framework. Readable in light and dark mode and printable.
4. Drift check: `make system-docs` runs the generator; CI runs it and fails if docs/system/data.json differs from the committed one (same pattern as a lockfile check). Add a test that every source path the page links to exists.
5. Link the page from README.md (top of the documentation table) and docs/architecture.md. Note in CLAUDE.md that changes to actions, observation, config or metrics must re-run `make system-docs`.
Check every file:line reference you write. Open the page locally and click through every section before finishing.
```
