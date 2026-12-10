## 5. Level-up choice (optional) — `engine/level-up-choice`

Depends on: 4.

```text
In the real game, a level-up offers a choice between two pets from the next tier. Our engine appends one random pet (sap/store.py add_level_up_pet). Implement the choice:
1. After a level-up in the shop, the Store holds a pending offer of two next-tier pets. The game must resolve it before any other shop action except sell (check how the real game behaves on the wiki).
2. Add two actions to sap/env/actions.py ('pick_levelup', 0/1) and the matching masks in sap/env/masking.py. While an offer is pending, only those two (plus sell, if allowed) are legal. Add the offer to the observation (sap/env/observation.py).
3. Update the terminal UI (sap/cli.py) and the renderer (sap/env/render.py).
4. Tests for masking, observation size and the CLI path. Bump ENGINE_VERSION.
This changes the action space, so all checkpoints become incompatible; note it in docs/fidelity.md.
```

**As built:** the wiki ([Experience](https://superautopets.wiki.gg/wiki/Experience)) describes a
non-blocking reward: two linked next-tier pets in the shop, buy one and the other leaves. That model
was chosen over the blocking `pick_levelup` offer above, so the action space is unchanged and only
the observation grows (a linked flag per pet). Combining two level-2 pets earns no reward, also per
the wiki. See [fidelity.md](../fidelity.md) rows 6 and 10.
