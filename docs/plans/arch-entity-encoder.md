## 17. Entity encoder — `arch/entity-encoder`

Depends on: 16.

```text
Add RunConfig.arch "entity": treat the observation as a set of entities instead of one flat vector.
1. Split the observation with sap/env/observation.py observation_layout() into globals, 5 team pet blocks, 7 shop pet blocks, 6 item blocks. Embed each block with a shared per-type MLP (team and shop pets share one, with a learned slot-position and team/shop type embedding), then 2 transformer encoder layers (d=128, 4 heads) over the 18 entities plus a globals token.
2. Action logits built from entity embeddings (pointer-style): buy_pet(s,t) from [shop_s; team_t] pairs, sell(t) from team_t, move/combine(a,b) from pairs, freeze from the slot, reroll/end_turn from the pooled state. Map back to the 132-way ACTIONS order and apply the existing mask.
3. Value head on the pooled embedding. Registered in network.ARCHS; mlp stays the default.
4. Tests: output shapes, mask respected, and permutation equivariance of team-slot logits on a toy input.
Compare against the best size from PR 16 at equal env steps (3 seeds). Add docs/decisions/0006-entity-encoder.md (supersedes 0003-flat-mlp if it wins).
```
