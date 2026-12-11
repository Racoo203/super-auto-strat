## 16. Network-capacity diagnostics and size sweep — `analysis/capacity-diagnostics`

Depends on: 13.

```text
Add the measurements that tell whether the policy network is too small or too big, then a sweep.
1. Log every eval in agents/ppo/train.py: value explained variance (1 - Var(returns - V)/Var(returns)), dormant-neuron fraction per layer (Sokar et al. 2023: share of units whose mean |activation| / layer mean < 0.025 on the latest batch), effective rank of the last hidden layer (srank, delta=0.01), policy entropy, approx KL and clip fraction (if not already), grad norm before clipping, and param count. Keys: diag/*.
2. RunConfig.arch "simba": residual MLP blocks with LayerNorm and running observation normalisation (SimBa, Lee et al. 2024/ICLR 2025), sizes from run.hidden. Optional separate value network: run.shared_trunk: bool (default true).
3. configs/sweeps/capacity.yaml: mlp (256,256), (512,512), (1024,512), (2048,1024,512) and simba width 256/512 x 2/4 blocks; same env steps, 3 seeds. A script scripts/capacity_report.py that plots benchmark win rate vs params and vs wall-clock, and the diag/* curves.
4. Tests for the diagnostics on a toy network with known dead units.
Document in docs/metrics.md how to read them: too small = explained variance and benchmark win rate both plateau low and rise with width; too big / losing plasticity = dormant fraction and falling srank grow over training while win rate stalls, and smaller or SimBa nets match it at less cost.
```
