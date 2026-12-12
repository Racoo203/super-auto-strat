"""Network-capacity diagnostics: is the network too small, too big, or losing plasticity?

Pure measurements on a batch of observations: no gradients, no random numbers, and the network is
left as it was. train.py logs them at each eval as diag/*; docs/metrics.md says how to read them.

  dormant fraction   share of hidden units that (almost) never fire, per layer (Sokar et al. 2023,
                     "The Dormant Neuron Phenomenon in Deep Reinforcement Learning")
  effective rank     how many directions the last hidden layer really uses (srank, Kumar et al. 2021,
                     "Implicit Under-Parameterization Inhibits Data-Efficient Deep RL")
"""

from contextlib import contextmanager

import torch
from torch import nn

DORMANT_TAU = 0.025  # a unit is dormant if its mean |activation| is below this share of its layer's mean
SRANK_DELTA = 0.01   # srank keeps 1 - delta of the singular value mass
MAX_SAMPLES = 2048   # observations used per measurement (evenly spaced over the batch)
ACTIVATIONS = (nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh)  # modules whose outputs count as hidden units
# Output head -> the head whose input srank measures. A Q-network (agents/dqn) ranks its actions with an advantage head.
HEADS = {"policy_head": "policy_head", "advantage_head": "policy_head", "value_head": "value_head"}


def dormant_units(activations: torch.Tensor, tau: float = DORMANT_TAU) -> torch.Tensor:
    """(units,) bool for one layer's activations (..., units). A layer that is all zero is all dormant."""
    score = activations.flatten(0, -2).abs().mean(0)
    return score <= tau * score.mean()  # <=, so an all-zero layer (0 <= 0) counts as dormant


def dormant_fraction(activations: torch.Tensor, tau: float = DORMANT_TAU) -> float:
    return dormant_units(activations, tau).float().mean().item()


def effective_rank(features: torch.Tensor, delta: float = SRANK_DELTA) -> int:
    """srank: the smallest k whose top-k singular values sum to at least 1 - delta of the total.
    features: (batch, width), not centred. 0 for an all-zero matrix."""
    s = torch.linalg.svdvals(features.detach().double().cpu())
    total = s.sum()
    if total <= 0:
        return 0
    return int((s.cumsum(0) / total < 1 - delta).sum().item()) + 1


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@contextmanager
def _captured(model: nn.Module):
    """While open, forward passes store each activation module's output, and each head's input."""
    acts: dict[str, torch.Tensor] = {}
    heads: dict[str, torch.Tensor] = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, ACTIVATIONS):
            handles.append(module.register_forward_hook(
                lambda _m, _in, out, name=name: acts.__setitem__(name, out.detach())))
        elif name in HEADS:
            handles.append(module.register_forward_pre_hook(
                lambda _m, args, name=HEADS[name]: heads.__setitem__(name, args[0].detach())))
    try:
        yield acts, heads
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def network_diagnostics(model: nn.Module, obs: torch.Tensor, prefix: str = "diag/") -> dict[str, float]:
    """The diag/* metrics of `model` on `obs` (..., n_states).

    dormant/l{i}    dormant fraction of the i-th hidden layer (policy / shared trunk, input first)
    dormant/v{i}    the same for a separate value trunk (run.shared_trunk=false)
    dormant_frac    dormant units / units, over all those layers
    srank           effective rank of the policy head's input (the last hidden layer). Layers applied to
                    every entity (arch "entity") count each entity of each observation as one sample
    srank_frac      srank / min(samples, width): comparable between widths
    srank_value{,_frac}   the same for the value head's input, if it has its own trunk
    params          trainable parameters
    """
    obs = obs.reshape(-1, obs.shape[-1])
    if len(obs) > MAX_SAMPLES:
        obs = obs[torch.linspace(0, len(obs) - 1, MAX_SAMPLES, device=obs.device).long()]
    with _captured(model) as (acts, heads):
        model(obs)

    out: dict[str, float] = {}
    counts = {"l": 0, "v": 0}
    dormant = units = 0
    for name, a in acts.items():
        d = dormant_units(a)
        kind = "v" if name.startswith("value_trunk") else "l"
        out[f"{prefix}dormant/{kind}{counts[kind]}"] = d.float().mean().item()
        counts[kind] += 1
        dormant, units = dormant + int(d.sum()), units + d.numel()
    if units:
        out[f"{prefix}dormant_frac"] = dormant / units

    ranked = {"srank": heads.get("policy_head")}
    if getattr(model, "value_trunk", None) is not None:
        ranked["srank_value"] = heads.get("value_head")
    for key, z in ranked.items():
        if z is not None:
            z = z.flatten(0, -2)  # (samples, width)
            rank = effective_rank(z)
            out[f"{prefix}{key}"] = float(rank)
            out[f"{prefix}{key}_frac"] = rank / min(z.shape)
    out[f"{prefix}params"] = float(param_count(model))
    return out
