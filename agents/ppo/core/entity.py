"""Entity encoder: the observation as a set of pets and items instead of one flat vector.

  obs  ->  one token per slot (team, shop pets, shop items) + a globals token
       ->  transformer encoder: every token sees every other one
       ->  (..., N_TOKENS, width), each token the embedding of that entity in this state

The same pet MLP reads every team and shop slot, so what it learns about a species holds wherever the
pet stands. A learned embedding per slot says where that is, and a team/shop embedding on which side.
The globals token has no slot of its own: after the encoder it is the pooled embedding of the state.

The blocks come from observation_layout(), so they follow any change to the observation. There is no
dropout or other randomness, and train() and eval() compute the same thing: PPO compares log-probs
from the rollout with new ones on the same states.
"""

import torch
from torch import nn
from torch.nn import functional as F

from sap import config
from sap.env.observation import OBS_SIZE, observation_layout

N_HEADS = 4
# Observation block -> slots in it, in token order. The globals token comes last.
SLOTS = {
    "team": config.TEAM_SIZE,
    "shop_pets": config.MAX_STORE_PET_SLOTS,
    "shop_items": config.MAX_STORE_ITEM_SLOTS,
}


def _token_slices() -> dict[str, slice]:
    start, out = 0, {}
    for name, n in (*SLOTS.items(), ("globals", 1)):
        out[name] = slice(start, start + n)
        start += n
    return out


TOKENS = _token_slices()  # name -> its tokens, along the token dimension
N_TOKENS = TOKENS["globals"].stop


def _block_mlp(n_features: int, width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(n_features, width), nn.ReLU(), nn.Linear(width, width))


class EncoderLayer(nn.Module):
    """Pre-norm transformer layer: x + attention(norm(x)), then x + MLP(norm(x)), the MLP widening 4x.

    Not nn.TransformerEncoderLayer: that one switches to another implementation in eval mode, and its
    activation isn't a module, so the diag/* hooks (diagnostics.py) would miss it."""

    def __init__(self, width: int, n_heads: int = N_HEADS, expansion: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, expansion * width)
        self.act = nn.ReLU()
        self.down = nn.Linear(expansion * width, width)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x).unflatten(-1, (3, self.n_heads, -1))     # (..., tokens, 3, heads, d)
        q, k, v = qkv.transpose(-2, -4).unbind(-3)                 # (..., heads, tokens, d) each
        out = F.scaled_dot_product_attention(q, k, v)
        return self.attn_out(out.transpose(-2, -3).flatten(-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attn_norm(x))
        return x + self.down(self.act(self.up(self.mlp_norm(x))))


class EntityEncoder(nn.Module):
    """obs (..., OBS_SIZE) -> token embeddings (..., N_TOKENS, width), in TOKENS order."""

    def __init__(self, width: int = 128, n_layers: int = 2, n_heads: int = N_HEADS):
        super().__init__()
        self.ranges = observation_layout()
        block = {name: (self.ranges[name][1] - self.ranges[name][0]) // n for name, n in SLOTS.items()}
        n_globals = self.ranges["globals"][1] - self.ranges["globals"][0]
        self.pet_mlp = _block_mlp(block["team"], width)  # team and shop pets: the same fields
        self.item_mlp = _block_mlp(block["shop_items"], width)
        self.globals_mlp = _block_mlp(n_globals, width)
        # about unit length, whatever the width
        self.slot_embed = nn.Parameter(torch.randn(sum(SLOTS.values()), width) * width**-0.5)
        self.team_embed = nn.Parameter(torch.randn(width) * width**-0.5)
        self.shop_embed = nn.Parameter(torch.randn(width) * width**-0.5)
        self.layers = nn.Sequential(*(EncoderLayer(width, n_heads) for _ in range(n_layers)))
        self.norm = nn.LayerNorm(width)

    def blocks(self, obs: torch.Tensor, name: str) -> torch.Tensor:
        """(..., slots, features): the observation block `name`, one row per slot."""
        start, end = self.ranges[name]
        return obs[..., start:end].unflatten(-1, (SLOTS.get(name, 1), -1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        pets = self.pet_mlp(torch.cat([self.blocks(obs, "team"), self.blocks(obs, "shop_pets")], dim=-2))
        team, shop = pets.split([SLOTS["team"], SLOTS["shop_pets"]], dim=-2)
        entities = torch.cat([
            team + self.team_embed, shop + self.shop_embed, self.item_mlp(self.blocks(obs, "shop_items")),
        ], dim=-2) + self.slot_embed
        x = torch.cat([entities, self.globals_mlp(self.blocks(obs, "globals"))], dim=-2)
        return self.norm(self.layers(x))


def make_encoder(n_states: int, hidden: tuple[int, ...]) -> tuple[EntityEncoder, int]:
    """(encoder, width) from run.hidden: the width, once per transformer layer."""
    if not hidden or len(set(hidden)) != 1:
        raise ValueError("arch 'entity' needs run.hidden to list its width once per transformer layer, e.g. "
                         f"[128, 128] for 2 layers of width 128; got {list(hidden)}")
    width = hidden[0]
    if width < N_HEADS or width % N_HEADS:
        raise ValueError(f"arch 'entity' needs a width divisible by its {N_HEADS} attention heads; got {width}")
    if n_states != OBS_SIZE:
        raise ValueError(f"arch 'entity' reads SapEnv observations ({OBS_SIZE} features); got {n_states}")
    return EntityEncoder(width, len(hidden)), width
