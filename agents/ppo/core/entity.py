"""Entity encoder and pointer head: the observation as a set of pets and items instead of one flat vector.

  obs  ->  one token per slot (team, shop pets, shop items) + a globals token
       ->  transformer encoder: every token sees every other one
       ->  (..., N_TOKENS, width), each token the embedding of that entity in this state
       ->  each action's logit from the tokens of the slots it names (PointerHead)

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
from sap.env.actions import ACTIONS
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
POOLED = "globals"  # the token that stands for the whole state
# Action kind -> the blocks its arguments a and b (sap/env/actions.py) index; None if it has no such argument.
OPERANDS = {
    "buy_pet": ("shop_pets", "team"),
    "buy_item": ("shop_items", "team"),
    "sell": ("team", None),
    "combine": ("team", "team"),
    "move": ("team", "team"),
    "freeze_pet": ("shop_pets", None),
    "freeze_item": ("shop_items", None),
    "reroll": (None, None),
    "end_turn": (None, None),
}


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


def _small_init(layer: nn.Linear) -> nn.Linear:
    """Outputs near 0, so the first policy is close to uniform over the legal actions."""
    nn.init.orthogonal_(layer.weight, gain=0.01)
    nn.init.zeros_(layer.bias)
    return layer


def value_layer(width: int) -> nn.Linear:
    return _small_init(nn.Linear(width, 1))


class SlotScore(nn.Module):
    """One linear score per listed slot of a block: (..., N_TOKENS, width) -> (..., len(index))."""

    def __init__(self, width: int, block: str, index: list[int]):
        super().__init__()
        self.tokens = TOKENS[block]
        self.register_buffer("index", torch.tensor(index), persistent=False)
        self.out = _small_init(nn.Linear(width, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out(z[..., self.tokens, :]).squeeze(-1)[..., self.index]


class PairScore(nn.Module):
    """One score per listed ordered pair (a, b): an MLP on the two tokens side by side. Its first layer is
    split into one matrix per token (the same function), so each token goes through it only once."""

    def __init__(self, width: int, block_a: str, block_b: str, pairs: list[tuple[int, int]]):
        super().__init__()
        self.tokens_a, self.tokens_b = TOKENS[block_a], TOKENS[block_b]
        a, b = zip(*pairs)
        self.register_buffer("a", torch.tensor(a), persistent=False)
        self.register_buffer("b", torch.tensor(b), persistent=False)
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width, bias=False)
        self.act = nn.ReLU()
        self.out = _small_init(nn.Linear(width, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        first = self.first(z[..., self.tokens_a, :])[..., self.a, :]
        second = self.second(z[..., self.tokens_b, :])[..., self.b, :]
        return self.out(self.act(first + second)).squeeze(-1)


class PointerHead(nn.Module):
    """Token embeddings -> one logit per action, in ACTIONS order, each read off the slots it names:

      buy_pet(s, t), buy_item(i, t), combine(a, b), move(a, b)   the ordered pair of tokens
      buy_pet(s, None), into a free slot                         the shop pet and the pooled state
      sell(t), freeze_pet(s), freeze_item(i)                     that slot's token
      reroll, end_turn                                           the pooled state

    Every kind has its own weights, shared by all its actions."""

    def __init__(self, width: int, actions: list[tuple] = ACTIONS):
        super().__init__()
        groups: dict[str, list[int]] = {}  # kind (+ "_free" when its b is missing) -> action ids
        for i, (kind, _, b) in enumerate(actions):
            free = OPERANDS[kind][1] is not None and b is None
            groups.setdefault(kind + "_free" * free, []).append(i)
        self.scores = nn.ModuleDict()
        for name, ids in groups.items():
            args = [(a or 0, b or 0) for _, a, b in (actions[i] for i in ids)]  # the pooled state is slot 0 of its block
            block_a, block_b = OPERANDS[actions[ids[0]][0]]
            if block_b is None:
                self.scores[name] = SlotScore(width, block_a or POOLED, [a for a, _ in args])
            else:
                self.scores[name] = PairScore(width, block_a, POOLED if name.endswith("_free") else block_b, args)
        # position of each action in the groups' concatenated scores
        order = torch.tensor([i for ids in groups.values() for i in ids]).argsort()
        self.register_buffer("order", order, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([score(z) for score in self.scores.values()], dim=-1)[..., self.order]


def make_pointer_head(width: int, n_actions: int) -> PointerHead:
    if n_actions != len(ACTIONS):
        raise ValueError(f"arch 'entity' scores the {len(ACTIONS)} actions of SapEnv; got {n_actions}")
    return PointerHead(width)
