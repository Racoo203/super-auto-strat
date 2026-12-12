"""The turn-search bot guided by a network: the expert of expert iteration (expert.py).

GuidedSearchBot is SearchBot (agents/baselines/search.py) with its two hooks filled in by an actor-critic:

  action prior   the policy ranks the beam. Each action adds prior_weight * ln p(action) points to the cheap
                 estimate (attack + health and so on) of the node it leads to, with
                 p = (1 - explore) * policy + explore * uniform over the legal actions, so that an action the
                 policy never takes costs a bounded number of points and good ones can still get in.
  leaf bonus     the value head looks past the next battle. An end state's score becomes
                 battle score + value_weight * clip((V(end) - V(start of the plan)) / value_scale, +-value_clip).

Scale. The battle score is a mean outcome in [-1, 1]. V(s) is a discounted return: the sum of the rewards of
every battle still to come, so it is not in [-1, 1] and grows with the rounds left. Only differences between
end states of one turn matter. Subtracting V(start) leaves the choice alone and keeps the number small;
value_scale is the reward of a won battle (EnvConfig.win_reward), so a bonus of 1 * value_weight means "one more
battle won, now or later". The clip stops a wrong V from outvoting the battles. V(end) includes the coming battle,
which the battle score has already counted: value_weight says how much to trust the network, not a discount.
Many end states tie in the battles. SearchBot then prefers the stronger-looking team; with any value_weight above 0
V decides instead, so a badly trained value head makes the search worse even at a small weight.

What the network sees. The state at the end of the shop, before end-of-turn abilities and the battle: what
the policy sees when it ends the turn, so V was trained on such states. The copies are encoded as SapEnv
would encode them (sap/env/observation.py), the shop-action counter moved on by the plan's actions and the mask
built with the plan's last action. The copies draw their own luck (clone_game), so the network sees no more of
the future than the bot does. Calls are batched: one per beam level, one per set of end states compared.

Deterministic, like SearchBot, unless budget_ms is set. It plays as any other bot (Policy protocol):

    model, cfg, _ = load_checkpoint("runs/bc-search/checkpoints/best.pt", device="cpu")
    evaluate_benchmark(GuidedSearchBot(model, beam=4, k_ghosts=16), pool, 50)
"""

import numpy as np
import torch

from agents.baselines.search import Node, SearchBot
from sap.env.masking import action_mask
from sap.env.observation import encode_observation
from sap.game import Game

from ..config import EnvConfig


class GuidedSearchBot(SearchBot):
    """model         an ActorCritic; used where it is, never copied, so training it changes the bot
    prior_weight  points of the beam's estimate per nat of log-probability; 0 = no prior
    value_weight  battle-score points per won battle of difference in V; 0 = battles only
    explore       share of a uniform policy mixed into the prior, in (0, 1]
    value_scale   the return of one won battle (EnvConfig.win_reward)
    value_clip    largest difference in V that counts, in won battles
    search        SearchBot's own settings (beam, depth, k_ghosts, ghosts, budget_ms, seed)

    With both weights 0 it plans exactly like SearchBot."""

    name = "guided_search"

    def __init__(self, model, *, prior_weight: float = 1.0, value_weight: float = 0.2, explore: float = 0.05,
                 value_scale: float = 1.0, value_clip: float = 1.0, **search):
        super().__init__(**search)
        if prior_weight < 0 or value_weight < 0:
            raise ValueError("prior_weight and value_weight must be at least 0")
        if not 0 < explore <= 1 or value_scale <= 0 or value_clip <= 0:
            raise ValueError("explore must be in (0, 1], value_scale and value_clip above 0")
        self.model = model
        self.prior_weight, self.value_weight, self.explore = prior_weight, value_weight, explore
        self.value_scale, self.value_clip = value_scale, value_clip
        env = EnvConfig()  # until act() has seen the real env
        self._limits = (env.max_shop_actions, env.max_rounds)
        self._used = 0  # shop actions taken before the plan
        self._start = 0.0  # V where the plan starts

    def act(self, env, obs, mask) -> int:
        self._limits, self._used = (env.max_shop_actions, env.max_rounds), env.shop_actions
        return super().act(env, obs, mask)

    def plan(self, game: Game, last_action: int | None = None, *args, **kwargs):
        if self.value_weight:
            root = Node(game, (), (), last_action)
            self._start = float(self._ask([root])[1][0])
        return super().plan(game, last_action, *args, **kwargs)

    # --- SearchBot's hooks -------------------------------------------------------------------------
    def action_prior(self, nodes: list[Node]) -> np.ndarray | None:
        if not self.prior_weight:
            return None
        probs, _, masks = self._ask(nodes)
        mixed = (1 - self.explore) * probs + self.explore * masks / masks.sum(1, keepdims=True)
        return self.prior_weight * np.log(np.where(masks, mixed, 1.0))  # illegal: never read

    def leaf_bonus(self, nodes: list[Node]) -> list[float] | None:
        if not self.value_weight:
            return None
        gain = (self._ask(nodes)[1] - self._start) / self.value_scale
        return (self.value_weight * np.clip(gain, -self.value_clip, self.value_clip)).tolist()

    def _observation(self, node: Node) -> np.ndarray:
        max_actions, max_rounds = self._limits
        # a plan that uses up the last action ends the round at once: no policy ever sees that count
        used = min(self._used + len(node.actions), max_actions - 1)
        return encode_observation(node.game, used, max_actions, max_rounds)

    @torch.no_grad()
    def _ask(self, nodes: list[Node]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(masked action probabilities (B, A), V (B,), masks (B, A)) from one forward pass."""
        masks = np.stack([action_mask(n.game, n.last_action) for n in nodes])
        device = next(self.model.parameters()).device
        dist, value = self.model.distribution(
            torch.as_tensor(np.stack([self._observation(n) for n in nodes]), device=device),
            torch.as_tensor(masks, device=device))
        return dist.probs.double().cpu().numpy(), value.double().cpu().numpy(), masks
