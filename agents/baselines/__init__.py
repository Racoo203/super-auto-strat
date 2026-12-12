"""Scripted (non-learning) players: fixed reference opponents for evaluation.

  base.py   Bot base class + action helpers (every bot implements agents.ppo.evaluation.evaluate.Policy)
  bots.py   greedy, stacker, buy_one
  search.py  search: beam search over a whole turn, scored by battles against ghosts
  registry.py  BOTS and make_bot: the bots by name
  labels.py  BotLabels: env wrapper that puts a bot's action for each state into info
  play.py   python -m agents.baselines.play --bot greedy --games 300 --seed 0 [--save-ghosts p.jsonl]
"""

from .base import BOT_SOURCE, Bot
from .bots import BuyOneBot, GreedyBot, StackerBot
from .labels import BotLabels
from .registry import BOTS, make_bot
from .search import SearchBot

__all__ = ["BOTS", "BOT_SOURCE", "Bot", "BotLabels", "BuyOneBot", "GreedyBot", "SearchBot", "StackerBot", "make_bot"]
