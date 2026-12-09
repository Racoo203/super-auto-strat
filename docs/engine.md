# The game, the engine and the environment

[← Documentation home](../README.md#documentation)

How the game is played: [game-rules.md](game-rules.md). How the engine, the environment and the agent
connect: [architecture.md](architecture.md).

## Install and play

The game itself needs only Python 3.10+. The RL stack (Python 3.13) is pinned in `pyproject.toml`
and `uv.lock`:

```
uv sync                                   # or, in a conda/venv env:
python -m pip install -r requirements.txt # generated from uv.lock

python main.py                            # play in the terminal
python -m pytest                          # tests
```

## Use the engine from code (e.g. an agent)

```python
from sap.game import Game

game = Game(seed=0)
game.start("Rauls")
game.buy_pet(0)            # 0-based indexes
game.buy_pet(1, target=0)  # stack onto the same pet at position 0 (3 copies -> Lv2, 6 -> Lv3)
game.combine(1, 0)         # stack two team pets of the same kind
game.freeze_pet(2)         # keep shop pet 3 through rerolls and into next round
game.buy_item(0, pet_idx=0)  # food: eaten, or held as a perk
result = game.end_turn()   # fights, updates lives/wins, opens the next store
print(result.outcome, game.lives, game.wins)
```

Pet abilities live in `sap/abilities.py` (one decorated function per pet), food in `sap/items.py`,
perks in `sap/perks.py`. The content pack is `config.PACK` (default Turtle Pack). Rules: [game-rules.md](game-rules.md).
How abilities fire: [architecture.md](architecture.md#how-an-ability-fires).

Invalid actions raise `sap.errors.ActionError` and leave the state unchanged.

## The Gymnasium environment

```python
import gymnasium as gym
import sap.env  # registers SuperAutoStrat-v0

env = gym.make("SuperAutoStrat-v0")
obs, info = env.reset(seed=0)
done = False
while not done:
    action = env.action_space.sample(mask=info["action_mask"].astype("int8"))
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

With sb3-contrib, `MaskablePPO("MlpPolicy", env)` picks up `env.action_masks()` automatically.
The action, observation and reward layout is in
[architecture.md](architecture.md#layer-2-the-environment-sapenv), and self-play (ghosts) in
[architecture.md](architecture.md#self-play-with-ghosts).

The environment renders itself as text: `gym.make("SuperAutoStrat-v0", render_mode="ansi")` and
`env.render()` (or `render_mode="human"` to print every step).

Training the bundled PPO agent on it: [training.md](training.md).
