"""`python -m agents.ppo.league`: the code lives in agents/ppo/evaluation/league.py.

Thin entry point kept so the documented command and `import agents.ppo.league` keep working.
"""

import sys

if __name__ == "__main__":  # run the real module as __main__, exactly as before the move
    import runpy

    runpy.run_module("agents.ppo.evaluation.league", run_name="__main__", alter_sys=True)
elif __name__ != "__mp_main__":  # a plain import gets the real module (monkeypatching included)
    from agents.ppo.evaluation import league as _impl

    sys.modules[__name__] = _impl
