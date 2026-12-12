"""`python -m agents.ppo.sweep`: the code lives in agents/ppo/cli/sweep.py.

Thin entry point kept so the documented command and `import agents.ppo.sweep` keep working.
"""

import sys

if __name__ == "__main__":  # run the real module as __main__, exactly as before the move
    import runpy

    runpy.run_module("agents.ppo.cli.sweep", run_name="__main__", alter_sys=True)
elif __name__ != "__mp_main__":  # a plain import gets the real module (monkeypatching included)
    from agents.ppo.cli import sweep as _impl

    sys.modules[__name__] = _impl
