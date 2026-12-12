"""`python -m agents.ppo.expert`: the code lives in agents/ppo/analysis/expert.py.

Thin entry point with a short name, like the others here (agents/ppo/distill.py).
"""

import sys

if __name__ == "__main__":  # run the real module as __main__
    import runpy

    runpy.run_module("agents.ppo.analysis.expert", run_name="__main__", alter_sys=True)
elif __name__ != "__mp_main__":  # a plain import gets the real module (monkeypatching included)
    from agents.ppo.analysis import expert as _impl

    sys.modules[__name__] = _impl
