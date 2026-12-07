import os

# Seeded runs need cuBLAS's fixed workspace (game_run.seed_everything sets
# it), and cuBLAS reads it on first use. Tests share one process, so set it
# before any test touches the GPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def require_training_stack():
    """Skip the calling test module when torch is missing.

    Call it at module level before importing torch or `game.Game`: the
    geometry tests need only pygame and numpy (#24), so they still run in an
    environment without the training stack.
    """
    import unittest

    try:
        import torch  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("needs torch (the training stack)")


def require_report_stack():
    """Skip the calling test module when pandas or matplotlib (needed only
    by the comparison report, scripts/report.py) is missing."""
    import unittest

    try:
        import matplotlib  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        raise unittest.SkipTest(
            "needs pandas and matplotlib (the comparison report)")
