"""The simulation package.

`Game` (the training loop, in `game_loop`) needs torch and the DDQN agent, so
it is loaded on first access rather than here: importing a geometry module
such as `game.game_grid` runs this file, and must not pull in the training
stack (#24).
"""


def __getattr__(name):
    if name == "Game":
        from .game_loop import Game
        return Game
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
