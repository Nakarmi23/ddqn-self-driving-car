"""A real headless training run with a tiny budget, for the runner tests:
`main.py` with short episodes, a short warm-up and frequent evaluation
rounds (the budget itself comes from TRAIN_STEPS, set by the runner).

TINY_INTERRUPT: a run directory suffix; that run is interrupted (as by
Ctrl+C) after its first training episode, so it stays "running".
"""
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from game import Game  # noqa: E402


def main():
    game = Game()
    game.MAX_STEPS_PER_EPISODE = 40
    game.EVAL_EVERY_STEPS = 20
    game.SAVE_EVERY = 1
    game.agent.WARMUP_TRANSITIONS = game.agent.batch_size
    interrupt = os.environ.get("TINY_INTERRUPT")
    if interrupt and os.environ["RUN_DIR"].endswith(interrupt):
        finish_episode = game._finish_episode

        def interrupted(*args, **kwargs):
            finish_episode(*args, **kwargs)
            raise KeyboardInterrupt

        game._finish_episode = interrupted
    game.run()


if __name__ == "__main__":
    main()
