from .game_track import Track
from .game_car import Car
from .game_spawn import spawn_problems
from .game_eval import EvalResult, is_better, meets_lap_target, summarize
from . import game_eval
from . import game_run
from . import reward as reward_designs
from .track_signals import ProgressTracker, heading_error, wall_ttc
import pygame
import math
import numpy as np
import torch
from ai.ddqn_agent import DDQNAgent
from utils.csv_logger import CsvLogger
from typing import Dict, List, Optional
import copy
import dataclasses
import glob
import json
import os


def _env_flag(name):
    """Boolean env var: 1/true/yes/on (any case) is true; unset, empty or
    0/false/no/off is false; anything else is an error."""
    value = os.environ.get(name, "").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return True
    raise SystemExit(f"{name}={os.environ[name]!r}: expected 1/0, true/false, yes/no or on/off")


def _env_positive_int(name, default):
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise SystemExit(f"{name}={os.environ[name]!r}: expected a positive integer")
    return number


def _env_nonnegative_int(name):
    """Optional non-negative integer env var: None when unset or empty."""
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise SystemExit(f"{name}={os.environ[name]!r}: expected a non-negative integer")
    return number


def _env_json_object(name):
    """Optional env var holding a JSON object: None when unset or empty."""
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        raise SystemExit(f"{name}={os.environ[name]!r}: expected a JSON object")
    return parsed


TERMINATION_CRASH = game_eval.TERMINATION_CRASH
TERMINATION_STALL = game_eval.TERMINATION_STALL
TERMINATION_TRUNCATION = game_eval.TERMINATION_TRUNCATION
TERMINATION_SUCCESS = game_eval.TERMINATION_SUCCESS  # evaluation episodes only


@dataclasses.dataclass
class EpisodeStats:
    """How one episode went. `termination` is None when it was cut short
    (window closed, or the training budget ran out mid-episode)."""
    reward: float = 0.0
    steps: int = 0
    checkpoints_passed: int = 0
    quit_requested: bool = False
    termination: Optional[str] = None
    speed_sum: float = 0.0  # |v| summed over steps
    # Per reward component of the active design, summed over steps (the
    # episode log turns a design's FACTORS into per-step means).
    components: Dict[str, float] = dataclasses.field(default_factory=dict)
    # Per step, for evaluation outcomes (game_eval.episode_outcome).
    actions: List[int] = dataclasses.field(default_factory=list)
    speeds: List[float] = dataclasses.field(default_factory=list)
    min_ray_distance: float = 1.0  # normalised, over every step's rays
    start_line_steps: List[int] = dataclasses.field(default_factory=list)

    @property
    def mean_speed(self):
        return self.speed_sum / self.steps if self.steps else 0.0


# Evaluation-episode outcome columns (game_eval.EpisodeOutcome), and the
# round summary columns comparison runs add to eval_metrics.csv.
EVAL_EPISODE_COLUMNS = [
    "termination", "steps", "reward", "checkpoints_passed", "laps",
    "completion", "lap_times", "mean_speed", "max_speed", "min_ray_distance",
    "action_change_rate", "steering_reversal_rate", "throttle_reversal_rate"]
EVAL_ROUND_COLUMNS = [
    "episodes", "crash_rate", "stall_rate", "success_rate", "mean_completion",
    "min_completion", "mean_lap_time", "mean_speed", "max_speed",
    "min_ray_distance", "action_change_rate", "steering_reversal_rate",
    "throttle_reversal_rate"]


class Game:
    # The reward lives in game/reward/ (one module per reward design); Game
    # only builds each step's snapshot. D1 is docs/adr/0001-progress-led-reward.md.
    SAVE_EVERY = 10
    # Paths relative to the run directory (RUN_DIR), or to the working
    # directory when no run directory is given.
    LOG_DIR = "logs"
    MAX_STEPS_PER_EPISODE = 3000
    STALL_LIMIT = 1000  # steps without passing a checkpoint before giving up
    CHECKPOINT_LATEST_PATH = "models/checkpoint_latest.pt"
    CHECKPOINT_HISTORY_DIR = "models/history"
    BEST_MODEL_PATH = "models/best.pt"
    KEEP_HISTORY_COUNT = 5
    TOP_N = 20
    RECENT_N = 50
    # Training budget in learning steps (agent.step_count): run() stops
    # when it is spent. Also sets the epsilon and PER beta schedules.
    TOTAL_TRAIN_STEPS = 1_000_000
    # Fraction of the budget over which epsilon decays linearly 1.0 -> min.
    EPSILON_DECAY_FRACTION = 0.4
    FPS_CAP = 60  # only applied when drawing every step (watch mode)
    # Greedy evaluation (epsilon 0, no storing or learning): EVAL_EPISODES
    # episodes after every EVAL_EVERY-th training episode, once warm-up is
    # over. The best round, by checkpoints passed, goes to BEST_MODEL_PATH.
    # One episode: the spawn is fixed, the physics deterministic and greedy
    # actions an argmax, so further episodes would replay it exactly. Raise
    # it only once evaluation starts vary.
    EVAL_EVERY = 50
    EVAL_EPISODES = 1
    # Stop training once every episode of an evaluation round completes this
    # many laps (the "working model" bar). None disables the early stop.
    EARLY_STOP_LAPS = 2
    # Comparison runs (REWARD_DESIGN given at launch) use evaluation protocol
    # v1 (game_eval, issue #29) instead of the three settings above: a round
    # every EVAL_EVERY_STEPS learning steps plus one when the budget is
    # spent, from game_eval.NUM_STARTS fixed evaluation starts, three-lap
    # episodes, and no early stop.
    EVAL_EVERY_STEPS = game_eval.ROUND_EVERY_STEPS

    def __init__(self):
        # Display modes, from env vars:
        # - default: draw every step, capped at FPS_CAP (watchable).
        # - RENDER_EVERY=N (N > 1): draw every Nth step, no frame cap.
        # - HEADLESS=1: no window, never draw, no frame cap. Fastest.
        self.headless = _env_flag("HEADLESS")
        self.render_every = _env_positive_int("RENDER_EVERY", 1)
        if self.headless:
            # Override, not setdefault: a pre-set real driver would still
            # open a (never drawn, unresponsive) window.
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        self.frame_cap = (None if self.headless or self.render_every > 1
                          else self.FPS_CAP)
        self.total_steps = 0  # environment steps this process, for render_every

        # Run identity (issue #27), from env vars:
        # - SEED=N fixes every source of randomness (game_run.seed_everything).
        # - RUN_DIR=path keeps this run's logs, models and manifest.json in
        #   that directory. Pointing at it again resumes the run; SEED and
        #   TRACK_TEMPLATE then default to the manifest's and must match it.
        # Without RUN_DIR, logs/ and models/ in the working directory are used.
        self.run_dir = os.environ.get("RUN_DIR", "").strip() or None
        manifest = (game_run.read_manifest(self.run_dir)
                    if self.run_dir else None)
        self.seed = _env_nonnegative_int("SEED")
        self.track_name = os.environ.get("TRACK_TEMPLATE")
        # Reward design (issue #28): REWARD_DESIGN (default D1) and one of
        # its named configs, REWARD_CONFIG (default "default").
        design_id = os.environ.get("REWARD_DESIGN", "").strip().upper() or None
        config_name = os.environ.get("REWARD_CONFIG", "").strip() or None
        # REWARD_CONSTANTS: a JSON object of constants that override the
        # named config's (the runner's sweep configs, issue #35).
        overrides = _env_json_object("REWARD_CONSTANTS")
        # TRAIN_STEPS: the training budget in learning steps (default
        # TOTAL_TRAIN_STEPS). A resumed run must give its budget again:
        # _start_manifest and run() refuse another.
        budget = _env_positive_int("TRAIN_STEPS", None)
        # Choosing a design makes this a comparison run, evaluated on the
        # versioned protocol (issue #29); without one, as before.
        self.eval_protocol = (game_eval.PROTOCOL_VERSION
                              if design_id is not None else None)
        if manifest is not None:
            self.eval_protocol = self._manifest_eval_protocol(
                manifest, design_id is not None)
            self.seed = self._matching_manifest_value(
                manifest, "seed", "SEED", self.seed)
            self.track_name = self._matching_manifest_value(
                manifest, "track", "TRACK_TEMPLATE", self.track_name)
            # A manifest from before reward designs is a D1 default run.
            design_id = self._matching_manifest_value(
                manifest, "reward_design", "REWARD_DESIGN", design_id,
                missing=reward_designs.DEFAULT_DESIGN)
            config_name = self._matching_manifest_value(
                manifest, "reward_config", "REWARD_CONFIG", config_name,
                missing=reward_designs.DEFAULT_CONFIG)
            overrides = self._matching_manifest_value(
                manifest, "reward_overrides", "REWARD_CONSTANTS", overrides,
                missing={})
        if budget is not None:
            # Before the agent is built: the epsilon and PER beta schedules
            # are spread over the budget.
            self.TOTAL_TRAIN_STEPS = budget
        self.reward_overrides = dict(overrides or {})
        if self.track_name is None:
            self.track_name = "template5"
        try:
            design, self.reward_config_name, self.reward_config = (
                reward_designs.resolve(design_id, config_name))
            self.reward_config.update(self.reward_overrides)
            self.reward_design = design(self.reward_config)
        except ValueError as error:
            raise SystemExit(
                f"REWARD_DESIGN/REWARD_CONFIG/REWARD_CONSTANTS: {error}")
        if (manifest is not None and "reward_constants" in manifest
                and manifest["reward_constants"] != self.reward_config):
            # The config's constants changed in code since the run started:
            # resuming would train one run on two rewards.
            raise SystemExit(
                f"{design.ID} config {self.reward_config_name!r} is now "
                f"{self.reward_config}, but the run started with "
                f"{manifest['reward_constants']} "
                f"({game_run.manifest_path(self.run_dir)})")
        if self.seed is not None:
            # Before anything random: the networks' initial weights included.
            game_run.seed_everything(self.seed)
        self.checkpoint_latest_path = self._path(self.CHECKPOINT_LATEST_PATH)
        self.checkpoint_history_dir = self._path(self.CHECKPOINT_HISTORY_DIR)
        self.best_model_path = self._path(self.BEST_MODEL_PATH)
        log_dir = self._path(self.LOG_DIR)

        pygame.init()
        self.width, self.height = 1000, 600
        self.surface = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.steps_since_checkpoint = 0
        self.episode = 0
        self.top_rewards = [0]
        self.recent_rewards = [0]

        self.track = Track(self.surface, self.track_name)
        self.progress_tracker = ProgressTracker(self.track.centreline)
        self._reset_game_state()
        self._check_spawn()
        self.eval_starts = (self._evaluation_starts()
                            if self.eval_protocol is not None else None)
        # Learning step of the last scheduled evaluation round (comparison
        # runs); saved in checkpoints so an interrupted round runs again.
        self.last_eval_step = 0
        self._checkpoint_budget = None  # the loaded checkpoint's, if any
        self.agent = self._make_agent(log_dir)

        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.checkpoint_latest_path), exist_ok=True)
        os.makedirs(self.checkpoint_history_dir, exist_ok=True)

        self.load_model()
        self.best_eval = self._load_best_eval()

        # After the checkpoint checks, so a refused launch leaves the logs
        # as they were (a header change would move a log aside).
        # One column per reward component of the active design, prefixed so
        # they can't clash with the fixed columns.
        self.episode_log = CsvLogger(
            os.path.join(log_dir, "episode_rewards.csv"),
            ["episode", "reward", "steps", "epsilon", "termination",
             "checkpoints_passed", "mean_speed"]
            + [f"reward_{name}" for name in self.reward_design.COMPONENTS])
        self.q_value_log = CsvLogger(os.path.join(log_dir, "q_value_metrics.csv"), [
            "episode", "mean_online_q", "std_online_q", "mean_delta_q", "max_delta_q"])
        eval_columns = ["episode", "step", "mean_reward", "mean_checkpoints",
                        "min_checkpoints", "mean_laps", "min_laps"]
        self.eval_episode_log = None
        if self.eval_protocol is not None:
            # One row per evaluation episode, and the round summary.
            self.eval_episode_log = CsvLogger(
                os.path.join(log_dir, "eval_episodes.csv"),
                ["episode", "step", "start", *EVAL_EPISODE_COLUMNS])
            eval_columns += EVAL_ROUND_COLUMNS
        self.eval_log = CsvLogger(os.path.join(log_dir, "eval_metrics.csv"),
                                  eval_columns + ["new_best"])

    def _make_agent(self, log_dir):
        """DDQNAgent for a single-reward design (D1–D5); the thresholded
        lexicographic agent for a design with reward channels (D6)."""
        kwargs = dict(
            epsilon_decay_steps=int(self.TOTAL_TRAIN_STEPS * self.EPSILON_DECAY_FRACTION),
            beta_anneal_steps=self.TOTAL_TRAIN_STEPS, log_dir=log_dir)
        state_size = len(self.car.get_state()) + 2
        if self.reward_design.CHANNELS is None:
            return DDQNAgent(state_size, 9, **kwargs)
        # Imported here so a D1–D5 run never loads it.
        from ai.lexicographic_agent import LexicographicDDQNAgent
        return LexicographicDDQNAgent(
            state_size, 9, threshold=self.reward_design.threshold, **kwargs)

    def _path(self, relative):
        """`relative` inside the run directory, or as is without one."""
        return os.path.join(self.run_dir, relative) if self.run_dir else relative

    def _matching_manifest_value(self, manifest, key, env_name, value,
                                 missing=None):
        """The manifest's `key` (`missing` if it has none) when the env var
        is unset, else `value`, which must equal it: a run directory belongs
        to one run."""
        recorded = manifest.get(key, missing)
        if value is None:
            return recorded
        if value != recorded:
            raise SystemExit(
                f"{env_name}={value!r} does not match {key}={recorded!r} "
                f"in {game_run.manifest_path(self.run_dir)}")
        return value

    def _manifest_eval_protocol(self, manifest, comparison_requested):
        """The resumed run's evaluation protocol: the manifest's (None for an
        ordinary run, or one from before protocols), which must be this
        code's version, and a comparison run when a design was given."""
        recorded = manifest.get("eval_protocol")
        if comparison_requested and recorded is None:
            raise SystemExit(
                f"REWARD_DESIGN starts a comparison run (evaluation protocol "
                f"{game_eval.PROTOCOL_VERSION}), but "
                f"{game_run.manifest_path(self.run_dir)} is an ordinary run; "
                f"resume it without REWARD_DESIGN, or use a separate RUN_DIR")
        if recorded is not None and recorded != game_eval.PROTOCOL_VERSION:
            raise SystemExit(
                f"{game_run.manifest_path(self.run_dir)} was evaluated on "
                f"protocol {recorded!r}, this code runs protocol "
                f"{game_eval.PROTOCOL_VERSION}; its outcomes can't be mixed")
        return recorded

    def _new_manifest(self):
        return game_run.new_manifest(
            self.seed, self.TOTAL_TRAIN_STEPS, self.track_name,
            self.reward_design.ID, self.reward_config_name, self.reward_config,
            eval_protocol=self.eval_protocol,
            reward_overrides=self.reward_overrides)

    def _start_manifest(self):
        """Write the manifest when the run starts, or check a resumed run
        against it. No-op without a run directory."""
        if not self.run_dir:
            return
        manifest = game_run.read_manifest(self.run_dir)
        if manifest is None:
            game_run.write_manifest(self.run_dir, self._new_manifest())
        elif manifest["budget"] != self.TOTAL_TRAIN_STEPS:
            raise SystemExit(
                f"Training budget {self.TOTAL_TRAIN_STEPS} does not match "
                f"budget={manifest['budget']} in "
                f"{game_run.manifest_path(self.run_dir)}")

    def _finish_manifest(self, stop_reason):
        if not self.run_dir:
            return
        manifest = game_run.read_manifest(self.run_dir)
        if manifest is None:
            # Deleted mid-run: write a fresh one rather than lose the
            # finished status (its started_at is now unknown).
            manifest = self._new_manifest()
            manifest["started_at"] = None
        game_run.write_manifest(
            self.run_dir, game_run.mark_finished(manifest, stop_reason))

    def _run_finished(self):
        if not self.run_dir:
            return True  # nothing to record without a manifest
        manifest = game_run.read_manifest(self.run_dir)
        return (manifest is not None
                and manifest["status"] == game_run.STATUS_FINISHED)

    def _should_render(self):
        return not self.headless and self.total_steps % self.render_every == 0

    def _logs(self):
        logs = [self.episode_log, self.q_value_log, self.eval_log,
                self.agent.training_log]
        if self.eval_episode_log is not None:
            logs.append(self.eval_episode_log)
        return logs

    def _budget_spent(self):
        return self.agent.step_count >= self.TOTAL_TRAIN_STEPS

    def run(self):
        """Train until the step budget is spent, an evaluation meets the
        early-stop bar, or the window is closed / Ctrl+C is pressed. Every
        way out saves the same checkpoint. With a run directory, the manifest
        is written at the start and marked finished at the budget or the
        early stop; an interrupted run stays "running"."""
        self._start_manifest()
        if (self._checkpoint_budget is not None
                and self._checkpoint_budget != self.TOTAL_TRAIN_STEPS):
            # Without a run directory there is no manifest to catch this, and
            # the epsilon and beta schedules would change mid-run.
            raise SystemExit(
                f"Training budget {self.TOTAL_TRAIN_STEPS} does not match "
                f"budget={self._checkpoint_budget} in "
                f"{self.checkpoint_latest_path}; set TRAIN_STEPS to match, "
                f"or use a separate RUN_DIR")
        if self.run_dir and self._run_finished():
            # Finished at the budget or the early stop: rerunning the same
            # command (a sweep script, say) must not train it further.
            print(f"Run in {self.run_dir} already finished, nothing to do.")
            self.close()
            return
        if self._budget_spent():
            # A resumed run that already spent its budget: nothing to train,
            # and its final policy was scored when the budget ran out. Unless
            # it was interrupted during that final round, before its manifest
            # said finished (a finished one returned above): then score it
            # now, so it can be finished.
            if not self.run_dir:
                print(f"Training budget of {self.TOTAL_TRAIN_STEPS} learning "
                      f"steps already spent, nothing to do.")
            else:
                try:
                    if self.evaluate() is not None:
                        self._finish_manifest("budget")
                except KeyboardInterrupt:
                    print("\nInterrupted.")
            self.close()
            return

        stop_reason = None  # set when the run finishes, not when it's cut off
        try:
            while not self._budget_spent():
                completed_episode = self.episode
                stats = self._run_episode()
                if stats.quit_requested:
                    break
                if self._budget_spent():
                    # Cut short by the budget: not logged, like an
                    # interrupted episode (its length and reward would read
                    # as an early crash). The loop ends and the final round
                    # below scores the policy, once.
                    continue
                self._finish_episode(stats)

                # Comparison runs evaluate on learning steps instead, from
                # inside the episode (_run_episode), and never stop early.
                if (self.eval_protocol is None
                        and completed_episode % self.EVAL_EVERY == 0
                        and not self.agent.is_warming_up()):
                    result = self.evaluate()
                    if result is None:  # window closed mid-evaluation
                        break
                    if (self.EARLY_STOP_LAPS is not None
                            and meets_lap_target(result, self.EARLY_STOP_LAPS)):
                        print(f"Every evaluation episode completed "
                              f"{self.EARLY_STOP_LAPS}+ laps, stopping.")
                        stop_reason = "early_stop"
                        break
            else:
                print(f"Training budget of {self.TOTAL_TRAIN_STEPS} "
                      f"learning steps reached, stopping.")
                # Score the final policy too, so the episodes since the last
                # scheduled round can still produce best.pt.
                if self.evaluate() is not None:
                    stop_reason = "budget"
        except KeyboardInterrupt:
            # Ctrl+C (how headless runs are stopped) is handled like closing
            # the window. save_model writes atomically, so an interrupt that
            # lands mid-save still leaves the previous checkpoint intact.
            print("\nInterrupted, saving checkpoint...")

        # An interrupted episode isn't logged; save so the next run resumes
        # at this same (unfinished) episode number.
        self.save_model(write_history=False)
        if stop_reason is not None:
            # Only after the final save, so a kill in between leaves the run
            # "running" (resumable) rather than "finished" with a stale
            # checkpoint.
            self._finish_manifest(stop_reason)
        self.close()

    def close(self):
        for log in self._logs():
            log.close()
        pygame.quit()

    def evaluate(self):
        """Run an evaluation round of greedy episodes and record how far they
        got: EVAL_EPISODES from the spawn, or in a comparison run one from
        each evaluation start under protocol v1 (_evaluate_protocol).

        Nothing is stored or learned and epsilon is left alone, so training
        resumes exactly where it was. The round is logged to eval_metrics.csv
        and, if it beats the best so far (game_eval.is_better), saved to
        BEST_MODEL_PATH. Returns the EvalResult, or None if the window was
        closed mid-round (that round is discarded).
        """
        if self.eval_protocol is not None:
            return self._evaluate_protocol()
        episodes = []
        for _ in range(self.EVAL_EPISODES):
            stats = self._run_episode(training=False)
            if stats.quit_requested:
                return None
            episodes.append((stats.reward, stats.checkpoints_passed))

        result = summarize(episodes, len(self.checkpoints))
        new_best = is_better(result, self.best_eval)
        print(f"Eval after episode {self.episode - 1} | "
              f"Mean reward: {result.mean_reward:.2f} | "
              f"Checkpoints: mean {result.mean_checkpoints:.1f}, "
              f"min {result.min_checkpoints} | "
              f"Laps: mean {result.mean_laps:.1f}, min {result.min_laps}"
              + (" | new best" if new_best else ""))
        self.eval_log.log(
            self.episode - 1, self.agent.step_count, f"{result.mean_reward:.2f}",
            f"{result.mean_checkpoints:.4f}", result.min_checkpoints,
            f"{result.mean_laps:.4f}", result.min_laps, int(new_best))
        if new_best:
            self.best_eval = result
            self._save_best(result)
        return result

    def _evaluate_protocol(self):
        """Evaluation protocol v1 (game_eval, issue #29): one greedy episode
        from each evaluation start, ending on LAP_TARGET laps, crash, stall
        or MAX_STEPS_PER_EPISODE. Each episode's driving outcome goes to
        eval_episodes.csv and the round summary to eval_metrics.csv; the
        best round is still chosen and saved by checkpoints passed."""
        num_checkpoints = len(self.checkpoints)
        outcomes = []
        for start in self.eval_starts:
            self._reset_game_state(start)
            stats = self._run_episode(training=False,
                                      lap_target=game_eval.LAP_TARGET)
            if stats.quit_requested:
                return None
            outcomes.append(game_eval.episode_outcome(
                stats.termination, stats.reward, stats.checkpoints_passed,
                num_checkpoints, stats.actions, stats.speeds,
                stats.min_ray_distance, stats.start_line_steps))

        result = summarize([(o.reward, o.checkpoints_passed) for o in outcomes],
                           num_checkpoints)
        summary = game_eval.summarize_round(outcomes)
        new_best = is_better(result, self.best_eval)
        lap_time = ("-" if summary.mean_lap_time is None
                    else f"{summary.mean_lap_time:.1f}")
        print(f"Eval at step {self.agent.step_count} | "
              f"Completion: mean {summary.mean_completion:.2f}, "
              f"min {summary.min_completion:.2f} | "
              f"Crash {summary.crash_rate:.0%}, stall {summary.stall_rate:.0%}, "
              f"success {summary.success_rate:.0%} | Lap time: {lap_time}"
              + (" | new best" if new_best else ""))
        for index, outcome in enumerate(outcomes):
            self.eval_episode_log.log(
                self.episode - 1, self.agent.step_count, index,
                outcome.termination, outcome.steps, f"{outcome.reward:.2f}",
                outcome.checkpoints_passed, outcome.laps,
                f"{outcome.completion:.4f}",
                ";".join(str(t) for t in outcome.lap_times),
                f"{outcome.mean_speed:.4f}", f"{outcome.max_speed:.4f}",
                f"{outcome.min_ray_distance:.4f}",
                f"{outcome.action_change_rate:.4f}",
                f"{outcome.steering_reversal_rate:.4f}",
                f"{outcome.throttle_reversal_rate:.4f}")
        self.eval_log.log(
            self.episode - 1, self.agent.step_count, f"{result.mean_reward:.2f}",
            f"{result.mean_checkpoints:.4f}", result.min_checkpoints,
            f"{result.mean_laps:.4f}", result.min_laps,
            summary.episodes, f"{summary.crash_rate:.4f}",
            f"{summary.stall_rate:.4f}", f"{summary.success_rate:.4f}",
            f"{summary.mean_completion:.4f}", f"{summary.min_completion:.4f}",
            "" if summary.mean_lap_time is None
            else f"{summary.mean_lap_time:.4f}",
            f"{summary.mean_speed:.4f}", f"{summary.max_speed:.4f}",
            f"{summary.min_ray_distance:.4f}",
            f"{summary.action_change_rate:.4f}",
            f"{summary.steering_reversal_rate:.4f}",
            f"{summary.throttle_reversal_rate:.4f}", int(new_best))
        if new_best:
            self.best_eval = result
            self._save_best(result)
        return result

    def _evaluation_starts(self):
        """The protocol's evaluation starts around this track's spawn, each
        a valid spawn (game_spawn.spawn_problems)."""
        def is_valid(x, y, rotation):
            car = Car(x, y, self.track, rotation)
            return not spawn_problems(car, self.track)
        x, y = self.track.starting_position
        return game_eval.evaluation_starts(
            x, y, self.track.starting_rotation, is_valid)

    def _round_due(self):
        """Whether a scheduled evaluation round (comparison runs) is due: the
        learning steps reached a multiple of EVAL_EVERY_STEPS since the last
        one. The round at the budget is run() 's final round."""
        steps = self.agent.step_count
        return (self.eval_protocol is not None and not self._budget_spent()
                and steps // self.EVAL_EVERY_STEPS
                > self.last_eval_step // self.EVAL_EVERY_STEPS)

    def _scheduled_round(self):
        """Run a scheduled round in the middle of a training episode, which
        then carries on exactly where it was paused. False if the window was
        closed during the round."""
        paused = self._env_state()
        result = self.evaluate()
        self._restore_env_state(paused)
        if result is None:
            return False
        self.last_eval_step = self.agent.step_count
        return True

    def _env_state(self):
        """Everything an episode in progress keeps outside _run_episode."""
        return {
            "car": self.car,
            "score": self.score,
            "current_checkpoint_index": self.current_checkpoint_index,
            "checkpoint_flags": [(cp.is_active, cp.is_passed)
                                 for cp in self.checkpoints],
            "reward_design": copy.deepcopy(self.reward_design),
            "progress_tracker": copy.deepcopy(self.progress_tracker),
            "steps_since_checkpoint": self.steps_since_checkpoint,
            "consecutive_checkpoints": self.consecutive_checkpoints,
            "current_velocity": self.current_velocity,
            "highest_speed": self.highest_speed,
        }

    def _restore_env_state(self, state):
        state = dict(state)
        for cp, (active, passed) in zip(self.checkpoints,
                                        state.pop("checkpoint_flags")):
            cp.is_active, cp.is_passed = active, passed
        for name, value in state.items():
            setattr(self, name, value)

    @staticmethod
    def _atomic_torch_save(obj, path):
        """Write to a temp file then rename over `path`, so an interrupt or
        crash mid-write never leaves a truncated checkpoint behind."""
        tmp_path = path + ".tmp"
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)

    def _run_episode(self, training=True, lap_target=None):
        """Step the environment until the episode ends.

        Returns an EpisodeStats. With training=False (greedy evaluation)
        actions are argmax and no experience is stored or learned from. With
        a `lap_target`, the episode also ends (termination "success") once
        that many laps are completed. In a comparison run a training episode
        pauses for an evaluation round whenever one is due. A
        training episode also ends once the step budget is spent (termination
        None: it is cut short, not logged). Every way an episode can end
        (crash, stall timeout, max steps, budget) falls through to the single
        _reset_game_state() call at the bottom, so the next episode always
        starts from a clean reset.
        """
        state = self._get_state()
        stats = EpisodeStats(components=dict.fromkeys(
            self.reward_design.COMPONENTS, 0.0))

        num_checkpoints = len(self.checkpoints)
        while stats.steps < self.MAX_STEPS_PER_EPISODE:
            if self.handle_events():
                stats.quit_requested = True
                return stats
            # Checked before the step, so a round runs at the learning step
            # it is due on, also when that step ended the last episode or a
            # resumed run was interrupted during the round.
            if training and self._round_due() and not self._scheduled_round():
                stats.quit_requested = True
                return stats

            action = self.agent.choose_action(state, greedy=not training)
            self._apply_action(action)

            before = reward_designs.CarPose.of(self.car)
            self.car.update()
            projection, progress_delta = self.progress_tracker.update(
                self.car.x, self.car.y)

            # A pass is a forward crossing: from the previous checkpoint's
            # side of the line to the other (issue #19). One step can cross
            # several lines where checkpoints are close or share an end.
            passes = self.car.count_checkpoint_passes(
                self.checkpoints, self.current_checkpoint_index)
            if passes:
                stats.checkpoints_passed += passes
                self.steps_since_checkpoint = 0
                for _ in range(passes):
                    if self.current_checkpoint_index == 0:
                        # Steps into the episode, counting this one.
                        stats.start_line_steps.append(stats.steps + 1)
                    self._handle_checkpoint_passed(
                        self.checkpoints[self.current_checkpoint_index])
            else:
                self.steps_since_checkpoint += 1

            next_state = self._get_state()
            crashed = self.car.check_collisions(self.track.walls_grid)
            stalled = self.steps_since_checkpoint >= self.STALL_LIMIT
            episode_over = crashed or stalled

            # Terminal semantics:
            # - crash and stall timeout are both failures: the design's
            #   terminal penalty, stored with done=True. The stall is a true
            #   terminal state because steps_since_checkpoint / STALL_LIMIT
            #   is part of the observation, so the agent can see the deadline
            #   coming.
            # - hitting MAX_STEPS_PER_EPISODE is truncation: no penalty and
            #   done=False, so the target still bootstraps from next_state.
            reward, components = self.reward_design.step(
                self._snapshot(before, passes, crashed, stalled,
                               projection, progress_delta))
            stats.reward += reward
            for name, value in components.items():
                stats.components[name] += value
            stats.speed_sum += abs(self.car.vel)
            stats.actions.append(action)
            stats.speeds.append(abs(self.car.vel))
            stats.min_ray_distance = min(
                stats.min_ray_distance,
                *(d / length for d, length in self.car.closest_ray_distances))

            if training:
                # A design with reward channels (D6) trains its agent on
                # them; the scalar reward is then only logged.
                channels = self.reward_design.channel_rewards(components)
                self.agent.store_experience(
                    state, action, reward if channels is None else channels,
                    next_state, episode_over)

            rendering = self._should_render()
            if rendering:
                self.render(stats.reward, evaluating=not training)

            state = next_state
            stats.steps += 1
            self.total_steps += 1

            if training:
                self.agent.learn()

            if self.frame_cap:
                self.clock.tick(self.frame_cap)

            if episode_over:
                stats.termination = (TERMINATION_CRASH if crashed
                                     else TERMINATION_STALL)
                if rendering:
                    self.screen_flash()
                break
            if (lap_target is not None and game_eval.laps_completed(
                    stats.checkpoints_passed, num_checkpoints) >= lap_target):
                stats.termination = TERMINATION_SUCCESS
                break
            if training and self._budget_spent():
                break
        else:
            stats.termination = TERMINATION_TRUNCATION

        # Single reset path for every way an episode can end.
        self._reset_game_state()
        return stats

    def _snapshot(self, before, passes, crashed, stalled, projection,
                  progress_delta):
        """The step as the reward design sees it; call after the checkpoint
        and collision checks. `projection` and `progress_delta` are this
        step's ProgressTracker.update(): the shared track signals are
        computed here, once, never inside a design."""
        car = self.car
        active = self.checkpoints[self.current_checkpoint_index]
        return reward_designs.StepSnapshot(
            before=before,
            after=reward_designs.CarPose.of(car),
            max_vel=car.max_vel,
            ray_hits=tuple(car.closest_ray_distances),
            checkpoints_passed=passes,
            crashed=crashed,
            stalled=stalled,
            checkpoint_distance=active.distance_to(car.front.x, car.front.y),
            checkpoint_heading_error=self._angle_to_checkpoint(),
            track_progress=self.progress_tracker.progress,
            track_progress_delta=progress_delta,
            lane_offset=projection.lane_offset,
            centreline_heading_error=heading_error(
                car.angle, projection.tangent),
            wall_ttc=wall_ttc(car.front_ray_hits(), car.angle,
                              (car.x - before.x, car.y - before.y)),
        )

    def _episode_component(self, stats, name):
        """A component's episode-log value: its sum over the episode's steps,
        or its per-step mean for a design's FACTORS (D5's gates), whose sum
        would only measure episode length."""
        value = stats.components[name]
        if name in self.reward_design.FACTORS:
            return value / stats.steps if stats.steps else 0.0
        return value

    def _finish_episode(self, stats):
        """Bookkeeping for a completed episode: stats, logs, saving."""
        episode_reward = stats.reward
        print(
            f"Episode {self.episode} | Total Reward: {episode_reward:.2f} | "
            f"Steps: {stats.steps} | {stats.termination}")

        self.recent_rewards.append(episode_reward)
        if len(self.recent_rewards) > self.TOP_N:
            self.recent_rewards = self.recent_rewards[-self.RECENT_N:]

        self.top_rewards.append(episode_reward)
        self.top_rewards = sorted(self.top_rewards, reverse=True)[
            :self.TOP_N]

        self.episode_log.log(
            self.episode, f"{episode_reward:.2f}", stats.steps,
            f"{self.agent.epsilon:.4f}", stats.termination,
            stats.checkpoints_passed, f"{stats.mean_speed:.4f}",
            *(f"{self._episode_component(stats, name):.4f}"
              for name in self.reward_design.COMPONENTS))

        if self.episode % 50 == 0 and len(self.agent.memory) >= 50:
            sample = np.random.choice(
                len(self.agent.memory), 50, replace=False)
            states = self.agent.memory.states[sample]

            online_q = self.agent.predict_batch(
                self.agent.online_net, states)
            target_q = self.agent.predict_batch(
                self.agent.target_net, states)
            if online_q.ndim == 3:
                # D6's (n, heads, actions): log the progress head, whose
                # scale is comparable to the other designs' Q-values (the
                # safety head lives in [-1, τ]).
                online_q, target_q = online_q[:, -1], target_q[:, -1]
            delta_q = np.abs(online_q - target_q)

            mean_online_q = np.mean(online_q)
            std_online_q = np.std(online_q)
            mean_delta_q = np.mean(delta_q)
            max_delta_q = np.max(delta_q)

            self.q_value_log.log(
                self.episode, f"{mean_online_q:.4f}", f"{std_online_q:.4f}",
                f"{mean_delta_q:.4f}", f"{max_delta_q:.4f}")

        completed_episode = self.episode
        self.episode += 1

        # Saved after incrementing so the checkpoint records the next episode
        # to run, not the one just finished.
        if completed_episode % self.SAVE_EVERY == 0:
            self.save_model()

    def _angle_to_checkpoint(self):
        """Signed angle in radians, wrapped to [-pi, pi), between the car's
        heading and the direction from the car's front to the active
        checkpoint. 0 means the car points straight at it.

        Car.update() moves the car along rotate((0, vel), angle), i.e.
        direction (-sin a, cos a), whose screen-space atan2 is angle + pi/2.
        """
        checkpoint = self.checkpoints[self.current_checkpoint_index]
        heading = self.car.angle + math.pi / 2
        dx = checkpoint.center.x - self.car.front.x
        dy = checkpoint.center.y - self.car.front.y
        desired = math.atan2(dy, dx)
        return (desired - heading + math.pi) % (2 * math.pi) - math.pi

    def _check_spawn(self):
        """Refuse a track whose spawn is not a clean start: on or near a
        checkpoint (the pass would count on step 1 without the car moving,
        issue #8), not facing checkpoint 0 from the last lap segment, or
        touching a wall. `python -m scripts.check_spawns` checks every template."""
        problems = spawn_problems(self.car, self.track)
        if problems:
            raise ValueError(
                f"Bad spawn {self.track.starting_position} on track "
                f"{self.track_name}: " + "; ".join(problems))

    def _reset_game_state(self, start=None):
        """Fresh episode with the car at `start` (x, y, rotation in degrees),
        or at the track's spawn."""
        if start is None:
            start = (*self.track.starting_position, self.track.starting_rotation)
        x, y, rotation = start
        self.car = Car(x, y, self.track, rotation)
        self.score = 0
        self.current_checkpoint_index = 0
        self.checkpoints = self.track.checkpoints
        for cp in self.checkpoints:
            cp.is_active = cp.is_passed = False
        self.checkpoints[0].is_active = True
        self.reward_design.reset()
        self.progress_tracker.reset(self.car.x, self.car.y)
        self.steps_since_checkpoint = 0

        self.consecutive_checkpoints = 0
        self.current_velocity = 0.0
        self.highest_speed = 0.0

    def _get_state(self):
        return np.array(self.car.get_state() + [self.current_checkpoint_index / len(self.track.checkpoints)] + [min(self.steps_since_checkpoint / self.STALL_LIMIT, 1.0)], dtype=np.float32)

    def handle_events(self):
        """Pump the pygame event queue. Returns True if the window was closed."""
        quit_requested = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_requested = True
        return quit_requested

    def _apply_action(self, action):
        if action == 0:
            return
        mapping = {
            1: (self.car.accelerate, 1),
            2: (self.car.accelerate, -1),
            3: (self.car.turn, -1),
            4: (self.car.turn, 1),
            5: ((self.car.accelerate, self.car.turn), (1, -1)),
            6: ((self.car.accelerate, self.car.turn), (1, 1)),
            7: ((self.car.accelerate, self.car.turn), (-1, -1)),
            8: ((self.car.accelerate, self.car.turn), (-1, 1)),
        }
        if action in mapping:
            funcs, args = mapping[action]
            if isinstance(funcs, tuple):
                for f, a in zip(funcs, args):
                    f(a)
            else:
                funcs(args)

    def _handle_checkpoint_passed(self, checkpoint):
        self.current_velocity = self.car.vel
        self.highest_speed = max(
            self.highest_speed, abs(self.current_velocity))

        self.consecutive_checkpoints += 1

        checkpoint.is_active = False
        checkpoint.is_passed = True
        self.current_checkpoint_index = (
            self.current_checkpoint_index + 1) % len(self.checkpoints)
        self.checkpoints[self.current_checkpoint_index].is_active = True

    def screen_flash(self):
        flash = pygame.Surface((self.width, self.height))
        flash.fill((255, 255, 255))
        self.surface.blit(flash, (0, 0))
        pygame.display.flip()
        pygame.time.delay(10)

    def render(self, reward, evaluating=False):
        self.surface.fill('black')
        self._draw_text(f"Reward: {reward}", (10, 10), 36)
        if evaluating:
            self._draw_text("Greedy evaluation", (10, 40), 28, (255, 255, 0))
        self.track.render()
        self.car.draw(self.surface)
        self._draw_speedometer()
        pygame.display.flip()

    def save_model(self, write_history=True):
        """Save a resumable checkpoint.

        `next_episode` is the episode number training should resume at.
        History files are named after the last completed episode.
        """
        run_state = self._run_state()
        checkpoint = self.agent.export_state()
        checkpoint.update(run_state)
        self._atomic_torch_save(checkpoint, self.checkpoint_latest_path)
        # Keep the CSV logs on disk in step with the checkpoint.
        for log in self._logs():
            log.flush()

        if write_history:
            # History is a rollback point for the weights and counters; the
            # replay buffer (~16 MB at 100k) is only kept in the latest
            # checkpoint; restoring a history file refills it via warm-up.
            history = self.agent.export_state(include_buffer=False)
            history.update(run_state)
            history_path = os.path.join(
                self.checkpoint_history_dir, f"checkpoint_ep{self.episode - 1:06d}.pt")
            self._atomic_torch_save(history, history_path)
            self._prune_history()

    def _prune_history(self):
        checkpoints = sorted(glob.glob(os.path.join(
            self.checkpoint_history_dir, "checkpoint_ep*.pt")))
        for stale_checkpoint in checkpoints[:-self.KEEP_HISTORY_COUNT]:
            os.remove(stale_checkpoint)

    def _run_state(self):
        """Run counters saved alongside the agent state in every checkpoint,
        plus the random generators' state in a seeded run."""
        state = {
            "next_episode": self.episode,
            "top_rewards": self.top_rewards,
            "recent_rewards": self.recent_rewards,
            "seed": self.seed,
            "reward_design": self.reward_design.ID,
            "reward_config": self.reward_config_name,
            "reward_constants": self.reward_config,
            "budget": self.TOTAL_TRAIN_STEPS,
            "eval_protocol": self.eval_protocol,
            "last_eval_step": self.last_eval_step,
        }
        if self.seed is not None:
            state["rng_state"] = game_run.rng_state()
        return state

    def _save_best(self, result):
        """Write the current weights to BEST_MODEL_PATH with the evaluation
        that earned them and the track it ran on. Separate from
        checkpoint_latest.pt and never pruned; like a history file it has no
        replay buffer, and copying it over checkpoint_latest.pt resumes
        training from it."""
        best = self.agent.export_state(include_buffer=False)
        best.update(self._run_state())
        best.update({
            "track": self.track_name,
            "num_checkpoints": len(self.checkpoints),
            "eval": dataclasses.asdict(result),
        })
        self._atomic_torch_save(best, self.best_model_path)

    def _load_best_eval(self):
        """The EvalResult saved in BEST_MODEL_PATH, so a restarted run only
        replaces it with a better one. None if there is no best yet, it was
        earned on another track or checkpoint layout (checkpoint counts
        don't compare), or the file can't be read as one."""
        if not os.path.exists(self.best_model_path):
            return None
        # weights_only=False for the same reason as load_model: a trusted
        # file written locally by _save_best.
        best = torch.load(self.best_model_path, map_location=self.agent.device,
                          weights_only=False)
        if (best.get("track") != self.track_name
                or best.get("num_checkpoints") != len(self.checkpoints)):
            return None
        try:
            return EvalResult(**best["eval"])
        except (KeyError, TypeError) as error:
            # Written before EvalResult gained or lost a field: treat it as
            # no best yet rather than refusing to start.
            print(f"Ignoring the evaluation in {self.best_model_path} "
                  f"({error!r}); the next round becomes the best.")
            return None

    def load_model(self):
        if not os.path.exists(self.checkpoint_latest_path):
            return

        # weights_only=False: the checkpoint bundles the replay memory (numpy
        # arrays/scalars), which PyTorch >= 2.6's safe unpickler rejects. This
        # file is only ever written by save_model() locally, so it's trusted.
        checkpoint = torch.load(
            self.checkpoint_latest_path, map_location=self.agent.device,
            weights_only=False)
        if "seed" in checkpoint and checkpoint["seed"] != self.seed:
            # Without a run directory there is no manifest to catch this, and
            # resuming would quietly continue the other seed's run (its
            # rng_state included).
            raise SystemExit(
                f"SEED={self.seed!r} does not match seed="
                f"{checkpoint['seed']!r} in {self.checkpoint_latest_path}; "
                f"set SEED to match, or use a separate RUN_DIR")
        # Checkpoints from before reward designs were trained on D1 default.
        saved = (checkpoint.get("reward_design", reward_designs.DEFAULT_DESIGN),
                 checkpoint.get("reward_config", reward_designs.DEFAULT_CONFIG))
        if saved != (self.reward_design.ID, self.reward_config_name):
            raise SystemExit(
                f"REWARD_DESIGN={self.reward_design.ID!r} REWARD_CONFIG="
                f"{self.reward_config_name!r} do not match the "
                f"{saved[0]!r} {saved[1]!r} run in "
                f"{self.checkpoint_latest_path}; set them to match, or use a "
                f"separate RUN_DIR")
        if ("reward_constants" in checkpoint
                and checkpoint["reward_constants"] != self.reward_config):
            # Same config name, other constants (REWARD_CONSTANTS, or the
            # config edited in code): one run must not train on two rewards.
            raise SystemExit(
                f"{self.reward_design.ID} constants {self.reward_config} do "
                f"not match {checkpoint['reward_constants']} in "
                f"{self.checkpoint_latest_path}; set REWARD_CONSTANTS to "
                f"match, or use a separate RUN_DIR")
        if checkpoint.get("eval_protocol") != self.eval_protocol:
            # Older checkpoints are ordinary runs (no protocol).
            raise SystemExit(
                f"{self.checkpoint_latest_path} was evaluated on protocol "
                f"{checkpoint.get('eval_protocol')!r}, this run on "
                f"{self.eval_protocol!r} (REWARD_DESIGN given: a comparison "
                f"run); launch it the same way, or use a separate RUN_DIR")
        # Checked in run(), once the budget is final.
        self._checkpoint_budget = checkpoint.get("budget")
        self.agent.import_state(checkpoint)
        self.last_eval_step = checkpoint.get("last_eval_step", 0)
        if "next_episode" in checkpoint:
            self.episode = checkpoint["next_episode"]
        else:
            # Older checkpoints stored the last completed episode.
            self.episode = checkpoint["episode"] + 1
        self.top_rewards = checkpoint["top_rewards"]
        self.recent_rewards = checkpoint["recent_rewards"]
        if self.seed is not None and "rng_state" in checkpoint:
            # Continue the random streams where the checkpoint left them.
            game_run.set_rng_state(checkpoint["rng_state"])

    def _draw_text(self, text, pos, size, color=(255, 255, 255)):
        font = pygame.font.Font(None, size)
        surf = font.render(text, True, color)
        self.surface.blit(surf, pos)

    def _draw_speedometer(self):
        speed = abs(self.car.vel)
        ratio = speed/self.car.max_vel
        c = (self.width-80, self.height-80)
        r = 30
        pygame.draw.circle(self.surface, (50, 50, 50), c, r, 3)
        pygame.draw.arc(self.surface, (0, 255, 0),
                        (c[0]-r, c[1]-r, r*2, r*2), -math.pi/2, -math.pi/2+2*math.pi*ratio, 5)
        self._draw_text(f"{speed:.1f}", (c[0]-15, c[1]-10), 24)
