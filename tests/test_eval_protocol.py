"""Evaluation protocol v1 for comparison runs (issue #29), end to end on
real headless Games."""
import csv
import json
import os
from unittest import mock

from tests import require_training_stack

require_training_stack()

from game import Game  # noqa: E402
from game import game_eval  # noqa: E402
from game.game_car import Car  # noqa: E402
from game.game_loop import EVAL_EPISODE_COLUMNS, EVAL_ROUND_COLUMNS  # noqa: E402
from game.game_spawn import spawn_problems  # noqa: E402
from tests.test_run_isolation import SeededGameTestCase  # noqa: E402

ROUND_EVERY = 20  # learning steps; BUDGET is 60, so rounds at 20, 40, 60


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class EvalProtocolTestCase(SeededGameTestCase):

    def make_comparison(self, run_dir, seed=1, **env):
        env.setdefault("REWARD_DESIGN", "D1")
        game = self.make_run(run_dir, seed, **env)
        game.EVAL_EVERY_STEPS = ROUND_EVERY
        return game

    def train(self, game):
        with mock.patch("builtins.print"):
            game.run()
        return game

    def rounds(self, run_dir):
        return read_csv(os.path.join(run_dir, "logs", "eval_metrics.csv"))

    def episodes(self, run_dir):
        return read_csv(os.path.join(run_dir, "logs", "eval_episodes.csv"))

    def manifest(self, run_dir):
        with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as f:
            return json.load(f)


class EvaluationStartsGameTest(EvalProtocolTestCase):

    def test_ten_valid_starts_identical_across_runs_and_seeds(self):
        a = self.make_comparison("run_a", seed=1)
        b = self.make_comparison("run_b", seed=2)

        self.assertEqual(len(a.eval_starts), game_eval.NUM_STARTS)
        self.assertEqual(a.eval_starts, b.eval_starts)
        x0, y0 = a.track.starting_position
        for x, y, rotation in a.eval_starts:
            car = Car(x, y, a.track, rotation)
            self.assertEqual(spawn_problems(car, a.track), [])
            self.assertLessEqual(abs(x - x0), 5)
            self.assertLessEqual(abs(y - y0), 5)
            self.assertLessEqual(abs(rotation - a.track.starting_rotation), 5)
        # Not all the spawn itself.
        self.assertEqual(len(set(a.eval_starts)), game_eval.NUM_STARTS)

    def test_each_evaluation_episode_starts_from_its_start(self):
        game = self.make_comparison("run")
        poses = []
        run_episode = game._run_episode

        def record(*args, **kwargs):
            poses.append((game.car.x, game.car.y))
            return run_episode(*args, **kwargs)

        with mock.patch.object(game, "_run_episode", record), \
                mock.patch("builtins.print"):
            game.evaluate()

        self.assertEqual(poses, [(x, y) for x, y, _ in game.eval_starts])


class EvaluationScheduleTest(EvalProtocolTestCase):

    def test_rounds_land_on_learning_step_multiples_and_the_budget(self):
        self.train(self.make_comparison("run"))

        rounds = self.rounds("run")
        self.assertEqual([int(r["step"]) for r in rounds], [20, 40, 60])
        episodes = self.episodes("run")
        self.assertEqual(len(episodes), 3 * game_eval.NUM_STARTS)
        self.assertEqual([int(r["start"]) for r in episodes[:10]],
                         list(range(10)))
        self.assertEqual({int(r["step"]) for r in episodes}, {20, 40, 60})

    def test_mid_episode_rounds_leave_training_untouched(self):
        # Same seed, rounds at different steps: training logs must match,
        # so pausing an episode for a round resumed it exactly. D2 reads the
        # shared track signals, so it also checks they are restored.
        for design in ("D1", "D2"):
            with self.subTest(design=design):
                often_dir, rare_dir = f"often-{design}", f"rare-{design}"
                self.train(self.make_comparison(often_dir, seed=4,
                                                REWARD_DESIGN=design))
                rare = self.make_comparison(rare_dir, seed=4,
                                            REWARD_DESIGN=design)
                rare.EVAL_EVERY_STEPS = 1000
                self.train(rare)

                for name in ("training_metrics.csv", "episode_rewards.csv"):
                    with open(os.path.join(often_dir, "logs", name), "rb") as f:
                        often = f.read()
                    with open(os.path.join(rare_dir, "logs", name), "rb") as f:
                        self.assertEqual(f.read(), often, name)
                self.assertEqual(len(self.rounds(often_dir)), 3)
                self.assertEqual(len(self.rounds(rare_dir)), 1)

    def test_comparison_runs_do_not_stop_early(self):
        game = self.make_comparison("run")
        game.EARLY_STOP_LAPS = 0  # would stop an ordinary run at once

        self.train(game)

        self.assertEqual(game.agent.step_count, self.BUDGET)
        self.assertEqual(self.manifest("run")["stop_reason"], "budget")

    def test_a_round_interrupted_by_ctrl_c_runs_again_on_resume(self):
        game = self.make_comparison("run")
        with mock.patch.object(game, "_evaluate_protocol",
                               side_effect=KeyboardInterrupt), \
                mock.patch("builtins.print"):
            game.run()
        self.assertEqual(game.agent.step_count, ROUND_EVERY)

        self.train(self.make_comparison("run"))

        self.assertEqual([int(r["step"]) for r in self.rounds("run")],
                         [20, 40, 60])


class EvaluationEpisodeTest(EvalProtocolTestCase):

    def test_outcome_columns_and_round_summary(self):
        game = self.make_comparison("run")
        with mock.patch("builtins.print"):
            game.evaluate()
        game.close()

        episodes = self.episodes("run")
        self.assertEqual(list(episodes[0]),
                         ["episode", "step", "start"] + EVAL_EPISODE_COLUMNS)
        for row in episodes:
            self.assertIn(row["termination"],
                          ("success", "crash", "stall", "truncation"))
            self.assertLessEqual(int(row["steps"]), game.MAX_STEPS_PER_EPISODE)
            self.assertLessEqual(0.0, float(row["min_ray_distance"]))
            self.assertLessEqual(float(row["min_ray_distance"]), 1.0)
        rounds = self.rounds("run")
        self.assertEqual(len(rounds), 1)
        for column in EVAL_ROUND_COLUMNS + ["new_best", "mean_checkpoints"]:
            self.assertIn(column, rounds[0])
        self.assertEqual(int(rounds[0]["episodes"]), game_eval.NUM_STARTS)
        crashes = sum(r["termination"] == "crash" for r in episodes)
        self.assertAlmostEqual(float(rounds[0]["crash_rate"]),
                               crashes / len(episodes))

    def test_episode_ends_at_three_laps_with_lap_times(self):
        # Every step passes one checkpoint and nothing crashes, so lap k
        # ends on pass 1 + k * n, and each lap takes n steps.
        game = self.make_comparison("run")
        game.MAX_STEPS_PER_EPISODE = 1000
        n = len(game.checkpoints)
        with mock.patch.object(Car, "count_checkpoint_passes",
                               lambda self, checkpoints, index: 1), \
                mock.patch.object(Car, "check_collisions",
                                  lambda self, grid: False), \
                mock.patch("builtins.print"):
            game.evaluate()
        game.close()

        for row in self.episodes("run"):
            self.assertEqual(row["termination"], "success")
            self.assertEqual(int(row["steps"]), 1 + 3 * n)
            self.assertEqual(int(row["laps"]), 3)
            self.assertEqual(float(row["completion"]), 1.0)
            self.assertEqual(row["lap_times"], f"{n};{n};{n}")
        summary = self.rounds("run")[0]
        self.assertEqual(float(summary["success_rate"]), 1.0)
        self.assertEqual(float(summary["mean_lap_time"]), n)

    def test_comfort_columns_follow_the_actions(self):
        game = self.make_comparison("run")
        actions = iter([3, 4] * 1000)
        with mock.patch.object(game.agent, "choose_action",
                               lambda state, greedy=False: next(actions)), \
                mock.patch("builtins.print"):
            game.evaluate()
        game.close()

        for row in self.episodes("run"):
            steps = int(row["steps"])
            # Left, right, left, ...: every step after the first changes the
            # action and reverses the steering; the throttle never moves.
            expected = (steps - 1) * 100 / steps
            self.assertAlmostEqual(float(row["action_change_rate"]), expected,
                                   places=3)
            self.assertAlmostEqual(float(row["steering_reversal_rate"]),
                                   expected, places=3)
            self.assertEqual(float(row["throttle_reversal_rate"]), 0.0)


class ProtocolIdentityTest(EvalProtocolTestCase):

    def test_manifest_records_the_protocol_version(self):
        self.train(self.make_comparison("comparison"))
        self.train(self.make_run("ordinary", seed=1))

        self.assertEqual(self.manifest("comparison")["eval_protocol"],
                         game_eval.PROTOCOL_VERSION)
        self.assertIsNone(self.manifest("ordinary")["eval_protocol"])

    def test_comparison_run_resumes_without_reward_design(self):
        game = self.make_comparison("run")
        with mock.patch.object(game, "_run_episode",
                               side_effect=KeyboardInterrupt), \
                mock.patch("builtins.print"):
            game.run()

        resumed = self.make_run("run")  # no REWARD_DESIGN: the manifest's

        self.assertEqual(resumed.eval_protocol, game_eval.PROTOCOL_VERSION)

    def test_mixing_protocols_is_refused(self):
        self.train(self.make_run("ordinary", seed=1))
        with self.assertRaises(SystemExit):
            self.make_comparison("ordinary")

        # Without a run directory the checkpoint catches it.
        game = self.make_game()
        game.save_model(write_history=False)
        game.close()
        with open(os.path.join("logs", "eval_metrics.csv"), "rb") as f:
            eval_log = f.read()
        with mock.patch.dict(os.environ, {"REWARD_DESIGN": "D1"}), \
                self.assertRaises(SystemExit):
            Game()
        # Refused before touching the ordinary run's logs.
        self.assertEqual(os.listdir("logs").count("eval_metrics.csv"), 1)
        self.assertFalse([name for name in os.listdir("logs")
                          if ".old" in name])
        with open(os.path.join("logs", "eval_metrics.csv"), "rb") as f:
            self.assertEqual(f.read(), eval_log)

    def test_ordinary_runs_keep_the_old_evaluation_log(self):
        game = self.make_run("run", seed=1)
        self.train(game)

        self.assertIsNone(game.eval_protocol)
        self.assertFalse(os.path.exists(
            os.path.join("run", "logs", "eval_episodes.csv")))
        self.assertEqual(list(self.rounds("run")[0]), [
            "episode", "step", "mean_reward", "mean_checkpoints",
            "min_checkpoints", "mean_laps", "min_laps", "new_best"])
