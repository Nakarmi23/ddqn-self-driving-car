"""The training loop with a reward design plugged in (issue #28)."""
import csv
import json
import math
import os
from unittest import mock

from tests import require_training_stack

require_training_stack()

import torch  # noqa: E402
from game import Game  # noqa: E402
from game import reward  # noqa: E402
from game.game_car import Car  # noqa: E402
from game.reward.d1 import D1  # noqa: E402
from game.reward.d2 import D2  # noqa: E402
from game.reward.d3 import D3  # noqa: E402
from game.reward.d4 import D4  # noqa: E402
from game.reward.d5 import D5  # noqa: E402
from game.reward.d6 import D6  # noqa: E402
from ai.ddqn_agent import DDQNAgent  # noqa: E402
from ai.lexicographic_agent import LexicographicDDQNAgent  # noqa: E402
from game.track_signals import ProgressTracker, heading_error, wall_ttc  # noqa: E402
from tests.test_run_isolation import SeededGameTestCase  # noqa: E402

ALT_CONFIG = {**D1.CONFIGS["default"], "CHECKPOINT_BONUS": 25}


class RewardDesignGameTest(SeededGameTestCase):

    def train(self, run_dir, seed=None, **env):
        game = self.make_run(run_dir, seed, **env)
        with mock.patch("builtins.print"):
            game.run()
        return game

    def manifest(self, run_dir):
        with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as f:
            return json.load(f)

    def episode_rows(self, run_dir):
        path = os.path.join(run_dir, "logs", "episode_rewards.csv")
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def test_no_design_selected_is_d1_default(self):
        game = self.make_game()

        self.assertIsInstance(game.reward_design, D1)
        self.assertEqual(game.reward_config_name, "default")
        self.assertEqual(game.reward_design.config, D1.CONFIGS["default"])

    def test_design_and_config_constants_are_in_the_manifest(self):
        self.train("run", seed=1)

        manifest = self.manifest("run")
        self.assertEqual(manifest["reward_design"], "D1")
        self.assertEqual(manifest["reward_config"], "default")
        self.assertEqual(manifest["reward_constants"], D1.CONFIGS["default"])

    def test_selected_config_is_used_and_recorded(self):
        with mock.patch.dict(D1.CONFIGS, {"alt": ALT_CONFIG}):
            game = self.train("run", seed=1, REWARD_DESIGN="D1",
                              REWARD_CONFIG="alt")

        self.assertEqual(game.reward_design.config["CHECKPOINT_BONUS"], 25)
        self.assertEqual(self.manifest("run")["reward_config"], "alt")
        self.assertEqual(self.manifest("run")["reward_constants"], ALT_CONFIG)

    def test_unknown_design_or_config_is_refused(self):
        for env in ({"REWARD_DESIGN": "D9"}, {"REWARD_CONFIG": "nope"}):
            with self.assertRaises(SystemExit):
                self.make_run("run", **env)

    def test_episode_log_has_outcomes_and_component_sums(self):
        game = self.make_run("run", seed=2)
        game.STALL_LIMIT = 15  # make stalls happen next to crashes
        with mock.patch("builtins.print"):
            game.run()

        rows = self.episode_rows("run")
        self.assertTrue(rows)
        component_columns = [f"reward_{name}" for name in D1.COMPONENTS]
        self.assertEqual(
            list(rows[0]),
            ["episode", "reward", "steps", "epsilon", "termination",
             "checkpoints_passed", "mean_speed"] + component_columns)
        for row in rows:
            self.assertIn(row["termination"], ("crash", "stall", "truncation"))
            self.assertGreaterEqual(int(row["checkpoints_passed"]), 0)
            self.assertGreaterEqual(float(row["mean_speed"]), 0.0)
            self.assertLessEqual(float(row["mean_speed"]), 15.0)
            # Columns are rounded to 4 and 2 places.
            components = sum(float(row[c]) for c in component_columns)
            self.assertAlmostEqual(components, float(row["reward"]),
                                   delta=0.01 + 1e-4 * len(component_columns))
            terminal = float(row["reward_terminal"])
            if row["termination"] == "truncation":
                self.assertEqual(terminal, 0.0)
            else:
                self.assertLessEqual(terminal, -50.0)
        self.assertIn("stall", {row["termination"] for row in rows})

    def test_resuming_with_another_config_or_changed_constants_is_refused(self):
        game = self.make_run("run", seed=1)
        game.save_model()
        game._start_manifest()

        with mock.patch.dict(D1.CONFIGS, {"alt": ALT_CONFIG}), \
                self.assertRaises(SystemExit):
            self.make_run("run", REWARD_CONFIG="alt")
        with mock.patch.dict(D1.CONFIGS, {"default": ALT_CONFIG}), \
                self.assertRaises(SystemExit):
            self.make_run("run")
        self.assertEqual(self.make_run("run").reward_config_name, "default")

    def test_manifest_from_before_reward_designs_resumes_as_d1_default(self):
        game = self.make_run("run", seed=1)
        game._start_manifest()
        manifest = self.manifest("run")
        for key in ("reward_design", "reward_config", "reward_constants"):
            del manifest[key]
        with open(os.path.join("run", "manifest.json"), "w",
                  encoding="utf-8") as f:
            json.dump(manifest, f)

        resumed = self.make_run("run")

        self.assertIsInstance(resumed.reward_design, D1)
        with mock.patch.dict(D1.CONFIGS, {"alt": ALT_CONFIG}), \
                self.assertRaises(SystemExit):
            self.make_run("run", REWARD_CONFIG="alt")

    def test_without_a_run_directory_another_config_cannot_resume(self):
        self.make_game().save_model()

        with mock.patch.dict(D1.CONFIGS, {"alt": ALT_CONFIG}), \
                mock.patch.dict(os.environ, {"REWARD_CONFIG": "alt"}), \
                self.assertRaises(SystemExit):
            self.make_game()
        self.make_game()  # the same selection resumes

    def test_old_episode_log_is_set_aside_not_appended_to(self):
        os.makedirs("logs")
        old = os.path.join("logs", "episode_rewards.csv")
        with open(old, "w", newline="") as f:
            f.write("episode,reward,steps,epsilon\r\n0,1.00,5,1.0000\r\n")

        game = self.make_game()
        with mock.patch("builtins.print"):
            game.save_model()

        with open(os.path.join("logs", "episode_rewards.old1.csv"),
                  newline="") as f:
            self.assertEqual(f.read(),
                             "episode,reward,steps,epsilon\r\n0,1.00,5,1.0000\r\n")
        with open(old, newline="") as f:
            self.assertEqual(next(csv.reader(f))[4], "termination")


class GameComputesNoRewardTest(SeededGameTestCase):

    def test_every_stored_reward_comes_from_the_design(self):
        game = self.make_run("run", seed=4)
        returned = []

        class Constant(reward.RewardDesign):
            ID = "D1"
            COMPONENTS = D1.COMPONENTS
            CONFIGS = D1.CONFIGS

            def components(self, snapshot):
                values = dict.fromkeys(self.COMPONENTS, 0.0)
                values["progress"] = 0.25
                returned.append(0.25)
                return values

        game.reward_design = Constant(game.reward_config)
        stored = []
        store = game.agent.store_experience

        def record(state, action, value, next_state, done):
            stored.append(value)
            store(state, action, value, next_state, done)

        game.agent.store_experience = record
        with mock.patch("builtins.print"):
            game.run()

        self.assertTrue(stored)
        self.assertEqual(stored, [0.25] * len(stored))
        self.assertGreaterEqual(len(returned), len(stored))


class D2GameTest(SeededGameTestCase):
    """D2 end to end through a real headless Game (issue #30)."""

    manifest = RewardDesignGameTest.manifest
    episode_rows = RewardDesignGameTest.episode_rows

    def test_d2_trains_headless_and_logs_its_components(self):
        game = self.make_run("run", seed=3, REWARD_DESIGN="d2")
        game.STALL_LIMIT = 15  # make stalls happen next to crashes
        with mock.patch("builtins.print"):
            game.run()

        self.assertIsInstance(game.reward_design, D2)
        manifest = self.manifest("run")
        self.assertEqual(manifest["status"], "finished")
        self.assertEqual(manifest["reward_design"], "D2")
        self.assertEqual(manifest["reward_constants"], D2.CONFIGS["default"])
        rows = self.episode_rows("run")
        self.assertTrue(rows)
        self.assertEqual(list(rows[0])[-2:],
                         ["reward_progress", "reward_terminal"])
        base = D2.CONFIGS["default"]["CRASH_BASE"]
        severity = D2.CONFIGS["default"]["CRASH_SEVERITY"]
        for row in rows:
            components = (float(row["reward_progress"])
                          + float(row["reward_terminal"]))
            self.assertAlmostEqual(components, float(row["reward"]),
                                   delta=0.011)
            terminal = float(row["reward_terminal"])
            if row["termination"] == "stall":
                self.assertEqual(terminal, -base)
            elif row["termination"] == "crash":
                self.assertLessEqual(terminal, -base)
                self.assertGreaterEqual(terminal, -(base + severity))
            else:
                self.assertEqual(terminal, 0.0)
        self.assertIn("stall", {row["termination"] for row in rows})

    def test_resuming_d2_with_either_spelling_is_the_same_run(self):
        game = self.make_run("run", seed=1, REWARD_DESIGN="d2")
        game.save_model()
        game._start_manifest()

        self.assertIsInstance(
            self.make_run("run", REWARD_DESIGN="D2").reward_design, D2)
        self.assertIsInstance(self.make_run("run").reward_design, D2)
        with self.assertRaises(SystemExit):
            self.make_run("run", REWARD_DESIGN="D1")


class D3GameTest(SeededGameTestCase):
    """D3 end to end through a real headless Game (issue #31)."""

    manifest = RewardDesignGameTest.manifest
    episode_rows = RewardDesignGameTest.episode_rows

    def test_d3_trains_headless_and_logs_its_components(self):
        game = self.make_run("run", seed=3, REWARD_DESIGN="d3")
        game.STALL_LIMIT = 15  # make stalls happen next to crashes
        with mock.patch("builtins.print"):
            game.run()

        self.assertIsInstance(game.reward_design, D3)
        manifest = self.manifest("run")
        self.assertEqual(manifest["status"], "finished")
        self.assertEqual(manifest["reward_design"], "D3")
        self.assertEqual(manifest["reward_constants"], D3.CONFIGS["default"])
        rows = self.episode_rows("run")
        self.assertTrue(rows)
        columns = ["reward_tracking", "reward_lane", "reward_terminal"]
        self.assertEqual(list(rows[0])[-3:], columns)
        base = D3.CONFIGS["default"]["CRASH_BASE"]
        severity = D3.CONFIGS["default"]["CRASH_SEVERITY"]
        for row in rows:
            components = sum(float(row[c]) for c in columns)
            self.assertAlmostEqual(components, float(row["reward"]),
                                   delta=0.011 + 1e-4 * len(columns))
            self.assertLessEqual(float(row["reward_lane"]), 0.0)
            terminal = float(row["reward_terminal"])
            if row["termination"] == "stall":
                self.assertEqual(terminal, -base)
            elif row["termination"] == "crash":
                self.assertLessEqual(terminal, -base)
                self.assertGreaterEqual(terminal, -(base + severity))
            else:
                self.assertEqual(terminal, 0.0)
        self.assertIn("stall", {row["termination"] for row in rows})


class D4GameTest(SeededGameTestCase):
    """D4 end to end through a real headless Game (issue #32)."""

    manifest = RewardDesignGameTest.manifest
    episode_rows = RewardDesignGameTest.episode_rows

    def test_d4_trains_headless_and_logs_its_components(self):
        game = self.make_run("run", seed=3, REWARD_DESIGN="d4")
        with mock.patch("builtins.print"):
            game.run()

        self.assertIsInstance(game.reward_design, D4)
        manifest = self.manifest("run")
        self.assertEqual(manifest["status"], "finished")
        self.assertEqual(manifest["reward_design"], "D4")
        self.assertEqual(manifest["reward_constants"], D4.CONFIGS["default"])
        rows = self.episode_rows("run")
        self.assertTrue(rows)
        names = ["reward_" + name for name in D4.COMPONENTS]
        self.assertEqual(list(rows[0])[-4:], names)
        for row in rows:
            self.assertAlmostEqual(sum(float(row[n]) for n in names),
                                   float(row["reward"]), delta=0.021)
            self.assertLessEqual(float(row["reward_ttc"]), 0.0)
            self.assertLessEqual(float(row["reward_lane"]), 0.0)


class D5GameTest(SeededGameTestCase):
    """D5 end to end through a real headless Game (issue #33)."""

    manifest = RewardDesignGameTest.manifest
    episode_rows = RewardDesignGameTest.episode_rows

    def test_d5_trains_headless_and_logs_its_components(self):
        game = self.make_run("run", seed=3, REWARD_DESIGN="d5")
        with mock.patch("builtins.print"):
            game.run()

        self.assertIsInstance(game.reward_design, D5)
        manifest = self.manifest("run")
        self.assertEqual(manifest["status"], "finished")
        self.assertEqual(manifest["reward_design"], "D5")
        self.assertEqual(manifest["reward_constants"], D5.CONFIGS["default"])
        rows = self.episode_rows("run")
        self.assertTrue(rows)
        names = ["reward_" + name for name in D5.COMPONENTS]
        self.assertEqual(list(rows[0])[-4:], names)
        epsilon = D5.CONFIGS["default"]["GATE_EPSILON"]
        for row in rows:
            # The gates are factors: logged as per-step means, not added.
            self.assertAlmostEqual(
                float(row["reward_progress"]) + float(row["reward_terminal"]),
                float(row["reward"]), delta=0.011)
            for gate in ("reward_safety_gate", "reward_lane_gate"):
                self.assertGreaterEqual(float(row[gate]), epsilon)
                self.assertLessEqual(float(row[gate]), 1.0)

    def test_resumes_with_its_boolean_lane_gate(self):
        # LANE_GATE is a bool: it must survive the manifest's JSON and
        # REWARD_CONSTANTS, as the runner's sweep sets it there.
        env = {"REWARD_DESIGN": "D5", "REWARD_CONSTANTS": '{"LANE_GATE": false}'}
        game = self.make_run("run", seed=3, **env)
        with mock.patch("builtins.print"):
            game.run()
        self.assertIs(game.reward_design.config["LANE_GATE"], False)

        resumed = self.make_run("run", seed=3, REWARD_DESIGN="D5")
        self.assertIs(resumed.reward_design.config["LANE_GATE"], False)
        self.assertEqual(self.manifest("run")["reward_overrides"],
                         {"LANE_GATE": False})


class D6GameTest(SeededGameTestCase):
    """D6 end to end through a real headless Game (issue #34)."""

    manifest = RewardDesignGameTest.manifest
    episode_rows = RewardDesignGameTest.episode_rows

    def test_d1_to_d5_use_the_unchanged_ddqn_agent(self):
        for design in ("D1", "D2", "D3", "D4", "D5"):
            game = self.make_run(design, REWARD_DESIGN=design)
            self.assertIs(type(game.agent), DDQNAgent, design)
            self.assertEqual(game.agent.memory.rewards.ndim, 1, design)

    def test_d6_trains_headless_on_both_channels_and_resumes(self):
        game = self.make_run("run", seed=4, REWARD_DESIGN="d6")
        game.STALL_LIMIT = 15  # make stalls happen next to crashes
        stored = []
        store = game.agent.store_experience

        def record(state, action, reward, next_state, done):
            stored.append((reward, done))
            return store(state, action, reward, next_state, done)

        with mock.patch.object(game.agent, "store_experience", record), \
                mock.patch("builtins.print"):
            game.run()

        self.assertIsInstance(game.reward_design, D6)
        self.assertIsInstance(game.agent, LexicographicDDQNAgent)
        self.assertEqual(game.agent.threshold, D6.CONFIGS["default"]["TAU"])
        self.assertEqual(game.agent.step_count, self.BUDGET)
        manifest = self.manifest("run")
        self.assertEqual(manifest["status"], "finished")
        self.assertEqual(manifest["reward_design"], "D6")
        # Each stored reward is the (safety, progress) pair; safety is -1
        # exactly on the terminal (crash/stall) transitions.
        self.assertTrue(stored)
        for (safety, _), done in stored:
            self.assertEqual(safety, -1.0 if done else 0.0)
        self.assertIn(-1.0, [r[0] for r, _ in stored])

        rows = self.episode_rows("run")
        self.assertTrue(rows)
        names = ["reward_" + name for name in D6.COMPONENTS]
        self.assertEqual(list(rows[0])[-3:], names)
        with open(os.path.join("run", "logs", "training_metrics.csv"),
                  newline="") as f:
            metrics = list(csv.DictReader(f))
        self.assertEqual(len(metrics), self.BUDGET)
        self.assertIn("loss_safe", metrics[0])
        self.assertIn("loss_prog", metrics[0])
        with open(os.path.join("run", "logs", "eval_episodes.csv"),
                  newline="") as f:
            self.assertTrue(list(csv.DictReader(f)))

        resumed = self.make_run("run")
        self.assertIsInstance(resumed.agent, LexicographicDDQNAgent)
        self.assertEqual(resumed.agent.step_count, self.BUDGET)
        self.assertEqual(len(resumed.agent.memory), len(game.agent.memory))
        for key, value in game.agent.online_net.state_dict().items():
            self.assertTrue(torch.equal(
                value, resumed.agent.online_net.state_dict()[key]), key)


class SharedTrackSignalsGameTest(SeededGameTestCase):
    """Game computes the track signals once, outside every design."""

    def recorded_snapshots(self, design_id):
        game = self.make_run("run", seed=5, REWARD_DESIGN=design_id)
        # Only the final evaluation round, after training: a scheduled round
        # pauses a training episode midway, which would split its recording.
        game.EVAL_EVERY_STEPS = game.TOTAL_TRAIN_STEPS + 1
        episodes = []
        design = game.reward_design
        step, reset = design.step, design.reset

        def record_step(snapshot):
            episodes[-1].append(snapshot)
            return step(snapshot)

        def record_reset():
            episodes.append([])
            reset()

        design.step, design.reset = record_step, record_reset
        episodes.append([])  # the episode Game.__init__ already reset
        with mock.patch("builtins.print"):
            game.run()
        return game, [episode for episode in episodes if episode]

    def test_snapshot_signals_match_an_independent_replay(self):
        game, episodes = self.recorded_snapshots("D2")
        centreline = game.track.centreline
        # Training episodes start at the spawn, evaluation episodes at the
        # evaluation starts.
        starts = [tuple(game.track.starting_position)]
        starts += [(x, y) for x, y, _ in game.eval_starts or ()]

        self.assertTrue(episodes)
        for snapshots in episodes:
            x, y = snapshots[0].before.x, snapshots[0].before.y
            self.assertIn((x, y), starts)
            tracker = ProgressTracker(centreline)
            tracker.reset(x, y)
            for s in snapshots:
                projection, delta = tracker.update(s.after.x, s.after.y)
                self.assertEqual(s.track_progress_delta, delta)
                self.assertEqual(s.track_progress, tracker.progress)
                self.assertEqual(s.lane_offset, projection.lane_offset)
                self.assertEqual(
                    s.centreline_heading_error,
                    heading_error(s.after.angle, projection.tangent))
                self.assertEqual(s.wall_ttc, wall_ttc(
                    [(offset,) + tuple(s.ray_hits[i])
                     for i, offset in Car.FRONT_RAYS], s.after.angle,
                    (s.after.x - s.before.x, s.after.y - s.before.y)))
                # The car never leaves the corridor by much before crashing.
                self.assertLess(abs(s.lane_offset), 1.5)

    def test_d2_progress_is_the_shared_signal(self):
        _, episodes = self.recorded_snapshots("D2")
        design = D2(D2.CONFIGS["default"])

        for s in (s for snapshots in episodes for s in snapshots):
            _, components = design.step(s)
            self.assertEqual(components["progress"],
                             s.track_progress_delta / s.max_vel)

    def test_d4_reads_the_shared_signals(self):
        _, episodes = self.recorded_snapshots("D4")
        # The test's short, slow warm-up episodes keep TTC far above any
        # swept TTC_MAX, so a large one makes the penalty fire here.
        ttc_max = 1000.0
        design = D4({**D4.CONFIGS["default"], "TTC_MAX": ttc_max})
        ttcs = [s.wall_ttc for snapshots in episodes for s in snapshots]

        self.assertTrue(any(t is None for t in ttcs))
        self.assertTrue(any(t is not None and t < ttc_max for t in ttcs))
        for s in (s for snapshots in episodes for s in snapshots):
            _, components = design.step(s)
            self.assertEqual(components["progress"],
                             s.track_progress_delta / s.max_vel)
            self.assertEqual(components["lane"], -0.1 * abs(s.lane_offset))
            if s.wall_ttc is None or s.wall_ttc >= ttc_max:
                self.assertEqual(components["ttc"], 0.0)
            else:
                self.assertLess(components["ttc"], 0.0)

    def test_d4_and_d5_read_identical_signals(self):
        # One recorded snapshot feeds both designs: D5's gates are D4's
        # penalty ratios, so the same TTC and offset reach both.
        _, episodes = self.recorded_snapshots("D5")
        ttc_max = 1000.0
        four = D4({**D4.CONFIGS["default"], "TTC_MAX": ttc_max,
                   "W_TTC": 1.0, "W_LANE": 1.0})
        five = D5({**D5.CONFIGS["default"], "TTC_MAX": ttc_max,
                   "GATE_EPSILON": 0.0})
        snapshots = [s for snapshots in episodes for s in snapshots]

        self.assertTrue(any(s.wall_ttc is not None and s.wall_ttc < ttc_max
                            for s in snapshots))
        for s in snapshots:
            _, d4_components = four.step(s)
            _, d5_components = five.step(s)
            if s.wall_ttc is None or s.wall_ttc * 10 >= ttc_max:
                self.assertAlmostEqual(math.exp(d4_components["ttc"]),
                                       d5_components["safety_gate"])
            if abs(s.lane_offset) <= 1.0:
                self.assertAlmostEqual(1.0 + d4_components["lane"],
                                       d5_components["lane_gate"])

    def test_spawn_starts_just_behind_the_start_line_on_every_track(self):
        from game.game_track import Track
        for name in ("template1", "template2", "template3", "template4",
                     "template5"):
            with self.subTest(track=name):
                track = Track(None, name)
                tracker = ProgressTracker(track.centreline)
                tracker.reset(*track.starting_position)
                self.assertLess(tracker.progress, 0.0)
                self.assertGreater(tracker.progress, -track.centreline.length / 4)
                self.assertLess(abs(tracker.projection.lane_offset), 1.0)


if __name__ == "__main__":
    import unittest
    unittest.main()
