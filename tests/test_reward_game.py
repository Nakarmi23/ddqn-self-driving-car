"""The training loop with a reward design plugged in (issue #28)."""
import csv
import json
import os
from unittest import mock

from tests import require_training_stack

require_training_stack()

from game import Game  # noqa: E402
from game import reward  # noqa: E402
from game.reward.d1 import D1  # noqa: E402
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


if __name__ == "__main__":
    import unittest
    unittest.main()
