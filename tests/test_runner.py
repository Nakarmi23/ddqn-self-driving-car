"""The comparison runner (issue #35): config selection, sweep ordering,
skip/resume through manifests, and the env vars it launches runs with."""
import csv
import io
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

from tests import require_training_stack

require_training_stack()

from game import Game  # noqa: E402
from game import reward  # noqa: E402
from scripts import runner as runner_module  # noqa: E402
from scripts.runner import (ConfigScore, GRIDS, Runner, config_label,  # noqa: E402
                            final_round, score, select)
from tests.test_run_isolation import SeededGameTestCase  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL_DESIGNS = ("D1", "D2", "D3", "D4", "D5", "D6")


def round_row(completion, crash_rate, lap_time, step=100):
    return {"step": str(step), "mean_completion": str(completion),
            "crash_rate": str(crash_rate),
            "mean_lap_time": "" if lap_time is None else str(lap_time)}


def write_eval_log(run_dir, rows):
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    with open(os.path.join(run_dir, "logs", "eval_metrics.csv"), "w",
              newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["step", "mean_completion", "crash_rate",
                                    "mean_lap_time", "new_best"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, new_best="0"))


def write_manifest(run_dir, status):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump({"status": status}, f)


class SelectionRuleTest(unittest.TestCase):
    """The fixed rule: completion highest, crash rate lowest, lap time
    lowest, on the final round averaged over the sweep seeds."""

    def test_completion_comes_first(self):
        scores = [ConfigScore(0.5, 0.0, 100.0), ConfigScore(0.6, 1.0, 900.0)]
        self.assertEqual(select(scores), 1)

    def test_crash_rate_breaks_a_completion_tie(self):
        scores = [ConfigScore(0.6, 0.3, 100.0), ConfigScore(0.6, 0.2, 900.0)]
        self.assertEqual(select(scores), 1)

    def test_lap_time_breaks_a_completion_and_crash_rate_tie(self):
        scores = [ConfigScore(0.6, 0.2, 310.0), ConfigScore(0.6, 0.2, 300.0),
                  ConfigScore(0.6, 0.2, math.inf)]
        self.assertEqual(select(scores), 1)

    def test_a_full_tie_goes_to_the_first_config_in_the_grid(self):
        scores = [ConfigScore(0.1, 0.9, math.inf), ConfigScore(0.6, 0.2, 300.0),
                  ConfigScore(0.6, 0.2, 300.0)]
        self.assertEqual(select(scores), 1)

    def test_scores_average_over_seeds(self):
        result = score([round_row(1.0, 0.0, 300), round_row(0.4, 0.6, None)])
        self.assertAlmostEqual(result.completion, 0.7)
        self.assertAlmostEqual(result.crash_rate, 0.3)
        # Over the seeds that completed a lap.
        self.assertEqual(result.lap_time, 300.0)
        self.assertEqual(score([round_row(0.2, 1.0, None)]).lap_time, math.inf)

    def test_a_better_mean_beats_a_better_best_seed(self):
        steady = score([round_row(0.6, 0.5, 400), round_row(0.6, 0.5, 400)])
        lucky = score([round_row(1.0, 0.0, 300), round_row(0.0, 1.0, None)])
        self.assertEqual(select([lucky, steady]), 1)

    def test_final_round_is_the_last_one(self):
        with tempfile.TemporaryDirectory() as run_dir:
            write_eval_log(run_dir, [round_row(1.0, 0.0, 200, step=50),
                                     round_row(0.3, 0.7, None, step=100)])
            row = final_round(run_dir)
        self.assertEqual(row["step"], "100")
        self.assertEqual(row["mean_completion"], "0.3")

    def test_a_rerun_round_replaces_the_stale_one(self):
        with tempfile.TemporaryDirectory() as run_dir:
            write_eval_log(run_dir, [round_row(0.1, 0.9, None, step=100),
                                     round_row(0.3, 0.7, None, step=100)])
            self.assertEqual(final_round(run_dir)["mean_completion"], "0.3")

    def test_final_round_needs_protocol_columns(self):
        with tempfile.TemporaryDirectory() as run_dir:
            os.makedirs(os.path.join(run_dir, "logs"))
            with open(os.path.join(run_dir, "logs", "eval_metrics.csv"), "w",
                      encoding="utf-8") as f:
                f.write("episode,step,mean_checkpoints\n1,10,3\n")
            with self.assertRaises(ValueError):
                final_round(run_dir)


class GridTest(unittest.TestCase):

    def grid(self, design):
        return {grid.design: grid for grid in GRIDS}[design]

    def test_every_design_has_four_configs(self):
        for grid in GRIDS:
            self.assertEqual(len(grid.points()), 4, grid.design)

    def test_sweep_order(self):
        self.assertEqual(runner_module.DESIGN_ORDER,
                         ("D1", "D2", "D3", "D4", "D6", "D5"))

    def test_d2_sweeps_the_eta_to_lambda_ratio(self):
        constants = [self.grid("D2").constants(point, {})
                     for point in self.grid("D2").points()]
        self.assertEqual(constants, [
            {"CRASH_BASE": 10, "CRASH_SEVERITY": 2.5},
            {"CRASH_BASE": 10, "CRASH_SEVERITY": 10},
            {"CRASH_BASE": 30, "CRASH_SEVERITY": 7.5},
            {"CRASH_BASE": 30, "CRASH_SEVERITY": 30}])

    def test_every_grid_point_is_a_valid_config_of_its_design(self):
        # A name the design doesn't know would make every sweep run exit at
        # launch (RewardDesign refuses unknown config keys).
        available = set(reward.design_ids())
        for grid in GRIDS:
            if grid.design not in available:
                continue  # no module yet: its keys can't be checked
            selections = {
                up: {"selected": {"constants": reward.resolve(up, None)[2]}}
                for up in grid.upstream}
            for point in grid.points():
                with self.subTest(design=grid.design, point=point):
                    design, _, config = reward.resolve(grid.design, None)
                    config.update(grid.constants(point, selections))
                    design(config)

    def test_shared_constants_come_from_upstream_selections(self):
        selections = {
            "D2": {"selected": {"constants": {"CRASH_BASE": 30,
                                              "CRASH_SEVERITY": 7.5}}},
            "D4": {"selected": {"constants": {"TTC_MAX": 8, "W_TTC": 0.1,
                                              "W_LANE": 0.1,
                                              "CRASH_BASE": 30,
                                              "CRASH_SEVERITY": 7.5}}}}
        d5 = self.grid("D5")
        point = d5.points()[1]
        self.assertEqual(d5.constants(point, selections), {
            "CRASH_BASE": 30, "CRASH_SEVERITY": 7.5, "TTC_MAX": 8,
            "GATE_EPSILON": 0.05, "LANE_GATE": False})
        self.assertEqual(config_label(point), "GATE_EPSILON=0.05,LANE_GATE=off")
        d4 = self.grid("D4").constants(self.grid("D4").points()[0], selections)
        self.assertEqual(d4["W_LANE"], 0.1)
        self.assertEqual(d4["CRASH_SEVERITY"], 7.5)


class RunnerTestCase(unittest.TestCase):
    """A runner over a scratch root."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = os.path.join(self._tmp.name, "runs")
        os.makedirs(self.root)
        self.messages = []

    def make_runner(self, command, available=ALL_DESIGNS, parallel=2,
                    **kwargs):
        return Runner(self.root, parallel=parallel, command=command,
                      cwd=REPO_ROOT, available=available, poll_seconds=0.05,
                      out=self.messages.append, **kwargs)

    def selection(self, design):
        path = os.path.join(self.root, "sweep", design, "selection.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def write_grids(self, grids):
        with open(os.path.join(self.root, "grids.json"), "w",
                  encoding="utf-8") as f:
            json.dump(grids, f)


class FakeRunnerTest(RunnerTestCase):
    """Scheduling, skip/resume and selection records, with a stand-in for
    main.py that only writes a finished run's manifest and final round."""

    def setUp(self):
        super().setUp()
        self.launch_log = os.path.join(self._tmp.name, "launches.jsonl")
        self.scores_path = os.path.join(self._tmp.name, "scores.json")
        self.scores = {}
        env = mock.patch.dict(os.environ, {
            "FAKE_LAUNCH_LOG": self.launch_log,
            "FAKE_SCORES": self.scores_path})
        env.start()
        self.addCleanup(env.stop)

    def make_fake_runner(self, **kwargs):
        with open(self.scores_path, "w", encoding="utf-8") as f:
            json.dump(self.scores, f)
        return self.make_runner(
            [sys.executable, "-m", "tests.runner_fake_worker"], **kwargs)

    def launches(self):
        if not os.path.exists(self.launch_log):
            return []
        with open(self.launch_log, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def set_score(self, design, config, completion, crash_rate, lap_time,
                  seeds=runner_module.SWEEP_SEEDS):
        for seed in seeds:
            self.scores[f"{design}/{config}/seed{seed}"] = [
                completion, crash_rate, lap_time]

    def test_sweep_selects_every_design_after_its_upstream(self):
        self.set_score("D2", "CRASH_BASE=30,SEVERITY_RATIO=0.25", 0.9, 0.1, 300)
        self.set_score("D4", "TTC_MAX=8,W_TTC=0.5", 0.9, 0.1, 300)

        ok = self.make_fake_runner(parallel=3).sweep()

        self.assertTrue(ok)
        launches = self.launches()
        self.assertEqual(len(launches), 6 * 4 * 2)
        for launch in launches:
            self.assertEqual(launch["budget"], runner_module.SWEEP_BUDGET)
            self.assertIn(launch["seed"], runner_module.SWEEP_SEEDS)
        for design in ("D3", "D4", "D6"):
            for launch in (l for l in launches if l["design"] == design):
                self.assertIn("D2", launch["selections"])
                self.assertEqual(launch["constants"]["CRASH_BASE"], 30)
                self.assertEqual(launch["constants"]["CRASH_SEVERITY"], 7.5)
        for launch in (l for l in launches if l["design"] == "D5"):
            self.assertIn("D4", launch["selections"])
            self.assertEqual(launch["constants"]["TTC_MAX"], 8)
            self.assertEqual(launch["constants"]["CRASH_SEVERITY"], 7.5)
        # D1 and D2 don't wait for anything.
        self.assertEqual(launches[0]["selections"], [])
        for design in ALL_DESIGNS:
            self.assertIsNotNone(self.selection(design), design)
        self.assertEqual(self.selection("D4")["inherited"],
                         {"D2": {"CRASH_BASE": 30, "CRASH_SEVERITY": 7.5}})

    def test_selection_record_applies_the_rule_on_the_final_round(self):
        # Completion tie between 50 and 200, broken by crash rate; then a
        # crash-rate tie with 100, broken by lap time. 25 has no laps.
        self.set_score("D1", "CHECKPOINT_BONUS=25", 0.8, 0.0, None)
        self.set_score("D1", "CHECKPOINT_BONUS=50", 0.9, 0.3, 250)
        self.set_score("D1", "CHECKPOINT_BONUS=100", 0.9, 0.2, 320)
        self.set_score("D1", "CHECKPOINT_BONUS=200", 0.9, 0.2, 300)

        self.assertTrue(self.make_fake_runner().sweep(["D1"]))

        record = self.selection("D1")
        self.assertEqual(record["selected"], {
            "config": "CHECKPOINT_BONUS=200",
            "constants": {"CHECKPOINT_BONUS": 200}})
        ranks = {c["config"]: c["rank"] for c in record["configs"]}
        self.assertEqual(ranks, {"CHECKPOINT_BONUS=200": 1,
                                 "CHECKPOINT_BONUS=100": 2,
                                 "CHECKPOINT_BONUS=50": 3,
                                 "CHECKPOINT_BONUS=25": 4})
        no_laps = record["configs"][0]
        self.assertIsNone(no_laps["lap_time"])
        self.assertEqual(sorted(no_laps["seeds"]),
                         sorted(str(s) for s in runner_module.SWEEP_SEEDS))
        self.assertEqual(record["grid"], {"CHECKPOINT_BONUS": [25, 50, 100, 200]})
        self.assertEqual(record["grid_changes"], {})
        self.assertEqual(record["budget"], runner_module.SWEEP_BUDGET)

    def test_grid_changes_are_recorded_in_the_selection_record(self):
        self.write_grids({"D1": {"CHECKPOINT_BONUS": [10, 100]}})

        self.assertTrue(self.make_fake_runner().sweep(["D1"]))

        self.assertEqual(len(self.launches()), 2 * 2)
        record = self.selection("D1")
        self.assertEqual(record["grid"], {"CHECKPOINT_BONUS": [10, 100]})
        self.assertEqual(record["grid_changes"], {"CHECKPOINT_BONUS": {
            "spec": [25, 50, 100, 200], "used": [10, 100]}})
        self.assertEqual([c["config"] for c in record["configs"]],
                         ["CHECKPOINT_BONUS=10", "CHECKPOINT_BONUS=100"])

    def test_an_unknown_grid_axis_is_refused(self):
        for grids in ({"D1": {"BONUS": [10]}}, {"D9": {}},
                      {"D6": {"TAU": [-0.1234567, -0.1234568]}}):
            with self.subTest(grids=grids):
                self.write_grids(grids)
                with self.assertRaises(ValueError):
                    self.make_fake_runner().sweep(["D1"])
        self.assertEqual(self.launches(), [])

    def test_runs_made_with_other_upstream_constants_are_not_reused(self):
        self.assertTrue(self.make_fake_runner().sweep(["D2", "D3"]))
        launched = len(self.launches())
        # D2 swept again, and selected another terminal.
        record = self.selection("D2")
        record["selected"]["constants"] = {"CRASH_BASE": 30,
                                           "CRASH_SEVERITY": 30}
        with open(os.path.join(self.root, "sweep", "D2", "selection.json"),
                  "w", encoding="utf-8") as f:
            json.dump(record, f)
        os.remove(os.path.join(self.root, "sweep", "D3", "selection.json"))
        for path, _, files in os.walk(os.path.join(self.root, "sweep", "D3")):
            if "manifest.json" in files:  # what Game records
                with open(os.path.join(path, "manifest.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({"status": "finished", "reward_overrides": {
                        "CRASH_BASE": 10, "CRASH_SEVERITY": 2.5,
                        "CROSS_TRACK_WEIGHT": 0.1, "HEADING_WEIGHT": 0.5}}, f)

        self.assertFalse(self.make_fake_runner().sweep(["D2", "D3"]))

        self.assertEqual(len(self.launches()), launched)
        self.assertIsNone(self.selection("D3"))
        self.assertTrue(any("can't be reused" in m for m in self.messages))

    def test_a_sweep_without_final_rounds_is_not_selected(self):
        with mock.patch.dict(os.environ, {"FAKE_NO_ROUNDS": "D1"}):
            self.assertFalse(self.make_fake_runner().sweep(["D1", "D2"]))
        self.assertIsNone(self.selection("D1"))
        self.assertIsNotNone(self.selection("D2"))
        self.assertTrue(any(m.startswith("D1: can't select")
                            for m in self.messages))

    def test_rerun_launches_only_unfinished_runs(self):
        runner = self.make_fake_runner()
        runs = [run for _, _, group in runner.sweep_runs("D1") for run in group]
        for run in runs[:3]:
            write_manifest(run.run_dir, "finished")
            write_eval_log(run.run_dir, [round_row(0.5, 0.5, None)])
        for run in runs[3:5]:
            write_manifest(run.run_dir, "running")  # interrupted

        self.assertTrue(runner.sweep(["D1"]))

        launched = sorted(launch["run"] for launch in self.launches())
        expected = sorted("/".join(run.run_dir.split(os.sep)[-3:])
                          for run in runs[3:])
        self.assertEqual(launched, expected)
        self.assertEqual(sum(m.startswith("resuming") for m in self.messages), 2)
        self.assertEqual(sum(m.startswith("starting") for m in self.messages), 3)

        # Everything finished and selected: nothing more to launch.
        self.assertTrue(self.make_fake_runner().sweep(["D1"]))
        self.assertEqual(len(self.launches()), 5)

    def test_selection_waits_for_every_sweep_run(self):
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "D2"}):
            ok = self.make_fake_runner().sweep(["D1", "D2", "D3"])

        self.assertFalse(ok)
        self.assertIsNotNone(self.selection("D1"))
        self.assertIsNone(self.selection("D2"))
        # D3 never starts without D2's selection.
        self.assertNotIn("D3", {l["design"] for l in self.launches()})
        self.assertIn("D3: not started, it needs the selection of D2",
                      self.messages)

    def test_designs_without_a_module_are_skipped(self):
        ok = self.make_fake_runner(available=("D1",)).sweep()

        # Not a failure: everything that can run, ran.
        self.assertTrue(ok)
        self.assertEqual({l["design"] for l in self.launches()}, {"D1"})
        for design in ("D2", "D3", "D4", "D5", "D6"):
            self.assertTrue(any(m.startswith(f"{design}: skipped")
                                for m in self.messages), design)

    def test_full_refuses_designs_without_a_selection(self):
        self.set_score("D1", "CHECKPOINT_BONUS=50", 0.9, 0.1, 300)
        self.assertTrue(self.make_fake_runner().sweep(["D1"]))
        sweep_launches = len(self.launches())

        ok = self.make_fake_runner().full(["D1", "D2"])

        self.assertFalse(ok)
        full = self.launches()[sweep_launches:]
        self.assertEqual({l["design"] for l in full}, {"D1"})
        self.assertEqual(sorted(l["seed"] for l in full),
                         list(runner_module.FULL_SEEDS))
        for launch in full:
            self.assertEqual(launch["budget"], runner_module.FULL_BUDGET)
            self.assertEqual(launch["constants"], {"CHECKPOINT_BONUS": 50})
            self.assertTrue(launch["run"].startswith("D1/CHECKPOINT_BONUS=50/"))
        self.assertTrue(any(m.startswith("D2: refused") for m in self.messages))

        # Finished full runs are skipped.
        self.assertTrue(self.make_fake_runner().full(["D1"]))
        self.assertEqual(len(self.launches()), sweep_launches + len(full))

    def test_one_unfinished_full_run_stops_no_other(self):
        self.assertTrue(self.make_fake_runner().sweep(["D1"]))
        failing = f"D1/CHECKPOINT_BONUS=25/seed{runner_module.FULL_SEEDS[0]}"
        with mock.patch.dict(os.environ, {"FAKE_FAIL": failing}):
            self.assertFalse(self.make_fake_runner(parallel=1).full(["D1"]))
        full = [l for l in self.launches()
                if l["budget"] == runner_module.FULL_BUDGET]
        self.assertEqual(len(full), len(runner_module.FULL_SEEDS))

    def test_unknown_design_is_an_error(self):
        with self.assertRaises(ValueError):
            self.make_fake_runner().sweep(["D7"])


class TinyBudgetRunnerTest(RunnerTestCase):
    """Real headless training runs, with a tiny budget, through manifests."""

    BUDGET = 60

    def make_tiny_runner(self, **kwargs):
        return self.make_runner(
            [sys.executable, "-m", "tests.runner_tiny_worker"],
            available=("D1",), sweep_seeds=(1, 2), full_seeds=(3,),
            sweep_budget=self.BUDGET, full_budget=self.BUDGET, **kwargs)

    def manifest(self, *parts):
        with open(os.path.join(self.root, *parts, "manifest.json"),
                  encoding="utf-8") as f:
            return json.load(f)

    def test_sweep_resume_select_and_full(self):
        self.write_grids({"D1": {"CHECKPOINT_BONUS": [50, 100]}})
        interrupted = os.path.join("CHECKPOINT_BONUS=100", "seed2")

        with mock.patch.dict(os.environ, {"TINY_INTERRUPT": interrupted}):
            self.assertFalse(self.make_tiny_runner().sweep())
        self.assertIsNone(self.selection("D1"))
        self.assertEqual(sum(m.startswith("starting") for m in self.messages), 4)
        running = self.manifest("sweep", "D1", "CHECKPOINT_BONUS=100", "seed2")
        self.assertEqual(running["status"], "running")
        self.assertEqual(self.manifest(
            "sweep", "D1", "CHECKPOINT_BONUS=50", "seed1")["status"], "finished")

        self.messages.clear()
        self.assertTrue(self.make_tiny_runner().sweep())

        # Only the interrupted run went again, and it resumed in place.
        self.assertEqual([m for m in self.messages
                          if m.startswith(("starting", "resuming"))],
                         ["resuming " + os.path.join(
                             "sweep", "D1", "CHECKPOINT_BONUS=100", "seed2")])
        resumed = self.manifest("sweep", "D1", "CHECKPOINT_BONUS=100", "seed2")
        self.assertEqual(resumed["status"], "finished")
        self.assertEqual(resumed["started_at"], running["started_at"])
        self.assertEqual(resumed["budget"], self.BUDGET)
        self.assertEqual(resumed["seed"], 2)
        self.assertEqual(resumed["reward_design"], "D1")
        self.assertEqual(resumed["reward_overrides"], {"CHECKPOINT_BONUS": 100})
        self.assertEqual(resumed["reward_constants"]["CHECKPOINT_BONUS"], 100)
        self.assertEqual(resumed["eval_protocol"], 1)

        record = self.selection("D1")
        self.assertIn(record["selected"]["config"],
                      ("CHECKPOINT_BONUS=50", "CHECKPOINT_BONUS=100"))
        self.assertEqual(record["grid_changes"], {"CHECKPOINT_BONUS": {
            "spec": [25, 50, 100, 200], "used": [50, 100]}})
        for config in record["configs"]:
            for seed in config["seeds"].values():
                self.assertEqual(seed["step"], self.BUDGET)

        self.messages.clear()
        self.assertTrue(self.make_tiny_runner().full())
        full = self.manifest("full", "D1", record["selected"]["config"], "seed3")
        self.assertEqual(full["status"], "finished")
        self.assertEqual(full["reward_constants"]["CHECKPOINT_BONUS"],
                         record["selected"]["constants"]["CHECKPOINT_BONUS"])

        self.messages.clear()
        self.assertTrue(self.make_tiny_runner().full())
        self.assertEqual([m for m in self.messages
                          if m.startswith(("starting", "resuming"))], [])


class LaunchEnvTest(SeededGameTestCase):
    """TRAIN_STEPS and REWARD_CONSTANTS, which the runner launches runs
    with."""

    def manifest(self, run_dir):
        with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as f:
            return json.load(f)

    def start(self, run_dir="run", **env):
        """Construct the run and write its manifest, without training."""
        values = {"RUN_DIR": run_dir, **env}
        with mock.patch.dict(os.environ, values):
            game = self.make_game()
        game._start_manifest()
        return game

    def test_train_steps_sets_the_budget(self):
        game = self.start(TRAIN_STEPS="1234")
        self.assertEqual(game.TOTAL_TRAIN_STEPS, 1234)
        self.assertEqual(Game.TOTAL_TRAIN_STEPS, 1_000_000)
        self.assertEqual(self.manifest("run")["budget"], 1234)

        # Resuming needs the same budget again.
        self.assertEqual(self.start(TRAIN_STEPS="1234").TOTAL_TRAIN_STEPS, 1234)
        for other in ({"TRAIN_STEPS": "99"}, {}):
            with self.subTest(env=other), self.assertRaises(SystemExit):
                self.start(**other)

    def test_checkpoint_with_another_budget_is_refused(self):
        with mock.patch.dict(os.environ, {"TRAIN_STEPS": "1234"}):
            self.make_game().save_model(write_history=False)
        game = self.make_game()  # no RUN_DIR: only the checkpoint knows
        with self.assertRaises(SystemExit), mock.patch("builtins.print"):
            game.run()

    def test_reward_constants_override_the_named_config(self):
        game = self.start(REWARD_DESIGN="D1",
                          REWARD_CONSTANTS='{"CHECKPOINT_BONUS": 25}')
        self.assertEqual(game.reward_design.config["CHECKPOINT_BONUS"], 25)
        manifest = self.manifest("run")
        self.assertEqual(manifest["reward_config"], "default")
        self.assertEqual(manifest["reward_overrides"], {"CHECKPOINT_BONUS": 25})
        self.assertEqual(manifest["reward_constants"]["CHECKPOINT_BONUS"], 25)

        resumed = self.start()
        self.assertEqual(resumed.reward_design.config["CHECKPOINT_BONUS"], 25)
        with self.assertRaises(SystemExit):
            self.start(REWARD_CONSTANTS='{"CHECKPOINT_BONUS": 50}')

    def test_bad_reward_constants_are_refused(self):
        for value in ('{"BONUS": 1}', "[1]", "not json"):
            with self.subTest(value=value), self.assertRaises(SystemExit), \
                    mock.patch.dict(os.environ, {"REWARD_CONSTANTS": value}):
                self.make_game()

    def test_checkpoint_with_other_constants_is_refused(self):
        with mock.patch.dict(os.environ,
                             {"REWARD_CONSTANTS": '{"CHECKPOINT_BONUS": 25}'}):
            game = self.make_game()
        game.save_model(write_history=False)
        with self.assertRaises(SystemExit), mock.patch("sys.stdout", io.StringIO()):
            self.make_game()


if __name__ == "__main__":
    unittest.main()
