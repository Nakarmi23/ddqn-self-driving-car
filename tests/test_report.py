"""The comparison report (issue #36) end to end, on fixture run directories
laid out like the runner's, with hand-written manifests and eval logs.
Expected values are worked by hand."""
import csv
import datetime
import json
import math
import os
import shutil
import tempfile
import unittest

from tests import require_report_stack

require_report_stack()

from scripts.report import main, write_report  # noqa: E402

ROUND_COLUMNS = [
    "episode", "step", "mean_reward", "mean_checkpoints", "min_checkpoints",
    "mean_laps", "min_laps", "episodes", "crash_rate", "stall_rate",
    "success_rate", "mean_completion", "min_completion", "mean_lap_time",
    "mean_speed", "max_speed", "min_ray_distance", "action_change_rate",
    "steering_reversal_rate", "throttle_reversal_rate", "new_best"]

SELECTED = {"X": 1}
BUDGET = 1500  # every fixture run's training budget


def eval_round(step, **values):
    """One eval_metrics.csv row as Game writes it in a comparison run."""
    row = {column: "0" for column in ROUND_COLUMNS}
    row.update(episode="1", step=str(step), episodes="10", mean_lap_time="")
    row.update({key: str(value) for key, value in values.items()})
    return row


class ReportTestCase(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.out = os.path.join(self.root, "reports", "2026-12-06")

    def make_run(self, design, seed, rounds, protocol=1, status="finished",
                 constants=SELECTED, mode="full", budget=BUDGET):
        run_dir = os.path.join(self.root, mode, design, "X=1", f"seed{seed}")
        os.makedirs(os.path.join(run_dir, "logs"))
        with open(os.path.join(run_dir, "manifest.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"seed": seed, "budget": budget, "track": "template5",
                       "reward_design": design, "reward_config": "default",
                       "reward_overrides": dict(constants),
                       "eval_protocol": protocol, "status": status}, f)
        with open(os.path.join(run_dir, "logs", "eval_metrics.csv"), "w",
                  newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ROUND_COLUMNS)
            writer.writeheader()
            writer.writerows(rounds)
        return run_dir

    def write_selection(self, design, configs, selected, protocol=1):
        """A runner selection record: `configs` is a list of (label,
        constants, completion, crash_rate, lap_time, rank)."""
        path = os.path.join(self.root, "sweep", design, "selection.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        entries = [{"config": label, "constants": constants,
                    "completion": completion, "crash_rate": crash,
                    "lap_time": lap_time, "rank": rank}
                   for label, constants, completion, crash, lap_time, rank
                   in configs]
        chosen = next(e for e in entries if e["config"] == selected)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"design": design, "eval_protocol": protocol,
                       "seeds": [1000, 1001], "configs": entries,
                       "selected": {"config": chosen["config"],
                                    "constants": chosen["constants"]}}, f)

    def report(self):
        write_report(self.root, self.out, budget=BUDGET)

    def table(self, name):
        with open(os.path.join(self.out, name + ".csv"), newline="",
                  encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def cell(self, name, **match):
        rows = [row for row in self.table(name)
                if all(row[key] == value for key, value in match.items())]
        self.assertEqual(len(rows), 1, f"{match} in {name}: {rows}")
        return rows[0]

    def assertNumber(self, text, expected):
        if math.isnan(expected):
            self.assertEqual(text, "", "expected a blank cell")
        else:
            self.assertAlmostEqual(float(text), expected)


class FinalOutcomesTest(ReportTestCase):
    """Driving outcomes of each run's final policy (its last round): IQM and
    95 % bootstrap CI over seeds, probability of improvement vs D1."""

    def setUp(self):
        super().setUp()
        for seed, (completion, crash) in enumerate(
                [(0.1, 1), (0.2, 1), (0.3, 0), (0.4, 0), (1.0, 0)]):
            self.make_run("D1", seed, [
                eval_round(500, mean_completion=0.9, crash_rate=0),
                eval_round(1000, mean_completion=completion, crash_rate=crash)])
        for seed, (completion, crash) in enumerate([(0.0, 0), (1.0, 1)]):
            self.make_run("D2", seed, [
                eval_round(1000, mean_completion=0.5, crash_rate=0.5),
                # The final round rerun after an interrupt: the later row wins.
                eval_round(1000, mean_completion=completion, crash_rate=crash)])
        self.report()

    def test_iqm_over_seeds_of_the_final_round(self):
        # D1 completion sorted 0.1, 0.2, 0.3, 0.4, 1.0 -> mean(0.2, 0.3, 0.4)
        self.assertNumber(self.cell("final_outcomes", design="D1",
                                    metric="mean_completion")["iqm"], 0.3)
        # D1 crash rate sorted 0, 0, 0, 1, 1 -> mean(0, 0, 1)
        self.assertNumber(self.cell("final_outcomes", design="D1",
                                    metric="crash_rate")["iqm"], 1 / 3)
        self.assertNumber(self.cell("final_outcomes", design="D2",
                                    metric="mean_completion")["iqm"], 0.5)

    def test_bootstrap_ci_over_seeds(self):
        # Resampled IQMs of {0, 1}: 0, 0.5, 1 w.p. 1/4, 1/2, 1/4.
        row = self.cell("final_outcomes", design="D2", metric="mean_completion")
        self.assertNumber(row["ci_low"], 0.0)
        self.assertNumber(row["ci_high"], 1.0)

    def test_probability_of_improvement_over_d1(self):
        # Completion: D2's 0.0 beats no D1 seed; its 1.0 beats four and ties
        # one -> 4.5 / 10.
        self.assertNumber(self.cell("final_outcomes", design="D2",
                                    metric="mean_completion")["poi_vs_D1"], 0.45)
        # Crash rate, lower is better: D2's 0 beats the two 1s, ties three
        # (3.5); its 1 ties the two 1s (1) -> 4.5 / 10.
        self.assertNumber(self.cell("final_outcomes", design="D2",
                                    metric="crash_rate")["poi_vs_D1"], 0.45)
        self.assertNumber(self.cell("final_outcomes", design="D1",
                                    metric="crash_rate")["poi_vs_D1"],
                          float("nan"))

    def test_seed_count_per_design(self):
        self.assertEqual(self.cell("final_outcomes", design="D1",
                                   metric="mean_completion")["runs"], "5")
        self.assertEqual(self.cell("final_outcomes", design="D2",
                                   metric="mean_completion")["runs"], "2")


    def test_markdown_cell_is_iqm_with_its_ci(self):
        with open(os.path.join(self.out, "final_outcomes.md"),
                  encoding="utf-8") as f:
            markdown = f.read()
        self.assertIn("| D1 | D2 |", markdown)
        self.assertIn("0.300", markdown)
        self.assertIn("0.500 [0.000, 1.000]", markdown)

    def test_episode_reward_is_never_compared_across_designs(self):
        for name in ("final_outcomes", "best_round_outcomes",
                     "learning_performance"):
            rows = self.table(name)
            names = set(rows[0]) | {row.get("metric", "") for row in rows}
            self.assertFalse([n for n in names if "reward" in n], name)


class BestRoundOutcomesTest(ReportTestCase):
    """The secondary table: the same outcomes from each run's best round,
    the last one it flagged new_best."""

    def test_best_round_is_the_last_new_best(self):
        self.make_run("D1", 0, [
            eval_round(500, mean_completion=0.8, new_best=1),
            eval_round(1000, mean_completion=0.2, new_best=0)])
        self.make_run("D1", 1, [
            eval_round(500, mean_completion=0.1, new_best=1),
            eval_round(1000, mean_completion=0.6, new_best=1)])
        self.report()
        # Best rounds 0.8 and 0.6; the final rounds would give 0.4.
        self.assertNumber(self.cell("best_round_outcomes", design="D1",
                                    metric="mean_completion")["iqm"], 0.7)
        self.assertNumber(self.cell("final_outcomes", design="D1",
                                    metric="mean_completion")["iqm"], 0.4)

    def test_a_rerun_round_that_only_ties_keeps_the_best(self):
        # Interrupted after a new best at step 1000, before the checkpoint
        # save: the rerun round ties it, so it logs new_best=0.
        self.make_run("D1", 0, [
            eval_round(500, mean_completion=0.3, new_best=1),
            eval_round(1000, mean_completion=0.8, new_best=1),
            eval_round(1000, mean_completion=0.8, new_best=0)])
        self.report()
        self.assertNumber(self.cell("best_round_outcomes", design="D1",
                                    metric="mean_completion")["iqm"], 0.8)


class LearningPerformanceTest(ReportTestCase):
    """How fast and how reliably each design learns, from every round of
    its runs."""

    def setUp(self):
        super().setUp()
        for seed, curve in enumerate([
                [(0.2, 0), (0.6, 2), (1.0, 3)],   # two laps at step 1000
                [(0.0, 0), (0.4, 1), (0.4, 1)],   # never two laps
                [(0.5, 2), (0.5, 2), (0.5, 2)]]):  # two laps at step 500
            self.make_run("D1", seed, [
                eval_round(step, mean_completion=completion, min_laps=laps)
                for step, (completion, laps) in zip((500, 1000, 1500), curve)])
        self.make_run("D2", 0, [eval_round(1500, mean_completion=0.9,
                                           min_laps=0)])
        self.report()
        self.d1 = self.cell("learning_performance", design="D1")
        self.d2 = self.cell("learning_performance", design="D2")

    def test_steps_to_two_laps_from_every_start(self):
        self.assertEqual(self.d1["runs"], "3")
        self.assertEqual(self.d1["reached_two_laps"], "2")
        # A seed that never got there counts as the budget: 1000, 1500,
        # 500 (three seeds, nothing cut) -> 1000.
        self.assertNumber(self.d1["steps_to_two_laps_iqm"], 1000)
        self.assertEqual(self.d2["reached_two_laps"], "0")
        self.assertNumber(self.d2["steps_to_two_laps_iqm"], BUDGET)

    def test_area_under_the_completion_curve(self):
        # Trapezoids over the rounds, divided by the steps they span:
        # (0.2+0.6)/2*500 + (0.6+1.0)/2*500 = 600 -> 0.6; 0.3; 0.5.
        self.assertNumber(self.d1["completion_auc_iqm"], (0.6 + 0.3 + 0.5) / 3)
        # One round spans no steps: its completion.
        self.assertNumber(self.d2["completion_auc_iqm"], 0.9)

    def test_seed_spread(self):
        # Sample standard deviation of 0.6, 0.3, 0.5 (mean 1.4/3).
        self.assertNumber(self.d1["completion_auc_sd"], math.sqrt(0.07 / 3))
        # Of the final completions 1.0, 0.4, 0.5 (mean 1.9/3).
        self.assertNumber(self.d1["final_completion_sd"], math.sqrt(0.31 / 3))
        self.assertNumber(self.d2["completion_auc_sd"], float("nan"))


class SweepTableTest(ReportTestCase):
    """Every swept config from the runner's selection records, with the
    selected one marked; records of another protocol are left out."""

    def test_every_config_with_the_selected_one_marked(self):
        self.write_selection("D2", [
            ("CRASH_BASE=10", {"CRASH_BASE": 10}, 0.5, 0.2, 310.0, 2),
            ("CRASH_BASE=30", {"CRASH_BASE": 30}, 0.7, 0.1, None, 1)],
            selected="CRASH_BASE=30")
        self.write_selection("D1", [("X=1", {"X": 1}, 0.4, 0.0, 250.0, 1)],
                             selected="X=1", protocol=0)
        self.report()
        rows = self.table("sweep")
        self.assertEqual([(r["design"], r["config"], r["selected"])
                          for r in rows],
                         [("D2", "CRASH_BASE=10", "False"),
                          ("D2", "CRASH_BASE=30", "True")])
        chosen = rows[1]
        self.assertEqual(chosen["rank"], "1")
        self.assertNumber(chosen["completion"], 0.7)
        self.assertNumber(chosen["crash_rate"], 0.1)
        self.assertNumber(chosen["lap_time"], float("nan"))
        self.assertNumber(rows[0]["lap_time"], 310.0)
        self.assertIn(os.path.join("sweep", "D1", "selection.json"),
                      [r["path"] for r in self.table("excluded_runs")])


class ReportFilesTest(ReportTestCase):
    """Every table as markdown and CSV, and report.md with all of them,
    however many designs have runs."""

    TABLES = ("final_outcomes", "best_round_outcomes", "learning_performance",
              "sweep", "excluded_runs")

    def assertReportWritten(self):
        for name in self.TABLES:
            for extension in (".md", ".csv"):
                self.assertTrue(os.path.exists(
                    os.path.join(self.out, name + extension)), name + extension)
        with open(os.path.join(self.out, "report.md"), encoding="utf-8") as f:
            return f.read()

    def test_without_the_baseline_design(self):
        self.make_run("D3", 0, [eval_round(1000, mean_completion=0.4)])
        self.report()
        report = self.assertReportWritten()
        self.assertIn("D3", report)
        self.assertIn("no D1 runs", report)
        self.assertNumber(self.cell("final_outcomes", design="D3",
                                    metric="mean_completion")["poi_vs_D1"],
                          float("nan"))

    def test_without_any_runs(self):
        self.report()
        self.assertReportWritten()
        with open(os.path.join(self.out, "final_outcomes.csv"),
                  encoding="utf-8") as f:
            self.assertTrue(f.readline().startswith("design,metric,"))


    def test_command_line_writes_a_dated_folder_under_the_root(self):
        self.make_run("D1", 0, [eval_round(1000, mean_completion=0.4)])
        main(["--root", self.root])
        dated = os.path.join(self.root, "reports",
                             datetime.date.today().isoformat())
        self.assertTrue(os.path.exists(os.path.join(dated, "report.md")))

    def test_command_line_protocol_choice(self):
        self.make_run("D1", 0, [eval_round(1000)], protocol=2)
        main(["--root", self.root, "--out", self.out, "--protocol", "2",
              "--budget", str(BUDGET)])
        self.assertEqual(self.cell("final_outcomes", design="D1",
                                   metric="mean_completion")["runs"], "1")


class ExclusionTest(ReportTestCase):
    """Only finished runs of the report's protocol version count; every
    other run is listed with why it was left out."""

    def setUp(self):
        super().setUp()
        self.kept = self.make_run("D1", 0, [eval_round(1000, mean_completion=0.4)])
        self.old = self.make_run("D1", 1, [eval_round(1000, mean_completion=1.0)],
                                 protocol=0)
        self.ordinary = self.make_run("D1", 2, [eval_round(1000, mean_completion=1.0)],
                                      protocol=None)
        self.running = self.make_run("D1", 3, [eval_round(500, mean_completion=1.0)],
                                     status="running")
        self.report()

    def test_only_matching_finished_runs_are_in_the_tables(self):
        row = self.cell("final_outcomes", design="D1", metric="mean_completion")
        self.assertEqual(row["runs"], "1")
        self.assertNumber(row["iqm"], 0.4)

    def test_excluded_runs_are_listed_with_the_reason(self):
        excluded = {row["path"]: row["reason"]
                    for row in self.table("excluded_runs")}
        relative = lambda path: os.path.relpath(path, self.root)  # noqa: E731
        self.assertEqual(set(excluded), {relative(self.old),
                                         relative(self.ordinary),
                                         relative(self.running)})
        self.assertIn("protocol 0", excluded[relative(self.old)])
        self.assertIn("protocol none", excluded[relative(self.ordinary)])
        self.assertIn("not finished", excluded[relative(self.running)])


    def test_a_run_not_from_the_selected_config_is_left_out(self):
        self.write_selection("D1", [("X=1", {"X": 1}, 0.5, 0.0, None, 2),
                                    ("X=2", {"X": 2}, 0.9, 0.0, None, 1)],
                             selected="X=2")
        self.report()
        self.assertEqual(self.table("final_outcomes"), [])
        reasons = {row["path"]: row["reason"]
                   for row in self.table("excluded_runs")}
        self.assertIn("not the selected config",
                      reasons[os.path.relpath(self.kept, self.root)])

    def test_a_run_with_another_budget_is_left_out(self):
        short = self.make_run("D2", 0, [eval_round(1000)], budget=1000)
        self.report()
        reasons = {row["path"]: row["reason"]
                   for row in self.table("excluded_runs")}
        self.assertIn("budget 1000, not 1500",
                      reasons[os.path.relpath(short, self.root)])

    def test_a_run_without_evaluation_rounds_is_left_out(self):
        broken = self.make_run("D2", 0, [])
        self.report()
        reasons = {row["path"]: row["reason"]
                   for row in self.table("excluded_runs")}
        self.assertIn("no evaluation rounds",
                      reasons[os.path.relpath(broken, self.root)])


if __name__ == "__main__":
    unittest.main()
