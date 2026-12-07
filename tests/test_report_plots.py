"""The comparison report's plots (issue #37), through write_report on
fixture run directories. Each plot's data also goes out as a CSV, which is
what the values are checked against; the PNGs are checked to exist, be
images and be linked from report.md. Expected values are worked by hand."""
import csv
import os
import subprocess
import sys

from tests import require_report_stack

require_report_stack()

from tests.test_report import ReportTestCase, eval_round  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class PlotTestCase(ReportTestCase):

    def assertPlot(self, name):
        """`name`.png is a PNG and report.md links it."""
        path = os.path.join(self.out, name + ".png")
        self.assertTrue(os.path.exists(path), name + ".png")
        with open(path, "rb") as f:
            self.assertEqual(f.read(8), PNG_SIGNATURE, name + ".png")
        with open(os.path.join(self.out, "report.md"), encoding="utf-8") as f:
            self.assertIn(f"]({name}.png)", f.read())

    def write_log(self, run_dir, name, columns, rows):
        with open(os.path.join(run_dir, "logs", name), "w", newline="",
                  encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)


class LearningCurvesTest(PlotTestCase):
    """Completion and crash rate per round: IQM over seeds with a 95 %
    bootstrap band, per design."""

    def setUp(self):
        super().setUp()
        for seed, (first, last) in enumerate([(0.0, 0.5), (1.0, 1.0)]):
            self.make_run("D1", seed, [
                eval_round(500, mean_completion=first, crash_rate=1 - first),
                eval_round(1000, mean_completion=0.3),  # rerun below wins
                eval_round(1000, mean_completion=last, crash_rate=0)])
        self.report()

    def curve(self, design, metric, step):
        return self.cell("learning_curves", design=design, metric=metric,
                         step=str(step))

    def test_iqm_and_band_per_round(self):
        # Two seeds: IQM is their mean, resampled IQMs span both values.
        row = self.curve("D1", "mean_completion", 500)
        self.assertEqual(row["runs"], "2")
        self.assertNumber(row["iqm"], 0.5)
        self.assertNumber(row["ci_low"], 0.0)
        self.assertNumber(row["ci_high"], 1.0)
        self.assertNumber(self.curve("D1", "mean_completion", 1000)["iqm"],
                          0.75)
        self.assertNumber(self.curve("D1", "crash_rate", 1000)["iqm"], 0.0)

    def test_plot_is_written_and_linked(self):
        self.assertPlot("learning_curves")


class ParetoTest(PlotTestCase):
    """Lap time × crash rate of each run's final policy: one point per
    seed, plus the design's IQM."""

    def setUp(self):
        super().setUp()
        for seed, (lap_time, crash) in enumerate([(40, 0.1), (50, 0.3)]):
            self.make_run("D1", seed, [
                # An earlier, better round must not appear.
                eval_round(500, mean_lap_time=20, crash_rate=0, new_best=1),
                eval_round(1000, mean_lap_time=lap_time, crash_rate=crash)])
        # A seed that completed no lap has no lap time.
        self.make_run("D2", 0, [eval_round(1000, crash_rate=1)])
        self.report()

    def test_one_point_per_seed_from_the_final_round(self):
        points = {(r["design"], r["seed"]): r for r in self.table("pareto")
                  if r["kind"] == "seed"}
        self.assertEqual(set(points), {("D1", "0"), ("D1", "1"), ("D2", "0")})
        self.assertNumber(points["D1", "0"]["lap_time"], 40)
        self.assertNumber(points["D1", "0"]["crash_rate"], 0.1)
        self.assertNumber(points["D1", "1"]["lap_time"], 50)
        self.assertNumber(points["D2", "0"]["lap_time"], float("nan"))
        self.assertNumber(points["D2", "0"]["crash_rate"], 1)

    def test_iqm_marker_counts_every_seed_for_crash_rate(self):
        # A seed with no lap time still counts for crash rate, else a
        # design's crash rate is read off its luckier seeds only.
        self.make_run("D1", 2, [eval_round(1000, crash_rate=0.9)])
        self.report()
        iqm = {r["design"]: r for r in self.table("pareto")
               if r["kind"] == "iqm"}
        # Lap times 40, 50 -> 45; crash rates 0.1, 0.3, 0.9 -> cut none.
        self.assertNumber(iqm["D1"]["lap_time"], 45)
        self.assertNumber(iqm["D1"]["crash_rate"], 1.3 / 3)
        # No seed with a lap: no lap time, but a crash rate.
        self.assertNumber(iqm["D2"]["lap_time"], float("nan"))
        self.assertNumber(iqm["D2"]["crash_rate"], 1)

    def test_plot_is_written_and_linked(self):
        self.assertPlot("pareto")


class ComfortTest(PlotTestCase):
    """Comfort rates of the final policy per design: IQM and CI bars."""

    def setUp(self):
        super().setUp()
        for seed, rate in enumerate([2, 4]):
            self.make_run("D3", seed, [
                eval_round(500, action_change_rate=99),
                eval_round(1000, action_change_rate=rate,
                           steering_reversal_rate=1,
                           throttle_reversal_rate=0.5)])
        self.report()

    def test_bars_are_final_policy_iqm_with_ci(self):
        rows = {r["metric"]: r for r in self.table("comfort")
                if r["design"] == "D3"}
        self.assertEqual(set(rows), {"action_change_rate",
                                     "steering_reversal_rate",
                                     "throttle_reversal_rate"})
        self.assertNumber(rows["action_change_rate"]["iqm"], 3)
        self.assertNumber(rows["action_change_rate"]["ci_low"], 2)
        self.assertNumber(rows["action_change_rate"]["ci_high"], 4)
        self.assertNumber(rows["steering_reversal_rate"]["iqm"], 1)
        self.assertNumber(rows["throttle_reversal_rate"]["iqm"], 0.5)

    def test_plot_is_written_and_linked(self):
        self.assertPlot("comfort")


class TdErrorTest(PlotTestCase):
    """Per design, the distribution of the mean |TD error| of each
    learning step, pooled over seeds (the Huber-scale confound)."""

    def setUp(self):
        super().setUp()
        for seed, values in enumerate([(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)]):
            run = self.make_run("D1", seed, [eval_round(1000)])
            self.write_log(run, "training_metrics.csv",
                           ["step", "loss", "avg_td_error"],
                           [(i, 0.5, v) for i, v in enumerate(values)])
        # A run without a training log adds nothing.
        self.make_run("D1", 2, [eval_round(1000)])
        self.report()

    def test_quantiles_pooled_over_seeds(self):
        row = self.cell("td_errors", design="D1")
        self.assertEqual(row["runs"], "2")
        self.assertEqual(row["learning_steps"], "10")
        # 1 … 10, linear interpolation between order statistics.
        self.assertNumber(row["p5"], 1.45)
        self.assertNumber(row["p25"], 3.25)
        self.assertNumber(row["median"], 5.5)
        self.assertNumber(row["p75"], 7.75)
        self.assertNumber(row["p95"], 9.55)
        self.assertNumber(row["mean"], 5.5)

    def test_d6_heads_apart(self):
        # D6 logs the sum of its heads' |TD error| as avg_td_error; each
        # head is set against the single-head designs on its own.
        run = self.make_run("D6", 0, [eval_round(1000)])
        self.write_log(run, "training_metrics.csv",
                       ["step", "loss", "avg_td_error", "loss_safe",
                        "loss_prog", "td_error_safe", "td_error_prog"],
                       [(0, 0, 9, 0, 0, 1, 8), (1, 0, 9, 0, 0, 3, 6)])
        self.report()
        heads = {r["head"]: r for r in self.table("td_errors")
                 if r["design"] == "D6"}
        self.assertEqual(set(heads), {"safety", "progress"})
        self.assertNumber(heads["safety"]["mean"], 2)
        self.assertNumber(heads["progress"]["mean"], 7)
        self.assertEqual(self.cell("td_errors", design="D1")["head"], "")

    def test_plot_is_written_and_linked(self):
        self.assertPlot("td_errors")


class RewardComponentsTest(PlotTestCase):
    """Per design and reward component, the distribution of its
    per-episode values in the training episode log, pooled over seeds."""

    COLUMNS = ["episode", "reward", "steps", "epsilon", "termination",
               "checkpoints_passed", "mean_speed", "reward_progress",
               "reward_safety_gate", "reward_lane_gate", "reward_terminal"]

    def setUp(self):
        super().setUp()
        for seed, progress in enumerate([(1, 2), (3, 4)]):
            run = self.make_run("D5", seed, [eval_round(1000)])
            self.write_log(run, "episode_rewards.csv", self.COLUMNS, [
                (i + 1, 0, 100, 1, "crash", 0, 1, p, 0.5, 1, -10)
                for i, p in enumerate(progress)])
        self.report()

    def components(self):
        return {r["component"]: r for r in self.table("reward_components")
                if r["design"] == "D5"}

    def test_every_logged_component_in_log_order(self):
        self.assertEqual([r["component"] for r in self.table(
            "reward_components")],
            ["progress", "safety_gate", "lane_gate", "terminal"])

    def test_episode_values_pooled_over_seeds(self):
        progress = self.components()["progress"]
        self.assertEqual(progress["runs"], "2")
        self.assertEqual(progress["episodes"], "4")
        self.assertNumber(progress["median"], 2.5)
        self.assertNumber(progress["p25"], 1.75)
        self.assertNumber(self.components()["terminal"]["mean"], -10)

    def test_factors_are_per_step_means_and_the_rest_episode_sums(self):
        kinds = {name: row["aggregation"] for name, row in self.components().items()}
        self.assertEqual(kinds, {"progress": "episode sum",
                                 "safety_gate": "per-step mean",
                                 "lane_gate": "per-step mean",
                                 "terminal": "episode sum"})

    def test_plot_is_written_and_linked(self):
        self.assertPlot("reward_components")


class EveryPlotTest(PlotTestCase):
    """Every plot is drawn and linked however many designs have runs."""

    PLOTS = ("learning_curves", "pareto", "comfort", "td_errors",
             "reward_components")

    def make_full_run(self, design, seed):
        run = self.make_run(design, seed, [
            eval_round(step, mean_completion=step / 3000 + seed / 10,
                       crash_rate=1 - step / 1500, mean_lap_time=60 - seed,
                       action_change_rate=seed + 1)
            for step in (500, 1000, 1500)])
        self.write_log(run, "training_metrics.csv",
                       ["step", "loss", "avg_td_error"],
                       [(i, 0.1, 0.1 * (i + 1)) for i in range(20)])
        self.write_log(run, "episode_rewards.csv",
                       ["episode", "reward", "steps", "reward_progress",
                        "reward_terminal"],
                       [(i, 0, 50, i, -5) for i in range(1, 6)])

    def assertEveryPlot(self):
        for name in self.PLOTS:
            self.assertPlot(name)

    def test_without_any_runs(self):
        self.report()
        self.assertEveryPlot()

    def test_with_one_design(self):
        self.make_full_run("D4", 0)
        self.report()
        self.assertEveryPlot()

    def test_with_six_designs(self):
        for design in ("D1", "D2", "D3", "D4", "D5", "D6"):
            for seed in range(3):
                self.make_full_run(design, seed)
        self.report()
        self.assertEveryPlot()

    def test_without_a_display(self):
        # A fresh process with no display: matplotlib must not reach for a
        # GUI backend.
        self.make_full_run("D1", 0)
        env = {k: v for k, v in os.environ.items()
               if k not in ("DISPLAY", "MPLBACKEND", "WAYLAND_DISPLAY")}
        result = subprocess.run(
            [sys.executable, "-m", "scripts.report", "--root", self.root,
             "--out", self.out, "--budget", "1500"],
            cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEveryPlot()


if __name__ == "__main__":
    import unittest
    unittest.main()
