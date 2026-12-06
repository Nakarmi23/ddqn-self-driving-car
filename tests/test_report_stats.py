"""The report's statistics over seeds (issue #36): IQM, percentile
bootstrap CI and probability of improvement. Expected values are worked by
hand."""
import math
import unittest

from scripts.report_stats import bootstrap_ci, iqm, probability_of_improvement


class IqmTest(unittest.TestCase):
    """Mean of the middle half: a quarter (rounded down) cut from each end."""

    def test_five_seeds_drop_the_lowest_and_highest(self):
        # sorted 1, 2, 3, 10, 100 -> mean(2, 3, 10)
        self.assertAlmostEqual(iqm([10, 1, 2, 3, 100]), 5.0)

    def test_four_seeds_keep_the_middle_two(self):
        self.assertAlmostEqual(iqm([4, 1, 3, 2]), 2.5)

    def test_eight_seeds_drop_two_from_each_end(self):
        # sorted 0, 0, 1, 2, 3, 4, 50, 60 -> mean(1, 2, 3, 4)
        self.assertAlmostEqual(iqm([60, 0, 3, 1, 50, 2, 4, 0]), 2.5)

    def test_fewer_than_four_seeds_is_the_plain_mean(self):
        self.assertAlmostEqual(iqm([1, 2, 6]), 3.0)

    def test_missing_values_are_left_out(self):
        # A seed that completed no lap has no lap time.
        self.assertAlmostEqual(iqm([float("nan"), 4, 2]), 3.0)

    def test_no_values_is_nan(self):
        self.assertTrue(math.isnan(iqm([])))


class BootstrapCiTest(unittest.TestCase):
    """95 % percentile interval of the IQM over seeds resampled with
    replacement, from a fixed seed."""

    def test_two_seeds_span_both_values(self):
        # A resample of {0, 10} has IQM (= mean, nothing cut) 0, 5 or 10
        # with probability 1/4, 1/2, 1/4: the 2.5 and 97.5 percentiles are
        # 0 and 10.
        self.assertEqual(bootstrap_ci([0, 10]), (0.0, 10.0))

    def test_narrow_interval_of_two_seeds_is_the_midpoint(self):
        # The 30th and 70th percentiles of {0 w.p. 1/4, 5 w.p. 1/2,
        # 10 w.p. 1/4} both fall on 5.
        self.assertEqual(bootstrap_ci([0, 10], level=0.4), (5.0, 5.0))

    def test_one_seed_has_no_spread(self):
        self.assertEqual(bootstrap_ci([0.7]), (0.7, 0.7))

    def test_fixed_seed_gives_the_same_interval(self):
        values = [0.1, 0.4, 0.35, 0.9, 0.6]
        self.assertEqual(bootstrap_ci(values), bootstrap_ci(values))
        low, high = bootstrap_ci(values)
        self.assertTrue(0.1 <= low < iqm(values) < high <= 0.9)

    def test_missing_values_are_left_out(self):
        self.assertEqual(bootstrap_ci([float("nan"), 3.0]), (3.0, 3.0))

    def test_no_values_is_nan(self):
        low, high = bootstrap_ci([])
        self.assertTrue(math.isnan(low) and math.isnan(high))


class ProbabilityOfImprovementTest(unittest.TestCase):
    """P(X > Y) over every pair of a seed of X and a seed of Y, a tie
    counting half."""

    def test_pairs_with_ties_counting_half(self):
        # 3 vs 1, 2, 3: 1 + 1 + 0.5; 4 vs 1, 2, 3: 1 + 1 + 1 -> 5.5 / 6
        self.assertAlmostEqual(
            probability_of_improvement([3, 4], [1, 2, 3]), 5.5 / 6)

    def test_lower_is_better_counts_the_other_way(self):
        # lower wins: 3 vs 1, 2, 3: 0 + 0 + 0.5; 4 vs 1, 2, 3: 0
        self.assertAlmostEqual(
            probability_of_improvement([3, 4], [1, 2, 3],
                                       higher_is_better=False), 0.5 / 6)

    def test_identical_designs_are_even(self):
        self.assertAlmostEqual(probability_of_improvement([1, 2], [1, 2]), 0.5)

    def test_missing_values_are_left_out(self):
        nan = float("nan")
        self.assertAlmostEqual(
            probability_of_improvement([5, nan], [1, nan, 9]), 0.5)

    def test_no_values_on_either_side_is_nan(self):
        self.assertTrue(math.isnan(probability_of_improvement([], [1])))
        self.assertTrue(math.isnan(probability_of_improvement([1], [])))


if __name__ == "__main__":
    unittest.main()
