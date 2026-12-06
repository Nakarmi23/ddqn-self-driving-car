import unittest

from game.game_eval import (EpisodeOutcome, EvalResult, comfort_rates,
                            completion, episode_outcome, evaluation_starts,
                            is_better, lap_times, laps_completed,
                            meets_lap_target, summarize, summarize_round)


class LapsCompletedTest(unittest.TestCase):
    # The spawn sits behind checkpoint 0, so the first pass is the start
    # line, and a lap is every checkpoint after it including cp0 again.
    def test_crossing_the_start_line_is_not_a_lap(self):
        self.assertEqual(laps_completed(1, num_checkpoints=8), 0)

    def test_lap_counts_once_back_over_the_start_line(self):
        self.assertEqual(laps_completed(8, num_checkpoints=8), 0)
        self.assertEqual(laps_completed(9, num_checkpoints=8), 1)
        self.assertEqual(laps_completed(17, num_checkpoints=8), 2)

    def test_no_checkpoints_is_no_laps(self):
        self.assertEqual(laps_completed(0, num_checkpoints=8), 0)


class SummarizeTest(unittest.TestCase):
    def test_summary_of_greedy_episodes(self):
        # (reward, checkpoints passed) per episode, on an 8-checkpoint track.
        result = summarize([(120.0, 9), (40.0, 3), (200.0, 17)],
                           num_checkpoints=8)

        self.assertEqual(result, EvalResult(
            mean_reward=120.0, mean_checkpoints=29 / 3, min_checkpoints=3,
            mean_laps=1.0, min_laps=0))


def result(mean_checkpoints, min_checkpoints, mean_reward=0.0):
    return EvalResult(mean_reward=mean_reward, mean_checkpoints=mean_checkpoints,
                      min_checkpoints=min_checkpoints, mean_laps=0.0, min_laps=0)


class IsBetterTest(unittest.TestCase):
    def test_first_result_is_always_the_best_so_far(self):
        self.assertTrue(is_better(result(0, 0), None))

    def test_more_checkpoints_on_average_wins(self):
        self.assertTrue(is_better(result(6.0, 2), result(5.0, 4)))
        self.assertFalse(is_better(result(5.0, 4), result(6.0, 2)))

    def test_equal_average_falls_back_to_the_worst_episode(self):
        self.assertTrue(is_better(result(5.0, 4), result(5.0, 3)))

    def test_shaped_reward_does_not_count(self):
        self.assertFalse(is_better(result(5.0, 3, mean_reward=999.0),
                                   result(5.0, 3, mean_reward=1.0)))


class MeetsLapTargetTest(unittest.TestCase):
    def test_every_episode_must_reach_the_lap_target(self):
        all_two = summarize([(0.0, 17)] * 5, num_checkpoints=8)
        one_short = summarize([(0.0, 17)] * 4 + [(0.0, 16)], num_checkpoints=8)

        self.assertTrue(meets_lap_target(all_two, laps=2))
        self.assertFalse(meets_lap_target(one_short, laps=2))


if __name__ == "__main__":
    unittest.main()


class ComfortRatesTest(unittest.TestCase):
    # Actions: 0 noop, 1/2 accel/reverse, 3/4 left/right, 5/6 accel+left/
    # right, 7/8 reverse+left/right (Game._apply_action).
    def test_hand_written_sequence(self):
        actions = [3, 3, 0, 4, 6, 6, 1, 2, 7, 5, 1, 0, 2, 0, 0, 3, 4, 0, 0, 0]
        # 20 steps. Changes: every neighbouring pair that differs: 3->0,
        # 0->4, 4->6, 6->1, 1->2, 2->7, 7->5, 5->1, 1->0, 0->2, 2->0, 0->3,
        # 3->4, 4->0 = 14.
        # Steering (L=-1, R=+1, ignoring neutral steps): L L . R R R . . L L
        # . . . . . L R -> L->R, R->L, L->R = 3 reversals.
        # Throttle (A=+1, B=-1): . . . . A A A B B A A . B . . . . -> A->B,
        # B->A, A->B = 3 reversals.
        action_change, steering, throttle = comfort_rates(actions)

        self.assertAlmostEqual(action_change, 14 * 100 / 20)
        self.assertAlmostEqual(steering, 3 * 100 / 20)
        self.assertAlmostEqual(throttle, 3 * 100 / 20)

    def test_steady_steering_and_no_actions(self):
        self.assertEqual(comfort_rates([5, 3, 7, 0, 3]), (80.0, 0.0, 20.0))
        self.assertEqual(comfort_rates([]), (0.0, 0.0, 0.0))


class LapTimesAndCompletionTest(unittest.TestCase):
    def test_lap_times_are_steps_between_start_line_passes(self):
        self.assertEqual(lap_times([5, 105, 190, 280]), (100, 85, 90))
        self.assertEqual(lap_times([5]), ())
        self.assertEqual(lap_times([]), ())

    def test_completion_counts_from_the_start_line_and_caps_at_one(self):
        self.assertEqual(completion(0, num_checkpoints=8), 0.0)
        self.assertEqual(completion(1, num_checkpoints=8), 0.0)
        self.assertEqual(completion(13, num_checkpoints=8), 0.5)
        self.assertEqual(completion(25, num_checkpoints=8), 1.0)
        self.assertEqual(completion(30, num_checkpoints=8), 1.0)


class EvaluationStartsTest(unittest.TestCase):
    def test_starts_are_fixed_and_jittered_around_the_spawn(self):
        starts = evaluation_starts(100, 200, 90, lambda *start: True)

        self.assertEqual(len(starts), 10)
        self.assertEqual(len(set(starts)), 10)
        self.assertEqual(starts,
                         evaluation_starts(100, 200, 90, lambda *start: True))
        for x, y, rotation in starts:
            self.assertLessEqual(abs(x - 100), 5)
            self.assertLessEqual(abs(y - 200), 5)
            self.assertLessEqual(abs(rotation - 90), 5)

    def test_invalid_draws_are_redrawn(self):
        draws = []

        def every_other(*start):
            draws.append(start)
            return len(draws) % 2 == 0

        starts = evaluation_starts(100, 200, 90, every_other)

        self.assertEqual(starts, draws[1::2])
        self.assertEqual(len(starts), 10)

    def test_no_valid_start_is_an_error(self):
        with self.assertRaises(ValueError):
            evaluation_starts(0, 0, 0, lambda *start: False)


def outcome(termination, completion, lap_times=(), checkpoints=0,
            speed=1.0, reward=0.0):
    return EpisodeOutcome(
        termination=termination, steps=100, reward=reward,
        checkpoints_passed=checkpoints, laps=len(lap_times),
        completion=completion, lap_times=tuple(lap_times), mean_speed=speed,
        max_speed=2 * speed, min_ray_distance=0.5, action_change_rate=10.0,
        steering_reversal_rate=2.0, throttle_reversal_rate=1.0)


class SummarizeRoundTest(unittest.TestCase):
    def test_round_summary(self):
        summary = summarize_round([
            outcome("success", 1.0, (100, 90, 80), checkpoints=25, speed=4),
            outcome("crash", 0.5, (110,), checkpoints=13, speed=2),
            outcome("stall", 0.25, checkpoints=7, speed=3),
            outcome("truncation", 0.75, (120,), checkpoints=19, speed=3),
        ])

        self.assertEqual(summary.episodes, 4)
        self.assertEqual(summary.crash_rate, 0.25)
        self.assertEqual(summary.stall_rate, 0.25)
        self.assertEqual(summary.success_rate, 0.25)
        self.assertEqual(summary.mean_completion, 0.625)
        self.assertEqual(summary.min_completion, 0.25)
        # Pooled over every completed lap, not a mean of episode means.
        self.assertEqual(summary.mean_lap_time, 100.0)
        self.assertEqual(summary.mean_checkpoints, 16.0)
        self.assertEqual(summary.mean_speed, 3.0)
        self.assertEqual(summary.max_speed, 6.0)
        self.assertEqual(summary.min_ray_distance, 0.5)
        self.assertEqual(summary.action_change_rate, 10.0)
        self.assertEqual(summary.steering_reversal_rate, 2.0)
        self.assertEqual(summary.throttle_reversal_rate, 1.0)

    def test_no_completed_lap_has_no_lap_time(self):
        self.assertIsNone(summarize_round([outcome("crash", 0.1)]).mean_lap_time)

    def test_episode_outcome_from_recorded_steps(self):
        result = episode_outcome(
            "success", 12.5, checkpoints_passed=25, num_checkpoints=8,
            actions=[1, 1, 5, 6], speeds=[1.0, 2.0, 3.0, 2.0],
            min_ray_distance=0.3, start_line_steps=[1, 2, 3, 4])

        self.assertEqual(result.steps, 4)
        self.assertEqual(result.laps, 3)
        self.assertEqual(result.completion, 1.0)
        self.assertEqual(result.lap_times, (1, 1, 1))
        self.assertEqual(result.mean_speed, 2.0)
        self.assertEqual(result.max_speed, 3.0)
        self.assertEqual(result.action_change_rate, 50.0)
        self.assertEqual(result.steering_reversal_rate, 25.0)
        self.assertEqual(result.throttle_reversal_rate, 0.0)
