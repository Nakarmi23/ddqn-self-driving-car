import math
import unittest

from game import reward
from game.reward import CarPose, StepSnapshot
from game.reward.d1 import D1
from game.reward.d2 import D2


def pose(vel=0.0, angle=0.0):
    return CarPose(x=100.0, y=100.0, front_x=100.0, front_y=120.0,
                   angle=angle, vel=vel)


def snapshot(vel=10.0, distance=200.0, error=0.0, passes=0, crashed=False,
             stalled=False, ray_hits=((100.0, 130.0),), progress=0.0,
             progress_delta=0.0, lane_offset=0.0, centreline_error=0.0):
    return StepSnapshot(
        before=pose(vel), after=pose(vel), max_vel=15, ray_hits=ray_hits,
        checkpoints_passed=passes, crashed=crashed, stalled=stalled,
        checkpoint_distance=distance, checkpoint_heading_error=error,
        track_progress=progress, track_progress_delta=progress_delta,
        lane_offset=lane_offset, centreline_heading_error=centreline_error)


def d1():
    _, _, config = reward.resolve(None, None)
    return D1(config)


class ResolveTest(unittest.TestCase):

    def test_no_selection_is_d1_default(self):
        design, name, config = reward.resolve(None, None)

        self.assertIs(design, D1)
        self.assertEqual(name, "default")
        self.assertEqual(config, D1.CONFIGS["default"])

    def test_d1_default_config_is_the_pre_refactor_constants(self):
        _, _, config = reward.resolve("D1", "default")

        self.assertEqual(config, {
            "CRASH_PENALTY_BASE": 50, "CHECKPOINT_BONUS": 100,
            "SPEED_WEIGHT": 0.1, "ALIGNMENT_WEIGHT": 0.04,
            "TIME_COST": 0.04 * 0.5, "PROGRESS_CLIP": 1.0,
            "WALL_PENALTY_THRESHOLD": 20, "WALL_PENALTY_WEIGHT": 0.5})

    def test_design_id_is_case_insensitive(self):
        self.assertIs(reward.resolve("d2", None)[0], D2)

    def test_unknown_design_or_config_is_refused(self):
        with self.assertRaises(ValueError):
            reward.resolve("D9", None)
        with self.assertRaises(ValueError):
            reward.resolve("D1", "nope")

    def test_config_must_have_exactly_the_design_constants(self):
        config = dict(D1.CONFIGS["default"])
        with self.assertRaises(ValueError):
            D1({**config, "EXTRA": 1})
        del config["TIME_COST"]
        with self.assertRaises(ValueError):
            D1(config)


class D1Test(unittest.TestCase):

    def test_components_are_named_in_order_and_sum_to_the_reward(self):
        design = d1()
        for s in (snapshot(), snapshot(distance=180.0, passes=1),
                  snapshot(distance=150.0, ray_hits=((5.0, 130.0), (9.0, 50.0))),
                  snapshot(distance=160.0, crashed=True)):
            value, components = design.step(s)

            self.assertEqual(tuple(components), D1.COMPONENTS)
            total = 0.0
            for name in D1.COMPONENTS:
                total += components[name]
            self.assertEqual(value, total)

    def test_first_step_of_an_episode_has_no_progress(self):
        design = d1()

        _, components = design.step(snapshot(distance=200.0))
        self.assertEqual(components["progress"], 0.0)
        _, components = design.step(snapshot(distance=185.0))
        self.assertAlmostEqual(components["progress"], 1.0)

        design.reset()
        _, components = design.step(snapshot(distance=100.0))
        self.assertEqual(components["progress"], 0.0)

    def test_progress_is_clipped(self):
        design = d1()
        design.step(snapshot(distance=200.0))

        _, components = design.step(snapshot(distance=100.0))

        self.assertEqual(components["progress"], 1.0)

    def test_pass_step_counts_the_remaining_distance_and_rebases(self):
        design = d1()
        design.step(snapshot(distance=6.0))

        # Passed: the 6 px left count as closed; the new checkpoint is 300 px
        # away, which only sets the next step's baseline.
        _, components = design.step(snapshot(distance=300.0, passes=1))
        self.assertAlmostEqual(components["progress"], 6.0 / 15)
        self.assertEqual(components["checkpoint_bonus"], 100)
        _, components = design.step(snapshot(distance=297.0))
        self.assertAlmostEqual(components["progress"], 3.0 / 15)

    def test_terminal_on_crash_and_stall_only(self):
        design = d1()

        for crashed, stalled in ((True, False), (False, True)):
            _, components = design.step(
                snapshot(vel=-10.0, crashed=crashed, stalled=stalled))
            self.assertEqual(components["terminal"], -60.0)
        _, components = design.step(snapshot(vel=-10.0))
        self.assertEqual(components["terminal"], 0.0)

    def test_shaping_terms(self):
        design = d1()

        _, components = design.step(snapshot(vel=15.0, error=math.pi / 3))

        self.assertAlmostEqual(components["speed"], 0.1 * 0.5)
        self.assertAlmostEqual(components["alignment"], 0.04 * (2 / 3))
        self.assertEqual(components["time_cost"], -0.02)

    def test_wall_proximity_below_the_threshold_only(self):
        design = d1()

        _, far = design.step(snapshot(ray_hits=((20.0, 130.0),)))
        _, near = design.step(snapshot(ray_hits=((13.0, 130.0), (5.0, 50.0))))

        self.assertEqual(far["wall_proximity"], 0.0)
        self.assertAlmostEqual(near["wall_proximity"],
                               -(0.9 * 0.5) - (0.9 * 0.5))


def d2(**config):
    return D2({**D2.CONFIGS["default"], **config})


class D2Test(unittest.TestCase):

    def test_progress_is_track_progress_over_max_vel_and_nothing_else(self):
        design = d2()

        _, forward = design.step(snapshot(progress_delta=12.0, progress=500.0,
                                          distance=5.0, error=2.0,
                                          lane_offset=0.9, passes=1,
                                          ray_hits=((1.0, 130.0),)))
        _, backward = design.step(snapshot(progress_delta=-3.0))

        self.assertEqual(forward, {"progress": 12.0 / 15, "terminal": 0.0})
        self.assertEqual(backward, {"progress": -3.0 / 15, "terminal": 0.0})

    def test_crash_terminal_grows_with_speed_squared(self):
        design = d2(CRASH_BASE=10.0, CRASH_SEVERITY=8.0)

        terminals = [design.step(snapshot(vel=vel, crashed=True))[1]["terminal"]
                     for vel in (0.0, 7.5, -7.5, 15.0)]

        self.assertEqual(terminals, [-10.0, -12.0, -12.0, -18.0])

    def test_stall_terminal_is_speed_independent(self):
        design = d2(CRASH_BASE=10.0, CRASH_SEVERITY=8.0)

        for vel in (0.0, 5.0, 15.0):
            _, components = design.step(snapshot(vel=vel, stalled=True))
            self.assertEqual(components["terminal"], -10.0)

    def test_crash_takes_precedence_over_stall(self):
        design = d2(CRASH_BASE=10.0, CRASH_SEVERITY=8.0)

        _, components = design.step(
            snapshot(vel=15.0, crashed=True, stalled=True))

        self.assertEqual(components["terminal"], -18.0)

    def test_components_sum_to_the_reward(self):
        design = d2()
        for s in (snapshot(progress_delta=7.3),
                  snapshot(progress_delta=-2.1, vel=11.0, crashed=True),
                  snapshot(progress_delta=0.4, stalled=True)):
            value, components = design.step(s)

            self.assertEqual(tuple(components), D2.COMPONENTS)
            self.assertEqual(value, reward.total(components))
            self.assertAlmostEqual(value, sum(components.values()))

    def test_rescaling_is_documented(self):
        import game.reward.d2 as module

        for term in ("Rescaling", "px", "max_vel", "Chae", "Abouelazm"):
            self.assertIn(term, module.__doc__)


if __name__ == "__main__":
    unittest.main()
