import math
import unittest

from game import reward
from game.reward import CarPose, StepSnapshot
from game.reward.d1 import D1
from game.reward.d2 import D2
from game.reward.d3 import D3
from game.reward.d4 import D4
from game.reward.d5 import D5
from game.reward.d6 import D6


def pose(vel=0.0, angle=0.0):
    return CarPose(x=100.0, y=100.0, front_x=100.0, front_y=120.0,
                   angle=angle, vel=vel)


def snapshot(vel=10.0, distance=200.0, error=0.0, passes=0, crashed=False,
             stalled=False, ray_hits=((100.0, 130.0),), progress=0.0,
             progress_delta=0.0, lane_offset=0.0, centreline_error=0.0,
             ttc=None):
    return StepSnapshot(
        before=pose(vel), after=pose(vel), max_vel=15, ray_hits=ray_hits,
        checkpoints_passed=passes, crashed=crashed, stalled=stalled,
        checkpoint_distance=distance, checkpoint_heading_error=error,
        track_progress=progress, track_progress_delta=progress_delta,
        lane_offset=lane_offset, centreline_heading_error=centreline_error,
        wall_ttc=ttc)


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


def d3(**config):
    return D3({**D3.CONFIGS["default"], **config})


class D3Test(unittest.TestCase):

    def reward(self, design=None, **kwargs):
        return (design or d3()).step(snapshot(**kwargs))[0]

    def test_full_speed_along_the_tangent_on_the_centreline_is_maximal(self):
        best = self.reward(vel=15.0)

        self.assertEqual(best, D3.CONFIGS["default"]["HEADING_WEIGHT"])
        for kwargs in ({"vel": 10.0}, {"vel": 0.0},
                       {"vel": 15.0, "centreline_error": 0.3},
                       {"vel": 15.0, "centreline_error": -0.3},
                       {"vel": 15.0, "lane_offset": 0.2},
                       {"vel": 15.0, "lane_offset": -0.2},
                       {"vel": 12.0, "centreline_error": 0.1,
                        "lane_offset": 0.5}):
            with self.subTest(**kwargs):
                self.assertLess(self.reward(**kwargs), best)

    def test_tracking_term_is_speed_fraction_times_cos_heading_error(self):
        design = d3(HEADING_WEIGHT=0.5)

        _, components = design.step(snapshot(vel=7.5,
                                              centreline_error=math.pi / 3))

        self.assertAlmostEqual(components["tracking"], 0.5 * 0.5 * 0.5)
        self.assertEqual(components["lane"], 0.0)

    def test_driving_backwards_is_negative(self):
        for kwargs in ({"vel": -5.0},  # reversing along the tangent
                       {"vel": 10.0, "centreline_error": math.pi},  # wrong way
                       {"vel": 10.0, "centreline_error": -2.5}):
            with self.subTest(**kwargs):
                self.assertLess(self.reward(**kwargs), 0.0)

    def test_offset_lowers_the_reward_on_either_side(self):
        design = d3(CROSS_TRACK_WEIGHT=0.5)

        rewards = [self.reward(design, vel=15.0, lane_offset=offset)
                   for offset in (0.0, 0.4, 0.8)]
        left = self.reward(design, vel=15.0, lane_offset=-0.4)

        self.assertGreater(rewards[0], rewards[1])
        self.assertGreater(rewards[1], rewards[2])
        self.assertEqual(left, rewards[1])
        self.assertAlmostEqual(rewards[0] - rewards[2], 0.5 * 0.8)

    def test_ignores_checkpoints_rays_and_track_progress(self):
        plain = self.reward(vel=9.0, centreline_error=0.2, lane_offset=0.3)

        self.assertEqual(plain, self.reward(
            vel=9.0, centreline_error=0.2, lane_offset=0.3, distance=3.0,
            error=2.0, passes=2, ray_hits=((1.0, 130.0),), progress=900.0,
            progress_delta=-14.0))

    def test_terminal_is_d2s_for_the_same_snapshot(self):
        d2_design, d3_design = d2(), d3()
        for s in (snapshot(), snapshot(vel=0.0, crashed=True),
                  snapshot(vel=-9.0, crashed=True),
                  snapshot(vel=15.0, crashed=True, lane_offset=1.1),
                  snapshot(vel=4.0, stalled=True),
                  snapshot(vel=15.0, crashed=True, stalled=True)):
            self.assertEqual(d3_design.step(s)[1]["terminal"],
                             d2_design.step(s)[1]["terminal"])

    def test_default_terminal_constants_are_d2s(self):
        for name in ("CRASH_BASE", "CRASH_SEVERITY"):
            self.assertEqual(D3.CONFIGS["default"][name],
                             D2.CONFIGS["default"][name])

    def test_components_are_named_in_order_and_sum_to_the_reward(self):
        design = d3()
        for s in (snapshot(vel=15.0),
                  snapshot(vel=11.0, centreline_error=0.7, lane_offset=-0.6),
                  snapshot(vel=-3.0, lane_offset=0.9, crashed=True),
                  snapshot(vel=2.0, centreline_error=-1.9, stalled=True)):
            value, components = design.step(s)

            self.assertEqual(tuple(components), D3.COMPONENTS)
            self.assertEqual(tuple(components),
                             ("tracking", "lane", "terminal"))
            self.assertEqual(value, reward.total(components))
            self.assertAlmostEqual(value, sum(components.values()))

    def test_resolves_case_insensitively(self):
        self.assertIs(reward.resolve("d3", None)[0], D3)

    def test_rescaling_is_documented(self):
        import game.reward.d3 as module

        for term in ("Rescaling", "px", "max_vel", "Evans", "lane offset"):
            self.assertIn(term, module.__doc__)


def d4(**config):
    return D4({**D4.CONFIGS["default"], **config})


class D4Test(unittest.TestCase):

    def ttc_term(self, ttc, **config):
        return d4(**config).step(snapshot(ttc=ttc))[1]["ttc"]

    def test_no_ttc_penalty_when_undefined_or_at_least_ttc_max(self):
        for ttc in (None, 8.0, 8.5, 100.0):
            with self.subTest(ttc=ttc):
                self.assertEqual(self.ttc_term(ttc, TTC_MAX=8.0, W_TTC=0.5),
                                 0.0)

    def test_ttc_penalty_grows_as_ttc_shrinks_and_is_capped_at_the_floor(self):
        terms = [self.ttc_term(ttc, TTC_MAX=8.0, W_TTC=0.5)
                 for ttc in (6.0, 4.0, 2.0, 0.8, 0.4, 0.0)]

        self.assertAlmostEqual(terms[0], 0.5 * math.log(6.0 / 8.0))
        self.assertAlmostEqual(terms[1], 0.5 * math.log(0.5))
        self.assertAlmostEqual(terms[3], 0.5 * math.log(0.1))
        self.assertEqual(terms[3:], [terms[3]] * 3)  # the 0.1 floor
        for nearer, farther in zip(terms[1:4], terms[:3]):
            self.assertLess(nearer, farther)

    def test_ttc_max_is_in_steps(self):
        # TTC and TTC_MAX are both steps: half of TTC_MAX is log(0.5)
        # whatever TTC_MAX is, with no seconds conversion in between.
        for ttc_max in (3.0, 8.0):
            self.assertAlmostEqual(
                self.ttc_term(ttc_max / 2, TTC_MAX=ttc_max, W_TTC=1.0),
                math.log(0.5))

    def test_lane_progress_and_terminal(self):
        design = d4(W_LANE=0.1, CRASH_BASE=10.0, CRASH_SEVERITY=8.0)

        _, left = design.step(snapshot(lane_offset=-0.6, progress_delta=9.0))
        _, crash = design.step(snapshot(vel=15.0, crashed=True))
        _, stall = design.step(snapshot(vel=15.0, stalled=True))

        self.assertAlmostEqual(left["lane"], -0.06)
        self.assertEqual(left["progress"], 9.0 / 15)
        self.assertEqual(left["terminal"], 0.0)
        self.assertEqual(crash["terminal"], -18.0)
        self.assertEqual(stall["terminal"], -10.0)

    def test_progress_and_terminal_are_d2s(self):
        design, base = d4(), D2(D2.CONFIGS["default"])
        for s in (snapshot(progress_delta=-2.5),
                  snapshot(progress_delta=7.0, vel=12.0, crashed=True),
                  snapshot(stalled=True)):
            _, mine = design.step(s)
            _, theirs = base.step(s)
            self.assertEqual(mine["progress"], theirs["progress"])
            self.assertEqual(mine["terminal"], theirs["terminal"])

    def test_components_sum_to_the_reward(self):
        design = d4(W_TTC=0.5)
        for s in (snapshot(progress_delta=7.3, ttc=2.0, lane_offset=0.4),
                  snapshot(progress_delta=-2.1, vel=11.0, crashed=True,
                           ttc=0.3, lane_offset=-1.1),
                  snapshot(progress_delta=0.4, stalled=True)):
            value, components = design.step(s)

            self.assertEqual(tuple(components), D4.COMPONENTS)
            self.assertEqual(value, reward.total(components))
            self.assertAlmostEqual(value, sum(components.values()))

    def test_resolves_by_id_and_rescaling_is_documented(self):
        import game.reward.d4 as module

        self.assertIs(reward.resolve("d4", None)[0], D4)
        for term in ("Rescaling", "steps", "Abouelazm", "TTC_MAX"):
            self.assertIn(term, module.__doc__)


def d5(**config):
    return D5({**D5.CONFIGS["default"], **config})


class D5Test(unittest.TestCase):
    """D5, the multiplicative safety gate (issue #33)."""

    def test_backward_progress_is_never_gated(self):
        for config in ({"LANE_GATE": True, "GATE_EPSILON": 0.05},
                       {"LANE_GATE": False, "GATE_EPSILON": 0.2}):
            design = d5(**config)
            for ttc, offset in ((None, 0.0), (0.0, 0.0), (1.0, 0.95),
                                (100.0, -1.3)):
                with self.subTest(config=config, ttc=ttc, offset=offset):
                    _, components = design.step(snapshot(
                        progress_delta=-6.0, ttc=ttc, lane_offset=offset))
                    self.assertEqual(components["progress"], -6.0 / 15)

    def test_with_both_gates_at_1_forward_reward_is_d2s(self):
        base = D2(D2.CONFIGS["default"])
        for lane_gate in (True, False):
            design = d5(LANE_GATE=lane_gate)
            for s in (snapshot(progress_delta=9.0),
                      snapshot(progress_delta=15.0, ttc=8.0),
                      snapshot(progress_delta=4.0, ttc=50.0),
                      snapshot(progress_delta=3.0, vel=12.0, crashed=True),
                      snapshot(progress_delta=0.5, stalled=True)):
                with self.subTest(lane_gate=lane_gate, s=s):
                    value, components = design.step(s)
                    self.assertEqual(components["safety_gate"], 1.0)
                    self.assertEqual(components["lane_gate"], 1.0)
                    self.assertEqual(value, base.step(s)[0])

    def test_forward_progress_is_scaled_by_both_gates(self):
        design = d5(TTC_MAX=8.0, GATE_EPSILON=0.05)

        _, components = design.step(snapshot(
            progress_delta=12.0, ttc=4.0, lane_offset=-0.25))

        self.assertEqual(components["safety_gate"], 0.5)
        self.assertEqual(components["lane_gate"], 0.75)
        self.assertAlmostEqual(components["progress"], 12.0 / 15 * 0.5 * 0.75)

    def test_gates_never_drop_below_epsilon(self):
        for epsilon in (0.05, 0.2):
            design = d5(GATE_EPSILON=epsilon, TTC_MAX=3.0)
            for ttc in (None, 0.0, 0.01, 0.1, 0.5, 2.9, 3.0, 9.0):
                for offset in (0.0, 0.5, -0.9, 1.0, -1.0, 1.7, -40.0):
                    _, components = design.step(snapshot(
                        progress_delta=10.0, ttc=ttc, lane_offset=offset))
                    for gate in ("safety_gate", "lane_gate"):
                        self.assertGreaterEqual(components[gate], epsilon)
                        self.assertLessEqual(components[gate], 1.0)
            _, floor = design.step(snapshot(
                progress_delta=15.0, ttc=0.0, lane_offset=2.0))
            self.assertEqual(floor["safety_gate"], epsilon)
            self.assertEqual(floor["lane_gate"], epsilon)
            self.assertAlmostEqual(floor["progress"], epsilon * epsilon)

    def test_undefined_ttc_opens_the_safety_gate(self):
        _, components = d5().step(snapshot(progress_delta=5.0, ttc=None))

        self.assertEqual(components["safety_gate"], 1.0)

    def test_lane_gate_off_is_1_whatever_the_offset(self):
        design = d5(LANE_GATE=False)
        for offset in (0.0, 0.6, -1.0, 3.0):
            _, components = design.step(snapshot(
                progress_delta=6.0, lane_offset=offset))
            self.assertEqual(components["lane_gate"], 1.0)
            self.assertEqual(components["progress"], 6.0 / 15)

    def test_reads_the_same_ttc_and_offset_as_d4(self):
        # One snapshot: D4's penalties and D5's gates are functions of the
        # same two values, with the same TTC_MAX key.
        d4_design = d4(TTC_MAX=8.0, W_TTC=1.0, W_LANE=1.0)
        d5_design = d5(TTC_MAX=8.0, GATE_EPSILON=0.0001)
        for ttc, offset in ((2.0, 0.3), (6.0, -0.7), (None, 0.1)):
            s = snapshot(progress_delta=10.0, ttc=ttc, lane_offset=offset)
            _, four = d4_design.step(s)
            _, five = d5_design.step(s)
            with self.subTest(ttc=ttc, offset=offset):
                self.assertAlmostEqual(math.exp(four["ttc"]),
                                       five["safety_gate"])
                self.assertAlmostEqual(1.0 + four["lane"], five["lane_gate"])

    def test_terminal_is_d2s(self):
        base = D2(D2.CONFIGS["default"])
        for s in (snapshot(vel=15.0, crashed=True, ttc=0.1),
                  snapshot(vel=5.0, crashed=True), snapshot(stalled=True),
                  snapshot()):
            self.assertEqual(d5().step(s)[1]["terminal"],
                             base.step(s)[1]["terminal"])

    def test_default_shared_constants_are_d2s_and_d4s(self):
        config = D5.CONFIGS["default"]
        for key in ("CRASH_BASE", "CRASH_SEVERITY"):
            self.assertEqual(config[key], D2.CONFIGS["default"][key])
        self.assertEqual(config["TTC_MAX"], D4.CONFIGS["default"]["TTC_MAX"])

    def test_gates_are_reported_but_not_added(self):
        design = d5()
        for s in (snapshot(progress_delta=7.3, ttc=2.0, lane_offset=0.4),
                  snapshot(progress_delta=-2.1, vel=11.0, crashed=True,
                           ttc=0.3, lane_offset=-1.1),
                  snapshot(progress_delta=0.4, stalled=True)):
            value, components = design.step(s)

            self.assertEqual(tuple(components), D5.COMPONENTS)
            self.assertEqual(set(D5.FACTORS), {"safety_gate", "lane_gate"})
            self.assertEqual(value, reward.total(components, D5.FACTORS))
            self.assertEqual(value,
                             components["progress"] + components["terminal"])

    def test_invalid_constants_are_refused(self):
        for config in ({"LANE_GATE": "false"}, {"LANE_GATE": 0},
                       {"TTC_MAX": 0}, {"TTC_MAX": -3.0},
                       {"GATE_EPSILON": -0.1}, {"GATE_EPSILON": 1.5}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                d5(**config)

    def test_resolves_by_id_and_rescaling_is_documented(self):
        import game.reward.d5 as module

        self.assertIs(reward.resolve("d5", None)[0], D5)
        for term in ("Rescaling", "steps", "CaRL", "Mysore", "TTC_MAX"):
            self.assertIn(term, module.__doc__)


def d6(**config):
    return D6({**D6.CONFIGS["default"], **config})


class D6Test(unittest.TestCase):
    """D6's reward channels (issue #34); its learner is tested in
    tests/test_lexicographic_agent.py."""

    def test_safety_is_minus_one_on_crash_or_stall_only(self):
        design = d6()
        cases = ((snapshot(progress_delta=5.0), 0.0),
                 (snapshot(crashed=True), -1.0),
                 (snapshot(stalled=True), -1.0),
                 (snapshot(crashed=True, stalled=True), -1.0))
        for s, safety in cases:
            self.assertEqual(design.step(s)[1]["safety"], safety)

    def test_progress_channel_is_d2s_progress_plus_terminal(self):
        constants = {"CRASH_BASE": 30.0, "CRASH_SEVERITY": 7.5}
        design, base = d6(**constants), d2(**constants)
        for s in (snapshot(progress_delta=12.0, lane_offset=0.9, ttc=1.0),
                  snapshot(progress_delta=-3.0, vel=11.0, crashed=True),
                  snapshot(progress_delta=0.4, stalled=True)):
            d2_reward, d2_components = base.step(s)
            _, components = design.step(s)

            self.assertEqual(components["progress"], d2_components["progress"])
            self.assertEqual(components["terminal"], d2_components["terminal"])
            self.assertEqual(design.channel_rewards(components),
                             (components["safety"], d2_reward))

    def test_components_sum_to_the_reward(self):
        design = d6()
        for s in (snapshot(progress_delta=7.3),
                  snapshot(progress_delta=-2.1, vel=11.0, crashed=True)):
            value, components = design.step(s)

            self.assertEqual(tuple(components), D6.COMPONENTS)
            self.assertEqual(value, reward.total(components))

    def test_config_holds_tau_and_d2s_default_terminal(self):
        self.assertEqual(D6.CONFIGS["default"],
                         {"TAU": -0.2, **D2.CONFIGS["default"]})
        self.assertEqual(d6(TAU=-0.05).threshold, -0.05)
        self.assertIs(reward.resolve("d6", None)[0], D6)

    def test_single_reward_designs_have_no_channels(self):
        for design in (d1(), d2(), d3(), D4(D4.CONFIGS["default"]), d5()):
            self.assertIsNone(design.channel_rewards(
                design.step(snapshot(progress_delta=1.0))[1]))


if __name__ == "__main__":
    unittest.main()
