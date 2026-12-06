"""Shared track signals on synthetic tracks with known answers (issue #30)."""
import math
import unittest

from game.game_checkpoint import Checkpoint
from game.track_signals import (Centreline, ProgressTracker, WINDOW,
                                heading_error, wall_ttc)

HALF = 30.0  # corridor half-width


def rectangle_loop(width, height, spacing=100.0):
    """Checkpoints across a rectangular corridor centred on the rectangle
    (0, 0)–(width, height), driven clockwise on screen (y down): right along
    the top, down the right side, left along the bottom, up the left side.
    Checkpoints sit at spacing/2, 3·spacing/2, ... along each side, each
    2·HALF long, across the direction of travel. Checkpoint 0 is the first
    one on the top side."""
    checkpoints = []
    offset = spacing / 2
    for along in _steps(offset, width, spacing):  # top, heading +x
        checkpoints.append(Checkpoint(along, -HALF, along, HALF))
    for along in _steps(offset, height, spacing):  # right, heading +y
        checkpoints.append(Checkpoint(width - HALF, along, width + HALF, along))
    for along in _steps(offset, width, spacing):  # bottom, heading -x
        x = width - along
        checkpoints.append(Checkpoint(x, height - HALF, x, height + HALF))
    for along in _steps(offset, height, spacing):  # left, heading -y
        y = height - along
        checkpoints.append(Checkpoint(-HALF, y, HALF, y))
    return checkpoints


def _steps(start, end, step):
    value = start
    while value < end:
        yield value
        value += step


def walk(points, step):
    """Points every `step` px along the closed polyline `points`, starting
    at points[0], endlessly."""
    n = len(points)
    i, position = 0, points[0]
    while True:
        yield position
        remaining = step
        while remaining > 0:
            target = points[(i + 1) % n]
            leg = math.dist(position, target)
            if leg <= remaining:
                remaining -= leg
                position = target
                i = (i + 1) % n
            else:
                f = remaining / leg
                position = (position[0] + f * (target[0] - position[0]),
                            position[1] + f * (target[1] - position[1]))
                remaining = 0


class CentrelineTest(unittest.TestCase):

    def test_runs_through_the_checkpoint_midpoints_in_lap_order(self):
        checkpoints = rectangle_loop(400, 400)
        centreline = Centreline(checkpoints)

        self.assertEqual(centreline.points,
                         [(cp.center.x, cp.center.y) for cp in checkpoints])
        perimeter = sum(math.dist(centreline.points[i],
                                  centreline.points[(i + 1) % len(checkpoints)])
                        for i in range(len(checkpoints)))
        self.assertAlmostEqual(centreline.length, perimeter)
        self.assertEqual(centreline.project(50, 0).arc, 0.0)

    def test_degenerate_checkpoints_are_refused(self):
        checkpoints = rectangle_loop(400, 400)
        checkpoints[3] = Checkpoint(10, 10, 10, 10)
        with self.assertRaises(ValueError):
            Centreline(checkpoints)


class TrackProgressTest(unittest.TestCase):

    def test_progress_along_a_straight_corridor_equals_distance_travelled(self):
        # The top side of a long loop is a straight corridor at y = 0.
        tracker = ProgressTracker(Centreline(rectangle_loop(2000, 400)))
        tracker.reset(600.0, 10.0)
        start = tracker.progress

        x = 600.0
        for step in (0.0, 3.0, 15.0, 7.5, 15.0, 15.0, 1.0, 12.0, 15.0):
            x += step
            # Weaving across the lane does not change progress.
            _, delta = tracker.update(x, 20.0 * math.sin(x))
            self.assertAlmostEqual(delta, step)
        self.assertAlmostEqual(tracker.progress - start, x - 600.0)
        self.assertAlmostEqual(start, 550.0)  # 550 px past checkpoint 0

    def test_driving_backwards_lowers_progress(self):
        tracker = ProgressTracker(Centreline(rectangle_loop(2000, 400)))
        tracker.reset(500.0, 0.0)

        _, delta = tracker.update(490.0, 0.0)

        self.assertAlmostEqual(delta, -10.0)
        self.assertAlmostEqual(tracker.progress, 440.0)

    def test_progress_does_not_jump_at_the_lap_wrap_of_a_square_loop(self):
        centreline = Centreline(rectangle_loop(400, 400))
        length = centreline.length
        tracker = ProgressTracker(centreline)
        # Start 20 px behind checkpoint 0, on the last segment.
        points = centreline.points[-1:] + centreline.points[:-1]
        positions = walk(points, 5.0)
        first = next(positions)
        tracker.reset(*first)
        self.assertAlmostEqual(tracker.progress, -math.dist(first, points[1]))
        start = tracker.progress

        steps = 0
        while steps * 5.0 < 2.5 * length:
            _, delta = tracker.update(*next(positions))
            self.assertAlmostEqual(delta, 5.0)
            steps += 1
        self.assertAlmostEqual(tracker.progress - start, steps * 5.0)
        self.assertGreater(tracker.progress, 2 * length)

    def test_lap_wrap_backwards_does_not_jump_either(self):
        centreline = Centreline(rectangle_loop(400, 400))
        tracker = ProgressTracker(centreline)
        tracker.reset(55.0, 0.0)

        # 10 px back along the centreline, over checkpoint 0 at (50, 0) and
        # onto the diagonal last segment.
        back = 5.0 / math.sqrt(2)
        _, delta = tracker.update(50.0 - back, back)

        self.assertAlmostEqual(delta, -10.0)
        self.assertAlmostEqual(tracker.progress, -5.0)

    def test_a_nearby_stretch_of_track_does_not_capture_the_projection(self):
        # A thin loop: the outbound and return legs' centrelines are 100 px
        # apart, closer than the corridor's far end.
        centreline = Centreline(rectangle_loop(2000, 100, spacing=100.0))
        tracker = ProgressTracker(centreline)
        tracker.reset(1000.0, 0.0)

        # Pushed 60 px off-centre towards the return leg: still outbound.
        projection, delta = tracker.update(1010.0, 60.0)

        self.assertAlmostEqual(delta, 10.0)
        self.assertAlmostEqual(projection.lane_offset, 2.0)
        self.assertGreater(len(centreline), 2 * WINDOW + 1)

    def test_update_before_reset_is_refused(self):
        tracker = ProgressTracker(Centreline(rectangle_loop(400, 400)))
        with self.assertRaises(RuntimeError):
            tracker.update(0.0, 0.0)


class LaneOffsetTest(unittest.TestCase):

    def test_zero_at_the_centre_and_plus_minus_one_at_each_wall(self):
        centreline = Centreline(rectangle_loop(800, 800))
        # (centre, right wall, left wall) for travel along each side.
        cases = (
            ((300, 0), (300, HALF), (300, -HALF)),  # top, heading +x
            ((800, 300), (800 - HALF, 300), (800 + HALF, 300)),  # right, +y
            ((500, 800), (500, 800 - HALF), (500, 800 + HALF)),  # bottom, -x
            ((0, 500), (HALF, 500), (-HALF, 500)),  # left, -y
        )
        for centre, right, left in cases:
            with self.subTest(centre=centre):
                self.assertAlmostEqual(
                    centreline.project(*centre).lane_offset, 0.0)
                self.assertAlmostEqual(
                    centreline.project(*right).lane_offset, 1.0)
                self.assertAlmostEqual(
                    centreline.project(*left).lane_offset, -1.0)

    def test_half_width_is_interpolated_between_checkpoints(self):
        # On the straight top side, the corridor widens from half-width 20
        # at x = 550 to 40 at x = 650.
        checkpoints = rectangle_loop(2000, 400)
        checkpoints[5] = Checkpoint(550, -20, 550, 20)
        checkpoints[6] = Checkpoint(650, -40, 650, 40)
        centreline = Centreline(checkpoints)

        self.assertAlmostEqual(centreline.project(550, 20).lane_offset, 1.0)
        self.assertAlmostEqual(centreline.project(600, 30).lane_offset, 1.0)
        self.assertAlmostEqual(centreline.project(575, -25).lane_offset, -1.0)
        self.assertAlmostEqual(centreline.project(625, 17.5).lane_offset, 0.5)


class CornerTest(unittest.TestCase):
    """Signals stay continuous through a bend, off the centreline too."""

    def test_progress_and_offset_are_continuous_across_a_corner(self):
        # The top-right corner of a square loop: the centreline turns 45° at
        # (750, 0) onto a diagonal and 45° again at (800, 50).
        centreline = Centreline(rectangle_loop(800, 800))
        for offset in (-25.0, -10.0, 0.0, 10.0, 25.0):
            with self.subTest(offset=offset):
                tracker = ProgressTracker(centreline)
                # A path parallel to the centreline, `offset` px to its right.
                path = self.parallel_path(centreline, offset)
                tracker.reset(*path[0])
                deltas, offsets = [], []
                for point in path[1:]:
                    projection, delta = tracker.update(*point)
                    deltas.append(delta)
                    offsets.append(projection.lane_offset)
                # No step reads as more than its own length of progress, and
                # the lane offset never jumps.
                step = math.dist(path[0], path[1])
                self.assertLess(max(deltas), 1.5 * step)
                self.assertGreater(min(deltas), 0.5 * step)
                self.assertLess(max(abs(b - a) for a, b in zip(offsets, offsets[1:])),
                                0.05)
                self.assertAlmostEqual(offsets[0], offset / HALF)
                self.assertAlmostEqual(offsets[-1], offset / HALF)

    @staticmethod
    def parallel_path(centreline, offset, step=3.0):
        """Points every `step` px of centreline from (650, 0) to (800, 150),
        each pushed `offset` px to the right along the centreline's local
        normal. A closest-point projection reads the inside path as jumping
        ≈2·offset·tan(22.5°) at each vertex."""
        points = []
        start = centreline.project(650, 0).arc
        distance = 0.0
        while distance <= 300.0:
            projection = centreline.project(*_point_at(centreline,
                                                       start + distance))
            x, y = _point_at(centreline, start + distance)
            normal = projection.tangent + math.pi / 2
            points.append((x + offset * math.cos(normal),
                           y + offset * math.sin(normal)))
            distance += step
        return points


def _point_at(centreline, arc):
    arc %= centreline.length
    n = len(centreline.points)
    for i in range(n):
        length = centreline.segment_lengths[i]
        if arc <= length:
            (x0, y0), (x1, y1) = centreline.points[i], centreline.points[(i + 1) % n]
            f = arc / length
            return x0 + f * (x1 - x0), y0 + f * (y1 - y0)
        arc -= length
    return centreline.points[0]


class HeadingErrorTest(unittest.TestCase):

    def test_zero_along_the_tangent_and_signed_off_it(self):
        centreline = Centreline(rectangle_loop(800, 800))
        tangent = centreline.project(300, 0).tangent  # heading +x
        along = -math.pi / 2  # Car.angle whose heading is +x

        self.assertAlmostEqual(tangent, 0.0)
        self.assertAlmostEqual(heading_error(along, tangent), 0.0)
        self.assertAlmostEqual(heading_error(along + 0.3, tangent), -0.3)
        self.assertAlmostEqual(heading_error(along - 0.3, tangent), 0.3)
        self.assertAlmostEqual(heading_error(along + math.pi, tangent), -math.pi)
        down = centreline.project(800, 300).tangent
        self.assertAlmostEqual(heading_error(along, down), math.pi / 2)



def car_facing_wall(gap, vel):
    """A Car heading +x whose front point is `gap` px from a long vertical
    wall, moving at `vel` px/step."""
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from types import SimpleNamespace
    from game.game_car import Car
    from game.game_grid import SpatialGrid
    from game.game_wall import Wall

    x, y = 200.0, 300.0
    grid = SpatialGrid()
    grid.add_wall(Wall(x + 15 + gap, 0, x + 15 + gap, 600))
    track = SimpleNamespace(checkpoints=[], walls=[], walls_grid=grid)
    car = Car(x, y, track, rotation=-90)  # heading +x
    car.vel = vel
    return car


class WallTtcTest(unittest.TestCase):
    """A Car heading +x has angle -pi/2; moving at v px/step along its
    heading displaces it by (v, 0)."""

    def ttc(self, car, motion):
        return wall_ttc(car.front_ray_hits(), car.angle, motion)

    def test_head_on_wall_at_a_known_distance_and_speed(self):
        car = car_facing_wall(gap=60.0, vel=10.0)

        self.assertAlmostEqual(car.front.x, 215.0)
        # Centre ray: 60 px at 10 px/step. The ±20° rays reach the wall at
        # 60/cos20° but close at 10·cos20°, so 6.8 steps; ±30°: 8; ±40°: 10.2.
        self.assertAlmostEqual(self.ttc(car, (10.0, 0.0)), 6.0)

    def test_only_the_rays_that_reach_the_wall_count(self):
        # At 100 px only the 130 px centre ray reaches the wall; the 100 px
        # ±20° rays would need 100/cos20° ≈ 106 px.
        car = car_facing_wall(gap=100.0, vel=15.0)

        hits = [d < length for _, d, length in car.front_ray_hits()]
        self.assertEqual(hits, [False, False, True, False, False])
        self.assertAlmostEqual(self.ttc(car, (15.0, 0.0)), 100.0 / 15.0)

    def test_oblique_ray_uses_the_speed_component_along_it(self):
        ttc = wall_ttc([(-50, 45.0, 90), (-90, 130.0, 130)], -math.pi / 2,
                       (10.0, 0.0))

        self.assertAlmostEqual(ttc, 45.0 / (10.0 * math.cos(math.radians(40))))

    def test_speed_is_the_actual_motion_so_drift_slows_the_closing(self):
        # Drifting at traction 0.5 moves the car half its vel along its
        # heading, so it reaches the wall in twice the steps.
        car = car_facing_wall(gap=60.0, vel=10.0)

        self.assertAlmostEqual(self.ttc(car, (5.0, 0.0)), 12.0)

    def test_undefined_when_moving_away_stopped_or_nothing_in_range(self):
        car = car_facing_wall(gap=60.0, vel=-5.0)
        self.assertIsNone(self.ttc(car, (-5.0, 0.0)))
        self.assertIsNone(self.ttc(car, (0.0, 0.0)))
        far = car_facing_wall(gap=200.0, vel=15.0)
        self.assertIsNone(self.ttc(far, (15.0, 0.0)))

    def test_front_rays_are_the_five_from_minus_120_to_minus_50(self):
        from game.game_car import Car

        self.assertEqual([offset for _, offset in Car.FRONT_RAYS],
                         [-120, -110, -90, -70, -50])


if __name__ == "__main__":
    unittest.main()
