"""Shared track signals (GLOSSARY.md, issue #30), built once per track from
its checkpoints and read by every reward design through the step snapshot,
so no two designs see different versions of the same signal.

- Centreline: the closed polyline through the checkpoint midpoints, in lap
  order. Arc length 0 is checkpoint 0 (the start/finish line).
- Track progress: the car's projected arc length along the centreline,
  counted cumulatively across laps (`ProgressTracker`), so it never jumps
  when a lap wraps. Moving backwards lowers it.
- Lane offset: signed distance from the centreline ÷ the local
  half-width, which is half the checkpoint-line length interpolated between
  the segment's two checkpoints. 0 at the centre, about ±1 at a wall
  (exactly ±1 where a checkpoint's ends touch the walls). Positive is to
  the right of the direction of travel as drawn on screen (y down).
- Heading error: signed angle, wrapped to [-pi, pi), from the car's heading
  to the centreline tangent at its projection; 0 when driving along it.
- Wall TTC, in steps (`wall_ttc`): over the five rays leaving the car's front
  (offsets -120° to -50°), hit distance ÷ the car's speed component along
  that ray (from its displacement over the step), minimum over the rays
  that hit a wall while closing on it; undefined (None) when no ray hits or
  the car isn't closing on any hit. The rays reach 90–130 px, so at top
  speed (15 px/step) no TTC above about 9 steps can be seen; at lower
  speeds it can be much larger. By the spec's definition it is measured
  from the front midpoint along the front rays only: reversing into a wall
  leaves it undefined, a front corner can touch a wall slightly before the
  midpoint's rays say, and the fan is not symmetric (30° left, 40° right of
  straight ahead). It is a geometric signal, not a track one, but it is
  shared the same way.

Projection. A plain closest-point projection onto a polyline jumps at
every bend: on the inside of a corner the foot point leaps across the
vertex as the car crosses the angle bisector, and on the outside it sticks
to the vertex for several steps. That would pay D2 a burst of progress for
cutting a corner (a 15 px step near the inside wall of a template5 bend
reads as ≈35 px) and nothing on the outside. So each vertex gets a normal,
the bisector of its two segments' normals, and along a segment the normal
is interpolated linearly between its two vertices'. A point projects to the
foot f(t) on the segment whose interpolated normal n(t) passes through it,
which makes t, and so arc length, lane offset and tangent, continuous
across vertices. On a straight run it is the ordinary perpendicular
projection; near a vertex, lane offset is measured along n(t) rather than
strictly perpendicular to one segment.

Where adjacent normals cross within the corridor (on the inside of a bend
much tighter than the track is wide) a point can be reached by no normal;
it then falls back to the closest point. On templates 2–5 adjacent normals
cross at least 2.2 half-widths from the centreline, outside the corridor;
template1's coarse checkpoints cross at 0.55 in one bend.

After the first projection only the segments next to the last one are
searched (`WINDOW` either side): the car moves at most max_vel (15 px) a
step, and `game_spawn.spawn_problems` refuses a track with a centreline
segment shorter than that, so a step never leaves the window, and a nearby
stretch of another part of the track can never capture it.
"""
import dataclasses
import math

WINDOW = 2  # segments searched on each side of the last projection


@dataclasses.dataclass(frozen=True)
class Projection:
    """Where a point projects onto the centreline."""
    segment: int  # index i of the segment from checkpoint i to i + 1
    arc: float  # arc length of the foot point, in [0, length)
    lane_offset: float  # signed, ÷ local half-width
    tangent: float  # centreline direction at the foot, radians (screen atan2)


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def _right_normal(dx, dy):
    """Unit normal pointing right of direction (dx, dy) on screen (y down)."""
    length = math.hypot(dx, dy)
    return -dy / length, dx / length


class Centreline:
    """The closed polyline through the checkpoint midpoints of one track."""

    def __init__(self, checkpoints):
        if len(checkpoints) < 2:
            raise ValueError("a centreline needs at least 2 checkpoints")
        self.points = [(cp.center.x, cp.center.y) for cp in checkpoints]
        self.half_widths = [math.hypot(cp.x2 - cp.x1, cp.y2 - cp.y1) / 2
                            for cp in checkpoints]
        if not all(self.half_widths):
            raise ValueError("a checkpoint has zero length")
        n = len(self.points)
        self._segments = []  # (x0, y0, dx, dy, length, arc at start)
        arc = 0.0
        for i in range(n):
            x0, y0 = self.points[i]
            x1, y1 = self.points[(i + 1) % n]
            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy)
            if length == 0:
                raise ValueError(
                    f"checkpoints {i} and {(i + 1) % n} share a midpoint")
            self._segments.append((x0, y0, dx, dy, length, arc))
            arc += length
        self.length = arc
        self.segment_lengths = [segment[4] for segment in self._segments]
        # Vertex normals: the bisector of the two adjacent segments' right
        # normals (that of the outgoing one where the line doubles back).
        self._normals = []
        for i in range(n):
            ax, ay = _right_normal(*self._segments[i - 1][2:4])
            bx, by = _right_normal(*self._segments[i][2:4])
            if math.hypot(ax + bx, ay + by) < 1e-9:
                self._normals.append((bx, by))
            else:
                self._normals.append(_right_normal(by + ay, -(bx + ax)))

    def __len__(self):
        return len(self._segments)

    def project(self, x, y, near=None):
        """Where (x, y) projects onto the centreline, as a Projection.

        With `near` (a segment index) only the segments within WINDOW of it
        are searched; otherwise all of them.
        """
        n = len(self._segments)
        if near is None or n <= 2 * WINDOW + 1:
            candidates = list(range(n))
        else:
            candidates = [(near + k) % n for k in range(-WINDOW, WINDOW + 1)]
        best = None
        for i in candidates:
            for t in self._normal_feet(i, x, y):
                found = self._at(i, t, x, y)
                if best is None or found[0] < best[0]:
                    best = found
        if best is None:  # no normal reaches it: the closest point instead
            for i in candidates:
                x0, y0, dx, dy, length, _ = self._segments[i]
                t = ((x - x0) * dx + (y - y0) * dy) / (length * length)
                found = self._at(i, max(0.0, min(1.0, t)), x, y)
                if best is None or found[0] < best[0]:
                    best = found
        return best[1]

    def _normal_feet(self, i, x, y):
        """Each t in [0, 1] where segment i's interpolated normal n(t)
        through the foot f(t) passes through (x, y): the roots of
        cross((x, y) - f(t), n(t)) = 0, a quadratic in t."""
        x0, y0, dx, dy, _, _ = self._segments[i]
        n0x, n0y = self._normals[i]
        n1x, n1y = self._normals[(i + 1) % len(self._segments)]
        mx, my = n1x - n0x, n1y - n0y
        wx, wy = x - x0, y - y0
        a = -_cross(dx, dy, mx, my)
        b = _cross(wx, wy, mx, my) - _cross(dx, dy, n0x, n0y)
        c = _cross(wx, wy, n0x, n0y)
        if abs(a) < 1e-12:
            roots = [-c / b] if abs(b) > 1e-12 else []
        else:
            discriminant = b * b - 4 * a * c
            if discriminant < 0:
                return []
            root = math.sqrt(discriminant)
            roots = [(-b - root) / (2 * a), (-b + root) / (2 * a)]
        eps = 1e-9
        return [max(0.0, min(1.0, t)) for t in roots if -eps <= t <= 1 + eps]

    def _at(self, i, t, x, y):
        """(distance², Projection) of (x, y) from foot f(t) on segment i."""
        n = len(self._segments)
        x0, y0, dx, dy, length, arc = self._segments[i]
        n0x, n0y = self._normals[i]
        n1x, n1y = self._normals[(i + 1) % n]
        nx, ny = n0x + t * (n1x - n0x), n0y + t * (n1y - n0y)
        ex, ey = x - x0 - t * dx, y - y0 - t * dy
        distance = math.hypot(ex, ey)
        # The normal points right of travel, so its sign is the side; the
        # tangent is the normal turned back a quarter turn to the left.
        signed = math.copysign(distance, ex * nx + ey * ny)
        half_width = ((1 - t) * self.half_widths[i]
                      + t * self.half_widths[(i + 1) % n])
        return distance * distance, Projection(
            segment=i, arc=(arc + t * length) % self.length,
            lane_offset=signed / half_width, tangent=math.atan2(-nx, ny))


def heading_error(angle, tangent):
    """Signed angle from the car's heading to `tangent`, wrapped to
    [-pi, pi). `angle` is the car's physics angle; its heading in screen
    space is angle + pi/2 (see Game._angle_to_checkpoint)."""
    heading = angle + math.pi / 2
    return (tangent - heading + math.pi) % (2 * math.pi) - math.pi


def wall_ttc(front_rays, angle, motion):
    """Wall time-to-collision in steps, or None when undefined.

    `front_rays` holds (angle offset in degrees, hit distance, ray length)
    per front ray, cast at the car's physics `angle`; offset -90 is straight
    ahead, and a ray hit a wall when its distance is below its length.
    `motion` is the car's (dx, dy) displacement over the step in px, so its
    speed along a ray is the true per-step closing speed, drift included
    (while drifting the car moves only traction·vel along its heading).
    """
    ttc = None
    for offset, distance, length in front_rays:
        if distance >= length:
            continue  # nothing in range on this ray
        # Ray direction as Car.cast_rays draws it (screen y down).
        ray = angle - math.pi / 2 + math.radians(offset)
        closing = motion[0] * math.sin(ray) - motion[1] * math.cos(ray)
        if closing <= 0:
            continue  # moving away from (or parallel to) the hit
        steps = distance / closing
        if ttc is None or steps < ttc:
            ttc = steps
    return ttc


class ProgressTracker:
    """Track progress of one car over one episode.

    `reset` places the car; progress there is its arc length wrapped to
    [-length/2, length/2), so a spawn just behind the start line starts
    slightly below 0 and progress reaches k·length on the k-th start-line
    pass. Each `update` adds the arc moved since the last position, taken
    the short way round the loop, so a lap wrap adds the few pixels
    actually driven instead of jumping by a lap.
    """

    def __init__(self, centreline):
        self.centreline = centreline
        self.progress = 0.0
        self.projection = None

    def reset(self, x, y):
        self.projection = self.centreline.project(x, y)
        length = self.centreline.length
        self.progress = ((self.projection.arc + length / 2) % length
                         - length / 2)
        return self.projection

    def update(self, x, y):
        """Move to (x, y); returns (projection, progress delta in px)."""
        if self.projection is None:
            raise RuntimeError("ProgressTracker.update before reset")
        length = self.centreline.length
        projection = self.centreline.project(x, y,
                                             near=self.projection.segment)
        delta = ((projection.arc - self.projection.arc + length / 2) % length
                 - length / 2)
        self.progress += delta
        self.projection = projection
        return projection, delta
