"""Shared track signals (GLOSSARY.md, issue #30), built once per track from
its checkpoints and read by every reward design through the step snapshot,
so no two designs see different versions of the same signal.

- Centreline: the closed polyline through the checkpoint midpoints, in lap
  order. Arc length 0 is checkpoint 0 (the start/finish line).
- Track progress: the car's projected arc length along the centreline,
  counted cumulatively across laps (`ProgressTracker`), so it never jumps
  when a lap wraps. Moving backwards lowers it.
- Lane offset: signed perpendicular distance from the centreline ÷ the
  local half-width, which is half the checkpoint-line length interpolated
  between the segment's two checkpoints. 0 at the centre, about ±1 at a
  wall (exactly ±1 where a checkpoint's ends touch the walls). Positive is
  to the right of the direction of travel as drawn on screen (y down).
- Heading error: signed angle, wrapped to [-pi, pi), from the car's heading
  to the centreline tangent at its projection; 0 when driving along it.

Projection is the closest point on the polyline. After the first one it
only searches the segments next to the last projection (`WINDOW` either
side): the car moves at most max_vel (15 px) a step and every template's
segments are at least 35 px long, so a step never leaves the window, and a
nearby stretch of another part of the track can never capture it.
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
    tangent: float  # direction of the segment, radians (screen atan2)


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

    def __len__(self):
        return len(self._segments)

    def project(self, x, y, near=None):
        """Closest point on the centreline to (x, y), as a Projection.

        With `near` (a segment index) only the segments within WINDOW of it
        are searched; otherwise all of them.
        """
        n = len(self._segments)
        if near is None or n <= 2 * WINDOW + 1:
            candidates = range(n)
        else:
            candidates = ((near + k) % n for k in range(-WINDOW, WINDOW + 1))
        best = None
        for i in candidates:
            x0, y0, dx, dy, length, _ = self._segments[i]
            t = ((x - x0) * dx + (y - y0) * dy) / (length * length)
            t = max(0.0, min(1.0, t))
            distance_sq = (x - x0 - t * dx) ** 2 + (y - y0 - t * dy) ** 2
            if best is None or distance_sq < best[0]:
                best = (distance_sq, i, t)
        _, i, t = best
        x0, y0, dx, dy, length, arc = self._segments[i]
        # Side from the segment's tangent: cross > 0 is to the right on
        # screen. The distance is to the foot point, which is the vertex
        # when (x, y) lies beyond a segment's end.
        foot_x, foot_y = x0 + t * dx, y0 + t * dy
        cross = dx * (y - foot_y) - dy * (x - foot_x)
        distance = math.hypot(x - foot_x, y - foot_y)
        half_width = ((1 - t) * self.half_widths[i]
                      + t * self.half_widths[(i + 1) % n])
        offset = math.copysign(distance, cross) / half_width
        return Projection(segment=i, arc=(arc + t * length) % self.length,
                          lane_offset=offset, tangent=math.atan2(dy, dx))


def heading_error(angle, tangent):
    """Signed angle from the car's heading to `tangent`, wrapped to
    [-pi, pi). `angle` is the car's physics angle; its heading in screen
    space is angle + pi/2 (see Game._angle_to_checkpoint)."""
    heading = angle + math.pi / 2
    return (tangent - heading + math.pi) % (2 * math.pi) - math.pi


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
