import os
import pygame
import math
import numpy as np
from .game_point import Point
from .game_grid import SpatialGrid
from .game_wall import Wall
from .game_checkpoint import Checkpoint, count_passes
from .game_intersection import Intersection
from .game_track import Track


class Car:
    _original_image = None  # see _sprite()

    # The 12 rays, in state-vector order: (origin hitbox point, angle offset
    # in degrees from the visual angle, length in px; None is ray_length).
    # Offset -90 points straight ahead.
    RAYS = (
        ("right_center", 0, None),
        ("front_right", -30, None),
        ("back_right", 30, 60),
        ("front", -120, 90),
        ("front", -110, 100),
        ("front", -90, 130),
        ("front", -70, 100),
        ("front", -50, 90),
        ("back", 90, 70),
        ("back_left", 135, 60),
        ("front_left", -135, None),
        ("left_center", 180, None),
    )
    # Indices and offsets of the rays leaving the car's front, the ones wall
    # TTC reads (game/track_signals.py).
    FRONT_RAYS = tuple((i, offset) for i, (origin, offset, _) in
                       enumerate(RAYS) if origin == "front")

    def __init__(self, x, y, track: Track, rotation=0,):
        # Physics properties
        self.x = x
        self.y = y
        self.width = 30
        self.height = 14
        self.vel = 0
        self.max_vel = 15
        self.dvel = 0.15
        self.angle = math.radians(rotation)  # Physics angle in radians
        self.soll_angle = self.angle

        self.checkpoints = track.checkpoints
        self.walls = track.walls
        # Grid properties
        self.grid = track.walls_grid

        # Add these drift properties
        self.traction = 1.0  # 1.0 = full grip, 0.0 = full drift
        self.drift_angle = 0.0
        self.drift_threshold = 3  # Min speed to drift (m/s)
        self.drift_torque = 0.02  # Rotational force during drift

        # Drag system
        self.drag = 0.985
        self.free_decel = 0.97
        self.accelerating = False

        # Ray casting system
        self.ray_length = 80
        self.closest_rays = []
        self.closest_ray_distances = []

        # Hitbox points (will be calculated in _update_hitbox_points)
        self.front_right = None  # Front-left
        self.back_right = None  # Front-right
        self.back_left = None  # Rear-right
        self.front_left = None  # Rear-left
        self.right_center = None
        self.front = None
        self.back = None
        self.left_center = None

        self._update_hitbox_points()
        # Front point before the last update(), for checkpoint crossings.
        self.prev_front = self.front
        self.cast_rays()

    def get_state(self):
        normalized_ray_distances = [
            d / l for d, l in self.closest_ray_distances]

        normalized_vel = self.vel / self.max_vel

        traction = self.traction

        normalized_drift_angle = self.drift_angle / math.pi

        return normalized_ray_distances + [normalized_vel, traction, normalized_drift_angle]

    def front_ray_hits(self):
        """(angle offset in degrees, hit distance, ray length) for each ray
        leaving the car's front, from the last cast_rays()."""
        return [(offset,) + tuple(self.closest_ray_distances[i])
                for i, offset in self.FRONT_RAYS]

    def accelerate(self, direction):
        """Direction: 1=forward, -1=reverse"""
        if direction != 0:
            self.accelerating = True
            self.vel += direction * self.dvel
            self.vel = max(-self.max_vel, min(self.vel, self.max_vel))

    def turn(self, direction):
        """Direction: 1=right, -1=left"""
        self.soll_angle += direction * math.radians(5)

    def _update_hitbox_points(self):
        """Calculate all hitbox points with perfect visual alignment"""
        half_w = self.width / 2
        half_h = self.height / 2

        # Base points (relative to center, car facing RIGHT in image space)
        base_pt1 = Point(-half_w, -half_h)  # Front-left
        base_pt2 = Point(half_w, -half_h)   # Front-right
        base_pt3 = Point(half_w, half_h)    # Rear-right
        base_pt4 = Point(-half_w, half_h)   # Rear-left

        # Rotate points using visual angle (physics angle - 90°)
        visual_angle = self.angle - math.pi/2
        self.front_right = self._rotate_point(base_pt1, visual_angle)
        self.back_right = self._rotate_point(base_pt2, visual_angle)
        self.back_left = self._rotate_point(base_pt3, visual_angle)
        self.front_left = self._rotate_point(base_pt4, visual_angle)

        # Convert to world coordinates
        for p in [self.front_right, self.back_right, self.back_left, self.front_left]:
            p.x += self.x
            p.y += self.y

        # Calculate strategic points
        self.right_center = Point(
            (self.front_right.x + self.back_right.x)/2,
            (self.front_right.y + self.back_right.y)/2
        )
        self.front = Point(
            (self.front_right.x + self.front_left.x)/2,
            (self.front_right.y + self.front_left.y)/2
        )
        self.back = Point(
            (self.back_right.x + self.back_left.x)/2,
            (self.back_right.y + self.back_left.y)/2
        )
        self.left_center = Point(
            (self.back_left.x + self.front_left.x)/2,
            (self.back_left.y + self.front_left.y)/2
        )

    def _rotate_point(self, point, angle):
        """Rotate point using standard rotation matrix"""
        x = point.x * math.cos(angle) - point.y * math.sin(angle)
        y = point.x * math.sin(angle) + point.y * math.cos(angle)
        return Point(x, y)

    def cast_rays(self):
        """Cast rays from precise hitbox points with visual alignment"""
        ray_definition = [
            (getattr(self, origin), angle_offset,
             self.ray_length if length is None else length)
            for origin, angle_offset, length in self.RAYS]

        self.closest_rays = []
        self.closest_ray_distances = []

        visual_angle = self.angle - math.pi/2
        rays = []
        for origin, angle_offset, length in ray_definition:
            ray_angle = visual_angle + math.radians(angle_offset)
            # Negative dy for pygame's Y axis
            end = Point(origin.x + math.sin(ray_angle) * length,
                        origin.y - math.cos(ray_angle) * length)
            rays.append((origin, end, length))

        # Broad phase: only walls near the rays.
        walls = self.grid.get_walls_around(
            [p for origin, end, _ in rays for p in (origin, end)])

        for origin, end, length in rays:
            end_point, distance = self._calculate_ray_end(
                origin, end, length, walls)
            self.closest_ray_distances.append((distance, length))

            self.closest_rays.append(
                (origin.x, origin.y, end_point.x, end_point.y))

    def _calculate_ray_end(self, origin, end, length, walls):
        """Closest wall hit along origin->end, or end if none."""
        collision_point = end
        closest_distance = length

        for wall in walls:
            intersect = self._ray_wall_intersection(
                origin, end, wall)
            if intersect and intersect.distance < closest_distance:
                closest_distance = intersect.distance
                collision_point = intersect.point

        return collision_point, closest_distance

    def _ray_wall_intersection(self, start: Point, end: Point, wall: Wall):
        x1, y1 = wall.x1, wall.y1
        x2, y2 = wall.x2, wall.y2
        x3, y3 = start.x, start.y
        x4, y4 = end.x, end.y

        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if den == 0:
            return None

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den

        if 0 <= t <= 1 and 0 <= u <= 1:
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            distance = math.hypot(px - x3, py - y3)
            return Intersection(distance, Point(px, py))

        return None

    def update(self):
        self.prev_front = self.front

        # Apply drag with drift modifier
        self.vel *= self.drag * (0.97 if self.traction < 0.6 else 1.0)

        if not self.accelerating:
            self.vel *= self.free_decel * (0.9 + 0.1 * self.traction)

        # Reset acceleration state
        self.accelerating = False

        # Clamp near-zero velocity
        if abs(self.vel) < 0.1:
            self.vel = 0

        # Update drift state
        self._update_traction()

        # Smooth angle interpolation with traction
        angle_diff = self.soll_angle - self.angle
        self.angle += angle_diff * 0.2 * self.traction

        # Apply drift physics
        if abs(self.vel) > self.drift_threshold and self.traction < 0.8:
            # Add angular momentum
            self.drift_angle += angle_diff * 0.1 * (1 - self.traction)
            self.drift_angle *= 0.95  # Natural decay
            self.angle += self.drift_angle

            # Calculate drift vector
            drift_vec = self._rotate_point(Point(0, self.vel * 0.4),
                                           self.angle + math.pi/2 * (1 if self.vel > 0 else -1))

            # Update position with traction blend
            base_vec = self._rotate_point(Point(0, self.vel), self.angle)
            self.x += base_vec.x * self.traction + \
                drift_vec.x * (1 - self.traction)
            self.y += base_vec.y * self.traction + \
                drift_vec.y * (1 - self.traction)
        else:
            # Normal movement
            vec = self._rotate_point(Point(0, self.vel), self.angle)
            self.x += vec.x
            self.y += vec.y

        # Update hitbox and rays
        self._update_hitbox_points()
        self.cast_rays()

    def _update_traction(self):
        # Auto-manage traction based on drift conditions
        steering_angle = abs(self.soll_angle - self.angle)
        speed_factor = abs(self.vel) / self.max_vel

        if speed_factor > 0.4 and steering_angle > math.radians(15):
            self.traction = max(0.4, self.traction - 0.04)
        else:
            self.traction = min(1.0, self.traction + 0.02)

    def check_collisions(self, grid: SpatialGrid):
        nearby_walls = grid.get_walls_around(
            (self.front_right, self.back_right, self.back_left, self.front_left))

        for wall in nearby_walls:
            if self.__check_collision(wall):
                return True

        return False

    def __check_collision(self, wall: Wall):
        edge = [
            (self.front_right, self.back_right),
            (self.back_right, self.back_left),
            (self.back_left, self.front_left),
            (self.front_left, self.front_right)
        ]

        for line in edge:
            if self.__check_line_intersection(line[0], line[1], wall):
                return True

        return False

    def __check_line_intersection(self, p1: Point, p2: Point, wall: Wall):
        x1, y1 = wall.x1, wall.y1
        x2, y2 = wall.x2, wall.y2
        x3, y3 = p1.x, p1.y
        x4, y4 = p2.x, p2.y

        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if den == 0:
            return False

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den

        return 0 <= t <= 1 and 0 <= u <= 1

    def check_checkpoint_crossing(self, checkpoint: Checkpoint, behind: Point):
        """True if the car's front point crossed `checkpoint` during the last
        update(), from the side `behind` is on (the previous checkpoint) to
        the other. Overlapping the line or crossing it the wrong way does not
        count (issue #19)."""
        return checkpoint.crossed_forward(self.prev_front, self.front, behind)

    def count_checkpoint_passes(self, checkpoints, index):
        """How many checkpoints, from `checkpoints[index]` on, the car's front
        point crossed forward in order during the last update()."""
        return count_passes(checkpoints, index, self.prev_front, self.front)

    @classmethod
    def _sprite(cls):
        """Car image, loaded from disk once per pygame session and shared by
        every Car. The cache is dropped on the next pygame.quit() (quit hooks
        run once, so each load registers its own), so a restarted pygame
        loads a fresh Surface instead of reusing one from before (#22)."""
        if cls._original_image is None:
            image = pygame.image.load(
                os.path.join(os.path.dirname(__file__), "assets", "car.png"))
            cls._original_image = pygame.transform.flip(image, True, False)
            pygame.register_quit(cls._drop_sprite)
        return cls._original_image

    @classmethod
    def _drop_sprite(cls):
        cls._original_image = None

    def draw(self, surface):
        # Draw car, rotated here rather than in update() so steps that are
        # never drawn (HEADLESS, RENDER_EVERY) skip it. 90 - angle compensates
        # for the physics angle; the drift term is a slight visual tilt.
        visual_angle = self.angle + self.drift_angle * 0.3
        image = pygame.transform.rotate(
            self._sprite(), 90 - math.degrees(visual_angle))
        surface.blit(image, image.get_rect(center=(self.x, self.y)))

        # Draw rays (cyan)
        for ray in self.closest_rays:
            pygame.draw.line(
                surface, (0, 255, 255),
                (ray[0], ray[1]), (ray[2], ray[3]), 1
            )

        # Draw hitbox points (red)
        for p in [self.front_right, self.back_right, self.back_left, self.front_left,
                  self.right_center, self.front,
                  self.back, self.left_center]:
            pygame.draw.circle(surface, (255, 0, 0), (int(p.x), int(p.y)), 3)
