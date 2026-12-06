import importlib
import pygame

from .track_signals import Centreline

DEFAULT_TRACK = "template1"


class Track():
    def __init__(self, surface: pygame.Surface, track_name: str = DEFAULT_TRACK):
        self.surface = surface
        get_track = importlib.import_module(
            f".track_templates.{track_name}", package="game").get_track
        self.starting_position, self.starting_rotation, self.walls, self.walls_grid, self.checkpoints = get_track()
        for checkpoint in self.checkpoints:
            checkpoint.extend_to_walls(self.walls)
        # Shared track signals (issue #30), built once per track.
        self.centreline = Centreline(self.checkpoints)

    def render(self):
        self.walls_grid.draw(self.surface)

        for wall in self.walls:
            wall.draw(self.surface)

        for checkpoint in self.checkpoints:
            checkpoint.draw(self.surface)
