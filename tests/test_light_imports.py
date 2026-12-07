"""Geometry and track modules load without the training stack (#24)."""
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Blocks torch and the agent, then imports everything the non-training tests
# and scripts.check_spawns use.
PROBE = """
import sys
sys.modules["torch"] = None
sys.modules["ai"] = None
import game
import game.game_car, game.game_checkpoint, game.game_eval, game.game_grid
import game.game_intersection, game.game_point, game.game_spawn
import game.game_track, game.game_wall, game.reward, game.reward.d1
import game.game_run
import scripts.check_spawns
try:
    game.Game
except ImportError:
    pass
else:
    raise SystemExit("game.Game loaded with torch blocked")
"""


class LightImportsTest(unittest.TestCase):

    def test_geometry_modules_import_without_torch(self):
        env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
        result = subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT, env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_report_imports_without_torch(self):
        # The comparison report (#36) needs pandas, not the training stack.
        try:
            import matplotlib  # noqa: F401
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest("needs pandas and matplotlib (the comparison report)")
        probe = ('import sys\nsys.modules["torch"] = None\n'
                 'sys.modules["ai"] = None\nimport scripts.report\n')
        result = subprocess.run([sys.executable, "-c", probe], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_game_attribute_error_for_unknown_names(self):
        import game
        with self.assertRaises(AttributeError):
            game.NoSuchThing


if __name__ == "__main__":
    unittest.main()
