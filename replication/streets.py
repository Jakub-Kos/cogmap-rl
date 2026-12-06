"""Step 3: their 18x18 room turned into a small grid of streets and blocks. Importing this registers the world.

Only the world changes. Same size, same coloured floor shapes in the same places (visible where they fall on a
street), same agent view (it still sees through walls, as in their room), same actions and action probabilities.
Streets are one square wide, at x and y = 1, 6, 11, 16; the nine 4x4 blocks between them are walls.

The name keeps "LRoom" because their create_agent picks the action probabilities by that substring.
"""

from gymnasium.envs.registration import register, registry
from minigrid.core.grid import Grid
from minigrid.core.world_object import Wall

from prnn.environments.Lroom import LEnv_18

NAME = "LRoom-Streets-18x18-v0"
STREETS = (1, 6, 11, 16)


def is_street(x, y):
    return 0 < x < 17 and 0 < y < 17 and (x in STREETS or y in STREETS)


class StreetEnv(LEnv_18):
    def _gen_grid(self, width, height, regenerate=True):
        self.grid = Grid(width, height)
        # their shapes first, then walls over everything that is not a street
        self.place_shape("triangle", (width // 3 - 4, height // 3 - 4), "blue")
        self.place_shape("plus", (2 * width // 3 - 2, height // 3 - 4), "red")
        self.place_shape("x", (width // 3 - 3, 2 * height // 3 - 2), "yellow")
        for x in range(width):
            for y in range(height):
                if not is_street(x, y):
                    self.grid.set(x, y, Wall())
        self.place_agent()
        self.mission = "walk the streets"


if NAME not in registry:
    register(id=NAME, entry_point="streets:StreetEnv")
