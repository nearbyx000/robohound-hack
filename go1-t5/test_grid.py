import unittest

import numpy as np

from grid import Grid


class GridTest(unittest.TestCase):
    def test_rays_mark_free_space_and_wall(self):
        grid = Grid()
        origin = np.array([0.0, 0.0])
        hits = np.array([[2.0, y] for y in np.linspace(-1, 1, 81)])
        grid.update(origin, origin, hits)
        occupancy = grid.occupancy()
        for point, expected in [([1, 0], 0), ([2, 0], 100), ([3, 0], -1)]:
            x, y = grid.cells(np.array(point))
            self.assertEqual(occupancy[y, x], expected)

    def test_frontier_then_known_goal(self):
        grid = Grid()
        x0, y0 = grid.cells(np.array([-1.0, -1.0]))
        x1, y1 = grid.cells(np.array([5.0, 2.0]))
        grid.bounds = x0, y0, x1, y1
        section = grid.evidence[y0:y1, x0:x1]
        section[8:30, 8:55] = -6
        section[7, 8:55] = section[30, 8:55] = section[8:30, 7] = 10
        position = np.array([0.0, 0.0])
        goal = np.array([3.0, 0.0])
        target, final = grid.choose(position, goal, [])
        self.assertFalse(final)
        self.assertGreater(target[0], 1.0)
        px, py = grid.cells(position)
        grid.evidence[py, px] = 0
        target, final = grid.choose(position, goal, [])
        self.assertFalse(final)
        self.assertGreater(target[0], 1.0)
        alternative, final = grid.choose(position, goal, [], failed=[target])
        self.assertFalse(final)
        self.assertGreater(np.linalg.norm(alternative - target), 0.25)
        section[8:30, 55:100] = -6
        section[7, 55:100] = section[30, 55:100] = 10
        target, final = grid.choose(position, goal, [])
        self.assertTrue(final)
        np.testing.assert_array_equal(target, goal)

    def test_known_goal_through_narrow_passage(self):
        grid = Grid()
        x, y = grid.cells(np.array([0.0, 0.0]))
        grid.bounds = x - 5, y - 5, x + 30, y + 25
        grid.evidence[y:y+12, x-4:x+29] = -6
        grid.evidence[y, x-4:x+29] = grid.evidence[y+11, x-4:x+29] = 10
        position = grid.centers(np.array([x, y+5]))
        goal = grid.centers(np.array([x+24, y+5]))
        target, final = grid.choose(position, goal, [])
        self.assertTrue(final)
        np.testing.assert_array_equal(target, goal)
        intermediate, final = grid.choose(position, goal, [], allow_final=False)
        self.assertFalse(final)
        self.assertAlmostEqual(np.linalg.norm(intermediate - position), 0.9)
        alternate, final = grid.choose(position, goal, [], allow_final=False, failed=[intermediate])
        self.assertFalse(final)
        self.assertAlmostEqual(np.linalg.norm(alternate - position), 0.55)


if __name__ == '__main__':
    unittest.main()
