"""Deterministic unit checks for the simulated plant, not tests of navigation."""
import math
import random
import unittest
from physics import Quad

DOORS = [dict(x=-2., w=1.3, lit=True), dict(x=2., w=1.3, lit=False)]


class TestQuad(unittest.TestCase):
    def test_hover(self):
        q = Quad(0, -5.5, DOORS)
        self.assertEqual((q.m.nv, q.m.nu), (6, 4))
        for _ in range(50):
            q.step(0, 0)
        self.assertAlmostEqual(q.d.time, 5.)
        self.assertAlmostEqual(q.z, 1.4)
        self.assertAlmostEqual(q.x, 0)
        self.assertAlmostEqual(q.y, -5.5)
        self.assertFalse(q.collision)

    def test_limits_and_braking(self):
        q = Quad(0, -5.5, DOORS)
        for _ in range(15):
            q.step(5., 4.)
        self.assertAlmostEqual(q.vx, 1.8, places=2)
        self.assertAlmostEqual(q.vy, 1.3, places=2)
        for _ in range(15):
            q.step(0, 0)
        self.assertLess(math.hypot(q.vx, q.vy), .01)
        self.assertFalse(q.collision)

    def test_pass_both_openings(self):
        rng = random.Random(12)
        for k in range(40):
            target = (-1 if k % 2 else 1)*rng.uniform(1.25, 2.9)
            doors = [dict(x=x,w=rng.uniform(.85,1.65),lit=(x==target))
                     for x in sorted((target,-target))]
            q = Quad(rng.uniform(-.6,.6), rng.uniform(-6,-5), doors)
            for _ in range(60):
                q.step(2*(target-q.x),1.3)
                self.assertFalse(q.collision)
                self.assertLess(abs(q.z-1.4), .02)
            self.assertGreater(q.y,1.)
            self.assertLess(abs(q.x-target),.05)

    def test_closed_wall(self):
        q = Quad(0,-5.5,DOORS)
        for _ in range(60):
            q.step(0,1.3)
            if q.collision:
                break
        self.assertTrue(q.collision)
        self.assertAlmostEqual(q.y,-.18,delta=.025)
        q.step(0,-1.)
        self.assertTrue(q.collision)

    def test_jamb_partition_and_limits(self):
        for x,y,vx,vy in [(1.4,-1,0,1),(-1,1,1,0),(-3,-1,-1,0),
                           (3,-1,1,0),(-1,2,0,1),(-1,-6,0,-1)]:
            q = Quad(x,y,DOORS)
            for _ in range(25):
                q.step(vx,vy)
                if q.collision:
                    break
            self.assertTrue(q.collision,(x,y))

    def test_rapid_switching(self):
        rng = random.Random(5)
        q = Quad(0,-3.5,DOORS)
        for _ in range(200):
            q.step(rng.uniform(-1.8,1.8),rng.uniform(-1.3,1.3))
            self.assertFalse(q.collision)
            self.assertLess(abs(q.z-1.4),.05)
            self.assertLess(math.hypot(q.vx,q.vy),2.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
