import unittest

from pear.models.n0.stream_run import motion_summary


class MotionSummaryTest(unittest.TestCase):
    def test_dual_arm(self):
        small = dict(left_arm=dict(x=-.1, y=0., z=0.), right_arm=dict(x=0., y=0., z=.1),
                     left_gripper=dict(width=6.))
        motion = dict(small, right_arm=dict(x=0., y=0., z=-.2))
        self.assertEqual(motion_summary([small, motion, motion]), dict(segments=3, moving=2, unique=2))

    def test_empty(self):
        with self.assertRaises(ValueError):
            motion_summary([])


if __name__ == "__main__":
    unittest.main()
