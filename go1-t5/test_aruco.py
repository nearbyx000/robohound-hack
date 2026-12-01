import unittest

from aruco_node import confirm_ids


class ConfirmationTest(unittest.TestCase):
    def test_confirms_current_ids_after_a_missed_frame(self):
        ids, history = confirm_ids({3, 7}, 100_000_000, {})
        self.assertEqual(ids, [])
        ids, history = confirm_ids(set(), 200_000_000, history)
        self.assertEqual(ids, [])
        ids, _ = confirm_ids({3, 4}, 300_000_000, history)
        self.assertEqual(ids, [3])

    def test_expired_duplicate_and_future_frames_do_not_confirm(self):
        for previous_stamp in (100_000_000, 500_000_000, 600_000_000):
            with self.subTest(previous_stamp=previous_stamp):
                ids, _ = confirm_ids({7}, 500_000_000, {7: previous_stamp})
                self.assertEqual(ids, [])

    def test_out_of_order_frame_does_not_replace_newer_observations(self):
        ids, history = confirm_ids({7}, 400_000_000, {7: 500_000_000, 8: 500_000_000})
        self.assertEqual(ids, [])
        self.assertEqual(history, {7: 500_000_000, 8: 500_000_000})
        ids, _ = confirm_ids({7, 8}, 800_000_000, history)
        self.assertEqual(ids, [7, 8])


if __name__ == '__main__':
    unittest.main()
