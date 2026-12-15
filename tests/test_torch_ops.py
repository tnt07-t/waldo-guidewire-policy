"""Exact-float32 context checks. Invented calls only; no real data."""

import threading
import unittest

import torch

from guidewire.data.image_filters.torch_ops import exact_float32


class ExactFloat32Tests(unittest.TestCase):
    def test_overlapping_calls_restore_the_original_tf32_setting(self):
        original = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = True
        first_entered = threading.Event()
        second_entered = threading.Event()
        release_first = threading.Event()
        release_second = threading.Event()
        first_exited = threading.Event()
        second_exited = threading.Event()
        errors = []

        def hold(entered, release, exited):
            try:
                with exact_float32():
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("overlap release was not signaled")
            except Exception as exc:
                errors.append(exc)
            finally:
                exited.set()

        first = threading.Thread(target=hold, args=(first_entered, release_first, first_exited))
        second = threading.Thread(target=hold, args=(second_entered, release_second, second_exited))
        try:
            first.start()
            self.assertTrue(first_entered.wait(5))
            self.assertFalse(torch.backends.cudnn.allow_tf32)

            second.start()
            self.assertTrue(second_entered.wait(5))
            self.assertFalse(torch.backends.cudnn.allow_tf32)

            release_first.set()
            self.assertTrue(first_exited.wait(5))
            first.join(5)
            self.assertFalse(first.is_alive())
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertFalse(second_exited.is_set())

            release_second.set()
            self.assertTrue(second_exited.wait(5))
            second.join(5)
            self.assertFalse(second.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(torch.backends.cudnn.allow_tf32)
        finally:
            release_first.set()
            release_second.set()
            first.join(5)
            if second.ident is not None:
                second.join(5)
            torch.backends.cudnn.allow_tf32 = original


if __name__ == "__main__":
    unittest.main()
