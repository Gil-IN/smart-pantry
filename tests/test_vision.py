import unittest

import cv2
import numpy as np

from pantry.vision.barcode import BarcodeReader, gtin_checksum_ok, normalize
from pantry.vision.motion import MotionDetector

from .helpers import render_ean13


def counter_frame(seed=0):
    rng = np.random.default_rng(seed)
    base = np.full((720, 1280, 3), 120, np.uint8)
    noise = rng.integers(-4, 5, base.shape, dtype=np.int16)  # sensor noise
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def with_object(frame, x=500, y=250, w=260, h=220, color=(40, 90, 30)):
    f = frame.copy()
    cv2.rectangle(f, (x, y), (x + w, y + h), color, -1)
    return f


class MotionTest(unittest.TestCase):
    def test_empty_counter_is_quiet(self):
        md = MotionDetector()
        md.process(counter_frame(0))
        r = md.process(counter_frame(1))
        self.assertLess(r.motion_ratio, 0.006)
        self.assertLess(r.presence_ratio, 0.03)

    def test_object_appears_then_holds_still(self):
        md = MotionDetector()
        md.process(counter_frame(0))
        r1 = md.process(with_object(counter_frame(1)))
        self.assertGreater(r1.motion_ratio, 0.02)        # it moved in
        r2 = md.process(with_object(counter_frame(2)))
        self.assertLess(r2.motion_ratio, 0.006)          # now held still
        self.assertGreater(r2.presence_ratio, 0.03)      # ...but present
        x, y, w, h = r2.presence_bbox
        self.assertTrue(400 < x < 560 and 150 < y < 300, r2.presence_bbox)

    def test_background_reset_absorbs_object(self):
        md = MotionDetector()
        md.process(counter_frame(0))
        md.process(with_object(counter_frame(1)))
        md.reset_background()
        r = md.process(with_object(counter_frame(2)))
        self.assertLess(r.presence_ratio, 0.03)


class BarcodeTest(unittest.TestCase):
    def test_checksums(self):
        self.assertTrue(gtin_checksum_ok("4006381333931"))
        self.assertFalse(gtin_checksum_ok("4006381333932"))
        self.assertTrue(gtin_checksum_ok("96385074"))        # EAN-8
        self.assertTrue(gtin_checksum_ok("036000291452"))    # UPC-A
        self.assertEqual(normalize("036000291452"), "0036000291452")

    def test_decodes_rendered_ean13(self):
        reader = BarcodeReader()
        if not reader.backends:
            self.skipTest("no barcode backend")
        for module in (2, 3, 4, 5):  # far from the lens → close to the lens
            with self.subTest(module=module):
                hits = reader.read(render_ean13("7290000066318", module=module))
                self.assertEqual([h.code for h in hits], ["7290000066318"])

    def test_blank_frame_has_no_barcode(self):
        self.assertEqual(BarcodeReader().read(counter_frame()), [])


if __name__ == "__main__":
    unittest.main()
