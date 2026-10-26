"""YOLOv8 ONNX post-processing, tested with a hand-built output tensor (no model weights needed)."""
import unittest

import numpy as np

from pantry.scanner import Scanner
from pantry.vision.detector import COCO80, Detection, ProduceDetector, letterbox, postprocess, to_blob

APPLE, BANANA, PERSON = COCO80.index("apple"), COCO80.index("banana"), COCO80.index("person")


def head(boxes, n_anchors=2100):
    """boxes: list of (cx, cy, w, h, class_id, score) in letterboxed input pixels → (1, 84, N)."""
    out = np.zeros((1, 84, n_anchors), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + c, i] = s
    return out


class LetterboxTest(unittest.TestCase):
    def test_letterbox_720p_to_320(self):
        img, r, (px, py) = letterbox(np.zeros((720, 1280, 3), np.uint8), 320)
        self.assertEqual(img.shape, (320, 320, 3))
        self.assertAlmostEqual(r, 0.25)
        self.assertEqual((px, py), (0, 70))
        blob = to_blob(img)
        self.assertEqual(blob.shape, (1, 3, 320, 320))
        self.assertAlmostEqual(float(blob.max()), 114 / 255, places=4)


class PostprocessTest(unittest.TestCase):
    def test_maps_boxes_back_to_frame_and_runs_nms(self):
        # frame 720x1280 → ratio 0.25, pad (0, 70)
        out = head([
            (100, 150, 40, 40, APPLE, 0.90),
            (102, 151, 40, 40, APPLE, 0.70),   # duplicate of the first → suppressed by NMS
            (104, 152, 40, 40, BANANA, 0.80),  # overlaps but other class → kept
            (250, 200, 30, 30, PERSON, 0.95),
            (50, 100, 20, 20, APPLE, 0.10),    # below threshold
        ])
        dets = postprocess(out, COCO80, 0.45, 0.25, (0, 70), (720, 1280))
        labels = sorted(d.label for d in dets)
        self.assertEqual(labels, ["apple", "banana", "person"])
        apple = next(d for d in dets if d.label == "apple")
        self.assertAlmostEqual(apple.confidence, 0.9, places=5)
        # cx=100 → x1=(100-20)/0.25=320 ; cy=150 → y1=(150-20-70)/0.25=240
        self.assertEqual(apple.box, (320, 240, 480, 400))

    def test_empty(self):
        self.assertEqual(postprocess(head([]), COCO80, 0.45, 1.0, (0, 0), (320, 320)), [])


class FakeBackend:
    kind = "fake"
    names = COCO80

    def __call__(self, frame, conf):
        return [Detection("person", 0.99, (0, 0, 10, 10)), Detection("apple", 0.6, (5, 5, 50, 50)),
                Detection("banana", 0.8, (60, 5, 90, 50))]


class DetectorTest(unittest.TestCase):
    def test_stock_model_keeps_only_produce_sorted(self):
        det = ProduceDetector("x.onnx")
        det._backend = FakeBackend()
        det.allowed = {"apple", "banana"}
        self.assertEqual([d.label for d in det.detect(np.zeros((10, 10, 3), np.uint8))], ["banana", "apple"])

    def test_missing_onnx_gives_actionable_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            ProduceDetector("models/does-not-exist.onnx").load()
        self.assertIn("export_model.py", str(ctx.exception))

    def test_shift_back_from_roi(self):
        self.assertEqual(Detection("apple", 1, (1, 2, 3, 4)).shifted(10, 20).box, (11, 22, 13, 24))


class RoiTest(unittest.TestCase):
    def test_roi_crops_around_object_with_padding(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        roi, ox, oy = Scanner.roi(frame, (500, 300, 200, 100))
        self.assertEqual((ox, oy), (500 - 46, 300 - 31))
        self.assertEqual(roi.shape[:2], (100 + 2 * 31, 200 + 2 * 46))

    def test_roi_full_frame_when_object_is_huge_or_missing(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertIs(Scanner.roi(frame, None)[0], frame)
        self.assertIs(Scanner.roi(frame, (0, 0, 1200, 700))[0], frame)


if __name__ == "__main__":
    unittest.main()
