"""Optional 1.25x scaling for small screenshot anchors. No change to window coordinates."""
import time
import cv2


class Enlarged:
    """Change only the vision encoder input. Geometry and the paired motion branch are untouched."""

    def __init__(self, vision):
        self.vision = vision

    @staticmethod
    def applies(image):
        return max(image.shape[:2]) <= 1024

    def encode(self, image, prior=None):
        if prior is not None or not self.applies(image):
            return self.vision.encode(image, prior)
        t = time.perf_counter()
        enlarged = cv2.resize(image, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
        part, _ = self.vision.encode(enlarged)
        return part, (time.perf_counter() - t) * 1000
