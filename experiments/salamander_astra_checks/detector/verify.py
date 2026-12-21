"""Check README links, switches, bad-box fallback and exp52 pair compatibility."""

import re
from unittest.mock import patch

import cv2
import numpy as np

from . import detector
from .evaluate import same, verify_lock
from .sample import OUT


def main():
    cv2.setNumThreads(1)
    verify_lock("detector.sha256")
    verify_lock("marks.sha256")
    for path in re.findall(r"\]\(([^)]+)\)", (OUT / "README.md").read_text()):
        assert (OUT / path).is_file(), path

    old = detector.local.locate(4028, "top")
    disabled = detector.locate(4028, head=False, robust=False)
    for key in old:
        assert same(old, disabled, key), key

    # Shift a confident SAM box to a small empty patch at the body-crop corner.
    meta = detector.local.HEAD["4028"]
    for changes in [
        {"method": "sam", "confidence": 0.1},
        {"box_in_body": [0, 0, 25, 25], "method": "sam", "confidence": 0.99},
        {"box_in_body": [0, 0, 0, 0], "method": "body_only"},
    ]:
        with patch.dict(detector.local.HEAD, {"4028": {**meta, **changes}}):
            f = detector.locate(4028)
        assert f["mode"] == "soft_global" and len(f["descriptors"])

    top = detector.locate(4028)
    right = detector.locate(4032, "right")
    a, b = map(detector.local.indexed, (top, right))
    assert a is not None and b is not None
    geo = detector.local.compare(top, right, a, b)
    texture = detector.local.texture(top, right)
    assert len(geo) == 8 and len(texture) == 4 and np.isfinite([*geo, *texture]).all()
    print("OK: links, hashes, disabled branches, three fallbacks, cross-view pair")


if __name__ == "__main__":
    main()
