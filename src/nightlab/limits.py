"""Safety limits shared by every module; imported first by the package.

The pixel cap is also handed to OpenCV's own decoder limit, which OpenCV reads from the
environment when it is first imported, so this module must not import OpenCV.
"""

import os

#: Images with more pixels than this are refused before they are decoded (memory cap).
MAX_PIXELS = 120_000_000


def _cap_opencv() -> None:
    try:
        current = int(os.environ.get("OPENCV_IO_MAX_IMAGE_PIXELS", ""))
    except ValueError:
        current = MAX_PIXELS
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(min(current, MAX_PIXELS))


_cap_opencv()
