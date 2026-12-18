"""Native desktop capture setup. No browser DOM, stream URLs or browser scripts."""

import cv2

from nflcv.vision.capture import ScreenCapture


def list_monitors():
    import mss

    with mss.mss() as capture:
        return [
            dict(number=i, **monitor)
            for i, monitor in enumerate(capture.monitors)
            if i > 0
        ]


def select_region(monitor):
    """User drags a playback rectangle on a captured display image in a native window."""
    source = ScreenCapture(monitor)
    try:
        ok, image, _ = source.read()
        if not ok:
            raise RuntimeError("Cannot capture the selected display")
    finally:
        source.release()
    # Fit the selector to a reasonable window while preserving capture coordinates.
    scale = min(1.0, 1440 / image.shape[1], 900 / image.shape[0])
    preview = cv2.resize(
        image, (int(image.shape[1] * scale), int(image.shape[0] * scale))
    )
    title = "Select browser playback: drag rectangle, Enter confirms, Esc cancels"
    try:
        left, top, width, height = cv2.selectROI(
            title, preview, showCrosshair=True, fromCenter=False
        )
    finally:
        cv2.destroyWindow(title)
    if width == 0 or height == 0:
        raise ValueError("Playback-region selection cancelled")
    left, top = int(left / scale), int(top / scale)
    width = min(int(width / scale), image.shape[1] - left)
    height = min(int(height / scale), image.shape[0] - top)
    return left, top, width, height
