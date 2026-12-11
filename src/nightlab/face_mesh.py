"""Blink scores of a detected face: face-landmark model, then blendshape model (ONNX, CPU).

These are Google's MediaPipe Face Landmarker models converted to ONNX; the `mediapipe`
package itself is not needed.
"""

import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from nightlab.faces import Face
from nightlab.onnx_runtime import get_session

LANDMARKS_MODEL = "face-landmarks"
BLENDSHAPES_MODEL = "face-blendshapes"
CROP_SIZE = 256
#: The square crop is this many times the longer side of the detected face box.
CROP_MARGIN = 1.5
#: Index of eyeBlinkLeft / eyeBlinkRight in the 52 blendshapes.
EYE_BLINK_LEFT = 9
EYE_BLINK_RIGHT = 10
#: Index of jawOpen / mouthSmileLeft / mouthSmileRight in the 52 blendshapes.
JAW_OPEN = 25
MOUTH_SMILE_LEFT = 44
MOUTH_SMILE_RIGHT = 45
#: Face-presence logit below which the crop is treated as "no face".
PRESENCE_MIN = 0.0

#: The 146 of 478 landmarks that the blendshape model reads (x, y only).
BLENDSHAPE_POINTS: tuple[int, ...] = (
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65,
    66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136,
    144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168,
    172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276,
    282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318,
    321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380,
    381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466,
    468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
)  # fmt: skip


def face_crop(image: NDArray[Any], face: Face) -> tuple[NDArray[Any], NDArray[Any]]:
    """A `CROP_SIZE` square BGR crop around `face`, rotated so that the eyes are level.

    Returns the crop and the 2x3 affine matrix that maps image coordinates into it.
    """
    (rx, ry), (lx, ly) = face.landmarks[0], face.landmarks[1]
    angle = math.degrees(math.atan2(ly - ry, lx - rx))
    centre = (face.x + face.w / 2, face.y + face.h / 2)
    scale = CROP_SIZE / (max(face.w, face.h) * CROP_MARGIN)
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    matrix[0, 2] += CROP_SIZE / 2 - centre[0]
    matrix[1, 2] += CROP_SIZE / 2 - centre[1]
    crop = cv2.warpAffine(image, matrix, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR)
    return crop, matrix


def face_expression(image: NDArray[Any], face: Face) -> tuple[float, float, float] | None:
    """(eyeBlinkLeft, eyeBlinkRight, laugh), each 0 to 1; None if no face is found.

    `laugh` says how much the face looks like laughter: an open mouth and a smile at the
    same time. A smile alone or an open mouth alone (a person who talks) is not a laugh.
    """
    values = _blendshapes(image, face)
    if values is None:
        return None
    left = float(np.clip(values[EYE_BLINK_LEFT], 0.0, 1.0))
    right = float(np.clip(values[EYE_BLINK_RIGHT], 0.0, 1.0))
    jaw = float(np.clip(values[JAW_OPEN], 0.0, 1.0))
    smile = max(float(values[MOUTH_SMILE_LEFT]), float(values[MOUTH_SMILE_RIGHT]))
    return left, right, min(jaw, smile)


def blink_scores(image: NDArray[Any], face: Face) -> tuple[float, float] | None:
    """(eyeBlinkLeft, eyeBlinkRight), each 0 (open) to 1 (closed); None if no face is found."""
    expression = face_expression(image, face)
    return None if expression is None else (expression[0], expression[1])


def _blendshapes(image: NDArray[Any], face: Face) -> NDArray[Any] | None:
    """The 52 blendshape scores of the face; None if no face is found in the crop."""
    crop, _ = face_crop(image, face)
    rgb = np.ascontiguousarray(crop[:, :, ::-1]).astype(np.float32) / np.float32(255.0)

    landmarks = get_session(LANDMARKS_MODEL)
    outputs = landmarks.run(None, {landmarks.get_inputs()[0].name: rgb[None]})
    if float(np.asarray(outputs[1]).reshape(-1)[0]) < PRESENCE_MIN:
        return None
    points = np.asarray(outputs[0], dtype=np.float32).reshape(478, 3)[list(BLENDSHAPE_POINTS), :2]

    blend = get_session(BLENDSHAPES_MODEL)
    shapes = blend.run(None, {blend.get_inputs()[0].name: points[None].astype(np.float32)})
    return np.asarray(shapes[0], dtype=np.float32).reshape(-1)
