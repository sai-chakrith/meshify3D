"""
gesture_detector.py  -  MediaPipe Tasks API (mediapipe >= 0.10)
"""
import os, urllib.request
import cv2, numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

_MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        print("[GestureDetector] Downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print(f"[GestureDetector] Saved -> {_MODEL_PATH}")

# Hand skeleton connections (fixed topology, 21 landmarks)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

class GestureMode(Enum):
    IDLE="idle"; ROTATE="rotate"; SCALE="scale"; TRANSLATE="translate"

@dataclass
class GestureResult:
    mode:              GestureMode = GestureMode.IDLE
    rotation_delta:    np.ndarray  = field(default_factory=lambda: np.zeros(2))
    scale_delta:       float       = 0.0
    translation_delta: np.ndarray  = field(default_factory=lambda: np.zeros(2))
    num_hands:         int         = 0
    pinch_distance:    float       = 0.0
    palm_center:       Optional[np.ndarray] = None

def _draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], (0, 200, 100), 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (x, y), 5, (255,255,255), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 5, (0,150,80),    1,  cv2.LINE_AA)

class GestureDetector:
    PALM_BASE_IDS    = [0, 5, 9, 13, 17]
    PINCH_THRESHOLD  = 0.07   # thumb-index normalised distance
    FIST_THRESHOLD   = 4      # all 4 non-thumb fingers must be curled

    def __init__(self, sensitivity=1.0):
        self.sensitivity = sensitivity
        _ensure_model()
        base_opts = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base_opts, num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.60,
            min_tracking_confidence=0.55,
        )
        self._landmarker   = mp_vision.HandLandmarker.create_from_options(opts)
        self._smooth_alpha  = 0.60
        self._smooth_rot    = np.zeros(2)
        self._smooth_trans  = np.zeros(2)
        self._smooth_scale  = 0.0
        # per-gesture anchors
        self._prev_pinch_y  = None   # Y of pinch midpoint (for zoom slider)
        self._prev_fist     = None   # palm centre when fisting (for rotate)
        self._prev_index    = None   # index tip position   (for pan)

    # ── public ────────────────────────────────────────────────────────────────

    def process(self, frame):
        """
        Gesture map
        -----------
        SCALE     : pinch (thumb ≈ index tip) → move hand UP to zoom in,
                    DOWN to zoom out  (vertical slider only)
        ROTATE    : closed fist → move hand left/right/up/down to spin bone
        TRANSLATE : index finger pointing (only index extended) → move to pan
        IDLE      : anything else
        """
        h, w = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)
        annotated = frame.copy()
        gesture   = GestureResult()
        hands = result.hand_landmarks
        if not hands:
            self._reset_anchors()
            return gesture, annotated

        gesture.num_hands = len(hands)
        lm0 = hands[0]
        _draw_landmarks(annotated, lm0)

        # ── 1. INDEX POINTING → TRANSLATE  [most specific, checked first] ──────
        #     index tip extended, middle/ring/pinky curled
        if self._is_index_pointing(lm0):
            tip = np.array([lm0[8].x, lm0[8].y])
            if self._prev_index is not None:
                raw = (tip - self._prev_index) * np.array([w, h], dtype=float)
                self._smooth_trans = (self._smooth_alpha * self._smooth_trans
                                      + (1 - self._smooth_alpha) * raw)
                gesture.translation_delta = self._smooth_trans * self.sensitivity
            self._prev_index   = tip
            self._prev_pinch_y = None
            self._prev_fist    = None
            gesture.mode        = GestureMode.TRANSLATE
            gesture.palm_center = tip

        # ── 2. PINCH → SCALE  (vertical slider, move up = zoom in) ───────────
        elif self._is_pinch(lm0):
            pinch_y = (lm0[4].y + lm0[8].y) / 2.0
            pinch_x = (lm0[4].x + lm0[8].x) / 2.0
            gesture.pinch_distance = self._pinch_distance(lm0)
            gesture.palm_center    = np.array([pinch_x, pinch_y])
            if self._prev_pinch_y is not None:
                dy = (self._prev_pinch_y - pinch_y) * h   # positive = moved up
                self._smooth_scale = (self._smooth_alpha * self._smooth_scale
                                      + (1 - self._smooth_alpha) * dy)
                gesture.scale_delta = self._smooth_scale * 0.012 * self.sensitivity
            self._prev_pinch_y = pinch_y
            self._prev_fist    = None
            self._prev_index   = None
            gesture.mode       = GestureMode.SCALE

        # ── 3. FIST → ROTATE  (all 4 fingers curled) ─────────────────────────
        elif self._is_fist(lm0):
            center = self._palm_center(lm0)
            if self._prev_fist is not None:
                raw = (center - self._prev_fist) * np.array([w, h], dtype=float)
                self._smooth_rot = (self._smooth_alpha * self._smooth_rot
                                    + (1 - self._smooth_alpha) * raw)
                gesture.rotation_delta = self._smooth_rot * self.sensitivity
            self._prev_fist    = center
            self._prev_pinch_y = None
            self._prev_index   = None
            gesture.mode        = GestureMode.ROTATE
            gesture.palm_center = center

        # ── 4. IDLE ───────────────────────────────────────────────────────────
        else:
            self._reset_anchors()
            gesture.mode = GestureMode.IDLE

        return gesture, annotated

    def close(self):
        try: self._landmarker.close()
        except Exception: pass

    def __del__(self): self.close()

    # ── private helpers ───────────────────────────────────────────────────────

    def _reset_anchors(self):
        self._prev_pinch_y = self._prev_fist = self._prev_index = None
        self._smooth_rot   = self._smooth_trans = np.zeros(2)
        self._smooth_scale = 0.0

    def _palm_center(self, lms):
        return np.array([np.mean([lms[i].x for i in self.PALM_BASE_IDS]),
                         np.mean([lms[i].y for i in self.PALM_BASE_IDS])])

    def _pinch_distance(self, lms):
        return float(np.linalg.norm(
            np.array([lms[4].x, lms[4].y]) - np.array([lms[8].x, lms[8].y])
        ))

    def _is_pinch(self, lms):
        return self._pinch_distance(lms) < self.PINCH_THRESHOLD

    def _is_fist(self, lms):
        """All 4 fingers (excl. thumb) curled: tip Y > pip Y in screen coords."""
        curled = sum(
            1 for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]
            if lms[tip].y > lms[pip].y   # tip BELOW pip = curled
        )
        return curled >= self.FIST_THRESHOLD

    def _is_index_pointing(self, lms):
        """Index extended, all other fingers (middle/ring/pinky) curled."""
        index_extended = lms[8].y < lms[6].y   # tip above pip
        others_curled  = all(
            lms[tip].y > lms[pip].y
            for tip, pip in [(12, 10), (16, 14), (20, 18)]
        )
        return index_extended and others_curled
