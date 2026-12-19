
"""
EYCS - EVEN YOU CAN STRUM

NON-TANGIBLE GUITAR PROTOTYPE

Features:
- Real guitar audio recordings
- Webcam hand recognition
- Predictive motion tracking
- Complete strumming-pattern playback
- Smooth chord transitions
- 10 selectable guitar chords
- 4 finger-controlled strumming patterns

IMPORTANT:
Moving your hand STARTS a strumming recording.

Stopping your hand DOES NOT interrupt
a recording that is already playing.

If your hand remains still after the recording
finishes, no new recording starts.

If you keep moving your hand, the recording
automatically plays again.
"""

from pathlib import Path
from collections import deque

import math
import re
import threading
import time
import wave

import cv2
import mediapipe as mp
import numpy as np
import pygame


# ============================================
# SETTINGS
# ============================================

CAMERA_NUMBER = 0

SAMPLE_RATE = 44100

VOLUME = 1.0

CROSSFADE_MS = 115


# ============================================
# HAND MOVEMENT SETTINGS
# ============================================

# Lower = more sensitive
# Higher = less sensitive

START_SPEED = 0.50

STOP_SPEED = 0.32

STOP_CONFIRM_SECONDS = 0.10

START_CONFIRM_FRAMES = 2

HAND_MISSING_GRACE = 0.20


# ============================================
# WINDOW SETTINGS
# ============================================

VIDEO_WIDTH = 780

VIDEO_HEIGHT = 585

SIDEBAR_WIDTH = 370

WINDOW_TITLE = "EYCS - LIVE CAMERA + REAL GUITAR"


# ============================================
# AUDIO DIRECTORY
# ============================================

SOUNDS_FOLDER = (
    Path(__file__).resolve().parent / "sounds"
)


# ============================================
# CHORD CONTROLS
# ============================================

KEY_CHORDS = {
    ord("1"): "C",
    ord("2"): "G",
    ord("3"): "D",
    ord("4"): "Am",
    ord("5"): "Em",
    ord("6"): "E",
    ord("7"): "A",
    ord("8"): "Bm",
    ord("9"): "Dm",
    ord("0"): "F",
}


# ============================================
# FINGER STRUMMING PATTERNS
# ============================================

PATTERNS = {
    1: "DDUUDD",
    2: "DDUDU",
    3: "DUUDUUDDU",
    4: "DDDD",
}


FILE_PATTERNS = {
    "dduudd": 1,
    "ddudu": 2,
    "duuduuddu": 3,
    "duuduudu": 3,
    "dddd": 4,
}


# ============================================
# LOAD REAL GUITAR RECORDINGS
# ============================================

def load_recordings(folder):

    if not folder.is_dir():

        raise FileNotFoundError(
            f"Cannot find sounds folder: {folder}"
        )

    recordings = {}

    for path in folder.glob("*.wav"):

        match = re.fullmatch(
            r"([a-gA-G]m?)\(([^()]*)\)",
            path.stem
        )

        if not match:

            print(
                "Ignoring unknown file:",
                path.name
            )

            continue

        raw_chord, raw_pattern = match.groups()

        chord = (
            raw_chord[0].upper()
            + raw_chord[1:].lower()
        )

        pattern = FILE_PATTERNS.get(
            raw_pattern.lower()
        )

        if pattern is None:
            continue

        with wave.open(str(path), "rb") as wav:

            if (
                wav.getframerate() != SAMPLE_RATE
                or wav.getsampwidth() != 2
                or wav.getnchannels() not in (1, 2)
            ):

                raise ValueError(
                    f"Incorrect WAV format: {path.name}. "
                    "Use 44100 Hz, 16-bit PCM WAV."
                )

            channels = wav.getnchannels()

            pcm = wav.readframes(
                wav.getnframes()
            )

        audio = np.frombuffer(
            pcm,
            dtype="<i2"
        ).reshape(-1, channels)

        if channels == 1:

            audio = np.repeat(
                audio,
                2,
                axis=1
            )

        recordings[(chord, pattern)] = (
            np.ascontiguousarray(audio)
        )

    if not recordings:

        raise RuntimeError(
            "No compatible WAV guitar recordings found."
        )

    for chord in KEY_CHORDS.values():

        for pattern in PATTERNS:

            if (chord, pattern) not in recordings:

                print(
                    f"WARNING: Missing {chord}, "
                    f"pattern {pattern}"
                )

    print(
        f"Loaded {len(recordings)} guitar recordings."
    )

    return recordings


# ============================================
# SMOOTH AUDIO PLAYBACK ENGINE
# ============================================

class AudioEngine:

    def __init__(self, recordings):

        pygame.mixer.pre_init(
            SAMPLE_RATE,
            -16,
            2,
            512
        )

        pygame.mixer.init()

        pygame.mixer.set_num_channels(6)

        self.clips = {}

        for key, pcm in recordings.items():

            sound = pygame.sndarray.make_sound(
                pcm
            )

            sound.set_volume(VOLUME)

            self.clips[key] = (
                pcm,
                sound
            )

        self.channels = [
            pygame.mixer.Channel(i)
            for i in range(6)
        ]

        self.keep_alive = [None] * 6

        self.channel_cursor = 0

        self.active_channel = None

        self.active_key = None

        self.clip_started_at = 0.0

        self.clip_offset_fraction = 0.0

        self.lock = threading.Lock()

        self.requested = (
            "C",
            0,
            False,
            False
        )

        self.playing = False

        self.running = True

        self.thread = threading.Thread(
            target=self._worker,
            daemon=True
        )

        self.thread.start()

    # ----------------------------------------
    # RECEIVE CURRENT CAMERA STATE
    # ----------------------------------------

    def update(
        self,
        chord,
        pattern,
        moving,
        muted
    ):

        with self.lock:

            self.requested = (
                chord,
                pattern,
                moving,
                muted
            )

    # ----------------------------------------
    # CHECK IF AUDIO IS PLAYING
    # ----------------------------------------

    def is_playing(self):

        with self.lock:
            return self.playing

    # ----------------------------------------
    # CURRENT POSITION IN RECORDING
    # ----------------------------------------

    def _current_progress(self, now):

        if self.active_key is None:
            return 0.0

        total_seconds = (
            len(self.clips[self.active_key][0])
            / SAMPLE_RATE
        )

        progress = (
            self.clip_offset_fraction
            + (
                now - self.clip_started_at
            ) / max(0.001, total_seconds)
        )

        return min(
            1.0,
            progress
        )

    # ----------------------------------------
    # START COMPLETE RECORDING
    # ----------------------------------------

    def _start_clip(
        self,
        key,
        progress=0.0,
        fade_ms=25
    ):

        if key not in self.clips:
            return

        pcm, full_sound = self.clips[key]

        # If switching chords during the same
        # strumming pattern, continue from a
        # similar position in the recording.

        if progress > 0.88:
            progress = 0.0

        if progress > 0.0:

            offset = min(
                int(progress * len(pcm)),
                len(pcm) - 1
            )

            section = np.ascontiguousarray(
                pcm[offset:]
            )

            sound = pygame.sndarray.make_sound(
                section
            )

            sound.set_volume(VOLUME)

        else:

            sound = full_sound

            progress = 0.0

        previous = self.active_channel

        index = self.channel_cursor

        self.channel_cursor = (
            self.channel_cursor + 1
        ) % len(self.channels)

        channel = self.channels[index]

        channel.stop()

        self.keep_alive[index] = sound

        # Play ONE COMPLETE RECORDING.
        # loops=0 is important here.

        channel.play(
            sound,
            loops=0,
            fade_ms=fade_ms
        )

        # Smoothly transition from the
        # previous chord to the next.

        if (
            previous is not None
            and previous != channel
            and previous.get_busy()
        ):

            previous.fadeout(
                CROSSFADE_MS
            )

        self.active_channel = channel

        self.active_key = key

        self.clip_started_at = (
            time.monotonic()
        )

        self.clip_offset_fraction = progress

        print(
            f"Playing {key[0]} | "
            f"{PATTERNS[key[1]]}"
        )

    # ----------------------------------------
    # BACKGROUND AUDIO WORKER
    # ----------------------------------------

    def _worker(self):

        while self.running:

            with self.lock:

                chord, pattern, moving, muted = (
                    self.requested
                )

            if pattern in PATTERNS:

                key = (
                    chord,
                    pattern
                )

            else:

                key = None

            now = time.monotonic()

            busy = (
                self.active_channel is not None
                and self.active_channel.get_busy()
            )

            # =================================
            # MUTE BUTTON
            # =================================

            if muted:

                if busy:

                    self.active_channel.fadeout(
                        80
                    )

                self.active_channel = None

                self.active_key = None

                busy = False

            # =================================
            # RECORDING ALREADY PLAYING
            # =================================

            elif busy:

                # IMPORTANT:
                # Do not stop the audio
                # just because the hand stops.

                # Only change recording when
                # a different chord/pattern is
                # selected while moving.

                if (
                    moving
                    and key in self.clips
                    and key != self.active_key
                ):

                    same_pattern = (
                        self.active_key is not None
                        and self.active_key[1] == key[1]
                    )

                    if same_pattern:

                        position = (
                            self._current_progress(now)
                        )

                    else:

                        position = 0.0

                    self._start_clip(
                        key,
                        position,
                        CROSSFADE_MS
                    )

            # =================================
            # PREVIOUS RECORDING FINISHED
            # =================================

            else:

                self.active_channel = None

                self.active_key = None

                # Start another recording ONLY
                # when the hand is moving.

                if (
                    moving
                    and key in self.clips
                ):

                    self._start_clip(
                        key,
                        0.0,
                        25
                    )

            with self.lock:

                self.playing = (
                    self.active_channel is not None
                    and self.active_channel.get_busy()
                )

            # Audio checking happens independently
            # of webcam processing.

            time.sleep(0.008)

    # ----------------------------------------
    # CLEAN SHUTDOWN
    # ----------------------------------------

    def close(self):

        self.running = False

        self.thread.join(
            timeout=2
        )

        for channel in self.channels:
            channel.stop()

        pygame.mixer.quit()


# ============================================
# HAND GESTURE RECOGNITION
# ============================================

def joint_angle(a, b, c):

    v1 = np.array([
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    ])

    v2 = np.array([
        c.x - b.x,
        c.y - b.y,
        c.z - b.z
    ])

    denominator = (
        np.linalg.norm(v1)
        * np.linalg.norm(v2)
    )

    if denominator < 1e-9:
        return 0.0

    cosine = np.clip(
        np.dot(v1, v2) / denominator,
        -1,
        1
    )

    return math.degrees(
        math.acos(cosine)
    )


def recognize_gesture(points):

    # The thumb is ignored.
    # Use index, middle, ring and pinky.

    joints = [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20)
    ]

    extended = tuple(

        joint_angle(
            points[a],
            points[b],
            points[c]
        ) > 155

        and

        joint_angle(
            points[b],
            points[c],
            points[d]
        ) > 145

        for a, b, c, d in joints
    )

    gesture_map = {

        (True, False, False, False): 1,

        (True, True, False, False): 2,

        (True, True, True, False): 3,

        (True, True, True, True): 4
    }

    return gesture_map.get(
        extended,
        0
    )


# ============================================
# FAST GESTURE SMOOTHING
# ============================================

class GestureFilter:

    def __init__(self):

        self.buffer = deque(
            maxlen=5
        )

        self.selected = 0

        self.last_valid = 0.0

    def update(
        self,
        detected,
        now,
        hand_visible
    ):

        if hand_visible:

            self.buffer.append(
                detected
            )

            if detected in PATTERNS:

                self.last_valid = now

                # A gesture is accepted after
                # three matching predictions.

                if self.buffer.count(detected) >= 3:

                    self.selected = detected

            elif now - self.last_valid > 0.26:

                self.selected = 0

                self.buffer.clear()

        elif now - self.last_valid > 0.30:

            self.selected = 0

            self.buffer.clear()

        return self.selected


# ============================================
# PREDICTIVE HAND MOVEMENT TRACKER
# ============================================

class MotionPredictor:

    def __init__(self):

        self.position = None

        self.position_history = deque(
            maxlen=8
        )

        self.velocity = np.zeros(
            2,
            dtype=np.float64
        )

        self.last_update = None

        self.last_seen = None

        self.score = 0.0

        self.speed = 0.0

        self.moving = False

        self.high_frames = 0

        self.still_since = None

        self.start_speed = START_SPEED

    # ----------------------------------------
    # RESET TRACKING
    # ----------------------------------------

    def reset(self):

        self.position = None

        self.position_history.clear()

        self.velocity[:] = 0.0

        self.last_update = None

        self.score = 0.0

        self.speed = 0.0

        self.moving = False

        self.high_frames = 0

        self.still_since = None

    # ----------------------------------------
    # UPDATE HAND POSITION
    # ----------------------------------------

    def update(
        self,
        landmarks,
        now,
        shape
    ):

        height, width = shape[:2]

        aspect = width / float(height)

        points = np.array([

            [
                landmark.x * aspect,
                landmark.y
            ]

            for landmark in landmarks

        ])

        # Track the palm rather than the
        # fingertips to reduce accidental
        # movement detection.

        center = (
            0.55 * points[0]
            + 0.45 * points[
                [5, 9, 13, 17]
            ].mean(axis=0)
        )

        # Normalize using hand size.

        hand_width = max(
            np.linalg.norm(
                points[5] - points[17]
            ),
            0.055
        )

        self.last_seen = now

        # =====================================
        # INITIAL POSITION
        # =====================================

        if self.position is None:

            self.position = center

            self.last_update = now

            self.speed = 0.0

            return False, 0.0

        dt = now - self.last_update

        if dt <= 0:

            return (
                self.moving,
                self.speed
            )

        # Avoid false motion when the
        # camera briefly freezes.

        if dt > 0.25:

            self.reset()

            self.position = center

            self.last_update = now

            return False, 0.0

        self.last_update = now

        dt = max(
            0.012,
            dt
        )

        # =====================================
        # PREDICT THE NEXT HAND POSITION
        # =====================================

        predicted = (
            self.position
            + self.velocity * dt
        )

        residual = (
            center - predicted
        )

        self.position = (
            predicted
            + 0.68 * residual
        )

        self.velocity += (
            0.17 / dt
        ) * residual

        # =====================================
        # CALCULATE ACTUAL MOVEMENT SPEED
        # =====================================

        # Compare movement over a short
        # time window rather than using
        # only two camera frames.

        self.position_history.append(
            (
                now,
                self.position.copy()
            )
        )

        while (
            len(self.position_history) > 2
            and now - self.position_history[0][0]
            > 0.10
        ):

            self.position_history.popleft()

        reference_time, reference_position = (
            self.position_history[0]
        )

        elapsed = now - reference_time

        if elapsed >= 0.045:

            instantaneous = (
                float(
                    np.linalg.norm(
                        self.position
                        - reference_position
                    )
                )
                / hand_width
                / elapsed
            )

        else:

            instantaneous = 0.0

        # Smooth out tiny camera errors.

        self.score = (
            0.62 * instantaneous
            + 0.38 * self.score
        )

        self.speed = self.score

        # =====================================
        # DETECT WHEN MOVEMENT STARTS
        # =====================================

        if not self.moving:

            if self.score >= self.start_speed:

                self.high_frames += 1

                if (
                    self.high_frames
                    >= START_CONFIRM_FRAMES
                ):

                    self.moving = True

                    self.still_since = None

            else:

                self.high_frames = 0

        # =====================================
        # DETECT WHEN MOVEMENT STOPS
        # =====================================

        else:

            if self.score <= STOP_SPEED:

                if self.still_since is None:

                    self.still_since = now

                elif (
                    now - self.still_since
                    >= STOP_CONFIRM_SECONDS
                ):

                    self.moving = False

                    self.high_frames = 0

            else:

                self.still_since = None

        return (
            self.moving,
            self.speed
        )

    # ----------------------------------------
    # HAND NOT DETECTED
    # ----------------------------------------

    def missing(self, now):

        if (
            self.last_seen is None
            or now - self.last_seen
            > HAND_MISSING_GRACE
        ):

            self.reset()

        return (
            self.moving,
            self.speed
        )


# ============================================
# EYCS USER INTERFACE
# ============================================

def draw_ui(
    frame,
    chord,
    pattern,
    observed,
    hand_visible,
    moving,
    playing,
    muted,
    speed,
    start_threshold
):

    video = cv2.resize(
        frame,
        (
            VIDEO_WIDTH,
            VIDEO_HEIGHT
        )
    )

    canvas = np.zeros(
        (
            VIDEO_HEIGHT,
            VIDEO_WIDTH + SIDEBAR_WIDTH,
            3
        ),
        dtype=np.uint8
    )

    canvas[:, :VIDEO_WIDTH] = video

    canvas[:, VIDEO_WIDTH:] = (
        35,
        27,
        22
    )

    sx = VIDEO_WIDTH + 18

    def label(
        message,
        x,
        y,
        size=0.57,
        color=(245, 245, 245),
        thickness=1
    ):

        cv2.putText(
            canvas,
            message,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thickness,
            cv2.LINE_AA
        )

    # =====================================
    # LIVE CAMERA LABEL
    # =====================================

    cv2.rectangle(
        canvas,
        (12, 12),
        (235, 48),
        (15, 45, 27),
        -1
    )

    cv2.circle(
        canvas,
        (31, 30),
        8,
        (75, 230, 75),
        -1
    )

    label(
        "LIVE CAMERA",
        51,
        37,
        0.72,
        thickness=2
    )

    # =====================================
    # CAMERA DETECTION STATUS
    # =====================================

    if hand_visible:

        camera_text = (
            f"Detected: {observed} finger gesture"
        )

    else:

        camera_text = (
            "Show your hand to camera"
        )

    cv2.rectangle(
        canvas,
        (12, VIDEO_HEIGHT - 48),
        (385, VIDEO_HEIGHT - 10),
        (20, 25, 31),
        -1
    )

    label(
        camera_text,
        22,
        VIDEO_HEIGHT - 23,
        0.54
    )

    # =====================================
    # MOVEMENT STATUS
    # =====================================

    cv2.rectangle(
        canvas,
        (12, VIDEO_HEIGHT - 90),
        (385, VIDEO_HEIGHT - 52),
        (20, 25, 31),
        -1
    )

    if moving:

        motion_text = (
            "HAND MOVING - READY TO PLAY"
        )

        motion_color = (
            95, 245, 125
        )

    else:

        motion_text = (
            "HAND STILL - NO NEW TRIGGER"
        )

        motion_color = (
            85, 170, 255
        )

    label(
        motion_text,
        22,
        VIDEO_HEIGHT - 66,
        0.52,
        motion_color,
        2
    )

    # =====================================
    # RIGHT PANEL TITLE
    # =====================================

    label(
        "EYCS | REAL GUITAR",
        sx,
        32,
        0.71,
        (135, 235, 255),
        2
    )

    label(
        f"Chord: {chord}",
        sx,
        76,
        0.90,
        (60, 230, 255),
        2
    )

    label(
        f"Finger gesture: "
        f"{observed if hand_visible else '-'}",
        sx,
        109
    )

    # =====================================
    # AUDIO STATUS
    # =====================================

    if muted:

        status = "MUTED"

        status_color = (
            100, 170, 255
        )

    elif playing and moving:

        status = "PLAYING | HAND MOVING"

        status_color = (
            110, 250, 140
        )

    elif playing:

        status = "FINISHING FULL RECORDING"

        status_color = (
            110, 250, 140
        )

    elif pattern:

        status = "READY - MOVE YOUR HAND"

        status_color = (
            110, 200, 255
        )

    else:

        status = "NO GESTURE SELECTED"

        status_color = (
            110, 200, 255
        )

    label(
        status,
        sx,
        139,
        0.55,
        status_color,
        2
    )

    # =====================================
    # PATTERN INFORMATION
    # =====================================

    label(
        "FINGER  ->  RECORDED PATTERN",
        sx,
        169,
        0.51,
        (205, 205, 220)
    )

    for index, sequence in PATTERNS.items():

        if pattern == index:

            color = (
                110, 250, 145
            )

            thickness = 2

        else:

            color = (
                238, 238, 238
            )

            thickness = 1

        text = (
            f"{index} finger"
            f"{'s' if index > 1 else ' '}"
            f"    {sequence}"
        )

        label(
            text,
            sx + 4,
            196 + (index - 1) * 24,
            0.53,
            color,
            thickness
        )

    # =====================================
    # CHORD BUTTONS
    # =====================================

    label(
        "SELECT A CHORD",
        sx,
        286,
        0.62,
        (135, 235, 255),
        2
    )

    buttons = []

    for i, (keyboard, name) in enumerate(
        KEY_CHORDS.items()
    ):

        row, col = divmod(
            i,
            2
        )

        x1 = sx + col * 172

        y1 = 301 + row * 49

        x2 = x1 + 155

        y2 = y1 + 41

        if name == chord:

            button_color = (
                60, 137, 80
            )

        else:

            button_color = (
                73, 69, 64
            )

        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            button_color,
            -1
        )

        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            (105, 120, 110),
            1
        )

        label(
            f"{chr(keyboard)}  -  {name}",
            x1 + 15,
            y1 + 28,
            0.65,
            thickness=2
        )

        buttons.append(
            (
                x1,
                y1,
                x2,
                y2,
                name
            )
        )

    # =====================================
    # SENSITIVITY INFORMATION
    # =====================================

    label(
        f"Motion: {speed:.2f}  "
        f"Trigger: {start_threshold:.2f}",
        sx + 4,
        548,
        0.47,
        (150, 210, 240)
    )

    label(
        "Q quit | SPACE mute | [ ] sensitivity",
        sx + 4,
        573,
        0.42,
        (215, 215, 215)
    )

    return (
        canvas,
        buttons
    )


# ============================================
# CAMERA SETUP
# ============================================

def open_camera():

    backends = [
        cv2.CAP_DSHOW,
        cv2.CAP_MSMF,
        cv2.CAP_ANY
    ]

    for backend in backends:

        cap = cv2.VideoCapture(
            CAMERA_NUMBER,
            backend
        )

        if not cap.isOpened():

            cap.release()

            continue

        cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            960
        )

        cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            720
        )

        cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        for _ in range(8):

            ok, frame = cap.read()

            if (
                ok
                and frame is not None
                and frame.size
            ):

                print(
                    "Camera ready:",
                    frame.shape[1],
                    "x",
                    frame.shape[0]
                )

                return cap

            time.sleep(0.04)

        cap.release()

    raise RuntimeError(
        "No working camera found. "
        "Check Windows camera permissions."
    )


# ============================================
# MAIN PROGRAM
# ============================================

def main():

    recordings = load_recordings(
        SOUNDS_FOLDER
    )

    player = AudioEngine(
        recordings
    )

    cam = None

    hands = None

    try:

        mp_hands = mp.solutions.hands

        drawing = (
            mp.solutions.drawing_utils
        )

        # Faster tracking model for
        # reduced recognition latency.

        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.60,
            min_tracking_confidence=0.55
        )

        cam = open_camera()

        chord = "C"

        muted = False

        gestures = GestureFilter()

        motion = MotionPredictor()

        buttons = []

        # =====================================
        # MOUSE CLICK HANDLER
        # =====================================

        def mouse_handler(
            event,
            x,
            y,
            flags,
            userdata
        ):

            nonlocal chord

            if event == cv2.EVENT_LBUTTONDOWN:

                for x1, y1, x2, y2, name in buttons:

                    if (
                        x1 <= x <= x2
                        and y1 <= y <= y2
                    ):

                        chord = name

                        break

        # =====================================
        # CREATE CAMERA WINDOW
        # =====================================

        cv2.namedWindow(
            WINDOW_TITLE,
            cv2.WINDOW_AUTOSIZE
        )

        cv2.setMouseCallback(
            WINDOW_TITLE,
            mouse_handler
        )

        try:

            cv2.moveWindow(
                WINDOW_TITLE,
                40,
                40
            )

        except cv2.error:

            pass

        print(
            "EYCS - EVEN YOU CAN STRUM"
        )

        print(
            "Move your hand to START a recording."
        )

        print(
            "Stopping your hand will NOT "
            "interrupt the recording."
        )

        print(
            "Keep moving to repeat patterns."
        )

        print(
            "1 finger = DDUUDD"
        )

        print(
            "2 fingers = DDUDU"
        )

        print(
            "3 fingers = DUUDUUDDU"
        )

        print(
            "4 fingers = DDDD"
        )

        print(
            "Q = Quit | SPACE = Mute"
        )

        bad_frames = 0

        # =====================================
        # MAIN CAMERA LOOP
        # =====================================

        while True:

            ok, frame = cam.read()

            if (
                not ok
                or frame is None
                or frame.size == 0
            ):

                bad_frames += 1

                if bad_frames > 20:

                    print(
                        "Camera stopped sending frames."
                    )

                    break

                time.sleep(0.02)

                continue

            bad_frames = 0

            frame = cv2.flip(
                frame,
                1
            )

            # =================================
            # PROCESS SMALLER VIDEO FRAME
            # =================================

            # Smaller processing frame makes
            # the hand tracker faster.

            small = cv2.resize(
                frame,
                (640, 480),
                interpolation=cv2.INTER_AREA
            )

            rgb = cv2.cvtColor(
                small,
                cv2.COLOR_BGR2RGB
            )

            rgb.flags.writeable = False

            found = hands.process(
                rgb
            )

            now = time.monotonic()

            hand_visible = bool(
                found.multi_hand_landmarks
            )

            observed = 0

            # =================================
            # HAND DETECTED
            # =================================

            if hand_visible:

                hand = (
                    found.multi_hand_landmarks[0]
                )

                observed = recognize_gesture(
                    hand.landmark
                )

                # Predict movement state.

                is_moving, speed = (
                    motion.update(
                        hand.landmark,
                        now,
                        frame.shape
                    )
                )

                drawing.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

            # =================================
            # HAND NOT DETECTED
            # =================================

            else:

                is_moving, speed = (
                    motion.missing(now)
                )

            # =================================
            # STABILIZE GESTURE
            # =================================

            pattern = gestures.update(
                observed,
                now,
                hand_visible
            )

            # =================================
            # UPDATE AUDIO
            # =================================

            # IMPORTANT:
            # When movement stops, the
            # recording already playing
            # will continue to completion.

            player.update(
                chord,
                pattern,
                is_moving and hand_visible,
                muted
            )

            # =================================
            # DISPLAY APPLICATION
            # =================================

            display, buttons = draw_ui(
                frame,
                chord,
                pattern,
                observed,
                hand_visible,
                is_moving,
                player.is_playing(),
                muted,
                speed,
                motion.start_speed
            )

            cv2.imshow(
                WINDOW_TITLE,
                display
            )

            # =================================
            # KEYBOARD CONTROLS
            # =================================

            key = cv2.waitKey(1) & 0xFF

            if key in (
                ord("q"),
                ord("Q"),
                27
            ):

                break

            elif key == ord(" "):

                muted = not muted

            elif key in KEY_CHORDS:

                chord = KEY_CHORDS[key]

            # ---------------------------------
            # MORE SENSITIVE
            # ---------------------------------

            elif key == ord("["):

                motion.start_speed = max(
                    0.20,
                    motion.start_speed - 0.05
                )

            # ---------------------------------
            # LESS SENSITIVE
            # ---------------------------------

            elif key == ord("]"):

                motion.start_speed = min(
                    1.30,
                    motion.start_speed + 0.05
                )

            # =================================
            # WINDOW CLOSE BUTTON
            # =================================

            if (
                cv2.getWindowProperty(
                    WINDOW_TITLE,
                    cv2.WND_PROP_VISIBLE
                ) < 1
            ):

                break

    finally:

        if cam is not None:

            cam.release()

        if hands is not None:

            hands.close()

        cv2.destroyAllWindows()

        player.close()

        print(
            "EYCS closed successfully."
        )


# ============================================
# START EYCS
# ============================================

if __name__ == "__main__":

    main()
