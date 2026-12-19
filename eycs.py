# EYCS Prototype 1: webcam gestures and recorded guitar playback.
from pathlib import Path  # Find sound files relative to the program folder.
from collections import deque  # Keep short histories of gestures and movement.
import math  # Calculate angles and movement values.
import re  # Recognise chord and rhythm names in filenames.
import threading  # Keep sound and hand recognition running in the background.
import time  # Measure movement speed and playback timing.
import wave  # Read the recorded WAV audio correctly.
import cv2  # Use OpenCV for the camera and application window.
import mediapipe as mp  # Use MediaPipe to locate hand and finger joints.
import numpy as np  # Use NumPy for movement calculations and audio data.
import pygame  # Use Pygame to play the recorded guitar sounds.
CAMERA_NUMBER = 0  # Use the first webcam connected to the computer.
SAMPLE_RATE = 44100  # Match the sample rate of the guitar recordings.
VOLUME = 1.0  # Set the playback volume for the desktop speaker.
CROSSFADE_MS = 115  # Blend between chords instead of cutting the sound.
START_SPEED = 0.5  # Require this much hand movement to start playing.
STOP_SPEED = 0.32  # Treat slower movement as a stationary hand.
STOP_CONFIRM_SECONDS = 0.1  # Wait briefly before confirming the hand is still.
START_CONFIRM_FRAMES = 2  # Require movement in consecutive camera frames.
HAND_MISSING_GRACE = 0.2  # Allow short gaps when the webcam loses the hand.
VIDEO_WIDTH = 780  # Set how wide the desktop camera preview appears.
VIDEO_HEIGHT = 585  # Set how tall the desktop camera preview appears.
SIDEBAR_WIDTH = 370  # Leave room for the chord controls and status.
WINDOW_TITLE = 'EYCS - LIVE CAMERA + REAL GUITAR'  # Name the desktop application window.
# Find WAV recordings in the sounds folder beside this file.
SOUNDS_FOLDER = Path(__file__).resolve().parent / 'sounds'
# Connect number keys to the ten available chords.
KEY_CHORDS = {ord('1'): 'C', ord('2'): 'G', ord('3'): 'D', ord('4'): 'Am', ord('5'): 'Em', ord('6'): 'E', ord('7'): 'A', ord('8'): 'Bm', ord('9'): 'Dm', ord('0'): 'F'}
# Assign a recorded rhythm to each finger gesture.
PATTERNS = {1: 'DDUUDD', 2: 'DDUDU', 3: 'DUUDUUDDU', 4: 'DDDD'}
# Match recording filenames with finger gestures.
FILE_PATTERNS = {'dduudd': 1, 'ddudu': 2, 'duuduuddu': 3, 'duuduudu': 3, 'dddd': 4}

def load_recordings(folder):  # Read the guitar recordings and match each sound to a chord and pattern.
    if not folder.is_dir():  # Check that the sounds folder exists beside eycs.py.
        raise FileNotFoundError(f'Cannot find sounds folder: {folder}')
    recordings = {}
    for path in folder.glob('*.wav'):
        match = re.fullmatch('([a-gA-G]m?)\\(([^()]*)\\)', path.stem)
        if not match:  # Skip sound files that have an unexpected name.
            print('Ignoring unknown file:', path.name)
            continue
        raw_chord, raw_pattern = match.groups()
        chord = raw_chord[0].upper() + raw_chord[1:].lower()
        pattern = FILE_PATTERNS.get(raw_pattern.lower())
        if pattern is None:  # Ignore filenames whose rhythm is not recognised.
            continue
        with wave.open(str(path), 'rb') as wav:  # Read the guitar file and check its audio format.
            # Reject recordings with the wrong WAV settings.
            if wav.getframerate() != SAMPLE_RATE or wav.getsampwidth() != 2 or wav.getnchannels() not in (1, 2):
                raise ValueError(f'Incorrect WAV format: {path.name}. Use 44100 Hz, 16-bit PCM WAV.')
            channels = wav.getnchannels()
            pcm = wav.readframes(wav.getnframes())  # Store the raw samples used to make the guitar sound.
        audio = np.frombuffer(pcm, dtype='<i2').reshape(-1, channels)
        if channels == 1:  # Turn mono audio into stereo for the speaker.
            audio = np.repeat(audio, 2, axis=1)
        recordings[chord, pattern] = np.ascontiguousarray(audio)
    if not recordings:  # Explain the recording filename or format problem clearly.
        raise RuntimeError('No compatible WAV guitar recordings found.')
    for chord in KEY_CHORDS.values():  # Check each of the available chord buttons.
        for pattern in PATTERNS:  # Show or check each available strumming pattern.
            if (chord, pattern) not in recordings:
                print(f'WARNING: Missing {chord}, pattern {pattern}')
    print(f'Loaded {len(recordings)} guitar recordings.')
    return recordings  # Give the loaded recordings back to the player.

class AudioEngine:  # Keep guitar audio playing smoothly while the webcam is being processed.

    def __init__(self, recordings):  # Set up AudioEngine before it starts working.
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)  # Set the sample rate, stereo output and playback buffer.
        pygame.mixer.init()  # Open the audio device for the guitar recordings.
        pygame.mixer.set_num_channels(6)  # Allow overlapping recordings during chord changes.
        self.clips = {}
        for key, pcm in recordings.items():  # Prepare each recording for the right chord and rhythm.
            sound = pygame.sndarray.make_sound(pcm)  # Create the sound that will play through the speaker.
            sound.set_volume(VOLUME)  # Use the chosen speaker volume for this recording.
            self.clips[key] = (pcm, sound)
        self.channels = [pygame.mixer.Channel(i) for i in range(6)]
        self.keep_alive = [None] * 6  # Keep sounds in memory while they are playing.
        self.channel_cursor = 0
        self.active_channel = None
        self.active_key = None  # Remember the selected chord, rhythm and playback state.
        self.clip_started_at = 0.0
        self.clip_offset_fraction = 0.0
        self.lock = threading.Lock()  # Protect values shared between background threads.
        self.requested = ('C', 0, False, False)  # Remember the selected chord, rhythm and playback state.
        self.playing = False
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()  # Start working in the background.

    def update(self, chord, pattern, moving, muted):  # Store the newest input and update the current state.
        with self.lock:  # Safely read or change values shared between threads.
            # Remember the selected chord, rhythm and playback state.
            self.requested = (chord, pattern, moving, muted)

    def is_playing(self):  # Report whether a guitar recording is still playing.
        with self.lock:  # Safely read or change values shared between threads.
            return self.playing

    def _current_progress(self, now):  # Check how far the current guitar phrase has played.
        if self.active_key is None:
            return 0.0
        total_seconds = len(self.clips[self.active_key][0]) / SAMPLE_RATE
        # Work out how far through the recording we are.
        progress = self.clip_offset_fraction + (now - self.clip_started_at) / max(0.001, total_seconds)
        return min(1.0, progress)

    # Start the chosen recording and fade out the previous one.
    def _start_clip(self, key, progress=0.0, fade_ms=25):
        if key not in self.clips:
            return  # Finish this step and go back to the caller.
        pcm, full_sound = self.clips[key]
        if progress > 0.88:  # Restart near the end of the phrase instead of playing a tiny leftover section.
            progress = 0.0  # Work out how far through the recording we are.
        if progress > 0.0:  # Continue from the same point when changing a chord mid-phrase.
            offset = min(int(progress * len(pcm)), len(pcm) - 1)
            section = np.ascontiguousarray(pcm[offset:])
            # Create the sound that will play through the speaker.
            sound = pygame.sndarray.make_sound(section)
            sound.set_volume(VOLUME)  # Use the chosen speaker volume for this recording.
        else:
            sound = full_sound  # Create the sound that will play through the speaker.
            progress = 0.0  # Work out how far through the recording we are.
        previous = self.active_channel  # Remember the sound that may need fading out.
        index = self.channel_cursor
        self.channel_cursor = (self.channel_cursor + 1) % len(self.channels)
        channel = self.channels[index]  # Use one available audio channel for this recording.
        channel.stop()
        self.keep_alive[index] = sound
        channel.play(sound, loops=0, fade_ms=fade_ms)  # Play one full recording without looping it internally.
        if previous is not None and previous != channel and previous.get_busy():
            previous.fadeout(CROSSFADE_MS)  # Fade out the previous chord for a smoother change.
        self.active_channel = channel
        self.active_key = key  # Remember the selected chord, rhythm and playback state.
        self.clip_started_at = time.monotonic()
        self.clip_offset_fraction = progress
        print(f'Playing {key[0]} | {PATTERNS[key[1]]}')

    def _worker(self):  # Finish the active recording even after the hand becomes still.
        while self.running:  # Keep the background work going while EYCS is open.
            with self.lock:  # Safely read or change values shared between threads.
                chord, pattern, moving, muted = self.requested
            if pattern in PATTERNS:
                key = (chord, pattern)  # Remember the selected chord, rhythm and playback state.
            else:
                key = None  # Remember the selected chord, rhythm and playback state.
            now = time.monotonic()  # Use a precise clock to measure response times.
            busy = self.active_channel is not None and self.active_channel.get_busy()
            if muted:  # Stop playback while mute is enabled.
                if busy:
                    self.active_channel.fadeout(80)  # Fade out sound when mute is switched on.
                self.active_channel = None
                self.active_key = None  # Remember the selected chord, rhythm and playback state.
                busy = False
            elif busy:  # Do not interrupt the current phrase just because the hand stops.
                if moving and key in self.clips and (key != self.active_key):
                    same_pattern = self.active_key is not None and self.active_key[1] == key[1]
                    if same_pattern:
                        position = self._current_progress(now)
                    else:
                        position = 0.0
                    self._start_clip(key, position, CROSSFADE_MS)
            else:
                self.active_channel = None
                self.active_key = None  # Remember the selected chord, rhythm and playback state.
                if moving and key in self.clips:  # Start the next complete phrase only while the hand is moving.
                    self._start_clip(key, 0.0, 25)
            with self.lock:  # Safely read or change values shared between threads.
                self.playing = self.active_channel is not None and self.active_channel.get_busy()
            time.sleep(0.008)

    def close(self):  # Close this resource cleanly when EYCS exits.
        self.running = False  # Stop the sound thread before closing Pygame.
        self.thread.join(timeout=2)  # Give the audio thread time to finish.
        for channel in self.channels:  # Release all audio channels when the program closes.
            channel.stop()
        pygame.mixer.quit()  # Close the speaker output on exit.

def joint_angle(a, b, c):  # Measure how straight one finger joint is.
    v1 = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    v2 = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    denominator = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denominator < 1e-09:  # Avoid division by zero when landmarks overlap.
        return 0.0
    cosine = np.clip(np.dot(v1, v2) / denominator, -1, 1)
    return math.degrees(math.acos(cosine))  # Return the angle of this finger joint.

def recognize_gesture(points):  # Use the four fingers (not the thumb) to choose a strumming pattern.
    # Use hand landmark positions to read the gesture.
    joints = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    # Check which of the four fingers are straight.
    extended = tuple((joint_angle(points[a], points[b], points[c]) > 155 and joint_angle(points[b], points[c], points[d]) > 145 for a, b, c, d in joints))
    # Connect each valid finger shape to a rhythm.
    gesture_map = {(True, False, False, False): 1, (True, True, False, False): 2, (True, True, True, False): 3, (True, True, True, True): 4}
    return gesture_map.get(extended, 0)  # Give back the recognised finger pattern.

class GestureFilter:  # Avoid changing the rhythm because of one mistaken camera frame.

    def __init__(self):  # Set up GestureFilter before it starts working.
        self.buffer = deque(maxlen=5)
        self.selected = 0
        self.last_valid = 0.0

    def update(self, detected, now, hand_visible):  # Store the newest input and update the current state.
        if hand_visible:  # Use the detected hand to read fingers and movement.
            self.buffer.append(detected)
            if detected in PATTERNS:
                self.last_valid = now
                if self.buffer.count(detected) >= 3:  # Accept a gesture only after enough matching frames.
                    self.selected = detected
            elif now - self.last_valid > 0.26:
                self.selected = 0
                self.buffer.clear()  # Clear old readings before the next attempt.
        elif now - self.last_valid > 0.3:
            self.selected = 0
            self.buffer.clear()  # Clear old readings before the next attempt.
        return self.selected  # Give back the recognised finger pattern.

class MotionPredictor:  # Decide when a hand has really started or stopped moving.

    def __init__(self):  # Set up MotionPredictor before it starts working.
        self.position = None
        self.position_history = deque(maxlen=8)
        self.velocity = np.zeros(2, dtype=np.float64)
        self.last_update = None
        self.last_seen = None
        self.score = 0.0
        self.speed = 0.0
        self.moving = False  # Track whether the hand is currently moving.
        self.high_frames = 0
        self.still_since = None
        self.start_speed = START_SPEED

    def reset(self):  # Clear old tracking data before measuring movement again.
        self.position = None
        self.position_history.clear()  # Clear old readings before the next attempt.
        self.velocity[:] = 0.0
        self.last_update = None
        self.score = 0.0
        self.speed = 0.0
        self.moving = False  # Track whether the hand is currently moving.
        self.high_frames = 0
        self.still_since = None

    def update(self, landmarks, now, shape):  # Store the newest input and update the current state.
        height, width = shape[:2]
        aspect = width / float(height)  # Adjust the hand measurements for the camera image size.
        # Use hand landmark positions to read the gesture.
        points = np.array([[landmark.x * aspect, landmark.y] for landmark in landmarks])
        # Follow the centre of the hand instead of its fingertips.
        center = 0.55 * points[0] + 0.45 * points[[5, 9, 13, 17]].mean(axis=0)
        # Adjust the hand measurements for the camera image size.
        hand_width = max(np.linalg.norm(points[5] - points[17]), 0.055)
        self.last_seen = now
        if self.position is None:
            self.position = center
            self.last_update = now
            self.speed = 0.0
            return (False, 0.0)
        dt = now - self.last_update  # Measure the time since the previous tracking update.
        if dt <= 0:  # Ignore invalid or repeated camera timestamps.
            return (self.moving, self.speed)  # Report whether the hand is moving and how fast.
        if dt > 0.25:  # Reset tracking after a camera pause to avoid false movement.
            self.reset()
            self.position = center
            self.last_update = now
            return (False, 0.0)
        self.last_update = now
        dt = max(0.012, dt)  # Measure the time since the previous tracking update.
        predicted = self.position + self.velocity * dt
        residual = center - predicted
        self.position = predicted + 0.68 * residual
        self.velocity += 0.17 / dt * residual
        self.position_history.append((now, self.position.copy()))
        while len(self.position_history) > 2 and now - self.position_history[0][0] > 0.1:
            self.position_history.popleft()
        reference_time, reference_position = self.position_history[0]
        elapsed = now - reference_time  # Calculate the time between hand positions.
        if elapsed >= 0.045:  # Wait for enough movement history to estimate speed.
            # Calculate how quickly the hand moved.
            instantaneous = float(np.linalg.norm(self.position - reference_position)) / hand_width / elapsed
        else:
            instantaneous = 0.0  # Calculate how quickly the hand moved.
        self.score = 0.62 * instantaneous + 0.38 * self.score
        self.speed = self.score
        if not self.moving:
            if self.score >= self.start_speed:  # Detect the start of deliberate hand movement.
                self.high_frames += 1
                if self.high_frames >= START_CONFIRM_FRAMES:  # Make sure a usable camera frame is available.
                    self.moving = True  # Track whether the hand is currently moving.
                    self.still_since = None
            else:
                self.high_frames = 0
        elif self.score <= STOP_SPEED:
            if self.still_since is None:  # Start measuring how long the hand stays still.
                self.still_since = now
            elif now - self.still_since >= STOP_CONFIRM_SECONDS:
                self.moving = False  # Track whether the hand is currently moving.
                self.high_frames = 0
        else:
            self.still_since = None
        return (self.moving, self.speed)  # Report whether the hand is moving and how fast.

    def missing(self, now):  # Handle a hand that briefly disappears from the camera.
        if self.last_seen is None or now - self.last_seen > HAND_MISSING_GRACE:
            self.reset()
        return (self.moving, self.speed)  # Report whether the hand is moving and how fast.

# Draw the live camera, chord buttons and movement feedback.
def draw_ui(frame, chord, pattern, observed, hand_visible, moving, playing, muted, speed, start_threshold):
    video = cv2.resize(frame, (VIDEO_WIDTH, VIDEO_HEIGHT))
    # Make a screen for the camera and controls.
    canvas = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH + SIDEBAR_WIDTH, 3), dtype=np.uint8)
    canvas[:, :VIDEO_WIDTH] = video
    canvas[:, VIDEO_WIDTH:] = (35, 27, 22)
    sx = VIDEO_WIDTH + 18

    # Write a short piece of text on the application window.
    def label(message, x, y, size=0.57, color=(245, 245, 245), thickness=1):
        cv2.putText(canvas, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)
    cv2.rectangle(canvas, (12, 12), (235, 48), (15, 45, 27), -1)
    cv2.circle(canvas, (31, 30), 8, (75, 230, 75), -1)
    label('LIVE CAMERA', 51, 37, 0.72, thickness=2)
    if hand_visible:  # Use the detected hand to read fingers and movement.
        camera_text = f'Detected: {observed} finger gesture'
    else:
        camera_text = 'Show your hand to camera'
    cv2.rectangle(canvas, (12, VIDEO_HEIGHT - 48), (385, VIDEO_HEIGHT - 10), (20, 25, 31), -1)
    label(camera_text, 22, VIDEO_HEIGHT - 23, 0.54)
    cv2.rectangle(canvas, (12, VIDEO_HEIGHT - 90), (385, VIDEO_HEIGHT - 52), (20, 25, 31), -1)
    if moving:
        motion_text = 'HAND MOVING - READY TO PLAY'
        motion_color = (95, 245, 125)
    else:
        motion_text = 'HAND STILL - NO NEW TRIGGER'
        motion_color = (85, 170, 255)
    label(motion_text, 22, VIDEO_HEIGHT - 66, 0.52, motion_color, 2)
    label('EYCS | REAL GUITAR', sx, 32, 0.71, (135, 235, 255), 2)
    label(f'Chord: {chord}', sx, 76, 0.9, (60, 230, 255), 2)
    label(f"Finger gesture: {(observed if hand_visible else '-')}", sx, 109)
    if muted:  # Stop playback while mute is enabled.
        status = 'MUTED'
        status_color = (100, 170, 255)
    elif playing and moving:
        status = 'PLAYING | HAND MOVING'
        status_color = (110, 250, 140)
    elif playing:
        status = 'FINISHING FULL RECORDING'
        status_color = (110, 250, 140)
    elif pattern:
        status = 'READY - MOVE YOUR HAND'
        status_color = (110, 200, 255)
    else:
        status = 'NO GESTURE SELECTED'
        status_color = (110, 200, 255)
    label(status, sx, 139, 0.55, status_color, 2)
    label('FINGER  ->  RECORDED PATTERN', sx, 169, 0.51, (205, 205, 220))
    for index, sequence in PATTERNS.items():  # Show or check each available strumming pattern.
        if pattern == index:
            color = (110, 250, 145)
            thickness = 2
        else:
            color = (238, 238, 238)
            thickness = 1
        text = f"{index} finger{('s' if index > 1 else ' ')}    {sequence}"
        label(text, sx + 4, 196 + (index - 1) * 24, 0.53, color, thickness)
    label('SELECT A CHORD', sx, 286, 0.62, (135, 235, 255), 2)
    buttons = []  # Keep the available chord controls ready to use.
    for i, (keyboard, name) in enumerate(KEY_CHORDS.items()):  # Check each of the available chord buttons.
        row, col = divmod(i, 2)
        x1 = sx + col * 172
        y1 = 301 + row * 49
        x2 = x1 + 155
        y2 = y1 + 41
        if name == chord:
            button_color = (60, 137, 80)
        else:
            button_color = (73, 69, 64)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), button_color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (105, 120, 110), 1)
        label(f'{chr(keyboard)}  -  {name}', x1 + 15, y1 + 28, 0.65, thickness=2)
        buttons.append((x1, y1, x2, y2, name))
    label(f'Motion: {speed:.2f}  Trigger: {start_threshold:.2f}', sx + 4, 548, 0.47, (150, 210, 240))
    label('Q quit | SPACE mute | [ ] sensitivity', sx + 4, 573, 0.42, (215, 215, 215))
    return (canvas, buttons)  # Show the finished screen and interactive chord buttons.

def open_camera():  # Open a webcam using an available Windows camera backend.
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:  # Try the available ways of opening the webcam.
        cap = cv2.VideoCapture(CAMERA_NUMBER, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(8):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:  # Make sure a usable camera frame is available.
                print('Camera ready:', frame.shape[1], 'x', frame.shape[0])
                return cap
            time.sleep(0.04)
        cap.release()
    raise RuntimeError('No working camera found. Check Windows camera permissions.')

def main():  # Bring the camera, hand tracker, buttons and speaker together.
    recordings = load_recordings(SOUNDS_FOLDER)
    player = AudioEngine(recordings)
    cam = None
    hands = None
    try:
        mp_hands = mp.solutions.hands
        drawing = mp.solutions.drawing_utils
        hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=0, min_detection_confidence=0.6, min_tracking_confidence=0.55)
        cam = open_camera()
        chord = 'C'
        muted = False  # Start with the guitar audio switched on.
        gestures = GestureFilter()
        motion = MotionPredictor()
        buttons = []  # Keep the available chord controls ready to use.

        # Let the player click a chord instead of using the keyboard.
        def mouse_handler(event, x, y, flags, userdata):
            nonlocal chord
            if event == cv2.EVENT_LBUTTONDOWN:  # Only change chords when the player clicks.
                for x1, y1, x2, y2, name in buttons:  # Check each of the available chord buttons.
                    if x1 <= x <= x2 and y1 <= y <= y2:  # Select the chord whose screen button was clicked.
                        chord = name
                        break
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)  # Open a window for the EYCS interface.
        cv2.setMouseCallback(WINDOW_TITLE, mouse_handler)  # Allow the player to choose chords by clicking.
        try:
            cv2.moveWindow(WINDOW_TITLE, 40, 40)
        except cv2.error:
            pass
        print('EYCS - EVEN YOU CAN STRUM')
        print('Move your hand to START a recording.')
        print('Stopping your hand will NOT interrupt the recording.')
        print('Keep moving to repeat patterns.')
        print('1 finger = DDUUDD')
        print('2 fingers = DDUDU')
        print('3 fingers = DUUDUUDDU')
        print('4 fingers = DDDD')
        print('Q = Quit | SPACE = Mute')
        bad_frames = 0
        while True:  # Keep checking the camera and controls until the user quits.
            ok, frame = cam.read()
            if not ok or frame is None or frame.size == 0:  # Make sure a usable camera frame is available.
                bad_frames += 1
                if bad_frames > 20:  # Make sure a usable camera frame is available.
                    print('Camera stopped sending frames.')
                    break
                time.sleep(0.02)
                continue
            bad_frames = 0
            frame = cv2.flip(frame, 1)  # Keep the latest image from the camera.
            # Reduce the frame size to make hand tracking faster.
            small = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
            # Convert the camera image into the colours MediaPipe expects.
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            found = hands.process(rgb)  # Save the hand-tracking result for this frame.
            now = time.monotonic()  # Use a precise clock to measure response times.
            hand_visible = bool(found.multi_hand_landmarks)  # Check whether the camera can see a hand.
            observed = 0  # Start with no recognised finger gesture.
            if hand_visible:  # Use the detected hand to read fingers and movement.
                hand = found.multi_hand_landmarks[0]
                observed = recognize_gesture(hand.landmark)  # Start with no recognised finger gesture.
                is_moving, speed = motion.update(hand.landmark, now, frame.shape)
                # Draw the detected finger joints on the camera image.
                drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            else:
                is_moving, speed = motion.missing(now)
            pattern = gestures.update(observed, now, hand_visible)
            player.update(chord, pattern, is_moving and hand_visible, muted)
            display, buttons = draw_ui(frame, chord, pattern, observed, hand_visible, is_moving, player.is_playing(), muted, speed, motion.start_speed)
            cv2.imshow(WINDOW_TITLE, display)  # Display the updated camera and chord controls.
            key = cv2.waitKey(1) & 255  # Remember the selected chord, rhythm and playback state.
            if key in (ord('q'), ord('Q'), 27):  # Handle the keyboard shortcut the player pressed.
                break
            elif key == ord(' '):
                muted = not muted  # Start with the guitar audio switched on.
            elif key in KEY_CHORDS:
                chord = KEY_CHORDS[key]
            elif key == ord('['):
                motion.start_speed = max(0.2, motion.start_speed - 0.05)
            elif key == ord(']'):
                motion.start_speed = min(1.3, motion.start_speed + 0.05)
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if cam is not None:
            cam.release()
        if hands is not None:
            hands.close()
        cv2.destroyAllWindows()
        player.close()
        print('EYCS closed successfully.')
if __name__ == '__main__':
    main()
