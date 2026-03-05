"""
sensor.py — Pose detection and rep counting for all 10 workouts.

State machine rule (applied everywhere):
  After EVERY state transition, reset that direction's debounce counter.
  This prevents both counters being >= DEBOUNCE simultaneously in the
  transition zone, which was causing rep counts to jump by many at once.
"""
import cv2
import mediapipe as mp
import numpy as np
import time
import os
import threading
import urllib.request

from ears import speak, take

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading pose landmarker model (~3 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model ready.")

# ---------------------------------------------------------------------------
# MediaPipe
# ---------------------------------------------------------------------------
BaseOptions           = mp.tasks.BaseOptions
PoseLandmarker        = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

_L = {
    'LEFT_SHOULDER': 11, 'RIGHT_SHOULDER': 12,
    'LEFT_ELBOW':    13, 'RIGHT_ELBOW':    14,
    'LEFT_WRIST':    15, 'RIGHT_WRIST':    16,
    'LEFT_HIP':      23, 'RIGHT_HIP':      24,
    'LEFT_KNEE':     25, 'RIGHT_KNEE':     26,
    'LEFT_ANKLE':    27, 'RIGHT_ANKLE':    28,
}

_CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),
    (25,27),(26,28),
]

DB = 4   # debounce: consecutive frames needed to confirm a state

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def calculate_angle(a, b, c):
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc  = a - b, c - b
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm < 1e-7:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / norm, -1.0, 1.0))))


def _xyz(world_lm, name):
    lm = world_lm[_L[name]]
    return [lm.x, lm.y, lm.z]


def _vis(lm_list, names, thr=0.4):
    return all(lm_list[_L[n]].visibility > thr for n in names)


# BGR palette to match the warm studio theme in main.py
_C = {
    'cream':   (242, 247, 250),   # #FAF7F2
    'camel':   (106, 149, 181),   # #B5956A
    'camel_l': (160, 191, 212),   # #D4BFA0
    'panel':   ( 40,  50,  61),   # #3D3228 espresso (dark bg for overlays)
    'mocha':   ( 80, 101, 122),   # #7A6550
    'pale':    (112, 144, 168),   # #A89070
    'bone':    (195, 205, 210),   # soft warm white for skeleton lines
}


def _alpha_rect(image, x1, y1, x2, y2, color, alpha):
    """Draw a semi-transparent filled rectangle."""
    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)


def _draw_pose(image, landmarks):
    h, w = image.shape[:2]
    for s, e in _CONNECTIONS:
        if s < len(landmarks) and e < len(landmarks):
            cv2.line(image,
                     (int(landmarks[s].x * w), int(landmarks[s].y * h)),
                     (int(landmarks[e].x * w), int(landmarks[e].y * h)),
                     _C['bone'], 2)
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx, cy), 5, _C['camel'],   -1)
        cv2.circle(image, (cx, cy), 5, _C['camel_l'],  1)


def _warm_grade(image):
    """Apply a subtle warm colour grade to the video frame in-place."""
    img = image.astype(np.int16)
    img[:, :, 2] = np.clip(img[:, :, 2] + 12, 0, 255)   # +red
    img[:, :, 1] = np.clip(img[:, :, 1] +  4, 0, 255)   # +green (warmth)
    img[:, :, 0] = np.clip(img[:, :, 0] -  8, 0, 255)   # -blue
    image[:] = img.astype(np.uint8)


def _draw_hud(image, counter, stage, target, feedback, label="REPS"):
    h, w = image.shape[:2]
    HEADER_H = 72
    BAR_H    = 18

    # ── Full-width top header bar ─────────────────────────────────────────
    _alpha_rect(image, 0, 0, w, HEADER_H, _C['panel'], 0.78)
    cv2.line(image, (0, 0),         (w, 0),         _C['camel'], 3)  # top accent
    cv2.line(image, (0, HEADER_H),  (w, HEADER_H),  _C['mocha'], 1)  # bottom edge

    # Workout label (top-left, small)
    cv2.putText(image, label.lower(), (18, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, _C['pale'], 1, cv2.LINE_AA)

    # Stage (bottom-left of header, medium)
    cv2.putText(image, (stage or '-').lower(), (18, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, _C['cream'], 2, cv2.LINE_AA)

    # Vertical divider in header
    cv2.line(image, (w // 2, 10), (w // 2, HEADER_H - 10), _C['mocha'], 1)

    # Target fraction (centre-right, small) if target set
    if target:
        frac = f"/ {target}"
        cv2.putText(image, frac, (w // 2 + 14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, _C['pale'], 1, cv2.LINE_AA)

    # Rep counter (large, right side)
    rep_txt = str(counter)
    (rw, _), _ = cv2.getTextSize(rep_txt, cv2.FONT_HERSHEY_SIMPLEX, 2.4, 3)
    rx = w - rw - 22
    cv2.putText(image, rep_txt, (rx, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 2.4, _C['cream'], 3, cv2.LINE_AA)
    # Camel underline accent on counter
    cv2.line(image, (rx, 67), (rx + rw, 67), _C['camel'], 2)

    # ── Progress bar at bottom ────────────────────────────────────────────
    if target:
        pct = min(counter / target, 1.0)
        _alpha_rect(image, 0, h - BAR_H, w, h, _C['panel'], 0.82)
        fill_w = int(w * pct)
        cv2.rectangle(image, (0, h - BAR_H), (fill_w, h),
                      _C['camel_l'] if pct >= 1.0 else _C['camel'], -1)
        pct_txt = f"{int(pct * 100)}%"
        (tw, _), _ = cv2.getTextSize(pct_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(image, pct_txt, (w // 2 - tw // 2, h - BAR_H - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _C['camel_l'], 1, cv2.LINE_AA)

    # ── Feedback strip (above progress bar) ──────────────────────────────
    if feedback:
        fb_y2 = h - BAR_H if target else h
        fb_y1 = fb_y2 - 44
        _alpha_rect(image, 0, fb_y1, w, fb_y2, _C['panel'], 0.80)
        cv2.rectangle(image, (0, fb_y1), (3, fb_y2), _C['camel'], -1)  # left accent bar
        cv2.putText(image, feedback, (14, fb_y2 - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, _C['cream'], 1, cv2.LINE_AA)

    # ── Hint (very subtle, bottom-left above feedback) ────────────────────
    hint_y2 = (h - BAR_H - (44 if feedback else 0)) if target else (h - (44 if feedback else 0))
    hint_y1 = hint_y2 - 24
    _alpha_rect(image, 0, hint_y1, 220, hint_y2, _C['panel'], 0.48)
    cv2.putText(image, 'q = quit  |  say "stop"', (8, hint_y2 - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, _C['pale'], 1, cv2.LINE_AA)


def _voice_stopper(stop_event):
    STOP_WORDS = {'quit', 'stop', 'done', 'finish', 'end'}
    def _run():
        while not stop_event.is_set():
            q = take(duration=2)
            if any(w in q for w in STOP_WORDS):
                speak("Stopping workout.", urgent=True)
                stop_event.set()
    threading.Thread(target=_run, daemon=True).start()


def _milestone(counter, target):
    if not target:
        return
    remaining = target - counter
    if remaining == 0:
        speak("Target reached! Great work!", urgent=True)
    elif remaining in (5, 3, 1):
        speak(f"{remaining} more!", urgent=True)


def _make_options():
    _ensure_model()
    return PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO)


def _webcam_loop(landmarker, cap, stop_event, frame_fn, title, target):
    """Run webcam loop, call frame_fn each frame. Returns final counter."""
    counter = 0
    while cap.isOpened() and not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts     = int(time.time() * 1000)
        result = landmarker.detect_for_video(mp_img, ts)
        image  = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        _warm_grade(image)

        counter = frame_fn(result, image, time.time(), target)

        if target and counter >= target:
            h, w = image.shape[:2]
            # Warm full-frame fade
            _alpha_rect(image, 0, 0, w, h, _C['panel'], 0.55)
            text = "session complete"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 2)
            tx, ty = w // 2 - tw // 2, h // 2 + th // 2
            cv2.putText(image, text, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, _C['cream'], 2, cv2.LINE_AA)
            cv2.line(image, (tx, ty + 10), (tx + tw, ty + 10), _C['camel'], 2)
            cv2.imshow(title, image)
            cv2.waitKey(2000)
            break

        cv2.imshow(title, image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    return counter


def _angle_label(image, landmarks, name, angle):
    h, w = image.shape[:2]
    lmk = landmarks[_L[name]]
    x = int(lmk.x * w) + 10
    y = int(lmk.y * h)
    text = f"{angle:.0f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    _alpha_rect(image, x - 3, y - th - 3, x + tw + 4, y + 4, _C['panel'], 0.60)
    cv2.putText(image, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, _C['camel_l'], 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Squat
# ---------------------------------------------------------------------------
def squat(target_reps=None):
    speak("Squats. Feet shoulder-width apart. Squat until your thighs are roughly parallel to the floor.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_HIP','LEFT_KNEE','LEFT_ANKLE','RIGHT_HIP','RIGHT_KNEE','RIGHT_ANKLE']
    STAND, DEPTH, START = 150, 95, 130

    s = dict(stage=None, counter=0, c_up=0, c_down=0,
             attempted=False, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_up'] = s['c_down'] = 0
                raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_HIP'),  _xyz(wl,'LEFT_KNEE'),  _xyz(wl,'LEFT_ANKLE'))
            ar = calculate_angle(_xyz(wl,'RIGHT_HIP'), _xyz(wl,'RIGHT_KNEE'), _xyz(wl,'RIGHT_ANKLE'))
            avg = (al + ar) / 2
            print(f"[SQ] L={al:.0f} R={ar:.0f} avg={avg:.0f} stage={s['stage']} "
                  f"cu={s['c_up']} cd={s['c_down']} n={s['counter']}")

            if avg > STAND:
                s['c_up'] += 1; s['c_down'] = 0
            elif avg < DEPTH:
                s['c_down'] += 1; s['c_up'] = 0; s['attempted'] = True
            elif avg < START:
                s['attempted'] = True

            # Standing confirmed — reset counter to prevent re-trigger
            if s['c_up'] >= DB and s['stage'] != 'up':
                if s['stage'] == 'down':
                    s['fb'] = ''
                elif s['attempted'] and now - s['last_fb'] > 3.5:
                    s['fb'] = f"Go lower! ({avg:.0f} need <{DEPTH})"
                    speak("Go lower to complete the rep.", urgent=True)
                    s['last_fb'] = now
                s['stage'] = 'up'; s['attempted'] = False; s['c_up'] = 0

            # Deep squat confirmed
            if s['c_down'] >= DB and s['stage'] == 'up':
                s['stage'] = 'down'; s['counter'] += 1; s['fb'] = ''; s['c_down'] = 0
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            _angle_label(img, lm, 'LEFT_KNEE',  al)
            _angle_label(img, lm, 'RIGHT_KNEE', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'])
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Squats', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} squats.")
    return counter


# ---------------------------------------------------------------------------
# Left Bicep Curl
# ---------------------------------------------------------------------------
def leftbicep(target_reps=None):
    speak("Left bicep curls. Keep your upper arm still, curl up and lower slowly.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_SHOULDER','LEFT_ELBOW','LEFT_WRIST']
    EXTEND  = 150   # arm extended down:  angle > 150°  → stage 'down'
    CURL    = 85    # arm fully curled up: angle < 85°   → rep counts
    ATTEMPT = 115   # started curling but didn't finish

    s = dict(stage=None, counter=0, c_ext=0, c_curl=0,
             attempted=False, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_ext'] = s['c_curl'] = 0; raise ValueError
            angle = calculate_angle(_xyz(wl,'LEFT_SHOULDER'),
                                    _xyz(wl,'LEFT_ELBOW'),
                                    _xyz(wl,'LEFT_WRIST'))
            print(f"[L-CURL] angle={angle:.0f} stage={s['stage']} "
                  f"ce={s['c_ext']} cc={s['c_curl']} n={s['counter']}")

            if angle > EXTEND:
                s['c_ext'] += 1; s['c_curl'] = 0
            elif angle < CURL:
                s['c_curl'] += 1; s['c_ext'] = 0
            elif angle < ATTEMPT:
                s['attempted'] = True   # partial curl — user is trying

            if s['c_ext'] >= DB and s['stage'] != 'down':
                if s['attempted'] and now - s['last_fb'] > 3.5:
                    s['fb'] = f"Curl higher! ({angle:.0f}deg)"
                    speak("Curl higher!", urgent=True)
                    s['last_fb'] = now
                s['stage'] = 'down'; s['c_ext'] = 0; s['attempted'] = False

            if s['c_curl'] >= DB and s['stage'] == 'down':
                s['stage'] = 'up'; s['counter'] += 1
                s['fb'] = ''; s['c_curl'] = 0; s['attempted'] = False
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            _angle_label(img, lm, 'LEFT_ELBOW', angle)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'], "LEFT CURL")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Left Bicep Curl', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} left curls.")
    return counter


# ---------------------------------------------------------------------------
# Right Bicep Curl
# ---------------------------------------------------------------------------
def rightbicep(target_reps=None):
    speak("Right bicep curls. Keep your upper arm still.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['RIGHT_SHOULDER','RIGHT_ELBOW','RIGHT_WRIST']
    EXTEND  = 150
    CURL    = 85
    ATTEMPT = 115

    s = dict(stage=None, counter=0, c_ext=0, c_curl=0,
             attempted=False, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_ext'] = s['c_curl'] = 0; raise ValueError
            angle = calculate_angle(_xyz(wl,'RIGHT_SHOULDER'),
                                    _xyz(wl,'RIGHT_ELBOW'),
                                    _xyz(wl,'RIGHT_WRIST'))
            print(f"[R-CURL] angle={angle:.0f} stage={s['stage']} "
                  f"ce={s['c_ext']} cc={s['c_curl']} n={s['counter']}")

            if angle > EXTEND:
                s['c_ext'] += 1; s['c_curl'] = 0
            elif angle < CURL:
                s['c_curl'] += 1; s['c_ext'] = 0
            elif angle < ATTEMPT:
                s['attempted'] = True

            if s['c_ext'] >= DB and s['stage'] != 'down':
                if s['attempted'] and now - s['last_fb'] > 3.5:
                    s['fb'] = f"Curl higher! ({angle:.0f}deg)"
                    speak("Curl higher!", urgent=True)
                    s['last_fb'] = now
                s['stage'] = 'down'; s['c_ext'] = 0; s['attempted'] = False

            if s['c_curl'] >= DB and s['stage'] == 'down':
                s['stage'] = 'up'; s['counter'] += 1
                s['fb'] = ''; s['c_curl'] = 0; s['attempted'] = False
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            _angle_label(img, lm, 'RIGHT_ELBOW', angle)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'], "RIGHT CURL")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Right Bicep Curl', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} right curls.")
    return counter


# ---------------------------------------------------------------------------
# Full Bicep Curl (both arms)
# ---------------------------------------------------------------------------
def fullbicep(target_reps=None):
    speak("Full bicep curls. Both arms together.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_SHOULDER','LEFT_ELBOW','LEFT_WRIST',
              'RIGHT_SHOULDER','RIGHT_ELBOW','RIGHT_WRIST']
    EXTEND  = 150
    CURL    = 85
    ATTEMPT = 115

    s = dict(stage=None, counter=0, c_ext=0, c_curl=0,
             attempted=False, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_ext'] = s['c_curl'] = 0; raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_SHOULDER'),  _xyz(wl,'LEFT_ELBOW'),  _xyz(wl,'LEFT_WRIST'))
            ar = calculate_angle(_xyz(wl,'RIGHT_SHOULDER'), _xyz(wl,'RIGHT_ELBOW'), _xyz(wl,'RIGHT_WRIST'))
            print(f"[FULL-CURL] L={al:.0f} R={ar:.0f} stage={s['stage']} n={s['counter']}")

            # Both arms must hit threshold
            if al > EXTEND and ar > EXTEND:
                s['c_ext'] += 1; s['c_curl'] = 0
            elif al < CURL and ar < CURL:
                s['c_curl'] += 1; s['c_ext'] = 0
            elif al < ATTEMPT or ar < ATTEMPT:
                s['attempted'] = True   # at least one arm is mid-curl

            if s['c_ext'] >= DB and s['stage'] != 'down':
                if s['attempted'] and now - s['last_fb'] > 3.5:
                    s['fb'] = "Curl both arms higher!"
                    speak("Curl higher!", urgent=True)
                    s['last_fb'] = now
                s['stage'] = 'down'; s['c_ext'] = 0; s['attempted'] = False

            if s['c_curl'] >= DB and s['stage'] == 'down':
                s['stage'] = 'up'; s['counter'] += 1
                s['fb'] = ''; s['c_curl'] = 0; s['attempted'] = False
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            # Asymmetry feedback
            if abs(al - ar) > 30 and now - s['last_fb'] > 3.5:
                s['fb'] = "Keep both arms even!"
                speak("Move both arms together.", urgent=True)
                s['last_fb'] = now

            _angle_label(img, lm, 'LEFT_ELBOW',  al)
            _angle_label(img, lm, 'RIGHT_ELBOW', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'], "FULL CURL")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Full Bicep Curl', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} full curls.")
    return counter


# ---------------------------------------------------------------------------
# Push Up
# ---------------------------------------------------------------------------
def pushup(target_reps=None):
    speak("Push ups. Get into plank position facing sideways to the camera.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_SHOULDER','LEFT_ELBOW','LEFT_WRIST',
              'RIGHT_SHOULDER','RIGHT_ELBOW','RIGHT_WRIST']
    UP_A, DOWN_A = 160, 90

    s = dict(stage=None, counter=0, c_up=0, c_down=0, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_up'] = s['c_down'] = 0; raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_SHOULDER'),  _xyz(wl,'LEFT_ELBOW'),  _xyz(wl,'LEFT_WRIST'))
            ar = calculate_angle(_xyz(wl,'RIGHT_SHOULDER'), _xyz(wl,'RIGHT_ELBOW'), _xyz(wl,'RIGHT_WRIST'))
            avg = (al + ar) / 2
            print(f"[PUSH] L={al:.0f} R={ar:.0f} avg={avg:.0f} stage={s['stage']} n={s['counter']}")

            if avg > UP_A:
                s['c_up'] += 1; s['c_down'] = 0
            elif avg < DOWN_A:
                s['c_down'] += 1; s['c_up'] = 0

            if s['c_up'] >= DB and s['stage'] != 'up':
                if s['stage'] == 'down':
                    s['counter'] += 1; s['fb'] = ''
                    speak(str(s['counter']), urgent=True)
                    _milestone(s['counter'], tgt)
                s['stage'] = 'up'; s['c_up'] = 0

            if s['c_down'] >= DB and s['stage'] == 'up':
                s['stage'] = 'down'; s['c_down'] = 0

            # Hip sag: hip y should be between shoulder y and ankle y
            sh_y = (wl[_L['LEFT_SHOULDER']].y + wl[_L['RIGHT_SHOULDER']].y) / 2
            hi_y = (wl[_L['LEFT_HIP']].y      + wl[_L['RIGHT_HIP']].y)      / 2
            an_y = (wl[_L['LEFT_ANKLE']].y     + wl[_L['RIGHT_ANKLE']].y)    / 2
            if hi_y - (sh_y + an_y) / 2 > 0.07 and now - s['last_fb'] > 3.5:
                s['fb'] = "Hips sagging! Core tight."
                speak("Tighten your core.", urgent=True)
                s['last_fb'] = now

            _angle_label(img, lm, 'LEFT_ELBOW',  al)
            _angle_label(img, lm, 'RIGHT_ELBOW', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'], "PUSH UPS")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Push Ups', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} push ups.")
    return counter


# ---------------------------------------------------------------------------
# Lunge
# ---------------------------------------------------------------------------
def lunge(target_reps=None):
    speak("Lunges. Step forward and lower your back knee toward the floor.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_HIP','LEFT_KNEE','LEFT_ANKLE','RIGHT_HIP','RIGHT_KNEE','RIGHT_ANKLE']
    UP_A, DOWN_A = 160, 100

    s = dict(stage=None, counter=0, c_up=0, c_down=0, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_up'] = s['c_down'] = 0; raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_HIP'),  _xyz(wl,'LEFT_KNEE'),  _xyz(wl,'LEFT_ANKLE'))
            ar = calculate_angle(_xyz(wl,'RIGHT_HIP'), _xyz(wl,'RIGHT_KNEE'), _xyz(wl,'RIGHT_ANKLE'))
            front = min(al, ar)  # front (bent) knee has smaller angle
            print(f"[LUNGE] L={al:.0f} R={ar:.0f} front={front:.0f} stage={s['stage']} n={s['counter']}")

            if front > UP_A:
                s['c_up'] += 1; s['c_down'] = 0
            elif front < DOWN_A:
                s['c_down'] += 1; s['c_up'] = 0

            if s['c_up'] >= DB and s['stage'] != 'up':
                if s['stage'] == 'down':
                    s['counter'] += 1; s['fb'] = ''
                    speak(str(s['counter']), urgent=True)
                    _milestone(s['counter'], tgt)
                s['stage'] = 'up'; s['c_up'] = 0

            if s['c_down'] >= DB and s['stage'] == 'up':
                s['stage'] = 'down'; s['c_down'] = 0

            _angle_label(img, lm, 'LEFT_KNEE',  al)
            _angle_label(img, lm, 'RIGHT_KNEE', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'], "LUNGES")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Lunges', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} lunges.")
    return counter


# ---------------------------------------------------------------------------
# Ab Crunch
# ---------------------------------------------------------------------------
def abcrunch(target_reps=None):
    speak("Ab crunches. Lie on your back, feet up. Crunch up toward your knees.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_SHOULDER','LEFT_HIP','LEFT_KNEE','RIGHT_SHOULDER','RIGHT_HIP','RIGHT_KNEE']
    FLAT_A, CRUNCH_A = 145, 80   # torso-hip-knee angle

    s = dict(stage=None, counter=0, c_flat=0, c_crunch=0, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_flat'] = s['c_crunch'] = 0; raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_SHOULDER'),  _xyz(wl,'LEFT_HIP'),  _xyz(wl,'LEFT_KNEE'))
            ar = calculate_angle(_xyz(wl,'RIGHT_SHOULDER'), _xyz(wl,'RIGHT_HIP'), _xyz(wl,'RIGHT_KNEE'))
            avg = (al + ar) / 2
            print(f"[CRUNCH] L={al:.0f} R={ar:.0f} avg={avg:.0f} stage={s['stage']} n={s['counter']}")

            if avg > FLAT_A:
                s['c_flat'] += 1; s['c_crunch'] = 0
            elif avg < CRUNCH_A:
                s['c_crunch'] += 1; s['c_flat'] = 0

            if s['c_flat'] >= DB and s['stage'] != 'flat':
                s['stage'] = 'flat'; s['c_flat'] = 0
            if s['c_crunch'] >= DB and s['stage'] == 'flat':
                s['stage'] = 'crunch'; s['counter'] += 1; s['fb'] = ''; s['c_crunch'] = 0
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            _angle_label(img, lm, 'LEFT_HIP',  al)
            _angle_label(img, lm, 'RIGHT_HIP', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'], "CRUNCHES")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Ab Crunches', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} crunches.")
    return counter


# ---------------------------------------------------------------------------
# Jumping Jacks
# ---------------------------------------------------------------------------
def jumpingjacks(target_reps=None):
    speak("Jumping jacks. Arms up and legs out, then back together.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_SHOULDER','LEFT_ELBOW','RIGHT_SHOULDER','RIGHT_ELBOW',
              'LEFT_HIP','RIGHT_HIP']
    IN_A, OUT_A = 35, 65   # hip-shoulder-elbow abduction angle

    s = dict(stage=None, counter=0, c_in=0, c_out=0, fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_in'] = s['c_out'] = 0; raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_HIP'),  _xyz(wl,'LEFT_SHOULDER'),  _xyz(wl,'LEFT_ELBOW'))
            ar = calculate_angle(_xyz(wl,'RIGHT_HIP'), _xyz(wl,'RIGHT_SHOULDER'), _xyz(wl,'RIGHT_ELBOW'))
            avg = (al + ar) / 2
            print(f"[JJ] L={al:.0f} R={ar:.0f} avg={avg:.0f} stage={s['stage']} n={s['counter']}")

            if avg <= IN_A:
                s['c_in'] += 1; s['c_out'] = 0
            elif avg >= OUT_A:
                s['c_out'] += 1; s['c_in'] = 0

            if s['c_in'] >= DB and s['stage'] != 'in':
                if s['stage'] == 'out':
                    s['counter'] += 1; s['fb'] = ''
                    speak(str(s['counter']), urgent=True)
                    _milestone(s['counter'], tgt)
                s['stage'] = 'in'; s['c_in'] = 0

            if s['c_out'] >= DB and s['stage'] == 'in':
                s['stage'] = 'out'; s['c_out'] = 0

            _angle_label(img, lm, 'LEFT_SHOULDER',  al)
            _angle_label(img, lm, 'RIGHT_SHOULDER', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], s['stage'], tgt, s['fb'], "JUMPING JACKS")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Jumping Jacks', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} jumping jacks.")
    return counter


# ---------------------------------------------------------------------------
# High Knees
# ---------------------------------------------------------------------------
def highknees(target_reps=None):
    speak("High knees. Drive each knee up to hip height alternately.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_SHOULDER','LEFT_HIP','LEFT_KNEE','RIGHT_SHOULDER','RIGHT_HIP','RIGHT_KNEE']
    KNEE_UP = 90   # hip-knee angle below this = knee raised

    s = dict(counter=0, last_leg=None,
             c_l=0, c_r=0, l_up=False, r_up=False,
             fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_l'] = s['c_r'] = 0; raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_SHOULDER'),  _xyz(wl,'LEFT_HIP'),  _xyz(wl,'LEFT_KNEE'))
            ar = calculate_angle(_xyz(wl,'RIGHT_SHOULDER'), _xyz(wl,'RIGHT_HIP'), _xyz(wl,'RIGHT_KNEE'))
            print(f"[HK] L={al:.0f} R={ar:.0f} last={s['last_leg']} n={s['counter']}")

            if al < KNEE_UP:
                s['c_l'] += 1
            else:
                s['c_l'] = 0; s['l_up'] = False

            if ar < KNEE_UP:
                s['c_r'] += 1
            else:
                s['c_r'] = 0; s['r_up'] = False

            if s['c_l'] >= DB and not s['l_up']:
                s['l_up'] = True; s['c_l'] = 0
                s['counter'] += 1
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            if s['c_r'] >= DB and not s['r_up']:
                s['r_up'] = True; s['c_r'] = 0
                s['counter'] += 1
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            _angle_label(img, lm, 'LEFT_KNEE',  al)
            _angle_label(img, lm, 'RIGHT_KNEE', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], None, tgt, s['fb'], "HIGH KNEES")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'High Knees', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} high knees.")
    return counter


# ---------------------------------------------------------------------------
# Mountain Climbers
# ---------------------------------------------------------------------------
def mountainclimb(target_reps=None):
    speak("Mountain climbers. Get in plank position, drive each knee to your chest alternately.")
    opts = _make_options()
    stop = threading.Event()
    _voice_stopper(stop)
    cap = cv2.VideoCapture(0)

    JOINTS = ['LEFT_HIP','LEFT_KNEE','LEFT_ANKLE','RIGHT_HIP','RIGHT_KNEE','RIGHT_ANKLE']
    DRIVE, EXTEND = 100, 150

    s = dict(counter=0,
             c_ld=0, c_le=0, l_driven=False,
             c_rd=0, c_re=0, r_driven=False,
             fb='', last_fb=0.0)

    def frame_fn(res, img, now, tgt):
        try:
            lm = res.pose_landmarks[0]
            wl = res.pose_world_landmarks[0]
            if not _vis(lm, JOINTS):
                s['c_ld'] = s['c_le'] = s['c_rd'] = s['c_re'] = 0; raise ValueError
            al = calculate_angle(_xyz(wl,'LEFT_HIP'),  _xyz(wl,'LEFT_KNEE'),  _xyz(wl,'LEFT_ANKLE'))
            ar = calculate_angle(_xyz(wl,'RIGHT_HIP'), _xyz(wl,'RIGHT_KNEE'), _xyz(wl,'RIGHT_ANKLE'))
            print(f"[MC] L={al:.0f} R={ar:.0f} ld={s['l_driven']} rd={s['r_driven']} n={s['counter']}")

            # Left
            if al < DRIVE:
                s['c_ld'] += 1; s['c_le'] = 0
            elif al > EXTEND:
                s['c_le'] += 1; s['c_ld'] = 0
            if s['c_ld'] >= DB and not s['l_driven']:
                s['l_driven'] = True; s['c_ld'] = 0
            if s['c_le'] >= DB and s['l_driven']:
                s['l_driven'] = False; s['c_le'] = 0
                s['counter'] += 1
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            # Right
            if ar < DRIVE:
                s['c_rd'] += 1; s['c_re'] = 0
            elif ar > EXTEND:
                s['c_re'] += 1; s['c_rd'] = 0
            if s['c_rd'] >= DB and not s['r_driven']:
                s['r_driven'] = True; s['c_rd'] = 0
            if s['c_re'] >= DB and s['r_driven']:
                s['r_driven'] = False; s['c_re'] = 0
                s['counter'] += 1
                speak(str(s['counter']), urgent=True)
                _milestone(s['counter'], tgt)

            _angle_label(img, lm, 'LEFT_KNEE',  al)
            _angle_label(img, lm, 'RIGHT_KNEE', ar)
            _draw_pose(img, lm)
        except Exception:
            pass
        _draw_hud(img, s['counter'], None, tgt, s['fb'], "MOUNTAIN CLIMB")
        return s['counter']

    with PoseLandmarker.create_from_options(opts) as lm:
        counter = _webcam_loop(lm, cap, stop, frame_fn, 'Mountain Climbers', target_reps)
    stop.set(); cap.release(); cv2.destroyAllWindows()
    speak(f"Done! {counter} mountain climbers.")
    return counter
