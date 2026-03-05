# Build Errors & Fixes Log

## 1. `AttributeError: module 'mediapipe' has no attribute 'solutions'`
**When:** First run after installing mediapipe
**Cause:** mediapipe 0.10.14+ removed the legacy `mp.solutions` API. Only versions 0.10.30–0.10.32 were available for this Python version.
**Fix:** Rewrote `sensor.py` to use the new Tasks API (`mp.tasks.vision.PoseLandmarker`). Also switched angle calculation to dot-product method using `world_landmarks` (3D).

---

## 2. `ModuleNotFoundError: No module named 'mediapipe.python'`
**When:** Attempted workaround using `from mediapipe.python.solutions import ...`
**Cause:** `mediapipe.python` subpackage does not exist in 0.10.30+.
**Fix:** Same as above — full Tasks API rewrite.

---

## 3. `ERROR: Could not find a version that satisfies the requirement mediapipe==0.9.3.0`
**When:** Tried to pin old mediapipe version
**Cause:** Only 0.10.x series available for this Python version (likely 3.12).
**Fix:** Adopted the Tasks API instead of downgrading.

---

## 4. False rep counts during camera setup / movement
**Cause:** During camera adjustment, body joints briefly pass through angle thresholds that trigger state transitions.
**Fix (sensor.py):**
- Added `_visible()` check — skips frames where key leg landmarks have `visibility < 0.55`
- Added frame debounce — requires 6 consecutive frames confirming a state before it's accepted

---

## 5. Rep counter HUD overlapping stage text at 10+ reps
**Cause:** HUD box was too narrow (225px); 2-digit numbers pushed into the STAGE column.
**Fix:** Widened HUD to 320px, added a vertical divider line between REPS and STAGE columns, used `FONT_HERSHEY_SIMPLEX` size 2.8 for reps on left, 1.8 for stage on right.

---

## 6. PyAudio install failure on Windows
**Cause:** PyAudio requires a C compiler or pre-built wheel that may not match the Python version.
**Fix:** Replaced `pyaudio` + `SpeechRecognition` with `sounddevice` (easy install) + `faster-whisper` (local Whisper model, much more accurate, no API key needed).

---

## 7. TTS blocking the video loop (`pyttsx3.runAndWait()`)
**Cause:** `pyttsx3.runAndWait()` blocks the calling thread, freezing the cv2 video feed when called mid-workout.
**Fix:** Moved all TTS to a dedicated background daemon thread via a `queue.Queue`. `speak()` just enqueues the string and returns immediately.

---

## 8. Voice module upgrade (pyttsx3 → edge-tts)
**Reason:** pyttsx3 SAPI5 voice sounds robotic. User requested a change.
**Fix:** Replaced with `edge-tts` (Microsoft neural voices via `en-US-ChristopherNeural`). Audio is generated as MP3, played via `pygame.mixer.Sound` from the same background TTS thread. Falls back to pyttsx3 if edge-tts fails (e.g. no internet).

---

## 9. No way to exit workout by voice
**Fix:** Added `_start_voice_stopper()` in `sensor.py` — a background thread that calls `take(duration=3)` in a loop and sets a `threading.Event` if it hears "quit", "stop", "done", "finish", or "end". The main cv2 loop checks this event each frame.

---

## 10. Angles inaccurate from front-facing camera
**Cause:** Using 2D normalised landmarks (x, y) gives poor joint angle estimates when the user faces the camera directly (depth info lost).
**Fix:** Switched to `world_landmarks` (3D, in metres relative to hip centre) for all `calculate_angle()` calls. Also replaced the `arctan2` formula with dot-product angle calculation, which is correct for 3D vectors.

---

## 11. Popup required a button click to use voice — not intuitive
**Fix:** Removed the "Speak workout name" button. The popup now auto-starts a background voice listener (`take(duration=6)`) immediately on open. Status label shows "Listening..." while waiting.

---

## Packages removed
- `SpeechRecognition` — replaced by faster-whisper
- `pyaudio` — replaced by sounddevice
- `pyttsx3` — replaced by edge-tts (kept as fallback)

## Packages added
- `faster-whisper` — local Whisper STT, no API key
- `sounddevice` — cross-platform audio I/O, no C compiler needed
- `edge-tts` — Microsoft neural TTS voices
- `pygame` — MP3 audio playback for edge-tts output
