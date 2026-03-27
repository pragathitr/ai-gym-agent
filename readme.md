# AI Gym Agent
 
A voice-first workout coaching agent that watches your form, counts your reps, and answers questions about your training — entirely offline except for the LLM coaching brain.
 
---
 
## What It Does
 
You open the app, pick a workout by voice or click, and the agent watches you through your webcam. It counts reps only when your joints complete the full range of motion in the correct sequence. Between sets, you can ask it anything — "how am I doing?", "my knees hurt, what should I skip?", "what have I done this week?" — and it answers using your actual session and history data.
 
---
 
## Architecture
 
```
main.py  ─────────────────────────────────────────────────────
  │  Entry point. Manages session loop, workout selection UI,
  │  and post-session summary chart.
  │
  ├── sensor.py  ────────────────────────────────────────────
  │     MediaPipe Tasks API + OpenCV
  │     Pose estimation via PoseLandmarker (3D world landmarks)
  │     Joint angle calculation via dot-product (3D vectors)
  │     Rep counting with state machine + frame debounce
  │     Background voice stopper thread ("quit" / "stop" / "done")
  │
  ├── agent.py  ─────────────────────────────────────────────
  │     LangGraph + Gemini 1.5 Flash
  │     Stateful coaching brain with session + history context
  │     Handles open-ended natural language queries mid-workout
  │
  ├── ears.py  ──────────────────────────────────────────────
  │     TTS: SAPI5 via win32com in a dedicated background thread
  │     STT: sounddevice + faster-whisper (local, offline)
  │     speak() enqueues text and returns immediately (non-blocking)
  │
  └── memory.py  ────────────────────────────────────────────
        Persists workout sessions to local JSON
        Tracks rep totals, session history, and streak count
```
 
---
 
## Key Engineering Decisions
 
### 1. MediaPipe Tasks API (not legacy `mp.solutions`)
 
`mediapipe 0.10.10+` removed the legacy `mp.solutions` API entirely. Rather than pinning an old version — a known failure mode in production — the sensor was rewritten from scratch using the new `mp.tasks.vision.PoseLandmarker`. This also unlocked `world_landmarks` (3D, metric, hip-relative), which the legacy API didn't expose cleanly.
 
### 2. 3D dot-product angle calculation
 
Front-facing cameras lose depth information in 2D normalized landmarks `(x, y)` — joint angles calculated with `arctan2` are silently wrong when the user faces the camera directly. Switching to `world_landmarks` and dot-product angle calculation:
 
```
cos θ = (v1 · v2) / (|v1| × |v2|)
```
 
This gives accurate joint angles regardless of camera angle, and is numerically stable across edge poses.
 
### 3. Frame debounce on state transitions
 
A single frame crossing an angle threshold isn't a rep — it's noise from camera jitter or rapid partial movement. The state machine requires **4 consecutive frames** confirming a state transition before it's accepted. This eliminated false counts during camera setup and rapid partial movements without adding perceptible latency.
 
### 4. Non-blocking TTS
 
`pyttsx3.runAndWait()` blocks the calling thread — calling it mid-workout freezes the `cv2` video feed. All TTS was moved to a dedicated background daemon thread via `queue.Queue`. `speak()` enqueues a string and returns immediately, keeping the video loop unblocked.
 
### 5. faster-whisper over Google Speech API
 
`pyaudio` + `SpeechRecognition` required a C compiler on Windows and had unreliable install behavior. Replaced with `sounddevice` (pure Python, no compiler) + `faster-whisper` (local Whisper model, `int8` quantized, no API key, no internet dependency). STT now works fully offline.
 
---
 
## Supported Exercises
 
Squats, Left Bicep Curl, Right Bicep Curl, Full Bicep Curl, Push Ups, Lunges, Ab Crunches, Jumping Jacks, High Knees, Mountain Climbers
 
---
 
## Coaching Agent
 
The agent (`agent.py`) is a single-node LangGraph graph backed by Gemini 1.5 Flash. On each query it receives:
 
- Current session state (exercises + rep counts so far)
- Last 7 sessions from history
- The user's natural language question
 
It's prompted to respond in 1-3 sentences, spoken-friendly (no markdown), and handles questions about pain, fatigue, progress, and workout recommendations without requiring any structured input format.
 
---
 
## Build Challenges
 
See [`ERRORS.md`](./ERRORS.md) for a full log of build issues encountered and resolved, including the MediaPipe Tasks API rewrite, the TTS threading fix, the PyAudio replacement, and the 3D angle calculation switch. The log documents 11 distinct failure modes and their root causes.
 
---
 
## Stack
 
| Component | Tool |
|---|---|
| Coaching brain | LangGraph + Gemini 1.5 Flash |
| Pose estimation | MediaPipe Tasks API (`PoseLandmarker`) |
| Speech-to-text | faster-whisper (`base` model, `int8`, offline) |
| Text-to-speech | SAPI5 via win32com (background thread) |
| Video | OpenCV |
| UI | tkinter |
| Memory | Local JSON |
| Language | Python 3.12 |
 
