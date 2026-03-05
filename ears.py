"""
ears.py — Voice I/O for Chris.

TTS : win32com SAPI5 directly (no pyttsx3 wrapper)
STT : sounddevice + faster-whisper (local model, no internet needed)
"""
import datetime
import queue
import threading

import sounddevice as sd
import numpy as np

_SAMPLE_RATE = 16000

# Pin sounddevice to the correct mic (Intel Smart Sound Array, device 1)
sd.default.device = (1, sd.default.device[1])

# ---------------------------------------------------------------------------
# TTS — win32com SAPI5 in a dedicated thread
# ---------------------------------------------------------------------------
_tts_queue = queue.Queue()


def _tts_worker():
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    speaker = win32com.client.Dispatch("SAPI.SpVoice")
    speaker.Rate = 1   # -10 (slowest) to 10 (fastest), 0=normal, 1=slightly fast
    print("[TTS] SAPI ready")
    while True:
        text = _tts_queue.get()
        if text is None:
            break
        print(f"[TTS] {text!r}")
        try:
            speaker.Speak(str(text))
        except Exception as e:
            print(f"[TTS] ERROR: {e}")


_tts_thread = threading.Thread(target=_tts_worker, daemon=True)
_tts_thread.start()


def speak(text, urgent=False):
    """Queue text for TTS. urgent=True drops any queued (not yet speaking) text first."""
    if urgent:
        while not _tts_queue.empty():
            try:
                _tts_queue.get_nowait()
            except Exception:
                break
    _tts_queue.put(str(text))


# ---------------------------------------------------------------------------
# STT — sounddevice + faster-whisper
# ---------------------------------------------------------------------------
_whisper_model = None
_whisper_lock  = threading.Lock()


def _get_whisper():
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            from faster_whisper import WhisperModel
            print("Loading Whisper model (first run ~74 MB)...")
            _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
            print("Whisper ready.")
    return _whisper_model


def take(duration=5):
    """Record audio and transcribe. Returns lowercase string or 'none'."""
    print(f"Listening ({duration}s)...")
    audio = sd.rec(int(duration * _SAMPLE_RATE),
                   samplerate=_SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()

    if np.abs(audio).mean() < 0.005:
        print("(silence)")
        return "none"

    model = _get_whisper()
    segments, _ = model.transcribe(audio, language="en", beam_size=1)
    text = " ".join(s.text for s in segments).strip().lower()
    print(f"Heard: {text!r}")
    return text if text else "none"


def wishMe():
    hour = int(datetime.datetime.now().hour)
    if hour < 12:
        speak("Good morning!")
    elif hour < 18:
        speak("Good afternoon!")
    else:
        speak("Good evening!")
    speak("I am Chris, your personal gym trainer. Let's get to work!")
