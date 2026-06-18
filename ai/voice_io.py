"""
ai/voice_io.py
STT  — faster-whisper  (local, no API)
TTS  — piper-tts       (local, no API)

Drop this file into greenchem_ai/ai/
Then in app.py, inside assistant_page(), call the helpers below.

Install:
    pip install faster-whisper piper-tts sounddevice soundfile numpy

Piper voice model (run once):
    python -c "from piper import PiperVoice; PiperVoice.download('en_US-lessac-medium', './data/piper')"

Or manually download from https://github.com/rhasspy/piper/releases
and place en_US-lessac-medium.onnx + en_US-lessac-medium.onnx.json in data/piper/
"""

from __future__ import annotations

import io
import os
import queue
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
import streamlit as st

# ── Optional imports (graceful degradation) ────────────────────
try:
    import sounddevice as sd
    SOUNDDEVICE_OK = True
except ImportError:
    SOUNDDEVICE_OK = False

try:
    import soundfile as sf
    SOUNDFILE_OK = True
except ImportError:
    SOUNDFILE_OK = False

try:
    from faster_whisper import WhisperModel
    WHISPER_OK = True
except ImportError:
    WHISPER_OK = False

try:
    from piper import PiperVoice
    PIPER_OK = True
except ImportError:
    PIPER_OK = False


# ── Config ─────────────────────────────────────────────────────
PIPER_MODEL_DIR = Path(__file__).parent.parent / "data" / "piper"
PIPER_VOICE     = "en_US-joe-medium"
WHISPER_MODEL   = "base"          # tiny | base | small | medium
SAMPLE_RATE     = 16_000
RECORD_SECONDS  = 8               # max recording window


# ══════════════════════════════════════════════════════════════
# STT  —  faster-whisper
# ══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def _load_whisper() -> "WhisperModel | None":
    if not WHISPER_OK:
        return None
    try:
        # cpu + int8 → fastest on laptop, no GPU required
        return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    except Exception as e:
        st.warning(f"Whisper load failed: {e}")
        return None


def transcribe_audio(audio_bytes: bytes) -> str:
    """
    Transcribe raw WAV bytes → text string.
    audio_bytes: 16-bit PCM WAV, 16 kHz mono.
    Returns empty string on failure.
    """
    model = _load_whisper()
    if model is None:
        return ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        segments, _ = model.transcribe(tmp_path, language="en", beam_size=5)
        text = " ".join(seg.text for seg in segments).strip()
        os.unlink(tmp_path)
        return text
    except Exception as e:
        st.warning(f"Transcription error: {e}")
        return ""


# ── Record from microphone (used in non-browser path) ──────────

def record_mic(seconds: int = RECORD_SECONDS, sr: int = SAMPLE_RATE) -> bytes | None:
    """
    Record audio from default mic. Returns WAV bytes or None.
    Only works when running locally (not on Streamlit Cloud).
    """
    if not SOUNDDEVICE_OK or not SOUNDFILE_OK:
        return None
    try:
        audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="int16")
        sd.wait()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)   # 16-bit
            wf.setframerate(sr)
            wf.writeframes(audio.tobytes())
        return buf.getvalue()
    except Exception as e:
        st.warning(f"Microphone error: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# TTS  —  piper-tts
# ══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def _load_piper() -> "PiperVoice | None":
    if not PIPER_OK:
        return None
    model_path = PIPER_MODEL_DIR / f"{PIPER_VOICE}.onnx"
    config_path = PIPER_MODEL_DIR / f"{PIPER_VOICE}.onnx.json"
    if not model_path.exists():
        # Try to auto-download
        try:
            PIPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            voice = PiperVoice.download(PIPER_VOICE, str(PIPER_MODEL_DIR))
            return voice
        except Exception as e:
            st.warning(f"Piper model not found and download failed: {e}\n"
                       f"Download manually from https://github.com/rhasspy/piper/releases "
                       f"and place in {PIPER_MODEL_DIR}")
            return None
    try:
        return PiperVoice.load(str(model_path), config_path=str(config_path))
    except Exception as e:
        st.warning(f"Piper load failed: {e}")
        return None


def synthesize_speech(text: str) -> bytes | None:
    """
    Convert text → WAV bytes using piper-tts.
    Returns None if piper is unavailable.
    Truncates to 600 chars so the audio stays brief.
    """
    voice = _load_piper()
    if voice is None:
        return None
    text = text[:600].strip()
    try:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            voice.synthesize(text, wf)
        return buf.getvalue()
    except Exception as e:
        st.warning(f"TTS synthesis error: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# Streamlit UI helpers
# ══════════════════════════════════════════════════════════════

def _wav_to_b64(wav_bytes: bytes) -> str:
    import base64
    return base64.b64encode(wav_bytes).decode()


def render_audio_player(wav_bytes: bytes, label: str = "🔊 Assistant response") -> None:
    """Embed audio in the page using st.audio."""
    st.audio(wav_bytes, format="audio/wav")


def render_voice_input_widget() -> str | None:
    """
    Renders a browser-based audio recorder widget using Streamlit's
    file uploader (works everywhere) OR a record button (local only).

    Returns transcribed text or None if nothing was recorded.
    """
    st.markdown(
        """
        <div style="background:#F0FDFA;border:1px solid #99F6E4;border-radius:8px;
                    padding:14px;margin-bottom:12px;">
          <p style="color:#0F766E;font-weight:800;font-size:12px;
                    text-transform:uppercase;letter-spacing:.08em;margin:0 0 6px 0;">
            🎙 Voice Input
          </p>
          <p style="color:#475569;margin:0;font-size:13px;">
            Record your question as a WAV/MP3 file and upload it below,
            or use the microphone button if running locally.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_upload, col_mic = st.columns([3, 1])

    # ── Option A: file upload (works on Streamlit Cloud too) ───
    with col_upload:
        uploaded = st.file_uploader(
            "Upload audio (WAV / MP3)",
            type=["wav", "mp3", "ogg", "m4a"],
            key="voice_upload",
            label_visibility="collapsed",
        )
        if uploaded is not None:
            audio_bytes = uploaded.read()
            # Convert to WAV if needed
            if not uploaded.name.endswith(".wav"):
                audio_bytes = _convert_to_wav(audio_bytes, uploaded.name)
            if audio_bytes:
                st.audio(audio_bytes, format="audio/wav")
                with st.spinner("Transcribing…"):
                    text = transcribe_audio(audio_bytes)
                if text:
                    st.success(f"Heard: *{text}*")
                    return text
                else:
                    st.warning("Could not transcribe audio. Try speaking more clearly.")

    # ── Option B: live mic (local only) ────────────────────────
    with col_mic:
        if SOUNDDEVICE_OK:
            if st.button("🎤 Record", help=f"Records {RECORD_SECONDS}s from microphone"):
                with st.spinner(f"Recording {RECORD_SECONDS}s…"):
                    wav = record_mic(RECORD_SECONDS)
                if wav:
                    with st.spinner("Transcribing…"):
                        text = transcribe_audio(wav)
                    if text:
                        st.success(f"Heard: *{text}*")
                        return text
                    else:
                        st.warning("Could not transcribe. Try again.")
                else:
                    st.error("Microphone not available.")
        else:
            st.caption("Install `sounddevice` for live mic recording.")

    return None


def render_tts_response(text: str, key: str = "tts") -> None:
    """
    Synthesizes text with piper and embeds an audio player.
    Falls back to browser speechSynthesis if piper is not installed.
    """
    piper_ok = _load_piper() is not None

    if piper_ok:
        with st.spinner("Generating voice response…"):
            wav = synthesize_speech(text)
        if wav:
            st.markdown(
                "<p style='color:#0F766E;font-size:12px;font-weight:800;"
                "text-transform:uppercase;letter-spacing:.08em;margin-bottom:6px;'>"
                "🔊 Voice Response (Piper TTS)</p>",
                unsafe_allow_html=True,
            )
            render_audio_player(wav)
            return

    # ── Fallback: browser speechSynthesis ──────────────────────
    import json
    payload = json.dumps(text[:500])
    import streamlit.components.v1 as components
    components.html(
        f"""
        <script>
        const text = {payload};
        if ("speechSynthesis" in window) {{
            window.speechSynthesis.cancel();
            const utt = new SpeechSynthesisUtterance(text);
            utt.rate = 0.95; utt.pitch = 1.0; utt.volume = 1.0;
            const voices = window.speechSynthesis.getVoices();
            const en = voices.find(v => /en[-_]/i.test(v.lang));
            if (en) utt.voice = en;
            window.speechSynthesis.speak(utt);
        }}
        </script>
        """,
        height=0,
    )
    st.caption("🔊 Browser voice active (install piper-tts for local TTS)")


# ── Audio format conversion helper ─────────────────────────────

def _convert_to_wav(data: bytes, filename: str) -> bytes | None:
    """Convert mp3/ogg/m4a → wav using soundfile if available."""
    if not SOUNDFILE_OK:
        st.warning("Install `soundfile` to convert non-WAV audio.")
        return None
    try:
        buf_in = io.BytesIO(data)
        samples, sr = sf.read(buf_in)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        samples_int16 = (samples * 32767).astype(np.int16)
        buf_out = io.BytesIO()
        with wave.open(buf_out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples_int16.tobytes())
        return buf_out.getvalue()
    except Exception as e:
        st.warning(f"Audio conversion failed: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# Availability check  — call from app.py sidebar
# ══════════════════════════════════════════════════════════════

def voice_status() -> dict:
    return {
        "whisper": WHISPER_OK,
        "piper": PIPER_OK,
        "sounddevice": SOUNDDEVICE_OK,
        "soundfile": SOUNDFILE_OK,
        "piper_model_exists": (PIPER_MODEL_DIR / f"{PIPER_VOICE}.onnx").exists(),
    }
