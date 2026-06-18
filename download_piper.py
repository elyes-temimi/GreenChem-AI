"""
download_piper.py
Run once to download the Piper TTS voice model.

    python download_piper.py

Places the model in greenchem_ai/data/piper/
"""

from pathlib import Path

PIPER_MODEL_DIR = Path(__file__).parent / "data" / "piper"
PIPER_VOICE = "en_US-joe-medium"

def main():
    PIPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_file = PIPER_MODEL_DIR / f"{PIPER_VOICE}.onnx"

    if model_file.exists():
        print(f"Model already exists: {model_file}")
        return

    print(f"Downloading Piper voice: {PIPER_VOICE}")
    print(f"Destination: {PIPER_MODEL_DIR}")

    try:
        from piper import PiperVoice
        PiperVoice.download(PIPER_VOICE, str(PIPER_MODEL_DIR))
        print("Download complete.")
    except ImportError:
        print("piper-tts not installed. Run: pip install piper-tts")
        print("Then re-run this script.")
    except Exception as e:
        print(f"Auto-download failed: {e}")
        print()
        print("Manual download:")
        print(f"  1. Go to https://github.com/rhasspy/piper/releases")
        print(f"  2. Download: {PIPER_VOICE}.onnx and {PIPER_VOICE}.onnx.json")
        print(f"  3. Place both files in: {PIPER_MODEL_DIR}")

if __name__ == "__main__":
    main()
