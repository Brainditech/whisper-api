from faster_whisper import WhisperModel
import torch
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
# Utiliser float16 si CUDA est disponible pour réduire la conso VRAM de moitié
compute_type = "float16" if device == "cuda" else "int8"
MODEL_NAME = os.environ.get("WHISPER_MODEL", "large-v3")
model = WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)


def transcribe_audio_file(filepath):
    """Renvoie { text, segments[{start,end,text}], language, duration, model }."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fichier non trouvé: {filepath}")
    try:
        segments, info = model.transcribe(filepath, beam_size=5, vad_filter=True)
        segs = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
        return {
            "text": " ".join(s["text"] for s in segs).strip(),
            "segments": segs,
            "language": info.language,
            "duration": info.duration,
            "model": MODEL_NAME,
        }
    except Exception as e:
        raise RuntimeError(f"Erreur Whisper: {str(e)}")
