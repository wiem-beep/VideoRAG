import sys
from functools import lru_cache
import av
import numpy as np
from transformers import pipeline
from siglip_utils import DEVICE
WHISPER_MODEL = "openai/whisper-small" # multilingue, ~1 Go ; whisper-base : plus rapide, moins précis
SAMPLE_RATE = 16000 # Whisper attend un son mono à 16 kHz
DUREE_MIN = 0.5 # en secondes : en dessous, on refuse le son

@lru_cache # chargé une seule fois
def load_whisper():
    """Pipeline de reconnaissance vocale Whisper."""
    return pipeline("automatic-speech-recognition", model=WHISPER_MODEL,
                    device=DEVICE, chunk_length_s=30) # sons de plus de 30 s : découpés

def lire_audio(fichier):
    """Fichier audio (wav, mp3, m4a, ogg, webm...) -> signal mono 16 kHz en float32."""
    morceaux = []
    with av.open(fichier) as conteneur:
        convertisseur = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in conteneur.decode(audio=0):
            morceaux += [f.to_ndarray()[0] for f in convertisseur.resample(frame)]
        morceaux += [f.to_ndarray()[0] for f in convertisseur.resample(None)] # fin du flux
    return np.concatenate(morceaux) if morceaux else np.zeros(0, dtype=np.float32)

def _whisper(signal, tache):
    """tache = "transcribe" (texte dans la langue parlée) ou "translate" (texte en anglais)."""
    entree = {"raw": signal, "sampling_rate": SAMPLE_RATE} # nouveau dict à chaque appel
    return load_whisper()(entree, generate_kwargs={"task": tache})["text"].strip()

def transcrire(fichier):
    """Son -> (texte dans la langue parlée, texte traduit en anglais).
    La traduction en anglais sert de question à SigLIP2, qui comprend mieux l'anglais."""
    signal = lire_audio(fichier)
    if len(signal) < DUREE_MIN * SAMPLE_RATE:
        raise ValueError("Son trop court ou vide.")
    return _whisper(signal, "transcribe"), _whisper(signal, "translate")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage : uv run python whisper_utils.py fichier_audio")
    original, anglais = transcrire(sys.argv[1])
    print(f"Transcription : {original}")
    print(f"En anglais : {anglais}")