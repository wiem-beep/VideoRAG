
"""
INDEXATION : frames de la vidéo -> SigLIP2 -> ChromaDB.

Lancement :
uv run python video_indexer.py

Une seule vidéo à la fois.
"""

from pathlib import Path

import chromadb
import cv2

from langchain_chroma import Chroma
from PIL import Image

from siglip_utils import embed_images


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

VIDEOS_DIR = ROOT / "data" / "videos"
VIDEO_PATH = VIDEOS_DIR / "maintenance.mp4"

VIDEO_COURANTE = ROOT / "data" / "video_courante.txt"

FRAMES_DIR = ROOT / "data" / "frames"
CHROMA_DIR = ROOT / "data" / "chroma_db"

COLLECTION = "video_frames"

INTERVALLE = 1.0
MAX_SIDE = 640
BATCH_SIZE = 16


# =====================================================
# 2. INITIALISATION DE CHROMADB
# =====================================================

CHROMA_DIR.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

base = Chroma(
    client=client,
    collection_name=COLLECTION,
    collection_configuration={
        "hnsw": {"space": "cosine"}
    }
)


# =====================================================
# 3. FONCTIONS UTILITAIRES
# =====================================================

def mmss(secondes):
    """Convertit les secondes en format MM:SS."""
    return f"{int(secondes // 60):02d}:{int(secondes % 60):02d}"


def nb_frames_indexees():
    """Retourne le nombre de frames dans ChromaDB."""
    return base._collection.count()


def video_courante():
    """Retourne la dernière vidéo choisie ou la vidéo par défaut."""

    if VIDEO_COURANTE.exists():
        chemin = VIDEO_COURANTE.read_text(
            encoding="utf-8"
        ).strip()

        if chemin:
            return Path(chemin)

    return VIDEO_PATH


def changer_video(chemin):
    """
    Choisit une nouvelle vidéo.
    Supprime les anciennes frames et vide l'ancienne collection.
    """

    chemin = Path(chemin).resolve()

    if not chemin.is_file():
        raise FileNotFoundError(
            f"Vidéo introuvable : {chemin}"
        )

    ids = base.get(include=[])["ids"]

    if ids:
        base._collection.delete(ids=ids)

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    for image in FRAMES_DIR.glob("*.jpg"):
        image.unlink()

    VIDEO_COURANTE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    VIDEO_COURANTE.write_text(
        str(chemin),
        encoding="utf-8"
    )

    print(f"Nouvelle vidéo sélectionnée : {chemin.name}")


# =====================================================
# 4. INDEXATION DE LA VIDEO
# =====================================================

def index_video(progression=None):
    """
    Extrait une frame chaque INTERVALLE secondes.
    Encode les images avec SigLIP2.
    Enregistre les embeddings dans ChromaDB.

    Les frames déjà indexées sont ignorées.
    """

    video = video_courante()

    if not video.is_file():
        raise FileNotFoundError(
            f"Vidéo introuvable : {video}"
        )

    # Ouvrir la vidéo
    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise ValueError(
            f"Impossible d'ouvrir la vidéo {video.name}"
        )

    try:

        # Récupérer le nombre de FPS
        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps > 0:
            fps = 25

        # Nombre de frames entre deux captures
        pas = max(1, round(fps * INTERVALLE))

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        total = max(1, total_frames // pas + 1)

        # Créer le dossier des images
        FRAMES_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Récupérer les identifiants déjà indexés
        deja_indexees = set(
            base.get(include=[])["ids"]
        )

        # Préparer les listes
        images = []
        ids = []
        documents = []
        metadatas = []

        numero = 0
        frame_id = 0
        ajoutees = 0

        # Parcourir les frames de la vidéo
        while cap.grab():

            if numero % pas == 0:

                timestamp = numero / fps

                nom_img = (
                    f"frame_{frame_id:04d}_"
                    f"{timestamp:06.1f}s.jpg"
                )

                frame_id += 1

                # Ignorer les images déjà indexées
                if nom_img not in deja_indexees:

                    ok, frame = cap.retrieve()

                    if ok:

                        # Conversion BGR vers RGB
                        img = Image.fromarray(
                            cv2.cvtColor(
                                frame,
                                cv2.COLOR_BGR2RGB
                            )
                        )

                        # Redimensionner l'image
                        img.thumbnail(
                            (MAX_SIDE, MAX_SIDE)
                        )

                        # Sauvegarder l'image
                        img.save(
                            FRAMES_DIR / nom_img,
                            quality=90
                        )

                        images.append(img)
                        ids.append(nom_img)

                        documents.append(
                            f"{video.name} - frame à {mmss(timestamp)}"
                        )

                        metadatas.append({
                            "image": nom_img,
                            "timestamp": timestamp
                        })

                        # Si le lot est plein
                        if len(images) == BATCH_SIZE:

                            embeddings = embed_images(images)

                            base._collection.add(
                                ids=ids,
                                embeddings=embeddings,
                                documents=documents,
                                metadatas=metadatas
                            )

                            ajoutees += len(images)

                            # Vider les listes pour le prochain lot
                            images = []
                            ids = []
                            documents = []
                            metadatas = []

            # Afficher la progression
            if progression:
                progression(
                    min(frame_id / total, 0.99),
                    f"Indexation... {frame_id}/{total} frames"
                )

            numero += 1

    finally:
        # Libérer la vidéo
        cap.release()

    # Enregistrer le dernier lot incomplet
    if images:

        embeddings = embed_images(images)

        base._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

        ajoutees += len(images)

    # Vérifier si des frames ont été lues
    if frame_id == 0:
        raise ValueError(
            f"Aucune frame lue dans {video.name}"
        )

    # Progression finale
    if progression:
        progression(
            1.0,
            f"{frame_id} frames traitées"
        )

    return ajoutees


# =====================================================
# 5. LANCEMENT DU PROGRAMME
# =====================================================

if __name__ == "__main__":

    print("Début de l'indexation vidéo...")

    nombre = index_video(
        progression=lambda valeur, message: print(message)
    )

    print("----------------------------------")
    print(f"Frames ajoutées : {nombre}")
    print(
        f"Total des frames dans ChromaDB : "
        f"{nb_frames_indexees()}"
    )
    print("Indexation terminée avec succès !")
