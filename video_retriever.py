from PIL import Image, ImageOps
from siglip_utils import embed_image, embed_text
from video_indexer import FRAMES_DIR, base, mmss, nb_frames_indexees
QUESTION = "a technician inspecting a machine"
TOP_K = 5

def _chercher(vecteur, n_results):
    """Vecteur -> n frames les plus proches, de la plus proche à la moins proche.
    Chaque résultat : image, timestamp, chemin de l'image, distance cosinus."""
    nb = nb_frames_indexees()
    if nb == 0: # vidéo pas encore indexée
        return []
    trouves = base.similarity_search_by_vector_with_relevance_scores(
        vecteur, k=min(n_results, nb))
    return [dict(doc.metadata, chemin=str(FRAMES_DIR / doc.metadata["image"]),
                 distance=distance)
            for doc, distance in trouves]

def search_images(query, n_results=TOP_K):
    """Question -> embedding SigLIP2 (texte) -> frames les plus proches."""
    if not query.strip():
        return []
    return _chercher(embed_text(query), n_results)

def search_similar_images(img, n_results=TOP_K):
    """Image requête -> embedding SigLIP2 (image) -> frames les plus ressemblantes.
    exif_transpose redresse les photos de téléphone prises en mode portrait."""
    return _chercher(embed_image(ImageOps.exif_transpose(img)), n_results)

if __name__ == "__main__":
    resultats = search_images(QUESTION)
    if not resultats:
        raise SystemExit("La vidéo n'est pas indexée : lancer d'abord video_indexer.py")
    print(f'Question : "{QUESTION}"')
    for r in resultats:
        print(f"{mmss(r['timestamp'])} cosinus {1 - r['distance']:.3f} {r['image']}")