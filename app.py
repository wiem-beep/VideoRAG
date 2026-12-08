
from pathlib import Path
import io

import streamlit as st
from PIL import Image, UnidentifiedImageError

from whisper_utils import WHISPER_MODEL, transcrire

from siglip_utils import (
    DEVICE,
    SIGLIP_MODEL,
    load_siglip_model
)

from video_indexer import (
    INTERVALLE,
    VIDEOS_DIR,
    changer_video,
    index_video,
    mmss,
    nb_frames_indexees,
    video_courante
)

from video_retriever import search_images, search_similar_images


# =====================================================
# 1. CONSTANTES ET CONFIGURATION
# =====================================================

EXTENSIONS = ["mp4", "mov", "avi", "mkv", "webm"]
SONS = ["wav", "mp3", "m4a", "ogg", "flac", "webm"]

SEUIL_EXISTE = 0.90
SEUIL_RESSEMBLE = 0.75

st.set_page_config(
    layout="wide",
    page_title="VideoRAG : SigLIP2 + Chroma"
)


# =====================================================
# 2. CHARGEMENT DU MODELE SIGLIP2
# =====================================================

@st.cache_resource(show_spinner="Chargement de SigLIP2...")
def init_model():
    """Charge SigLIP2 une seule fois."""
    return load_siglip_model()


# =====================================================
# 3. AFFICHAGE DES RESULTATS
# =====================================================

def show_results(resultats, onglet):
    """
    Affiche les frames retrouvées avec leurs scores.
    Permet de lire la vidéo à partir du timestamp choisi.
    """

    if not resultats:
        st.warning("Aucun résultat.")
        return

    st.subheader("🖼️ Frames retrouvées dans la vidéo")

    debut = resultats[0]["timestamp"]

    colonnes = st.columns(len(resultats))

    for i, (col, r) in enumerate(zip(colonnes, resultats)):

        chemin = Path(r["chemin"])

        if chemin.exists():
            col.image(
                str(chemin),
                caption=f"{mmss(r['timestamp'])} — rang {i + 1}"
            )
        else:
            col.warning("Image introuvable.")

        col.caption(
            f"Similarité cosinus : {1 - r['distance']:.3f}"
        )

        if col.button(
            "▶ Lire",
            key=f"{onglet}_{i}",
            width="stretch"
        ):
            debut = r["timestamp"]

    st.subheader(f"Lecture à partir de {mmss(debut)}")

    st.video(
        str(video_courante()),
        start_time=int(debut)
    )


# =====================================================
# 4. RECHERCHE PAR TEXTE
# =====================================================

def text_search_tab(n_results):

    question = st.text_input(
        "Pose ta question (en anglais de préférence) :",
        placeholder="Ex. : a man replacing a filter bag"
    )

    if question.strip():

        with st.spinner(
            "Recherche des frames les plus pertinentes..."
        ):
            try:
                resultats = search_images(
                    question,
                    n_results
                )

            except Exception as e:
                st.error(f"Erreur pendant la recherche : {e}")
                return

        show_results(resultats, "texte")


# =====================================================
# 5. RECHERCHE PAR IMAGE
# =====================================================

def image_search_tab(n_results):

    uploaded = st.file_uploader(
        "Dépose une image :",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded is None:
        return

    try:
        img = Image.open(uploaded)
        img.load()

    except (UnidentifiedImageError, OSError):
        st.error("Ce fichier n'est pas une image lisible.")
        return

    col_query, _ = st.columns([1, 3])

    col_query.image(
        img,
        caption="Image requête"
    )

    with st.spinner(
        "Recherche des frames ressemblantes..."
    ):
        try:
            resultats = search_similar_images(
                img,
                n_results
            )

        except Exception as e:
            st.error(f"Erreur pendant la recherche : {e}")
            return

    if not resultats:
        st.warning("Aucun résultat trouvé.")
        return

    score = 1 - resultats[0]["distance"]

    if score >= SEUIL_EXISTE:

        st.success(
            f"OUI : l'image est dans la vidéo "
            f"(cosinus {score:.2f})"
        )

    elif score >= SEUIL_RESSEMBLE:

        st.warning(
            f"PROCHE : une frame similaire existe "
            f"(cosinus {score:.2f})"
        )

    else:

        st.error(
            f"NON : image introuvable dans la vidéo "
            f"(cosinus {score:.2f})"
        )

    show_results(resultats, "image")


# =====================================================
# 6. RECHERCHE PAR LA VOIX AVEC WHISPER
# =====================================================

@st.cache_data(show_spinner=False)
def transcrire_son(donnees):
    """
    Whisper sur les octets du son.
    Le résultat est mis en cache pour éviter
    de retranscrire le même son plusieurs fois.
    """

    return transcrire(io.BytesIO(donnees))


def voice_search_tab(n_results):
    """
    Permet de poser une question avec le microphone
    ou d'importer un fichier audio.
    """

    # Enregistrement avec le microphone
    enregistrement = st.audio_input(
        "Pose ta question au micro (dans ta langue) :"
    )

    # Importation d'un fichier audio
    fichier = st.file_uploader(
        "... ou dépose un fichier audio :",
        type=SONS,
        key="fichier_audio"
    )

    # Sélection du son
    son = enregistrement if enregistrement is not None else fichier

    if son is None:
        return

    # Transcription avec Whisper
    with st.spinner(
        f"Transcription avec Whisper ({WHISPER_MODEL})..."
    ):

        try:
            original, anglais = transcrire_son(
                son.getvalue()
            )

        except Exception as e:
            st.error(f"Transcription impossible : {e}")
            return

    # Afficher le texte original et sa traduction
    st.info(
        f"🗣️ Tu as dit : « {original} »\n\n"
        f"🔤 Question envoyée à SigLIP2 (anglais) : « {anglais} »"
    )

    if not anglais.strip():
        st.warning("Aucune parole reconnue.")
        return

    # Recherche des frames
    with st.spinner(
        "Recherche des frames les plus pertinentes..."
    ):

        try:
            resultats = search_images(
                anglais,
                n_results
            )

        except Exception as e:
            st.error(f"Erreur pendant la recherche : {e}")
            return

    show_results(resultats, "voix")


# =====================================================
# 7. INDEXATION DE LA VIDEO
# =====================================================

def indexer():
    """
    Lance l'indexation et affiche une barre de progression.
    Retourne le type de message et son contenu.
    """

    barre = st.progress(
        0.0,
        text="Lecture de la vidéo..."
    )

    try:

        n = index_video(
            progression=lambda f, m: barre.progress(
                f,
                text=m
            )
        )

        return (
            "success",
            f"{n} nouvelle(s) frame(s) indexée(s) !"
        )

    except Exception as e:

        return (
            "error",
            f"Indexation impossible : {e}"
        )


# =====================================================
# 8. CHARGEMENT D'UNE NOUVELLE VIDEO
# =====================================================

def charger_video(fichier):
    """
    Copie la vidéo téléversée dans data/videos.
    Remplace la vidéo courante et lance son indexation.
    """

    nouvelle = VIDEOS_DIR / Path(fichier.name).name

    deja_courante = (
        nouvelle.resolve() == video_courante().resolve()
        and nouvelle.exists()
        and nouvelle.stat().st_size == fichier.size
    )

    if deja_courante:
        return

    VIDEOS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    nouvelle.write_bytes(
        fichier.getbuffer()
    )

    changer_video(nouvelle)

    st.session_state.message = indexer()

    st.rerun()


# =====================================================
# 9. INTERFACE PRINCIPALE
# =====================================================

def main():

    # Charger le modèle SigLIP2
    init_model()

    # Barre latérale
    with st.sidebar:

        st.header("Vidéo")

        fichier = st.file_uploader(
            "📂 Charger une vidéo à indexer",
            type=EXTENSIONS
        )

        st.header("Paramètres")

        n_results = st.slider(
            "Nombre de frames à retrouver",
            1,
            6,
            3
        )

        # Informations sur les modèles
        st.caption(
            f"Retriever : SigLIP2 `{SIGLIP_MODEL}` "
            f"({DEVICE}) + Chroma"
        )

        st.caption(
            f"Voix : Whisper `{WHISPER_MODEL}`"
        )

    # Titre principal
    st.title("🎬 VideoRAG : recherche dans une vidéo")

    # Charger une vidéo
    if fichier is not None:
        charger_video(fichier)

    # Nombre de frames indexées
    nb = nb_frames_indexees()

    col1, col2 = st.columns([3, 1])

    col1.caption(
        f"{video_courante().name} — {nb} frames indexées "
        f"(une toutes les {INTERVALLE} s)"
    )

    # Bouton d'indexation
    if col2.button(
        "🔄 Indexer la vidéo",
        type="primary" if nb == 0 else "secondary"
    ):

        st.session_state.message = indexer()

        st.rerun()

    # Afficher les messages
    if message := st.session_state.pop("message", None):

        getattr(st, message[0])(message[1])

    # Vérifier l'indexation
    if nb == 0:

        st.info(
            "La vidéo n'est pas encore indexée : "
            "cliquez sur « Indexer la vidéo »."
        )

        return

    # Création des trois onglets
    tab_text, tab_image, tab_voix = st.tabs(
        [
            "📝 Recherche par texte",
            "🖼️ Recherche par image",
            "🎤 Recherche par la voix"
        ]
    )

    # Onglet recherche textuelle
    with tab_text:
        text_search_tab(n_results)

    # Onglet recherche par image
    with tab_image:
        image_search_tab(n_results)

    # Onglet recherche vocale
    with tab_voix:
        voice_search_tab(n_results)


# =====================================================
# 10. EXECUTION DE L'APPLICATION
# =====================================================

if __name__ == "__main__":
    main()
