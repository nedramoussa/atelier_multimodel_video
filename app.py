"""STREAMLIT APP : recherche dans une vidéo (SigLIP2 + Chroma)
- recherche par texte : question -> frames les plus proches -> lecture au bon moment
- recherche par image : image requête -> frames ressemblantes + verdict OUI / PROCHE / NON
- recherche par la voix : question parlée -> Whisper -> texte anglais -> frames
Lancement : uv run streamlit run app.py (ou double-clic sur lancer.bat)
"""
import io
from pathlib import Path
import streamlit as st
from PIL import Image, UnidentifiedImageError
from siglip_utils import DEVICE, SIGLIP_MODEL, load_siglip_model
from video_indexer import (INTERVALLE, VIDEOS_DIR, changer_video, index_video, mmss,
                           nb_frames_indexees, video_courante)
from video_retriever import search_images, search_similar_images
from whisper_utils import WHISPER_MODEL, transcrire

# Configuration
st.set_page_config(layout="wide", page_title="VideoRAG : SigLIP2 + Chroma")
SEUIL_EXISTE, SEUIL_RESSEMBLE = 0.90, 0.75  # similarité image-image
EXTENSIONS = ["mp4", "mov", "avi", "mkv", "webm"]  # vidéos acceptées
SONS = ["wav", "mp3", "m4a", "ogg", "flac", "webm"]  # sons acceptés


@st.cache_resource(show_spinner="Chargement de SigLIP2...")
def init_model():
    return load_siglip_model()  # chargé une seule fois pour tout le serveur


@st.cache_data(show_spinner=False)
def transcrire_son(donnees):
    """Whisper sur les octets du son. Mis en cache : un clic sur ▶ Lire relance
    le script, mais le même son n'est pas retranscrit."""
    return transcrire(io.BytesIO(donnees))


def show_results(resultats, onglet):
    """Frames retrouvées avec leurs scores, puis lecture de la vidéo au passage choisi."""
    if not resultats:
        st.warning("Aucun résultat.")
        return
    st.subheader("🖼️ Frames retrouvées dans la vidéo")
    debut = resultats[0]["timestamp"]  # par défaut : le meilleur résultat
    for i, (col, r) in enumerate(zip(st.columns(len(resultats)), resultats)):
        if Path(r["chemin"]).exists():
            col.image(r["chemin"], caption=f"{mmss(r['timestamp'])} — rang {i + 1}")
        col.caption(f"similarité cosinus : {1 - r['distance']:.3f}")
        if col.button("▶ Lire", key=f"{onglet}_{i}", width="stretch"):
            debut = r["timestamp"]
    st.subheader(f"Lecture à partir de {mmss(debut)}")
    st.video(str(video_courante()), start_time=int(debut))


def text_search_tab(n_results):
    question = st.text_input("Pose ta question (en anglais de préférence) :",
                             placeholder="Ex. : a man replacing a filter bag")
    if question.strip():
        with st.spinner("Recherche des frames les plus pertinentes..."):
            resultats = search_images(question, n_results)
        show_results(resultats, "texte")


def image_search_tab(n_results):
    uploaded = st.file_uploader("Dépose une image :", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        return
    try:
        img = Image.open(uploaded)
        img.load()
    except (UnidentifiedImageError, OSError):
        st.error("Ce fichier n'est pas une image lisible.")
        return
    col_query, _ = st.columns([1, 3])
    col_query.image(img, caption="Image requête")
    with st.spinner("Recherche des frames ressemblantes..."):
        resultats = search_similar_images(img, n_results)
    if resultats:
        score = 1 - resultats[0]["distance"]
        if score >= SEUIL_EXISTE:
            st.success(f"OUI : l'image est dans la vidéo (cosinus {score:.2f})")
        elif score >= SEUIL_RESSEMBLE:
            st.warning(f"PROCHE : une frame similaire existe (cosinus {score:.2f})")
        else:
            st.error(f"NON : image introuvable dans la vidéo (cosinus {score:.2f})")
    show_results(resultats, "image")


def voice_search_tab(n_results):
    enregistrement = st.audio_input("Pose ta question au micro (dans ta langue) :")
    fichier = st.file_uploader("... ou dépose un fichier audio :", type=SONS)
    son = enregistrement or fichier
    if son is None:
        return
    with st.spinner(f"Transcription avec Whisper ({WHISPER_MODEL})..."):
        try:
            original, anglais = transcrire_son(son.getvalue())
        except Exception as e:  # son vide, trop court ou illisible
            st.error(f"Transcription impossible : {e}")
            return
    st.info(f"🗣️ Tu as dit : « {original} »\n\n"
            f"🔤 Question envoyée à SigLIP2 (anglais) : « {anglais} »")
    if not anglais:
        st.warning("Aucune parole reconnue.")
        return
    with st.spinner("Recherche des frames les plus pertinentes..."):
        resultats = search_images(anglais, n_results)
    show_results(resultats, "voix")


def indexer():
    """Indexation avec barre de progression ; renvoie (type de message, texte)."""
    barre = st.progress(0.0, text="Lecture de la vidéo...")
    try:
        n = index_video(progression=lambda f, m: barre.progress(f, text=m))
        return "success", f"{n} nouvelle(s) frame(s) indexée(s) !"
    except Exception as e:  # vidéo absente ou illisible : message clair
        return "error", f"Indexation impossible : {e}"


def charger_video(fichier):
    """Vidéo téléversée -> copiée dans data/videos/, remplace la vidéo courante
    et est indexée. Ne fait rien si c'est déjà la vidéo courante."""
    nouvelle = VIDEOS_DIR / Path(fichier.name).name
    deja_courante = (nouvelle.resolve() == video_courante().resolve()
                     and nouvelle.exists() and nouvelle.stat().st_size == fichier.size)
    if deja_courante:
        return
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    nouvelle.write_bytes(fichier.getbuffer())
    changer_video(nouvelle)  # vide l'index de l'ancienne vidéo
    st.session_state.message = indexer()
    st.rerun()


def main():
    init_model()
    with st.sidebar:
        st.header("Vidéo")
        fichier = st.file_uploader("📂 Charger une vidéo à indexer", type=EXTENSIONS)
        st.header("Paramètres")
        n_results = st.slider("Nombre de frames à retrouver", 1, 6, 3)
        st.caption(f"Retriever : SigLIP2 `{SIGLIP_MODEL}` ({DEVICE}) + Chroma")
        st.caption(f"Voix : Whisper `{WHISPER_MODEL}`")

    st.title("🎬 VideoRAG : recherche dans une vidéo")

    if fichier is not None:
        charger_video(fichier)

    nb = nb_frames_indexees()
    col1, col2 = st.columns([3, 1])
    col1.caption(f"{video_courante().name} — {nb} frames indexées "
                 f"(une toutes les {INTERVALLE} s)")
    if col2.button("🔄 Indexer la vidéo", type="primary" if nb == 0 else "secondary"):
        st.session_state.message = indexer()
        st.rerun()  # réaffiche la page avec le nouveau nombre de frames

    if message := st.session_state.pop("message", None):
        getattr(st, message[0])(message[1])  # st.success ou st.error

    if nb == 0:
        st.info("La vidéo n'est pas encore indexée : cliquez sur « Indexer la vidéo ».")
        return

    tab_text, tab_image, tab_voix = st.tabs(
        ["📝 Recherche par texte", "🖼️ Recherche par image", "🎤 Recherche par la voix"])
    with tab_text:
        text_search_tab(n_results)
    with tab_image:
        image_search_tab(n_results)
    with tab_voix:
        voice_search_tab(n_results)


main()