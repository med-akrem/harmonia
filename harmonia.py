# harmonia.py
import streamlit as st
import model
import requests

st.set_page_config(
    page_title="HarmoniA.I.",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 HarmoniA.I.")
st.markdown("### Système intelligent de reconnaissance et recommandation musicale")
st.caption("Recherche tolérante aux fautes + KNN (Machine Learning) avec affichage style cover d'album")

st.divider()

# 🎶 Input utilisateur
song_name = st.text_input(
    "🎶 Nom de la chanson",
    placeholder="Ex: Dynamite, Gatsby..."
)
artist_name = st.text_input(
    "🎤 Artiste (optionnel)",
    placeholder="Ex: BTS"
)

# 🌟 Générer une image style cover d'album via Unsplash
def generate_album_image(song_name, artist):
    query = song_name
    if artist:
        query += " " + artist
    query_encoded = query.replace(" ", "%20")
    url = f"https://source.unsplash.com/400x400/?music,album,{query_encoded}"

    # fallback placeholder si Unsplash ne retourne rien
    try:
        response = requests.get(url)
        if response.status_code != 200:
            url = f"https://via.placeholder.com/400/92c952/FFFFFF?text={song_name.replace(' ', '+')}"
    except:
        url = f"https://via.placeholder.com/400/92c952/FFFFFF?text={song_name.replace(' ', '+')}"
    return url

# 🎯 Bouton de recherche
if st.button("🎯 Trouver des musiques similaires"):
    if not song_name:
        st.warning("Veuillez entrer un nom de chanson")
    else:
        with st.spinner("Analyse intelligente en cours..."):
            results = model.recommend_songs(
                song_name=song_name,
                artist=artist_name,
                n_recommendations=8
            )

        if results:
            st.success("🎧 Chansons similaires trouvées")
            for r in results:
                # Formater les artistes
                artists = ", ".join(r['artists']) if isinstance(r['artists'], list) else r['artists']

                # Générer l'image cover
                image_url = generate_album_image(r["name"], artists)
                st.image(image_url, width=250)  # largeur plus grande pour un style cover

                # Affichage propre des infos
                st.markdown(f"**{r['name']}** — {artists}")
                st.caption(f"Année : {r['year']} | Similarité : {r['similarity_score']:.3f}")
                st.divider()
        else:
            st.error("❌ Chanson non trouvée. Essayez une autre écriture.")

st.caption(
    "HarmoniA.I. • Recherche floue (RapidFuzz) • KNN (ML) • Dataset Spotify • Images dynamiques"
)
