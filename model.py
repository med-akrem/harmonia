# model.py
import pandas as pd
import numpy as np
import re
import unicodedata
from rapidfuzz import process, fuzz
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# =============================
# Chargement des données
# =============================
data = pd.read_csv("data.csv")

# =============================
# Nettoyage texte ULTRA ROBUSTE
# =============================
def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()

    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"feat\.?|ft\.?", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    return " ".join(text.split())

data["_clean_name"] = data["name"].astype(str).apply(normalize_text)
data["_clean_artists"] = data["artists"].astype(str).apply(normalize_text)
data["_search"] = data["_clean_name"] + " " + data["_clean_artists"]

# =============================
# Fuzzy Search - Top matches
# =============================
def find_top_matches(song_name, artist=None, top_n=3, threshold=70):
    query = normalize_text(song_name)
    if artist:
        query += " " + normalize_text(artist)

    matches = process.extract(
        query,
        data["_search"],
        scorer=fuzz.token_set_ratio,
        limit=top_n
    )
    return [data.iloc[m[2]] for m in matches if m[1] >= threshold]

# =============================
# KNN – Modèle ML
# =============================
FEATURES = [
    "acousticness", "danceability", "energy",
    "instrumentalness", "liveness",
    "speechiness", "valence", "tempo", "loudness"
]

df_knn = data.dropna(subset=FEATURES).copy()

scaler = StandardScaler()
X = scaler.fit_transform(df_knn[FEATURES])

knn = NearestNeighbors(
    n_neighbors=15,
    metric="cosine"
)
knn.fit(X)

# =============================
# Recommandation finale
# =============================
def recommend_songs(song_name, artist=None, n_recommendations=8):
    # Top 1 match exact / fuzzy
    top_matches = find_top_matches(song_name, artist, top_n=1)
    if not top_matches:
        return []

    song = top_matches[0]
    song_vector = scaler.transform([song[FEATURES]])
    distances, indices = knn.kneighbors(song_vector)

    results = df_knn.iloc[indices[0]]
    results = results[results["name"] != song["name"]].copy()

    # Ajouter score de similarité
    results["similarity_score"] = 1 - distances[0][:len(results)]

    return results[["name", "artists", "year", "similarity_score"]].head(n_recommendations).to_dict("records")
