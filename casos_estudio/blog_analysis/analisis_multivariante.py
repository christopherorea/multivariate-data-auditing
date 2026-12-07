"""Caso de Estudio: Análisis Multivariante y NLP de Posts en Medium (Blog-Analysis)."""

from __future__ import annotations

from datetime import datetime
import html
import os
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = Path(os.environ.get("AUDIT_ROOT", BASE_DIR.parents[2]))
POSTS_DIR = AUDIT_ROOT / "Blog-Analysis" / "data" / "posts"

STOPWORDS_MIX = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para",
    "con", "no", "una", "su", "al", "lo", "como", "más", "pero", "sus", "le", "ya", "o",
    "este", "sí", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "también",
    "me", "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos",
    "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto",
    "mí", "antes", "algunos", "qué", "unos", "yo", "otro", "otras", "otra", "él", "tanto",
    "esa", "estos", "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella", "estar",
    "estas", "algunas", "algo", "nosotros", "mi", "mis", "tú", "te", "ti", "tu", "tus",
    "es", "son", "fue", "era", "ser", "ha", "han", "he", "si", "más", "así", "puede",
    "the", "and", "to", "of", "in", "a", "is", "that", "for", "it", "as", "was", "with",
    "on", "be", "are", "this", "by", "an", "not", "or", "from", "at", "have", "has",
    "you", "we", "they", "but", "can", "will", "my", "your", "all", "if", "so", "more",
    "about", "what", "when", "which", "one", "how", "there", "their", "our", "out",
    "just", "into", "up", "only", "than", "also", "even", "could", "would", "these",
}


def parse_post(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8", errors="replace")
    is_draft = path.name.startswith("draft_")
    m_date = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
    date_val = pd.to_datetime(m_date.group(1)) if m_date else pd.NaT

    m_title = re.search(r"<title>(.*?)</title>", raw, flags=re.S | re.I)
    title = html.unescape(m_title.group(1)).strip() if m_title else path.stem

    # Extraer cuerpo del artículo (<section data-field="body">) si existe
    m_body = re.search(r'<section data-field="body".*?>(.*?)</section>', raw, flags=re.S | re.I)
    body_html = m_body.group(1) if m_body else raw
    text = re.sub(r"<[^>]+>", " ", body_html)
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    # Detección simple ES vs EN por stopwords frecuentes
    low_words = [w.lower().strip(".,;:!?()\"'") for w in words[:150]]
    es_hits = sum(1 for w in low_words if w in {"de", "la", "que", "el", "en", "para", "con", "los"})
    en_hits = sum(1 for w in low_words if w in {"the", "and", "to", "of", "in", "for", "with", "that"})
    lang = "ES" if es_hits >= en_hits else "EN"

    return {
        "filename": path.name,
        "title": title,
        "date": date_val,
        "year": date_val.year if pd.notna(date_val) else np.nan,
        "is_draft": int(is_draft),
        "char_count": len(text),
        "word_count": len(words),
        "lang": lang,
        "text": text,
    }


def main() -> None:
    files = sorted(POSTS_DIR.glob("*.html"))
    df = pd.DataFrame([parse_post(f) for f in files])

    print("=" * 80)
    print("1. INVENTARIO DE MEDIUM POSTS")
    print("=" * 80)
    print(f"Total archivos HTML: {len(df)} | Publicados: {(df['is_draft']==0).sum()} | Borradores: {(df['is_draft']==1).sum()}")
    print(f"Idioma -> ES: {(df['lang']=='ES').sum()} | EN: {(df['lang']=='EN').sum()}")
    print("Distribución de palabras (word_count):")
    print(df["word_count"].describe().round(1))

    # Filtrar artículos sustantivos (>= 100 palabras, quitando respuestas/notas cortas)
    articles = df[df["word_count"] >= 100].copy().reset_index(drop=True)
    print(f"\nArtículos sustantivos (>= 100 palabras): {len(articles)}")
    print("\nPor año (publicados con fecha):")
    pub = articles[articles["year"].notna()]
    print(pub.groupby("year").agg(n=("title", "count"), words_med=("word_count", "median"), pct_es=("lang", lambda s: (s == "ES").mean() * 100)).round(1))

    print("\n" + "=" * 80)
    print("2. NLP MULTIVARIANTE (TF-IDF + SVD + K-MEANS CON SELECCIÓN POR SILHOUETTE)")
    print("=" * 80)
    vec = TfidfVectorizer(
        max_features=1200,
        stop_words=list(STOPWORDS_MIX),
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.85,
    )
    tfidf = vec.fit_transform(articles["title"] + " " + articles["text"])
    svd = TruncatedSVD(n_components=15, random_state=42)
    X_svd = svd.fit_transform(tfidf)
    print(f"Varianza explicada (15 componentes SVD): {svd.explained_variance_ratio_.sum()*100:.2f}%")

    best_k, best_sil = 4, -1.0
    for k in [3, 4, 5, 6, 7]:
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X_svd)
        sil = silhouette_score(X_svd, km.labels_)
        print(f"  k={k} -> silhouette={sil:.4f}")
        if sil > best_sil:
            best_k, best_sil = k, sil

    km_best = KMeans(n_clusters=best_k, random_state=42, n_init=20).fit(X_svd)
    articles["cluster"] = km_best.labels_
    terms = np.array(vec.get_feature_names_out())

    print(f"\nClusters óptimos (k={best_k}, silhouette={best_sil:.4f}):")
    for c in range(best_k):
        idx = np.where(articles["cluster"] == c)[0]
        mean_tfidf = np.asarray(tfidf[idx].mean(axis=0)).ravel()
        top_terms = terms[np.argsort(mean_tfidf)[-8:][::-1]]
        sub_c = articles.iloc[idx]
        ejemplos = sub_c["title"].head(4).tolist()
        print(
            f"  Tema {c} (n={len(idx)}, words_med={sub_c['word_count'].median():.0f}, "
            f"drafts={sub_c['is_draft'].sum()}): palabras={list(top_terms)}\n"
            f"    ejemplos={ejemplos}"
        )

    # Diferencia de longitud entre borradores y publicados
    g_pub = articles[articles["is_draft"] == 0]["word_count"]
    g_drf = articles[articles["is_draft"] == 1]["word_count"]
    _, p_len = stats.mannwhitneyu(g_pub, g_drf)
    print(f"\nLongitud (palabras) Publicados (med={g_pub.median():.0f}) vs Borradores (med={g_drf.median():.0f}): p={p_len:.4e}")


if __name__ == "__main__":
    main()
