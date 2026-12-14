import os
import pickle
from contextlib import asynccontextmanager
from datetime import date
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_BASE = "https://wsrv.nl/?url=image.tmdb.org/t/p/w500"

GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary",
          "Drama", "Family", "Fantasy", "History", "Horror", "Music", "Mystery",
          "Romance", "Science Fiction", "TV Movie", "Thriller", "War", "Western"]

SORTS = ("popular", "top_rated", "newest")

S: Dict[str, Any] = {}  # holds df, tfidf_matrix, title_to_idx, genre_masks, genre_info


# ---------- Startup ----------
def build_genre_index(df: pd.DataFrame):
    """For every genre: which rows have it, how many, and a cover poster
    (the most popular movie of that genre that has a poster)."""
    genres_col = df["genres"].astype(str)
    if "poster_path" in df.columns:
        has_poster = df["poster_path"].apply(lambda p: isinstance(p, str) and bool(p))
    else:
        has_poster = pd.Series(False, index=df.index)

    by_pop = df["popularity"].sort_values(ascending=False).index  # labels, most popular first

    masks: Dict[str, pd.Series] = {}
    info: List[Dict[str, Any]] = []
    for g in GENRES:
        mask = genres_col.str.contains(g, regex=False)
        count = int(mask.sum())
        if count == 0:
            continue
        masks[g] = mask

        cover = None
        candidates = mask & has_poster
        if candidates.any():
            ordered = candidates.loc[by_pop]
            label = ordered.idxmax()  # first True, so the most popular one with a poster
            cover = f"{IMG_BASE}{df.at[label, 'poster_path']}"
        info.append({"name": g, "count": count, "cover_url": cover})
    return masks, info


@asynccontextmanager
async def lifespan(app: FastAPI):
    df = pd.read_pickle(os.path.join(BASE_DIR, "df.pkl"))
    with open(os.path.join(BASE_DIR, "tfidf_matrix.pkl"), "rb") as f:
        tfidf_matrix = pickle.load(f)
    with open(os.path.join(BASE_DIR, "indices.pkl"), "rb") as f:
        indices = pickle.load(f)

    # popularity was an object column in the raw data, so force numeric
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0)
    df["title_lower"] = df["title"].astype(str).str.strip().str.lower()

    indices = indices[~indices.index.duplicated(keep="first")]
    S["title_to_idx"] = {str(k).strip().lower(): int(v) for k, v in indices.items()}
    S["df"], S["tfidf_matrix"] = df, tfidf_matrix
    S["genre_masks"], S["genre_info"] = build_genre_index(df)
    yield


app = FastAPI(title="Movie Recommender API", version="4.1", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict to your frontend URL after deployment
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Models ----------
class MovieCard(BaseModel):
    idx: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None
    genres: List[str] = []
    overview: Optional[str] = None


class RecItem(BaseModel):
    score: float
    movie: MovieCard


class SearchBundle(BaseModel):
    query: str
    movie_details: MovieCard
    tfidf_recommendations: List[RecItem]
    genre_recommendations: List[MovieCard]


class GenreInfo(BaseModel):
    name: str
    count: int
    cover_url: Optional[str] = None


class DiscoverPage(BaseModel):
    genre: str
    sort: str
    page: int
    limit: int
    total: int
    has_more: bool
    results: List[MovieCard]


# ---------- Helpers ----------
def parse_genres(s: str) -> List[str]:
    found = [(str(s).find(g), g) for g in GENRES if g in str(s)]
    return [g for _, g in sorted(found)]


def card(i: int) -> MovieCard:
    df = S["df"]
    row = df.iloc[i]
    pp = row["poster_path"] if "poster_path" in df.columns else None
    rd = row["release_date"] if "release_date" in df.columns else None
    return MovieCard(
        idx=int(i),
        title=str(row["title"]),
        poster_url=f"{IMG_BASE}{pp}" if isinstance(pp, str) and pp else None,
        release_date=rd if isinstance(rd, str) else None,
        vote_average=float(row["vote_average"]),
        genres=parse_genres(row["genres"]),
        overview=str(row["overview"]) or None,
    )


def find_idx(title: str) -> int:
    key = title.strip().lower()
    m = S["title_to_idx"]
    if key in m:
        return m[key]
    # fallback: most popular title containing the query
    df = S["df"]
    hits = df[df["title_lower"].str.contains(key, regex=False)]
    if hits.empty:
        raise HTTPException(404, f"Title not found: '{title}'")
    return int(df.index.get_loc(hits["popularity"].idxmax()))


def tfidf_recs(idx: int, top_n: int) -> List[RecItem]:
    tm = S["tfidf_matrix"]
    # TF-IDF rows are L2-normalized, so dot product == cosine similarity
    scores = (tm @ tm[idx].T).toarray().ravel()
    scores[idx] = -1
    top = np.argsort(-scores)[:top_n]
    return [RecItem(score=float(scores[i]), movie=card(int(i))) for i in top]


def genre_recs(idx: int, limit: int) -> List[MovieCard]:
    df = S["df"]
    gl = parse_genres(df.iloc[idx]["genres"])
    if not gl:
        return []
    pool = df[df["genres"].str.contains(gl[0], regex=False)]
    pool = pool.sort_values("popularity", ascending=False)
    ids = [df.index.get_loc(i) for i in pool.index[: limit + 1]]
    return [card(i) for i in ids if i != idx][:limit]


# ---------- Routes ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/home", response_model=List[MovieCard])
def home(category: str = Query("popular"), limit: int = Query(24, ge=1, le=50)):
    df = S["df"]
    if category == "popular":
        sub = df.sort_values("popularity", ascending=False)
    elif category == "top_rated":
        pool = df[df["vote_count"] >= 500] if "vote_count" in df.columns \
            else df[df["popularity"] >= 5]
        sub = pool.sort_values("vote_average", ascending=False)
    else:
        raise HTTPException(400, "category must be 'popular' or 'top_rated'")
    return [card(df.index.get_loc(i)) for i in sub.index[:limit]]


@app.get("/genres", response_model=List[GenreInfo])
def genres():
    """Every genre that has movies, with a movie count and a cover poster."""
    return S["genre_info"]


@app.get("/discover", response_model=DiscoverPage)
def discover(genre: str = Query(..., min_length=1),
             sort: str = Query("popular"),
             page: int = Query(1, ge=1),
             limit: int = Query(24, ge=1, le=60)):
    """Movies of one genre, sorted, one page at a time."""
    name = next((g for g in S["genre_masks"] if g.lower() == genre.strip().lower()), None)
    if name is None:
        raise HTTPException(404, f"Unknown genre: '{genre}'")
    if sort not in SORTS:
        raise HTTPException(400, "sort must be 'popular', 'top_rated' or 'newest'")

    df = S["df"]
    sub = df[S["genre_masks"][name]]

    def votes_at_least(frame: pd.DataFrame, n: int) -> pd.DataFrame:
        if "vote_count" not in frame.columns:
            return frame
        v = pd.to_numeric(frame["vote_count"], errors="coerce").fillna(0)
        return frame[v >= n]

    if sort == "popular":
        sub = sub.sort_values("popularity", ascending=False)
    elif sort == "top_rated":
        # Needs enough votes, so a movie with one 10/10 vote doesn't win.
        sub = votes_at_least(sub, 100).sort_values("vote_average", ascending=False)
    else:  # newest: already released, and with a few votes so it is a real listing
        sub = votes_at_least(sub, 5)
        rd = sub["release_date"].astype(str)
        keep = (rd.str.len() == 10) & (rd <= date.today().isoformat())
        sub = sub.loc[rd[keep].sort_values(ascending=False).index]

    total = int(len(sub))
    start = (page - 1) * limit
    ids = sub.index[start:start + limit]
    return DiscoverPage(
        genre=name,
        sort=sort,
        page=page,
        limit=limit,
        total=total,
        has_more=start + limit < total,
        results=[card(df.index.get_loc(i)) for i in ids],
    )


@app.get("/search", response_model=List[MovieCard])
def search(query: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=50)):
    df = S["df"]
    hits = df[df["title_lower"].str.contains(query.strip().lower(), regex=False)]
    hits = hits.sort_values("popularity", ascending=False).head(limit)
    return [card(df.index.get_loc(i)) for i in hits.index]


# This route must come before /movie/{idx}, or "search" is read as a movie number.
@app.get("/movie/search", response_model=SearchBundle)
def search_bundle(query: str = Query(..., min_length=1),
                  tfidf_top_n: int = Query(12, ge=1, le=30),
                  genre_limit: int = Query(12, ge=1, le=30)):
    idx = find_idx(query)
    return SearchBundle(
        query=query,
        movie_details=card(idx),
        tfidf_recommendations=tfidf_recs(idx, tfidf_top_n),
        genre_recommendations=genre_recs(idx, genre_limit),
    )


@app.get("/movie/{idx}", response_model=MovieCard)
def movie_by_idx(idx: int):
    if not (0 <= idx < len(S["df"])):
        raise HTTPException(404, "Invalid movie index")
    return card(idx)


@app.get("/recommend/tfidf", response_model=List[RecItem])
def recommend_tfidf(title: str = Query(..., min_length=1), top_n: int = Query(10, ge=1, le=50)):
    return tfidf_recs(find_idx(title), top_n)


@app.get("/recommend/genre", response_model=List[MovieCard])
def recommend_genre(title: str = Query(..., min_length=1), limit: int = Query(12, ge=1, le=50)):
    return genre_recs(find_idx(title), limit)