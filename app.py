import os

import requests
import streamlit as st

# =============================
# CONFIG
# =============================
# Local by default. After deployment, set API_BASE to your hosted backend URL.
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# =============================
# STYLES
# =============================
st.markdown(
    """
<style>
.block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 1400px; }
.small-muted { color:#6b7280; font-size: 0.92rem; }
.movie-title { font-size: 0.9rem; line-height: 1.15rem; height: 2.3rem; overflow: hidden; }
.card { border: 1px solid rgba(128,128,128,0.25); border-radius: 16px; padding: 14px; }
</style>
""",
    unsafe_allow_html=True,
)

# =============================
# STATE + ROUTING
# =============================
if "view" not in st.session_state:
    st.session_state.view = "home"  # home | details
if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = None

qp_view = st.query_params.get("view")
qp_id = st.query_params.get("id")
if qp_view in ("home", "details"):
    st.session_state.view = qp_view
if qp_id:
    try:
        st.session_state.selected_idx = int(qp_id)
        st.session_state.view = "details"
    except ValueError:
        pass


def goto_home():
    st.session_state.view = "home"
    st.query_params["view"] = "home"
    if "id" in st.query_params:
        del st.query_params["id"]
    st.rerun()


def goto_details(idx: int):
    st.session_state.view = "details"
    st.session_state.selected_idx = int(idx)
    st.query_params["view"] = "details"
    st.query_params["id"] = str(int(idx))
    st.rerun()


# =============================
# API HELPERS
# =============================
@st.cache_data(ttl=60)
def api_get_json(path: str, params: dict | None = None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=25)
        if r.status_code >= 400:
            return None, f"HTTP {r.status_code}: {r.text[:300]}"
        return r.json(), None
    except Exception as e:
        return None, f"Request failed: {e}"


def poster_grid(cards, cols=6, key_prefix="grid"):
    """cards: list of MovieCard dicts from the API (idx, title, poster_url, ...)."""
    if not cards:
        st.info("No movies to show.")
        return

    rows = (len(cards) + cols - 1) // cols
    n = 0
    for r in range(rows):
        colset = st.columns(cols)
        for c in range(cols):
            if n >= len(cards):
                break
            m = cards[n]
            n += 1

            idx = m.get("idx")
            title = m.get("title", "Untitled")
            poster = m.get("poster_url")

            with colset[c]:
                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.write("🖼️ No poster")

                if st.button("Open", key=f"{key_prefix}_{r}_{c}_{idx}"):
                    if idx is not None:
                        goto_details(idx)

                st.markdown(
                    f"<div class='movie-title'>{title}</div>", unsafe_allow_html=True
                )


def tfidf_items_to_cards(items):
    """API returns [{score, movie:{...}}]; flatten to plain cards."""
    return [x["movie"] for x in (items or []) if x.get("movie")]


def suggestion_label(m: dict) -> str:
    year = (m.get("release_date") or "")[:4]
    return f"{m['title']} ({year})" if year else m["title"]


# =============================
# SIDEBAR
# =============================
with st.sidebar:
    st.markdown("## 🎬 Menu")
    if st.button("🏠 Home"):
        goto_home()

    st.markdown("---")
    st.markdown("### 🏠 Home Feed")
    home_category = st.selectbox("Category", ["popular", "top_rated"], index=0)
    grid_cols = st.slider("Grid columns", 4, 8, 6)

# =============================
# HEADER
# =============================
st.title("🎬 Movie Recommender")
st.markdown(
    "<div class='small-muted'>Type keyword → suggestions + matching results → open → details + recommendations</div>",
    unsafe_allow_html=True,
)
st.divider()

# ==========================================================
# VIEW: HOME
# ==========================================================
if st.session_state.view == "home":
    typed = st.text_input(
        "Search by movie title (keyword)", placeholder="Type: avenger, batman, love..."
    )

    st.divider()

    # SEARCH MODE
    if typed.strip():
        if len(typed.strip()) < 2:
            st.caption("Type at least 2 characters for suggestions.")
        else:
            cards, err = api_get_json(
                "/search", params={"query": typed.strip(), "limit": 24}
            )

            if err or cards is None:
                st.error(f"Search failed: {err}")
            elif not cards:
                st.info("No movies found. Try another keyword.")
            else:
                # Dropdown suggestions (top 10)
                suggestions = {suggestion_label(m): m["idx"] for m in cards[:10]}
                labels = ["-- Select a movie --"] + list(suggestions.keys())
                selected = st.selectbox("Suggestions", labels, index=0)
                if selected != "-- Select a movie --":
                    goto_details(suggestions[selected])

                st.markdown("### Results")
                poster_grid(cards, cols=grid_cols, key_prefix="search_results")

        st.stop()

    # HOME FEED MODE
    st.markdown(f"### 🏠 Home — {home_category.replace('_', ' ').title()}")

    home_cards, err = api_get_json(
        "/home", params={"category": home_category, "limit": 24}
    )
    if err or not home_cards:
        st.error(f"Home feed failed: {err or 'Unknown error'}")
        st.stop()

    poster_grid(home_cards, cols=grid_cols, key_prefix="home_feed")

# ==========================================================
# VIEW: DETAILS
# ==========================================================
elif st.session_state.view == "details":
    idx = st.session_state.selected_idx
    if idx is None:
        st.warning("No movie selected.")
        if st.button("← Back to Home"):
            goto_home()
        st.stop()

    a, b = st.columns([3, 1])
    with a:
        st.markdown("### 📄 Movie Details")
    with b:
        if st.button("← Back to Home"):
            goto_home()

    data, err = api_get_json(f"/movie/{idx}")
    if err or not data:
        st.error(f"Could not load details: {err or 'Unknown error'}")
        st.stop()

    left, right = st.columns([1, 2.4], gap="large")

    with left:
        if data.get("poster_url"):
            st.image(data["poster_url"], use_container_width=True)
        else:
            st.write("🖼️ No poster")

    with right:
        st.markdown(f"## {data.get('title', '')}")
        release = data.get("release_date") or "-"
        genres = ", ".join(data.get("genres") or []) or "-"
        rating = data.get("vote_average")
        st.markdown(
            f"<div class='small-muted'>Release: {release}</div>", unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='small-muted'>Genres: {genres}</div>", unsafe_allow_html=True
        )
        if rating:
            st.markdown(
                f"<div class='small-muted'>Rating: ⭐ {rating}</div>",
                unsafe_allow_html=True,
            )
        st.markdown("---")
        st.markdown("### Overview")
        st.write(data.get("overview") or "No overview available.")

    st.divider()
    st.markdown("### ✅ Recommendations")

    title = (data.get("title") or "").strip()
    if not title:
        st.warning("No title available to compute recommendations.")
        st.stop()

    # TF-IDF recommendations (content-based, from your Colab model)
    tfidf_items, err_t = api_get_json(
        "/recommend/tfidf", params={"title": title, "top_n": 12}
    )
    st.markdown("#### 🔎 Similar Movies (TF-IDF)")
    if err_t or not tfidf_items:
        st.info("No similar movies available right now.")
    else:
        poster_grid(
            tfidf_items_to_cards(tfidf_items),
            cols=grid_cols,
            key_prefix="details_tfidf",
        )

    # Genre recommendations
    genre_cards, err_g = api_get_json(
        "/recommend/genre", params={"title": title, "limit": 12}
    )
    st.markdown("#### 🎭 More Like This (Genre)")
    if err_g or not genre_cards:
        st.info("No genre recommendations available right now.")
    else:
        poster_grid(genre_cards, cols=grid_cols, key_prefix="details_genre")