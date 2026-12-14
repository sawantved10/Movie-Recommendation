/* =====================================================================
   api.js
   Every request to the backend goes through this file.
   Pages call CM.api.home(), CM.api.search(), and so on. They never
   build URLs themselves, so changing the backend later is easy.
   ===================================================================== */
(function () {
  "use strict";
  window.CM = window.CM || {};

  class ApiError extends Error {
    constructor(message, kind) {
      super(message);
      this.name = "ApiError";
      this.kind = kind; // "network" | "notfound" | "server"
    }
  }

  async function get(path, params = {}) {
    const url = new URL(CM.config.API_BASE + path);
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== "") {
        url.searchParams.set(key, value);
      }
    });

    let res;
    try {
      res = await fetch(url, { headers: { Accept: "application/json" } });
    } catch (_) {
      // fetch() only throws when the server cannot be reached at all.
      throw new ApiError("Can't reach the backend. Is uvicorn running?", "network");
    }

    if (!res.ok) {
      let detail = `Request failed (HTTP ${res.status})`;
      try {
        const body = await res.json();
        if (body.detail) {
          detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        }
      } catch (_) {}
      throw new ApiError(detail, res.status === 404 ? "notfound" : "server");
    }

    return res.json();
  }

  CM.ApiError = ApiError;

  CM.api = {
    get,
    home: (category = "popular", limit = 24) => get("/home", { category, limit }),
    search: (query, limit = 24) => get("/search", { query, limit }),
    movie: (idx) => get(`/movie/${idx}`),
    tfidf: (title, topN = 12) => get("/recommend/tfidf", { title, top_n: topN }),
    genre: (title, limit = 12) => get("/recommend/genre", { title, limit }),
    genres: () => get("/genres"),
    discover: (genre, sort = "popular", page = 1, limit = 24) =>
      get("/discover", { genre, sort, page, limit }),
  };
})();