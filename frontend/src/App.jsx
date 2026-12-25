import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

/* ==========================================================
   KAIRO — frontend
   Backend contract (inspected from main.py + the previous App.jsx):
     GET /api/health                -> { status, catalogue_count, ... }
     GET /api/anime/search?q=       -> { query, count, results: [anime] }
     GET /api/anime/{anime_id}      -> anime object
   Anime field names are not fixed in the backend, so every field is read
   through the tolerant adapters in the "Data adapters" section below.
   ========================================================== */

const API_BASE = "http://127.0.0.1:8000/api";

/**
 * Optional endpoints. They are null because the backend does not expose them
 * yet, so the UI shows an honest "not connected" state and never calls an
 * invented URL. When an endpoint exists, set the template ("{id}" is replaced
 * with the anime id). The endpoint must return a list (or { results|data|items|
 * anime|recommendations|similar|watch_order|entries: [...] }) of anime objects.
 *   watchOrder: `${API_BASE}/anime/{id}/watch-order`
 *   similar:    `${API_BASE}/anime/{id}/similar`
 */
const FEATURE_ENDPOINTS = {
  watchOrder: `${API_BASE}/anime/{id}/watch-order`,
  similar: `${API_BASE}/anime/{id}/similar`,
};

/* ==========================================================
   Cinematic background system
   ----------------------------------------------------------
   Each theme is matched by MAL id first (exact) and then by normalised title
   (exact match or "alias + space" prefix, so "Overlord III" matches
   "overlord" but "Overlord-like" never does). To add an anime, append an entry.
   To add real footage later, drop files in /public/backgrounds and set
   media.video (.webm/.mp4) and/or media.image. Until then the CSS scene renders.
   ========================================================== */

const DEFAULT_THEME = {
  id: "default",
  scene: "default",
  accent: "#8b6cff",
  accent2: "#d3344f",
  malIds: [],
  titles: [],
  media: { video: null, image: null },
};

const BACKGROUND_THEMES = [
  {
    id: "one-piece",
    scene: "ocean",
    accent: "#2ee6a0",
    accent2: "#4cc9ff",
    malIds: [21],
    titles: ["one piece"],
    media: { video: null, image: null }, // e.g. "/backgrounds/one-piece.webm"
  },
  {
    id: "overlord",
    scene: "nazarick",
    accent: "#8b6cff",
    accent2: "#d4af61",
    malIds: [29803],
    titles: ["overlord"],
    media: { video: null, image: null },
  },
  {
    id: "eminence-in-shadow",
    scene: "shadow",
    accent: "#7b5cff",
    accent2: "#d3344f",
    malIds: [48316],
    titles: [
      "the eminence in shadow",
      "eminence in shadow",
      "kage no jitsuryokusha ni naritakute",
    ],
    media: { video: null, image: null },
  },
  {
    id: "tensura",
    scene: "mystic",
    accent: "#a06bff",
    accent2: "#4cc9ff",
    malIds: [37430],
    titles: [
      "that time i got reincarnated as a slime",
      "tensei shitara slime datta ken",
      "tensura",
    ],
    media: { video: null, image: null },
  },
];

function resolveTheme(anime) {
  if (!anime) return DEFAULT_THEME;
  const id = anime.id != null ? String(anime.id) : null;
  if (id) {
    const byId = BACKGROUND_THEMES.find((t) => t.malIds.some((m) => String(m) === id));
    if (byId) return byId;
  }
  const names = (anime.allTitles || []).map(normalizeKey).filter(Boolean);
  const byTitle = BACKGROUND_THEMES.find((t) =>
    t.titles.some((alias) => names.some((n) => n === alias || n.startsWith(`${alias} `)))
  );
  return byTitle || DEFAULT_THEME;
}

/* ==========================================================
   Discovery, movie and art configuration
   `all` is a list of term groups: an anime matches when, for every group,
   at least one term appears in its genres or tags.
   ========================================================== */

const DISCOVERY_CATEGORIES = [
  { id: "isekai", label: "Isekai", accent: "#8b6cff", all: [["isekai"]] },
  { id: "revenge", label: "Revenge", accent: "#d3344f", all: [["revenge"]] },
  { id: "kingdom", label: "Kingdom building", accent: "#d4af61", all: [["kingdom building", "kingdom"]] },
  { id: "politics", label: "Politics", accent: "#4cc9ff", all: [["politic"]] },
  { id: "war", label: "War", accent: "#d3344f", all: [["war", "military"]] },
  { id: "magic", label: "Magic", accent: "#a06bff", all: [["magic"]] },
  { id: "dark-fantasy", label: "Dark fantasy", accent: "#7b5cff", all: [["dark fantasy"]] },
  { id: "adventure", label: "Adventure", accent: "#2ee6a0", all: [["adventure"]] },
  { id: "psychological", label: "Psychological", accent: "#4cc9ff", all: [["psychological"]] },
  { id: "action", label: "Action", accent: "#d3344f", all: [["action"]] },
  { id: "romance", label: "Romance", accent: "#e0709a", all: [["romance"]] },
  { id: "comedy", label: "Comedy", accent: "#d4af61", all: [["comedy"]] },
  { id: "mystery", label: "Mystery", accent: "#8b6cff", all: [["mystery"]] },
];

const MOVIE_CATEGORIES = [
  { id: "romance", label: "Romance", all: [["romance"]] },
  { id: "rom-com", label: "Rom-com", all: [["romance"], ["comedy"]] },
  { id: "mystery", label: "Mystery", all: [["mystery"]] },
  { id: "thriller", label: "Thriller", all: [["thriller"]] },
  { id: "fantasy", label: "Fantasy", all: [["fantasy"]] },
  { id: "action", label: "Action", all: [["action"]] },
  { id: "slice-of-life", label: "Slice of life", all: [["slice of life"]] },
];

const ART_COLLECTIONS = [
  {
    id: "all",
    label: "All artwork",
    rule: "Every title loaded this session that has a poster.",
    test: () => true,
  },
  {
    id: "ghibli",
    label: "Studio Ghibli",
    rule: "Studio name contains “Ghibli”.",
    test: (a) => a.studios.some((s) => /ghibli/i.test(s)),
  },
  {
    id: "movies",
    label: "Beautiful anime movies",
    rule: "Movies with a score of 8.0 or higher.",
    test: (a) => isMovie(a) && a.scoreValue != null && a.scoreValue >= 8,
  },
  {
    id: "landscapes",
    label: "Cinematic landscapes",
    rule: "Genre or tag mentions scenery or landscapes.",
    test: (a) => matchesGroups(a, [["scenery", "landscape"]]),
  },
  {
    id: "dark-fantasy",
    label: "Dark fantasy",
    rule: "Genre or tag mentions dark fantasy.",
    test: (a) => matchesGroups(a, [["dark fantasy"]]),
  },
  {
    id: "atmospheric",
    label: "Atmospheric anime",
    rule: "Genre or tag mentions atmosphere.",
    test: (a) => matchesGroups(a, [["atmospheric"]]),
  },
  {
    id: "stunning",
    label: "Visually stunning anime",
    rule: "Score of 8.5 or higher.",
    test: (a) => a.scoreValue != null && a.scoreValue >= 8.5,
  },
];

const NAV_ITEMS = [
  { id: "home", label: "Home" },
  { id: "discovery", label: "Discover" },
  { id: "movies", label: "Movies" },
  { id: "art", label: "Gallery" },
];

/* ==========================================================
   Data adapters
   ========================================================== */

const isBlank = (v) =>
  v === null ||
  v === undefined ||
  (typeof v === "string" && v.trim() === "") ||
  (Array.isArray(v) && v.length === 0);

function pick(obj, keys) {
  if (!obj) return null;
  for (const key of keys) {
    const value = obj[key];
    if (!isBlank(value)) return value;
  }
  return null;
}

function normalizeKey(value) {
  return String(value ?? "")
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function toText(value) {
  if (isBlank(value)) return "";
  if (typeof value === "string" || typeof value === "number") return String(value).trim();
  if (typeof value === "object") {
    const named = value.name ?? value.title ?? value.label;
    return named ? String(named).trim() : "";
  }
  return "";
}

function uniqueStrings(items) {
  const seen = new Set();
  const out = [];
  for (const raw of items) {
    const text = String(raw ?? "").trim();
    const key = text.toLowerCase();
    if (text && !seen.has(key)) {
      seen.add(key);
      out.push(text);
    }
  }
  return out;
}

/** Lists such as genres/tags/studios: arrays, objects, or delimited strings. */
function toList(value) {
  if (isBlank(value)) return [];
  if (Array.isArray(value)) return uniqueStrings(value.map(toText));
  if (typeof value === "string") return uniqueStrings(value.split(/[,;|]/));
  if (typeof value === "object") return uniqueStrings(Object.values(value).map(toText));
  return [String(value)];
}

/** Title lists: only split strings on ; or | because titles may contain commas. */
function toTitleList(value) {
  if (isBlank(value)) return [];
  if (Array.isArray(value)) return uniqueStrings(value.map(toText));
  if (typeof value === "string") return uniqueStrings(value.split(/[;|]/));
  return [];
}

const IMAGE_SUBKEYS = ["large_image_url", "image_url", "large", "medium", "small", "url", "webp", "jpg", "jpeg", "png"];

function resolveImage(value, depth = 0) {
  if (isBlank(value) || depth > 4) return null;
  if (typeof value === "string") {
    const s = value.trim();
    return /^(https?:)?\/\//i.test(s) || s.startsWith("data:image/") ? s : null;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      const found = resolveImage(item, depth + 1);
      if (found) return found;
    }
    return null;
  }
  if (typeof value === "object") {
    for (const key of IMAGE_SUBKEYS) {
      if (key in value) {
        const found = resolveImage(value[key], depth + 1);
        if (found) return found;
      }
    }
    for (const nested of Object.values(value)) {
      const found = resolveImage(nested, depth + 1);
      if (found) return found;
    }
  }
  return null;
}

function parseStructuredValue(value) {
  if (typeof value !== "string") return value;
  const trimmed = value.trim();
  if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) return value;
  try {
    return JSON.parse(trimmed);
  } catch {
    return value;
  }
}

function extractImage(raw) {
  const preferred = ["poster_url", "poster", "image_url", "image", "cover_image", "cover", "picture", "thumbnail", "images"];
  for (const key of preferred) {
    const found = resolveImage(parseStructuredValue(raw[key]));
    if (found) return found;
  }
  for (const key of Object.keys(raw)) {
    if (/image|poster|cover|picture|thumb/i.test(key) && !/trailer/i.test(key)) {
      const found = resolveImage(raw[key]);
      if (found) return found;
    }
  }
  return null;
}

function extractTrailer(raw) {
  const direct = pick(raw, ["trailer_url", "trailer_link", "trailer"]);
  let url = null;
  if (typeof direct === "string") url = direct;
  else if (direct && typeof direct === "object") url = pick(direct, ["url", "watch_url", "embed_url"]);
  if (typeof url === "string" && /^https:\/\//i.test(url.trim())) return url.trim();

  const ytCandidate =
    pick(raw, ["trailer_youtube_id", "youtube_id"]) ??
    (direct && typeof direct === "object" ? direct.youtube_id : null);
  if (typeof ytCandidate === "string" && /^[\w-]{11}$/.test(ytCandidate.trim())) {
    return `https://www.youtube.com/watch?v=${ytCandidate.trim()}`;
  }
  return null;
}

function toNumber(value) {
  if (isBlank(value)) return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function normalizeAnime(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;

  const rawId = pick(raw, ["mal_id", "anime_id", "id"]);
  const alternateTitleList = toTitleList(
    parseStructuredValue(raw.master_alternate_titles)
  );

  const title =
    toText(pick(raw, ["english_title", "title_english"])) ||
    alternateTitleList[0] ||
    toText(pick(raw, ["master_title", "offline_title", "primary_title", "title"])) ||
    "Untitled";

  const altPool = [
    raw.english_title,
    raw.title_english,
    raw.japanese_title,
    raw.native_title,
    raw.title_english,
    raw.title_japanese,
    raw.offline_title,
    raw.master_title,
    ...alternateTitleList,
    raw.primary_title,
    raw.title,
    ...toTitleList(raw.synonyms),
    ...toTitleList(raw.title_synonyms),
    ...toTitleList(raw.aliases),
    ...toTitleList(raw.alternate_titles),
    ...toTitleList(raw.alt_titles),
  ].map(toText);

  const titleKey = normalizeKey(title);
  const seenAlt = new Set([titleKey]);
  const altTitles = [];
  for (const candidate of altPool) {
    const key = normalizeKey(candidate);
    if (candidate && key && !seenAlt.has(key)) {
      seenAlt.add(key);
      altTitles.push(candidate);
    }
  }

  const scoreValue = toNumber(pick(raw, ["score", "mean_score", "mean", "average_score", "rating_score", "mal_score"]));
  const episodes = toNumber(pick(raw, ["episodes", "episode_count", "num_episodes", "master_episodes"]));
  const genres = toList(pick(raw, ["genres", "genre", "master_genres"]));
  const genreKeys = new Set(genres.map((g) => g.toLowerCase()));
  const tags = toList(pick(raw, ["tags", "themes", "tag_list"])).filter((t) => !genreKeys.has(t.toLowerCase()));

  return {
    id: rawId != null ? String(rawId) : null,
    title,
    altTitles,
    allTitles: [title, ...altTitles],
    year: toText(pick(raw, ["release_year", "master_year", "year", "start_year"])),
    format: toText(pick(raw, ["master_type", "offline_type", "format_group", "type", "format"])),
    episodes,
    scoreValue,
    score: scoreValue != null ? scoreValue.toFixed(2) : "",
    status: toText(pick(raw, ["status", "airing_status", "master_status"])),
    studios: toList(pick(raw, ["studios", "studio", "studio_names", "animation_studio"])),
    genres,
    tags,
    synopsis: toText(pick(raw, ["synopsis_raw", "synopsis", "description"])),
    image: extractImage(raw),
    trailer: extractTrailer(raw),
    relation: toText(pick(raw, ["relation", "relation_type", "relationship"])),
  };
}

const EMPTY_ANIME = normalizeAnime({ title: "Loading" });

function normalizeResults(data) {
  if (Array.isArray(data)) return data;
  const keys = ["results", "data", "items", "anime", "recommendations", "similar", "watch_order", "entries"];
  for (const key of keys) {
    if (Array.isArray(data?.[key])) return data[key];
  }
  return [];
}

/** Merge two normalised records; non-blank values from `next` win. */
function mergeAnime(prev, next) {
  if (!prev) return next;
  const merged = { ...prev };
  for (const [key, value] of Object.entries(next)) {
    if (!isBlank(value) && value !== null) merged[key] = value;
  }
  merged.allTitles = uniqueStrings([...(next.allTitles || []), ...(prev.allTitles || [])]);
  return merged;
}

function isMovie(anime) {
  return /movie/i.test(anime.format || "");
}

function matchesGroups(anime, groups) {
  const blob = [...anime.genres, ...anime.tags].map((s) => s.toLowerCase());
  if (blob.length === 0) return false;
  return groups.every((group) => group.some((term) => blob.some((entry) => entry.includes(term))));
}

function initials(title) {
  return String(title || "?")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0])
    .join("")
    .toUpperCase();
}

function describeError(err) {
  if (err?.message?.startsWith("HTTP")) {
    return `The KAIRO server answered with an error (${err.message.replace("HTTP ", "status ")}).`;
  }
  return "Can't reach the KAIRO server. Start the backend on 127.0.0.1:8000 and try again.";
}

/* ==========================================================
   Hooks
   ========================================================== */

function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(
    () => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
  );
  useEffect(() => {
    if (!window.matchMedia) return undefined;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const handler = (e) => setReduced(e.matches);
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, []);
  return reduced;
}

/** Fetches a list from an optional endpoint template. Idle ("disabled") when the template is null. */
function useOptionalList(template, id) {
  const [state, setState] = useState({ status: "disabled", items: [], error: "" });

  useEffect(() => {
    if (!template || id == null) {
      setState({ status: "disabled", items: [], error: "" });
      return undefined;
    }
    const controller = new AbortController();
    setState({ status: "loading", items: [], error: "" });
    fetch(template.replace("{id}", encodeURIComponent(String(id))), { signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        const items = normalizeResults(data).map(normalizeAnime).filter(Boolean);
        setState({ status: "success", items, error: "" });
      })
      .catch((err) => {
        if (err.name === "AbortError") return;
        setState({ status: "error", items: [], error: describeError(err) });
      });
    return () => controller.abort();
  }, [template, id]);

  return state;
}

/* ==========================================================
   Presentational building blocks
   ========================================================== */

function Embers({ count = 14 }) {
  return (
    <div className="embers" aria-hidden="true">
      {Array.from({ length: count }).map((_, i) => (
        <span
          key={i}
          style={{
            left: `${(i * 37 + 11) % 100}%`,
            width: `${2 + (i % 3)}px`,
            height: `${2 + (i % 3)}px`,
            animationDelay: `${-((i * 1.7) % 12)}s`,
            animationDuration: `${12 + (i % 5) * 3}s`,
          }}
        />
      ))}
    </div>
  );
}

function PosterImage({ src, title, className = "" }) {
  const [failed, setFailed] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const imgRef = useRef(null);

  useEffect(() => {
    setFailed(false);
    setLoaded(false);
  }, [src]);

  useEffect(() => {
    const img = imgRef.current;
    if (img && img.complete && img.naturalWidth > 0) setLoaded(true);
  }, [src, failed]);

  const showImage = src && !failed;
  return (
    <div className={`poster ${loaded ? "is-loaded" : ""} ${className}`}>
      <div className="poster-fallback" aria-hidden="true">
        <span>{initials(title)}</span>
      </div>
      {showImage && (
        <img
          ref={imgRef}
          src={src}
          alt={`${title} poster`}
          loading="lazy"
          decoding="async"
          referrerPolicy="no-referrer"
          onLoad={() => setLoaded(true)}
          onError={() => setFailed(true)}
        />
      )}
    </div>
  );
}

const AnimeCard = memo(function AnimeCard({ anime, index, onOpen }) {
  const meta = [anime.format, anime.year].filter(Boolean).join(" · ");
  return (
    <li className="card-item" style={{ "--i": index }}>
      <button
        type="button"
        className="anime-card"
        onClick={() => onOpen(anime)}
        disabled={anime.id == null}
        aria-label={`Open ${anime.title}${meta ? `, ${meta}` : ""}`}
      >
        <PosterImage src={anime.image} title={anime.title} />
        <span className="card-meta">
          <strong className="card-title">{anime.title}</strong>
          {meta && <span className="card-sub">{meta}</span>}
        </span>
      </button>
    </li>
  );
});

function CardGrid({ items, onOpen }) {
  return (
    <ul className="grid">
      {items.map((anime, index) => (
        <AnimeCard key={anime.id ?? `${anime.title}-${index}`} anime={anime} index={index} onOpen={onOpen} />
      ))}
    </ul>
  );
}

function SkeletonGrid({ count = 8 }) {
  return (
    <ul className="grid" aria-hidden="true">
      {Array.from({ length: count }).map((_, i) => (
        <li key={i} className="card-item">
          <div className="skeleton skeleton-poster" />
          <div className="skeleton skeleton-line" />
          <div className="skeleton skeleton-line skeleton-line--short" />
        </li>
      ))}
    </ul>
  );
}

function Panel({ tone = "neutral", title, children, action }) {
  return (
    <div className={`panel panel--${tone}`} role={tone === "error" ? "alert" : undefined}>
      {title && <h3 className="panel-title">{title}</h3>}
      <p className="panel-text">{children}</p>
      {action}
    </div>
  );
}

function SectionHead({ kicker, title, id, note, aside }) {
  return (
    <div className="section-head">
      <div>
        {kicker && <p className="kicker">{kicker}</p>}
        <h2 className="section-title" id={id}>
          {title}
        </h2>
        {note && <p className="section-note">{note}</p>}
      </div>
      {aside}
    </div>
  );
}

function SearchBar({ id, value, onChange, onSubmit, onClear, loading, inputRef, placeholder = "Search anime titles" }) {
  return (
    <form
      className="searchbar"
      role="search"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <label htmlFor={id} className="sr-only">
        Search anime by title
      </label>
      <svg className="searchbar-icon" viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
        <circle cx="10.5" cy="10.5" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path d="M15.5 15.5 21 21" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
      <input
        id={id}
        ref={inputRef}
        type="text"
        autoComplete="off"
        spellCheck="false"
        enterKeyHint="search"
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
      />
      {value && (
        <button type="button" className="searchbar-clear" onClick={onClear} aria-label="Clear search">
          ×
        </button>
      )}
      <button type="submit" className="searchbar-go" disabled={loading || !value.trim()}>
        {loading ? "Searching…" : "Search"}
      </button>
    </form>
  );
}

/* ==========================================================
   Navigation
   ========================================================== */

function TopNav({ active, onNavigate, onSearch, health }) {
  return (
    <header className="topnav">
      <div className="topnav-inner">
        <button type="button" className="logo" onClick={() => onNavigate("home")} aria-label="KAIRO home">
          <span className="logo-mark" aria-hidden="true">
            刻
          </span>
          <span className="logo-word">KAIRO</span>
        </button>

        <nav className="nav-links" aria-label="Primary">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-link ${active === item.id ? "is-active" : ""}`}
              aria-current={active === item.id ? "page" : undefined}
              onClick={() => onNavigate(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="nav-actions">
          <span
            className={`health health--${health.status}`}
            title={
              health.status === "ok"
                ? "Connected to the KAIRO API"
                : health.status === "down"
                ? "The KAIRO API is not reachable"
                : "Checking the KAIRO API"
            }
          >
            <span className="health-dot" aria-hidden="true" />
            {health.status === "ok" ? "API online" : health.status === "down" ? "API offline" : "Connecting"}
          </span>
          <button type="button" className="nav-search" onClick={onSearch}>
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <circle cx="10.5" cy="10.5" r="6.5" fill="none" stroke="currentColor" strokeWidth="2" />
              <path d="M15.5 15.5 21 21" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            </svg>
            Search
          </button>
        </div>
      </div>
    </header>
  );
}

function MobileNav({ active, onNavigate, onSearch }) {
  return (
    <nav className="mobilenav" aria-label="Mobile">
      {NAV_ITEMS.map((item) => (
        <button
          key={item.id}
          type="button"
          className={`mobilenav-item ${active === item.id ? "is-active" : ""}`}
          aria-current={active === item.id ? "page" : undefined}
          onClick={() => onNavigate(item.id)}
        >
          {item.label}
        </button>
      ))}
      <button type="button" className="mobilenav-item" onClick={onSearch}>
        Search
      </button>
    </nav>
  );
}

/* ==========================================================
   Home
   ========================================================== */

function HeroArt() {
  return (
    <div className="hero-art" aria-hidden="true">
      <div className="hero-moon" />
      <svg className="hero-svg" viewBox="0 0 420 520" preserveAspectRatio="xMidYMax slice">
        <defs>
          <linearGradient id="kairoTower" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#241a48" />
            <stop offset="1" stopColor="#05060a" />
          </linearGradient>
          <linearGradient id="kairoSlash" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#2ee6a0" stopOpacity="0" />
            <stop offset="0.5" stopColor="#2ee6a0" />
            <stop offset="1" stopColor="#2ee6a0" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="kairoCrimson" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#d3344f" stopOpacity="0" />
            <stop offset="0.6" stopColor="#d3344f" />
            <stop offset="1" stopColor="#d3344f" stopOpacity="0" />
          </linearGradient>
        </defs>
        <g fill="url(#kairoTower)">
          <path d="M0 520V360l22-60 22 60v160z" />
          <path d="M60 520V250l18-90 18 90v270z" />
          <path d="M118 520V330l26-70 26 70v190z" />
          <path d="M232 520V300l20-110 20 110v220z" />
          <path d="M290 520V380l24-56 24 56v140z" />
          <path d="M352 520V270l22-96 22 96v250z" />
        </g>
        <line className="hero-slash" x1="40" y1="70" x2="390" y2="430" stroke="url(#kairoSlash)" strokeWidth="2" />
        <line className="hero-slash hero-slash--b" x1="120" y1="40" x2="400" y2="330" stroke="url(#kairoCrimson)" strokeWidth="1" />
      </svg>
      <span className="hero-kanji">刻</span>
      <div className="hero-fog hero-fog--a" />
      <div className="hero-fog hero-fog--b" />
      <Embers count={10} />
    </div>
  );
}

function Hero({ query, setQuery, onSubmit, onClear, loading, inputRef, health }) {
  return (
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero-copy">
        <h1 id="hero-title" className="hero-title">
          <span>Not just anime.</span>
          <span>Your next obsession.</span>
        </h1>
        <p className="hero-sub">
          Search the catalogue, open any title and step into its world. Every page has its own atmosphere.
        </p>
        <SearchBar
          id="hero-search"
          value={query}
          onChange={setQuery}
          onSubmit={onSubmit}
          onClear={onClear}
          loading={loading}
          inputRef={inputRef}
        />
        {health.status === "ok" && health.count != null && (
          <p className="hero-meta">{Number(health.count).toLocaleString()} titles in the catalogue</p>
        )}
      </div>
      <HeroArt />
    </section>
  );
}

function SearchResults({ search, onOpen, onClear, sectionRef }) {
  return (
    <section className="section" ref={sectionRef} aria-labelledby="results-title">
      <SectionHead
        kicker="Search results"
        id="results-title"
        title={`Results for “${search.term}”`}
        aside={
          <button type="button" className="btn btn--ghost" onClick={onClear}>
            Clear search
          </button>
        }
      />
      <div aria-live="polite">
        {search.status === "loading" && <SkeletonGrid />}
        {search.status === "error" && (
          <Panel tone="error" title="Search failed">
            {search.error}
          </Panel>
        )}
        {search.status === "success" && search.results.length === 0 && (
          <Panel title="No anime found">
            Nothing in the catalogue matches “{search.term}”. Check the spelling or try a shorter title.
          </Panel>
        )}
        {search.status === "success" && search.results.length > 0 && (
          <>
            <p className="result-count">
              {search.results.length} {search.results.length === 1 ? "result" : "results"}
            </p>
            <CardGrid items={search.results} onOpen={onOpen} />
          </>
        )}
      </div>
    </section>
  );
}

function DiscoverySection({ items, category, onSelect, onOpen }) {
  const active = DISCOVERY_CATEGORIES.find((c) => c.id === category) || null;
  const matches = useMemo(
    () => (active ? items.filter((a) => matchesGroups(a, active.all)) : []),
    [items, active]
  );

  return (
    <section
      className="section"
      aria-labelledby="discovery-title"
      style={active ? { "--accent": active.accent } : undefined}
    >
      <SectionHead
        kicker="Discovery"
        id="discovery-title"
        title="Start from a theme"
        note="A quick theme filter for titles already in your session. Open Discover for the full discovery workspace."
      />
      <div className="chips chips--lg" role="group" aria-label="Discovery themes">
        {DISCOVERY_CATEGORIES.map((c) => (
          <button
            key={c.id}
            type="button"
            className={`chip chip--pick ${category === c.id ? "is-active" : ""}`}
            style={{ "--chip": c.accent }}
            aria-pressed={category === c.id}
            onClick={() => onSelect(category === c.id ? null : c.id)}
          >
            {c.label}
          </button>
        ))}
      </div>

      {active && (
        <div className="discovery-panel" key={active.id}>
          <h3 className="discovery-title">{active.label}</h3>
          {matches.length > 0 ? (
            <CardGrid items={matches} onOpen={onOpen} />
          ) : (
            <Panel tone="dashed" title={`No ${active.label.toLowerCase()} anime loaded yet`}>
              Search for a few titles and any with this genre or tag will appear here. Browsing a whole genre
              straight from the catalogue needs a genre endpoint on the backend.
            </Panel>
          )}
        </div>
      )}
    </section>
  );
}

function RecentSection({ items, onOpen }) {
  if (items.length === 0) return null;
  return (
    <section className="section" aria-labelledby="recent-title">
      <SectionHead kicker="Your session" id="recent-title" title="Recently loaded" />
      <CardGrid items={items} onOpen={onOpen} />
    </section>
  );
}

function HomeView({
  query,
  setQuery,
  onSubmit,
  onClear,
  search,
  inputRef,
  resultsRef,
  health,
  items,
  category,
  onCategory,
  onOpen,
}) {
  const recent = useMemo(() => items.slice(-8).reverse(), [items]);
  return (
    <>
      <Hero
        query={query}
        setQuery={setQuery}
        onSubmit={onSubmit}
        onClear={onClear}
        loading={search.status === "loading"}
        inputRef={inputRef}
        health={health}
      />
      {search.status !== "idle" && (
        <SearchResults search={search} onOpen={onOpen} onClear={onClear} sectionRef={resultsRef} />
      )}
      <DiscoverySection items={items} category={category} onSelect={onCategory} onOpen={onOpen} />
      {search.status === "idle" && <RecentSection items={recent} onOpen={onOpen} />}
    </>
  );
}

/* ==========================================================
   Dedicated Discovery channel
   ========================================================== */

function DiscoveryView({ search, onSearch, onOpen, category, onCategory }) {
  const [discoveryQuery, setDiscoveryQuery] = useState(search.term || "");
  const active = DISCOVERY_CATEGORIES.find((item) => item.id === category) || null;

  useEffect(() => {
    if (search.status === "success" || search.status === "error") {
      setDiscoveryQuery(search.term || "");
    }
  }, [search.status, search.term]);

  const submit = () => {
    const term = discoveryQuery.trim();
    if (term) {
      onCategory(null);
      onSearch(term);
    }
  };

  const chooseTheme = (item) => {
    setDiscoveryQuery(item.label);
    onCategory(item.id);
    onSearch(item.label);
  };

  return (
    <div className="discovery-page">
      <PageHeader
        kicker="KAIRO / DISCOVERY ENGINE"
        title="Find your next world."
        text="Search by premise, mood, themes or story ideas. Discovery uses KAIRO's semantic catalogue search—not just the titles already opened in this session."
      >
        <SearchBar
          id="discovery-search"
          value={discoveryQuery}
          onChange={(value) => {
            setDiscoveryQuery(value);
            if (category) onCategory(null);
          }}
          onSubmit={submit}
          onClear={() => setDiscoveryQuery("")}
          loading={search.status === "loading"}
          placeholder="Try revenge, political intrigue, dark fantasy…"
        />
      </PageHeader>

      <section className="section section--tight discovery-themes" aria-label="Semantic discovery shortcuts">
        <SectionHead
          kicker="Start with a story direction"
          title="Explore by theme"
          note="Each theme launches a fresh semantic search across the catalogue."
        />
        <div className="chips chips--lg" role="group" aria-label="Story themes">
          {DISCOVERY_CATEGORIES.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`chip chip--pick ${category === item.id ? "is-active" : ""}`}
              style={{ "--chip": item.accent }}
              aria-pressed={category === item.id}
              disabled={search.status === "loading"}
              onClick={() => chooseTheme(item)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </section>

      <section className="section section--tight discovery-output" aria-live="polite" aria-busy={search.status === "loading"}>
        {search.status === "idle" && (
          <Panel tone="dashed" title="Your next story starts with a search">
            Search for a premise or choose a theme above. KAIRO will rank matching catalogue entries and show the results here.
          </Panel>
        )}

        {search.status === "loading" && (
          <>
            <div className="discovery-loading-copy">
              <span className="kicker">Searching the catalogue</span>
              <span>Finding stories related to “{search.term}”</span>
            </div>
            <SkeletonGrid count={5} />
          </>
        )}

        {search.status === "error" && (
          <Panel tone="error" title="Discovery search failed">
            {search.error}
          </Panel>
        )}

        {search.status === "success" && (
          <div className="discovery-search-results">
            <SectionHead
              kicker="Semantic matches"
              title={`Results for “${search.term}”`}
              note={`${search.results.length} matching catalogue ${search.results.length === 1 ? "entry" : "entries"}`}
            />
            {search.results.length > 0 ? (
              <CardGrid items={search.results} onOpen={onOpen} />
            ) : (
              <Panel tone="dashed" title="No matching titles found">
                Try a broader premise, a related theme, or a shorter phrase.
              </Panel>
            )}
          </div>
        )}
      </section>
    </div>
  );
}

/* ==========================================================
   Movies and art
   ========================================================== */

function PageHeader({ kicker, title, text, children }) {
  return (
    <header className="page-header">
      {kicker && <p className="kicker">{kicker}</p>}
      <h1 className="page-title">{title}</h1>
      <p className="page-text">{text}</p>
      {children}
    </header>
  );
}

function MoviesView({ items, search, onSearch, onOpen, category, onCategory }) {
  const [movieQuery, setMovieQuery] = useState("");
  const movies = useMemo(() => items.filter(isMovie), [items]);
  const active = MOVIE_CATEGORIES.find((c) => c.id === category) || null;

  const groups = useMemo(() => {
    if (active) return [{ c: active, list: movies.filter((m) => matchesGroups(m, active.all)) }];
    const list = MOVIE_CATEGORIES.map((c) => ({ c, list: movies.filter((m) => matchesGroups(m, c.all)) })).filter(
      (g) => g.list.length > 0
    );
    const other = movies.filter((m) => !MOVIE_CATEGORIES.some((c) => matchesGroups(m, c.all)));
    if (other.length > 0) list.push({ c: { id: "other", label: "Other movies" }, list: other });
    return list;
  }, [movies, active]);

  const submit = () => {
    if (movieQuery.trim()) onSearch(movieQuery);
  };

  return (
    <>
      <PageHeader
        kicker="Anime movies"
        title="Feature films, sorted by mood"
        text="Search a title to load it into the catalogue. Movies are filed under their genres as they arrive."
      >
        <SearchBar
          id="movies-search"
          value={movieQuery}
          onChange={setMovieQuery}
          onSubmit={submit}
          onClear={() => setMovieQuery("")}
          loading={search.status === "loading"}
          placeholder="Search for a movie title"
        />
      </PageHeader>

      <section className="section section--tight" aria-label="Movie categories">
        <div className="chips" role="group" aria-label="Movie categories">
          <button
            type="button"
            className={`chip chip--pick ${!active ? "is-active" : ""}`}
            aria-pressed={!active}
            onClick={() => onCategory("all")}
          >
            All movies
          </button>
          {MOVIE_CATEGORIES.map((c) => (
            <button
              key={c.id}
              type="button"
              className={`chip chip--pick ${category === c.id ? "is-active" : ""}`}
              aria-pressed={category === c.id}
              onClick={() => onCategory(c.id)}
            >
              {c.label}
            </button>
          ))}
        </div>
      </section>

      <div aria-live="polite">
        {search.status === "error" && (
          <section className="section section--tight">
            <Panel tone="error" title="Search failed">
              {search.error}
            </Panel>
          </section>
        )}
        {search.status === "loading" && (
          <section className="section section--tight">
            <SkeletonGrid count={4} />
          </section>
        )}
      </div>

      {movies.length === 0 && search.status !== "loading" && (
        <section className="section section--tight">
          <Panel tone="dashed" title="No movies loaded yet">
            Search for an anime movie above, or search any title that has a film. Only entries whose format is
            “Movie” are listed here.
          </Panel>
        </section>
      )}

      {movies.length > 0 &&
        groups.map(({ c, list }) => (
          <section className="section section--tight" key={c.id} aria-labelledby={`movies-${c.id}`}>
            <SectionHead id={`movies-${c.id}`} title={c.label} />
            {list.length > 0 ? (
              <CardGrid items={list} onOpen={onOpen} />
            ) : (
              <Panel tone="dashed" title={`No ${c.label.toLowerCase()} movies loaded`}>
                None of the loaded movies carry this genre yet.
              </Panel>
            )}
          </section>
        ))}
    </>
  );
}

function ArtView({ items, search, onSearch, onOpen, collection, onCollection }) {
  const [artQuery, setArtQuery] = useState("");
  const active = ART_COLLECTIONS.find((c) => c.id === collection) || ART_COLLECTIONS[0];
  const withArt = useMemo(() => items.filter((a) => a.image), [items]);
  const shown = useMemo(() => withArt.filter(active.test), [withArt, active]);

  const submit = () => {
    if (artQuery.trim()) onSearch(artQuery);
  };

  return (
    <>
      <PageHeader
        kicker="Anime art"
        title="Frames worth pausing on"
        text="Artwork from the titles you load, arranged into collections. Search to bring more into the gallery."
      >
        <SearchBar
          id="art-search"
          value={artQuery}
          onChange={setArtQuery}
          onSubmit={submit}
          onClear={() => setArtQuery("")}
          loading={search.status === "loading"}
          placeholder="Search for a title to add its artwork"
        />
      </PageHeader>

      <section className="section section--tight" aria-label="Collections">
        <div className="chips" role="group" aria-label="Art collections">
          {ART_COLLECTIONS.map((c) => (
            <button
              key={c.id}
              type="button"
              className={`chip chip--pick ${active.id === c.id ? "is-active" : ""}`}
              aria-pressed={active.id === c.id}
              onClick={() => onCollection(c.id)}
            >
              {c.label}
            </button>
          ))}
        </div>
        <p className="section-note">Collection rule: {active.rule}</p>
      </section>

      <section className="section section--tight" aria-live="polite" aria-label="Gallery">
        {search.status === "error" && (
          <Panel tone="error" title="Search failed">
            {search.error}
          </Panel>
        )}
        {search.status === "loading" && <SkeletonGrid count={4} />}
        {shown.length === 0 && search.status !== "loading" && (
          <Panel tone="dashed" title={withArt.length === 0 ? "The gallery is empty" : "Nothing in this collection yet"}>
            {withArt.length === 0
              ? "Search for any anime to start filling the gallery with its artwork."
              : "None of the loaded titles meet this collection’s rule. Search for more titles to widen it."}
          </Panel>
        )}
        {shown.length > 0 && (
          <ul className="art-grid" key={active.id}>
            {shown.map((anime, i) => (
              <li key={anime.id ?? i} className={`art-tile ${i % 7 === 0 ? "art-tile--wide" : ""}`} style={{ "--i": i }}>
                <button
                  type="button"
                  className="art-button"
                  onClick={() => onOpen(anime)}
                  disabled={anime.id == null}
                  aria-label={`Open ${anime.title}`}
                >
                  <PosterImage src={anime.image} title={anime.title} />
                  <span className="art-caption">
                    <strong>{anime.title}</strong>
                    {anime.year && <span>{anime.year}</span>}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  );
}

/* ==========================================================
   Cinematic background + detail page
   ========================================================== */

function CinematicBackground({ theme, poster }) {
  const reduced = usePrefersReducedMotion();
  const [videoFailed, setVideoFailed] = useState(false);
  const [imageFailed, setImageFailed] = useState(false);

  useEffect(() => {
    setVideoFailed(false);
    setImageFailed(false);
  }, [theme.id]);

  const showVideo = Boolean(theme.media.video) && !videoFailed && !reduced;
  const showImage = Boolean(theme.media.image) && !imageFailed;
  const usePosterBackdrop = theme.id === "default" && poster && !showVideo && !showImage;

  return (
    <div className="cine" data-scene={theme.scene} aria-hidden="true">
      <div className="cine-scene">
        <span className="cine-layer cine-layer--a" />
        <span className="cine-layer cine-layer--b" />
        <span className="cine-layer cine-layer--c" />
      </div>
      {usePosterBackdrop && <div className="cine-poster" style={{ backgroundImage: `url("${poster}")` }} />}
      {showImage && (
        <img className="cine-media" src={theme.media.image} alt="" onError={() => setImageFailed(true)} />
      )}
      {showVideo && (
        <video
          className="cine-media"
          src={theme.media.video}
          muted
          loop
          autoPlay
          playsInline
          preload="metadata"
          tabIndex={-1}
          onError={() => setVideoFailed(true)}
        />
      )}
      <div className="cine-shade" />
      {!reduced && <Embers count={16} />}
    </div>
  );
}

function IntegrationPanel({ title, children }) {
  return (
    <div className="integration">
      <div className="integration-ghost" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
      <div>
        <h3 className="panel-title">{title}</h3>
        <p className="panel-text">{children}</p>
      </div>
    </div>
  );
}

function WatchOrderSection({ state, currentId, onOpen }) {
  const [showAll, setShowAll] = useState(false);

  useEffect(() => {
    setShowAll(false);
  }, [currentId]);

  const relationGroups = [
    ["SEQUEL", "Sequels"],
    ["PREQUEL", "Prequels"],
    ["SIDE_STORY", "Side stories"],
    ["SPIN_OFF", "Spin-offs"],
  ];

  const items = Array.isArray(state?.items) ? state.items : [];
  const selected = items.find(
    (entry) => String(entry.id) === String(currentId) || entry.relation === "SELECTED"
  );
  const related = items.filter((entry) => entry !== selected);

  const grouped = relationGroups
    .map(([key, label]) => ({
      key,
      label,
      entries: related.filter((entry) => String(entry.relation || "").toUpperCase() === key),
    }))
    .filter((group) => group.entries.length > 0);

  const unclassified = related.filter(
    (entry) => !relationGroups.some(([key]) => String(entry.relation || "").toUpperCase() === key)
  );

  const allGroups = [
    ...grouped,
    ...(unclassified.length ? [{ key: "OTHER", label: "Other connections", entries: unclassified }] : []),
  ];

  let remaining = showAll ? Infinity : 4;
  const visibleGroups = allGroups
    .map((group) => {
      const visibleEntries = group.entries.slice(0, remaining);
      remaining -= visibleEntries.length;
      return { ...group, visibleEntries };
    })
    .filter((group) => group.visibleEntries.length > 0);

  const renderEntry = (entry, index) => {
    const meta = [entry.format, entry.year].filter(Boolean).join(" · ");
    const isCurrent = String(entry.id) === String(currentId) || entry.relation === "SELECTED";
    const unavailable = entry.id == null;

    return (
      <li className="franchise-item" key={entry.id ?? `${entry.title || "entry"}-${index}`}>
        <button
          type="button"
          className={`franchise-card ${isCurrent ? "is-current" : ""}`}
          onClick={() => onOpen(entry)}
          disabled={unavailable || isCurrent}
          aria-current={isCurrent ? "true" : undefined}
          title={unavailable ? "This related entry is not in the local catalogue" : undefined}
        >
          <span className="franchise-card-title">{entry.title || "Untitled entry"}</span>
          <span className="franchise-card-meta">
            {isCurrent
              ? "Currently selected"
              : [
                  entry.relation?.replaceAll("_", " "),
                  meta,
                  entry.catalogue_match === false ? "Not in catalogue" : null,
                ].filter(Boolean).join(" · ")}
          </span>
        </button>
      </li>
    );
  };

  return (
    <section className="detail-section" aria-labelledby="franchise-title">
      <SectionHead
        kicker="Connected stories"
        id="franchise-title"
        title="Franchise explorer"
        note="Official relationship links—not a guaranteed chronological or recommended viewing order."
      />

      {state.status === "disabled" && (
        <IntegrationPanel title="Franchise data isn't connected yet">
          Related seasons, films, specials and side stories will appear here when franchise graph data is available.
        </IntegrationPanel>
      )}
      {state.status === "loading" && (
        <div className="skeleton skeleton-block" aria-label="Loading franchise connections" />
      )}
      {state.status === "error" && (
        <Panel tone="error" title="Couldn't load franchise connections">{state.error}</Panel>
      )}
      {state.status === "success" && items.length === 0 && (
        <Panel tone="dashed" title="No franchise connections found">
          The graph has no related entries for this title yet.
        </Panel>
      )}
      {state.status === "success" && items.length > 0 && (
        <div className="franchise-explorer">
          {selected && (
            <div className="franchise-selected">
              <span className="franchise-selected-label">Currently viewing</span>
              <ul className="franchise-list">{renderEntry(selected, -1)}</ul>
            </div>
          )}

          {visibleGroups.map((group) => (
            <section className="franchise-group" key={group.key} aria-label={group.label}>
              <div className="franchise-group-heading">
                <h3>{group.label}</h3>
                <span>{group.entries.length}</span>
              </div>
              <ul className="franchise-list">{group.visibleEntries.map(renderEntry)}</ul>
            </section>
          ))}

          {related.length > 4 && (
            <button
              type="button"
              className="btn btn--ghost franchise-toggle"
              onClick={() => setShowAll((current) => !current)}
              aria-expanded={showAll}
            >
              {showAll ? "Show fewer connections" : `See all ${related.length} connections`}
              <span aria-hidden="true">{showAll ? " ↑" : " ↓"}</span>
            </button>
          )}
        </div>
      )}
    </section>
  );
}

const POSITIVE_FEEDBACK_REASONS = [
  ["similar_premise", "Similar premise"],
  ["similar_themes", "Similar themes"],
  ["similar_worldbuilding", "Similar worldbuilding"],
  ["similar_characters", "Similar characters"],
  ["similar_tone", "Similar tone"],
  ["similar_action", "Similar action"],
  ["other", "Other"],
];

const NEGATIVE_FEEDBACK_REASONS = [
  ["different_premise", "Different premise"],
  ["different_themes", "Different themes"],
  ["different_worldbuilding", "Different worldbuilding"],
  ["different_characters", "Different characters"],
  ["wrong_tone", "Wrong tone"],
  ["too_generic", "Too generic"],
  ["other", "Other"],
];

function getFeedbackSessionId() {
  const key = "kairo_feedback_session_id";
  try {
    let id = window.sessionStorage.getItem(key);
    if (!id) {
      id = window.crypto?.randomUUID?.() || `kairo-${Date.now()}-${Math.random().toString(36).slice(2)}`;
      window.sessionStorage.setItem(key, id);
    }
    return id;
  } catch {
    return `kairo-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  }
}

function SimilarAnimeCard({ anime, index, sourceAnimeId, onOpen }) {
  const [feedbackType, setFeedbackType] = useState("");
  const [reasonCodes, setReasonCodes] = useState([]);
  const [explanation, setExplanation] = useState("");
  const [submission, setSubmission] = useState({ status: "idle", message: "" });

  const reasons = feedbackType === "positive"
    ? POSITIVE_FEEDBACK_REASONS
    : feedbackType === "negative"
    ? NEGATIVE_FEEDBACK_REASONS
    : [];
  const isSubmitted = submission.status === "success";

  const chooseFeedback = (type) => {
    if (isSubmitted || submission.status === "loading") return;
    setFeedbackType(type);
    setReasonCodes([]);
    setExplanation("");
    setSubmission({ status: "idle", message: "" });
  };

  const toggleReason = (code) => {
    setReasonCodes((current) =>
      current.includes(code) ? current.filter((item) => item !== code) : [...current, code]
    );
  };

  const submitFeedback = async () => {
    const sourceId = Number(sourceAnimeId);
    const recommendedId = Number(anime.id);
    if (!Number.isInteger(sourceId) || !Number.isInteger(recommendedId) || !feedbackType) {
      setSubmission({ status: "error", message: "This recommendation is missing a valid anime ID." });
      return;
    }

    setSubmission({ status: "loading", message: "Saving feedback…" });
    const payload = {
      session_id: getFeedbackSessionId(),
      source_anime_id: sourceId,
      recommended_anime_id: recommendedId,
      feedback_type: feedbackType,
      reason_codes: reasonCodes,
      explanation: explanation.trim() || null,
      recommendation_rank: index + 1,
      model_version: "similar_anime_v2",
    };

    try {
      const response = await fetch(`${API_BASE}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = Array.isArray(data?.detail)
          ? data.detail.map((item) => item.msg).join("; ")
          : data?.detail || data?.message;
        throw new Error(detail || `HTTP ${response.status}`);
      }
      setSubmission({ status: "success", message: data?.message || "Feedback saved. Thank you." });
    } catch (error) {
      setSubmission({
        status: "error",
        message: error.message || "Could not save feedback. Please try again.",
      });
    }
  };

  const buttonStyle = (active) => ({
    border: `1px solid ${active ? "var(--accent, #8b6cff)" : "rgba(255,255,255,.16)"}`,
    background: active ? "rgba(139,108,255,.16)" : "rgba(255,255,255,.035)",
    color: "inherit",
    borderRadius: "999px",
    padding: "7px 11px",
    font: "inherit",
    fontSize: "12px",
    cursor: isSubmitted || submission.status === "loading" ? "not-allowed" : "pointer",
    opacity: isSubmitted ? 0.65 : 1,
  });

  return (
    <li className="card-item" style={{ "--i": index }}>
      <button
        type="button"
        className="anime-card"
        onClick={() => onOpen(anime)}
        disabled={anime.id == null}
        aria-label={`Open ${anime.title}`}
      >
        <PosterImage src={anime.image} title={anime.title} />
        <span className="card-meta">
          <strong className="card-title">{anime.title}</strong>
          {[anime.format, anime.year].filter(Boolean).length > 0 && (
            <span className="card-sub">{[anime.format, anime.year].filter(Boolean).join(" · ")}</span>
          )}
        </span>
      </button>

      <div className="recommendation-feedback" style={{ marginTop: 10, padding: 12, border: "1px solid rgba(255,255,255,.12)", borderRadius: 12, background: "rgba(8,10,18,.55)" }}>
        <p style={{ margin: "0 0 9px", fontSize: 12, opacity: 0.78 }}>Was this recommendation useful?</p>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 7 }}>
          <button type="button" style={buttonStyle(feedbackType === "positive")} onClick={() => chooseFeedback("positive")} disabled={isSubmitted || submission.status === "loading"}>👍 Good match</button>
          <button type="button" style={buttonStyle(feedbackType === "negative")} onClick={() => chooseFeedback("negative")} disabled={isSubmitted || submission.status === "loading"}>👎 Poor match</button>
          <button type="button" style={buttonStyle(feedbackType === "already_watched")} onClick={() => chooseFeedback("already_watched")} disabled={isSubmitted || submission.status === "loading"}>Already watched</button>
          <button type="button" style={buttonStyle(feedbackType === "not_interested")} onClick={() => chooseFeedback("not_interested")} disabled={isSubmitted || submission.status === "loading"}>Not interested</button>
        </div>

        {reasons.length > 0 && (
          <div style={{ marginTop: 11 }}>
            <p style={{ margin: "0 0 7px", fontSize: 12, opacity: 0.78 }}>What made it a {feedbackType === "positive" ? "good" : "poor"} match? (optional)</p>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {reasons.map(([code, label]) => (
                <button
                  key={code}
                  type="button"
                  aria-pressed={reasonCodes.includes(code)}
                  style={buttonStyle(reasonCodes.includes(code))}
                  onClick={() => toggleReason(code)}
                  disabled={submission.status === "loading"}
                >
                  {reasonCodes.includes(code) ? "✓ " : ""}{label}
                </button>
              ))}
            </div>
          </div>
        )}

        {feedbackType && (
          <div style={{ marginTop: 10 }}>
            <label style={{ display: "block", fontSize: 12, opacity: 0.78, marginBottom: 6 }}>
              Anything else? (optional)
            </label>
            <textarea
              value={explanation}
              onChange={(event) => setExplanation(event.target.value.slice(0, 500))}
              maxLength={500}
              rows={2}
              placeholder="Tell us briefly…"
              disabled={submission.status === "loading" || isSubmitted}
              style={{ width: "100%", resize: "vertical", boxSizing: "border-box", border: "1px solid rgba(255,255,255,.16)", borderRadius: 9, padding: 9, color: "inherit", background: "rgba(255,255,255,.045)", font: "inherit", fontSize: 12 }}
            />
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, marginTop: 8 }}>
              <span role="status" aria-live="polite" style={{ fontSize: 11, opacity: 0.8 }}>{submission.message}</span>
              {!isSubmitted && (
                <button type="button" className="btn btn--primary" onClick={submitFeedback} disabled={submission.status === "loading"}>
                  {submission.status === "loading" ? "Saving…" : "Submit"}
                </button>
              )}
            </div>
            {submission.status === "error" && (
              <button type="button" className="link-button" onClick={submitFeedback} disabled={submission.status === "loading"} style={{ marginTop: 6 }}>
                Try again
              </button>
            )}
          </div>
        )}
      </div>
    </li>
  );
}

function SimilarSection({ state, sourceAnimeId, onOpen }) {
  return (
    <section className="detail-section" aria-labelledby="similar-title">
      <SectionHead kicker="Keep exploring" id="similar-title" title="Similar anime" />
      {state.status === "disabled" && (
        <IntegrationPanel title="Similar anime isn’t connected yet">
          Once the recommendation service is connected, related titles will appear here and each one will open
          its own page.
        </IntegrationPanel>
      )}
      {state.status === "loading" && <SkeletonGrid count={4} />}
      {state.status === "error" && (
        <Panel tone="error" title="Couldn’t load similar anime">
          {state.error}
        </Panel>
      )}
      {state.status === "success" && state.items.length === 0 && (
        <Panel tone="dashed" title="No similar anime returned">
          The server had no suggestions for this title.
        </Panel>
      )}
      {state.status === "success" && state.items.length > 0 && (
        <ul className="grid">
          {state.items.map((anime, index) => (
            <SimilarAnimeCard
              key={anime.id ?? `${anime.title}-${index}`}
              anime={anime}
              index={index}
              sourceAnimeId={sourceAnimeId}
              onOpen={onOpen}
            />
          ))}
        </ul>
      )}
    </section>
  );
}

function DetailPage({ detail, onBack, onRetry, onOpen, backLabel }) {
  const reduced = usePrefersReducedMotion();
  const rootRef = useRef(null);
  const [expanded, setExpanded] = useState(false);
  const [synopsisFallback, setSynopsisFallback] = useState({ status: "idle", text: "", source: "" });

  const anime = detail.data || detail.preview || EMPTY_ANIME;
  const theme = useMemo(() => resolveTheme(anime), [anime]);
  const similar = useOptionalList(FEATURE_ENDPOINTS.similar, detail.id);
  const loading = detail.status === "loading";
  const displayedSynopsis = anime.synopsis || synopsisFallback.text;

  useEffect(() => {
    setExpanded(false);
    setSynopsisFallback({ status: "idle", text: "", source: "" });
  }, [detail.id]);

  useEffect(() => {
    if (detail.status !== "success" || anime.synopsis || detail.id == null) return undefined;
    const controller = new AbortController();
    setSynopsisFallback({ status: "loading", text: "", source: "" });
    fetch(`${API_BASE}/anime/${encodeURIComponent(detail.id)}/synopsis`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((data) => {
        if (controller.signal.aborted) return;
        setSynopsisFallback({ status: data?.synopsis ? "success" : "empty", text: data?.synopsis || "", source: data?.source || "" });
      })
      .catch((error) => {
        if (error.name !== "AbortError") setSynopsisFallback({ status: "empty", text: "", source: "" });
      });
    return () => controller.abort();
  }, [detail.id, detail.status, anime.synopsis]);

  useEffect(() => {
    const el = rootRef.current;
    if (!el || reduced) return undefined;
    let frame = 0;
    const update = () => {
      frame = 0;
      el.style.setProperty("--py", `${Math.min(window.scrollY, 700) * 0.18}px`);
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    update();
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (frame) cancelAnimationFrame(frame);
    };
  }, [reduced]);

  const stats = [
    anime.format && { label: "Format", value: anime.format },
    anime.year && { label: "Year", value: anime.year },
    anime.episodes != null && { label: "Episodes", value: String(anime.episodes) },
    anime.score && { label: "Score", value: anime.score, highlight: true },
    anime.status && { label: "Status", value: anime.status },
  ].filter(Boolean);

  const longSynopsis = displayedSynopsis.length > 460;

  return (
    <article
      className="detail"
      ref={rootRef}
      style={{ "--accent": theme.accent, "--accent-2": theme.accent2 }}
      data-scene={theme.scene}
    >
      <div className="detail-stage">
        <CinematicBackground theme={theme} poster={anime.image} />
      </div>

      <div className="detail-inner">
        <button type="button" className="btn btn--ghost detail-back" onClick={onBack}>
          <span aria-hidden="true">←</span> {backLabel}
        </button>

        {detail.status === "error" ? (
          <Panel
            tone="error"
            title="Couldn’t open this anime"
            action={
              <button type="button" className="btn btn--primary" onClick={onRetry}>
                Try again
              </button>
            }
          >
            {detail.error}
          </Panel>
        ) : (
          <>
            <div className="detail-hero">
              <div className="detail-poster reveal" style={{ "--d": "60ms" }}>
                <PosterImage src={anime.image} title={anime.title} />
              </div>

              <div className="detail-info">
                <h1 className="detail-title reveal" style={{ "--d": "140ms" }}>
                  {anime.title}
                </h1>

                {anime.altTitles.length > 0 && (
                  <p className="detail-alt reveal" style={{ "--d": "200ms" }}>
                    {anime.altTitles.slice(0, 4).join(" / ")}
                  </p>
                )}

                {stats.length > 0 && (
                  <dl className="stats reveal" style={{ "--d": "260ms" }}>
                    {stats.map((s) => (
                      <div key={s.label} className={`stat ${s.highlight ? "stat--score" : ""}`}>
                        <dt>{s.label}</dt>
                        <dd>{s.value}</dd>
                      </div>
                    ))}
                  </dl>
                )}

                {loading && !detail.data && (
                  <div className="reveal" aria-label="Loading details" style={{ "--d": "260ms" }}>
                    <div className="skeleton skeleton-line" />
                    <div className="skeleton skeleton-line" />
                    <div className="skeleton skeleton-line skeleton-line--short" />
                  </div>
                )}

                {anime.studios.length > 0 && (
                  <div className="detail-row reveal" style={{ "--d": "320ms" }}>
                    <span className="detail-row-label">{anime.studios.length > 1 ? "Studios" : "Studio"}</span>
                    <span>{anime.studios.join(", ")}</span>
                  </div>
                )}

                {anime.genres.length > 0 && (
                  <ul className="chips reveal" aria-label="Genres" style={{ "--d": "360ms" }}>
                    {anime.genres.map((g) => (
                      <li key={g} className="chip chip--static">
                        {g}
                      </li>
                    ))}
                  </ul>
                )}

                {anime.tags.length > 0 && (
                  <ul className="chips chips--tags reveal" aria-label="Tags" style={{ "--d": "400ms" }}>
                    {anime.tags.slice(0, 16).map((t) => (
                      <li key={t} className="chip chip--tag">
                        {t}
                      </li>
                    ))}
                  </ul>
                )}

                {displayedSynopsis && (
                  <div className="synopsis reveal" style={{ "--d": "440ms" }}>
                    <p className={expanded || !longSynopsis ? "" : "is-clamped"}>{displayedSynopsis}</p>
                    {synopsisFallback.source === "jikan" && <span className="synopsis-source">Synopsis supplied by Jikan / MyAnimeList.</span>}
                    {longSynopsis && (
                      <button type="button" className="link-button" onClick={() => setExpanded((v) => !v)}>
                        {expanded ? "Show less" : "Read more"}
                      </button>
                    )}
                  </div>
                )}

                {!loading && !displayedSynopsis && synopsisFallback.status === "loading" && (
                  <p className="detail-missing">Looking up the missing synopsis…</p>
                )}
                {!loading && detail.data && !displayedSynopsis && synopsisFallback.status === "empty" && (
                  <p className="detail-missing">No synopsis is available in the catalogue or external source.</p>
                )}

                {anime.trailer && (
                  <div className="detail-actions reveal" style={{ "--d": "500ms" }}>
                    <a className="btn btn--primary" href={anime.trailer} target="_blank" rel="noopener noreferrer">
                      Watch trailer
                    </a>
                  </div>
                )}
              </div>
            </div>

            <SimilarSection state={similar} sourceAnimeId={detail.id} onOpen={onOpen} />
          </>
        )}
      </div>
    </article>
  );
}

/* ==========================================================
   App
   ========================================================== */

function App() {
  const [view, setView] = useState("home");
  const [origin, setOrigin] = useState("home");

  const [query, setQuery] = useState("");
  const [search, setSearch] = useState({ status: "idle", term: "", results: [], error: "" });
  const [discoverySearch, setDiscoverySearch] = useState({ status: "idle", term: "", results: [], error: "" });
  const [catalogue, setCatalogue] = useState(() => new Map());
  const [detail, setDetail] = useState({ status: "idle", id: null, data: null, preview: null, error: "" });
  const [health, setHealth] = useState({ status: "checking", count: null });

  const [category, setCategory] = useState(null);
  const [movieCategory, setMovieCategory] = useState("all");
  const [artCollection, setArtCollection] = useState("all");

  const [focusTick, setFocusTick] = useState(0);
  const [resultsTick, setResultsTick] = useState(0);

  const reduced = usePrefersReducedMotion();
  const viewRef = useRef(view);
  const returnRef = useRef({ scroll: 0 });
  const searchAbort = useRef(null);
  const discoveryAbort = useRef(null);
  const detailAbort = useRef(null);
  const heroInputRef = useRef(null);
  const resultsRef = useRef(null);

  viewRef.current = view;

  const items = useMemo(() => [...catalogue.values()], [catalogue]);

  const addToCatalogue = useCallback((list) => {
    setCatalogue((prev) => {
      const next = new Map(prev);
      for (const anime of list) {
        if (anime.id == null) continue;
        next.set(anime.id, mergeAnime(next.get(anime.id), anime));
      }
      return next;
    });
  }, []);

  /* API health: real catalogue count + connection status */
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_BASE}/health`, { signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => setHealth({ status: "ok", count: data?.catalogue_count ?? null }))
      .catch((err) => {
        if (err.name !== "AbortError") setHealth({ status: "down", count: null });
      });
    return () => controller.abort();
  }, []);

  /* Search (latest request wins; older ones are aborted) */
  const runSearch = useCallback(
    async (rawTerm) => {
      const term = rawTerm.trim();
      if (!term) return;

      searchAbort.current?.abort();
      const controller = new AbortController();
      searchAbort.current = controller;

      setSearch({ status: "loading", term, results: [], error: "" });

      try {
        const res = await fetch(`${API_BASE}/anime/search?q=${encodeURIComponent(term)}`, {
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const results = normalizeResults(data).map(normalizeAnime).filter(Boolean);
        if (controller.signal.aborted) return;
        setSearch({ status: "success", term, results, error: "" });
        addToCatalogue(results);
      } catch (err) {
        if (err.name === "AbortError") return;
        console.error("KAIRO search error:", err);
        setSearch({ status: "error", term, results: [], error: describeError(err) });
      }
    },
    [addToCatalogue]
  );

  /* Dedicated semantic Discovery search; does not affect other views. */
  const runDiscoverySearch = useCallback(
    async (rawTerm) => {
      const term = rawTerm.trim();
      if (!term) return;

      discoveryAbort.current?.abort();
      const controller = new AbortController();
      discoveryAbort.current = controller;

      setDiscoverySearch({ status: "loading", term, results: [], error: "" });

      try {
        const res = await fetch(
          `${API_BASE}/discovery/search?q=${encodeURIComponent(term)}&limit=20`,
          { signal: controller.signal }
        );
        if (!res.ok) {
          const detail = await res.text();
          throw new Error(`HTTP ${res.status}: ${detail}`);
        }

        const data = await res.json();
        const results = normalizeResults(data).map(normalizeAnime).filter(Boolean);

        if (controller.signal.aborted) return;

        setDiscoverySearch({ status: "success", term, results, error: "" });
        addToCatalogue(results);
      } catch (err) {
        if (err.name === "AbortError") return;
        console.error("KAIRO Discovery error:", err);
        setDiscoverySearch({
          status: "error",
          term,
          results: [],
          error: describeError(err),
        });
      }
    },
    [addToCatalogue]
  );

  const submitHeroSearch = useCallback(() => {
    if (!query.trim()) return;
    runSearch(query);
    setResultsTick((t) => t + 1);
  }, [query, runSearch]);

  const clearSearch = useCallback(() => {
    searchAbort.current?.abort();
    setQuery("");
    setSearch({ status: "idle", term: "", results: [], error: "" });
  }, []);

  /* Detail */
  const loadDetail = useCallback(
    async (id, preview) => {
      detailAbort.current?.abort();
      const controller = new AbortController();
      detailAbort.current = controller;

      setDetail({ status: "loading", id, data: null, preview, error: "" });

      try {
        const res = await fetch(`${API_BASE}/anime/${encodeURIComponent(id)}`, { signal: controller.signal });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json = await res.json();
        const normalized = normalizeAnime(json);
        if (!normalized) throw new Error("HTTP 200 (unreadable response)");
        const data = { ...normalized, id: normalized.id ?? id };
        if (controller.signal.aborted) return;
        setDetail({ status: "success", id, data, preview, error: "" });
        addToCatalogue([data]);
      } catch (err) {
        if (err.name === "AbortError") return;
        console.error("KAIRO detail error:", err);
        setDetail({ status: "error", id, data: null, preview, error: describeError(err) });
      }
    },
    [addToCatalogue]
  );

  const openAnime = useCallback(
    (anime) => {
      if (!anime || anime.id == null) return;
      if (viewRef.current !== "detail") {
        returnRef.current = { scroll: window.scrollY };
        setOrigin(viewRef.current);
      }
      setView("detail");
      window.scrollTo({ top: 0, behavior: "auto" });
      loadDetail(anime.id, anime);
    },
    [loadDetail]
  );

  const retryDetail = useCallback(() => {
    if (detail.id != null) loadDetail(detail.id, detail.preview);
  }, [detail.id, detail.preview, loadDetail]);

  const goBack = useCallback(() => {
    detailAbort.current?.abort();
    const { scroll } = returnRef.current;
    setView(origin);
    requestAnimationFrame(() => window.scrollTo({ top: scroll, behavior: "auto" }));
  }, [origin]);

  const navigate = useCallback((target) => {
    detailAbort.current?.abort();
    setView(target);
    window.scrollTo({ top: 0, behavior: "auto" });
  }, []);

  const goSearch = useCallback(() => {
    navigate("home");
    setFocusTick((t) => t + 1);
  }, [navigate]);

  useEffect(() => {
    if (focusTick === 0) return;
    heroInputRef.current?.focus();
  }, [focusTick]);

  useEffect(() => {
    if (resultsTick === 0) return undefined;
    const timer = setTimeout(() => {
      resultsRef.current?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
    }, 60);
    return () => clearTimeout(timer);
  }, [resultsTick, reduced]);

  useEffect(
    () => () => {
      searchAbort.current?.abort();
      discoveryAbort.current?.abort();
      detailAbort.current?.abort();
    },
    []
  );

  const activeNav = view === "detail" ? origin : view;
  const backLabel =
    origin === "movies"
      ? "Back to movies"
      : origin === "art"
      ? "Back to gallery"
      : origin === "discovery"
      ? "Back to discovery"
      : search.status !== "idle"
      ? "Back to results"
      : "Back to explore";

  return (
    <div className="app" data-view={view}>
      <div className="ambient" aria-hidden="true" />
      <a className="skip-link" href="#main">
        Skip to content
      </a>

      <TopNav active={activeNav} onNavigate={navigate} onSearch={goSearch} health={health} />

      <main id="main" className={`main main--${view}`} key={view === "detail" ? `detail-${detail.id}` : view}>
        {view === "home" && (
          <HomeView
            query={query}
            setQuery={setQuery}
            onSubmit={submitHeroSearch}
            onClear={clearSearch}
            search={search}
            inputRef={heroInputRef}
            resultsRef={resultsRef}
            health={health}
            items={items}
            category={category}
            onCategory={setCategory}
            onOpen={openAnime}
          />
        )}

        {view === "discovery" && (
          <DiscoveryView
            search={discoverySearch}
            onSearch={runDiscoverySearch}
            onOpen={openAnime}
            category={category}
            onCategory={setCategory}
          />
        )}

        {view === "movies" && (
          <MoviesView
            items={items}
            search={search}
            onSearch={runSearch}
            onOpen={openAnime}
            category={movieCategory}
            onCategory={setMovieCategory}
          />
        )}

        {view === "art" && (
          <ArtView
            items={items}
            search={search}
            onSearch={runSearch}
            onOpen={openAnime}
            collection={artCollection}
            onCollection={setArtCollection}
          />
        )}

        {view === "detail" && (
          <DetailPage detail={detail} onBack={goBack} onRetry={retryDetail} onOpen={openAnime} backLabel={backLabel} />
        )}
      </main>

      <footer className="footer">
        <span>KAIRO</span>
        <span>Anime discovery, built for the stories that stay.</span>
      </footer>

      <MobileNav active={activeNav} onNavigate={navigate} onSearch={goSearch} />
    </div>
  );
}

export default App;
