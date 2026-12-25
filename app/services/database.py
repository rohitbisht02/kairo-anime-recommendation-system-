
import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "database" / "anime_discovery.db"
FTS_DB_PATH = PROJECT_ROOT / "database" / "anime_search_fts_test.db"


def get_connection():
    """Create a read-only connection to the anime database."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


def query_df(query, params=None):
    """Execute a SQL query and return a Pandas DataFrame."""
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params or ())


def get_anime_by_id(anime_id):
    """Fetch one anime by MAL ID."""
    query = """
        SELECT *
        FROM anime_master
        WHERE mal_id = ?
        LIMIT 1
    """
    result = query_df(query, (anime_id,))
    return None if result.empty else result.iloc[0]


def search_anime(title, limit=20):
    """
    Search anime using FTS5.
    Prioritize exact title matches, then rank by popularity.
    """

    title = title.strip()

    if not title:
        return pd.DataFrame(columns=[
            "mal_id", "master_title", "english_title",
            "japanese_title", "master_type", "format_group",
            "release_year", "score", "popularity",
            "members", "images", "synopsis"
        ])

    if not FTS_DB_PATH.exists():
        raise FileNotFoundError(
            f"FTS search database not found: {FTS_DB_PATH}"
        )

    # Step 1: Retrieve matching rowids from the FTS database.
    fts_query = '"' + title.replace('"', '""') + '"'

    with sqlite3.connect(
        f"file:{FTS_DB_PATH}?mode=ro", uri=True
    ) as fts_conn:

        matched_rows = fts_conn.execute("""
            SELECT rowid
            FROM anime_title_fts
            WHERE anime_title_fts MATCH ?
            LIMIT 500
        """, (fts_query,)).fetchall()

    rowids = [row[0] for row in matched_rows]

    if not rowids:
        return pd.DataFrame(columns=[
            "mal_id", "master_title", "english_title",
            "japanese_title", "master_type", "format_group",
            "release_year", "score", "popularity",
            "members", "images", "synopsis"
        ])

    # Step 2: Retrieve full anime records from the production database.
    placeholders = ",".join("?" for _ in rowids)

    query = f"""
        SELECT
            mal_id,
            master_title,
            english_title,
            japanese_title,
            master_type,
            format_group,
            release_year,
            score,
            popularity,
            members,
            images,
            synopsis
        FROM anime_master
        WHERE rowid IN ({placeholders})
        ORDER BY
            CASE
                WHEN LOWER(master_title) = LOWER(?) THEN 0
                WHEN LOWER(english_title) = LOWER(?) THEN 0
                WHEN LOWER(japanese_title) = LOWER(?) THEN 0
                ELSE 1
            END ASC,
            popularity ASC
        LIMIT ?
    """

    params = rowids + [title, title, title, limit]

    return query_df(query, params)


def load_catalogue(columns=None):
    """Load the anime catalogue, optionally selecting specific columns."""
    if columns:
        with get_connection() as conn:
            allowed_columns = {
                row[1] for row in
                conn.execute("PRAGMA table_info(anime_master)").fetchall()
            }

        invalid = set(columns) - allowed_columns
        if invalid:
            raise ValueError(f"Invalid columns requested: {invalid}")

        selected_columns = ", ".join(columns)
    else:
        selected_columns = "*"

    query = f"SELECT {selected_columns} FROM anime_master"
    return query_df(query)


def get_catalogue_count():
    """Return the total catalogue size."""
    query = "SELECT COUNT(*) AS total FROM anime_master"
    return int(query_df(query).iloc[0]["total"])
