import ast
import json
import re
import sqlite3
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.preprocessing import MultiLabelBinarizer, normalize


class SimilarAnimeService:
    """
    Similar Anime V1 — hybrid content-based recommendation.

    Locked ranking weights:
        Tags:               0.50
        Synopsis TF-IDF:    0.30
        Semantic synopsis:  0.20

    Genres are not an independent primary ranking signal.

    Missing signals are excluded and the remaining weights
    are renormalized for each candidate.
    """

    TAG_WEIGHT = 0.50
    TFIDF_WEIGHT = 0.30
    SEMANTIC_WEIGHT = 0.20

    CORE_RELATIONS = {
        "prequel",
        "sequel",
        "side story",
        "summary",
        "alternative version",
        "spin off",
        "parent story",
        "alternative setting",
        "adaptation",
        "full story",
    }

    DIRECT_ONLY_RELATIONS = {"other"}

    METADATA_COLUMNS = [
        "mal_id",
        "master_title",
        "offline_title",
        "primary_title",
        "title",
        "english_title",
        "japanese_title",
        "primary_title_source",
        "master_type",
        "format_group",
        "release_year",
        "score",
        "popularity",
        "members",
        "images",
        "synopsis",
        "relations",
    ]
    def __init__(self, project_root):
        self.project_root = Path(project_root).resolve()

        self.catalogue_path = (
            self.project_root
            / "checkpoints/catalogue_v2/anime_catalogue_v2.parquet"
        )

        self.tag_features_path = (
            self.project_root
            / "savepoints/SP_20261122_044423_UTC_recovered_project_baseline"
            / "project_snapshot/checkpoints/recovery_2026_11_20"
            / "anime_tag_features.parquet"
        )

        self.tfidf_matrix_path = (
            self.project_root
            / "savepoints/SP_20261122_045139_UTC_recovery_system_verified"
            / "project_snapshot/models/baseline_v1/tfidf_matrix_v1.npz"
        )

        self.semantic_embeddings_path = (
            self.project_root
            / "models/semantic_embeddings_v1/recovery_missing_batches_v1"
            / "unique_synopsis_embeddings_v1_recovered.npy"
        )

        self.semantic_map_path = (
            self.project_root
            / "savepoints/SP_20261122_045139_UTC_recovery_system_verified"
            / "project_snapshot/models/semantic_embeddings_v1/metadata"
            / "catalogue_embedding_map_v1.parquet"
        )

        self.semantic_metadata_path = (
            self.project_root
            / "models/semantic_embeddings_v1/metadata"
            / "embedding_artifact_metadata_v1.json"
        )

        self.db_path = (
            self.project_root / "database/anime_discovery.db"
        )

        self.catalogue = None
        self.catalogue_ids = []
        self.id_to_index = {}

        self.tag_matrix = None
        self.tag_row_lookup = {}
        self.catalogue_tag_rows = None
        self.tag_nonzero = None

        self.tfidf_matrix = None
        self.tfidf_nonzero = None

        self.semantic_embeddings = None
        self.catalogue_embedding_rows = None

        self.metadata_by_id = {}

        self.core_graph = defaultdict(set)
        self.other_graph = defaultdict(set)

        self.loaded = False
        self.relation_parse_errors = 0


    # ----------------------------------------------------
    # 1. GENERAL HELPERS
    # ----------------------------------------------------

    @staticmethod
    def _as_int(value):
        if value is None:
            return None

        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        try:
            number = int(float(value))
            return number
        except (TypeError, ValueError, OverflowError):
            return None


    @staticmethod
    def _parse_tag_values(value):
        """
        Convert stored tag representations into a flat list.
        Supports JSON strings, Python literals, lists and dicts.
        """

        if value is None:
            return []

        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return []

        if isinstance(value, (list, tuple, set, np.ndarray)):
            output = []

            for item in value:
                output.extend(
                    SimilarAnimeService._parse_tag_values(item)
                )

            return output

        if isinstance(value, dict):
            output = []

            for item in value.values():
                output.extend(
                    SimilarAnimeService._parse_tag_values(item)
                )

            return output

        if isinstance(value, str):
            value = value.strip()

            if not value:
                return []

            if value.startswith(("[", "{")):
                parsed = None

                try:
                    parsed = json.loads(value)
                except (json.JSONDecodeError, TypeError):
                    try:
                        parsed = ast.literal_eval(value)
                    except (ValueError, SyntaxError):
                        parsed = None

                if parsed is not None:
                    return SimilarAnimeService._parse_tag_values(
                        parsed
                    )

            normalized = value.casefold().strip()

            return [normalized] if normalized else []

        return []


    @staticmethod
    def _normalize_relation(value):
        if value is None:
            return ""

        relation = str(value).strip().casefold()

        relation = relation.replace("_", " ")
        relation = relation.replace("-", " ")
        relation = re.sub(r"\s+", " ", relation).strip()

        aliases = {
            "alternative": "alternative version",
            "alt version": "alternative version",
            "spin off": "spin off",
            "spinoff": "spin off",
            "parent": "parent story",
            "side": "side story",
        }

        return aliases.get(relation, relation)


    # ----------------------------------------------------
    # 2. RELATION PARSING
    # ----------------------------------------------------

    @staticmethod
    def _parse_relation_entry(entry):
        """
        Parse the entry field from anime_master.relations.

        Some historical rows contain Python-literal strings
        with missing commas between adjacent dictionaries.
        """

        if entry is None:
            return []

        if isinstance(entry, dict):
            return [entry]

        if isinstance(entry, list):
            return entry

        if not isinstance(entry, str):
            return []

        raw = entry.strip()

        if not raw:
            return []

        try:
            parsed = json.loads(raw)
            return (
                parsed if isinstance(parsed, list)
                else [parsed] if isinstance(parsed, dict)
                else []
            )
        except (json.JSONDecodeError, TypeError):
            pass

        try:
            parsed = ast.literal_eval(raw)
            return (
                parsed if isinstance(parsed, list)
                else [parsed] if isinstance(parsed, dict)
                else []
            )
        except (ValueError, SyntaxError):
            pass

        repaired = re.sub(
            r"}\s*{",
            "}, {",
            raw
        )

        try:
            parsed = ast.literal_eval(repaired)

            return (
                parsed if isinstance(parsed, list)
                else [parsed] if isinstance(parsed, dict)
                else []
            )
        except (ValueError, SyntaxError):
            return []


    @classmethod
    def _parse_relation_groups(cls, relations_json):
        """
        Parse relation groups.

        The outer group's relation field defines the relationship.
        The inner entry's type field defines the entity type.
        Only anime entries are retained.
        """
        if relations_json is None:
            return []

        if isinstance(relations_json, (float, np.floating)):
            if np.isnan(relations_json):
                return []

        if isinstance(relations_json, str):
            raw = relations_json.strip()
            if not raw:
                return []
            try:
                groups = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return []

        elif isinstance(relations_json, list):
            groups = relations_json

        elif isinstance(relations_json, dict):
            groups = relations_json.get(
                "relations",
                list(relations_json.values())
            )

        else:
            return []

        if isinstance(groups, dict):
            groups = [groups]

        if not isinstance(groups, list):
            return []

        output = []

        for group in groups:
            if not isinstance(group, dict):
                continue

            relation = cls._normalize_relation(
                group.get("relation", "")
            )

            if not relation:
                continue

            entries = cls._parse_relation_entry(
                group.get("entry", [])
            )

            for item in entries:
                if not isinstance(item, dict):
                    continue

                item_type = str(
                    item.get("type", "")
                ).strip().casefold()

                if item_type and item_type != "anime":
                    continue

                related_id = cls._as_int(
                    item.get(
                        "mal_id",
                        item.get("anime_id", item.get("id"))
                    )
                )

                if related_id is not None:
                    output.append((relation, related_id))

        return output


    # ----------------------------------------------------
    # 3. DATABASE AND FRANCHISE GRAPH
    # ----------------------------------------------------

    def _connect(self):
        if not self.db_path.exists():
            raise FileNotFoundError(self.db_path)

        uri = self.db_path.as_uri() + "?mode=ro"

        return sqlite3.connect(uri, uri=True)


    def _load_database(self):
        """
        Load API metadata and build the franchise graph once.
        The database is opened read-only.
        """

        with self._connect() as conn:
            conn.row_factory = sqlite3.Row

            schema = conn.execute(
                "PRAGMA table_info(anime_master)"
            ).fetchall()

            available_columns = {
                row["name"] for row in schema
            }

            required = {"mal_id", "relations"}

            if not required.issubset(available_columns):
                raise ValueError(
                    "anime_master is missing required columns: "
                    f"{required - available_columns}"
                )

            selected = [
                column
                for column in self.METADATA_COLUMNS
                if column in available_columns
            ]

            query_columns = list(dict.fromkeys(
                selected + ["relations"]
            ))

            quoted_columns = ", ".join(
                f'"{column}"' for column in query_columns
            )

            rows = conn.execute(
                f"SELECT {quoted_columns} FROM anime_master"
            ).fetchall()

        self.metadata_by_id = {}

        self.core_graph.clear()
        self.other_graph.clear()

        self.relation_parse_errors = 0

        for raw in rows:
            row = dict(raw)

            anime_id = self._as_int(row.get("mal_id"))

            if anime_id is None:
                continue

            self.metadata_by_id[anime_id] = {
                key: value
                for key, value in row.items()
                if key != "relations"
            }

            relations = self._parse_relation_groups(
                row.get("relations")
            )

            for relation, related_id in relations:
                if related_id == anime_id:
                    continue

                if relation in self.CORE_RELATIONS:
                    self.core_graph[anime_id].add(related_id)
                    self.core_graph[related_id].add(anime_id)

                elif relation in self.DIRECT_ONLY_RELATIONS:
                    self.other_graph[anime_id].add(related_id)
                    self.other_graph[related_id].add(anime_id)


    def _get_franchise_exclusion_ids(self, anime_id):
        """
        V2 franchise exclusion policy used with the locked V1 scorer.

        1. Traverse core relation edges transitively.
        2. Add direct 'Other' neighbours of every core member.
        3. Never traverse through 'Other' edges.
        4. Character relations are ignored.
        """

        query_id = int(anime_id)

        visited = {query_id}
        queue = deque([query_id])

        while queue:
            current = queue.popleft()

            for neighbour in self.core_graph.get(current, ()):
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        excluded = set(visited)

        for member in visited:
            excluded.update(
                self.other_graph.get(member, ())
            )

        excluded.discard(query_id)

        return excluded


    # ----------------------------------------------------
    # 4. TAG MATRIX
    # ----------------------------------------------------

    def _load_tag_features(self):
        tag_df = pd.read_parquet(self.tag_features_path)

        required = {
            "mal_id",
            "normalized_tags",
            "classified_tags",
        }

        missing = required - set(tag_df.columns)

        if missing:
            raise ValueError(
                f"Tag feature file missing columns: {missing}"
            )

        tag_ids = [
            self._as_int(value)
            for value in tag_df["mal_id"].tolist()
        ]

        if any(value is None for value in tag_ids):
            raise ValueError(
                "Tag feature file contains invalid MAL IDs."
            )

        if len(tag_ids) != len(set(tag_ids)):
            raise ValueError(
                "Duplicate MAL IDs in tag feature file."
            )

        tag_lists = []

        for row in tag_df.itertuples(index=False):
            values = []

            values.extend(
                self._parse_tag_values(
                    getattr(row, "normalized_tags")
                )
            )

            values.extend(
                self._parse_tag_values(
                    getattr(row, "classified_tags")
                )
            )

            tag_lists.append(sorted(set(values)))

        mlb = MultiLabelBinarizer(sparse_output=True)

        matrix = mlb.fit_transform(
            tag_lists
        ).tocsr().astype(np.float32)

        if matrix.shape[1] == 0:
            raise ValueError(
                "Tag feature matrix has no usable features."
            )

        self.tag_matrix = normalize(
            matrix,
            norm="l2",
            axis=1
        ).tocsr()

        self.tag_row_lookup = {
            anime_id: row_index
            for row_index, anime_id in enumerate(tag_ids)
        }

        # Map catalogue rows to rows in the tag matrix.
        self.catalogue_tag_rows = np.array(
            [
                self.tag_row_lookup.get(anime_id, -1)
                for anime_id in self.catalogue_ids
            ],
            dtype=np.int64
        )

        self.tag_nonzero = (
            np.asarray(
                self.tag_matrix.getnnz(axis=1)
            ).ravel() > 0
        )


    # ----------------------------------------------------
    # 5. SEMANTIC EMBEDDING ALIGNMENT
    # ----------------------------------------------------

    def _load_semantic_metadata_lookup(self):
        """
        Read optional metadata that may map synopsis IDs
        to their embedding rows.
        """

        if not self.semantic_metadata_path.exists():
            return None

        with open(
            self.semantic_metadata_path,
            "r",
            encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        mapping_keys = {
            "synopsis_id_to_row",
            "synopsis_id_to_index",
            "synopsis_to_index",
            "id_to_row",
            "embedding_id_to_row",
            "synopsis_row_lookup",
        }

        def search_mapping(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    normalized_key = str(key).casefold()

                    if (
                        normalized_key in mapping_keys
                        and isinstance(value, dict)
                    ):
                        return {
                            str(k): self._as_int(v)
                            for k, v in value.items()
                        }

                for value in obj.values():
                    result = search_mapping(value)

                    if result is not None:
                        return result

            elif isinstance(obj, list):
                for value in obj:
                    result = search_mapping(value)

                    if result is not None:
                        return result

            return None

        mapping = search_mapping(metadata)

        if mapping:
            return mapping

        list_keys = {
            "synopsis_ids",
            "unique_synopsis_ids",
            "embedding_synopsis_ids",
        }

        def search_id_list(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if (
                        str(key).casefold() in list_keys
                        and isinstance(value, list)
                    ):
                        return {
                            str(synopsis_id): index
                            for index, synopsis_id in enumerate(value)
                        }

                for value in obj.values():
                    result = search_id_list(value)

                    if result is not None:
                        return result

            elif isinstance(obj, list):
                for value in obj:
                    result = search_id_list(value)

                    if result is not None:
                        return result

            return None

        return search_id_list(metadata)


    def _load_semantic_embeddings(self):
        embeddings = np.load(
            self.semantic_embeddings_path,
            mmap_mode="r"
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Semantic embedding array must be 2D. "
                f"Received shape: {embeddings.shape}"
            )

        if embeddings.shape[1] != 384:
            raise ValueError(
                "Expected 384-dimensional semantic embeddings. "
                f"Received: {embeddings.shape}"
            )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Semantic embeddings contain NaN or infinite values."
            )

        self.semantic_embeddings = normalize(
            embeddings,
            norm="l2",
            axis=1
        ).astype(np.float32)

        semantic_map = pd.read_parquet(
            self.semantic_map_path
        )

        required = {
            "catalogue_row",
            "mal_id",
            "synopsis_id",
        }

        missing = required - set(semantic_map.columns)

        if missing:
            raise ValueError(
                f"Semantic mapping missing columns: {missing}"
            )

        # Prefer an explicit embedding-row field when present.
        embedding_row_column = next(
            (
                column
                for column in [
                    "embedding_row",
                    "embedding_index",
                    "embedding_idx",
                    "vector_row",
                    "row_index",
                ]
                if column in semantic_map.columns
            ),
            None
        )

        metadata_lookup = None

        if embedding_row_column is None:
            metadata_lookup = (
                self._load_semantic_metadata_lookup()
            )

        catalogue_to_embedding = np.full(
            len(self.catalogue_ids),
            -1,
            dtype=np.int64
        )

        catalogue_id_array = np.asarray(
            self.catalogue_ids,
            dtype=np.int64
        )

        for row in semantic_map.itertuples(index=False):
            catalogue_row = self._as_int(
                getattr(row, "catalogue_row")
            )

            mal_id = self._as_int(
                getattr(row, "mal_id")
            )

            if catalogue_row is None or mal_id is None:
                continue

            if not 0 <= catalogue_row < len(self.catalogue_ids):
                continue

            # Protect against silently misaligned semantic rows.
            if catalogue_id_array[catalogue_row] != mal_id:
                continue

            synopsis_id = getattr(row, "synopsis_id")

            if synopsis_id is None:
                continue

            try:
                if pd.isna(synopsis_id):
                    continue
            except (TypeError, ValueError):
                pass

            embedding_row = None

            if embedding_row_column is not None:
                embedding_row = self._as_int(
                    getattr(row, embedding_row_column)
                )

            elif metadata_lookup is not None:
                embedding_row = metadata_lookup.get(
                    str(synopsis_id)
                )

            else:
                # Recovered mapping uses numeric synopsis IDs
                # as embedding-row identifiers.
                embedding_row = self._as_int(synopsis_id)

            if embedding_row is None:
                continue

            if not (
                0 <= embedding_row
                < len(self.semantic_embeddings)
            ):
                continue

            catalogue_to_embedding[catalogue_row] = embedding_row

        valid_count = int(
            np.count_nonzero(catalogue_to_embedding >= 0)
        )

        if valid_count == 0:
            raise ValueError(
                "No semantic embeddings could be aligned. "
                "The synopsis_id-to-embedding-row mapping "
                "needs inspection."
            )

        self.catalogue_embedding_rows = (
            catalogue_to_embedding
        )


    # ----------------------------------------------------
    # 6. LOAD ALL V1 ASSETS
    # ----------------------------------------------------

    def load(self):
        if self.loaded:
            return self

        required_paths = [
            self.catalogue_path,
            self.tag_features_path,
            self.tfidf_matrix_path,
            self.semantic_embeddings_path,
            self.semantic_map_path,
            self.db_path,
        ]

        missing = [
            str(path)
            for path in required_paths
            if not path.is_file()
        ]

        if missing:
            raise FileNotFoundError(
                "Required Similar Anime assets missing:\n"
                + "\n".join(missing)
            )

        # Catalogue order is the alignment contract for
        # the precomputed TF-IDF matrix and semantic map.
        self.catalogue = pd.read_parquet(
            self.catalogue_path
        ).reset_index(drop=True)

        if "mal_id" not in self.catalogue.columns:
            raise ValueError(
                "Catalogue does not contain mal_id."
            )

        self.catalogue_ids = [
            self._as_int(value)
            for value in self.catalogue["mal_id"].tolist()
        ]

        if any(value is None for value in self.catalogue_ids):
            raise ValueError(
                "Catalogue contains invalid MAL IDs."
            )

        if len(self.catalogue_ids) != len(set(self.catalogue_ids)):
            raise ValueError(
                "Catalogue contains duplicate MAL IDs."
            )

        self.id_to_index = {
            anime_id: index
            for index, anime_id in enumerate(self.catalogue_ids)
        }

        # Load the precomputed, row-aligned TF-IDF matrix.
        tfidf = load_npz(
            self.tfidf_matrix_path
        ).tocsr().astype(np.float32)

        if tfidf.shape[0] != len(self.catalogue):
            raise ValueError(
                "TF-IDF row count does not match catalogue. "
                f"TF-IDF: {tfidf.shape}; "
                f"catalogue rows: {len(self.catalogue)}"
            )

        self.tfidf_matrix = normalize(
            tfidf,
            norm="l2",
            axis=1
        ).tocsr()

        self.tfidf_nonzero = (
            np.asarray(
                self.tfidf_matrix.getnnz(axis=1)
            ).ravel() > 0
        )

        # Build normalized tag matrix.
        self._load_tag_features()

        # Load normalized semantic vectors and map them
        # to the exact catalogue row order.
        self._load_semantic_embeddings()

        # Build relation exclusions and API metadata.
        self._load_database()

        self.loaded = True

        return self


    # ----------------------------------------------------
    # 7. HYBRID SIMILARITY SCORING
    # ----------------------------------------------------

    def _score_tag_signal(self, query_index, query_id):
        scores = np.full(
            len(self.catalogue),
            np.nan,
            dtype=np.float32
        )

        query_tag_row = self.tag_row_lookup.get(query_id)

        if query_tag_row is None:
            return scores

        if not self.tag_nonzero[query_tag_row]:
            return scores

        valid_catalogue_rows = np.flatnonzero(
            self.catalogue_tag_rows >= 0
        )

        if len(valid_catalogue_rows) == 0:
            return scores

        candidate_tag_rows = (
            self.catalogue_tag_rows[valid_catalogue_rows]
        )

        valid_mask = self.tag_nonzero[candidate_tag_rows]

        valid_catalogue_rows = (
            valid_catalogue_rows[valid_mask]
        )

        candidate_tag_rows = candidate_tag_rows[valid_mask]

        if len(candidate_tag_rows) == 0:
            return scores

        query_vector = self.tag_matrix.getrow(
            query_tag_row
        )

        similarity = (
            self.tag_matrix[candidate_tag_rows]
            @ query_vector.T
        ).toarray().ravel()

        scores[valid_catalogue_rows] = similarity

        return scores


    def _score_tfidf_signal(self, query_index):
        scores = np.full(
            len(self.catalogue),
            np.nan,
            dtype=np.float32
        )

        if not self.tfidf_nonzero[query_index]:
            return scores

        query_vector = self.tfidf_matrix.getrow(
            query_index
        )

        similarity = (
            self.tfidf_matrix @ query_vector.T
        ).toarray().ravel()

        scores[self.tfidf_nonzero] = (
            similarity[self.tfidf_nonzero]
        )

        return scores


    def _score_semantic_signal(self, query_index):
        scores = np.full(
            len(self.catalogue),
            np.nan,
            dtype=np.float32
        )

        query_embedding_row = (
            self.catalogue_embedding_rows[query_index]
        )

        if query_embedding_row < 0:
            return scores

        valid_catalogue_rows = np.flatnonzero(
            self.catalogue_embedding_rows >= 0
        )

        if len(valid_catalogue_rows) == 0:
            return scores

        candidate_embedding_rows = (
            self.catalogue_embedding_rows[valid_catalogue_rows]
        )

        query_vector = self.semantic_embeddings[
            query_embedding_row
        ]

        similarity = (
            self.semantic_embeddings[candidate_embedding_rows]
            @ query_vector
        )

        scores[valid_catalogue_rows] = similarity

        return scores


    @staticmethod
    def _combine_signals(tag_scores, tfidf_scores, semantic_scores):
        """
        Candidate-wise weighted average.

        If a candidate lacks one signal, the remaining available
        weights are renormalized rather than treating missing
        values as zero.
        """

        signal_data = [
            (tag_scores, SimilarAnimeService.TAG_WEIGHT),
            (tfidf_scores, SimilarAnimeService.TFIDF_WEIGHT),
            (semantic_scores, SimilarAnimeService.SEMANTIC_WEIGHT),
        ]

        numerator = np.zeros(
            len(tag_scores),
            dtype=np.float64
        )

        denominator = np.zeros(
            len(tag_scores),
            dtype=np.float64
        )

        for scores, weight in signal_data:
            available = np.isfinite(scores)

            numerator[available] += (
                scores[available] * weight
            )

            denominator[available] += weight

        combined = np.full(
            len(tag_scores),
            np.nan,
            dtype=np.float64
        )

        valid = denominator > 0

        combined[valid] = (
            numerator[valid] / denominator[valid]
        )

        return combined


    # ----------------------------------------------------
    # 8. RESULT METADATA
    # ----------------------------------------------------

    @staticmethod
    def _first_nonempty(*values):
        for value in values:
            if value is None:
                continue

            if isinstance(value, str):
                value = value.strip()
                if not value:
                    continue
            else:
                try:
                    if pd.isna(value):
                        continue
                except (TypeError, ValueError):
                    pass

            return value

        return None

    def _get_anime_metadata(self, anime_id, catalogue_row):
        metadata = self.metadata_by_id.get(int(anime_id))

        if metadata is not None:
            metadata = dict(metadata)
        else:
            metadata = self.catalogue.iloc[
                catalogue_row
            ].to_dict()

        title = self._first_nonempty(
            metadata.get("master_title"),
            metadata.get("primary_title"),
            metadata.get("offline_title"),
            metadata.get("english_title"),
            metadata.get("title"),
            metadata.get("japanese_title"),
        )

        metadata["mal_id"] = int(anime_id)
        metadata["master_title"] = title
        metadata["title"] = title

        return metadata


    # ----------------------------------------------------
    # 9. PUBLIC RECOMMENDATION METHOD
    # ----------------------------------------------------

    def recommend(self, anime_id, limit=10):
        if not self.loaded:
            raise RuntimeError(
                "SimilarAnimeService is not loaded. "
                "Call load() first."
            )

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):
            raise ValueError(
                "limit must be a positive integer."
            )

        query_id = self._as_int(anime_id)

        if query_id is None:
            raise ValueError(
                f"Invalid anime ID: {anime_id}"
            )

        if query_id not in self.id_to_index:
            raise ValueError(
                f"Anime ID {query_id} not found in V1 catalogue."
            )

        query_index = self.id_to_index[query_id]

        # Compute all three locked V1 signals.
        tag_scores = self._score_tag_signal(
            query_index,
            query_id
        )

        tfidf_scores = self._score_tfidf_signal(
            query_index
        )

        semantic_scores = self._score_semantic_signal(
            query_index
        )

        hybrid_scores = self._combine_signals(
            tag_scores,
            tfidf_scores,
            semantic_scores
        )

        # Remove the query's own franchise and directly
        # linked 'Other' entries according to the
        # validated graph policy.
        excluded_ids = self._get_franchise_exclusion_ids(
            query_id
        )

        excluded_ids.add(query_id)

        candidate_indices = np.flatnonzero(
            np.isfinite(hybrid_scores)
        )

        ranked_indices = sorted(
            (
                index
                for index in candidate_indices
                if self.catalogue_ids[index] not in excluded_ids
            ),
            key=lambda index: (
                -float(hybrid_scores[index]),
                self.catalogue_ids[index]
            )
        )

        results = []

        for rank, index in enumerate(ranked_indices[:limit], 1):
            candidate_id = self.catalogue_ids[index]

            available_signals = []

            if np.isfinite(tag_scores[index]):
                available_signals.append("tags")

            if np.isfinite(tfidf_scores[index]):
                available_signals.append("tfidf_synopsis")

            if np.isfinite(semantic_scores[index]):
                available_signals.append("semantic_synopsis")

            record = self._get_anime_metadata(
                candidate_id,
                index
            )

            record.update({
                "mal_id": candidate_id,

                # Preserve the catalogue's original rating
                # field named 'score'. The similarity score
                # is exposed separately.
                "match_score": round(
                    float(hybrid_scores[index]), 6
                ),

                "hybrid_score": round(
                    float(hybrid_scores[index]), 6
                ),

                "recommendation_score": round(
                    float(hybrid_scores[index]), 6
                ),

                "tag_score": (
                    round(float(tag_scores[index]), 6)
                    if np.isfinite(tag_scores[index])
                    else None
                ),

                "tfidf_score": (
                    round(float(tfidf_scores[index]), 6)
                    if np.isfinite(tfidf_scores[index])
                    else None
                ),

                "semantic_score": (
                    round(float(semantic_scores[index]), 6)
                    if np.isfinite(semantic_scores[index])
                    else None
                ),

                "scoring_status": "baseline_v1_hybrid",
                "signals_available": available_signals,
                "recommendation_rank": rank,
            })

            results.append(record)

        return results
