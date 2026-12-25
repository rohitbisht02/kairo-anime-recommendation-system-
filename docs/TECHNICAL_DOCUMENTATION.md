# KAIRO: Technical Documentation

## 1. Project Overview

KAIRO is a content-based anime recommendation and discovery system.

The project has two primary recommendation capabilities:

1. **Similar Anime:** Finds anime related to a selected anime using tags, synopsis text, and semantic representations.
2. **Natural-Language Discovery:** Finds anime based on descriptions of themes, concepts, and narrative elements entered by the user.

The system uses a React frontend, FastAPI backend, SQLite catalogue database, precomputed feature representations, and machine learning models.

The main objective was to move beyond simple genre-based recommendations and explore different ways of representing anime content computationally.

---

## 2. System Architecture

The application follows a frontend-backend architecture.

```text
User
 |
 v
React Frontend
 |
 v
FastAPI Backend
 |
 +-------------------------+
 |                         |
 v                         v
Anime Catalogue       Recommendation Services
 |                         |
 v                         +-------------------+
SQLite Database            |                   |
                       Similar Anime       Discovery
                           Engine             Engine
                              |                 |
                              v                 v
                        Tag Features      Sentence Embeddings
                        TF-IDF Matrix     Narrative Metadata
                        Semantic Vectors  Reranking Logic
                              |                 |
                              +--------+--------+
                                       |
                                       v
                                Ranked Results
                                       |
                                       v
                                React Frontend
```

### Main components

| Component | Responsibility |
|---|---|
| React | User interface and interactions |
| FastAPI | API routing and request handling |
| SQLite | Anime catalogue and relationship data |
| Similar Anime service | Hybrid content-based recommendations |
| Discovery service | Semantic retrieval and narrative-aware reranking |
| Precomputed matrices | Efficient similarity calculations |
| Feedback service | Stores user recommendation feedback |

---

## 3. Anime Catalogue and Data Representation

The catalogue provides the information required by the recommendation engines.

Relevant fields include:

- Anime identifiers (MAL IDs)
- Anime titles and alternate titles
- Synopsis
- Genres
- Normalized tags
- Classified tags
- Studios
- Ratings and metadata
- Franchise relationships
- Narrative themes and structures

The catalogue contains approximately 31,050 anime entries.

### Why catalogue alignment matters

The Similar Anime and Discovery systems use precomputed feature representations.

These representations must map to the correct anime records.

For example, if catalogue row 100 represents anime A, the corresponding TF-IDF row and embedding mapping must also identify anime A.

An incorrect alignment could produce recommendations using another anime's features.

The implementation validates important alignment properties, including row counts, duplicate identifiers, and embedding-to-catalogue mappings.

---

# PART A: SIMILAR ANIME RECOMMENDATION ENGINE

## 4. Problem Definition

Given a source anime, the objective is to identify other anime with similar content.

A basic approach would compare genres.

However, two anime can share genres without having similar stories. Likewise, two anime can have different genres but share themes, narrative patterns, or story concepts.

Therefore, KAIRO uses three content signals:

1. Tag similarity
2. Synopsis TF-IDF similarity
3. Semantic synopsis similarity

The final recommendation score combines these signals.

## 5. Tag-Based Similarity

### 5.1 Why tags?

Tags provide structured information about anime content.

Examples include:

- Revenge
- Psychological
- Time Travel
- Survival
- Supernatural
- Military

Tags are useful because they represent recognizable content characteristics rather than relying entirely on raw text.

### 5.2 MultiLabelBinarizer

Anime can have multiple tags.

MultiLabelBinarizer converts collections of tags into a binary feature representation.

Example:

| Anime | Revenge | Psychological | Supernatural |
|---|---:|---:|---:|
| Anime A | 1 | 1 | 0 |
| Anime B | 1 | 0 | 1 |
| Anime C | 0 | 1 | 0 |

Each anime becomes a feature vector.

The implementation combines normalized and classified tags, removes duplicates, and creates a sparse matrix.

A sparse matrix is useful because most anime contain only a small subset of all possible tags.

### 5.3 L2 Normalization

Each feature vector is normalized:

\[
\hat{x}=\frac{x}{\|x\|_2}
\]

This reduces the influence of vector magnitude.

### 5.4 Cosine Similarity

Similarity is calculated using:

\[
\operatorname{Cosine}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Because the vectors are normalized, cosine similarity becomes a dot product:

\[
\operatorname{Similarity}(A,B)=\hat{A}\cdot\hat{B}
\]

A higher score indicates greater overlap between the tag representations.

---

## 6. Synopsis TF-IDF Similarity

### 6.1 Why TF-IDF?

Tags provide structured information, but they cannot capture every detail of a story.

A synopsis contains additional information about:

- Story events
- Characters
- Conflicts
- Settings
- Narrative concepts

TF-IDF converts text into numerical vectors while giving greater importance to terms that are informative within the document collection.

### 6.2 Term Frequency

Term Frequency measures how frequently a term occurs in a document.

\[
TF(t,d)=\text{frequency of term }t\text{ in document }d
\]

### 6.3 Inverse Document Frequency

Inverse Document Frequency reduces the importance of words that appear in many documents.

A commonly used formulation is:

\[
IDF(t)=\log\left(\frac{N}{DF(t)}\right)
\]

Where:

- \(N\) is the total number of documents.
- \(DF(t)\) is the number of documents containing term \(t\).

### 6.4 TF-IDF Weight

\[
TFIDF(t,d)=TF(t,d)\times IDF(t)
\]

The resulting document vectors represent the importance of terms within each synopsis.

### 6.5 Similarity Calculation

The implementation uses a precomputed, normalized TF-IDF matrix.

Cosine similarity is calculated through vector dot products:

\[
S_{\text{TF-IDF}}(A,B)=
\hat{A}_{TFIDF}\cdot\hat{B}_{TFIDF}
\]

This allows the system to compare synopsis vocabulary efficiently without rebuilding the entire representation for every request.

### Limitation

TF-IDF is based on vocabulary overlap.

For example, two anime may describe similar concepts using different words. TF-IDF may not recognize their relationship if the important terms do not overlap.

This is one reason semantic embeddings were added.

---

## 7. Semantic Synopsis Similarity

### 7.1 Why semantic embeddings?

Traditional text vectorization focuses heavily on individual terms.

Semantic embeddings represent text in a numerical vector space where contextual relationships can be captured.

For KAIRO, synopsis embeddings have 384 dimensions.

The system uses precomputed semantic embeddings rather than generating every anime embedding during each recommendation request.

### 7.2 Vector Representation

An anime synopsis is represented as:

\[
E_A=[e_1,e_2,\ldots,e_{384}]
\]

Each anime has a corresponding embedding vector.

### 7.3 Semantic Similarity

After L2 normalization:

\[
S_{\text{Semantic}}(A,B)=
\hat{E}_A\cdot\hat{E}_B
\]

This measures similarity between the semantic representations.

### Advantages

- Can capture contextual relationships.
- Can identify related descriptions with different wording.
- Provides information that tag matching and TF-IDF may miss.

### Limitations

Semantic similarity is not the same as narrative understanding. Similar wording or broad contextual meaning does not guarantee that two anime have the same story structure or viewing experience.

---

## 8. Hybrid Recommendation Scoring

Using only one representation would introduce limitations.

Therefore, KAIRO combines the three similarity signals.

### 8.1 Selected weights

| Feature | Weight |
|---|---:|
| Tag similarity | 0.50 |
| TF-IDF similarity | 0.30 |
| Semantic similarity | 0.20 |

The final score is:

\[
S(A,B)=
0.50S_T+
0.30S_F+
0.20S_E
\]

Where:

- \(S_T\) = tag similarity
- \(S_F\) = TF-IDF similarity
- \(S_E\) = semantic similarity

### 8.2 Why these weights?

Tags receive the highest weight because they provide structured and interpretable information about anime content.

TF-IDF receives the second-highest weight because synopsis vocabulary contributes useful story-specific evidence.

Semantic similarity receives the remaining weight to capture contextual relationships that may not be visible through exact vocabulary overlap.

These are selected engineering weights, not weights learned automatically through model training.

### 8.3 Missing Signal Handling

Not every candidate necessarily has all three feature representations.

The system excludes unavailable signals and renormalizes the remaining weights.

The generalized formula is:

\[
S(A,B)=
\frac{\sum_{i\in V}w_iS_i(A,B)}
{\sum_{i\in V}w_i}
\]

Where:

- \(V\) is the set of available signals.
- \(w_i\) is the weight assigned to a signal.
- \(S_i\) is its similarity score.

This prevents missing data from automatically penalizing a candidate.

---

## 9. Franchise Exclusion

A recommendation system should avoid returning entries that belong to the same franchise as the source anime when the objective is to discover something new.

KAIRO uses graph-based relationship traversal.

### 9.1 Graph Representation

Anime entries are treated as nodes.

Relationships between anime are represented as edges.

Examples include:

- Prequel
- Sequel
- Side Story
- Summary
- Alternative Version
- Spin Off
- Parent Story
- Alternative Setting
- Adaptation
- Full Story

### 9.2 Breadth-First Search

The implementation builds an undirected relationship graph and uses Breadth-First Search (BFS) to traverse core franchise relationships.

BFS explores neighboring nodes level by level.

The traversal identifies anime connected through the supported core relationships.

### 9.3 Special Handling of Other Relationships

The `Other` relationship is handled differently.

Direct `Other` neighbors of core franchise members are included in the exclusion set, but traversal does not continue through those `Other` edges.

This avoids uncontrolled expansion through loosely related entries.

Character relationships are ignored.

### 9.4 Final Filtering

The recommendation service excludes:

- The source anime itself.
- Anime connected through the franchise exclusion policy.

Remaining candidates are sorted by:

1. Hybrid recommendation score, descending.
2. MAL ID, ascending, as a deterministic tie-break.

---

# PART B: NATURAL-LANGUAGE DISCOVERY ENGINE

## 10. Problem Definition

Similar Anime starts with an existing anime.

Discovery starts with a user's description.

For example:

> Find anime involving revenge, betrayal, and psychological conflict.

The objective is to identify anime whose content is semantically and narratively related to the user's query.

This requires a different retrieval process from the Similar Anime engine.

## 11. Sentence Transformer Embeddings

KAIRO uses:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts text into 384-dimensional embeddings.

Both the query and anime synopses are represented as vectors.

The model captures contextual information beyond exact keyword overlap.

### Query Encoding

Given a query \(q\):

\[
E_q=f(q)
\]

Where \(f\) is the sentence-transformer model.

The query vector is normalized before similarity calculations.

### Candidate Similarity

For anime synopsis embedding \(E_a\):

\[
S_{\text{semantic}}(q,a)=
\hat{E}_q\cdot\hat{E}_a
\]

The system uses precomputed synopsis embeddings for catalogue retrieval.

This avoids encoding the entire catalogue repeatedly during search.

---

## 12. Concept Detection and Query Expansion

A single natural-language query may contain several meaningful concepts.

For example:

> Anime about betrayal, revenge, and gaining power after being abandoned.

The discovery service identifies supported concepts such as:

- Betrayal
- Revenge
- Power progression

The service maintains concept aliases and expanded retrieval prompts for supported concepts.

### Why query expansion?

A user's wording may differ from the wording used in an anime synopsis.

For example, a user may search for gaining power after being abandoned, while a synopsis describes a protagonist who is betrayed and later becomes stronger.

Expanded prompts provide additional retrieval paths.

The candidate pool is formed from retrieval results for the original query and supported concept prompts.

This improves retrieval coverage, although it can also introduce less relevant candidates that must be filtered during reranking.

---

## 13. Candidate Retrieval

The Discovery service performs semantic retrieval using:

1. The original query embedding.
2. Concept-specific expanded prompt embeddings.

For each retrieval pool, the system selects candidates based on semantic similarity.

The configured candidate limit is 300 per retrieval pool.

The combined candidate pool can therefore be larger than 300 because results from multiple retrieval paths are combined.

The initial candidate ordering uses whole-query semantic similarity.

The candidates are then passed to the reranking stage.

---

## 14. Narrative-Aware Reranking

Semantic similarity alone may not adequately distinguish between anime with similar general subject matter.

For example, two anime may both involve revenge, but only one may contain the specific narrative elements requested.

KAIRO therefore applies additional evidence-based adjustments.

The final score is:

\[
\begin{aligned}
S_{\text{final}}={}&S_{\text{semantic}}\\
&+B_{\text{concept}}\\
&+B_{\text{narrative}}\\
&-P_{\text{evidence}}\\
&-P_{\text{quality}}\\
&+B_{\text{audience}}
\end{aligned}
\]

Each component has a specific purpose.

### 14.1 Concept Boost

The concept boost rewards candidates with stronger detected concept relevance.

The implementation uses:

\[
B_{\text{concept}}=
\min(0.025,\max(0,C-0.30)\times0.075)
\]

Where \(C\) is the concept score.

The boost is capped at 0.025.

### 14.2 Narrative Boost

The service checks narrative metadata, including:

- Master themes
- Narrative themes
- Narrative tropes

The implemented contributions are:

| Evidence | Boost |
|---|---:|
| Master theme | 0.035 |
| Narrative theme | 0.020 |
| Narrative trope | 0.0075 |

The total narrative boost is capped at 0.06.

Tropes are not treated as evidence for the isekai concept.

### 14.3 Concept Evidence Penalty

A candidate may be semantically similar to a query without having sufficient direct textual evidence for the requested concepts.

The evidence penalty is:

\[
P_{\text{evidence}}=
0.025(1-\text{coverage})
\]

Where coverage represents the detected concept evidence coverage.

This discourages candidates with weak concept evidence.

### 14.4 Quality Penalty

The service applies a penalty of 0.025 to candidates classified as non-primary confidence.

This helps distinguish stronger catalogue entries from reduced-confidence entries.

### 14.5 Audience Signals

Two audience-derived signals are used:

**Audience quality**

\[
B_{\text{quality}}=0.015\times Q
\]

**Audience engagement**

\[
B_{\text{engagement}}=0.005\times G
\]

Where \(Q\) and \(G\) are the corresponding audience signals.

These contribute to the final ranking but do not replace semantic relevance.

A Bayesian score percentile is loaded in the service but is not currently used in the final scoring formula.

---

## 15. Discovery Filtering

The active Discovery adapter configures:

- Reduced-confidence results: included.
- Hentai-rated entries: excluded.
- Candidate limit: 300 per retrieval pool.

The hentai filter checks the rating text for the hentai category.

This should not be interpreted as a comprehensive adult-content or age-suitability filter.

The service also uses catalogue quality information when evaluating candidates.

---

# PART C: BACKEND AND FEEDBACK

## 16. FastAPI Backend

FastAPI connects the frontend to the application services.

The backend provides endpoints for catalogue search, anime details, recommendations, discovery, synopsis retrieval, and feedback.

### API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health and catalogue information |
| GET | `/api/anime/search` | Search catalogue |
| GET | `/api/anime/{anime_id}` | Retrieve anime details |
| GET | `/api/anime/{anime_id}/synopsis` | Retrieve synopsis |
| GET | `/api/anime/{anime_id}/similar` | Similar Anime recommendations |
| GET | `/api/discovery/search` | Natural-language Discovery |
| GET | `/api/anime/{anime_id}/watch-order` | Watch-order service |
| POST | `/api/feedback` | Store recommendation feedback |

### Optional Service Loading

Some recommendation services are loaded through optional backend hooks.

If a service cannot be imported, its corresponding endpoint may be unavailable.

The health endpoint reports whether optional service imports are present. This does not prove that every model and feature index has loaded successfully or that every recommendation request will succeed.

### Synopsis Retrieval

The synopsis endpoint checks the local database first.

When necessary, it can use the Jikan API as a fallback.

Successful responses and missing results use separate cache durations to reduce unnecessary external requests.

---

## 17. Recommendation Feedback

KAIRO includes a feedback endpoint for recommendation interactions.

Feedback is stored in a separate SQLite database:

`database/kairo_feedback.db`

The backend:

1. Receives the feedback request.
2. Validates the source and recommended anime.
3. Assigns the reward value on the server.
4. Stores the feedback record.

The system does not automatically retrain its recommendation models from these feedback records.

The feedback infrastructure provides a foundation for future evaluation and personalization work.

---

# PART D: ENGINEERING DECISIONS

## 18. Why Content-Based Filtering?

Content-based filtering was selected because anime metadata and synopsis information are available for building item representations.

Collaborative filtering generally depends on sufficient user-item interaction data.

For a project where reliable user interaction history is limited, content-based filtering provides a practical starting point.

It also allows recommendations to be explained through the content signals used to compare anime.

## 19. Why Combine Multiple Similarity Methods?

Each representation has different strengths.

| Method | Strength | Limitation |
|---|---|---|
| Tags | Structured content information | Depends on tag quality and coverage |
| TF-IDF | Identifies important vocabulary overlap | Limited contextual understanding |
| Semantic embeddings | Captures contextual similarity | Similar meaning does not guarantee similar narrative |
| Hybrid scoring | Combines complementary signals | Requires careful weight selection |

The hybrid approach reduces dependence on a single representation.

## 20. Why Precompute Embeddings and Matrices?

Generating representations for an entire catalogue on every request would be computationally expensive.

KAIRO precomputes feature representations and loads them for recommendation requests.

Advantages:

- Avoids repeated vectorization.
- Reduces inference-time computation.
- Makes similarity calculations efficient.
- Supports consistent catalogue-wide comparisons.

The trade-off is that feature files must remain aligned with the catalogue and be regenerated when the underlying data changes.

## 21. Why Use Sparse Matrices?

Tag and TF-IDF representations can contain many zero values.

Sparse matrices store non-zero values efficiently instead of allocating memory for every possible feature.

This reduces memory consumption and supports efficient similarity calculations.

## 22. Why Use BFS for Franchise Exclusion?

Franchise relationships form a graph rather than a simple flat category.

BFS allows the system to discover indirectly connected entries.

It is a natural approach for traversing relationship graphs and gives explicit control over which relationship types can be followed.

---

# PART E: LIMITATIONS AND FUTURE WORK

## 23. Current Limitations

1. **Metadata dependency:** Recommendation quality depends on the completeness and correctness of catalogue metadata.
2. **Semantic ambiguity:** Embedding similarity does not guarantee narrative equivalence.
3. **Concept coverage:** Query expansion and narrative evidence only cover supported concepts.
4. **Keyword-based evidence:** Some narrative evidence relies on keyword matching and may miss paraphrases.
5. **Candidate limits:** Discovery retrieval pools are bounded, so relevant anime outside the retrieved candidates cannot be reranked.
6. **Feedback learning:** Feedback is stored but is not currently used for automatic model retraining.
7. **Asset requirements:** The system requires external catalogue and model assets that are not included in the source repository.
8. **Evaluation:** The project does not currently publish a verified benchmark demonstrating recommendation quality against a labelled ground-truth dataset.

## 24. Future Improvements

Potential improvements include:

- Expanding narrative concept coverage.
- Improving paraphrase-aware evidence extraction.
- Deduplicating candidates across retrieval paths.
- Optimizing metadata lookup and caching.
- Evaluating ranking quality using Precision@K, Recall@K, and NDCG@K.
- Using collected feedback for controlled recommendation evaluation and possible personalization.
- Improving asset packaging and deployment reproducibility.
- Completing additional features such as franchise exploration and movie support.

These are future improvements, not claims about the current implementation.

---

# PART F: INTERVIEW PREPARATION

## 25. How to Explain KAIRO in an Interview

**What problem does KAIRO solve?**

KAIRO helps users find anime based on content similarity and natural-language descriptions. It provides two different discovery approaches: recommendations from a selected anime and semantic retrieval from a user query.

**Why did you use hybrid content-based filtering?**

A single similarity method has limitations. Tags provide structured information, TF-IDF captures vocabulary overlap, and semantic embeddings capture contextual relationships. Combining them allows the recommendation system to use complementary content signals.

**Why did you use cosine similarity?**

Cosine similarity measures the angle between two vectors, allowing us to compare their direction rather than simply their magnitude. This is useful for normalized text and feature representations.

**What is the difference between TF-IDF and semantic embeddings?**

TF-IDF represents the importance of words within documents. Semantic embeddings represent text in a contextual vector space. TF-IDF relies more heavily on vocabulary overlap, while embeddings can identify related meanings even when wording differs.

**Why did you use Sentence Transformers?**

Sentence Transformers provide fixed-size semantic representations of text. This allows both user queries and anime synopses to be represented in the same vector space and compared using cosine similarity.

**Why use a hybrid system instead of one model?**

The representations capture different types of information. The hybrid system combines their strengths rather than depending on one representation.

**Does the system learn from user feedback?**

Feedback is stored in a separate database, but automatic model retraining is not implemented. The stored feedback can support future evaluation and personalization work.

---

## 26. Final Summary

KAIRO combines traditional information retrieval, machine learning representations, semantic search, graph traversal, and backend engineering.

The Similar Anime engine uses structured tags, TF-IDF vectors, and semantic embeddings in a weighted hybrid recommendation system.

The Discovery engine uses sentence-transformer embeddings, concept-based query expansion, candidate retrieval, and narrative-aware reranking.

The project demonstrates how different content representations can be combined into a practical recommendation and discovery application.