# KAIRO - Anime Recommendation System

KAIRO is a content-based anime recommendation system built to help users discover anime through similarity matching and natural-language search.

Instead of relying only on popularity or genre matching, KAIRO combines anime metadata, synopsis text, and semantic representations to identify recommendations with related themes and narratives.

## Features

- **Anime Search:** Search the anime catalogue by title.
- **Anime Details:** View available information such as synopsis, genres, score, format, release year, episodes, status, and studio.
- **Similar Anime:** Get recommendations using a hybrid content-based scoring approach.
- **Discovery:** Search for anime using natural-language descriptions, themes, and narrative concepts.
- **Recommendation Feedback:** Submit feedback on recommendations through the feedback API.

## Screenshots

### Home
![KAIRO Home](docs/screenshots/01-home.png)

### Anime Search
![Anime Search Results](docs/screenshots/02-search-results.png)

### Anime Details
![Anime Details](docs/screenshots/03-anime-details.png)

### Similar Anime
![Similar Anime Recommendations](docs/screenshots/04-similar-anime.png)

### Natural-Language Discovery
![Discovery Interface](docs/screenshots/05-discovery-interface.png)

### Discovery Results
![Discovery Results - Top](docs/screenshots/06-discovery-results.png)

![Discovery Results - More Results](docs/screenshots/06.2-discovery-results.png)

### Discovery Anime Details
![Discovery Anime Detail](docs/screenshots/07-discovery-anime-detail.png)

## Recommendation Methodology

### 1. Similar Anime: Hybrid Content-Based Filtering

The Similar Anime engine combines three independent content signals:

| Signal | Weight | Purpose |
|---|---:|---|
| Tag similarity | 0.50 | Compares normalized anime tags |
| Synopsis TF-IDF similarity | 0.30 | Compares important synopsis terms |
| Semantic similarity | 0.20 | Compares contextual synopsis meaning |

The final score is calculated using a weighted combination:

\[
S(a,b)=0.50T(a,b)+0.30F(a,b)+0.20E(a,b)
\]

Where:
- \(T\) represents tag similarity.
- \(F\) represents TF-IDF similarity.
- \(E\) represents semantic similarity.

Cosine similarity is used to compare normalized feature representations.

When a signal is unavailable for a candidate, the remaining available weights are renormalized. This prevents missing data from automatically lowering a recommendation's score.

The engine also excludes the source anime and related franchise entries using graph-based relationship traversal.

### 2. Natural-Language Discovery

Discovery is designed for queries such as:

- Anime about betrayal and revenge.
- Stories involving reincarnation and power progression.
- Anime about survival games and psychological conflict.

The system uses the `sentence-transformers/all-MiniLM-L6-v2` model to generate 384-dimensional semantic embeddings.

The retrieval process:

1. Encodes the user's query into a semantic vector.
2. Detects supported narrative concepts.
3. Expands supported concepts into additional retrieval prompts.
4. Retrieves candidate anime using precomputed synopsis embeddings.
5. Reranks candidates using semantic relevance, narrative evidence, and quality signals.
6. Returns the highest-ranked results.

The reranking score combines several components:

\[
S_{\text{final}} =
S_{\text{semantic}}+
B_{\text{concept}}+
B_{\text{narrative}}-
P_{\text{evidence}}-
P_{\text{quality}}+
B_{\text{audience}}
\]

The boosts and penalties are rule-based adjustments implemented in the discovery service. They are not a separately trained ranking model.

## Technical Architecture

```text
                 React Frontend
                       |
                       v
                 FastAPI Backend
                       |
          +------------+------------+
          |            |            |
          v            v            v
      Catalogue    Similar Anime  Discovery
       Search        Engine       Engine
          |            |            |
          v            v            v
       SQLite      Tags / TF-IDF  Sentence
       Database    / Embeddings   Embeddings
          |            |            |
          +------------+------------+
                       |
                       v
                 JSON Responses
                       |
                       v
                 React Interface
```

## Technology Stack

**Frontend**
- React
- Vite
- JavaScript
- CSS

**Backend**
- Python
- FastAPI
- Uvicorn
- SQLite

**Machine Learning and Data Processing**
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Joblib
- Sentence Transformers
- PyTorch

## Project Structure

```text
AnimeRecommendationSystem/
|
|-- app/
|   |-- modules/
|   |   |-- similar_anime/
|   |   |-- discovery/
|   |
|   |-- services/
|
|-- backend/
|   |-- main.py
|
|-- database/
|
|-- frontend/
|   |-- src/
|   |-- package.json
|   |-- package-lock.json
|
|-- docs/
|   |-- screenshots/
|   |-- TECHNICAL_DOCUMENTATION.md
|
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Running the Project

### Prerequisites

- Python 3.10+
- Node.js 22+
- npm
- Required project data and model artifacts

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd AnimeRecommendationSystem
```

### 2. Set up the Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Start the backend

From the project root:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 4. Install frontend dependencies

Open another terminal:

```bash
cd frontend
npm ci
```

### 5. Start the frontend

```bash
npm run dev
```

Open the local Vite URL shown in the terminal, normally `http://localhost:5173`.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Backend health information |
| GET | `/api/anime/search` | Search anime |
| GET | `/api/anime/{anime_id}` | Retrieve anime details |
| GET | `/api/anime/{anime_id}/synopsis` | Retrieve synopsis |
| GET | `/api/anime/{anime_id}/similar` | Similar anime recommendations |
| GET | `/api/discovery/search` | Natural-language discovery |
| GET | `/api/anime/{anime_id}/watch-order` | Watch-order endpoint |
| POST | `/api/feedback` | Submit recommendation feedback |

## Data and Model Requirements

The Git repository does not include the large catalogue databases, trained model files, recovered embedding arrays, checkpoints, or development backups.

These assets are excluded to keep the repository manageable. A complete local deployment requires the corresponding project assets and their expected directory structure.

The Python dependency list and frontend lockfile are included separately.

## Limitations and Future Work

- Discovery's narrative evidence currently relies partly on keyword-based concept matching, so paraphrased descriptions may not always be recognized.
- Recommendation quality depends on the completeness and alignment of the underlying catalogue and model assets.
- Recommendation feedback is stored, but does not automatically retrain the recommendation models.
- Franchise exploration and additional discovery capabilities remain potential future improvements.
- Movies support is not part of the current working feature set.

## Technical Documentation

For the detailed implementation, mathematical explanations, retrieval pipeline, scoring logic, architecture decisions, and engineering trade-offs, see:

[`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md)

## Author

**Rohit Singh Bisht**

B.Sc. Data Science and Artificial Intelligence

Project: KAIRO Anime Recommendation System