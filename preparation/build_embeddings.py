from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from factor_analysis import EFA
from paths import DATA, WORK, RESULTS


N_FACTORS = 115
EMBEDDINGS_FILE = WORK / "movie-embeddings.json"
FACTOR_TAGS_FILE = WORK / "factor-tags.json"

# Use the final hand-curated names, including edits made after the numerical fit.
LABELS = json.loads((RESULTS / "factor-tags.json").read_text())
FACTOR_LABELS = tuple(LABELS[str(i)] for i in range(N_FACTORS))


def load_genome_matrix() -> tuple[np.ndarray, np.ndarray]:
    """Load complete movie-by-tag rows in genome-tag order."""
    tag_ids = pd.read_csv(DATA / "genome-tags.csv")["tagId"].to_numpy()
    scores = pd.read_csv(
        DATA / "genome-scores.csv",
        dtype={"movieId": "int32", "tagId": "int16", "relevance": "float32"},
    )
    n_tags = len(tag_ids)
    if len(scores) % n_tags:
        raise ValueError("Genome scores do not form complete movie-by-tag rows")

    ids = scores["movieId"].to_numpy().reshape(-1, n_tags)
    tags = scores["tagId"].to_numpy().reshape(-1, n_tags)
    relevance = scores["relevance"].to_numpy().reshape(-1, n_tags)
    movie_ids = ids[:, 0].copy()
    if (
        not np.all(ids == movie_ids[:, None])
        or len(np.unique(movie_ids)) != len(movie_ids)
        or not np.all(tags == tag_ids[None, :])
        or not np.all(np.isfinite(relevance))
    ):
        raise ValueError("Genome scores contain missing, duplicated, or unordered tags")
    return movie_ids, relevance


def factor_names() -> dict[str, str]:
    """Return zero-based factor labels in the existing JSON format."""
    if len(FACTOR_LABELS) != N_FACTORS:
        raise ValueError("There must be one label for each factor")
    return {str(index): label for index, label in enumerate(FACTOR_LABELS)}


def create_embeddings() -> None:
    movie_ids, relevance = load_genome_matrix()
    tag_table = pd.read_csv(DATA / "genome-tags.csv")
    tags = tag_table["tag"].tolist()
    if relevance.shape[1] != len(tags):
        raise ValueError("Genome tag names and relevance columns do not match")

    # Standardize each tag across every genome-scored movie before fitting.
    standardized = StandardScaler().fit_transform(relevance.astype(np.float64))
    model = EFA(n_components=N_FACTORS, rotation="varimax")
    model.fit_from_data(standardized, feature_names=tags)
    scores = model.transform(standardized)
    loadings = model.factors.copy()

    # Orient each factor so its largest absolute tag loading is positive.
    strongest = np.argmax(np.abs(loadings), axis=1)
    signs = np.sign(loadings[np.arange(N_FACTORS), strongest])
    loadings *= signs[:, None]
    scores *= signs[None, :]

    movies = pd.read_csv(DATA / "movies.csv", usecols=["movieId", "title"])
    id_to_title = dict(zip(movies["movieId"], movies["title"]))
    title_scores: dict[str, list[np.ndarray]] = defaultdict(list)
    for movie_id, score in zip(movie_ids, scores):
        title_scores[id_to_title[int(movie_id)]].append(score)

    # Distinct MovieLens IDs can share a title; average instead of silently
    # overwriting an earlier embedding in the title-keyed JSON format.
    titles = list(title_scores)
    unique_scores = np.stack([np.mean(title_scores[title], axis=0) for title in titles])
    # Standardize each factor across the movies that will actually be saved.
    # This is distinct from unit-normalizing each movie vector.
    score_sd = unique_scores.std(axis=0)
    if np.any(score_sd == 0) or not np.all(np.isfinite(score_sd)):
        raise ValueError("Factor scores have a zero or nonfinite standard deviation")
    unique_scores = (unique_scores - unique_scores.mean(axis=0)) / score_sd
    embeddings = dict(zip(titles, unique_scores.tolist()))
    factor_tags = factor_names()
    EMBEDDINGS_FILE.write_text(json.dumps(embeddings, ensure_ascii=False, separators=(",", ":")))
    FACTOR_TAGS_FILE.write_text(json.dumps(factor_tags, ensure_ascii=False, indent=2) + "\n")
    print(
        f"Saved {len(embeddings)} movies and {N_FACTORS} factors "
        f"({len(movie_ids) - len(embeddings)} duplicate titles)."
    )


if __name__ == "__main__":
    create_embeddings()
