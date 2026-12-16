from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from preparation.build_embeddings import load_genome_matrix
from paths import DATA, WORK, ESTIMATES


MIN_RATINGS = 1_000
CANDIDATE_COUNT = 12
EXAMPLE_COUNT = 5
EXTREME_COUNT = 2
TAG_COUNT = 8


def display_title(title: str) -> str:
    """Move MovieLens' trailing English article to the front."""
    match = re.match(r"^(.*), (The|A|An)( \(.*\))$", title)
    if match:
        return f"{match.group(2)} {match.group(1)}{match.group(3)}"
    return title


def movie_examples(
    scores: np.ndarray, titles: list[str], rating_counts: np.ndarray,
    eligible: np.ndarray, high: bool,
) -> list[dict[str, str | float]]:
    ordered = eligible[np.argsort(scores[eligible])]
    candidates = ordered[-CANDIDATE_COUNT:] if high else ordered[:CANDIDATE_COUNT]
    extremes = candidates[-EXTREME_COUNT:] if high else candidates[:EXTREME_COUNT]
    remaining = candidates[:-EXTREME_COUNT] if high else candidates[EXTREME_COUNT:]
    direction = scores[remaining] if high else -scores[remaining]
    popularity = np.log1p(rating_counts[remaining])
    direction = (direction - direction.min()) / (np.ptp(direction) or 1)
    popularity = (popularity - popularity.min()) / (np.ptp(popularity) or 1)
    balanced = remaining[
        np.argsort(direction + 0.6 * popularity)[-(EXAMPLE_COUNT - EXTREME_COUNT):]
    ]
    familiar = np.concatenate((extremes, balanced))
    familiar = familiar[np.argsort(scores[familiar])]
    if high:
        familiar = familiar[::-1]
    return [
        {
            "title": display_title(titles[index]),
            "score": round(float(scores[index]), 2),
        }
        for index in familiar
    ]


def build_data() -> dict:
    embeddings = json.loads(
        (WORK / "movie-embeddings.json").read_text(encoding="utf-8")
    )
    factor_names = json.loads(
        (WORK / "factor-tags.json").read_text(encoding="utf-8")
    )
    titles = list(embeddings)
    scores = np.asarray(list(embeddings.values()), dtype=np.float64)
    if scores.shape != (len(titles), 115):
        raise ValueError("Expected 115 saved movie dimensions")
    title_to_index = {title: index for index, title in enumerate(titles)}

    tag_table = pd.read_csv(DATA / "genome-tags.csv")
    movie_ids, relevance = load_genome_matrix()
    labels = tag_table.tag.tolist()
    r = np.corrcoef(relevance[:, labels.index("vampire")], relevance[:, labels.index("vampires")])[0,1]
    print(f"Vampire tag correlation across {len(movie_ids):,} IDs: {r:.8f}")
    if relevance.shape != (13816,1128) or round(r,2) != .99:
        raise ValueError("Tag inputs disagree with the article")
    if relevance.shape[1] != len(tag_table):
        raise ValueError("Genome score and tag columns do not match")
    movies = pd.read_csv(
        DATA / "movies.csv", usecols=["movieId", "title"]
    )
    movie_id_to_title = dict(zip(movies.movieId, movies.title))
    title_indices = np.asarray(
        [title_to_index[movie_id_to_title[int(movie_id)]] for movie_id in movie_ids],
        dtype=np.int32,
    )
    tag_sums = np.zeros((len(titles), relevance.shape[1]), dtype=np.float64)
    duplicate_counts = np.zeros(len(titles), dtype=np.int32)
    for index, row in zip(title_indices, relevance):
        tag_sums[index] += row
        duplicate_counts[index] += 1
    if np.any(duplicate_counts == 0):
        raise ValueError("A saved embedding has no genome tag row")
    tag_sums /= duplicate_counts[:, None]

    centered_scores = scores - scores.mean(axis=0)
    centered_tags = tag_sums - tag_sums.mean(axis=0)
    correlations = centered_scores.T @ centered_tags
    correlations /= np.sqrt(
        np.sum(centered_scores**2, axis=0)[:, None]
        * np.sum(centered_tags**2, axis=0)[None, :]
    )
    if not np.all(np.isfinite(correlations)):
        raise ValueError("Nonfinite movie-dimension/tag correlation")

    rating_counts_by_id = pd.read_csv(
        DATA / "ratings.csv",
        usecols=["movieId"], dtype={"movieId": "int32"},
    ).groupby("movieId").size()
    rating_counts = np.zeros(len(titles), dtype=np.int32)
    for movie_id, count in rating_counts_by_id.items():
        index = title_to_index.get(movie_id_to_title.get(int(movie_id), ""))
        if index is not None:
            rating_counts[index] += count
    eligible = np.flatnonzero(rating_counts >= MIN_RATINGS)
    if len(eligible) < CANDIDATE_COUNT:
        raise ValueError("Too few rated movies to select recognizable examples")

    tags = tag_table.tag.tolist()
    dimensions = []
    for index in range(scores.shape[1]):
        most_correlated = np.argsort(correlations[index])[-TAG_COUNT:][::-1]
        dimensions.append({
            "number": index + 1,
            "name": factor_names[str(index)],
            "tags": [
                {"name": tags[tag], "r": round(float(correlations[index, tag]), 3)}
                for tag in most_correlated
            ],
            "high": movie_examples(scores[:, index], titles, rating_counts, eligible, True),
            "low": movie_examples(scores[:, index], titles, rating_counts, eligible, False),
        })
    print(
        f"Built {len(dimensions)} dimensions from {len(titles):,} movies; "
        f"{len(eligible):,} have at least {MIN_RATINGS:,} ratings."
    )
    return {
        "movie_count": len(titles),
        "minimum_ratings": MIN_RATINGS,
        "candidate_count": CANDIDATE_COUNT,
        "extreme_count": EXTREME_COUNT,
        "dimensions": dimensions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = build_data()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
