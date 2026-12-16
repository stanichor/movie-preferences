from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from paths import DATA, WORK, ESTIMATES


from preference_prior.fit_factor_structure import FACTOR_TITLES
MODEL_FILE = ESTIMATES / "model.json"
EMBEDDINGS_FILE = WORK / "movie-embeddings.json"
MOVIES_FILE = DATA / "movies.csv"
RATINGS_FILE = DATA / "ratings.csv"
OUTPUT = WORK / "movie-examples.md"
TAIL_FRACTION = 0.02
MAX_TAIL_FRACTION = 0.05
MOVIES_PER_POLE = 12
POPULAR_SHORTLIST = 25
PREFERRED_MIN_RATINGS = 5_000


def markdown_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def movie_rating_counts() -> dict[str, int]:
    movies = pd.read_csv(MOVIES_FILE, usecols=["movieId", "title"])
    counts_by_id = np.zeros(int(movies["movieId"].max()) + 1, dtype=np.int64)
    for chunk in pd.read_csv(
        RATINGS_FILE,
        usecols=["movieId"],
        dtype={"movieId": "int32"},
        chunksize=2_000_000,
    ):
        counts_by_id += np.bincount(
            chunk["movieId"].to_numpy(), minlength=len(counts_by_id)
        )
    counts_by_title: dict[str, int] = defaultdict(int)
    for movie_id, title in movies.itertuples(index=False, name=None):
        counts_by_title[title] += int(counts_by_id[movie_id])
    return counts_by_title


def factor_title(number: int) -> str:
    return FACTOR_TITLES[number]


def main() -> None:
    model = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    embeddings = json.loads(EMBEDDINGS_FILE.read_text(encoding="utf-8"))
    counts_by_title = movie_rating_counts()
    titles = [title for title in embeddings if counts_by_title.get(title, 0) > 0]
    vectors = np.asarray([embeddings[title] for title in titles], dtype=float)
    loadings = np.asarray(model["pattern_loadings_coefficient_units"], dtype=float)
    if vectors.shape[1] != loadings.shape[0]:
        raise ValueError("Movie embeddings and preference-factor loadings do not align")
    scores = vectors @ loadings
    score_sd = scores.std(axis=0)
    if np.any(score_sd == 0):
        raise ValueError("A preference factor has no variation across movies")
    standardized_scores = (scores - scores.mean(axis=0)) / score_sd
    counts = np.asarray([counts_by_title[title] for title in titles], dtype=np.int64)
    tail_size = max(MOVIES_PER_POLE, math.ceil(TAIL_FRACTION * len(titles)))
    max_tail_size = max(tail_size, math.ceil(MAX_TAIL_FRACTION * len(titles)))

    lines = [
        "# Movies that distinguish the preference factors",
        "",
        "These are examples from MovieLens movies with genome-based embeddings. "
        "For each factor and each pole, candidates are the most extreme "
        f"{TAIL_FRACTION:.0%} of movies by factor score (widened to "
        f"{MAX_TAIL_FRACTION:.0%} if too few have "
        f"{PREFERRED_MIN_RATINGS:,} ratings). From the "
        f"{POPULAR_SHORTLIST} most-rated candidates, prefer those with at least "
        f"{PREFERRED_MIN_RATINGS:,} ratings (relaxing this floor when necessary). "
        "The twelve whose target "
        "factor effect is largest relative to their strongest other factor "
        "effect are shown. Effects are standardized by their across-movie "
        "SDs for this distinctiveness comparison. MovieLens rating count "
        "is a proxy for recognizability, not film quality. The same movie "
        "can appear under more than one factor.",
        "",
        "The score is the dot product of a movie's saved 115-dimensional "
        "embedding and that factor's **coefficient-unit pattern loadings**. "
        "It is the change in predicted within-user-standardized rating for "
        "a one-SD increase in that preference factor, holding the other "
        "preference factors fixed. Positive and negative refer to the arbitrary "
        "orientation of each factor; they do not mean good and bad movies. "
        "The population-average preference was not used to select examples.",
        "",
        "The 'strongest other' column identifies the other factor with the "
        "largest across-movie-standardized effect; its displayed score is "
        "in the same rating units as the target score. The "
        "labels are provisional. These examples can help assess whether "
        "a factor has a coherent interpretation; a recognizable film can "
        "still carry substantial signal from other factors.",
        "",
    ]
    for factor in range(scores.shape[1]):
        number = factor + 1
        name = factor_title(number)
        lines += [
            f"## Factor {number:02d}: {markdown_cell(name)}",
            "",
            "| Pole | Movie | Factor score | Strongest other factor | MovieLens ratings |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        other_effects = np.abs(standardized_scores).copy()
        other_effects[:, factor] = 0
        strongest_other = np.argmax(other_effects, axis=1)
        distinctiveness = (
            np.abs(standardized_scores[:, factor])
            / np.maximum(
                other_effects[np.arange(len(titles)), strongest_other],
                np.finfo(float).eps,
            )
        )
        for pole, direction in (("Positive", 1), ("Negative", -1)):
            ordered = np.argsort(-direction * scores[:, factor], kind="stable")
            tail = ordered[:tail_size]
            popular = sorted(
                tail,
                key=lambda i: (-counts[i], -direction * scores[i, factor], titles[i]),
            )[:POPULAR_SHORTLIST]
            if counts[popular[MOVIES_PER_POLE - 1]] < PREFERRED_MIN_RATINGS:
                popular = sorted(
                    ordered[:max_tail_size],
                    key=lambda i: (-counts[i], -direction * scores[i, factor], titles[i]),
                )[:POPULAR_SHORTLIST]
            minimum_ratings = min(PREFERRED_MIN_RATINGS, counts[popular[MOVIES_PER_POLE - 1]])
            eligible = [i for i in popular if counts[i] >= minimum_ratings]
            chosen = sorted(
                eligible,
                key=lambda i: (-distinctiveness[i], -counts[i], titles[i]),
            )[:MOVIES_PER_POLE]
            chosen.sort(key=lambda i: -direction * scores[i, factor])
            for index in chosen:
                other = int(strongest_other[index])
                lines.append(
                    f"| {pole} | {markdown_cell(titles[index])} | "
                    f"{scores[index, factor]:+.3f} | "
                    f"F{other + 1:02d} ({scores[index, other]:+.3f}) | "
                    f"{counts[index]:,} |"
                )
        lines.append("")

    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Saved {OUTPUT}: {scores.shape[1]} factors, "
        f"{len(titles):,} movies, {tail_size} candidates per pole"
    )


if __name__ == "__main__":
    main()
