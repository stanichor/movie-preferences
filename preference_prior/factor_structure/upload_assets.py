from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from preference_prior.factor_structure.explorer import factor_names
from paths import DATA, WORK, ESTIMATES


SITE_ASSETS = WORK / "viewer" / "assets"
METADATA_FILE = SITE_ASSETS / "jsons" / "movie-preference-upload.json"
EMBEDDINGS_FILE = SITE_ASSETS / "data" / "movie-preference-embeddings.f32"


def add_id(mapping: dict[str, set[int]], identifier: str, index: int) -> None:
    if identifier:
        mapping[identifier].add(index)


def build_assets() -> tuple[dict, np.ndarray]:
    embeddings = json.loads(
        (WORK / "movie-embeddings.json").read_text(encoding="utf-8")
    )
    titles = list(embeddings)
    vectors = np.asarray(list(embeddings.values()), dtype=np.float64)
    model = json.loads((ESTIMATES / "model.json").read_text(encoding="utf-8"))
    prior = json.loads((ESTIMATES / "population-prior.json").read_text(encoding="utf-8"))
    loadings = np.asarray(model["pattern_loadings_coefficient_units"], dtype=np.float64)
    phi = np.asarray(model["factor_correlation"], dtype=np.float64)
    uniqueness = np.asarray(model["uniquenesses_coefficient_units_squared"], dtype=np.float64)
    mean = np.asarray(prior["mean"], dtype=np.float64)
    residual_variance = float(prior["residual_variance"])
    if (vectors.shape != (len(titles), 115) or loadings.shape != (115, 28)
            or phi.shape != (28, 28) or uniqueness.shape != (115,)
            or mean.shape != (115,) or residual_variance <= 0
            or not np.all(np.isfinite(vectors))):
        raise ValueError("Saved embeddings and preference models do not align")
    if model["coefficient_names"] != prior["factor_names"]:
        raise ValueError("Preference factor dimensions do not match the prior")

    covariance = loadings @ phi @ loadings.T + np.diag(uniqueness)
    coefficient_sds = np.sqrt(np.diag(covariance))
    precision = cho_solve(cho_factor(covariance, lower=True), np.eye(115))
    projection = phi @ loadings.T @ precision
    conditional_variance = np.diag(phi - projection @ loadings @ phi)
    if np.any(conditional_variance < 0) or not np.all(np.isfinite(precision)):
        raise ValueError("Invalid browser-side preference-factor posterior parameters")

    title_to_index = {title: index for index, title in enumerate(titles)}
    movie_ids: dict[str, set[int]] = defaultdict(set)
    imdb_ids: dict[str, set[int]] = defaultdict(set)
    tmdb_ids: dict[str, set[int]] = defaultdict(set)
    with (DATA / "movies.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            index = title_to_index.get(row["title"])
            if index is not None:
                add_id(movie_ids, row["movieId"], index)
    with (DATA / "links.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            indices = movie_ids.get(row["movieId"], ())
            for index in indices:
                imdb = row["imdbId"].strip()
                if imdb:
                    add_id(imdb_ids, "tt" + imdb.zfill(7), index)
                add_id(tmdb_ids, row["tmdbId"].strip(), index)

    def plain_ids(mapping: dict[str, set[int]]) -> dict[str, int | list[int]]:
        return {
            key: next(iter(values)) if len(values) == 1 else sorted(values)
            for key, values in mapping.items()
        }

    metadata = {
        "version": 2,
        "dimensions": 115,
        "factor_count": 28,
        "titles": titles,
        "factor_names": factor_names(28),
        "dimension_names": model["coefficient_names"],
        "coefficient_population_sds": coefficient_sds.tolist(),
        "ids": {
            "movielens": plain_ids(movie_ids),
            "imdb": plain_ids(imdb_ids),
            "tmdb": plain_ids(tmdb_ids),
        },
        "mean": mean.tolist(),
        "precision": precision.tolist(),
        "factor_projection": projection.tolist(),
        "conditional_factor_variances": conditional_variance.tolist(),
        "residual_variance": residual_variance,
    }
    return metadata, vectors.astype("<f4")


def main() -> None:
    metadata, vectors = build_assets()
    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METADATA_FILE.write_text(
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    EMBEDDINGS_FILE.write_bytes(vectors.tobytes(order="C"))
    print(f"Saved {len(metadata['titles']):,} movies to {METADATA_FILE} and {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()
