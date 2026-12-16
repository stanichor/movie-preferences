from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from paths import DATA, WORK


DIMENSIONS = 115
DEFAULT_ITERATIONS = 150
DEFAULT_TOLERANCE = 1e-4


@dataclass
class RatingData:
    embeddings: np.ndarray
    movie_indices: np.ndarray
    ratings: np.ndarray
    user_ids: np.ndarray
    starts: np.ndarray
    counts: np.ndarray


_WORKER_DATA: RatingData | None = None


def _initialize_worker(data: RatingData) -> None:
    global _WORKER_DATA
    _WORKER_DATA = data


def load_data(max_users: int | None = None) -> RatingData:
    with (WORK / "movie-embeddings.json").open(encoding="utf-8") as file:
        embeddings_by_title = json.load(file)
    titles = list(embeddings_by_title)
    embeddings = np.asarray(list(embeddings_by_title.values()), dtype=np.float64)
    if embeddings.shape[1] != DIMENSIONS:
        raise ValueError(f"Expected {DIMENSIONS} embedding dimensions: {embeddings.shape}")

    title_to_index = {title: index for index, title in enumerate(titles)}
    movies = pd.read_csv(DATA / "movies.csv", usecols=["movieId", "title"])
    lookup = np.full(int(movies.movieId.max()) + 1, -1, dtype=np.int32)
    for movie_id, title in movies.itertuples(index=False):
        lookup[movie_id] = title_to_index.get(title, -1)

    frame = pd.read_csv(
        DATA / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )
    frame["movie_index"] = lookup[frame.movieId.to_numpy()]
    frame = frame.loc[frame.movie_index >= 0, ["userId", "movie_index", "rating"]]
    distinct = frame.groupby("userId", sort=False).rating.nunique()
    eligible_ids = distinct.index[distinct >= 3].to_numpy(dtype=np.int32)
    if max_users is not None:
        eligible_ids = np.random.default_rng(20261018).choice(
            eligible_ids, size=min(max_users, len(eligible_ids)), replace=False
        )
    eligible = np.zeros(int(frame.userId.max()) + 1, dtype=bool)
    eligible[eligible_ids] = True
    frame = frame.loc[eligible[frame.userId.to_numpy()]]
    if not frame.userId.is_monotonic_increasing:
        frame = frame.sort_values("userId", kind="stable")

    user_ids, starts, counts = np.unique(
        frame.userId.to_numpy(dtype=np.int32), return_index=True, return_counts=True
    )
    print(
        f"Loaded {len(frame):,} ratings from {len(user_ids):,} eligible users "
        f"for {len(embeddings):,} embedded movie titles.", flush=True
    )
    return RatingData(
        embeddings=embeddings,
        movie_indices=frame.movie_index.to_numpy(dtype=np.int32),
        ratings=frame.rating.to_numpy(dtype=np.float32),
        user_ids=user_ids,
        starts=starts,
        counts=counts,
    )


def user_statistics(data: RatingData, index: int) -> tuple[np.ndarray, np.ndarray, int]:
    start = data.starts[index]
    n = int(data.counts[index])
    x = data.embeddings[data.movie_indices[start:start + n]]
    x = x - x.mean(axis=0)
    y = data.ratings[start:start + n].astype(np.float64)
    y = (y - y.mean()) / y.std(ddof=0)
    return x.T @ x, x.T @ y, n


def _expectation_chunk(
    data: RatingData, indices: np.ndarray, mean: np.ndarray,
    prior_precision: np.ndarray, logdet_prior: float,
    residual_variance: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    p = len(mean)
    eye = np.eye(p)
    mean_sum = np.zeros(p)
    second_moment_sum = np.zeros((p, p))
    residual_sum = 0.0
    log_likelihood = 0.0
    log_residual = np.log(residual_variance)

    for index in indices:
        a, b, n = user_statistics(data, int(index))
        k_chol = cho_factor(
            prior_precision + a / residual_variance,
            lower=True, check_finite=False,
        )
        posterior_covariance = cho_solve(k_chol, eye, check_finite=False)
        a_mean = a @ mean
        h = b - a_mean
        delta = posterior_covariance @ h / residual_variance
        posterior_mean = mean + delta
        mean_sum += posterior_mean
        second_moment_sum += posterior_covariance
        second_moment_sum += np.outer(posterior_mean, posterior_mean)

        a_posterior_mean = a @ posterior_mean
        residual_sum += (
            n - 2 * posterior_mean @ b + posterior_mean @ a_posterior_mean
            + np.sum(a * posterior_covariance)
        )
        quadratic = (n - 2 * mean @ b + mean @ a_mean - h @ delta) / residual_variance
        logdet = (
            (n - 1) * log_residual + logdet_prior
            + 2 * np.log(np.diag(k_chol[0])).sum()
        )
        log_likelihood -= 0.5 * ((n - 1) * np.log(2 * np.pi) + logdet + quadratic)
    return mean_sum, second_moment_sum, residual_sum, log_likelihood


def _worker_chunk(args: tuple) -> tuple[np.ndarray, np.ndarray, float, float]:
    if _WORKER_DATA is None:
        raise RuntimeError("Worker rating data was not initialized")
    return _expectation_chunk(_WORKER_DATA, *args)


def fit(
    data: RatingData,
    indices: np.ndarray,
    *,
    mean: np.ndarray | None = None,
    covariance: np.ndarray | None = None,
    residual_variance: float = 0.7,
    max_iterations: int = DEFAULT_ITERATIONS,
    tolerance: float = DEFAULT_TOLERANCE,
    label: str = "population",
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, float, list[dict]]:
    """EM maximum marginal-likelihood fit with user intercepts integrated out.

    Centering X and y amounts to using the n-1 within-user contrasts. The
    posterior moments of beta give the EM updates for the unrestricted mean,
    covariance, and common residual variance.
    """
    p = data.embeddings.shape[1]
    mean = np.zeros(p) if mean is None else mean.copy()
    covariance = np.eye(p) * 0.01 if covariance is None else covariance.copy()
    eye = np.eye(p)
    total_df = int(np.sum(data.counts[indices] - 1))
    history: list[dict] = []

    pool = None
    if workers > 1:
        # Fork shares the large, read-only rating arrays without copying them.
        pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("fork"),
            initializer=_initialize_worker, initargs=(data,),
        )
    try:
        return _fit_iterations(
            data, indices, mean, covariance, residual_variance, max_iterations,
            tolerance, label, pool, eye, total_df, history,
        )
    finally:
        if pool is not None:
            pool.shutdown()


def _fit_iterations(
    data: RatingData, indices: np.ndarray, mean: np.ndarray, covariance: np.ndarray,
    residual_variance: float, max_iterations: int, tolerance: float, label: str,
    pool: ProcessPoolExecutor | None, eye: np.ndarray, total_df: int,
    history: list[dict],
) -> tuple[np.ndarray, np.ndarray, float, list[dict]]:
    p = len(mean)
    for iteration in range(1, max_iterations + 1):
        started = time.perf_counter()
        prior_chol = cho_factor(covariance, lower=True, check_finite=False)
        prior_precision = cho_solve(prior_chol, eye, check_finite=False)
        logdet_prior = 2 * np.log(np.diag(prior_chol[0])).sum()
        mean_sum = np.zeros(p)
        second_moment_sum = np.zeros((p, p))
        residual_sum = 0.0
        log_likelihood = 0.0

        chunks = np.array_split(indices, max(1, (len(indices) + 4_999) // 5_000))
        args = [(chunk, mean, prior_precision, logdet_prior, residual_variance)
                for chunk in chunks]
        if pool is None:
            parts = (_expectation_chunk(data, *part) for part in args)
        else:
            parts = pool.map(_worker_chunk, args)
        for position, part in enumerate(parts, start=1):
            partial_mean, partial_second, partial_residual, partial_likelihood = part
            mean_sum += partial_mean
            second_moment_sum += partial_second
            residual_sum += partial_residual
            log_likelihood += partial_likelihood
            if position % 4 == 0:
                print(f"{label} iteration {iteration}: "
                      f"{min(position * 5_000, len(indices)):,}/{len(indices):,} users",
                      flush=True)

        new_mean = mean_sum / len(indices)
        new_covariance = second_moment_sum / len(indices) - np.outer(new_mean, new_mean)
        new_covariance = (new_covariance + new_covariance.T) / 2
        # Only a numerical floor: this is not a diagonal or low-rank model.
        min_eigenvalue = np.linalg.eigvalsh(new_covariance)[0]
        if min_eigenvalue < 1e-9:
            new_covariance += eye * (1e-9 - min_eigenvalue)
        new_residual_variance = max(residual_sum / total_df, 1e-9)
        change = max(
            np.linalg.norm(new_mean - mean) / max(np.linalg.norm(mean), 0.1),
            np.linalg.norm(new_covariance - covariance) / np.linalg.norm(covariance),
            abs(new_residual_variance - residual_variance) / residual_variance,
        )
        record = {
            "iteration": iteration,
            "log_likelihood": float(log_likelihood),
            "relative_parameter_change": float(change),
            "residual_variance": float(new_residual_variance),
            "seconds": round(time.perf_counter() - started, 2),
        }
        history.append(record)
        print(f"{label}: {record}", flush=True)
        mean, covariance, residual_variance = (
            new_mean, new_covariance, new_residual_variance
        )
        if iteration >= 3 and change < tolerance:
            break

    return mean, covariance, residual_variance, history


def correlations(covariance: np.ndarray) -> np.ndarray:
    standard_deviations = np.sqrt(np.diag(covariance))
    result = covariance / np.outer(standard_deviations, standard_deviations)
    np.fill_diagonal(result, 1.0)
    return result


def save_fit(
    output_dir: Path, data: RatingData, mean: np.ndarray, covariance: np.ndarray,
    residual_variance: float, history: list[dict], tolerance: float,
) -> None:
    with (WORK / "factor-tags.json").open(encoding="utf-8") as file:
        names_by_index = json.load(file)
    names = [names_by_index[str(index)] for index in range(DIMENSIONS)]
    result = {
        "method": "Gaussian empirical Bayes; unrestricted covariance; EM marginal MLE",
        "standardization": "Within-user mean 0 and population SD 1, after movie-embedding overlap",
        "user_filter": "At least 3 distinct usable rating values",
        "intercept": "Profiled out using within-user contrasts",
        "users": len(data.user_ids),
        "ratings": len(data.ratings),
        "residual_variance": float(residual_variance),
        "iterations": len(history),
        "converged": history[-1]["relative_parameter_change"] < tolerance,
        "factor_names": names,
        "mean": mean.tolist(),
        "standard_deviation": np.sqrt(np.diag(covariance)).tolist(),
        "covariance": covariance.tolist(),
        "correlation": correlations(covariance).tolist(),
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "population-prior.json").write_text(json.dumps(result, indent=2) + "\n")
    table = pd.DataFrame({"factor": names, "mean": mean,
                          "standard_deviation": np.sqrt(np.diag(covariance))})
    table.to_csv(output_dir / "factor-summary.csv", index=False)
