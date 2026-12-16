from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from paths import WORK, ESTIMATES

import numpy as np


from preference_prior.fit_factor_structure import FACTOR_TITLES
MODEL_FILE = ESTIMATES / "model.json"
EXAMPLES_FILE = WORK / "movie-examples.md"
LOADINGS_PER_POLE = 6
MOVIES_PER_POLE = 5
RELATED_PER_POLE = 4


def factor_names(count: int) -> list[str]:
    return [FACTOR_TITLES[i] for i in range(1, count+1)]


def movie_examples(count: int) -> list[dict[str, list[dict]]]:
    examples = [{"positive": [], "negative": []} for _ in range(count)]
    current = None
    for line in EXAMPLES_FILE.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^## Factor (\d{2}): .+$", line)
        if heading:
            current = int(heading.group(1)) - 1
            continue
        if current is None or not line.startswith(("| Positive |", "| Negative |")):
            continue
        cells = [cell.strip().replace(r"\|", "|") for cell in re.split(r"(?<!\\)\|", line.strip("| "))]
        if len(cells) != 5:
            raise ValueError(f"Malformed movie-example row: {line}")
        pole = cells[0].lower()
        examples[current][pole].append({
            "title": cells[1],
            "effect": float(cells[2]),
            "ratings": int(cells[4].replace(",", "")),
        })

    for number, entry in enumerate(examples, start=1):
        if any(len(entry[pole]) < MOVIES_PER_POLE for pole in ("positive", "negative")):
            raise ValueError(f"Not enough examples for preference factor {number}")
        for pole in ("positive", "negative"):
            # The source already filters for a strong, distinctive factor effect.
            # Among those examples, favor the titles most likely to be familiar.
            chosen = sorted(entry[pole], key=lambda movie: -movie["ratings"])[:MOVIES_PER_POLE]
            chosen.sort(key=lambda movie: -movie["effect"] if pole == "positive" else movie["effect"])
            entry[pole] = [
                {"title": movie["title"], "effect": movie["effect"]}
                for movie in chosen
            ]
    return examples


def build_data() -> dict:
    model = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    coefficients = model["coefficient_names"]
    count = model["number_of_factors"]
    pattern = np.asarray(model["pattern_loadings_standardized"], dtype=float)
    correlations = np.asarray(model["factor_correlation"], dtype=float)
    if (
        count != 28 or pattern.shape != (len(coefficients), count)
        or correlations.shape != (count, count)
        or not np.all(np.isfinite(pattern))
        or not np.all(np.isfinite(correlations))
        or np.max(np.abs(pattern)) > 1.2
    ):
        raise ValueError("Unexpected preference-factor model")

    names = factor_names(count)
    examples = movie_examples(count)
    factors = []
    for factor in range(count):
        column = pattern[:, factor]
        positive = np.flatnonzero(column > 0)
        negative = np.flatnonzero(column < 0)
        positive = positive[np.argsort(column[positive])[::-1]][:LOADINGS_PER_POLE]
        negative = negative[np.argsort(column[negative])][:LOADINGS_PER_POLE]
        others = [item for item in range(count) if item != factor]
        related_positive = sorted(others, key=lambda item: correlations[factor, item], reverse=True)
        related_negative = sorted(others, key=lambda item: correlations[factor, item])

        def loadings(indices: np.ndarray) -> list[dict]:
            return [
                {
                    "dimension_number": int(index + 1),
                    "name": coefficients[index],
                    "pattern": round(float(column[index]), 4),
                }
                for index in indices
            ]

        def related(indices: list[int]) -> list[dict]:
            return [
                {
                    "number": index + 1,
                    "name": names[index],
                    "r": round(float(correlations[factor, index]), 3),
                }
                for index in indices[:RELATED_PER_POLE]
            ]

        factors.append({
            "number": factor + 1,
            "name": names[factor],
            "positive_loadings": loadings(positive),
            "negative_loadings": loadings(negative),
            "positive_movies": examples[factor]["positive"],
            "negative_movies": examples[factor]["negative"],
            "related_positive": related(related_positive),
            "related_negative": related(related_negative),
        })
    return {"factors": factors}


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
    print(f"Saved {len(data['factors'])} factors to {args.output}")


if __name__ == "__main__":
    main()
