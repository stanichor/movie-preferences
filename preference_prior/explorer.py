from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from paths import DATA, WORK, ESTIMATES


PRIOR_FILE = ESTIMATES / "population-prior.json"
RELATED_COUNT = 4


def build_data() -> dict:
    prior = json.loads(PRIOR_FILE.read_text(encoding="utf-8"))
    names = prior["factor_names"]
    means = np.asarray(prior["mean"], dtype=float)
    sds = np.asarray(prior["standard_deviation"], dtype=float)
    correlations = np.asarray(prior["correlation"], dtype=float)
    count = len(names)
    if (
        means.shape != (count,)
        or sds.shape != (count,)
        or correlations.shape != (count, count)
        or not np.all(np.isfinite(means))
        or not np.all(np.isfinite(sds))
        or not np.all(np.isfinite(correlations))
        or np.any(sds <= 0)
    ):
        raise ValueError("The population prior has invalid coefficient parameters")

    dimensions = []
    for index, name in enumerate(names):
        distribution = NormalDist(float(means[index]), float(sds[index]))
        other = [item for item in range(count) if item != index]
        positive = sorted(other, key=lambda item: correlations[index, item], reverse=True)
        negative = sorted(other, key=lambda item: correlations[index, item])

        def related(items: list[int]) -> list[dict]:
            return [
                {
                    "number": item + 1,
                    "name": names[item],
                    "r": round(float(correlations[index, item]), 3),
                }
                for item in items[:RELATED_COUNT]
            ]

        dimensions.append({
            "number": index + 1,
            "name": name,
            "mean": round(float(means[index]), 8),
            "sd": round(float(sds[index]), 8),
            "positive_probability": round(1 - distribution.cdf(0), 8),
            "range_90": [
                round(distribution.inv_cdf(0.05), 8),
                round(distribution.inv_cdf(0.95), 8),
            ],
            "related_positive": related(positive),
            "related_negative": related(negative),
        })

    return {
        "users": prior["users"],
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
    print(f"Saved {len(data['dimensions'])} dimensions to {args.output}")


if __name__ == "__main__":
    main()
