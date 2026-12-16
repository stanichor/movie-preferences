# Movie preferences

Reproduction materials for [The Structure of Movie Preferences](https://stanichor.net/movie-preferences/) and [Describing Your Movie Preferences](https://stanichor.net/your-movie-preferences/), published by Stanichor on October 19, 2026. Both pages use the same 115 movie dimensions, population distribution of preferences and 28 preference factors. The local pages contain the three explorers and the ratings calculator. The essay stays on the website.

## Run locally

Tested on macOS with Python 3.10.11 and Node.js 14.17.0. Use a supported Node.js release on your PATH. Node runs the calculator checks without npm dependencies. Run commands from this directory with Python assertions enabled.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

This first check needs no MovieLens files. It checks the saved estimates, factor identities and the two correlations quoted in the essay. To rebuild the pages, [download MovieLens 25M and review its terms](data/README.md). Allow several GB of free space for the archive, extracted data and outputs.

```sh
python inputs.py /path/to/ml-25m.zip
python reproduce.py
python -m http.server 8000 --bind 127.0.0.1 --directory work/viewer
```

Open [the explorers](http://127.0.0.1:8000/movie-preferences.html) or [the calculator](http://127.0.0.1:8000/your-movie-preferences.html). Use HTTP so the browser can fetch local assets. Stop the server with Ctrl-C. Try saving this as example.csv and selecting it in the calculator.

```csv
movieId,rating
1,5
2,3
3,1
4,4
5,2
```

Expect five distinct matches, 28 preference scores, 115 dimension coefficients and four lists of five unrated movies. Ratings are processed in your browser. The viewer directory contains the generated catalog and embeddings. Keep it local.

## What gets reproduced

The standard run estimates the movie dimensions from scratch, refits the 28-factor model to the saved population distribution and compares it with the published fit. It exports the pages using the **saved** population and factor fits so their numerical checks are independent of the optimizer. The expensive population estimation step is separate.

| Question | Command | Expected result |
| --- | --- | --- |
| Are the inputs identical? | `python inputs.py` | Five SHA-256 matches |
| What distinguishes movies? | `python estimate.py dimensions` then `python export.py` | 1,128 tags, vampire vs. vampires r = 0.9900144, 13,816 IDs, 13,813 unique titles, 115 dimensions. 3,794 titles have at least 1,000 ratings. |
| Which preferences correlate? | `python verify.py` | Gore with Haunted House Horror 0.5403862, Sequels with Awful Films 0.5774771 |
| How many preference factors? | `python retention.py` | Parallel analysis retains 28 with principal axis factoring and 26 with PCA |
| Does the rotation reproduce? | `python estimate.py factors` | 28 factors in work/factor-check/model.json |
| Do the pages match? | `python verify.py --assets` after export | Four JSON files and one binary file checked, plus synthetic user tests |

The preparation code standardizes genome scores, extracts 115 leading components, applies varimax and computes regression scores. The dimension count is fixed to the original choice. Duplicate titles are averaged before standardization across titles. The labels in results/factor-tags.json and the preference factor names are editorial inputs. The population model estimates an unrestricted covariance across coefficients, allowing tastes to vary and covary. The preference model uses maximum likelihood with three starts and promax rotation. The factor explorer uses movie examples from work/movie-examples.md.

Retention is a fresh diagnostic using 100 Gaussian simulations with 161,728 observations and seed 0. The historical random stream is unknown. Both the mean and 95th percentile cutoffs gave the counts above. The observed principal axis solution converged. One simulated solution reached the iteration limit and contributed its final iterate. The script reports that count.

## Re-estimate the population

After the standard run, these checks exercise the original empirical Bayes estimation code. Limit BLAS threads to avoid parallelizing each small matrix solve.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python estimate.py smoke
python check_sample.py
```

The smoke test runs two EM updates on 256 users. The second command reconstructs the full sample and compares the first update against the recorded log likelihood (−33,520,200.486), noise variance and parameter change. After matching movies and requiring three distinct rating values, 161,728 users contribute 24,638,187 ratings. Ratings use each user's own mean and population SD. Centering the predictors removes the user intercept.

For a full fit, budget hours on a laptop. Time the first update above to estimate single-worker cost. These commands replace generated outputs under work/ and leave results/ untouched.

```sh
python estimate.py population
python estimate.py refit-factors
MOVIE_ESTIMATES=work/refit python export.py
python verify.py --assets
```

Population fitting starts from zero means, covariance 0.01 I and residual variance 0.7. It writes work/refit/population-prior.json after 30 and 73 updates, following the saved history. The final convergence flag uses a reconstructed threshold of 0.0005. The run length is fixed independently of that threshold. Use `python estimate.py population --workers 4` for parallel execution on systems supporting fork. Population parameters are compared with relative and absolute tolerances of 1e-5 and 1e-8, factor parameters with 1e-4 and 1e-5. A close refit can still fail the stricter asset checks. Rerun `python reproduce.py` to restore the reference export.

## Verification and provenance

The browser code and asset hashes correspond to [website revision 16a6653](https://github.com/stanichor/stanichor.github.io/tree/16a665344eb1ba72afd4060ec1ec6a19aa0a5470). The standalone wrappers omit the blog layout. The tests exercise the site's JavaScript parser, matching and scoring code. For synthetic profiles with 3, 30 and 200 ratings, tests/posterior.py independently conditions the Gaussian model in rating space and checks all coefficients, factor means and SDs, recommendation identities and scores to absolute tolerance 1e-9.

results/published.json stores byte hashes. If an exact match fails, results/numeric.json allows a second comparison for the ordered Float32 embeddings rounded to six decimals and four numerical fields of the calculator JSON rounded to seven decimals. This compares rounded hashes, so even small differences across a rounding boundary can fail. The checker reports numerical matches separately. The default single-thread run matched all four JSON files exactly. The largest embedding difference was 5.96e-8. With the original machine's default BLAS settings all five matched exactly. To try those settings run `python reproduce.py --original-threads` in a fresh shell with the virtual environment activated and no thread overrides.

The packaged checks covered the full sample's first update and the smaller smoke fit. The 73-step population fit is supplied as a saved estimate and was not rerun during packaging. See [data sources, attribution and license](data/README.md) before using the data.
