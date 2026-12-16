"""Re-estimate one stage at a time. All writes are in work/."""
import argparse
import json

import numpy as np
from paths import WORK, RESULTS
from inputs import verify
from preference_prior import fit
from preference_prior.fit_factor_structure import fit_and_rotate
from preparation.build_embeddings import create_embeddings


def population(mode, workers):
    smoke = mode == 'smoke'
    out = WORK / ('smoke' if smoke else 'refit')
    sample = fit.load_data(256 if smoke else None)
    ref = json.loads((RESULTS / 'population-prior.json').read_text())
    if not smoke and (len(sample.user_ids), len(sample.ratings)) != (ref['users'], ref['ratings']):
        raise ValueError('Population sample differs from reference')
    indices = np.arange(len(sample.user_ids))
    # Match the published iteration count, including the original restart at 30.
    total = 2 if smoke else ref['iterations']
    mean = cov = None
    noise = 0.7
    history = []
    for steps in ([total] if smoke else [30, total-30]):
        mean, cov, noise, trace = fit.fit(
            sample, indices, mean=mean, covariance=cov, residual_variance=noise,
            max_iterations=steps, tolerance=0, workers=workers, label=mode)
        history.extend(trace)
        fit.save_fit(out, sample, mean, cov, noise, history, 0.0005)
    if smoke:
        assert len(history) == 2 and np.isfinite(cov).all() and noise > 0
        np.linalg.cholesky(cov)
        print('Short fit only. No convergence claim.')
    else:
        for key, value in [('mean',mean),('covariance',cov),('residual_variance',noise)]:
            np.testing.assert_allclose(value, ref[key], rtol=1e-5, atol=1e-8, err_msg=key)


def factors(refit):
    src = WORK/'refit' if refit else RESULTS
    out = WORK/('refit' if refit else 'factor-check')
    out.mkdir(parents=True, exist_ok=True)
    model = fit_and_rotate(src/'population-prior.json')
    (out/'model.json').write_text(json.dumps(model, indent=2)+'\n')
    original = json.loads((RESULTS/'model.json').read_text())
    for key in ('pattern_loadings_standardized','pattern_loadings_coefficient_units',
                'uniquenesses_standardized','structure_loadings_standardized',
                'factor_correlation','modeled_covariance'):
        np.testing.assert_allclose(model[key], original[key], rtol=1e-4, atol=1e-5, err_msg=key)
    print('28-factor refit matches the reference.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['dimensions','smoke','population','factors','refit-factors'])
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    if args.stage.endswith('factors'):
        factors(args.stage == 'refit-factors')
    else:
        verify()
        if args.stage == 'dimensions':
            create_embeddings()
        else:
            population(args.stage, args.workers)
