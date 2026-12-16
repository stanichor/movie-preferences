"""Independent Gaussian conditioning in rating space, without the JS precision solver."""
import json
import subprocess
import numpy as np
from paths import ROOT, WORK


def check(assets, prior, model):
    cases = json.loads(subprocess.check_output(['node', ROOT/'tests/score.cjs', assets]))
    vectors = np.fromfile(assets/'data/movie-preference-embeddings.f32', '<f4').reshape(-1,115).astype(float)
    mean = np.array(prior['mean'])
    phi = np.array(model['factor_correlation'])
    loading = np.array(model['pattern_loadings_coefficient_units'])
    cov = loading @ phi @ loading.T + np.diag(model['uniquenesses_coefficient_units_squared'])
    np.testing.assert_allclose(cov, model['modeled_covariance'], atol=1e-12)
    for case in cases:
        rows, js = case['rows'], case['posterior']
        idx = [r['index'] for r in rows]
        x = vectors[idx]
        x -= x.mean(axis=0)
        y = np.array([r['rating'] for r in rows], float)
        y = (y-y.mean())/y.std()
        v = x @ cov @ x.T + np.eye(len(idx))*prior['residual_variance']
        residual = np.linalg.solve(v, y-x@mean)
        coeff = mean + cov @ x.T @ residual
        cross = phi @ loading.T @ x.T
        scores = cross @ residual
        sd = np.sqrt(np.diag(phi - cross @ np.linalg.solve(v,cross.T)))
        for key,value in [('coefficients',coeff),('means',scores),('sds',sd)]:
            np.testing.assert_allclose(js[key], value, atol=1e-9, rtol=0, err_msg=key)
        for beta, ranking in zip([coeff,coeff-mean], case['rankings']):
            effects = vectors @ beta
            order = np.argsort(effects,kind='stable')
            order = order[~np.isin(order,idx)]
            for key, expected in [('love',order[-5:][::-1]),('hate',order[:5])]:
                np.testing.assert_array_equal([r['index'] for r in ranking[key]],expected)
                np.testing.assert_allclose([r['score'] for r in ranking[key]],effects[expected],atol=1e-9,rtol=0)
    print('Upload parser, matching, 3/30/200-rating posteriors and four recommendation lists passed.')
    return cases
