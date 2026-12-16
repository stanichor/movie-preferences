"""Check retention on the saved coefficient correlation. This is a fresh Monte Carlo diagnostic."""
import json
import numpy as np
from factor_analysis import EFA
from paths import RESULTS


def roots(matrix):
    reduced, converged, _ = EFA._paf_reduced_eigenvalues(matrix)
    return np.stack([reduced,np.linalg.eigvalsh(matrix)[::-1]]), converged


def check(draws=100):
    prior = json.loads((RESULTS/'population-prior.json').read_text())
    corr = np.asarray(prior['correlation'])
    actual, converged = roots(corr)
    print('Observed PAF convergence:',converged)
    rng = np.random.default_rng(0)
    simulated = []
    failed = 0
    for _ in range(draws):
        null = rng.standard_normal((prior['users'],len(corr)))
        values, ok = roots(np.corrcoef(null,rowvar=False))
        simulated.append(values)
        failed += not ok
    print('Null PAF nonconvergence:',failed,'of',draws)
    for name, reference in [('mean',np.mean(simulated,axis=0)),('95th',np.percentile(simulated,95,axis=0))]:
        for method, obs, ref in zip(['PAF','PCA'],actual,reference):
            print(method,name,EFA._consecutive_above(obs,ref))


if __name__ == '__main__':
    check()
