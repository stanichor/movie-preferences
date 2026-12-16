"""Verify saved estimates, then optionally compare a complete local browser export."""
import argparse
import hashlib
import json
import numpy as np
from inputs import sha
from paths import WORK, RESULTS
from tests.posterior import check


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def fingerprint(path):
    # Ignore sub-micro-unit differences near float32 rounding boundaries.
    if path.suffix == '.f32':
        vector = np.fromfile(path, '<f4').astype(float)
        assert len(vector) == 13813*115 and np.isfinite(vector).all()
        content = np.rint(vector*1e6).astype('<i8').tobytes()
    else:
        data = load(path)
        for key in ('coefficient_population_sds','precision','factor_projection','conditional_factor_variances'):
            data[key] = np.rint(np.asarray(data[key])*1e7).astype('int64').tolist()
        content = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(content).hexdigest()


def estimates():
    prior, model = [load(RESULTS/f) for f in ('population-prior.json','model.json')]
    assert prior['users'] == model['source_users'] == 161728
    assert prior['ratings'] == model['source_ratings'] == 24638187
    assert len(prior['history']) == prior['iterations'] == 73
    assert prior['converged'] and prior['history'][-1]['relative_parameter_change'] < .0005
    assert model['number_of_factors'] == 28
    names = prior['factor_names']
    labels = load(RESULTS/'factor-tags.json')
    assert names == model['coefficient_names'] == [labels[str(i)] for i in range(115)]
    cov = np.array(prior['covariance'])
    sd = np.sqrt(np.diag(cov))
    corr = cov/np.outer(sd,sd)
    np.linalg.cholesky(cov)
    np.testing.assert_allclose(corr, prior['correlation'],atol=1e-12)
    np.testing.assert_allclose(sd, prior['standard_deviation'],atol=1e-12)
    for i,j,expected in [('Gore','Haunted House Horror',.54),('Sequels','Awful Films',.58)]:
        r = corr[names.index(i),names.index(j)]
        print(i,'and',j,round(r,7))
        assert round(r,2)==expected
    phi = np.asarray(model['factor_correlation'])
    pattern = np.asarray(model['pattern_loadings_standardized'])
    assert pattern.shape == (115,28) and phi.shape == (28,28)
    np.linalg.cholesky(phi)
    np.testing.assert_allclose(pattern@phi,model['structure_loadings_standardized'],atol=1e-10)
    np.testing.assert_allclose(sd[:,None]*pattern,model['pattern_loadings_coefficient_units'],atol=1e-10)
    print('Saved estimates and labels verified.')
    return prior, model


def verify_assets(prior, model):
    root = WORK/'viewer/assets'
    numeric = load(RESULTS/'numeric.json')
    for name, expected in load(RESULTS/'published.json').items():
        path = root/name
        if sha(path)==expected:
            print('Exact',name)
        elif name in numeric and fingerprint(path)==numeric[name]:
            print('Numerical match only (see README)',name)
        else:
            raise ValueError(f'Published asset differs: {name}')
    check(root,prior,model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',action='store_true')
    args = parser.parse_args()
    prior, model = estimates()
    if args.assets:
        verify_assets(prior,model)
